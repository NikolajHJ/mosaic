"""Screen learned substitutions and terminal growth on fixed-order VAE outputs."""

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from experiments.vae.compact_aromatic_common import (
    add_common_arguments,
    matched_generation,
    matched_reconstruction,
    prepare_experiment,
    random_points,
)
from experiments.vae.compact_group_distribution import load_readout
from experiments.vae.compact_group_repeat import (
    FOCUS,
    add_distribution_options,
    add_locked_heads,
    calibrate_families,
    calibration_grid,
    fixed_pass,
    load_fixed_head,
    outputs,
    select_variant,
    target_distance,
)
from experiments.vae.reconstruction_study import packed
from latentmol.chemistry import _label_molecule
from latentmol.experiments import file_sha256, write_json
from latentmol.guidance.regularization import ALLOWED_VALENCES
from latentmol.representation import DecoderOutput
from rdkit import Chem, rdBase
from rdkit.Chem.rdMolDescriptors import CalcNumAromaticRings
from torch import nn
from torch.nn import functional as F

GROUPS = tuple(k for k in FOCUS if k != "ketone")


def neighborhood(raw, spec, width=3):
    """Return local bond alternatives and exact integer bond-order budgets."""
    hard = raw.harden(spec)
    device = hard.atoms.device
    caps = torch.tensor(
        [
            [
                max(ALLOWED_VALENCES.get(a, {}).get(c) or (-1,))
                for c in spec.formal_charges
            ]
            for a in spec.atomic_numbers
        ],
        device=device,
    )
    scale = {"NONE": 0, "SINGLE": 2, "DOUBLE": 4, "TRIPLE": 6, "AROMATIC": 3}
    order = torch.tensor([scale[k] for k in spec.bond_names], device=device)
    total = order[hard.bonds].sum(-1)
    existing_cap = 2 * caps[hard.atoms, hard.charges]
    aromatic = spec.bond_names.index("AROMATIC")
    local = hard.atoms.ne(0) & ~hard.bonds.eq(aromatic).any(-1)
    b = raw.symmetric_bond_logits
    delta = order - order[hard.bonds][..., None]
    allowed = (
        hard.bonds.ne(0)[..., None] & local[:, :, None, None] & local[:, None, :, None]
    )
    allowed = (
        allowed
        & delta.ne(0)
        & ((total[:, None, :, None] + delta) <= existing_cap[:, None, :, None])
    )
    allowed[..., 0] = allowed[..., aromatic] = False
    rank = (b - b.amax(-1, keepdim=True)).masked_fill(~allowed, -torch.inf)
    value, flat = rank.flatten(2).topk(width, dim=-1)
    neighbor, choice = flat // len(order), flat % len(order)
    current = hard.bonds.gather(-1, neighbor)
    node_id = torch.arange(hard.atoms.shape[1], device=device)[None, :, None].expand_as(
        neighbor[..., :1]
    )
    return (
        hard,
        caps,
        order,
        local,
        total,
        existing_cap,
        torch.cat((node_id, neighbor), -1),
        F.pad(choice, (1, 0)),
        F.pad(order[choice] - order[current], (1, 0)),
        F.pad(value, (1, 0)),
    )


def leaf_pairs(args, rows, spec, device):
    """Learn neutral terminal pairs and their orders from real training graphs."""
    data = [r for r in rows if 16 <= r["atoms"] <= 28]
    random.Random(args.seed + 54).shuffle(data)
    allowed = [spec.bond_names.index(k) for k in ("SINGLE", "DOUBLE")]
    neutral = spec.formal_charges.index(0)
    counts = Counter()
    for pos in range(0, min(args.pair_data, len(data)), 128):
        labels = packed(data[pos : min(args.pair_data, pos + 128)], spec, "cpu")
        for a, q, b in zip(
            labels.atoms.numpy(),
            labels.charges.numpy(),
            labels.bonds.numpy(),
            strict=True,
        ):
            attached = defaultdict(list)
            for leaf in np.flatnonzero(
                (a != 0) & (q == neutral) & (np.count_nonzero(b, axis=1) == 1)
            ):
                root = np.flatnonzero(b[leaf])[0]
                order = b[leaf, root]
                if order in allowed:
                    attached[root].append((int(a[leaf]), int(order)))
            for pairs in attached.values():
                for l in range(len(pairs)):
                    for r in range(l):
                        counts[tuple(sorted((pairs[l], pairs[r])))] += 1
    kept = [pair for pair, _ in counts.most_common(args.pair_types)]
    if not kept:
        raise ValueError("No neutral terminal-pair examples")
    write_json(
        args.output / "terminal-pair-catalog.json",
        [
            {
                "atoms": [spec.atomic_numbers[a] for a, _ in pair],
                "bonds": [spec.bond_names[b] for _, b in pair],
                "training_occurrences": counts[pair],
            }
            for pair in kept
        ],
    )
    return torch.as_tensor([[*a, *b] for a, b in kept], device=device)


def load_pair_catalog(path, digest, spec, device):
    if not (path and digest) or file_sha256(path) != digest:
        raise ValueError("Wrong saved terminal-pair catalog")
    observed = json.loads(path.read_text())
    return torch.tensor(
        [
            [
                spec.atomic_numbers.index(a),
                spec.bond_names.index(b),
                spec.atomic_numbers.index(c),
                spec.bond_names.index(d),
            ]
            for record in observed
            for (a, c), (b, d) in [(record["atoms"], record["bonds"])]
        ],
        device=device,
    )


def candidates(raw, spec, per_element, modes, joint, double=None):
    """Enumerate local changes and give each element its own proposal budget.

    An action is (center, atom slot, element, attached order, neighbor, new
    neighbor order, second element). Equal center and atom slot means
    substitution. Nonzero second element indicates a second new leaf.
    """
    hard, caps, order, local, total, existing, neighbor, extra, delta, edge_rank = (
        neighborhood(
            raw,
            spec,
            width=3 if joint else 1,
        )
    )
    if not joint:
        neighbor, extra, delta, edge_rank = (
            x[..., :1] for x in (neighbor, extra, delta, edge_rank)
        )
    device = hard.atoms.device
    neutral = spec.formal_charges.index(0)
    n_elem = len(spec.atomic_numbers) - 1
    batch = torch.arange(len(hard.atoms), device=device)[:, None, None]
    elem = torch.arange(1, n_elem + 1, device=device)[None, :, None]
    spare = hard.atoms.eq(0).to(torch.int64).argmax(-1)
    has_spare = hard.atoms.eq(0).any(-1)
    after_edit = total[..., None] + delta
    active_scores = raw.atoms.log_softmax(-1)[..., 1:]
    all_plans, all_rank = [], []
    for mode in modes:
        bond_choices = (
            (0,)
            if mode == "substitute"
            else (spec.bond_names.index("SINGLE"), spec.bond_names.index("DOUBLE"))
        )
        for add_order in bond_choices:
            if mode == "substitute":
                max_load = 2 * caps[1:, hard.charges].permute(1, 2, 0)
                plan_allowed = (
                    after_edit[..., None] <= max_load[:, :, None, :]
                ) & elem.reshape(1, 1, 1, -1).ne(hard.atoms[..., None, None])
                rank = active_scores[:, :, None, :] + edge_rank[..., None] * 0.30
            else:
                free = existing[..., None] - after_edit - order[add_order]
                leaf_cap = 2 * caps[1:, neutral]
                plan_allowed = (
                    (free[..., None] >= 0)
                    & (order[add_order] <= leaf_cap)
                    & has_spare[:, None, None, None]
                )
                rank = (
                    -0.10 * free[..., None].abs()
                    + 0.14 * after_edit[..., None]
                    + 0.20 * edge_rank[..., None]
                    + 0.15 * active_scores[:, :, None, :]
                )
            rank = rank.masked_fill(
                ~(plan_allowed & local[..., None, None]), -torch.inf
            )
            rank = rank.permute(0, 3, 1, 2).flatten(2)
            value, pos = rank.topk(min(per_element, rank.shape[-1]), dim=-1)
            center, step = pos // edge_rank.shape[-1], pos % edge_rank.shape[-1]
            e = elem.expand_as(center)
            at = (
                center
                if mode == "substitute"
                else spare[:, None, None].expand_as(center)
            )
            other = neighbor[batch, center, step]
            second = extra[batch, center, step]
            conn = torch.full_like(e, add_order)
            edits = torch.stack(
                (center, at, e, conn, other, second, torch.zeros_like(e)), dim=-1
            ).flatten(1, 2)
            all_plans.append(edits)
            all_rank.append(value.flatten(1))

    if double is not None:
        first_type, first_order, second_type, second_order = double.unbind(-1)
        load = order[first_order] + order[second_order]
        free = existing[..., None] - total[..., None] - load
        blanks = hard.atoms.eq(0)
        slots = (
            (
                blanks
                * (
                    hard.atoms.shape[1]
                    - torch.arange(hard.atoms.shape[1], device=device)
                )
            )
            .topk(2)
            .indices
        )
        valid = free.ge(0) & local[..., None] & (blanks.sum(-1) >= 2)[:, None, None]
        rank = (
            0.18 * total[..., None]
            - 0.06 * free.abs()
            + 0.08
            * (active_scores[..., first_type - 1] + active_scores[..., second_type - 1])
        ).masked_fill(~valid, -torch.inf)
        value, centers = rank.transpose(1, 2).topk(
            min(per_element, hard.atoms.shape[1]), dim=-1
        )
        fields = [v[None, :, None].expand_as(centers) for v in double.unbind(-1)]
        all_plans.append(
            torch.stack(
                (
                    centers,
                    slots[:, 0, None, None].expand_as(centers),
                    fields[0],
                    fields[1],
                    slots[:, 1, None, None].expand_as(centers),
                    fields[3],
                    fields[2],
                ),
                -1,
            ).flatten(1, 2)
        )
        all_rank.append(value.flatten(1))

    plan = torch.cat(all_plans, dim=1)
    rank = torch.cat(all_rank, dim=1)
    batch = batch.squeeze(-1)
    i, j, a, primary, k, second, new_other = plan.unbind(-1)
    incident = F.one_hot(hard.bonds, len(order))[..., 1:].sum(2).float().log1p()
    p = raw.probabilities()
    adjacency = 1 - p.bonds[..., 0]
    distant = (adjacency @ p.atoms) / adjacency.sum(-1, keepdim=True).clamp_min(1)
    features = torch.cat(
        (
            p.atoms,
            p.charges,
            incident,
            distant,
            (total / 8).unsqueeze(-1),
            (existing / 8).unsqueeze(-1),
        ),
        -1,
    )
    data = torch.cat(
        (
            features[batch, i],
            features[batch, k],
            F.one_hot(a, len(spec.atomic_numbers)),
            F.one_hot(primary, len(order)),
            F.one_hot(second, len(order)),
            F.one_hot(hard.bonds[batch, i, k], len(order)),
            F.one_hot(new_other, len(spec.atomic_numbers)),
            (i != j).unsqueeze(-1),
            rank.clamp(-30, 20).unsqueeze(-1) / 8,
        ),
        -1,
    )
    return hard, plan, rank.isfinite(), data


def labels(hard, edits, keep, spec):
    """Label exact proposed graphs, using chemistry only in the training bank."""
    a, q, b = (x.cpu().numpy() for x in (hard.atoms, hard.charges, hard.bonds))
    edits, keep = edits.cpu().numpy(), keep.cpu().numpy()
    target = np.zeros((*keep.shape, len(GROUPS) + 1), dtype=np.float32)
    queries = [Chem.MolFromSmarts(FOCUS[name]) for name in GROUPS]
    neutral = spec.formal_charges.index(0)
    gains = Counter()
    for row in range(len(a)):
        live = np.flatnonzero(a[row])
        init = _label_molecule(a[row], q[row], b[row][np.ix_(live, live)], spec, live)
        if (
            Chem.SanitizeMol(init, catchErrors=True)
            or len(Chem.GetMolFrags(init)) != 1
            or any(x.GetNumRadicalElectrons() for x in init.GetAtoms())
        ):
            continue
        initial = np.asarray([init.HasSubstructMatch(p) for p in queries])
        aromatic = CalcNumAromaticRings(init)
        found = np.zeros(len(GROUPS), dtype=bool)
        for idx in np.flatnonzero(keep[row]):
            i, j, atom, attaching, k, order, second_atom = edits[row, idx]
            aa, qq, bb = a[row].copy(), q[row].copy(), b[row].copy()
            aa[j] = atom
            if attaching:
                qq[j] = neutral
                bb[i, j] = bb[j, i] = attaching
            if order:
                bb[i, k] = bb[k, i] = order
            if second_atom:
                aa[k] = second_atom
                qq[k] = neutral
            occupied = np.flatnonzero(aa)
            new = _label_molecule(
                aa, qq, bb[np.ix_(occupied, occupied)], spec, occupied
            )
            if (
                Chem.SanitizeMol(new, catchErrors=True)
                or len(Chem.GetMolFrags(new)) != 1
                or any(x.GetNumRadicalElectrons() for x in new.GetAtoms())
                or CalcNumAromaticRings(new) != aromatic
            ):
                continue
            present = np.asarray([new.HasSubstructMatch(p) for p in queries])
            if np.any(initial & ~present):
                continue
            gained = present & ~initial
            target[row, idx, 0] = 1
            target[row, idx, 1:] = gained
            found |= gained
        gains.update({name: int(v) for name, v in zip(GROUPS, found, strict=True)})
        gains["any"] += found.any()
    return torch.from_numpy(target), gains


def growth_ranker(width):
    return nn.Sequential(
        nn.Linear(width, 128),
        nn.SiLU(),
        nn.Linear(128, 96),
        nn.SiLU(),
        nn.Linear(96, len(GROUPS) + 1),
    )


def fit(args, exp, baseline, double):
    spec = exp.model.compact.spec
    x, y = [], []
    counts = Counter()
    with rdBase.BlockLogs(), torch.no_grad():
        for step, z in enumerate(
            random_points(args.bank, args.seed + 27).split(args.batch)
        ):
            z = z.to(exp.device)
            raw = baseline(z, exp.model.prepare(z))
            hard, edits, keep, feats = candidates(
                raw, spec, args.per_element, args.modes, args.joint, double
            )
            observed, found = labels(hard, edits, keep, spec)
            mask = keep.cpu()
            counts.update(found)
            x.append(feats.cpu().half()[mask])
            y.append(observed[mask])
            if step % 32 == 0:
                print(
                    "motif-bank",
                    step * args.batch,
                    {k: int(v) for k, v in counts.items()},
                    flush=True,
                )
    x, y = torch.cat(x), torch.cat(y)
    write_json(
        args.output / "coverage.json",
        {
            "draws": args.bank,
            "proposals": len(y),
            **{k: int(v) for k, v in counts.items()},
        },
    )
    pos = [p.nonzero().flatten() for p in y[:, 1:].T if p.any()]
    if not pos:
        return None
    torch.manual_seed(args.seed)
    model = growth_ranker(x.shape[-1]).to(exp.device)
    opt = torch.optim.AdamW(model.parameters(), lr=5e-4)
    rand = torch.Generator().manual_seed(args.seed + 28)
    hard = None
    for step in range(1, args.steps + 1):
        if step == args.steps // 2 + 1:
            with torch.no_grad():
                logits = torch.cat(
                    [
                        model(batch.to(exp.device, dtype=torch.float32)).cpu()
                        for batch in x.split(4096)
                    ]
                )
            unsafe = y[:, 0].eq(0).nonzero().flatten()
            if len(unsafe):
                actual = logits[unsafe]
                rank = torch.minimum(actual[:, 0], actual[:, 1:].amax(1))
                hard = unsafe[rank.topk(min(len(unsafe), 8192)).indices]
        collect = [
            torch.randint(len(x), (384 if hard is None else 256,), generator=rand)
        ]
        if hard is not None:
            collect.append(hard[torch.randint(len(hard), (128,), generator=rand)])
        for ids in pos:
            collect.append(
                ids[torch.randint(len(ids), (max(8, 128 // len(pos)),), generator=rand)]
            )
        selected = torch.cat(collect)
        loss = F.binary_cross_entropy_with_logits(
            model(x[selected].to(exp.device, dtype=torch.float32)),
            y[selected].to(exp.device),
        )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1, error_if_nonfinite=True)
        opt.step()
        if step == 1 or step % 500 == 0 or step == args.steps:
            print("motif-fit", step, float(loss.detach()), flush=True)
    torch.save(model.state_dict(), args.output / "motif-head.pt")
    return model.eval()


def apply_action(raw, spec, plan, margin, gate):
    """Apply one action as coordinated changes to categorical logits."""
    i, j, atom, attach, k, second, second_atom = plan.unbind(-1)
    index = torch.arange(len(i), device=i.device)
    margin = margin.clamp_max(6)
    atoms, charges, bonds = (
        raw.atoms.clone(),
        raw.charges.clone(),
        raw.symmetric_bond_logits,
    )

    def raise_category(values, label, active):
        competitor = values.masked_fill(
            F.one_hot(label, values.shape[-1]).bool(), -torch.inf
        ).amax(-1)
        old = values[index, label]
        return torch.where(active, torch.maximum(old, competitor + margin), old)

    active = gate.ge(0.98) & margin.gt(0)
    grown = active & attach.ne(0)
    other_grown = active & second_atom.ne(0)
    neutral = torch.full_like(atom, spec.formal_charges.index(0))
    atoms[index, j, atom] = raise_category(atoms[index, j], atom, active)
    charges[index, j, neutral] = raise_category(charges[index, j], neutral, grown)
    # Occupancy masking used to suppress all latent edges incident to this
    # slot. Once occupied, explicitly keep every non-parent edge absent.
    atoms[index, k, second_atom] = raise_category(
        atoms[index, k], second_atom, other_grown
    )
    charges[index, k, neutral] = raise_category(charges[index, k], neutral, other_grown)
    for slot, enabled in ((j, grown), (k, other_grown)):
        incident = bonds[index, slot]
        keep_absent = enabled[:, None] & (
            torch.arange(bonds.shape[1], device=i.device)[None] != i[:, None]
        )
        absent = torch.maximum(
            incident[..., 0], incident[..., 1:].amax(-1) + margin[:, None]
        )
        absent = torch.where(keep_absent, absent, incident[..., 0])
        bonds[index, slot, :, 0] = bonds[index, :, slot, 0] = absent
    for other, kind, edit in ((j, attach, grown), (k, second, active & second.ne(0))):
        val = raise_category(bonds[index, i, other], kind, edit)
        bonds[index, i, other, kind] = bonds[index, other, i, kind] = val
    return DecoderOutput(atoms, charges, bonds)


def main(args):
    exp = prepare_experiment(args)
    if args.smoke:
        return
    outer = load_readout(args, exp)
    fixed = load_fixed_head(args, exp)
    spec = exp.model.compact.spec
    rows = json.loads((args.cohorts / "train.json").read_text())["rows"]
    double = None
    if args.double:
        double = (
            load_pair_catalog(
                args.replay_pairs, args.replay_pairs_sha, spec, exp.device
            )
            if args.replay_head
            else leaf_pairs(args, rows, spec, exp.device)
        )

    def baseline(z, prepared):
        return fixed_pass(outer(z, prepared), spec, fixed, prepared[3])

    if args.replay_head:
        if (
            not args.replay_head_sha
            or file_sha256(args.replay_head) != args.replay_head_sha
        ):
            raise ValueError("Wrong saved growth scorer")
        trained = torch.load(args.replay_head, weights_only=True, map_location="cpu")
        model = growth_ranker(trained["0.weight"].shape[1]).to(exp.device)
        model.load_state_dict(trained)
        model.eval().requires_grad_(False)
    else:
        model = fit(args, exp, baseline, double)
    if model is None:
        return
    focus = args.focus or GROUPS

    def prediction(arms):
        def run(z, prepared):
            raw = baseline(z, prepared)
            _, options, keep, values = candidates(
                raw, spec, args.per_element, args.modes, args.joint, double
            )
            logits = model(values)
            out = {"fixed": raw}
            for name, thresholds in arms.items():
                targets = [GROUPS.index(g) + 1 for g in thresholds]
                score = torch.minimum(logits[..., :1], logits[..., targets])
                score = (score - logits.new_tensor(list(thresholds.values()))).amax(-1)
                peak, idx = score.masked_fill(~keep, -1e4).max(1)
                selected = options[torch.arange(len(idx), device=idx.device), idx]
                out[name] = apply_action(raw, spec, selected, peak, prepared[3])
            return out

        return run

    if args.group_calibration:
        if not args.target_profile:
            raise ValueError("Individual calibration requires training prevalence")

        def peaks(z):
            raw = baseline(z, exp.model.prepare(z))
            _, _, keep, values = candidates(
                raw, spec, args.per_element, args.modes, args.joint, double
            )
            p = model(values)
            score = torch.minimum(
                p[..., :1], p[..., [GROUPS.index(g) + 1 for g in focus]]
            )
            return score.masked_fill(~keep[..., None], -torch.inf).amax(1)

        grid = calibration_grid(args, exp, focus, peaks)
        calibration = {
            f"{group}-{t:g}": {group: t} for group in focus for t in grid[group]
        }
        ca = matched_generation(
            args,
            exp,
            args.group_calibration,
            501,
            "prior-calibrate",
            prediction(calibration),
        )
        observed = outputs(args, exp, "prior-calibrate", rows)
        thresholds = calibrate_families(args, ca, observed, focus, grid)
        write_json(args.output / "calibrated-thresholds.json", thresholds)
        if not thresholds:
            return
        args.threshold = (
            [0.0, 0.15, 0.3, 0.6] if args.coverage_calibration else [0.0, 0.5, 1.0, 2.0]
        )
    else:
        thresholds = dict.fromkeys(focus, 0)

    def tuned(offsets):
        return prediction(
            {
                f"edit-{t:g}": {g: baseline + t for g, baseline in thresholds.items()}
                for t in offsets
            }
        )

    prediction_all = tuned(args.threshold)
    validation = matched_reconstruction(args, exp, "val", prediction_all)
    screen = matched_generation(
        args, exp, args.screen, 701, "prior-screen", prediction_all
    )
    motifs = outputs(args, exp, "prior-screen", rows)
    selected = select_variant(args, screen, validation, motifs, focus, "edit")
    if selected is not None and args.confirm:
        locked = tuned([selected])
        matched_reconstruction(args, exp, "test", locked)
        matched_generation(args, exp, args.confirm, 901, "prior-confirm", locked)
        outputs(args, exp, "prior-confirm", rows)
        if args.target_profile:
            write_json(
                args.output / "confirm-target-distance.json",
                target_distance(
                    args.output / "prior-confirm-groups-by-size.json",
                    args.target_profile,
                    ("fixed", f"edit-{selected:g}"),
                    GROUPS,
                ),
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_arguments(parser)
    add_locked_heads(parser)
    add_distribution_options(parser, GROUPS)
    parser.add_argument("--bank", type=int, default=6144)
    parser.add_argument("--per-element", type=int, default=6)
    parser.add_argument("--steps", type=int, default=2200)
    parser.add_argument(
        "--modes",
        nargs="+",
        choices=("substitute", "grow"),
        default=["substitute", "grow"],
    )
    parser.add_argument("--joint", action="store_true")
    parser.add_argument("--double", action="store_true")
    parser.add_argument("--pair-data", type=int, default=6144)
    parser.add_argument("--pair-types", type=int, default=18)
    parser.add_argument("--group-calibration", type=int, default=0)
    parser.add_argument("--replay-head", type=Path)
    parser.add_argument("--replay-head-sha")
    parser.add_argument("--replay-pairs", type=Path)
    parser.add_argument("--replay-pairs-sha")
    parser.add_argument(
        "--threshold", type=float, nargs="+", default=[0, 1, 2, 3, 4, 5, 6]
    )
    main(parser.parse_args())

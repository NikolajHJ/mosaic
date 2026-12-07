"""Learn to rank small categorical bond edits checked during training."""

import argparse
import json
from collections import Counter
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
from experiments.vae.compact_group_distribution import (
    GROUPS,
    group_report,
    load_readout,
)
from latentmol.chemistry import _label_molecule
from latentmol.experiments import write_json
from latentmol.guidance.regularization import ALLOWED_VALENCES
from latentmol.representation import DecoderOutput
from rdkit import Chem, rdBase
from rdkit.Chem.rdMolDescriptors import CalcNumAromaticRings
from torch import nn
from torch.nn import functional as F


def proposals(
    raw, spec, width, max_edits, *, structural_guard=False, preserve_topology=False
):
    """Rank categorical alternatives using decoder confidence and generic topology."""
    hard = raw.harden(spec)
    device = raw.bonds.device
    n = hard.atoms.shape[1]
    i, j = torch.triu_indices(n, n, offset=1, device=device)
    b = raw.symmetric_bond_logits[:, i, j]
    old = hard.bonds[:, i, j]
    live = hard.atoms[:, i].ne(0) & hard.atoms[:, j].ne(0)
    classes = b.shape[-1]
    allowed = live[..., None] & ~F.one_hot(old, classes).bool()
    aromatic = spec.bond_names.index("AROMATIC")
    if structural_guard:
        # Preserve all existing edges and leave aromatic atom neighborhoods alone.
        aromatic_node = hard.bonds.eq(aromatic).any(-1)
        allowed &= ~(aromatic_node[:, i] | aromatic_node[:, j])[..., None]
        allowed[..., 0] = allowed[..., aromatic] = False
    if preserve_topology:
        allowed &= old.ne(0)[..., None]
        allowed[..., 0] = False
    # Existing bonds supply most proposals. Reserve room for nearby new bonds.
    incident = F.one_hot(hard.bonds, classes)[..., 1:].sum(2)
    adjacent = hard.bonds.ne(0).float()
    nearby = (adjacent @ adjacent)[:, i, j] > 0
    delta = (b - b.amax(-1, keepdim=True)).masked_fill(~allowed, -torch.inf)
    batches = b.shape[0]
    scores, ids = (
        delta.masked_fill(~(old.ne(0) | nearby)[..., None], -torch.inf)
        .flatten(1)
        .topk(width, dim=1)
    )
    edge = ids // classes
    target = ids % classes
    a, d = i[edge], j[edge]
    row = torch.arange(batches, device=device)[:, None]
    node = torch.cat(
        (raw.atoms.softmax(-1), raw.charges.softmax(-1), incident.float().log1p()), -1
    )
    ni, nj = node[row, a], node[row, d]
    features = torch.cat(
        (
            ni + nj,
            (ni - nj).abs(),
            b.softmax(-1)[row, edge],
            F.one_hot(target, classes),
            scores.clamp(-28, 0).unsqueeze(-1) / 4,
        ),
        -1,
    )
    one = torch.stack((a, d, target), dim=-1)
    proposal = torch.stack((one, one), dim=2)
    valid = scores.isfinite()
    if max_edits == 2:
        # Combine adjacent edits so two changes can form one local motif.
        l, r = torch.triu_indices(width, width, offset=1, device=device)
        share = (
            (a[:, l] == a[:, r])
            | (d[:, l] == d[:, r])
            | (a[:, l] == d[:, r])
            | (d[:, l] == a[:, r])
        )
        ok = valid[:, l] & valid[:, r] & share & edge[:, l].ne(edge[:, r])
        ranks = (scores[:, l] + scores[:, r]).masked_fill(~ok, -torch.inf)
        pair_score, index = ranks.topk(min(width, ranks.shape[-1]), dim=1)
        l, r = l[index], r[index]
        pair = torch.stack((one[row, l], one[row, r]), dim=2)
        proposal = torch.cat((proposal, pair), dim=1)
        valid = torch.cat((valid, pair_score.isfinite()), dim=1)
        f1, f2 = features[row, l], features[row, r]
        larger = torch.cat(((f1 + f2) / 2, (f1 - f2).abs()), dim=-1)
    x = torch.cat((features, torch.zeros_like(features)), dim=-1)
    if max_edits == 2:
        x = torch.cat((x, larger), dim=1)
    if structural_guard:
        valid &= valence_feasible(hard, proposal, spec)
    return hard, proposal, valid, x


def valence_feasible(hard, proposals, spec):
    """Check the combined bond-order change at every edited endpoint."""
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
    values = {"NONE": 0, "SINGLE": 2, "DOUBLE": 4, "TRIPLE": 6, "AROMATIC": 3}
    order = torch.tensor([values[n] for n in spec.bond_names], device=device)
    total = order[hard.bonds].sum(-1)
    cap = 2 * caps[hard.atoms, hard.charges]
    row = torch.arange(len(cap), device=device)[:, None, None]
    i, j, suggested = proposals.unbind(-1)
    change = order[suggested] - order[hard.bonds[row, i, j]]
    distinct = (i[..., 0] != i[..., 1]) | (j[..., 0] != j[..., 1])
    change = change * torch.stack((torch.ones_like(distinct), distinct), dim=-1)
    nodes = torch.cat((i, j), dim=-1)
    increment = torch.cat((change, change), dim=-1)
    delta = ((nodes[..., None] == nodes[..., None, :]) * increment[..., None, :]).sum(
        -1
    )
    return (total[row, nodes] + delta <= cap[row, nodes]).all(-1)


def edit_labels(hard, edits, valid, spec):
    """Label exact proposed edits using native graphs, before any SMILES round trip."""
    atom, charge, bond = (
        t.cpu().numpy() for t in (hard.atoms, hard.charges, hard.bonds)
    )
    edits, valid = edits.cpu().numpy(), valid.cpu().numpy()
    gains = Counter()
    queries = {k: Chem.MolFromSmarts(GROUPS[k]) for k in ("amide", "ester", "carboxyl")}
    targets = np.zeros((*valid.shape, 2 + len(queries)), dtype=np.float32)
    for k, (a, c, b) in enumerate(zip(atom, charge, bond, strict=True)):
        live = np.flatnonzero(a)
        slot = {int(i): j for j, i in enumerate(live)}
        subgraph = b[np.ix_(live, live)]
        original = _label_molecule(a, c, subgraph, spec, live)
        if (
            Chem.SanitizeMol(original, catchErrors=True)
            or len(Chem.GetMolFrags(original)) != 1
            or any(x.GetNumRadicalElectrons() for x in original.GetAtoms())
        ):
            continue
        goals = {name: original.HasSubstructMatch(p) for name, p in queries.items()}
        aromatic = CalcNumAromaticRings(original)
        found = set()
        for m in np.flatnonzero(valid[k]):
            new_labels = subgraph.copy()
            for u, v, t in edits[k, m]:
                u, v = slot[int(u)], slot[int(v)]
                new_labels[u, v] = new_labels[v, u] = t
            changed = _label_molecule(a, c, new_labels, spec, live)
            if (
                Chem.SanitizeMol(changed, catchErrors=True)
                or len(Chem.GetMolFrags(changed)) != 1
                or any(x.GetNumRadicalElectrons() for x in changed.GetAtoms())
                or CalcNumAromaticRings(changed) < aromatic
            ):
                continue
            now = {name: changed.HasSubstructMatch(p) for name, p in queries.items()}
            if any(on and not now[name] for name, on in goals.items()):
                continue
            new = [name for name, on in now.items() if on and not goals[name]]
            targets[k, m] = [1, bool(new), *(name in new for name in queries)]
            found.update(new)
        gains.update(found)
        gains["any"] += bool(found)
    return torch.from_numpy(targets), gains


def fit(args, exp, readout):
    rng = torch.Generator().manual_seed(args.seed + 27)
    points = random_points(args.bank, args.seed + 25)
    spec = exp.model.compact.spec
    sets, labels, counts = [], [], Counter()
    with rdBase.BlockLogs(), torch.no_grad():
        for n, z in enumerate(points.split(args.batch)):
            z = z.to(exp.device)
            raw = readout(z, exp.model.prepare(z))
            hard, edits, keep, x = proposals(
                raw,
                spec,
                args.candidates,
                args.max_edits,
                structural_guard=args.structural_guard,
                preserve_topology=args.preserve_topology,
            )
            y, gain = edit_labels(hard, edits, keep, spec)
            mask = keep.cpu()
            sets.append(x.cpu().half()[mask])
            labels.append(y[mask])
            counts.update(gain)
            if n % 32 == 0:
                print("edit-bank", n * args.batch, dict(counts), flush=True)
    x, y = torch.cat(sets), torch.cat(labels)
    good = y[:, 1].nonzero().flatten()
    write_json(
        args.output / "edit-coverage.json",
        {"draws": len(points), "proposals": len(y), "positive": len(good), **counts},
    )
    if not len(good):
        return None
    positives = [good]
    if args.balanced_positives:
        positives = [
            column.nonzero().flatten() for column in y[:, 2:].T if column.any()
        ]
    torch.manual_seed(args.seed)
    model = nn.Sequential(
        nn.Linear(x.shape[-1], 96),
        nn.SiLU(),
        nn.Linear(96, 64),
        nn.SiLU(),
        nn.Linear(64, 2),
    ).to(exp.device)
    opt = torch.optim.AdamW(model.parameters(), lr=5e-4)
    difficult = None
    for step in range(1, args.steps + 1):
        if args.hard_negatives and step == args.steps // 2 + 1:
            with torch.no_grad():
                score = torch.cat(
                    [
                        model(chunk.to(exp.device, dtype=torch.float32)).amin(-1).cpu()
                        for chunk in x.split(4096)
                    ]
                )
            unsafe = y[:, 0].eq(0).nonzero().flatten()
            if len(unsafe):
                difficult = unsafe[score[unsafe].topk(min(8192, len(unsafe))).indices]
                print("hard-negative-count", len(difficult), flush=True)
        sampled = [
            torch.randint(
                len(x), (256 if difficult is not None else 384,), generator=rng
            )
        ]
        if difficult is not None:
            sampled.append(
                difficult[torch.randint(len(difficult), (128,), generator=rng)]
            )
        for i, index in enumerate(positives):
            number = 128 // len(positives) + (i < 128 % len(positives))
            sampled.append(index[torch.randint(len(index), (number,), generator=rng)])
        ids = torch.cat(sampled)
        loss = F.binary_cross_entropy_with_logits(
            model(x[ids].to(exp.device, dtype=torch.float32)), y[ids, :2].to(exp.device)
        )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1, error_if_nonfinite=True)
        opt.step()
        if step == 1 or step == args.steps or step % 500 == 0:
            print("edit-fit", step, float(loss.detach()), flush=True)
    torch.save(model.state_dict(), args.output / "edit-head.pt")
    return model.eval()


def apply_edit(raw, edit, margin, route):
    bonds = raw.symmetric_bond_logits
    rows = torch.arange(len(bonds), device=bonds.device)
    # Single edits are represented by two identical actions. Read the unedited
    # reference each time so repeated advanced indices cannot increase its margin.
    alternative = bonds.clone()
    gate = ((route - 0.60) / 0.38).clamp(0, 1)
    duplicates = edit[:, 0].eq(edit[:, 1]).all(-1)
    for action, active in zip(edit.unbind(1), (gate, gate * ~duplicates), strict=True):
        i, j, label = action.unbind(-1)
        logits = alternative[rows, i, j]
        best = logits.masked_fill(
            F.one_hot(label, logits.shape[-1]).bool(), -torch.inf
        ).amax(-1)
        asked = best + margin
        current = bonds[rows, i, j, label]
        update = torch.lerp(current, torch.maximum(current, asked), active)
        bonds[rows, i, j, label] = bonds[rows, j, i, label] = update
    return DecoderOutput(raw.atoms, raw.charges, bonds)


def main(args):
    if args.candidates < 2:
        raise ValueError("At least two candidates are required")
    exp = prepare_experiment(args)
    if args.smoke:
        return
    readout = load_readout(args, exp)
    model = fit(args, exp, readout)
    if model is None:
        return

    rows = json.loads((args.cohorts / "train.json").read_text())["rows"]

    def prediction(thresholds):
        def run(z, prepared):
            raw = readout(z, prepared)
            _, candidates, keep, x = proposals(
                raw,
                exp.model.compact.spec,
                args.candidates,
                args.max_edits,
                structural_guard=args.structural_guard,
                preserve_topology=args.preserve_topology,
            )
            score = model(x).amin(-1).masked_fill(~keep, -1e4)
            peak, idx = score.max(1)
            best = candidates[torch.arange(len(idx), device=idx.device), idx]
            return {
                "frozen": raw,
                **{
                    f"edit-{threshold:g}": apply_edit(
                        raw, best, peak - threshold, prepared[3] * keep.any(-1)
                    )
                    for threshold in thresholds
                },
            }

        return run

    def report(sub):
        counts = group_report(args.output / (sub + ".jsonl.gz"), rows)
        write_json(args.output / (sub + "-groups.json"), counts)
        print(sub + "-groups", {k: dict(v) for k, v in counts.items()}, flush=True)
        return counts

    predict = prediction(args.threshold)
    heldout = matched_reconstruction(args, exp, "val", predict)
    screen = matched_generation(args, exp, args.screen, 701, "prior-screen", predict)
    groups = report("prior-screen")
    base = groups["frozen"]
    focus = ("amide", "ester", "carboxyl")
    ranked = {}
    for threshold in args.threshold:
        name = f"edit-{threshold:g}"
        row = screen["results"][name]
        current = groups[name]
        gain = sum((current[k] - base[k]) / max(30, base[k]) for k in focus)
        if (
            gain > 0
            and row["valid"]
            >= max(
                0.99 * args.screen,
                screen["results"]["frozen"]["valid"] - 0.001 * args.screen,
            )
            and row["aromatic"] >= 0.98 * screen["results"]["frozen"]["aromatic"]
            and all(current[k] >= base[k] for k in focus)
            and not heldout["pairs"][f"{name} vs frozen"]["exact"]["lost"]
        ):
            ranked[threshold] = gain
    selected = max(ranked, key=ranked.get, default=None)
    write_json(
        args.output / "selection.json", {"threshold": selected, "eligible": ranked}
    )
    if args.confirm and selected is not None:
        predict = prediction([selected])
        matched_reconstruction(args, exp, "test", predict)
        matched_generation(args, exp, args.confirm, 901, "prior-confirm", predict)
        report("prior-confirm")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_arguments(parser)
    parser.add_argument("--head", required=True, type=Path)
    parser.add_argument("--head-sha", required=True)
    parser.add_argument("--bank", type=int, default=6144)
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--candidates", type=int, default=24)
    parser.add_argument("--max-edits", type=int, choices=(1, 2), default=2)
    parser.add_argument("--balanced-positives", action="store_true")
    parser.add_argument("--hard-negatives", action="store_true")
    parser.add_argument("--structural-guard", action="store_true")
    parser.add_argument("--preserve-topology", action="store_true")
    parser.add_argument("--threshold", type=float, nargs="+", default=[0, 1, 2, 3])
    main(parser.parse_args())

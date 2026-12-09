"""Learn to replace acyclic peripheral groups mined from real training graphs."""

import argparse
import json
import random
from collections import Counter, defaultdict
from dataclasses import dataclass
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
from experiments.vae.compact_aromatic_structured import best_per_graph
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
from latentmol.representation import DecoderOutput
from rdkit import Chem, rdBase
from rdkit.Chem.rdMolDescriptors import CalcNumAromaticRings
from torch import nn
from torch.nn import functional as F

GROUPS = tuple(k for k in FOCUS if k != "ketone")
QUERIES = tuple(Chem.MolFromSmarts(FOCUS[k]) for k in GROUPS)


@dataclass(frozen=True)
class Fragment:
    atoms: tuple
    charges: tuple
    bonds: tuple


def pendant_branches(bonds, max_size, single):
    """Find acyclic components detachable by cutting a single bond."""
    graph = [np.flatnonzero(row).tolist() for row in bonds]
    for outside, neighbors in enumerate(graph):
        for root in neighbors:
            if bonds[outside, root] != single:
                continue
            visited = {root}
            slots = [root]
            component_intact = True
            for u in slots:
                for v in graph[u]:
                    if u == root and v == outside:
                        continue
                    if v == outside:
                        component_intact = False
                        break
                    if v not in visited:
                        visited.add(v)
                        slots.append(v)
                if not component_intact or len(slots) > max_size:
                    break
            if (
                component_intact
                and len(slots) <= max_size
                and np.count_nonzero(bonds[np.ix_(slots, slots)])
                == 2 * (len(slots) - 1)
            ):
                yield outside, tuple(slots)


def mine_catalog(args, exp, rows):
    """Learn a library from observed branches and keep independent support counts."""
    spec = exp.model.compact.spec
    rows = [r for r in rows if 16 <= r["atoms"] <= 28]
    random.Random(args.seed + 11).shuffle(rows)
    rows = rows[: args.catalog_molecules]
    table, members = {}, defaultdict(set)
    support = Counter()
    single = spec.bond_names.index("SINGLE")
    aromatic = spec.bond_names.index("AROMATIC")
    with rdBase.BlockLogs():
        for start in range(0, len(rows), 128):
            batch = packed(rows[start : start + 128], spec, "cpu")
            for a, q, b in zip(
                batch.atoms.numpy(),
                batch.charges.numpy(),
                batch.bonds.numpy(),
                strict=True,
            ):
                live = np.flatnonzero(a)
                a, q, b = a[live], q[live], b[np.ix_(live, live)]
                mol = _label_molecule(a, q, b, spec, np.arange(len(a)))
                if Chem.SanitizeMol(mol, catchErrors=True):
                    continue
                found = [mol.GetSubstructMatches(query) for query in QUERIES]
                seen = set()
                for parent, branch in pendant_branches(b, args.fragment_size, single):
                    own = set(branch)
                    bond = b[np.ix_(branch, branch)]
                    if (bond == aromatic).any():
                        continue
                    groups = {
                        GROUPS[k]
                        for k, hits in enumerate(found)
                        if any(
                            set(hit) & own and set(hit).issubset(own | {parent})
                            for hit in hits
                        )
                    }
                    if not groups:
                        continue
                    smiles = Chem.MolFragmentToSmiles(
                        mol,
                        atomsToUse=list(branch),
                        rootedAtAtom=branch[0],
                        canonical=True,
                    )
                    key = len(branch), smiles
                    if key not in table:
                        table[key] = Fragment(
                            tuple(a[list(branch)].tolist()),
                            tuple(q[list(branch)].tolist()),
                            tuple(map(tuple, bond.tolist())),
                        )
                    members[key].update(groups)
                    if key not in seen:
                        support[key] += 1
                        seen.add(key)
    choices = defaultdict(set)
    for size in range(1, args.fragment_size + 1):
        for group in getattr(args, "catalog_focus", None) or GROUPS:
            ranked = sorted(
                (
                    key
                    for key, v in members.items()
                    if key[0] == size and group in v and support[key] >= 2
                ),
                key=lambda key: (-support[key], key[1]),
            )
            choices[size].update(ranked[: args.prototypes])
    keys = sorted(set().union(*choices.values()))
    if not keys:
        raise ValueError("No supported training fragments")
    ids = {key: i for i, key in enumerate(keys)}
    by_size = {
        n: [ids[key] for key in sorted(keys_at_size)]
        for n, keys_at_size in choices.items()
    }
    write_json(
        args.output / "catalog.json",
        [
            {
                "index": ids[key],
                "smiles": key[1],
                "size": key[0],
                "support": support[key],
                "groups": sorted(members[key]),
                "atoms": table[key].atoms,
                "charges": table[key].charges,
                "bonds": table[key].bonds,
            }
            for key in keys
        ],
    )
    return [table[key] for key in keys], by_size


def plans_for_graph(bonds, options, max_size, single, aromatic, site_limit):
    """Pick a fixed number of sites per size and never replace aromatic atoms."""
    choices = defaultdict(list)
    aromatic_atoms = (bonds == aromatic).any(1)
    for parent, branch in pendant_branches(bonds, max_size, single):
        size = len(branch)
        if len(choices[size]) >= site_limit or not options.get(size):
            continue
        if not aromatic_atoms[list(branch)].any():
            choices[size].append((parent, branch))
    for length in sorted(choices):
        for parent, branch in choices[length]:
            for catalog_id in options[length]:
                yield parent, branch, catalog_id


def rewrite(a, q, b, branch, fragment):
    a, q, b = a.copy(), q.copy(), b.copy()
    a[list(branch)] = fragment.atoms
    q[list(branch)] = fragment.charges
    b[np.ix_(branch, branch)] = fragment.bonds
    return a, q, b


def candidates(raw, spec, catalog, options, args, *, verify=False):
    hard = raw.harden(spec)
    a, q, b = (x.cpu().numpy() for x in (hard.atoms, hard.charges, hard.bonds))
    cat = spec.bond_names
    single, aromatic = cat.index("SINGLE"), cat.index("AROMATIC")
    owner, parent, root, ids, branches, targets = [], [], [], [], [], []
    counts = Counter()
    with rdBase.BlockLogs():
        for k in range(len(a)):
            found = np.zeros(len(GROUPS), dtype=bool)
            if verify:
                live = np.flatnonzero(a[k])
                molecule = _label_molecule(
                    a[k], q[k], b[k][np.ix_(live, live)], spec, live
                )
                if (
                    Chem.SanitizeMol(molecule, catchErrors=True)
                    or len(Chem.GetMolFrags(molecule)) != 1
                    or any(x.GetNumRadicalElectrons() for x in molecule.GetAtoms())
                ):
                    continue
                goal = np.asarray([molecule.HasSubstructMatch(p) for p in QUERIES])
                ring = CalcNumAromaticRings(molecule)
            for keep, side, frag_id in plans_for_graph(
                b[k], options, args.fragment_size, single, aromatic, args.sites
            ):
                frag = catalog[frag_id]
                if (
                    tuple(a[k, list(side)]) == frag.atoms
                    and tuple(q[k, list(side)]) == frag.charges
                    and np.array_equal(b[k][np.ix_(side, side)], frag.bonds)
                ):
                    continue
                owner.append(k)
                parent.append(keep)
                root.append(side[0])
                ids.append(frag_id)
                branches.append(side)
                if verify:
                    aa, qq, bb = rewrite(a[k], q[k], b[k], side, frag)
                    modified = _label_molecule(
                        aa, qq, bb[np.ix_(live, live)], spec, live
                    )
                    accepted = (
                        not Chem.SanitizeMol(modified, catchErrors=True)
                        and len(Chem.GetMolFrags(modified)) == 1
                        and CalcNumAromaticRings(modified) == ring
                        and not any(
                            x.GetNumRadicalElectrons() for x in modified.GetAtoms()
                        )
                    )
                    outcome = np.zeros(len(GROUPS), dtype=bool)
                    if accepted:
                        current = np.asarray(
                            [modified.HasSubstructMatch(p) for p in QUERIES]
                        )
                        accepted = not np.any(goal & ~current)
                        if accepted:
                            outcome = current & ~goal
                    targets.append([accepted, *outcome])
                    found |= outcome
            if verify:
                counts.update({g: int(v) for g, v in zip(GROUPS, found, strict=True)})
                counts["any"] += int(found.any())
    if not owner:
        return None
    device = raw.atoms.device
    who, at, branch_root, ids = (
        torch.as_tensor(x, device=device) for x in (owner, parent, root, ids)
    )
    soft = raw.probabilities()
    incident = F.one_hot(hard.bonds, len(cat))[..., 1:].sum(2).float().log1p()
    adjacency = 1 - soft.bonds[..., 0]
    environment = (adjacency @ soft.atoms) / adjacency.sum(-1, keepdim=True).clamp_min(
        1
    )
    node = torch.cat((soft.atoms, soft.charges, incident, environment), -1)
    features = torch.cat((node[who, at], node[who, branch_root]), -1)
    if args.branch_context:
        width = max(map(len, branches))
        idx = torch.tensor(
            [list(side) + [-1] * (width - len(side)) for side in branches],
            device=device,
        )
        member = idx.ge(0)
        branch = node[who[:, None], idx.clamp_min(0)]
        mean = (branch * member[..., None]).sum(1) / member.sum(-1, keepdim=True)
        peak = branch.masked_fill(~member[..., None], -torch.inf).amax(1)
        global_mean = (node * soft.occupancy[..., None]).sum(1) / soft.occupancy.sum(
            -1, keepdim=True
        ).clamp_min(1)
        features = torch.cat((features, mean, peak, global_mean[who]), dim=-1)
    if verify:
        return (
            features.cpu().half(),
            ids.cpu(),
            torch.as_tensor(np.asarray(targets), dtype=torch.float32),
            counts,
        )
    return who, at, ids, branches, features


class FragmentRanker(nn.Module):
    def __init__(self, width, num_fragments):
        super().__init__()
        self.fragment = nn.Embedding(num_fragments, 32)
        self.net = nn.Sequential(
            nn.Linear(width + 32, 128),
            nn.SiLU(),
            nn.Linear(128, 96),
            nn.SiLU(),
            nn.Linear(96, len(GROUPS) + 1),
        )

    def forward(self, values, ids):
        return self.net(torch.cat((values, self.fragment(ids)), dim=-1))


def replay(args, exp):
    if (
        file_sha256(args.replay_head) != args.replay_head_sha
        or file_sha256(args.replay_catalog) != args.replay_catalog_sha
    ):
        raise ValueError("Wrong fragment replay artifact")
    saved = json.loads(args.replay_catalog.read_text())
    catalog, by_size = [], defaultdict(list)
    for i, row in enumerate(saved):
        if row["index"] != i:
            raise ValueError("Fragment library indices are out of sequence")
        catalog.append(
            Fragment(
                tuple(row["atoms"]),
                tuple(row["charges"]),
                tuple(map(tuple, row["bonds"])),
            )
        )
        by_size[row["size"]].append(i)
    weights = torch.load(args.replay_head, weights_only=True, map_location="cpu")
    model = FragmentRanker(weights["net.0.weight"].shape[1] - 32, len(catalog)).to(
        exp.device
    )
    model.load_state_dict(weights)
    return catalog, by_size, model.eval()


def fit(args, exp, baseline, catalog, options):
    feats, tokens, outcomes, counts = [], [], [], Counter()
    spec = exp.model.compact.spec
    with torch.no_grad():
        for step, z in enumerate(
            random_points(args.bank, args.seed + 27).split(args.batch)
        ):
            z = z.to(exp.device)
            bank = candidates(
                baseline(z, exp.model.prepare(z)),
                spec,
                catalog,
                options,
                args,
                verify=True,
            )
            if bank is None:
                continue
            a, b, c, gain = bank
            feats.append(a)
            tokens.append(b)
            outcomes.append(c)
            counts.update(gain)
            if step % 32 == 0:
                print("fragment-bank", step * args.batch, dict(counts), flush=True)
    write_json(
        args.output / "coverage.json",
        {"draws": args.bank, "proposals": sum(map(len, outcomes)), **counts},
    )
    if not outcomes:
        return None
    x, token, y = map(torch.cat, (feats, tokens, outcomes))
    focus = getattr(args, "fit_focus", None) or GROUPS
    focus_columns = [GROUPS.index(g) + 1 for g in focus]
    positive_labels = y[:, focus_columns]
    pos = [p.nonzero().flatten() for p in positive_labels.T if p.any()]
    if not pos:
        return None
    torch.manual_seed(args.seed)
    model = FragmentRanker(x.shape[-1], len(catalog)).to(exp.device)
    opt = torch.optim.AdamW(model.parameters(), lr=5e-4)
    rand = torch.Generator().manual_seed(args.seed + 28)
    danger = y[:, 0].eq(0).nonzero().flatten()
    hard = None
    for step in range(1, args.steps + 1):
        if step == 1 + args.steps // 2 and len(danger):
            with torch.no_grad():
                score = []
                for idx in danger.split(4096):
                    z = model(
                        x[idx].to(exp.device, dtype=torch.float32),
                        token[idx].to(exp.device),
                    )
                    score.append(
                        torch.minimum(z[:, 0], z[:, focus_columns].amax(1)).cpu()
                    )
                hard = danger[torch.cat(score).topk(min(len(danger), 8192)).indices]
        batch = [torch.randint(len(x), (384 if hard is None else 256,), generator=rand)]
        if hard is not None:
            batch.append(hard[torch.randint(len(hard), (128,), generator=rand)])
        for ids in pos:
            batch.append(
                ids[torch.randint(len(ids), (max(8, 128 // len(pos)),), generator=rand)]
            )
        i = torch.cat(batch)
        opt.zero_grad(set_to_none=True)
        loss = F.binary_cross_entropy_with_logits(
            model(x[i].to(exp.device, dtype=torch.float32), token[i].to(exp.device)),
            y[i].to(exp.device),
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1, error_if_nonfinite=True)
        opt.step()
        if step in (1, args.steps) or step % 500 == 0:
            print("fragment-fit", step, float(loss.detach()), flush=True)
    torch.save(model.state_dict(), args.output / "fragment-head.pt")
    return model.eval().requires_grad_(False)


def apply_replacements(raw, owners, fragments, branches, margin, gate):
    """Move all logits in one replacement together without shifting the core."""
    live = gate[owners].ge(0.98) & margin.gt(0)
    row_mask = torch.zeros(len(raw.atoms), device=raw.atoms.device)
    row_mask[owners] = live * margin.clamp(0, 6)
    atom = torch.full(
        raw.atoms.shape[:-1], -1, device=raw.atoms.device, dtype=torch.long
    )
    charge = torch.full_like(atom, -1)
    bond = torch.full(
        raw.bonds.shape[:-1], -1, device=raw.atoms.device, dtype=torch.long
    )
    device = raw.atoms.device
    for row, frag, side in zip(owners.tolist(), fragments, branches, strict=True):
        idx = torch.as_tensor(side, device=device)
        atom[row, idx] = torch.as_tensor(frag.atoms, device=device)
        charge[row, idx] = torch.as_tensor(frag.charges, device=device)
        bond[row, idx[:, None], idx[None, :]] = torch.as_tensor(
            frag.bonds, device=device
        )

    def adjusted(logits, desired, strength):
        selected = F.one_hot(desired.clamp_min(0), logits.shape[-1]).bool()
        best = logits.masked_fill(selected, -torch.inf).amax(-1, keepdim=True)
        put = selected & desired.ne(-1)[..., None] & strength.gt(0)
        return torch.where(put, torch.maximum(logits, best + strength), logits)

    return DecoderOutput(
        adjusted(raw.atoms, atom, row_mask[:, None, None]),
        adjusted(raw.charges, charge, row_mask[:, None, None]),
        adjusted(raw.symmetric_bond_logits, bond, row_mask[:, None, None, None]),
    )


def select_edits(
    raw, spec, owner, parents, ids, branches, catalog, scores, gate, threshold, count
):
    """Take disjoint branch replacements and avoid repeating a predicted motif."""
    n = raw.atoms.shape[1]
    device = raw.atoms.device
    hard = raw.harden(spec)
    closed = torch.zeros_like(hard.atoms, dtype=torch.bool)
    had_group = torch.zeros(
        (len(gate), scores.shape[-1]), dtype=torch.bool, device=device
    )
    max_size = max(map(len, branches))
    padded = torch.tensor(
        [list(side) + [-1] * (max_size - len(side)) for side in branches],
        device=device,
    )
    site = torch.cat((parents[:, None], padded), dim=1)
    support = (site[..., None] == torch.arange(n, device=device)).any(dim=-2)
    for _ in range(count):
        open_at = ~(support & closed[owner]).any(dim=-1)
        allowed = open_at[:, None] & ~had_group[owner] & gate[owner, None].ge(0.98)
        best, group = scores.masked_fill(~allowed, -torch.inf).max(dim=-1)
        _, winners = best_per_graph(best, owner, len(gate))
        take = winners[best[winners] > threshold]
        if not len(take):
            break
        rows = owner[take]
        frag = [catalog[k] for k in ids[take].tolist()]
        sides = [branches[k] for k in take.tolist()]
        raw = apply_replacements(raw, rows, frag, sides, best[take] - threshold, gate)
        had_group[rows, group[take]] = True
        # Also protect the local environment used to score an earlier edit.
        used = support[take]
        adjacent = (hard.bonds[rows].ne(0) & used[:, None, :]).any(-1)
        closed[rows] |= used | adjacent
    return raw


def main(args):
    if args.edits < 1:
        raise ValueError("Require at least one edit per molecule")
    exp = prepare_experiment(args)
    if args.smoke:
        return
    spec = exp.model.compact.spec
    outer = load_readout(args, exp)
    fixed = load_fixed_head(args, exp)
    rows = json.loads((args.cohorts / "train.json").read_text())["rows"]

    def baseline(z, prepared):
        return fixed_pass(outer(z, prepared), spec, fixed, prepared[3])

    if args.replay_head:
        if not (
            args.replay_head_sha and args.replay_catalog and args.replay_catalog_sha
        ):
            raise ValueError("Replay requires both artifact paths and digests")
        catalog, options, model = replay(args, exp)
    else:
        catalog, options = mine_catalog(args, exp, rows)
        model = fit(args, exp, baseline, catalog, options)
    if model is None:
        return
    focus = args.focus or GROUPS

    def prediction(arms, edits):
        def run(z, prepared):
            raw = baseline(z, prepared)
            out = {"fixed": raw, **dict.fromkeys(arms, raw)}
            planned = candidates(raw, spec, catalog, options, args)
            if planned is None:
                return out
            owner, parent, ids, sides, x = planned
            p = model(x, ids)
            for name, thresholds in arms.items():
                targets = [GROUPS.index(g) + 1 for g in thresholds]
                score = torch.minimum(p[:, :1], p[:, targets]) - p.new_tensor(
                    list(thresholds.values())
                )
                out[name] = select_edits(
                    raw,
                    spec,
                    owner,
                    parent,
                    ids,
                    sides,
                    catalog,
                    score,
                    prepared[3],
                    0,
                    edits,
                )
            return out

        return run

    if args.group_calibration:
        if not args.target_profile:
            raise ValueError("Individual calibration requires training prevalence")

        def peaks(z):
            prepared = exp.model.prepare(z)
            raw = baseline(z, prepared)
            available = candidates(raw, spec, catalog, options, args)
            best = z.new_full((len(z), len(focus)), -torch.inf)
            if available is not None:
                owner, _, ids, _, features = available
                p = model(features, ids)
                score = torch.minimum(
                    p[:, :1], p[:, [GROUPS.index(g) + 1 for g in focus]]
                )
                best.scatter_reduce_(
                    0,
                    owner[:, None].expand_as(score),
                    score,
                    reduce="amax",
                    include_self=True,
                )
            return best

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
            prediction(calibration, 1),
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
                f"fragment-{t:g}": {
                    g: baseline + t for g, baseline in thresholds.items()
                }
                for t in offsets
            },
            args.edits,
        )

    arms = tuned(args.threshold)
    validation = matched_reconstruction(args, exp, "val", arms)
    screen = matched_generation(args, exp, args.screen, 701, "prior-screen", arms)
    motifs = outputs(args, exp, "prior-screen", rows)
    selected = select_variant(args, screen, validation, motifs, focus, "fragment")
    if selected is not None and args.confirm:
        arms = tuned([selected])
        matched_reconstruction(args, exp, "test", arms)
        matched_generation(args, exp, args.confirm, 901, "prior-confirm", arms)
        outputs(args, exp, "prior-confirm", rows)
        if args.target_profile:
            write_json(
                args.output / "confirm-target-distance.json",
                target_distance(
                    args.output / "prior-confirm-groups-by-size.json",
                    args.target_profile,
                    ("fixed", f"fragment-{selected:g}"),
                    GROUPS,
                ),
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_arguments(parser)
    add_locked_heads(parser)
    add_distribution_options(parser, GROUPS)
    parser.add_argument("--catalog-molecules", type=int, default=6144)
    parser.add_argument("--fragment-size", type=int, default=6)
    parser.add_argument("--prototypes", type=int, default=3)
    parser.add_argument("--sites", type=int, default=2)
    parser.add_argument("--bank", type=int, default=6144)
    parser.add_argument("--steps", type=int, default=2200)
    parser.add_argument("--edits", type=int, default=1)
    parser.add_argument("--branch-context", action="store_true")
    parser.add_argument(
        "--group-calibration",
        type=int,
        default=0,
        help="Size of independent panel for class confidence thresholds.",
    )
    parser.add_argument("--replay-head", type=Path)
    parser.add_argument("--replay-head-sha")
    parser.add_argument("--replay-catalog", type=Path)
    parser.add_argument("--replay-catalog-sha")
    parser.add_argument(
        "--threshold", type=float, nargs="+", default=[0, 1, 2, 3, 4, 5, 6]
    )
    main(parser.parse_args())

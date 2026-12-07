"""Fit a shared ring decision with a discrete shortlist and continuous logits."""

import argparse
import json
import math
from collections import Counter
from itertools import chain
from pathlib import Path

import numpy as np
import torch
from experiments.vae.compact_aromatic_bonds import graph_input
from experiments.vae.compact_aromatic_common import (
    add_common_arguments,
    matched_generation,
    matched_reconstruction,
    prepare_experiment,
    random_points,
)
from experiments.vae.compact_aromatic_targets import sanitized_molecule
from latentmol.chemistry import inspect_graph
from latentmol.experiments import file_sha256, write_json
from latentmol.guidance.motif_completion import AMIDE
from latentmol.models.line_bond import LineBondHead
from latentmol.representation import DecoderOutput
from rdkit import rdBase
from torch import nn
from torch.nn import functional as F


def shortlist(atoms, charges, bonds, spec, limit, chemistry):
    """Propose chordless perimeters using graph labels and shared-atom connectivity."""
    single = spec.bond_names.index("SINGLE")
    double = spec.bond_names.index("DOUBLE")
    neutral = spec.formal_charges.index(0)
    carbon = spec.atomic_numbers.index(6)
    nitrogen = spec.atomic_numbers.index(7)
    allowed = (
        {carbon}
        if chemistry == "carbon"
        else {spec.atomic_numbers.index(i) for i in (6, 7, 8, 16)}
    )
    degree = (bonds != 0).sum(-1)
    max_degree = np.where(atoms == carbon, 3, 2)
    eligible = [
        i
        for i in np.flatnonzero(charges == neutral)
        if atoms[i] in allowed
        and degree[i] <= max_degree[i]
        and not np.any((bonds[i] != 0) & (bonds[i] != single) & (bonds[i] != double))
    ]
    connected = {
        i: [j for j in eligible if bonds[i, j] in (single, double)] for i in eligible
    }
    closed, opened = [], []
    for start in eligible:
        agenda = [(start,)]
        while agenda and len(closed) + len(opened) < 10 * limit:
            path = agenda.pop()
            last = path[-1]
            ends = bonds[start, last]
            if len(path) >= 5 and path[1] < last:
                kinds = atoms[list(path)]
                right_size = (
                    len(path) == 6
                    and np.isin(kinds, (carbon, nitrogen)).all()
                    or len(path) == 5
                    and (kinds != carbon).any()
                )
                previous = np.roll(path, 1)
                external = bonds[np.ix_(path, range(len(atoms)))].copy()
                external[:, list(path)] = 0
                if right_size and not np.any((external != 0) & (external != single)):
                    rank = -int((bonds[path, previous] == double).sum())
                    if ends in (single, double):
                        closed.append((rank, path))
                    elif not ends and all(
                        degree[k] < max_degree[k] for k in (start, last)
                    ):
                        opened.append((rank, path))
            if len(path) >= 6 or (len(path) > 2 and ends):
                continue
            agenda.extend(
                (*path, nxt)
                for nxt in connected[last]
                if nxt > start
                and nxt not in path
                and not any(bonds[nxt, i] for i in path[1:-1])
            )
        if len(closed) + len(opened) >= 10 * limit:
            break
    return [p for _, p in sorted(closed)[:limit]], [
        p for _, p in sorted(opened)[:limit]
    ]


def features(raw, paths, closed, n):
    """Featurize every candidate from the live atom and bond logits."""
    device = raw.bonds.device
    ix = torch.as_tensor(np.asarray(paths), device=device, dtype=torch.long)
    lengths = ix.ne(-1).sum(-1)
    keep = ix.ne(-1)
    left = ix.clamp_min(0)
    right = torch.roll(left, -1, dims=1)
    right = torch.where(
        torch.arange(left.shape[-1], device=device) == lengths[:, None] - 1,
        left[:, :1],
        right,
    )
    ids = torch.as_tensor(n, device=device, dtype=torch.long)
    bonds = raw.symmetric_bond_logits[ids[:, None], left, right]
    marginal = torch.cat((raw.atoms.softmax(-1), raw.charges.softmax(-1)), -1)[
        ids[:, None], left
    ]
    shifted = (bonds - bonds.amax(-1, keepdim=True)).clamp_min(-30) / 4
    data = torch.cat((marginal, shifted, bonds.softmax(-1)), -1)
    weight = keep[..., None]
    x = torch.cat(
        (
            (data * weight).sum(1) / lengths[:, None],
            data.masked_fill(~weight, torch.inf).amin(1),
            data.masked_fill(~weight, -torch.inf).amax(1),
            torch.as_tensor(closed, dtype=data.dtype, device=device)[:, None],
            lengths[:, None] / 6,
        ),
        -1,
    )
    return x, (ids, left, right, keep)


def proposals(raw, spec, limit, chemistry, *, labels=None, feature_source=None):
    """Only bank construction asks chemistry to verify a hypothetical product."""
    paths, closed, owners, verified = [], [], [], []
    hard = raw.harden(spec).to("cpu")
    aro = spec.bond_names.index("AROMATIC")
    for sample, (a, q, b) in enumerate(
        zip(hard.atoms, hard.charges, hard.bonds, strict=True)
    ):
        a, q, b = a.numpy(), q.numpy(), b.numpy()
        rings, closures = shortlist(a, q, b, spec, limit, chemistry)
        if not (rings or closures):
            continue
        if labels is not None:
            active = np.flatnonzero(a)
            parent = sanitized_molecule(a, q, b, spec, active)
            amide = len(parent.GetSubstructMatches(AMIDE)) if parent else 0
            before = sum(x.GetIsAromatic() for x in parent.GetBonds()) if parent else 0
        for path, is_closed in chain(
            ((p, True) for p in rings), ((p, False) for p in closures)
        ):
            owners.append(sample)
            closed.append(is_closed)
            paths.append((*path, *([-1] * (6 - len(path)))))
            if labels is not None:
                verified.append(False)
                if parent is None:
                    labels["invalid_parent"] += 1
                    continue
                candidate = b.copy()
                end = np.roll(path, 1)
                candidate[path, end] = candidate[end, path] = aro
                product = sanitized_molecule(a, q, candidate, spec, active)
                if product is None:
                    failure = inspect_graph(a, q, candidate, spec)
                    labels[failure.detail or failure.failure_reason or "invalid"] += 1
                elif len(product.GetSubstructMatches(AMIDE)) < amide:
                    labels["lost_amide"] += 1
                elif any(
                    x.GetFormalCharge() != spec.formal_charges[q[k]]
                    for k, x in zip(active, product.GetAtoms(), strict=True)
                ):
                    labels["charge_changed"] += 1
                elif sum(x.GetIsAromatic() for x in product.GetBonds()) <= before:
                    labels["already_aromatic"] += 1
                else:
                    labels["verified_gain"] += 1
                    verified[-1] = True
    if not paths:
        return None
    x, indices = features(
        raw if feature_source is None else feature_source, paths, closed, owners
    )
    is_closed = torch.tensor(closed, device=x.device, dtype=torch.bool)
    return x, indices, is_closed, verified


def best_per_graph(scores, ids, n):
    """Choose one whole perimeter. Slot indices break exact score ties."""
    best = scores.new_full((n,), -torch.inf)
    best.scatter_reduce_(0, ids, scores.detach(), reduce="amax", include_self=True)
    indices = torch.arange(len(scores), device=ids.device)
    winners = ids.new_full((n,), len(scores))
    selected = torch.where(scores.detach() == best[ids], indices, len(scores))
    winners.scatter_reduce_(0, ids, selected, reduce="amin", include_self=True)
    return best, winners[winners < len(scores)]


def shared_ring_output(raw, spec, plan, score, threshold, route):
    """All perimeter logits share a margin above their own best alternative."""
    ids, left, right, keep = plan
    _, chosen = best_per_graph(score, ids, len(raw.atoms))
    if not len(chosen):
        return raw
    output = raw.symmetric_bond_logits
    category = spec.bond_names.index("AROMATIC")
    valid = keep[chosen]
    owner = ids[chosen]
    left, right = left[chosen], right[chosen]
    rows = owner[:, None].expand_as(left)
    bond = output[rows, left, right]
    current = bond[..., category]
    alternative = torch.cat((bond[..., :category], bond[..., category + 1 :]), -1).amax(
        -1
    )
    lowest = (current - alternative).masked_fill(~valid, torch.inf).amin(-1) - 1
    active = ((route[owner] - 0.60) / 0.38).clamp(0, 1)
    # Interpolate the common margin instead of each bond's distinct logit gap.
    # The sign crosses zero together for the entire perimeter at any route weight.
    margin = torch.lerp(lowest.clamp_max(-1), score[chosen] - threshold, active)
    changed = torch.maximum(current, alternative + margin[:, None])
    output[rows[valid], left[valid], right[valid], category] = changed[valid]
    output[rows[valid], right[valid], left[valid], category] = changed[valid]
    return DecoderOutput(raw.atoms, raw.charges, output)


@torch.no_grad()
def training_bank(args, experiment, spec, feature_head):
    points = random_points(args.bank, args.seed + 22)
    result, labels, modes, owners = [], [], [], []
    reasons = Counter()
    with rdBase.BlockLogs():
        for i, z in enumerate(points.split(args.batch)):
            raw = experiment.joint(experiment.model.prepare(z.to(experiment.device)))
            items = proposals(
                raw,
                spec,
                args.limit,
                args.chemistry,
                labels=reasons,
                feature_source=feature_input(raw, feature_head),
            )
            if items is not None:
                x, index, mode, verified = items
                result.append(x)
                labels.append(torch.tensor(verified, device=x.device, dtype=x.dtype))
                modes.append(mode)
                owners.append(index[0] + i * args.batch)
    if not result:
        raise RuntimeError("The training bank contains no perimeter proposals")
    write_json(args.output / "teacher-outcomes.json", reasons)
    return tuple(torch.cat(group) for group in (result, labels, modes, owners))


def fit(args, columns):
    x, verified, closed, owners = columns
    torch.manual_seed(args.seed)
    scorer = ring_scorer(x.shape[-1]).to(x.device)
    opt = torch.optim.AdamW(scorer.parameters(), lr=0.003, weight_decay=0.005)
    gen = torch.Generator().manual_seed(args.seed + 29)
    for _ in range(args.steps):
        i = torch.randint(len(x), (256,), generator=gen).to(x.device)
        pred = scorer(x[i]).flatten()
        loss = F.binary_cross_entropy_with_logits(pred, verified[i])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    scorer.eval().requires_grad_(False)
    thresholds = {}
    with torch.no_grad():
        score = scorer(x).flatten()
        for name, pick in (("order", closed), ("either", torch.ones_like(closed))):
            top, _ = best_per_graph(score[pick], owners[pick], args.bank)
            for f in args.coverage:
                rank = math.ceil(f * args.bank)
                thresholds[f"{name}-{f:g}"] = (
                    name,
                    max(-5.0, float(top.topk(rank).values[-1])),
                )
    stats = {
        "proposals": len(x),
        "valid": int(verified.sum()),
        "closed": int(closed.sum()),
        "valid_closed": int(verified[closed].sum()),
        "thresholds": thresholds,
    }
    write_json(args.output / "bank.json", stats)
    torch.save(scorer.state_dict(), args.output / "ring-scorer.pt")
    return scorer, thresholds


def ring_scorer(n_features):
    return nn.Sequential(nn.Linear(n_features, 48), nn.SiLU(), nn.Linear(48, 1))


def feature_input(raw, feature_head):
    if feature_head is None:
        return None
    scale = graph_input(raw)
    refined = feature_head(scale)
    return DecoderOutput(
        raw.atoms, raw.charges, raw.bonds + 4 * (refined.bonds - scale.bonds)
    )


def predictors(experiment, spec, args, scorer, arms, feature_head):
    def predictions(z, prepared):
        raw = experiment.joint(prepared)
        result = {"joint": raw, "compact": prepared[1]}
        items = proposals(
            raw,
            spec,
            args.limit,
            args.chemistry,
            feature_source=feature_input(raw, feature_head),
        )
        if items is None:
            result.update({name: raw for name in arms})
            return result
        x, indices, closed, _ = items
        score = scorer(x).flatten()
        for name, (mode, threshold) in arms.items():
            considered = closed if mode == "order" else torch.ones_like(closed)
            result[name] = shared_ring_output(
                raw,
                spec,
                tuple(v[considered] for v in indices),
                score[considered],
                threshold,
                prepared[3],
            )
        return result

    return predictions


def main(args):
    experiment = prepare_experiment(args)
    if args.smoke:
        return
    spec = experiment.model.compact.spec
    feature_head, feature_digest = None, None
    if args.feature_head is not None:
        feature_digest = file_sha256(args.feature_head)
        state = torch.load(args.feature_head, map_location="cpu", weights_only=True)
        feature_head = LineBondHead(spec, state["passes"]).to(experiment.device)
        feature_head.load_state_dict(state["state"])
        feature_head.eval().requires_grad_(False)
    if args.use_selection is not None:
        saved = json.loads(args.use_selection.read_text())
        name = saved["screen_winner"]
        if not name or not args.confirm:
            raise ValueError("A passing screen and a confirmation panel are required")
        if saved["chemistry"] != args.chemistry or args.limit != saved["limit"]:
            raise ValueError("Confirmation must keep the original ring shortlist")
        if saved.get("feature_sha256") != feature_digest:
            raise ValueError("Confirmation must use the same feature checkpoint")
        weights = args.use_selection.with_name("ring-scorer.pt")
        if file_sha256(weights) != saved["weights"]:
            raise ValueError("Selected ring scorer digest mismatch")
        state = torch.load(weights, weights_only=True, map_location="cpu")
        scorer = ring_scorer(state["0.weight"].shape[-1]).to(experiment.device)
        scorer.load_state_dict(state)
        scorer.eval().requires_grad_(False)
        confirm(args, experiment, spec, scorer, name, saved["arm"], feature_head)
        return
    scorer, arms = fit(args, training_bank(args, experiment, spec, feature_head))
    predict = predictors(experiment, spec, args, scorer, arms, feature_head)
    prior = matched_generation(
        args, experiment, args.screen, 101, "prior-screen", predict
    )
    check = matched_reconstruction(args, experiment, "val", predict)
    select = [
        name
        for name, row in prior["results"].items()
        if name in arms
        and row["valid"] / row["points"] > 0.99
        and row["aromatic"] > prior["results"]["joint"]["aromatic"]
        and row["amide"] >= 0.98 * prior["results"]["joint"]["amide"]
        and check["pairs"][f"{name} vs compact"]["exact"]["lost"] == 0
    ]
    winner = max(select, key=lambda a: prior["results"][a]["aromatic"], default=None)
    write_json(
        args.output / "selection.json",
        {
            "screen_winner": winner,
            "arm": arms.get(winner),
            "chemistry": args.chemistry,
            "limit": args.limit,
            "weights": file_sha256(args.output / "ring-scorer.pt"),
            "feature_sha256": feature_digest,
        },
    )
    if winner is not None and args.confirm:
        confirm(args, experiment, spec, scorer, winner, arms[winner], feature_head)


def confirm(args, experiment, spec, scorer, name, arm, feature_head):
    predict = predictors(experiment, spec, args, scorer, {name: arm}, feature_head)
    real = matched_reconstruction(args, experiment, "test", predict)
    generation = matched_generation(
        args, experiment, args.confirm, 701, "prior-confirm", predict
    )
    row = generation["results"][name]
    write_json(
        args.output / "decision.json",
        {
            "arm": name,
            "setting": arm,
            "aromatic_rate": row["aromatic"] / row["points"],
            "validity": row["valid"] / row["points"],
            "validity_ci95": row["valid_ci95"],
            "exact_losses": real["pairs"][f"{name} vs compact"]["exact"]["lost"],
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_arguments(parser)
    parser.add_argument("--bank", type=int, default=6144)
    parser.add_argument("--steps", type=int, default=600)
    parser.add_argument("--limit", type=int, default=3)
    parser.add_argument("--chemistry", choices=("carbon", "mixed"), default="carbon")
    parser.add_argument("--feature-head", type=Path)
    parser.add_argument("--use-selection", type=Path)
    parser.add_argument("--coverage", type=float, nargs="+", default=[0.15, 0.22, 0.35])
    main(parser.parse_args())

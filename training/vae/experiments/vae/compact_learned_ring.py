"""Fit learned ring proposals from graph walks and verified training outcomes."""

import argparse
import json
import math
import random
from collections import Counter
from itertools import chain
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
from experiments.vae.compact_aromatic_structured import (
    best_per_graph,
    ring_scorer,
    shared_ring_output,
)
from experiments.vae.compact_aromatic_structured import (
    predictors as structured_predictions,
)
from experiments.vae.learned_group_denoise import denoising_batches
from latentmol.chemistry import _label_molecule
from latentmol.experiments import file_sha256, write_json
from latentmol.guidance.motif_completion import AMIDE
from latentmol.models.learned_group import (
    GroupScorer,
    empirical_support,
    graph_context,
    group_features,
    learned_walks,
    supported,
)
from rdkit import Chem, rdBase
from torch.nn import functional as F


def exploration(bonds, rng, count, max_size):
    """Draw simple graph walks for supervision, independently of atom chemistry."""
    neighbors = [np.flatnonzero(row).tolist() for row in bonds]
    starts = [i for i, adj in enumerate(neighbors) if adj]
    if not starts:
        return []
    seen = set()
    paths = []
    for _ in range(5 * count):
        steps = rng.randrange(3, max_size + 1)
        path = [rng.choice(starts)]
        for _ in range(steps - 1):
            options = [j for j in neighbors[path[-1]] if j not in path]
            if not options:
                break
            path.append(rng.choice(options))
        if len(path) < 3:
            continue
        route = tuple(path)
        key = tuple(sorted(tuple(sorted(e)) for e in zip(path, path[1:] + path[:1])))
        if key not in seen:
            seen.add(key)
            paths.append(route)
        if len(paths) == count:
            break
    return paths


def verified_edits(atoms, charges, bonds, spec, paths, *, exclude_invalid=False):
    """Check training labels on the exact native graph, including implicit hydrogens."""
    active = np.flatnonzero(atoms)
    if not len(active):
        return None if exclude_invalid else [(False, False)] * len(paths)
    original = _label_molecule(
        atoms, charges, bonds[np.ix_(active, active)], spec, active
    )
    native = Chem.Mol(original)
    if (
        Chem.SanitizeMol(original, catchErrors=True)
        or len(Chem.GetMolFrags(original)) != 1
        or any(atom.GetNumRadicalElectrons() for atom in original.GetAtoms())
    ):
        return None if exclude_invalid else [(False, False)] * len(paths)
    before = sum(x.GetIsAromatic() for x in original.GetBonds())
    amides = len(original.GetSubstructMatches(AMIDE))
    mapping = {slot: i for i, slot in enumerate(active)}
    original_charge = tuple(spec.formal_charges[charges[k]] for k in active)
    result = []
    for seq in paths:
        indices = tuple(mapping[i] for i in seq)
        edges = tuple(zip(indices, indices[1:] + indices[:1], strict=True))
        m = Chem.RWMol(native)
        for i, j in edges:
            edge = m.GetBondBetweenAtoms(i, j)
            if edge is None:
                m.AddBond(i, j, Chem.BondType.AROMATIC)
                edge = m.GetBondBetweenAtoms(i, j)
            edge.SetBondType(Chem.BondType.AROMATIC)
            edge.SetIsAromatic(True)
            m.GetAtomWithIdx(i).SetIsAromatic(True)
            m.GetAtomWithIdx(j).SetIsAromatic(True)
        ok = (
            not Chem.SanitizeMol(m, catchErrors=True)
            and all(m.GetBondBetweenAtoms(i, j).GetIsAromatic() for i, j in edges)
            and len(m.GetSubstructMatches(AMIDE)) >= amides
            and not any(a.GetNumRadicalElectrons() for a in m.GetAtoms())
            and tuple(a.GetFormalCharge() for a in m.GetAtoms()) == original_charge
        )
        gain = ok and sum(x.GetIsAromatic() for x in m.GetBonds()) > before
        result.append((bool(ok), bool(gain)))
    return result


@torch.no_grad()
def training_bank(args, exp, mining=None, *, extra=False):
    adaptation = mining is not None or extra
    count = args.mine if adaptation else args.bank
    points = random_points(count, args.seed + (41 if adaptation else 20))
    spec = exp.model.compact.spec
    rng = random.Random(args.seed + 1)

    collected = []
    nodes = []
    counts = Counter()
    gaussian = (
        (exp.joint(exp.model.prepare(z.to(exp.device))), None)
        for z in points.split(args.batch)
    )
    real = (
        denoising_batches(args, exp, rng) if args.real_bank and not adaptation else ()
    )
    with rdBase.BlockLogs():
        for bi, (raw, targets_from_data) in enumerate(chain(gaussian, real)):
            context = graph_context(raw, spec)
            g = context[0].to("cpu")
            targets = torch.zeros_like(g.atoms, dtype=torch.float32)
            coverage = torch.zeros_like(g.atoms, dtype=torch.bool)
            paths, owners, ys, observed = [], [], [], []
            hard_cases = mining_paths(args, spec, context, mining) if mining else None
            for idx, (a, q, b) in enumerate(
                zip(g.atoms, g.charges, g.bonds, strict=True)
            ):
                a, q, b = a.numpy(), q.numpy(), b.numpy()
                if targets_from_data is None:
                    count = args.mine_paths if extra else args.paths
                else:
                    count = args.real_paths
                p = (
                    hard_cases[idx]
                    if hard_cases is not None
                    else exploration(b, rng, count, args.max_size)
                )
                if targets_from_data is not None:
                    p = list(dict.fromkeys([targets_from_data[idx], *p]))
                outcome = verified_edits(
                    a, q, b, spec, p, exclude_invalid=args.exclude_invalid_inputs
                )
                if outcome is None:
                    counts["dropped_invalid_parents"] += 1
                    continue
                if targets_from_data is not None:
                    counts["real_denoise_examples"] += 1
                    counts["real_verified_restorations"] += outcome[0][1]
                counts["draws_with_gain"] += any(gain for _, gain in outcome)
                for arc, y in zip(p, outcome, strict=True):
                    paths.append((*arc, *([-1] * (args.max_size - len(arc)))))
                    owners.append(idx)
                    ys.append(y)
                    observed.append(
                        targets_from_data is not None and arc == targets_from_data[idx]
                    )
                    coverage[idx, list(arc)] = True
                    if y[1]:
                        targets[idx, list(arc)] = 1
                        counts[f"length_{len(arc)}_gain"] += 1
            if paths:
                owner = torch.as_tensor(owners, device=exp.device)
                seq = torch.as_tensor(paths, device=exp.device)
                x, keep, signature, _ = group_features(
                    context, owner, seq, spec, enriched=args.enriched
                )
                y = torch.as_tensor(ys, dtype=torch.bool)
                collected.append(
                    (
                        x.cpu().half(),
                        keep.cpu(),
                        signature.cpu(),
                        y,
                        torch.as_tensor(observed, dtype=torch.bool),
                    )
                )
                counts["proposals"] += len(y)
                counts["safe"] += int(y[:, 0].sum())
                counts["gains"] += int(y[:, 1].sum())
                nodes.append((context[-1].cpu().half(), targets, coverage))
            if bi % 64 == 0:
                print(
                    "bank",
                    min((bi + 1) * args.batch, len(points)),
                    dict(counts),
                    flush=True,
                )
    if not counts["gains"]:
        raise RuntimeError("No verified positive edits in the training data")
    filename = "random-walk-bank.json" if extra else "mining-bank.json"
    write_json(
        args.output / (filename if adaptation else "bank.json"),
        {
            "draws": len(points),
            **counts,
        },
    )
    return (
        tuple(torch.cat(c) for c in zip(*collected, strict=True)),
        tuple(torch.cat(c) for c in zip(*nodes, strict=True)),
    )


def fit(args, exp, bank, previous=None):
    (x, keep, fingerprint, y, observed), (nodes, desired, coverage) = bank
    torch.manual_seed(args.seed)
    spec = exp.model.compact.spec
    head = GroupScorer(spec, args.width, args.rounds, args.enriched).to(exp.device)
    if previous is not None:
        head.load_state_dict(previous.state_dict())
    opt = torch.optim.AdamW(head.parameters(), lr=args.lr, weight_decay=0.001)
    rng = torch.Generator().manual_seed(args.seed + (3 if previous is None else 45))
    positives = y[:, 1].nonzero().flatten()
    observed_slots = round(128 * args.real_positive_fraction)
    observed_positives = (y[:, 1] & observed).nonzero().flatten()
    if observed_slots and not len(observed_positives):
        raise ValueError("The training bank contains no verified real restorations")
    steps = args.steps if previous is None else args.adapt_steps
    for step in range(1, steps + 1):
        sampled_groups = [
            torch.randint(len(x), (384,), generator=rng),
            positives[
                torch.randint(len(positives), (128 - observed_slots,), generator=rng)
            ],
        ]
        if observed_slots:
            choices = torch.randint(
                len(observed_positives), (observed_slots,), generator=rng
            )
            sampled_groups.append(observed_positives[choices])
        i = torch.cat(sampled_groups)
        j = torch.randint(len(nodes), (32,), generator=rng)
        group = head(x[i].to(exp.device, dtype=torch.float32), keep[i].to(exp.device))
        target = y[i].to(exp.device, dtype=torch.float32)
        group_loss = F.binary_cross_entropy_with_logits(group, target)
        scores = head.start(nodes[j].to(exp.device, dtype=torch.float32)).squeeze(-1)
        node_target, sampled = desired[j].to(exp.device), coverage[j].to(exp.device)
        local = F.binary_cross_entropy_with_logits(
            scores, node_target, reduction="none"
        )
        node_loss = (local * sampled).sum() / sampled.sum().clamp_min(1)
        opt.zero_grad(set_to_none=True)
        (group_loss + node_loss).backward()
        torch.nn.utils.clip_grad_norm_(head.parameters(), 1, error_if_nonfinite=True)
        opt.step()
        if step == 1 or step % 300 == 0 or step == steps:
            print(
                "fit",
                step,
                float(group_loss.detach()),
                float(node_loss.detach()),
                flush=True,
            )
    support = empirical_support(fingerprint, y[:, 0])
    return head.eval().requires_grad_(False), tuple(t.to(exp.device) for t in support)


def candidates(raw, spec, head, support, args):
    graph = graph_context(raw, spec)
    result = walk_scores(spec, graph, head, support, args)
    if result is None:
        return None
    _, indices, scores, ok = result
    return indices, scores, ok


def walk_scores(spec, graph, head, support, args):
    utility = head.node_scores(graph)
    owners, paths = learned_walks(graph[0], utility.detach(), args.beam, args.max_size)
    if len(owners) == 0:
        return None
    x, valid, signature, indices = group_features(
        graph, owners, paths, spec, enriched=head.enriched
    )
    probability = head(x, valid)
    scores = probability.amin(-1)
    ok = (
        supported(signature, support, args.min_examples)
        if support is not None
        else None
    )
    return paths, indices, scores, ok


def mining_paths(args, spec, context, mining):
    """Supervise mistakes in the policies the trained decoder actually visits."""
    head, support = mining
    outcome = walk_scores(spec, context, head, support, args)
    rows = len(context[0].atoms)
    result = [[] for _ in range(rows)]
    if outcome is None:
        return result
    paths, (owner, *_), scores, known = outcome
    data = zip(
        owner.tolist(), paths.tolist(), scores.tolist(), known.tolist(), strict=True
    )
    groups = [[] for _ in range(rows)]
    for row, path, score, seen in data:
        groups[row].append((score, seen, tuple(i for i in path if i >= 0)))
    for row, group in enumerate(groups):
        used = set()
        # Alternate between risk-ranked edits and the best familiar patterns.
        hold = sorted(group, reverse=True)
        priority = [p for p in hold if p[1]][:32] + hold[:96]
        for _, _, path in priority:
            key = tuple(
                sorted(tuple(sorted(e)) for e in zip(path, path[1:] + path[:1]))
            )
            if key not in used:
                used.add(key)
                result[row].append(path)
            if len(result[row]) >= args.mine_paths:
                break
    return result


@torch.no_grad()
def calibrate(args, exp, head, support):
    saved = {"neural": [], "supported": []}
    spec = exp.model.compact.spec
    for z in random_points(args.calibration, args.seed + 31).split(args.batch):
        raw = exp.joint(exp.model.prepare(z.to(exp.device)))
        proposal = candidates(raw, spec, head, support, args)
        if proposal is None:
            for values in saved.values():
                values.append(z.new_full((len(z),), -torch.inf))
            continue
        (owner, *_), scores, ok = proposal
        a = best_per_graph(scores, owner, len(z))[0]
        b = best_per_graph(scores.masked_fill(~ok, -torch.inf), owner, len(z))[0]
        saved["neural"].append(a.cpu())
        saved["supported"].append(b.cpu())
    thresholds = {}
    for name, tops in saved.items():
        rank = torch.cat(tops).sort(descending=True).values
        for requested in args.coverage:
            index = min(len(rank) - 1, math.ceil(len(rank) * requested) - 1)
            thresholds[f"{name}-{requested:g}"] = (
                name,
                max(-8.0, float(rank[index])),
            )
    return thresholds


def baseline(args, exp):
    if args.baseline is None:
        return None
    selection = json.loads(args.baseline.read_text())
    path = args.baseline.with_name("ring-scorer.pt")
    if selection.get("feature_sha256") or file_sha256(path) != selection["weights"]:
        raise ValueError("The baseline must be a verified standalone ring scorer")
    state = torch.load(path, weights_only=True, map_location="cpu")
    scorer = ring_scorer(state["0.weight"].shape[-1]).to(exp.device)
    scorer.load_state_dict(state)
    plan = argparse.Namespace(
        limit=selection["limit"], chemistry=selection["chemistry"]
    )
    return structured_predictions(
        exp,
        exp.model.compact.spec,
        plan,
        scorer.eval().requires_grad_(False),
        {"verified-baseline": selection["arm"]},
        None,
    )


def predictions(args, exp, head, support, arms, reference):
    spec = exp.model.compact.spec
    uses_table = any(mode == "supported" for mode, _ in arms.values())
    if uses_table and support is None:
        raise ValueError("The supported arm requires the empirical training counts")

    def decode(prepared):
        raw = exp.joint(prepared)
        out = {"joint": raw, **{name: raw for name in arms}}
        row = candidates(raw, spec, head, support if uses_table else None, args)
        if row is not None:
            plan, scores, known = row
            for name, (mode, threshold) in arms.items():
                allowed = (
                    known
                    if mode == "supported"
                    else torch.ones_like(scores, dtype=torch.bool)
                )
                output = shared_ring_output(
                    raw,
                    spec,
                    tuple(v[allowed] for v in plan),
                    scores[allowed],
                    threshold,
                    prepared[3],
                )
                out[name] = output
        return out

    def run(z, prepared):
        outputs = decode(prepared)
        if reference is not None:
            outputs["verified-baseline"] = reference(z, prepared)["verified-baseline"]
        if args.audit_tail:
            width = exp.model.compact.decoder.slot_coordinates
            masked = F.pad(z[:, :width], (0, z.shape[1] - width))
            zero = decode(exp.model.prepare(masked))
            outputs.update({f"{name}-250": out for name, out in zero.items()})
        return outputs

    return run


def main(args):
    if args.max_size < 3 or args.beam < 1:
        raise ValueError("The proposal beam and walk length must be positive")
    if args.extra_random_walks and (not args.mine or args.replay):
        raise ValueError("The random-walk control requires training an adaptation bank")
    if not 0 <= args.real_positive_fraction <= 1:
        raise ValueError("The fraction of observed positives must be in [0, 1]")
    if args.real_positive_fraction and not args.real_bank:
        raise ValueError("Resampling observed positives requires a real training bank")
    exp = prepare_experiment(args)
    if args.smoke:
        return
    state_path = args.output / "proposal-head.pt"
    if args.replay is None:
        bank = training_bank(args, exp)
        head, support = fit(args, exp, bank)
        if args.mine:
            if args.extra_random_walks:
                extra_bank = training_bank(args, exp, extra=True)
            else:
                extra_bank = training_bank(args, exp, (head, support))
            bank = tuple(
                tuple(torch.cat((x, y)) for x, y in zip(initial, new, strict=True))
                for initial, new in zip(bank, extra_bank, strict=True)
            )
            head, support = fit(args, exp, bank, previous=head)
        arms = calibrate(args, exp, head, support)
        torch.save(
            {
                "head": head.state_dict(),
                "support": tuple(t.cpu() for t in support),
                "width": args.width,
                "rounds": args.rounds,
                "enriched": args.enriched,
                "max_size": args.max_size,
                "beam": args.beam,
                "arms": arms,
            },
            state_path,
        )
    else:
        if file_sha256(args.replay) != args.replay_sha:
            raise ValueError("The saved proposal-head digest does not match")
        state = torch.load(args.replay, weights_only=True, map_location="cpu")
        head = GroupScorer(
            exp.model.compact.spec,
            state["width"],
            state.get("rounds", 0),
            state.get("enriched", False),
        ).to(exp.device)
        head.load_state_dict(state["head"])
        head.eval().requires_grad_(False)
        support = state.get("support")
        if support is not None:
            support = tuple(t.to(exp.device) for t in support)
        args.max_size = state["max_size"]
        args.beam = state.get("beam", args.beam)
        arms = state["arms"]
        if args.arm is not None:
            arms = {name: arms[name] for name in args.arm}
    reference = baseline(args, exp)
    predict = predictions(args, exp, head, support, arms, reference)
    if args.confirm_only:
        if args.replay is None or args.arm is None or not args.confirm:
            raise ValueError(
                "Locked confirmation requires replay weights, an arm, and a count"
            )
        matched_reconstruction(args, exp, "test", predict)
        matched_generation(args, exp, args.confirm, 701, "prior-confirm", predict)
        write_json(
            args.output / "selection.json",
            {
                "locked_arms": args.arm,
                "thresholds": arms,
                "weights": file_sha256(args.replay),
                "beam": args.beam,
                "max_walk_size": args.max_size,
            },
        )
        return
    prior = matched_generation(args, exp, args.screen, 101, "prior-screen", predict)
    real = matched_reconstruction(args, exp, "val", predict)
    eligible = [
        name
        for name in arms
        if (row := prior["results"][name])["valid"] / row["points"] > 0.99
        and row["aromatic"] / row["points"] > args.minimum_aromatic
        and row["amide"] >= args.amide_ratio * prior["results"]["joint"]["amide"]
        and real["pairs"][f"{name} vs joint"]["exact"]["lost"] == 0
    ]
    winner = max(eligible, key=lambda a: prior["results"][a]["aromatic"], default=None)
    write_json(
        args.output / "selection.json",
        {
            "screen_winner": winner,
            "thresholds": arms,
            "weights": file_sha256(args.replay or state_path),
            "beam": args.beam,
            "max_walk_size": args.max_size,
        },
    )
    if winner is not None and args.confirm:
        predict = predictions(
            args, exp, head, support, {winner: arms[winner]}, reference
        )
        matched_reconstruction(args, exp, "test", predict)
        matched_generation(args, exp, args.confirm, 701, "prior-confirm", predict)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_arguments(parser)
    parser.add_argument("--bank", type=int, default=6144)
    parser.add_argument("--paths", type=int, default=20)
    parser.add_argument("--real-bank", type=int, default=0)
    parser.add_argument("--real-paths", type=int, default=12)
    parser.add_argument(
        "--real-positive-fraction",
        type=float,
        default=0,
        help="Fraction of positive training slots reserved for verified real restorations.",
    )
    parser.add_argument("--exclude-invalid-inputs", action="store_true")
    parser.add_argument("--steps", type=int, default=1800)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--width", type=int, default=64)
    parser.add_argument("--rounds", type=int, default=0)
    parser.add_argument("--enriched", action="store_true")
    parser.add_argument("--mine", type=int, default=0)
    parser.add_argument("--mine-paths", type=int, default=8)
    parser.add_argument(
        "--extra-random-walks",
        action="store_true",
        help="Adapt on random walks from the same draws as the hard-mining arm.",
    )
    parser.add_argument("--adapt-steps", type=int, default=1000)
    parser.add_argument("--beam", type=int, default=64)
    parser.add_argument("--max-size", type=int, default=8)
    parser.add_argument("--min-examples", type=int, default=5)
    parser.add_argument("--calibration", type=int, default=2048)
    parser.add_argument(
        "--coverage", type=float, nargs="+", default=[0.35, 0.45, 0.55, 0.65]
    )
    parser.add_argument("--minimum-aromatic", type=float, default=0.40)
    parser.add_argument("--amide-ratio", type=float, default=0)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--replay", type=Path)
    parser.add_argument("--replay-sha")
    parser.add_argument("--arm", nargs="+")
    parser.add_argument("--confirm-only", action="store_true")
    parser.add_argument("--audit-tail", action="store_true")
    main(parser.parse_args())

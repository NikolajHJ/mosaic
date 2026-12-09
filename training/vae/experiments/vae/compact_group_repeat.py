"""Replay the locked functional-group edit head for additional passes."""

import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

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
from experiments.vae.compact_group_edits import apply_edit, proposals
from latentmol.experiments import file_sha256, write_json
from torch import nn

FOCUS = {
    name: GROUPS[name]
    for name in ("amide", "ester", "carboxyl", "sulfonamide", "nitrile")
}
FOCUS.update(
    organohalogen="[F,Cl,Br,I]-[#6]",
    ketone="[CX3](=[OX1])(-[#6])-[#6]",
    nitro="[NX3+](-[O-])(=[OX1])-[#6]",
)


def load_fixed_head(args, exp):
    """Restore the head selected by the fixed-connectivity DTU study."""
    if file_sha256(args.fixed_head) != args.fixed_sha:
        raise ValueError("Wrong fixed-connectivity head weights")
    weights = torch.load(args.fixed_head, weights_only=True, map_location="cpu")
    head = nn.Sequential(
        nn.Linear(weights["0.weight"].shape[1], 96),
        nn.SiLU(),
        nn.Linear(96, 64),
        nn.SiLU(),
        nn.Linear(64, 2),
    ).to(exp.device)
    head.load_state_dict(weights)
    return head.eval().requires_grad_(False)


def fixed_pass(raw, spec, head, gate, *, fresh_edges=None):
    _, changes, keep, x = proposals(
        raw, spec, 48, 2, structural_guard=True, preserve_topology=True
    )
    if fresh_edges is not None:
        row = torch.arange(len(keep), device=keep.device)[:, None, None]
        keep = keep & fresh_edges[row, changes[..., 0], changes[..., 1]].all(-1)
    score = head(x).amin(-1).masked_fill(~keep, -1e4)
    best_score, idx = score.max(1)
    chosen = changes[torch.arange(len(idx), device=idx.device), idx]
    return apply_edit(raw, chosen, best_score, gate * keep.any(-1))


def add_locked_heads(parser):
    for arg in ("head", "fixed-head"):
        parser.add_argument("--" + arg, required=True, type=Path)
    for arg in ("head-sha", "fixed-sha"):
        parser.add_argument("--" + arg, required=True)


def add_distribution_options(parser, groups):
    parser.add_argument("--focus", nargs="+", choices=groups, default=None)
    parser.add_argument("--target-profile", type=Path)
    parser.add_argument("--coverage-calibration", action="store_true")


@torch.no_grad()
def calibration_grid(args, exp, focus, best_scores):
    """Translate desired edit coverage into comparable class score thresholds."""
    if not args.coverage_calibration:
        return {group: args.threshold for group in focus}
    draws = min(2048, args.group_calibration)
    if draws < 32:
        raise ValueError("Coverage calibration requires at least 32 draws")
    points = random_points(draws, args.seed + 461)
    score = (
        torch.cat(
            [
                best_scores(z.to(exp.device)).detach().cpu()
                for z in points.split(args.batch)
            ]
        )
        .sort(dim=0, descending=True)
        .values
    )
    coverage = (
        0.01,
        0.02,
        0.035,
        0.05,
        0.07,
        0.10,
        0.14,
        0.18,
        0.23,
        0.30,
        0.40,
        0.55,
        0.72,
    )
    grid = {}
    for i, group in enumerate(focus):
        bounds = [
            score[min(draws - 1, math.ceil(draws * c) - 1), i].item() for c in coverage
        ]
        grid[group] = sorted(
            {round(x, 5) for x in bounds if math.isfinite(x) and x > -100}
        )
    write_json(args.output / "coverage-thresholds.json", grid)
    return grid


def prevalence_distance(rates):
    return sum(
        abs(v["target"] - v["actual"]) / max(0.02, v["target"]) for v in rates.values()
    )


def target_distance(path, profile, names, focus):
    """Use observed molecule size to weight the measured training reference."""
    data = defaultdict(Counter)
    with profile.open(newline="") as stream:
        for row in csv.DictReader(stream):
            data[row["family"]][int(row["heavy_atoms"])] += int(row["in_training"])
    panel = json.loads(path.read_text())["counts"]
    out = {}
    for arm in names:
        sizes = {
            int(key.split("/", 1)[1]): value
            for key, value in panel.items()
            if key.startswith(f"{arm}/")
        }
        seen = sum(row["draws"] for row in sizes.values())
        covered = sum(row["draws"] for size, row in sizes.items() if data["all"][size])
        if not seen or covered < 0.99 * seen:
            raise ValueError(f"Too little size coverage for training profile on {arm}")
        rates = {}
        for group in focus:
            want = (
                sum(
                    row["draws"] * data[group][size] / data["all"][size]
                    for size, row in sizes.items()
                    if data["all"][size]
                )
                / covered
            )
            actual = sum(row.get(group, 0) for row in sizes.values()) / seen
            rates[group] = {"target": want, "actual": actual}
        out[arm] = {
            "distance": prevalence_distance(rates),
            "groups": rates,
            "size_coverage": covered / seen,
        }
    return out


def calibrate_families(args, screen, measured, focus, grid):
    """Lock a threshold per family on separate draws from the combined screen."""
    names = {group: {t: f"{group}-{t:g}" for t in grid[group]} for group in focus}
    profile = target_distance(
        args.output / "prior-calibrate-groups-by-size.json",
        args.target_profile,
        ("fixed", *(arm for variants in names.values() for arm in variants.values())),
        focus,
    )
    write_json(args.output / "individual-target-distance.json", profile)
    base = measured["fixed"]
    parent = screen["results"]["fixed"]
    kept = {}
    for group, variants in names.items():
        ranked = {}
        start = profile["fixed"]["groups"][group]
        for threshold, arm in variants.items():
            row, stats = screen["results"][arm], measured[arm]
            finish = profile[arm]["groups"][group]
            gain = abs(start["target"] - start["actual"]) - abs(
                finish["target"] - finish["actual"]
            )
            if (
                gain > 0
                and row["valid"] >= parent["valid"] - 0.001 * base["draws"]
                and row["aromatic"] >= 0.995 * parent["aromatic"]
                and row["shape_totals"]["triangle"]
                <= parent["shape_totals"]["triangle"]
                and all(
                    stats[k] >= base[k] - max(1, 0.02 * base[k])
                    for k in FOCUS
                    if k not in (group, "ketone")
                )
            ):
                ranked[threshold] = gain
        if ranked:
            kept[group] = max(ranked, key=lambda x: (ranked[x], x))
    return kept


def comparison_checks(parent, row, count, exact_lost, base, counts):
    """Keep the original matched-screen safeguards as explicit outcomes."""
    return {
        "validity": row["valid"] >= max(0.99 * count, parent["valid"] - 0.001 * count),
        "aromatic": row["aromatic"] >= 0.995 * parent["aromatic"],
        "triangles": row["shape_totals"]["triangle"]
        <= parent["shape_totals"]["triangle"],
        "reconstruction": exact_lost == 0,
        "motif_retention": all(
            counts[k] >= base[k] - max(1, 0.02 * base[k])
            for k in FOCUS
            if k != "ketone"
        ),
    }


def select_variant(args, screen, validation, measured, focus, prefix):
    """Choose a threshold on the screen; the confirmation stays independent."""
    base = measured["fixed"]
    names = {t: f"{prefix}-{t:g}" for t in args.threshold}
    profile = (
        target_distance(
            args.output / "prior-screen-groups-by-size.json",
            args.target_profile,
            ("fixed", *names.values()),
            focus,
        )
        if args.target_profile
        else None
    )
    if profile is not None:
        write_json(args.output / "screen-target-distance.json", profile)
    scores = {}
    for t, name in names.items():
        counts = measured[name]
        row, parent = screen["results"][name], screen["results"]["fixed"]
        if profile is None:
            benefit = sum((counts[k] - base[k]) / max(50, base[k]) for k in focus)
        else:
            benefit = profile["fixed"]["distance"] - profile[name]["distance"]
        exact_lost = validation["pairs"][f"{name} vs fixed"]["exact"]["lost"]
        checks = comparison_checks(parent, row, args.screen, exact_lost, base, counts)
        if benefit > 0 and all(checks.values()):
            scores[t] = benefit
    selected = max(scores, key=scores.get, default=None)
    write_json(
        args.output / "selection.json",
        {"selected": selected, "eligible": scores, "focus": focus},
    )
    return selected


def outputs(args, exp, name, rows):
    counts = group_report(args.output / (name + ".jsonl.gz"), rows, queries=FOCUS)
    write_json(args.output / (name + "-focus.json"), counts)
    print(name + "-focus", {k: dict(v) for k, v in counts.items()}, flush=True)
    return counts


def main(args):
    if args.passes < 1:
        raise ValueError("Require at least one pass")
    exp = prepare_experiment(args)
    if args.smoke:
        return
    aromatic = load_readout(args, exp)
    head = load_fixed_head(args, exp)
    spec = exp.model.compact.spec
    rows = json.loads((args.cohorts / "train.json").read_text())["rows"]

    def run(z, prepared):
        raw = aromatic(z, prepared)
        reference = raw.harden(spec).bonds
        out = {"aromatic-head": raw}
        open_edge = torch.ones_like(reference, dtype=torch.bool)
        for i in range(1, args.passes + 1):
            raw = fixed_pass(raw, spec, head, prepared[3], fresh_edges=open_edge)
            open_edge = open_edge & raw.harden(spec).bonds.eq(reference)
            out[f"pass-{i}"] = raw
        return out

    matched_reconstruction(args, exp, "test", run)
    matched_generation(args, exp, args.screen, 901, "prior-screen", run)
    outputs(args, exp, "prior-screen", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_arguments(parser)
    add_locked_heads(parser)
    parser.add_argument("--passes", type=int, default=4)
    main(parser.parse_args())

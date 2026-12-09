"""Compare locked specialist orders, then confirm one on independent draws."""

import argparse
import itertools
import json
from pathlib import Path

import torch
from experiments.vae.compact_aromatic_common import (
    add_common_arguments,
    matched_generation,
    matched_reconstruction,
    prepare_experiment,
    random_points,
)
from experiments.vae.compact_group_repeat import (
    comparison_checks,
    outputs,
    target_distance,
)
from experiments.vae.compact_motif_fragments import GROUPS, replay
from experiments.vae.compact_motif_gaps import load_baseline
from experiments.vae.compact_motif_stack import (
    add_stack_arguments,
    fragment_rankings,
    fragment_replay_options,
    growth_rankings,
)
from latentmol.experiments import file_sha256, write_json

SPECIALISTS = ("carbonyl", "nitro", "nitrile")
FOCUS = {"carbonyl": {"amide", "carboxyl"}, "nitro": {"nitro"}, "nitrile": {"nitrile"}}


def load_stages(plan, exp):
    """Lock each stage to its independently confirmed operating point."""
    data = json.loads(plan.read_text())
    if set(data) != set(SPECIALISTS):
        raise ValueError("The plan must declare the three validated specialists")
    stages, gains = {}, {}
    for name in SPECIALISTS:
        item = data[name]
        decision = Path(item["decision"])
        if file_sha256(decision) != item["decision_sha"]:
            raise ValueError(f"{name} confirmation digest changed")
        record = json.loads(decision.read_text())
        limits = record["thresholds"]
        if record["pass"] is not True or set(limits) != FOCUS[name]:
            raise ValueError(f"{name} has no approved policy for these groups")
        directory = Path(item["directory"])
        if file_sha256(directory / "inputs.json") != item["inputs_sha"]:
            raise ValueError(f"{name} settings digest changed")
        if name == "carbonyl":
            rank = growth_rankings(
                exp, directory, item["head_sha"], item["catalog_sha"]
            )
        else:
            opts = fragment_replay_options(
                directory, item["head_sha"], item["catalog_sha"], sites=item["sites"]
            )
            rank = fragment_rankings(exp, opts, *replay(opts, exp), edits=1)
        stages[name] = (rank, limits)
        if set(item["gains_per_50k"]) != FOCUS[name]:
            raise ValueError(f"Wrong isolated gain reference for {name}")
        gains.update({k: float(v) / 50000 for k, v in item["gains_per_50k"].items()})
    return stages, gains


def predict(baseline, stages, orders):
    """Reuse shared prefixes while applying each policy to its actual input."""

    def run(z, prepared):
        fixed = baseline(z, prepared)
        gate = prepared[3]
        seen = {(): fixed}

        def prefix(order):
            if order not in seen:
                prev = prefix(order[:-1])
                rank, limits = stages[order[-1]]
                seen[order] = rank(prev, tuple(limits)).apply(limits, gate)
            return seen[order]

        return {
            "fixed": fixed,
            **{name: prefix(order) for name, order in orders.items()},
        }

    return run


def decisions(panel, counts, name, gains, exact_lost, *, retain):
    parent, edited = (panel["results"][key] for key in ("fixed", name))
    count = parent["points"]
    base, variant = (counts[key] for key in ("fixed", name))
    checks = comparison_checks(parent, edited, count, exact_lost, base, variant)
    observed = {group: (variant[group] - base[group]) / count for group in gains}
    checks.update(
        {f"gain_{g}": observed[g] >= retain * gain for g, gain in gains.items()}
    )
    return checks, observed


def select_order(orders, panel, counts, profiles, gains, retain):
    summaries = {}
    for name, order in orders.items():
        checks, observed = decisions(panel, counts, name, gains, 0, retain=retain)
        summaries[name] = {
            "order": order,
            "checks": {k: v for k, v in checks.items() if k != "reconstruction"},
            "gains": observed,
            "distance": profiles[name]["distance"],
        }

    def rank(name):
        row = summaries[name]
        fails = [k for k, passed in row["checks"].items() if not passed]
        return (
            sum(not k.startswith("gain_") for k in fails),
            len(fails),
            row["distance"],
        )

    return min(orders, key=rank), summaries


def smoke(args, exp, baseline, stages):
    points = random_points(2, args.seed + 45).to(exp.device).requires_grad_(True)
    orders = {"+".join(SPECIALISTS): SPECIALISTS}
    raw = predict(baseline, stages, orders)(points, exp.model.prepare(points))
    probs = raw[next(iter(orders))].probabilities()
    value = probs.atoms[..., 1].sum() + probs.bonds[..., 1].sum()
    (gradient,) = torch.autograd.grad(value, points)
    if not gradient.isfinite().all() or gradient.norm() == 0:
        raise RuntimeError(
            "The combined readout did not return a finite nonzero gradient"
        )
    write_json(args.output / "smoke.json", {"gradient_norm": float(gradient.norm())})


def main(args):
    exp = prepare_experiment(args)
    baseline = load_baseline(args, exp)
    stages, gains = load_stages(args.plan, exp)
    if args.smoke:
        return smoke(args, exp, baseline, stages)
    rows = json.loads((args.cohorts / "train.json").read_text())["rows"]
    orders = {"+".join(order): order for order in itertools.permutations(SPECIALISTS)}
    panel = matched_generation(
        args, exp, args.screen, 701, "prior-screen", predict(baseline, stages, orders)
    )
    screen = outputs(args, exp, "prior-screen", rows)
    profiles = target_distance(
        args.output / "prior-screen-groups-by-size.json",
        args.target_profile,
        screen,
        GROUPS,
    )
    name, ranking = select_order(orders, panel, screen, profiles, gains, args.retain)
    write_json(args.output / "selection.json", {"chosen": name, "orders": ranking})

    locked = predict(baseline, stages, {name: orders[name]})
    test = matched_reconstruction(args, exp, "test", locked)
    confirmation = matched_generation(
        args, exp, args.confirm, 901, "prior-confirm", locked
    )
    counts = outputs(args, exp, "prior-confirm", rows)
    profile = target_distance(
        args.output / "prior-confirm-groups-by-size.json",
        args.target_profile,
        counts,
        GROUPS,
    )
    write_json(args.output / "confirm-target-distance.json", profile)
    exact_lost = test["pairs"][f"{name} vs fixed"]["exact"]["lost"]
    checks, observed = decisions(
        confirmation, counts, name, gains, exact_lost, retain=args.retain
    )
    checks["target_distance"] = profile[name]["distance"] < profile["fixed"]["distance"]
    write_json(
        args.output / "confirmation-decision.json",
        {
            "pass": all(checks.values()),
            "checks": checks,
            "order": orders[name],
            "name": name,
            "gain_floors": {g: args.retain * v for g, v in gains.items()},
            "observed_gains": observed,
            "plan_sha": file_sha256(args.plan),
        },
    )


def parse():
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_arguments(parser)
    add_stack_arguments(parser)
    parser.add_argument("--target-profile", type=Path, required=True)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--retain", type=float, default=0.90)
    parser.set_defaults(screen=8192, confirm=50000)
    args = parser.parse_args()
    if args.confirm < 50000 or args.screen < 1 or not 0 < args.retain <= 1:
        parser.error(
            "Require 50,000 or more confirmation draws and a positive gain floor"
        )
    return args


if __name__ == "__main__":
    main(parse())

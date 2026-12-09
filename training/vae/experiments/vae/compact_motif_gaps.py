"""Screen target-specific edits on top of the locked combined compact readout."""

import argparse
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
from experiments.vae.compact_group_distribution import load_readout
from experiments.vae.compact_group_repeat import (
    calibrate_families,
    calibration_grid,
    comparison_checks,
    fixed_pass,
    load_fixed_head,
    outputs,
    prevalence_distance,
    select_variant,
    target_distance,
)
from experiments.vae.compact_motif_fragments import GROUPS, fit, mine_catalog, replay
from experiments.vae.compact_motif_stack import (
    add_stack_arguments,
    fragment_rankings,
    fragment_replay_options,
    growth_rankings,
    load_fragments,
    load_growth,
)
from latentmol.experiments import write_json


def load_baseline(args, exp):
    """Replay the fragment-then-growth control from job 30653373."""
    spec = exp.model.compact.spec
    aromatic = load_readout(args, exp)
    bond_order = load_fixed_head(args, exp)
    fragment = load_fragments(args, exp)
    growth = load_growth(args, exp)

    def run(z, prepared):
        gate = prepared[3]
        raw = fixed_pass(aromatic(z, prepared), spec, bond_order, gate)
        return growth(fragment(raw, gate), gate)

    return run


def load_specialist(args, exp, baseline, rows):
    """Return one scorer fitted or evaluated against the current control."""
    if args.mode == "growth-replay":
        return growth_rankings(
            exp, args.specialist_dir, args.specialist_sha, args.specialist_catalog_sha
        )
    if args.mode == "fragment-replay":
        opts = fragment_replay_options(
            args.specialist_dir,
            args.specialist_sha,
            args.specialist_catalog_sha,
            sites=args.sites,
        )
        catalog, options, model = replay(opts, exp)
    else:
        opts = args
        catalog, options = mine_catalog(args, exp, rows)
        model = fit(args, exp, baseline, catalog, options)
        if model is None:
            return None
    return fragment_rankings(exp, opts, catalog, options, model, args.edits)


def prediction(baseline, rank, arms):
    """All variants see the same candidate scores and frozen readout."""
    focus = tuple(dict.fromkeys(g for limits in arms.values() for g in limits))

    def run(z, prepared):
        raw = baseline(z, prepared)
        if not arms:
            return {"fixed": raw}
        ranked = rank(raw, focus)
        gate = prepared[3]
        return {
            "fixed": raw,
            **{name: ranked.apply(limits, gate) for name, limits in arms.items()},
        }

    return run


def calibrate(args, exp, baseline, rank, rows):
    def peaks(z):
        prepared = exp.model.prepare(z)
        raw = baseline(z, prepared)
        scores = rank(raw, args.focus).peaks
        return scores.masked_fill(prepared[3][:, None].lt(0.98), -torch.inf)

    grid = calibration_grid(args, exp, args.focus, peaks)
    arms = {
        f"{group}-{t:g}": {group: t} for group, values in grid.items() for t in values
    }
    panel = matched_generation(
        args,
        exp,
        args.group_calibration,
        501,
        "prior-calibrate",
        prediction(baseline, rank, arms),
    )
    measured = outputs(args, exp, "prior-calibrate", rows)
    thresholds = calibrate_families(args, panel, measured, args.focus, grid)
    write_json(args.output / "calibrated-thresholds.json", thresholds)
    return thresholds


def confirm(args, exp, baseline, rank, rows, selected, limits):
    name = f"edit-{selected:g}"
    locked = prediction(baseline, rank, {name: limits})
    test = matched_reconstruction(args, exp, "test", locked)
    prior = matched_generation(args, exp, args.confirm, 901, "prior-confirm", locked)
    counts = outputs(args, exp, "prior-confirm", rows)
    profile = target_distance(
        args.output / "prior-confirm-groups-by-size.json",
        args.target_profile,
        ("fixed", name),
        GROUPS,
    )
    write_json(args.output / "confirm-target-distance.json", profile)
    parent, edited = (prior["results"][key] for key in ("fixed", name))
    exact_lost = test["pairs"][f"{name} vs fixed"]["exact"]["lost"]
    checks = comparison_checks(
        parent, edited, args.confirm, exact_lost, counts["fixed"], counts[name]
    )
    before, after = (
        prevalence_distance({g: profile[key]["groups"][g] for g in args.focus})
        for key in ("fixed", name)
    )
    checks["target_distance"] = after < before
    write_json(
        args.output / "confirmation-decision.json",
        {
            "arm": name,
            "pass": all(checks.values()),
            "checks": checks,
            "thresholds": limits,
        },
    )


def main(args):
    args.catalog_focus = args.fit_focus = args.focus
    exp = prepare_experiment(args)
    baseline = load_baseline(args, exp)
    if args.smoke:
        with torch.no_grad():
            z = random_points(2, args.seed + 45).to(exp.device)
            prepared = exp.model.prepare(z)
            raw = baseline(z, prepared)
            if args.mode != "fragment-fit":
                head = load_specialist(args, exp, baseline, ())
                raw = head(raw, args.focus).apply(
                    dict.fromkeys(args.focus, 999), prepared[3]
                )
            raw.harden(exp.model.compact.spec)
        return
    rows = json.loads((args.cohorts / "train.json").read_text())["rows"]
    rank = load_specialist(args, exp, baseline, rows)
    thresholds = calibrate(args, exp, baseline, rank, rows) if rank is not None else {}
    if not thresholds:
        write_json(
            args.output / "selection.json",
            {
                "selected": None,
                "reason": "no improving calibration policy",
                "focus": args.focus,
            },
        )
        return
    arms = {
        f"edit-{t:g}": {g: level + t for g, level in thresholds.items()}
        for t in args.threshold
    }
    screen_arms = dict(arms)
    if len(thresholds) > 1:
        screen_arms.update({f"{g}-only": {g: level} for g, level in thresholds.items()})
    validation = matched_reconstruction(
        args, exp, "val", prediction(baseline, rank, arms)
    )
    screen = matched_generation(
        args,
        exp,
        args.screen,
        701,
        "prior-screen",
        prediction(baseline, rank, screen_arms),
    )
    measured = outputs(args, exp, "prior-screen", rows)
    chosen = select_variant(args, screen, validation, measured, args.focus, "edit")
    if chosen is not None:
        confirm(args, exp, baseline, rank, rows, chosen, arms[f"edit-{chosen:g}"])


def parser():
    command = argparse.ArgumentParser(description=__doc__)
    add_common_arguments(command)
    add_stack_arguments(command)
    command.add_argument(
        "--mode",
        choices=("growth-replay", "fragment-replay", "fragment-fit"),
        required=True,
    )
    command.add_argument("--target-profile", type=Path, required=True)
    command.add_argument("--focus", nargs="+", choices=GROUPS, required=True)
    command.add_argument("--specialist-dir", type=Path)
    command.add_argument("--specialist-sha")
    command.add_argument("--specialist-catalog-sha")
    command.add_argument("--group-calibration", type=int, default=4096)
    command.add_argument("--sites", type=int, default=2)
    command.add_argument("--edits", type=int, default=1)
    command.add_argument("--bank", type=int, default=12288)
    command.add_argument("--steps", type=int, default=4500)
    command.add_argument("--catalog-molecules", type=int, default=12288)
    command.add_argument("--fragment-size", type=int, default=8)
    command.add_argument("--prototypes", type=int, default=8)
    command.set_defaults(
        branch_context=True,
        coverage_calibration=True,
        confirm=50000,
        threshold=(-0.45, -0.2, 0, 0.15, 0.3, 0.6),
    )
    return command


def parse():
    command = parser()
    args = command.parse_args()
    identity = (args.specialist_dir, args.specialist_sha, args.specialist_catalog_sha)
    if args.mode != "fragment-fit" and not all(identity):
        command.error("Replay needs --specialist-dir and both specialist digests")
    if len(set(args.focus)) != len(args.focus):
        command.error("Each focus group must be unique")
    if min(args.screen, args.confirm, args.sites, args.edits) < 1:
        command.error("Panel sizes, sites and edits must be positive")
    return args


if __name__ == "__main__":
    main(parse())

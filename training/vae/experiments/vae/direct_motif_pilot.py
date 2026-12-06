"""Compare two sparse motif objectives in matched, independent VAE training arms."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
from statistics import mean, median

import torch

from experiments.vae.attention_next_leg import run
from latentmol.experiments import write_json


def read_events(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def summarize(arm, warmup):
    rows = read_events(arm / "training.jsonl")
    panels = read_events(arm / "quality-panel.jsonl")
    timed = rows[warmup:]
    direct = [row["direct_motif"] for row in timed if "direct_motif" in row]
    return dict(start=panels[0]["updates"], updates=len(rows),
                seconds_per_update=mean(row["seconds"] for row in timed),
                median_seconds_per_update=median(row["seconds"] for row in timed),
                sites=sum(row["sites"] for row in direct), inspected=sum(row["inspected"] for row in direct),
                endpoint=panels[-1])


def compare(results, max_overhead):
    control = results["control"]
    comparisons = {}
    for motif in ("amide", "aromatic"):
        arm = results[motif]
        baseline = control["endpoint"]
        endpoint = arm["endpoint"]
        categorical = endpoint["prior_categorical_motifs"]
        control_categorical = baseline["prior_categorical_motifs"]
        key = "distinct_valid_" + motif
        runtime_ratio = arm["seconds_per_update"] / control["seconds_per_update"]
        within_budget = runtime_ratio <= 1 + max_overhead
        comparisons[motif] = dict(
            overhead_fraction=runtime_ratio - 1, overhead_pass=within_budget,
            categorical_distinct_motif_gain=categorical[key] - control_categorical[key],
            categorical_valid_gain=categorical["valid"] - control_categorical["valid"],
            argmax_valid_gain=endpoint["prior_valid"] - baseline["prior_valid"],
            exact_reconstruction_gain=endpoint["reconstruction_exact"] - baseline["reconstruction_exact"],
            categorical_three_member_ring_gain=categorical["molecules_by_ring_size"].get("3", 0)
                - control_categorical["molecules_by_ring_size"].get("3", 0),
            categorical_scaffolds_gain=categorical["distinct_nonempty_scaffolds"]
                - control_categorical["distinct_nonempty_scaffolds"],
            categorical_valid_tolerance=0, exact_reconstruction_tolerance=0,
            meets_pilot_criteria=within_budget and categorical[key] > control_categorical[key]
                and categorical["valid"] >= control_categorical["valid"]
                and endpoint["prior_valid"] >= baseline["prior_valid"]
                and endpoint["reconstruction_exact"] >= baseline["reconstruction_exact"],
        )
    return comparisons


def main(args):
    recipe = json.loads(args.pilot.read_text())
    args.output.mkdir(parents=True, exist_ok=False)
    results = {}
    for arm in recipe["order"]:
        policy = None if arm == "control" else dict(recipe["direct_motif"][arm], motif=arm)
        arm_args = argparse.Namespace(**(vars(args) | {"output": args.output / arm}))
        report = run(arm_args, pilot=dict(
            direct_motif=policy, updates=recipe["updates"], wall_seconds=recipe["arm_seconds"],
            panel=recipe["panel"]))
        if report["segment_updates"] != recipe["updates"]:
            raise RuntimeError(f"{arm} stopped before the matched update budget")
        results[arm] = summarize(args.output / arm, recipe["warmup_updates"])
        torch.cuda.empty_cache()
    first = results["control"]["endpoint"]
    for arm in results.values():
        panel = arm["endpoint"]
        if (panel["validation_rows"] != first["validation_rows"] or panel["seed"] != first["seed"]
                or panel["prior_points"] != first["prior_points"] or arm["start"] != results["control"]["start"]):
            raise ValueError("Pilot arms did not use the same checkpoint and evaluation panels")
    result = dict(finished_utc=datetime.now(timezone.utc).isoformat(), recipe=recipe,
                  comparisons=compare(results, recipe["max_overhead_fraction"]), arms=results)
    write_json(args.output / "comparison.json", result)
    print(json.dumps(result["comparisons"], indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("config", "source-dir", "resume-expanded-from", "output", "pilot"):
        parser.add_argument("--" + option, type=Path, required=True)
    parser.add_argument("--resume-sha256", required=True)
    # Keep the shared training entry's arguments independent per arm.
    args = parser.parse_args()
    main(args)

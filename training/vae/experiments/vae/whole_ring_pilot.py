"""Matched whole-ring vs protected whole-ring training on an allocated V100."""

import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean
import time

import torch

from experiments.vae.attention_next_leg import run
from experiments.vae.direct_motif_pilot import read_events, summarize
from experiments.vae.whole_ring_protocol import WholeRingProtocol, paired_changes, save_draws
from latentmol.evaluation.evaluate import load_model
from latentmol.experiments import write_json
from latentmol.training.projected_continuation import projected_update


def read_model(receipt, expected=None):
    path = Path(receipt["checkpoint"])
    with path.open("rb") as handle:
        digest = hashlib.file_digest(handle, "sha256").hexdigest()
    if digest != receipt["sha256"] or (expected and digest != expected):
        raise ValueError("Invalid checkpoint digest")
    net, _ = load_model(path, "cuda")
    return net.eval()


def benchmark(args):
    recipe = json.loads(args.pilot.read_text())
    receipt = json.loads((args.resume_expanded_from / "latest.json").read_text())
    args.output.mkdir(parents=True, exist_ok=False)
    start = read_model(receipt, args.resume_sha256)
    t0 = time.monotonic()
    protocol = WholeRingProtocol(start, recipe["replay"])
    prep = time.monotonic() - t0
    write_json(args.output / "banks.json", dict(seconds=prep, counts=protocol.counts, policy=protocol.policy))
    del start
    torch.cuda.empty_cache()
    results = {}
    control_draws = None
    for arm in recipe["order"]:
        directory = args.output / arm
        arm_args = argparse.Namespace(**(vars(args) | {"output": directory}))
        pilot = dict(direct_motif=None, whole_ring={"arm": arm, **recipe["replay"]}, updates=recipe["updates"],
                     wall_seconds=recipe["arm_seconds"], panel=recipe["panel"])

        def update(config, model, reference, optimizer, hard, training, composition, teacher, generators,
                   index, epoch, microbatch):
            extra = protocol.auxiliary(arm, model, index - receipt["updates"])
            return projected_update(config, model, reference, optimizer, hard, training, composition,
                                    teacher, generators, index, epoch, microbatch, auxiliary_before_clip=extra)

        report = run(arm_args, pilot=pilot, update_fn=update)
        if report["segment_updates"] != recipe["updates"] or report["updates"] != receipt["updates"] + recipe["updates"]:
            raise RuntimeError("Incomplete matched training arm")
        rows = read_events(directory / "training.jsonl")
        panels = read_events(directory / "quality-panel.jsonl")
        if arm == "control":
            baseline = panels[0]
        elif panels[0] != baseline:
            raise RuntimeError("Starting panels differ across matched arms")
        endpoint = panels[-1]
        panel = json.loads((directory / "fork.json").read_text())["quality_panel"]
        model = read_model(report["latest"])
        draws = save_draws(model, protocol, panel["seed"], panel["prior_points"],
                           panel["batch_size"], directory / "paired-draws.json")
        if (sum(r["valid"] for r in draws["categorical"]) != endpoint["prior_categorical_motifs"]["valid"]
                or sum(r["smiles"] is not None for r in draws["argmax"]) != endpoint["prior_valid"]):
            raise RuntimeError("Paired replay disagrees with the training endpoint")
        if arm == "control":
            control_draws = draws
        aux = [event["auxiliary"] for event in rows if "auxiliary" in event]
        if arm != "control" and not sum(e["sites"] for e in aux):
            raise RuntimeError("No active ring targets during treatment")
        summary = summarize(directory, recipe["warmup_updates"])
        summary.update(paired=paired_changes(control_draws, draws),
                       sites=sum(e["sites"] for e in aux), inspected=sum(e["inspected"] for e in aux),
                       heldout_completed=sum(r["completed"] for r in draws["heldout_sites"]),
                       heldout_sites=len(draws["heldout_sites"]), all_updates_seconds=mean(r["seconds"] for r in rows))
        results[arm] = summary
        write_json(directory / "ring-results.json", summary)
        del model
        torch.cuda.empty_cache()
    control = results["control"]
    base = control["endpoint"]
    checks = {}
    for arm in recipe["order"][1:]:
        res = results[arm]
        panel = res["endpoint"]
        ratio = res["seconds_per_update"] / control["seconds_per_update"]
        current = panel["prior_categorical_motifs"]
        baseline = base["prior_categorical_motifs"]
        flags = dict(runtime=ratio <= 1 + recipe["max_overhead_fraction"],
                     motif_gain=current["distinct_valid_aromatic"] > baseline["distinct_valid_aromatic"],
                     categorical_validity=current["valid"] >= baseline["valid"],
                     argmax_validity=panel["prior_valid"] >= base["prior_valid"],
                     exact_reconstruction=panel["reconstruction_exact"] >= base["reconstruction_exact"])
        checks[arm] = dict(overhead_fraction=ratio - 1, checks=flags, passed=all(flags.values()),
                           overhead_including_bank_once=(res["all_updates_seconds"] + prep / recipe["updates"])
                           / control["all_updates_seconds"] - 1)
    write_json(args.output / "comparison.json", dict(recipe=recipe, checkpoint=receipt, banks=protocol.counts,
               preparation_seconds=prep, checks=checks, arms=results))
    print(json.dumps(checks), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("config", "source-dir", "resume-expanded-from", "output", "pilot"):
        parser.add_argument("--" + option, type=Path, required=True)
    parser.add_argument("--resume-sha256", required=True)
    benchmark(parser.parse_args())

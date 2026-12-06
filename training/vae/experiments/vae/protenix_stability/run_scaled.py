"""Run call-budget matched clipping and Adam experiments on a frozen molecular latent."""

import argparse
from dataclasses import asdict, replace
from functools import partial
import hashlib
import json
import math
import os
from pathlib import Path
import time

import torch

from latentmol.design.latent_protenix import LatentDesignConfig, choose_active
from latentmol.evaluation.evaluate import load_model
from latentmol.experiments import file_sha256, write_json
from latentmol.guidance.mosaic_protenix import MosaicProtenixScorer
from latentmol.trajectory_io import create_trace, read_trace

from .optimizer import run_arm
from .scaled_rescore import rescore_hard_edits
from .scaling import ScalingConfig


def _check_start(observed, reference):
    """A seed defines one molecule and native objective shared by every arm."""
    if observed["valid"] != reference["valid"] or observed["smiles"] != reference["smiles"]:
        raise ValueError("Matched arms produced different initial hard graphs")
    for key in ("contact", "total"):
        if not math.isclose(observed[key], reference[key], rel_tol=1e-5, abs_tol=1e-6):
            raise ValueError(f"Matched initial {key} changed: {observed[key]} vs {reference[key]}")


def _trajectory_diagnostics(path, budget, calls, window=50):
    """Track where spikes occur and whether smooth steps ever change a valid molecule.

    Windows use native call numbers, so checked arms pay for rejected trials.
    Changes refer to consecutive committed states, even across window boundaries.
    Relaxed-score improvements and hard-graph rescores are reported separately.
    """
    rows = list(read_trace(path))
    if [row["call"] for row in rows] != list(range(1, calls + 1)) or calls > budget:
        raise ValueError("Unexpected count of native optimizer calls")
    selected = [row for row in rows if row["committed"]]
    initial = selected[0]
    moves = []
    last = initial
    for state in selected[1:]:
        delta = state["contact"] - last["contact"]
        moves.append((state["call"], delta, last["valid"] and state["valid"]
                      and last["smiles"] == state["smiles"]))
        last = state

    periods = []
    for lo in range(1, budget + 1, window):
        hi = min(budget, lo + window - 1)
        states = [row for row in selected if lo <= row["call"] <= hi]
        changes = [change for call, change, _ in moves if lo <= call <= hi]
        periods.append(dict(first_call=lo, last_call=hi,
                            calls_made=max(0, min(hi, calls) - lo + 1),
                            committed_updates=len(changes),
                            valid_states=sum(row["valid"] for row in states),
                            largest_contact_increase=max([0.0, *changes]) if changes else None,
                            best_valid_relaxed_contact=min(
                                (row["contact"] for row in states if row["valid"]), default=None)))
    new_valid = [row for row in selected if row["valid"] and row["smiles"] != initial["smiles"]]
    worst = max((move for move in moves if move[1] > 0), key=lambda move: move[1], default=None)
    predicted_improvements = [row for row in selected[1:] if row["predicted_change"]["contact"] < -1e-7]
    uphill = [move for move in moves if move[1] > 1e-7]
    prediction_errors = sorted(abs(row["actual_minus_predicted"]["contact"]) for row in selected[1:])
    return dict(
        windows=periods,
        valid_state_fraction=sum(row["valid"] for row in selected) / len(selected),
        upswing_count=len(uphill),
        upswings_with_unchanged_valid_molecule=sum(same for _, _, same in uphill),
        predicted_contact_decreases=len(predicted_improvements),
        predicted_contact_decreases_that_went_uphill=sum(
            row["loss_change"]["contact"] > 1e-7 for row in predicted_improvements),
        p95_absolute_contact_linearization_error=(
            prediction_errors[int(.95 * (len(prediction_errors) - 1))] if prediction_errors else None),
        committed_repair_target_changes=sum(row["target_changed"] for row in selected[1:]),
        first_new_valid_molecule_call=new_valid[0]["call"] if new_valid else None,
        distinct_new_valid_with_improved_relaxed_contact=len({
            row["smiles"] for row in new_valid if row["contact"] < initial["contact"] - 1e-7
        }),
        largest_uphill_contact_move=(dict(call=worst[0], increase=worst[1],
                                          same_valid_molecule=worst[2]) if worst else None),
    )


def _matched_arms(model, scorer, settings, design, start, seed, output, summary):
    optimum_budget = settings["native_calls_per_arm"]
    scaling = ScalingConfig(**settings["scaling"])
    reference = None
    hard_baseline = None
    arms = settings["arms"]
    if settings.get("counterbalance_arms") and settings["seeds"].index(seed) % 2:
        arms = list(reversed(arms))
    for arm in arms:
        name = arm["name"]
        arm_design = replace(design, seed=seed, **{
            key: arm[key] for key in ("learning_rate", "max_step_norm") if key in arm
        })
        summary["active"] = dict(seed=seed, arm=name, phase="optimization")
        write_json(output / "summary.json", summary)
        print(f"Seed {seed}, arm {name}", flush=True)
        log_path = output / f"seed-{seed}-{name}.jsonl.gz"
        guard = None
        if "probability_guard" in arm:
            from .probability_guard import guard_step

            guard = partial(guard_step, policy=arm["probability_guard"], limit=settings["probability_limit"])
        with create_trace(log_path) as log:
            result = run_arm(model, scorer, arm_design, start, arm["mode"], budget=optimum_budget,
                             seed=seed, log=log, scaling=scaling, step_guard=guard)
        if reference is None:
            reference = result["initial"]
        _check_start(result["initial"], reference)
        result["trajectory"] = _trajectory_diagnostics(log_path, optimum_budget, result["calls"])
        summary["arms"].append(dict(seed=seed, arm=name, design=asdict(arm_design), result=result))
        summary["active"]["phase"] = "hard_rescore"
        write_json(output / "summary.json", summary)
        result["hard_rescore"] = rescore_hard_edits(
            model, scorer, arm_design, start, log_path, limit=settings["hard_rescore_edits_per_arm"])
        score = result["hard_rescore"]["initial"]["hard_contact"]
        if hard_baseline is None:
            hard_baseline = score
        if not math.isclose(score, hard_baseline, rel_tol=1e-5, abs_tol=1e-6):
            raise ValueError("Matched hard rescoring baseline changed")
        write_json(output / "summary.json", summary)


def run(args):
    started = time.monotonic()
    job = os.environ.get("LSB_JOBID", "")
    if not job.isdigit() or file_sha256(args.plan) != args.plan_sha256:
        raise ValueError("Require a matching sealed plan and scheduler allocation")
    plan = json.loads(args.plan.read_text())
    settings = json.loads(args.config.read_text())
    checksum = file_sha256(args.checkpoint)
    if checksum != plan["checkpoint_sha256"]:
        raise ValueError("Frozen checkpoint digest differs from the sealed plan")
    for field in ("config", "mosaic_config"):
        pinned = plan.get(field + "_sha256")
        if pinned and file_sha256(getattr(args, field)) != pinned:
            raise ValueError(f"{field} differs from the sealed plan")
    torch.set_num_threads(4)
    model, checkpoint = load_model(args.checkpoint, "cpu")
    model.eval().requires_grad_(False)
    update = checkpoint["continuation"]["updates"]
    if update != settings["checkpoint_update"]:
        raise ValueError("Unexpected checkpoint update")
    design = LatentDesignConfig(**settings["design"])
    native = json.loads(args.mosaic_config.read_text())
    output = args.output
    output.mkdir(parents=True, exist_ok=False)
    summary = dict(status="running", job_id=job, checkpoint=update, checkpoint_sha256=checksum,
                   config_sha256=file_sha256(args.config), native_config_sha256=file_sha256(args.mosaic_config),
                   target="BRD4/JQ1", settings=settings, starts=[], arms=[], active=None)
    write_json(output / "summary.json", summary)
    try:
        for seed in settings["seeds"]:
            with torch.no_grad():
                z = torch.randn((1, model.config.latent), generator=torch.Generator().manual_seed(seed))
                active = choose_active(model.decode(z), model.spec, design.occupied_atoms)
            start = dict(latent=z, active=active)
            summary["active"] = dict(seed=seed, phase="native_startup")
            write_json(output / "summary.json", summary)
            with MosaicProtenixScorer(
                model.spec, active, command=[plan["mosaic_python"], "-m",
                                            "latentmol.guidance.mosaic_protenix_worker"],
                config=native, stderr_path=output / f"native-{seed}.log", startup_timeout=420, timeout=180,
            ) as scorer:
                summary["starts"].append(dict(seed=seed, active_slots=active.nonzero().flatten().tolist(),
                                              latent_sha256=hashlib.sha256(z.numpy().tobytes()).hexdigest(),
                                              native_identity=scorer.identity))
                marker = os.environ.get("DBMOL_LAUNCH_READY")
                if marker and not Path(marker).exists():
                    write_json(Path(marker), dict(status="models_and_inputs_ready", job_id=job,
                                                  nonce=os.environ["DBMOL_LAUNCH_NONCE"]))
                _matched_arms(model, scorer, settings, design, start, seed, output, summary)
        if any(parameter.grad is not None for parameter in model.parameters()):
            raise RuntimeError("Frozen VAE accumulated a parameter gradient")
        summary.update(status="completed", active=None)
    except Exception as error:
        summary.update(status="failed", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        summary["seconds"] = time.monotonic() - started
        write_json(output / "summary.json", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("plan", "config", "checkpoint", "mosaic-config", "output"):
        parser.add_argument(f"--{field}", type=Path, required=True)
    parser.add_argument("--plan-sha256", required=True)
    run(parser.parse_args())

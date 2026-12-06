"""Run the fixed-start Protenix learning-rate comparison in one allocation."""

import argparse
from dataclasses import replace
import json
import math
import os
from pathlib import Path
import time

import torch

from latentmol.design.latent_protenix import LatentDesignConfig, choose_active, run_design
from latentmol.evaluation.evaluate import load_model
from latentmol.experiments import file_sha256, write_json
from latentmol.guidance.mosaic_protenix import MosaicProtenixScorer

from .report import render


def run(args):
    started = time.monotonic()
    if not os.environ.get("LSB_JOBID", "").isdigit() or file_sha256(args.plan) != args.plan_sha256:
        raise ValueError("Require the allocated and authenticated GPU plan")
    plan = json.loads(args.plan.read_text())
    if file_sha256(args.checkpoint) != plan["checkpoint_sha256"]:
        raise ValueError("Frozen checkpoint differs from the pinned receipt")
    experiment = json.loads(args.config.read_text())
    rates = experiment["rates"]
    if (len(rates) != 10 or sorted(set(rates)) != rates or
            any(not math.isfinite(rate) or rate <= 0 for rate in rates)):
        raise ValueError("Expected ten distinct positive learning rates in increasing order")
    design = LatentDesignConfig(**experiment["design"])
    if design.updates != 500:
        raise ValueError("The matched sweep uses 500 updates per arm")
    native_config = json.loads(args.mosaic_config.read_text())
    torch.set_num_threads(4)
    model, checkpoint = load_model(args.checkpoint, "cpu")
    model.eval().requires_grad_(False)
    with torch.no_grad():
        point = torch.randn((1, model.config.latent), generator=torch.Generator().manual_seed(design.seed))
        active = choose_active(model.decode(point), model.spec, design.occupied_atoms)
    start = dict(latent=point, active=active, step=0, kind="shared_standard_normal",
                 provenance=dict(seed=design.seed))
    output = args.output
    output.mkdir(parents=True, exist_ok=False)
    manifest = dict(seed=design.seed, target="BRD4 / JQ1 fixed pose", job_id=os.environ["LSB_JOBID"],
                    checkpoint_update=checkpoint["continuation"]["updates"],
                    checkpoint_sha256=plan["checkpoint_sha256"], active_slots=active.nonzero().flatten().tolist(),
                    configuration=experiment, arms=[])
    for index, rate in enumerate(rates, 1):
        manifest["arms"].append(dict(rate=rate, path=f"arm-{index:02d}", status="pending"))
    write_json(output / "sweep.json", manifest)

    for arm in manifest["arms"]:
        remaining = plan["wall_seconds"] - (time.monotonic() - started)
        if remaining < 180:
            break
        folder = output / arm["path"]
        arm["status"] = "running"
        write_json(output / "sweep.json", manifest)

        def make_scorer(spec, slots):
            return MosaicProtenixScorer(spec, slots, command=[plan["mosaic_python"], "-m",
                "latentmol.guidance.mosaic_protenix_worker"], config=native_config,
                stderr_path=folder / "native.stderr.log", startup_timeout=420, timeout=180)

        print(f'LR {arm["rate"]} started', flush=True)
        try:
            result = run_design(model, make_scorer, replace(design, learning_rate=arm["rate"]), folder,
                                checkpoint_sha256=plan["checkpoint_sha256"], start_state=start,
                                wall_seconds=remaining,
                                native_metadata=dict(config_sha256=file_sha256(args.mosaic_config)))
        except (RuntimeError, ValueError, TimeoutError, OSError) as error:
            arm.update(status="failed", error=f"{type(error).__name__}: {error}")
            write_json(output / "sweep.json", manifest)
            print(f'LR {arm["rate"]} failed: {error}', flush=True)
            if not (folder / "arms" / "latent" / "metrics.jsonl").exists():
                break
            continue
        arm.update(status=result["status"], updates=result["completed_step"])
        write_json(output / "sweep.json", manifest)
        print(f'LR {arm["rate"]} {arm["status"]} at step {arm["updates"]}', flush=True)
        if result["status"] != "completed":
            break
    data = render(output, output / "index.html")
    for arm in data["arms"]:
        for series in ("total", "contact", "changed_target"):
            arm.pop(series)
    write_json(output / "summary.json", data)
    if any(arm["status"] != "completed" for arm in manifest["arms"]):
        raise RuntimeError("At least one arm did not reach 500 updates")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("plan", "config", "checkpoint", "mosaic-config", "output"):
        parser.add_argument(f"--{option}", type=Path, required=True)
    parser.add_argument("--plan-sha256", required=True)
    run(parser.parse_args())

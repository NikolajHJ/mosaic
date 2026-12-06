"""Run matched stability policies and replay representative Protenix loss spikes."""

import argparse
import json
import os
from pathlib import Path
import time

import torch

from latentmol.design.latent_protenix import LatentDesignConfig, choose_active
from latentmol.evaluation.evaluate import load_model
from latentmol.experiments import file_sha256, write_json
from latentmol.guidance.mosaic_protenix import MosaicProtenixScorer
from latentmol.trajectory_io import create_trace

from .direct import direct_control
from .optimizer import run_arm
from .replay import run_replay


def run(args):
    started = time.monotonic()
    job = os.environ.get("LSB_JOBID", "")
    if not job.isdigit() or file_sha256(args.plan) != args.plan_sha256:
        raise ValueError("Require the authenticated, allocated GPU plan")
    plan = json.loads(args.plan.read_text())
    if file_sha256(args.checkpoint) != plan["checkpoint_sha256"]:
        raise ValueError("The frozen VAE checkpoint digest differs")
    settings = json.loads(args.config.read_text())
    cases = json.loads(args.cases.read_text())
    native = json.loads(args.mosaic_config.read_text())
    design = LatentDesignConfig(**settings["design"])
    torch.set_num_threads(4)
    model, checkpoint = load_model(args.checkpoint, "cpu")
    model.requires_grad_(False)
    output = args.output
    output.mkdir(parents=True, exist_ok=False)
    summary = dict(job_id=job, checkpoint=checkpoint["continuation"]["updates"],
                   checkpoint_sha256=plan["checkpoint_sha256"], target="BRD4/JQ1", settings=settings,
                   arms=[], replay="pending")
    write_json(output / "summary.json", summary)
    marker = os.environ.get("DBMOL_LAUNCH_READY")

    for seed in settings["seeds"]:
        with torch.no_grad():
            z = torch.randn((1, model.config.latent), generator=torch.Generator().manual_seed(seed))
            active = choose_active(model.decode(z), model.spec, design.occupied_atoms)
        start = dict(latent=z, active=active)
        with MosaicProtenixScorer(model.spec, active, command=[plan["mosaic_python"], "-m",
                "latentmol.guidance.mosaic_protenix_worker"], config=native,
                stderr_path=output / f"native-{seed}.log", startup_timeout=420, timeout=180) as scorer:
            if marker and not Path(marker).exists():
                write_json(Path(marker), dict(status="models_and_inputs_ready", job_id=job,
                                              nonce=os.environ["DBMOL_LAUNCH_NONCE"]))
            if seed == settings["seeds"][0]:
                print("Replaying saved loss spikes", flush=True)
                run_replay(model, scorer, design, active, cases, output / "spikes.json")
                summary["replay"] = "completed"
                write_json(output / "summary.json", summary)
            for mode in settings["modes"]:
                print(f"Seed {seed} · {mode}", flush=True)
                with create_trace(output / f"seed-{seed}-{mode}.jsonl.gz") as log:
                    result = run_arm(model, scorer, design, start, mode,
                                     budget=settings["native_calls_per_arm"], seed=seed, log=log)
                summary["arms"].append(dict(seed=seed, arm=mode, result=result))
                write_json(output / "summary.json", summary)
            if seed == settings["direct_seed"]:
                print(f"Seed {seed} · direct relaxed logits", flush=True)
                decoder, direct_start, direct_design, calibration = direct_control(model, scorer, design, start)
                with create_trace(output / f"seed-{seed}-direct.jsonl.gz") as log:
                    result = run_arm(decoder, scorer, direct_design, direct_start, "fixed",
                                     budget=settings["native_calls_per_arm"], seed=seed, log=log)
                summary["arms"].append(dict(seed=seed, arm="direct", result=result, calibration=calibration))
                write_json(output / "summary.json", summary)
    if any(parameter.grad is not None for parameter in model.parameters()):
        raise RuntimeError("Frozen VAE accumulated a parameter gradient")
    summary.update(status="completed", seconds=time.monotonic() - started)
    write_json(output / "summary.json", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("plan", "config", "cases", "checkpoint", "mosaic-config", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--plan-sha256", required=True)
    run(parser.parse_args())

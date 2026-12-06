"""Launch a long replay of the LR 0.01 sweep arm using the sealed DTU plan."""

import argparse
import json
import os
from pathlib import Path
import time

import torch

from latentmol.design.latent_protenix import LatentDesignConfig, run_design
from latentmol.evaluation.evaluate import load_model
from latentmol.experiments import file_sha256
from latentmol.guidance.mosaic_protenix import MosaicProtenixScorer


def run(args):
    started = time.monotonic()
    if not os.environ.get("LSB_JOBID", "").isdigit() or file_sha256(args.plan) != args.plan_sha256:
        raise ValueError("Require an authenticated, allocated GPU plan")
    plan = json.loads(args.plan.read_text())
    checkpoint_sha = file_sha256(args.checkpoint)
    if checkpoint_sha != plan["checkpoint_sha256"]:
        raise ValueError("Frozen checkpoint SHA differs from the sealed plan")
    config = LatentDesignConfig.from_mapping(json.loads(args.config.read_text()))
    torch.set_num_threads(4)
    model, _ = load_model(args.checkpoint, "cpu")
    native_config = json.loads(args.mosaic_config.read_text())

    def scorer(spec, active):
        return MosaicProtenixScorer(spec, active,
            command=[plan["mosaic_python"], "-m", "latentmol.guidance.mosaic_protenix_worker"],
            config=native_config, stderr_path=args.output / "native.stderr.log",
            startup_timeout=420, timeout=180)

    result = run_design(model, scorer, config, args.output, checkpoint_sha256=checkpoint_sha,
                        wall_seconds=plan["wall_seconds"] - (time.monotonic() - started), resume=args.resume,
                        native_metadata=dict(config_sha256=file_sha256(args.mosaic_config)))
    print(json.dumps(dict(status=result["status"], updates=result["completed_step"],
                          elapsed_seconds=result["elapsed_seconds"])), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("plan", "config", "checkpoint", "mosaic-config", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--plan-sha256", required=True)
    parser.add_argument("--resume", type=Path)
    run(parser.parse_args())

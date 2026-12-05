"""Run a historical Tiny triplet or its matched Base Newton arm."""

import argparse
import base64
import gzip
import json
import os
import subprocess
import time
from pathlib import Path

import torch
from latentmol.chemistry import inspect_graph
from latentmol.design.latent_protenix import (
    LatentDesignConfig,
    _model_identity,
    evaluate_point,
    hard_from_graph,
)
from latentmol.evaluation.evaluate import load_model
from latentmol.experiments import file_sha256
from latentmol.graph_policy import graph_from_decoder

from .approximate import batch_scorer
from .cohort_step import METHODS, update
from .founder_panel import sample
from .one_update import NO_REPAIR
from .rescore_argmax import score_batch
from .timed_benchmark import TimedProtenix
from .trajectory import _observe, check_model, read_state


def persist(path, record):
    temp = path.with_suffix(".tmp")
    temp.write_bytes(
        gzip.compress(
            json.dumps(record, allow_nan=False, separators=(",", ":")).encode(),
            compresslevel=1,
        )
    )
    os.replace(temp, path)


def founder(model, config, index):
    first = config["seed_base"] + (index - 1) * config["draws_per_slot"]
    for seed in range(first, first + config["draws_per_slot"]):
        z, (atoms, charges, bonds) = sample(model, seed)
        smiles = inspect_graph(atoms, charges, bonds, model.spec).smiles
        if smiles:
            return seed, z, torch.from_numpy(atoms != 0), smiles
    raise RuntimeError(
        f"No valid founder in block {index}. Do not substitute a scored start."
    )


def run(args):
    start = time.monotonic()
    config = read_state(args.config)
    is_base = config.get("scorer") == "base"
    if "scorer" in config and not is_base:
        raise ValueError("Unsupported cohort scorer")
    methods = ("newton",) if is_base else METHODS
    index = int(os.environ["LSB_JOBINDEX"])
    if not 1 <= index <= config["seeds"]:
        raise ValueError("Unregistered array index")
    ref = read_state(args.reference)
    plan = read_state(args.plan)
    if (
        file_sha256(args.reference) != config["reference_sha"]
        or args.plan_sha256 != ref["plan"]
        or file_sha256(args.plan) != args.plan_sha256
        or file_sha256(args.checkpoint) != ref["checkpoint"]
    ):
        raise ValueError("Changed frozen inputs")
    torch.set_num_threads(4)
    model, ckpt = load_model(args.checkpoint, "cpu")
    model.eval().requires_grad_(False)
    if (
        ckpt["continuation"]["updates"] != 633116
        or model.config.latent != 256
        or _model_identity(model) != ref["vae"]
    ):
        raise ValueError("Unexpected decoder")
    design = LatentDesignConfig(**ref["design"])
    if (
        design.temperature_initial != 1
        or design.temperature_final != 1
        or design.noise_initial
    ):
        raise ValueError("Unexpected schedule")
    seed, z, mask, smiles = founder(model, config, index)
    root = args.output / f"slot-{index:03d}"
    root.mkdir(parents=True, exist_ok=False)
    path = root / "triplet.json.gz"
    record = {
        "config": config,
        "manifest": args.manifest,
        "index": index,
        "seed": seed,
        "job": os.environ["LSB_JOBID"],
        "slots": torch.where(mask)[0].tolist(),
        "arms": {m: [] for m in methods},
        "errors": {},
        "finished": False,
        "hardware": subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total,compute_mode",
                "--format=csv,noheader",
            ],
            text=True,
        ).strip(),
    }
    persist(path, record)
    cmd = [
        plan["mosaic_python"],
        "-m",
        __package__ + ".batch_native",
        "--batched-scalar-four",
    ]
    native = read_state(args.native)
    if is_base:
        from .model_assets import verify_base

        native.pop("expected_model_digest")
        native["cache_dir"] = config["cache_dir"]
        cmd = [plan["mosaic_python"], "-m", __package__ + ".base_native"]
    with TimedProtenix(
        model.spec,
        mask,
        command=cmd,
        config=native,
        stderr_path=root / "native.log",
        startup_timeout=480,
        timeout=900 if is_base else 300,
    ) as scorer:
        if is_base:
            verify_base(scorer.identity, ref["native"])
            record.update(native=scorer.identity, gpu_batch=1)
        elif scorer.identity != ref["native"]:
            raise ValueError("Changed pocket or scorer")

        @torch.no_grad()
        def graph(x):
            return graph_from_decoder(
                model.decode(torch.from_numpy(x[None])),
                model.spec,
                temperature=1.0,
                fixed_active=mask,
            )

        def center(x):
            result = evaluate_point(
                model,
                scorer,
                torch.from_numpy(x[None]),
                mask,
                design,
                0,
                target_bundle=NO_REPAIR,
            )
            return result["gradient"].flatten().numpy(), float(result["binding"])

        def probe(points):
            return batch_scorer(model, scorer, mask, points)

        def value(x):
            return float(scorer.value(graph(x)))

        def observe(x, step):
            g = graph(x)
            obs = _observe(g, None, mask, model.spec)
            soft, hard = score_batch(
                scorer, [g, hard_from_graph(g).to_relaxed(model.spec)]
            )
            return {
                "step": step,
                "soft": soft,
                "hard": hard,
                "valid": obs["valid"],
                "smiles": obs["smiles"],
                "reason": obs["failure_reason"],
                "latent": base64.b64encode(x.astype("<f4").tobytes()).decode(),
            }

        initial = observe(z, 0)
        if initial["smiles"] != smiles or not initial["valid"]:
            raise ValueError("Founder replay mismatch")
        record.update(founder=initial, setup_seconds=time.monotonic() - start)
        states = {m: (z, config["step_cap"]) for m in methods}
        persist(path, record)
        for i in range(1, config["updates"] + 1):
            for method in methods:
                if method in record["errors"]:
                    continue
                t = time.monotonic()
                try:
                    point, radius, info = update(
                        method, *states[method], config, center, probe, value
                    )
                    row = observe(point, i)
                    previous = record["arms"][method][-1] if i > 1 else initial
                    if abs(previous["soft"] - info["center"]) > 2e-5:
                        raise ValueError("Center replay mismatch")
                    if (
                        "trial_loss" in info
                        and abs(row["soft"] - info["trial_loss"]) > 2e-5
                    ):
                        raise ValueError("Trial replay mismatch")
                    row.update(info, seconds=time.monotonic() - t)
                    states[method] = point, radius
                    record["arms"][method].append(row)
                except FloatingPointError as error:
                    record["errors"][method] = f"Update {i}: {error}"
            persist(path, record)
        check_model(model, ref["vae"])
    record.update(
        finished=True, seconds=time.monotonic() - start, shutdown=scorer.shutdown_status
    )
    persist(path, record)
    if record["errors"]:
        raise RuntimeError(record["errors"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("plan", "checkpoint", "reference", "config", "native", "output"):
        parser.add_argument("--" + field, type=Path, required=True)
    parser.add_argument("--plan-sha256", required=True)
    parser.add_argument("--manifest", required=True)
    run(parser.parse_args())

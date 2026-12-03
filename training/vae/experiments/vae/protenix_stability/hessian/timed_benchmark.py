"""Compare committed relaxed losses at equal numbers of attempted updates."""

import argparse
import contextlib
import json
import math
import os
from pathlib import Path
import subprocess
import time

import numpy as np
import torch

from latentmol.design.latent_protenix import LatentDesignConfig, _model_identity
from latentmol.evaluation.evaluate import load_model
from latentmol.experiments import file_sha256, write_json
from latentmol.graph_policy import graph_from_decoder
from latentmol.guidance.mosaic_protenix import MosaicProtenixScorer

from .one_update import BLOCK_SHA, FOUNDER, SCALES, STEP
from .trajectory import check_model, initial_state, one_iteration, read_state


METHODS = ("rank16", "dense", "sgd", "lbfgs", "rank16-reuse")


class TimedProtenix(MosaicProtenixScorer):
    def value(self, graph):
        active = self.active
        arrays = dict(atoms=graph.atoms[0, active, 1:].tolist(), charges=graph.charges[0, active].tolist(),
                      bonds=graph.bonds[0, active][:, active].tolist())
        return self._rpc(dict(op="evaluate", arrays=arrays, value_only=True))["loss"]


def run(args):
    setup_start = time.monotonic()
    if (args.scorer == "joint") != (args.method == "paired"):
        raise ValueError("The joint objective uses a paired SGD and rank-16 run")
    plan = read_state(args.plan)
    expected_block, expected_smiles, seed = BLOCK_SHA, FOUNDER, 17
    if args.founder_index is not None:
        panel = read_state(args.founders)
        case = panel["cases"][args.founder_index - 1]
        if case["index"] != args.founder_index or case["block"] != args.block.name:
            raise ValueError("Changed founder panel or index")
        expected_block, expected_smiles, seed = case["block_sha256"], case["smiles"], case["seed"]
    alternative = args.method in ("lbfgs", "rank16-reuse")
    if alternative and (args.scorer != "protenix" or seed != 17 or args.batch_width != 4):
        raise ValueError("Alternative optimizer configuration differs from the matched controls")
    curvature = args.method in ("rank16", "dense", "rank16-reuse")
    if (file_sha256(args.plan) != args.plan_sha256 or file_sha256(args.checkpoint) != plan["checkpoint_sha256"]
            or file_sha256(args.block) != expected_block or args.updates < 1):
        raise ValueError("Invalid budget, founder or frozen checkpoint")
    torch.set_num_threads(4)
    model, checkpoint = load_model(args.checkpoint, "cpu")
    model.eval().requires_grad_(False)
    if checkpoint["continuation"]["updates"] != 633116 or model.config.latent != 256:
        raise ValueError("Unexpected reference checkpoint")
    before = _model_identity(model)
    design = LatentDesignConfig(**read_state(args.design)["design"])
    rates = read_state(args.rate_plan)["learning_rates"]
    direction_provider = None
    optimizer_settings = {}
    if alternative:
        from .timed_directions import LimitedMemoryBFGS, ReusedKrylov

        if args.method == "lbfgs":
            direction_provider = LimitedMemoryBFGS(rates["gradient"])
            optimizer_settings = dict(memory=direction_provider.memory, initial_scale=rates["gradient"])
            rates = dict(rates, gradient=1.)
        else:
            direction_provider = ReusedKrylov(rates["gradient"] / rates["hessian"], STEP)
            optimizer_settings = dict(refresh_interval=direction_provider.interval, early_refresh="rejected_ladder",
                                      complement_rate=rates["gradient"])
    with np.load(args.block, allow_pickle=False) as block:
        point = block["latent"][0].copy()
        labels = [block[k][0].copy() for k in ("atoms", "charges", "bonds_upper")]
        upper = (block["upper_left"].copy(), block["upper_right"].copy())
    active = torch.from_numpy(labels[0] != 0)
    if int(active.sum()) != 25 or point.shape != (256,) or not np.isfinite(point).all():
        raise ValueError("Changed founder mask or latent")

    args.output.mkdir(parents=True, exist_ok=False)
    if args.scorer == "joint":
        from .joint_benchmark import run_pair

        return run_pair(args, plan, model, design, rates, point, active, labels, upper,
                        expected_smiles, expected_block, seed, before)
    with contextlib.ExitStack() as stack:
        if args.scorer == "protenix":
            worker = TimedProtenix(model.spec, active,
                                  command=[plan["mosaic_python"], "-m", __package__ + ".batch_native", "--batched-scalar"],
                                  config=read_state(args.native), stderr_path=args.output / "native.log",
                                  startup_timeout=480, timeout=240)
            factor = 1.
        else:
            from .timed_nesso import TimedNesso
            reference = read_state(args.reference / "contract.json")
            source_state = read_state(args.reference / "founder.json")
            if reference["block"] != expected_block or reference["checkpoint"] != plan["checkpoint_sha256"] or source_state["latent"] != point.tolist():
                raise ValueError("Nesso calibration reference differs from the selected founder")
            norm = read_state(args.reference / "hessian/step-0001.json")["gradient_norm"]
            worker = TimedNesso(model, point, active, args.nesso_runtime, args.nesso_plan, args.output / "nesso", norm)
            factor = worker.factor
        scorer = stack.enter_context(worker)
        state = initial_state(model, design, scorer, point, active, labels, upper, expected_smiles=expected_smiles)
        write_json(args.output / "founder.json", state)

        @torch.no_grad()
        def trial(z, schedule):
            graph = graph_from_decoder(model.decode(torch.from_numpy(z[None])), model.spec,
                                       temperature=schedule["temperature"], fixed_active=active)
            value = float(scorer.value(graph))
            if not math.isfinite(value):
                raise FloatingPointError("Nonfinite objective in the loss-only trial")
            return dict(binding=value, chemistry=0., graph=graph, schedule=schedule)

        # Warm the exact call shapes used for gradients and trial scoring.
        warm = trial(point, {"temperature": 1.})["binding"]
        if not math.isclose(warm, state["contact"], abs_tol=5e-6, rel_tol=2e-5):
            raise ValueError("Trial scoring disagrees with the gradient path at the founder")
        if curvature and args.batch_width > 1:
            from .approximate import batch_scorer
            warm_batch = batch_scorer(model, scorer, active, [point] * args.batch_width)
            if any(not np.isfinite(g).all() or not math.isclose(f, warm, abs_tol=5e-6, rel_tol=2e-5)
                   for g, f in warm_batch):
                raise ValueError("Warm batch does not reproduce the founder score")
            if args.scorer == "nesso":
                scalar = scorer.founder_gradient.astype(np.float64)
                optimizer_settings["founder_batch_gradient_relative_error"] = [
                    float(np.linalg.norm(g - scalar) / np.linalg.norm(scalar)) for g, _ in warm_batch]
        hardware = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.total,compute_mode", "--format=csv,noheader"], text=True).strip()
        write_json(args.output / "contract.json", dict(
            job=os.environ["LSB_JOBID"], source=args.source_sha256, founder_sha256=expected_block, seed=seed,
            checkpoint=plan["checkpoint_sha256"], frozen_vae=before, hardware=hardware,
            scorer=args.scorer, worker=scorer.identity, method=args.method, budget_unit="attempted_updates",
            updates=args.updates, batch_width=args.batch_width if curvature else None,
            loss_scale=factor, learning_rates=rates, radius=design.max_step_norm, setup_seconds=time.monotonic()-setup_start,
            trajectory_file="steps.jsonl", first_order_trial="value_only", founder_loss=state["contact"]/factor,
            optimizer_settings=optimizer_settings, clipping=True, backtracking_scales=SCALES,
        ))
        arm = "hessian" if curvature else "gradient"
        proposal = "block-krylov16" if args.method == "rank16" else "damped"
        start = time.monotonic()
        with (args.output / "steps.jsonl").open("x", encoding="utf-8", buffering=1) as stream:
            for index in range(1, args.updates + 1):
                row = one_iteration(arm, state, index, model, scorer, active, design, args.output,
                                    rates=rates, hessian_proposal=proposal, batch_dense=args.method == "dense",
                                    evaluate_trials=trial, save_matrix=False, batch_width=args.batch_width,
                                    direction_provider=direction_provider)
                elapsed = time.monotonic() - start
                sample = dict(update=index, elapsed_seconds=elapsed, relaxed_loss=row["contact"]/factor,
                              valid=row["valid"], smiles=row["smiles"], accepted=row["accepted"],
                              seconds=row["seconds"], calls=row["calls"], clipped=row["clipped"],
                              scored_trials=len(row["trials"]))
                if alternative:
                    sample["diagnostics"] = row["diagnostics"]
                    sample["accepted_scale"] = next((t["scale"] for t in row["trials"] if t["accepted"]), None)
                if args.method == "rank16-reuse" and not row["accepted"]:
                    direction_provider.invalidate()
                stream.write(json.dumps(sample, separators=(",", ":"), allow_nan=False) + "\n")
                state = row
                if index == 1 or index % 25 == 0:
                    print(f"{args.scorer} {args.method} update {index}, {elapsed:.1f}s, "
                          f"loss {sample['relaxed_loss']:.8f}", flush=True)
        elapsed = time.monotonic() - start
        check_model(model, before)
    write_json(args.output / "finished.json", dict(updates=state["step"], accepted=state["accepted_updates"],
               elapsed_seconds=elapsed, relaxed_loss=state["contact"]/factor, native_shutdown=scorer.shutdown_status))


def run_with_batch_fallback(args):
    if not args.serial_on_batch_oom:
        return run(args)
    if (args.scorer, args.method, args.batch_width) != ("nesso", "rank16", 2):
        raise ValueError("Serial fallback requires paired Nesso rank-16 probes")
    try:
        return run(args)
    except RuntimeError as error:
        # A failed native request terminates the worker. Restart from the same
        # founder with a fresh worker and retain any partial batched trajectory.
        if not str(error).startswith("Nesso batch_gradient failed: OutOfMemoryError: CUDA out of memory"):
            raise
        write_json(args.output / "batch-oom.json", dict(reason=str(error), requested_width=2, retry_width=1))
    serial = argparse.Namespace(**vars(args))
    serial.output = args.output / "serial-retry"
    serial.batch_width = 1
    return run(serial)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("plan", "checkpoint", "design", "native", "block", "rate-plan", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--nesso-runtime", type=Path)
    parser.add_argument("--nesso-plan", type=Path)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--founders", type=Path)
    parser.add_argument("--founder-index", type=int, choices=(1, 2, 3))
    parser.add_argument("--plan-sha256", required=True)
    parser.add_argument("--source-sha256", required=True)
    parser.add_argument("--updates", type=int, default=100)
    parser.add_argument("--batch-width", type=int, choices=(1, 2, 4), default=4)
    parser.add_argument("--serial-on-batch-oom", action="store_true")
    parser.add_argument("--method", choices=(*METHODS, "paired"), required=True)
    parser.add_argument("--scorer", choices=("protenix", "nesso", "joint"), required=True)
    run_with_batch_fallback(parser.parse_args())

"""Measure one 256-coordinate Hessian update with the archived Protenix scorer."""

import argparse
import json
import os
from pathlib import Path
import socket
import subprocess
import time

START = time.perf_counter()

import numpy as np
import torch

from latentmol.design.latent_protenix import LatentDesignConfig, _model_identity, evaluate_point, hard_from_graph
from latentmol.evaluation.evaluate import load_model
from latentmol.experiments import file_sha256, write_json
from latentmol.guidance.mosaic_protenix import MosaicProtenixScorer
from experiments.vae.protenix_stability.replay import _observe
from .curvature import dense_hessian, newton_direction


STEP = .0025
NO_REPAIR = (None, {"status": "disabled_for_relaxed_contact"})
SCALES = [2. ** -i for i in range(9)]
FOUNDER = "FC1CNCCCCCCCCC2CC3ON3N3CC4N1C24C31CO1"
BLOCK_SHA = "81a5ae7fa4050ecbf8a3217a6aeb81f03b0c6b11f8fca92800e77b7a7595f165"


def losses(value):
    c, r = float(value["binding"]), float(value["chemistry"])
    return dict(contact=c, chemistry=r, total=c + r * value["schedule"]["chemistry_weight"])


def run(args):
    job = os.environ["LSB_JOBID"]
    plan = json.loads(args.plan.read_bytes())
    if (file_sha256(args.plan) != args.plan_sha256 or file_sha256(args.block) != BLOCK_SHA
            or file_sha256(args.checkpoint) != plan["checkpoint_sha256"]):
        raise ValueError("Unexpected plan, saved latent block or checkpoint")
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4)
    model, ckpt = load_model(args.checkpoint, "cpu")
    model.eval().requires_grad_(False)
    if ckpt["continuation"]["updates"] != 633116:
        raise ValueError("Wrong VAE checkpoint update")
    before = _model_identity(model)
    design = LatentDesignConfig(**json.loads(args.design.read_bytes())["design"])
    with np.load(args.block, allow_pickle=False) as data:
        if data["steps"][0] != 0:
            raise ValueError("Expected saved sweep founder at step zero")
        z = data["latent"][0].copy()
        atoms, charges, bonds = [data[k][0].copy() for k in ("atoms", "charges", "bonds_upper")]
        tri = (data["upper_left"].copy(), data["upper_right"].copy())
    if z.shape != (256,) or z.dtype != np.float32 or not np.isfinite(z).all():
        raise ValueError("Expected a 256-coordinate FP32 latent")
    active = torch.from_numpy(atoms != 0)
    if int(active.sum()) != 25:
        raise ValueError("Expected 25 saved occupied slots")
    native = json.loads(args.native.read_bytes())
    hardware = subprocess.check_output(["nvidia-smi", "--query-gpu=index,uuid,name,memory.total,compute_mode",
                                        "--format=csv,noheader"], text=True).splitlines()
    timings, counts = {}, dict(center=0, probes=0, trials=0, hard=0)
    summary = dict(job=job, host=socket.gethostname(), hardware=hardware,
                   visible_devices=os.environ["CUDA_VISIBLE_DEVICES"], queue=os.environ.get("LSB_QUEUE"),
                   block=str(args.block), block_sha256=BLOCK_SHA, checkpoint_sha256=plan["checkpoint_sha256"],
                   decoder_sha256=before, settings=dict(seed=17, model_key=native["model_key"],
                   active=active.nonzero().flatten().tolist(), design=json.loads(args.design.read_bytes())["design"],
                   coordinate_step=STEP, trust_radius=design.max_step_norm, scales=SCALES),
                   counts=counts, seconds=timings, trials=[])
    with MosaicProtenixScorer(model.spec, active, command=[plan["mosaic_python"], "-m",
            "latentmol.guidance.mosaic_protenix_worker"], config=native,
            stderr_path=out / "native.log", startup_timeout=420, timeout=300) as scorer:
        summary.update(native_identity=scorer.identity, devices=scorer.devices)
        start_update = time.perf_counter()
        timings["setup_including_imports"] = start_update - START

        def evaluate(point, phase, target=None):
            counts[phase] += 1
            return evaluate_point(model, scorer, torch.from_numpy(point).reshape(1, 256), active,
                                  design, 0, target_bundle=target)

        center = evaluate(z, "center")
        target = center["target_bundle"]
        hard = hard_from_graph(center["graph"])
        if not all(np.array_equal(a, b) for a, b in zip((hard.atoms[0].numpy(), hard.charges[0].numpy(),
                        hard.bonds[0].numpy()[tri]), (atoms, charges, bonds))):
            raise ValueError("Replayed founder labels differ from saved state")
        summary["center"] = dict(**losses(center), **_observe(center["graph"], None, active, model.spec),
                                 repair=center["repair"], native_aux=center["native_aux"])
        if summary["center"]["smiles"] != FOUNDER:
            raise ValueError("Unexpected founder identity")
        gradient = center["gradient"].flatten().numpy().astype(np.float64)
        summary["gradient_norm"] = float(np.linalg.norm(gradient))
        build_start = time.perf_counter()
        timings["center_including_first_compile"] = build_start - start_update

        def probe(point):
            value = evaluate(point, "probes", target)
            return value["gradient"].flatten().numpy(), losses(value)["total"]

        def progress(n):
            if n % 16 == 0 or n == 1:
                print(f"Hessian columns {n}/256, {time.perf_counter() - build_start:.1f} s", flush=True)

        raw, probes = dense_hessian(z, probe, STEP, progress)
        solve_start = time.perf_counter()
        timings["construction"] = solve_start - build_start
        direction, matrix, spectrum, summary["curvature"] = newton_direction(raw, gradient, design.max_step_norm)
        fd_grad = np.diff(probes["probe_losses"], axis=1).ravel() / np.diff(probes["offsets"], axis=1).ravel()
        grad_norm = np.linalg.norm(gradient)
        summary["curvature"]["coordinate_loss_fd_relative_gradient_error"] = (
            float(np.linalg.norm(fd_grad - gradient) / grad_norm) if grad_norm else None)
        trials_start = time.perf_counter()
        timings["solve_and_diagnostics"] = trials_start - solve_start
        endpoint, end_z, accepted = center, z, False
        for scale in SCALES:
            trial_z = (z + scale * direction).astype(np.float32)
            delta = trial_z.astype(np.float64) - z
            if not np.any(delta):
                break
            trial = evaluate(trial_z, "trials", target)
            readout = _observe(trial["graph"], center["graph"], active, model.spec)
            total = losses(trial)
            actual = total["total"] - summary["center"]["total"]
            linear = float(gradient @ delta)
            predicted = float(linear + .5 * delta @ matrix @ delta)
            accepted = actual < -1e-7 and readout["valid"] and predicted < 0
            summary["trials"].append(dict(scale=scale, step_norm=float(np.linalg.norm(delta)),
                **total, **readout, linear=linear, predicted=predicted, actual=actual,
                actual_over_predicted=actual / predicted if predicted else None, accepted=accepted))
            if accepted:
                endpoint, end_z = trial, trial_z
                break
        end_update = time.perf_counter()
        timings["trials"] = end_update - trials_start
        timings["one_update_including_center"] = end_update - start_update
        summary["accepted"] = accepted
        summary["endpoint"] = dict(**losses(endpoint), **_observe(endpoint["graph"], center["graph"], active, model.spec))
        # Score each distinct slot-labelled hard graph once, even when SMILES coincide.
        cache, hard_scores = {}, []
        with torch.no_grad():
            for value in (center, endpoint):
                labels = hard_from_graph(value["graph"])
                key = tuple(getattr(labels, k).numpy().tobytes() for k in ("atoms", "charges", "bonds"))
                if key not in cache:
                    counts["hard"] += 1
                    cache[key] = float(scorer(labels.to_relaxed(model.spec))[0])
                hard_scores.append(cache[key])
        summary["hard_contacts"] = hard_scores
        timings["hard_readouts"] = time.perf_counter() - end_update
        np.savez_compressed(out / "update.npz", z=z, gradient=gradient, hessian_raw=raw,
                            hessian_symmetric=matrix, eigenvalues=spectrum, direction=direction,
                            endpoint=end_z, **probes)
    if _model_identity(model) != before or any(p.grad is not None or p.requires_grad for p in model.parameters()):
        raise RuntimeError("Frozen VAE changed")
    summary.update(status="completed", native_shutdown=scorer.shutdown_status, native_calls=sum(counts.values()))
    timings["process_through_validation"] = time.perf_counter() - START
    write_json(out / "summary.json", summary)
    print(json.dumps(dict(accepted=accepted, calls=counts, seconds=timings)), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("plan", "block", "checkpoint", "native", "design", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--plan-sha256", required=True)
    run(parser.parse_args())

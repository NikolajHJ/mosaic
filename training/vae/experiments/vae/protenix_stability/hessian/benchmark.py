"""Time native gradient batches and compare saved-center descent directions."""

import argparse
from functools import partial
from itertools import islice
import os
from pathlib import Path
import subprocess
import time

import numpy as np
import torch

from latentmol.design.latent_protenix import LatentDesignConfig, _model_identity, evaluate_point
from latentmol.evaluation.evaluate import load_model
from latentmol.experiments import file_sha256, write_json
from latentmol.graph_policy import graph_from_decoder
from latentmol.guidance.mosaic_protenix import MosaicProtenixScorer
from .approximate import cosine, damped, projected
from .curvature import dense_hessian
from .fixed_length import NO_REPAIR
from .one_update import BLOCK_SHA, STEP
from .trajectory import read_state


def batch_scorer(model, worker, active, points):
    inputs, features = [], []
    for point in points:
        z = torch.from_numpy(point[None]).requires_grad_(True)
        graph = graph_from_decoder(model.decode(z), model.spec, temperature=1., fixed_active=active)
        inputs.append(z)
        features.append((graph.atoms[0,active,1:], graph.charges[0,active], graph.bonds[0,active][:,active]))
    names = ("atoms", "charges", "bonds")
    result = worker._rpc(dict(op="evaluate", batch={name: torch.stack(values).detach().tolist()
                      for name, values in zip(names, zip(*features))}))
    output = []
    for i, (z, values) in enumerate(zip(inputs, features, strict=True)):
        derivatives = tuple(torch.as_tensor(result["gradients"][name][i], dtype=value.dtype)
                            for name,value in zip(names,values))
        g, = torch.autograd.grad(values, z, derivatives)
        output.append((g.detach().numpy().ravel(), result["losses"][i]))
    return output


def save(out, name, result):
    write_json(out / (name + ".json"), result)
    print(name, result, flush=True)


def run(args):
    start = time.monotonic()
    output = args.output
    output.mkdir(exist_ok=False)
    plan = read_state(args.plan)
    if (file_sha256(args.plan) != args.plan_sha256 or file_sha256(args.block) != BLOCK_SHA
            or file_sha256(args.checkpoint) != plan["checkpoint_sha256"]):
        raise ValueError("Benchmark inputs differ from the archived experiment")
    torch.set_num_threads(4)
    model, checkpoint = load_model(args.checkpoint, "cpu")
    model.eval().requires_grad_(False)
    if checkpoint["continuation"]["updates"] != 633116:
        raise ValueError("Wrong checkpoint")
    before = _model_identity(model)
    with np.load(args.block, allow_pickle=False) as block:
        active = torch.from_numpy(block["atoms"][0] != 0)
        founder = block["latent"][0].copy()
    if active.sum() != 25 or founder.shape != (256,):
        raise ValueError("Unexpected founder")
    design = LatentDesignConfig(**read_state(args.design)["design"])
    command = [plan["mosaic_python"], "-m", __package__ + ".batch_native"]

    def worker(name):
        return MosaicProtenixScorer(model.spec, active, command=command, config=read_state(args.native),
                                    stderr_path=output / (name + ".log"), startup_timeout=360, timeout=240)

    with worker("serial") as w:
        counts = {}
        def score(z, phase):
            counts[phase] = counts.get(phase, 0) + 1
            r = evaluate_point(model, w, torch.from_numpy(z[None]), active, design, 0, target_bundle=NO_REPAIR)
            return r["binding_gradient"].numpy().ravel(), float(r["binding"])

        save(output, "hardware", dict(job=os.environ["LSB_JOBID"], devices=w.devices, identity=w.identity,
             gpu=subprocess.check_output(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"], text=True).splitlines()))
        reference_gradient, _ = score(founder, "warmup")
        save(output, "setup", dict(seconds=time.monotonic()-start, native_calls=1))

        for step in (1, 8, 80):
            path = args.matrices / f"hessian-{step:04d}.npz"
            with np.load(path, allow_pickle=False) as saved:
                z, raw = saved["z"], saved["hessian_raw"]
                if step == 1 and not np.array_equal(z, founder):
                    raise ValueError("Saved matrix does not belong to the founder")
                if step == 1:
                    founder_matrix = raw
            gradient, loss = score(z, f"center-{step}")
            full = damped(raw, gradient)
            hvp_phase = f"hvp-{step}"
            def hvp(v):
                minus, plus = [(z + sign * STEP * v).astype(np.float32) for sign in (-1, 1)]
                return (score(plus, hvp_phase)[0].astype(float) - score(minus, hvp_phase)[0]) / ((plus.astype(float) - minus) @ v)
            methods = {"sgd": (-gradient, 0, 0.), "full_saved": (full, 512, None)}
            pivot = time.monotonic()
            for rank, direction in projected(gradient.astype(float), hvp):
                methods[f"k{rank}"] = (direction, counts[hvp_phase], time.monotonic()-pivot)
            comparison = {}
            for method, (direction, probes, seconds) in methods.items():
                unit = direction / np.linalg.norm(direction)
                trial = {}
                for length in (.01, .05, .125):
                    point = (z + length * unit).astype(np.float32)
                    _, end = score(point, f"endpoints-{step}")
                    trial[str(length)] = dict(displacement=float(np.linalg.norm(point.astype(float)-z)), delta=end-loss)
                comparison[method] = dict(cosine=cosine(direction, full), probes=probes, seconds=seconds, trials=trial)
            save(output, f"center-{step:04d}", dict(loss=loss, comparison=comparison,
                 calls={k:v for k,v in counts.items() if k.endswith(f"-{step}")}))

        t = time.monotonic()
        serial, reference = dense_hessian(founder, partial(score, phase="serial_build"), STEP)
        elapsed = time.monotonic()-t
        np.savez_compressed(output / "serial.npz", raw=serial, **reference)
        save(output, "serial", dict(seconds=elapsed, probes=counts["serial_build"],
             archive_relative_error=float(np.linalg.norm(serial - founder_matrix) / np.linalg.norm(serial))))
        for width in (2,4):
            try:
                t = time.monotonic()
                batch_scorer(model, w, active, [founder]*width)
                compile_seconds = time.monotonic()-t
                t = time.monotonic()
                def chunks(points):
                    while group := list(islice(points, width)):
                        yield from batch_scorer(model, w, active, group)
                raw, probes = dense_hessian(founder, score, STEP, evaluate_many=chunks)
                elapsed_batch = time.monotonic()-t
                save(output, f"batch-{width}", dict(seconds=elapsed_batch, first_batch_seconds=compile_seconds,
                    probes=512, speedup=elapsed/elapsed_batch,
                    maximum_probe_loss_error=float(np.max(np.abs(probes["probe_losses"]-reference["probe_losses"]))),
                    relative_probe_gradient_error=float(np.linalg.norm(probes["probe_gradients"]-reference["probe_gradients"]) /
                                                        np.linalg.norm(reference["probe_gradients"])),
                    relative_matrix_error=float(np.linalg.norm(raw-serial) / np.linalg.norm(serial)),
                    direction_cosine=cosine(damped(raw, reference_gradient), damped(serial, reference_gradient))))
                np.savez_compressed(output / f"batch-{width}.npz", raw=raw, **probes)
            except (RuntimeError, TimeoutError, EOFError) as exc:
                save(output, f"batch-{width}-failed", dict(error=str(exc), seconds=time.monotonic()-t))
                break
    if _model_identity(model) != before:
        raise RuntimeError("Frozen VAE changed")
    save(output, "finished", dict(seconds=time.monotonic()-start, serial_calls=counts, native_shutdown=w.shutdown_status))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("plan", "block", "checkpoint", "native", "design", "output", "matrices"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--plan-sha256", required=True)
    run(parser.parse_args())

"""Compare warm, cooled, mixed and one-hot native inputs at identical saved latents."""

import argparse
from contextlib import ExitStack
import math
import os
from pathlib import Path
import subprocess
import time

import numpy as np
import torch

from latentmol.design.latent_protenix import _model_identity, hard_from_graph
from latentmol.evaluation.evaluate import load_model
from latentmol.experiments import file_sha256, write_json
from latentmol.graph_policy import graph_from_decoder
from latentmol.guidance.mosaic_protenix import MosaicProtenixScorer
from latentmol.representation import RelaxedGraph

from .trajectory import check_model, read_state


def measure(model, scorer, active, state):
    z = torch.tensor([state["latent"]], dtype=torch.float32, requires_grad=True)
    decoded = model.decode(z)
    warm, cold = (graph_from_decoder(decoded, model.spec, temperature=t, fixed_active=active) for t in (1., .35))
    fields = ("atoms", "charges", "bonds")
    mixed = RelaxedGraph(*(torch.lerp(getattr(cold, k), getattr(warm, k), .1) for k in fields))
    labels = hard_from_graph(warm)
    for graph in (cold, mixed):
        test = hard_from_graph(graph)
        if any(not torch.equal(getattr(labels, k), getattr(test, k)) for k in fields):
            raise ValueError("Hard graph changed during fixed-latent replay")
    graphs = (warm, cold, mixed, labels.to_relaxed(model.spec))
    values = [(g.atoms[0, active, 1:], g.charges[0, active], g.bonds[0, active][:, active]) for g in graphs]
    request = {k: torch.stack(v).detach().tolist() for k, v in zip(fields, zip(*values))}
    reply = scorer._rpc(dict(op="evaluate", batch=request))
    scores = reply["losses"]
    if len(scores) != 4 or not np.isfinite(scores).all() or not math.isclose(scores[0], state["contact"], abs_tol=2e-5):
        raise ValueError("Native replay differs from saved warm contact")
    point = dict(valid=state["valid"], hard=scores[3])
    for i, key in enumerate(("warm", "cold", "mixed")):
        derivatives = tuple(torch.as_tensor(reply["gradients"][k][i], dtype=v.dtype) for k, v in zip(fields, values[i]))
        g, = torch.autograd.grad(values[i], z, derivatives, retain_graph=i < 2)
        g = g.flatten().detach().double()
        if not bool(torch.isfinite(g).all()):
            raise FloatingPointError("Nonfinite latent gradient")
        if i == 0:
            baseline = g
        scale = float(g.norm() * baseline.norm())
        point[key] = dict(contact=scores[i], gap=scores[3]-scores[i], gradient_norm=float(g.norm()),
                          cosine_to_warm=float(g @ baseline) / scale if scale else None)
    return point


def main(args):
    started = time.monotonic()
    job = os.environ["LSB_JOBID"]
    raw_plan = read_state(args.plan)
    if file_sha256(args.plan) != args.plan_sha256 or file_sha256(args.checkpoint) != raw_plan["checkpoint_sha256"]:
        raise ValueError("Reference assets changed")
    torch.set_num_threads(4)
    model, ckpt = load_model(args.checkpoint, "cpu")
    model.eval().requires_grad_(False)
    identity = _model_identity(model)
    if ckpt["continuation"]["updates"] != 633116:
        raise ValueError("Wrong checkpoint")
    hardware = subprocess.check_output(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], text=True).strip()
    args.output.mkdir(parents=True, exist_ok=False)
    scorer = None
    with ExitStack() as stack:
        for seed, ref, block in args.case:
            ref, block = Path(ref), Path(block)
            c = read_state(ref / "contract.json")
            if (c["checkpoint"] != raw_plan["checkpoint_sha256"] or c["vae"] != identity or c["plan"] != args.plan_sha256
                    or c["block"] != file_sha256(block) or int(seed) != c.get("initialization_seed", c["design"]["seed"])):
                raise ValueError("Archived trajectory identity mismatch")
            with np.load(block) as data:
                active = torch.from_numpy(data["atoms"][0] != 0)
            if int(active.sum()) != 25:
                raise ValueError("Wrong occupied slot count")
            if scorer is None:
                scorer = stack.enter_context(MosaicProtenixScorer(model.spec, active,
                    command=[raw_plan["mosaic_python"], "-m", __package__ + ".batch_native", "--batched-scalar-four"],
                    config=read_state(args.native), stderr_path=args.output / "native.log", startup_timeout=480, timeout=300))
            if scorer.identity != c["native"]:
                raise ValueError("Reference scorer identity changed")
            for step in range(0, 101, 10):
                source = ref / ("founder.json" if step == 0 else f"hessian/step-{step:04d}.json")
                state = read_state(source)
                point = measure(model, scorer, active, state)
                write_json(args.output / f"seed-{seed}-step-{step:04d}.json",
                           dict(seed=int(seed), step=step, sha256=file_sha256(source), **point))
            print("Scored warm, cold, mixed and one-hot inputs for seed", seed, flush=True)
    check_model(model, identity)
    write_json(args.output / "finished.json", dict(job=job, hardware=hardware, seconds=time.monotonic()-started,
               native_batches=11*len(args.case), case_count=len(args.case)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("plan", "checkpoint", "native", "output"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--plan-sha256", required=True)
    parser.add_argument("--case", nargs=3, action="append", required=True)
    main(parser.parse_args())

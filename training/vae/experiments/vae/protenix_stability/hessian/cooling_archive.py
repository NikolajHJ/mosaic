"""Measure input hardening and local softmax sensitivity on saved rank-16 paths."""

import argparse
import os
from pathlib import Path
import time

import numpy as np
import torch

from latentmol.design.latent_protenix import _model_identity, hard_from_graph
from latentmol.evaluation.evaluate import load_model
from latentmol.experiments import file_sha256, write_json
from latentmol.graph_policy import graph_from_decoder

from .cooling_pilot import feature_errors
from .trajectory import check_model, read_state


def element_sensitivity(graph, active, temperature):
    p = graph.atoms[0, active, 1:].double()
    jacobian = (torch.diag_embed(p) - p[:, :, None] * p[:, None, :]) / temperature
    sensitivity = torch.linalg.matrix_norm(jacobian)
    return dict(element_jacobian_median=sensitivity.median().item(), element_jacobian_max=sensitivity.max().item())


@torch.no_grad()
def main(args):
    start = time.monotonic()
    job = os.environ["LSB_JOBID"]
    torch.set_num_threads(2)
    checkpoint_hash = file_sha256(args.checkpoint)
    model, ckpt = load_model(args.checkpoint, "cpu")
    model.eval().requires_grad_(False)
    if ckpt["continuation"]["updates"] != 633116:
        raise ValueError("Unexpected checkpoint")
    identity = _model_identity(model)
    args.output.mkdir(parents=True, exist_ok=False)
    rows = []
    for seed, ref, block in args.case:
        ref, block = Path(ref), Path(block)
        contract = read_state(ref / "contract.json")
        if (contract["checkpoint"] != checkpoint_hash or contract["vae"] != identity
                or contract["block"] != file_sha256(block)
                or contract.get("initialization_seed", contract["design"]["seed"]) != int(seed)):
            raise ValueError("Source mismatch for seed " + seed)
        with np.load(block) as data:
            active = torch.from_numpy(data["atoms"][0] != 0)
        if int(active.sum()) != 25:
            raise ValueError("Wrong number of occupied slots")
        for step in range(0, 101, 10):
            source = ref / ("founder.json" if step == 0 else f"hessian/step-{step:04d}.json")
            state = read_state(source)
            decoded = model.decode(torch.tensor(state["latent"], dtype=torch.float32).reshape(1, 256))
            for temperature in (1., .7, .5, .35, .2):
                graph = graph_from_decoder(decoded, model.spec, temperature=temperature, fixed_active=active)
                hard = hard_from_graph(graph)
                if temperature == 1.:
                    warm = hard
                if any(not torch.equal(getattr(warm, k), getattr(hard, k)) for k in ("atoms","charges","bonds")):
                    raise ValueError("Hard graph changed during fixed-latent cooling")
                metrics = feature_errors(graph, hard.to_relaxed(model.spec), active, model.spec)
                metrics.update(element_sensitivity(graph, active, temperature))
                if not np.isfinite(list(metrics.values())).all():
                    raise FloatingPointError("Nonfinite decoder diagnostic")
                rows.append(dict(seed=int(seed), step=step, temperature=temperature, **metrics))
    check_model(model, identity)
    write_json(args.output / "input-screen.json", dict(job=job, checkpoint=checkpoint_hash,
               seconds=time.monotonic()-start, rows=rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", nargs=3, action="append", required=True, metavar=("SEED", "TRAJECTORY", "BLOCK"))
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    main(parser.parse_args())

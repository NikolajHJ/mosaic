"""Score the fixed-slot, one-hot decodes of archived optimization states."""

import argparse
import hashlib
import math
import os
from pathlib import Path
import subprocess
import time

import numpy as np
import torch

from latentmol.design.latent_protenix import LatentDesignConfig, _model_identity, hard_from_graph
from latentmol.evaluation.evaluate import load_model
from latentmol.experiments import file_sha256, write_json
from latentmol.graph_policy import graph_from_decoder
from latentmol.guidance.mosaic_protenix import MosaicProtenixScorer

from .trajectory import check_model, read_state


def score_batch(scorer, graphs, active=None):
    if active is None:
        active = scorer.active
    inputs = [
        dict(atoms=g.atoms[0, active, 1:].tolist(), charges=g.charges[0, active].tolist(),
             bonds=g.bonds[0, active][:, active].tolist())
        for g in graphs
    ]
    inputs.extend([inputs[-1]] * (4 - len(inputs)))
    scores = scorer._rpc(dict(op="evaluate", value_only=True, batch={
        name: [item[name] for item in inputs] for name in inputs[0]
    }))["losses"]
    if len(scores) != 4 or not all(math.isfinite(x) for x in scores):
        raise FloatingPointError("Invalid native scores for saved graphs")
    return scores[:len(graphs)]


@torch.no_grad()
def rescore_case(args, model, identity, plan, hardware, label, reference, block):
    start = time.monotonic()
    contract = read_state(reference / "contract.json")
    founder = read_state(reference / "founder.json")
    if (contract["checkpoint"] != plan["checkpoint_sha256"] or contract["vae"] != identity
            or contract["plan"] != args.plan_sha256 or contract["block"] != file_sha256(block)
            or contract["objective"] != "relaxed_contact_only" or contract["native_batch_width"] != 4):
        raise ValueError(f"{label} differs from the frozen reference")
    design = LatentDesignConfig(**contract["design"])
    if design.temperature_initial != design.temperature_final:
        raise ValueError("This replay requires a constant decoder temperature")
    with np.load(block, allow_pickle=False) as data:
        active = torch.from_numpy(data["atoms"][0] != 0)
        if active.sum().item() != 25 or founder["latent"] != data["latent"][0].tolist():
            raise ValueError(f"{label} differs from the saved initial state or mask")

    def decode(state):
        z = torch.tensor(state["latent"], dtype=torch.float32)
        if z.shape != (256,) or not bool(torch.isfinite(z).all()):
            raise ValueError("Invalid saved latent")
        return graph_from_decoder(model.decode(z[None]), model.spec,
                                  temperature=design.temperature_initial, fixed_active=active)

    rows = {}
    hard_graphs = {}
    relaxed_checks = [(decode(founder), founder["contact"])]
    for arm in contract["arms"]:
        rows[arm] = []
        for step in range(1, contract["updates"] + 1):
            saved = reference / arm / f"step-{step:04d}.json"
            state = read_state(saved)
            if state["step"] != step or state["arm"] != arm or not math.isfinite(state["contact"]):
                raise ValueError(f"Invalid record {saved}")
            graph = decode(state)
            if step in (contract["updates"] // 2, contract["updates"]):
                relaxed_checks.append((graph, state["contact"]))
            hard = hard_from_graph(graph)
            key = hashlib.sha256(b"".join(v.numpy().tobytes() for v in (hard.atoms, hard.charges, hard.bonds))).hexdigest()
            if key not in hard_graphs:
                # Slot labels matter to the native scorer, so a canonical SMILES is too coarse a cache key.
                hard_graphs[key] = hard.to_relaxed(model.spec)
            rows[arm].append(dict(step=step, sha256=file_sha256(saved), graph=key))

    founder_graph = hard_from_graph(relaxed_checks[0][0]).to_relaxed(model.spec)
    with MosaicProtenixScorer(
        model.spec, active, command=[plan["mosaic_python"], "-m", __package__ + ".batch_native",
                                     "--batched-scalar-four"],
        config=read_state(args.native), stderr_path=args.output / f"{label}.native.log",
        startup_timeout=480, timeout=300,
    ) as scorer:
        if scorer.identity != contract["native"]:
            raise ValueError(f"{label} differs from the archived native scorer")
        checks = [*relaxed_checks, (founder_graph, founder["hard_contact"])]
        for i in range(0, len(checks), 4):
            batch = checks[i:i + 4]
            replayed = score_batch(scorer, [graph for graph, _ in batch])
            if any(not math.isclose(value, expected, abs_tol=2e-5, rel_tol=2e-5)
                   for value, (_, expected) in zip(replayed, batch)):
                raise ValueError(f"{label} could not replay a saved reference loss")
        entries = list(hard_graphs.items())
        values = {}
        for i in range(0, len(entries), 4):
            batch = entries[i:i + 4]
            scores = score_batch(scorer, [graph for _, graph in batch])
            values.update((key, score) for (key, _), score in zip(batch, scores))
    for arm_rows in rows.values():
        for row in arm_rows:
            row["contact"] = values[row.pop("graph")]
    check_model(model, identity)
    write_json(args.output / f"{label}.json", dict(
        run=label, job=os.environ["LSB_JOBID"], hardware=hardware,
        contract_sha256=file_sha256(reference / "contract.json"),
        founder_sha256=file_sha256(reference / "founder.json"),
        founder_contact=founder["hard_contact"], rows=rows, unique_graphs=len(values),
        replay_checks=len(checks), seconds=time.monotonic() - start,
    ))
    print(label, len(values), "unique argmax graphs scored", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("plan", "checkpoint", "native", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--plan-sha256", required=True)
    parser.add_argument("--case", action="append", nargs=3, required=True,
                        metavar=("LABEL", "TRAJECTORY", "FOUNDER_BLOCK"))
    args = parser.parse_args()
    if not os.environ.get("LSB_JOBID"):
        raise RuntimeError("Run argmax replay in an allocated GPU job")
    plan = read_state(args.plan)
    if file_sha256(args.plan) != args.plan_sha256 or file_sha256(args.checkpoint) != plan["checkpoint_sha256"]:
        raise ValueError("Changed frozen plan or checkpoint")
    torch.set_num_threads(4)
    model, checkpoint = load_model(args.checkpoint, "cpu")
    model.eval().requires_grad_(False)
    if checkpoint["continuation"]["updates"] != 633116 or model.config.latent != 256:
        raise ValueError("Unexpected frozen VAE")
    identity = _model_identity(model)
    args.output.mkdir(parents=True, exist_ok=False)
    hardware = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], text=True).strip()
    for label, reference, block in args.case:
        rescore_case(args, model, identity, plan, hardware, label, Path(reference), Path(block))


if __name__ == "__main__":
    main()

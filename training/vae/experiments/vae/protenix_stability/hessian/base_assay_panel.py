"""Check geometry-off Base contact ranking on same-size measured and generated ligands."""

import argparse
from pathlib import Path
import os
import json

import numpy as np
import torch
from latentmol.chemistry import encode_smiles, MoleculeRejected
from latentmol.representation import HardGraphBatch
from latentmol.design.latent_protenix import _model_identity
from latentmol.evaluation.evaluate import load_model
from .timed_benchmark import TimedProtenix
from .trust_pilot import read_state, write_json, file_sha256, permute, graph_id
from .trajectory import check_model


def run(args):
    torch.set_num_threads(4)
    plan = read_state(args.plan)
    if (
        file_sha256(args.plan) != args.plan_sha256
        or file_sha256(args.checkpoint) != plan["checkpoint_sha256"]
    ):
        raise ValueError("Plan or checkpoint differs")
    model, _ = load_model(args.checkpoint, "cpu")
    model.eval().requires_grad_(False)
    original = read_state(args.output.parent / "20261204-base-gap-01/base-17/contract.json")
    if _model_identity(model) != original["vae"]:
        raise ValueError("Changed decoder")
    mask = torch.arange(model.spec.max_nodes) < 25
    config = read_state(Path("experiments/latent-design/protenix-vae/native-dtu.json"))
    config["expected_model_digest"] = original["native"]["model_digest"]
    config["cache_dir"] = str(args.control.parent / "cache")
    dest = args.output / "base-panel"
    dest.mkdir()
    rng = np.random.default_rng(6916)
    orders = [np.arange(25)] + [rng.permutation(25) for _ in range(6)]
    panel = read_state(args.control / "panel.json")
    count = 0
    with TimedProtenix(
        model.spec,
        mask,
        command=[plan["mosaic_python"], "-m", __package__ + ".base_native"],
        config=config,
        stderr_path=dest / "native.log",
        startup_timeout=600,
        timeout=900,
    ) as scorer:
        if scorer.identity != original["native"]:
            raise ValueError("Changed Base context")
        write_json(
            dest / "contract.json",
            dict(
                native=scorer.identity,
                job=os.environ["LSB_JOBID"],
                orders=[o.tolist() for o in orders],
                manifest=args.manifest,
            ),
        )
        with (dest / "scores.jsonl").open("x") as f:
            for item in panel:
                if item["heavy"] != 25:
                    continue
                row = dict(id=item["id"])
                try:
                    labels = encode_smiles(item["smiles"], model.spec)
                except MoleculeRejected as exc:
                    row.update(error=str(exc))
                else:
                    hard = HardGraphBatch(
                        *(
                            torch.from_numpy(labels[k])[None].long()
                            for k in ("atom_types", "charges", "bond_types")
                        )
                    )
                    if not torch.equal(hard.atoms[0] != 0, mask):
                        raise ValueError("Changed mask")
                    graph = hard.to_relaxed(model.spec)
                    row.update(
                        smiles=labels["smiles"],
                        digest=graph_id(graph),
                        scores=[scorer.value(permute(graph, mask, order)) for order in orders],
                    )
                    count += 1
                print(json.dumps(row, allow_nan=False), file=f, flush=True)
        check_model(model, original["vae"])
    write_json(dest / "finished.json", dict(scored=count, native_shutdown=scorer.shutdown_status))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("plan", "checkpoint", "output", "control"):
        p.add_argument("--" + key, type=Path, required=True)
    for key in ("plan-sha256", "manifest"):
        p.add_argument("--" + key, required=True)
    run(p.parse_args())

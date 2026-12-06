"""Six updates from score-blind, reconstructable assay starts at three IC50 ranks."""

from pathlib import Path
import argparse
import os
import numpy as np
import torch
from latentmol.chemistry import encode_smiles, MoleculeRejected
from latentmol.representation import HardGraphBatch
from latentmol.evaluation.evaluate import load_model
from .timed_benchmark import TimedProtenix
from .base_gap import advance
from .trajectory import check_model, initial_state
from .argmax_blend import (
    LatentDesignConfig,
    decode,
    hard_from_graph,
    read_state,
    write_json,
    file_sha256,
)


def run(args):
    torch.set_num_threads(4)
    plan = read_state(args.plan)
    assert file_sha256(args.plan) == args.plan_sha256
    assert file_sha256(args.checkpoint) == plan["checkpoint_sha256"]
    model, _ = load_model(args.checkpoint, "cpu")
    model.eval().requires_grad_(False)
    history = args.output.parent
    original = read_state(history / "20261204-base-gap-01/base-17/contract.json")
    ref = read_state(history / "20261129-vae-krylov16b4-seed17-01/contract.json")
    design = LatentDesignConfig(**ref["design"])
    check_model(model, original["vae"])
    mask = torch.arange(model.spec.max_nodes) < 25
    config = read_state(Path("experiments/latent-design/protenix-vae/native-dtu.json"))
    config["expected_model_digest"] = original["native"]["model_digest"]
    config["cache_dir"] = str(args.control / "cache")
    if args.derivatives:
        from .derivative_audit import experiment

        dest = args.output / "derivatives"
        dest.mkdir()
        with TimedProtenix(
            model.spec,
            mask,
            command=[plan["mosaic_python"], "-m", __package__ + ".base_native"],
            config=config,
            stderr_path=dest / "native.log",
            startup_timeout=600,
            timeout=900,
        ) as scorer:
            assert scorer.identity == original["native"]
            result = experiment(args.output, model, scorer, mask, design, args.manifest)
            check_model(model, original["vae"])
        write_json(dest / "finished.json", dict(result, native_shutdown=scorer.shutdown_status))
        return
    dest = args.output / "anchors"
    dest.mkdir()
    fields = ("atom_types", "charges", "bond_types")
    eligible = []
    upper = np.triu_indices(len(mask), k=1)
    for item in read_state(args.control / "panel.json"):
        label = next((s for s in item["labels"] if s["group"] == "CHEMBL5732833"), None)
        if not label:
            continue
        try:
            r = encode_smiles(item["smiles"], model.spec)
        except MoleculeRejected:
            continue
        h = HardGraphBatch(*(torch.from_numpy(r[k])[None].long() for k in fields))
        with torch.no_grad():
            mu, _ = model.encode(h.to_relaxed(model.spec))
        z = mu.flatten().numpy()
        assert torch.equal(mask, h.atoms[0] != 0)
        g = hard_from_graph(decode(model, mask, z))
        if all(torch.equal(getattr(h, k), getattr(g, k)) for k in ("atoms", "charges", "bonds")):
            eligible.append((label["nm"], item["id"], r, z))
    assert len(eligible) >= 3
    eligible.sort()
    chosen = [eligible[i] for i in (0, len(eligible) // 2, -1)]
    with TimedProtenix(
        model.spec,
        mask,
        command=[plan["mosaic_python"], "-m", __package__ + ".base_native"],
        config=config,
        stderr_path=dest / "native.log",
        startup_timeout=600,
        timeout=900,
    ) as scorer:
        assert scorer.identity == original["native"]
        write_json(
            dest / "contract.json",
            dict(
                job=os.environ["LSB_JOBID"],
                checkpoint=plan["checkpoint_sha256"],
                manifest=args.manifest,
                native=scorer.identity,
                eligible=[q[1] for q in eligible],
                chosen={q[1]: q[0] for q in chosen},
                rates=ref["learning_rates"],
            ),
        )
        for nm, i, r, z in chosen:
            labels = (r["atom_types"], r["charges"], r["bond_types"][upper])
            center = initial_state(
                model, design, scorer, z, mask, labels, upper, expected_smiles=r["smiles"]
            )
            for arm in ("sgd", "newton"):
                path = dest / i / arm
                path.mkdir(parents=True)
                curr = dict(center)
                write_json(path / "step-0000.json", curr)
                for step in range(1, 7):
                    curr = advance(
                        arm, curr, step, path, model, scorer, mask, design, ref["learning_rates"]
                    )
                    write_json(path / f"step-{step:04d}.json", curr)
                    print(i, arm, step, curr["contact"], curr["valid"], flush=True)
        check_model(model, original["vae"])
    write_json(
        dest / "finished.json", dict(starts=3, attempts=36, native_shutdown=scorer.shutdown_status)
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("plan", "checkpoint", "output", "control"):
        p.add_argument("--" + key, type=Path, required=True)
    for key in ("plan-sha256", "manifest"):
        p.add_argument("--" + key, required=True)
    p.add_argument("--derivatives", action="store_true")
    run(p.parse_args())

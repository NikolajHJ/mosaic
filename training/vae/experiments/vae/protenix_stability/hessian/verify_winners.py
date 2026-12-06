"""Hold original winners fixed. Check fresh assignments and learning-rate confounding."""

import argparse
from pathlib import Path
import os

import numpy as np
import torch
from latentmol.chemistry import encode_smiles, MoleculeRejected
from latentmol.representation import HardGraphBatch
from latentmol.evaluation.evaluate import load_model
from .timed_benchmark import TimedProtenix
from .base_gap import advance
from .trajectory import check_model, _observe
from .trust_pilot import permute, SEEDS
from .argmax_blend import LatentDesignConfig, read_state, write_json, file_sha256


def run(args):
    torch.set_num_threads(4)
    plan = read_state(args.plan)
    assert file_sha256(args.plan) == args.plan_sha256
    assert file_sha256(args.checkpoint) == plan["checkpoint_sha256"]
    model, _ = load_model(args.checkpoint, "cpu")
    model.eval().requires_grad_(False)
    out = args.output
    original = read_state(out / "paired-17/contract.json")
    ref = read_state(out.parent / "20261129-vae-krylov16b4-seed17-01/contract.json")
    design = LatentDesignConfig(**ref["design"])
    check_model(model, original["vae"])
    mask = torch.arange(model.spec.max_nodes) < 25
    config = read_state(Path("experiments/latent-design/protenix-vae/native-dtu.json"))
    config["expected_model_digest"] = original["native"]["model_digest"]
    config["cache_dir"] = str(args.control.parent / "cache")
    dest = out / "winners"
    dest.mkdir()
    selected = {}

    def add(name, path, steps, startfile=None):
        paths = [startfile or path / "step-0000.json"] + [
            path / f"step-{i:04d}.json" for i in range(1, steps + 1)
        ]
        pairs = [(r, p) for p in paths if (r := read_state(p))["valid"]]
        r, p = min(pairs, key=lambda t: t[0]["hard_contact"])
        selected[name] = dict(
            smiles=r["smiles"], raw=r["hard_contact"], step=r["step"], source=file_sha256(p)
        )

    for seed in SEEDS:
        pair = out / f"paired-{seed}"
        cheap = out / f"cheap-{seed}"
        assert (cheap / "finished.json").exists() and (pair / "finished.json").exists()
        f = pair / "founder.json"
        add(f"{seed}/founder", pair, 0, f)
        for k in ("newton", "sgd", "trust", "decoder", "secant"):
            path = cheap / k if k in ("decoder", "secant") else pair if k == "trust" else pair / k
            add(f"{seed}/{k}", path, 15, f)
    rng = np.random.default_rng(7102612)
    orders = [rng.permutation(25) for _ in range(12)]
    rates = dict(ref["learning_rates"])
    rates["gradient"] = rates["hessian"] / 0.5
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
                orders=[v.tolist() for v in orders],
                matched_sgd_rate=rates["gradient"],
            ),
        )
        for i in read_state(out / "anchors" / "contract.json")["chosen"]:
            root = out / "anchors" / i
            add(i + "/founder", root / "sgd", 0)
            for k in ("sgd", "newton"):
                add(i + "/" + k, root / k, 6)
            path = dest / i
            path.mkdir()
            curr = read_state(root / "sgd/step-0000.json")
            write_json(path / "step-0000.json", curr)
            for step in range(1, 7):
                curr = advance("sgd", curr, step, path, model, scorer, mask, design, rates)
                write_json(path / f"step-{step:04d}.json", curr)
            add(i + "/scaled-sgd", path, 6)
        write_json(dest / "selection.json", selected)
        scores = {}
        for smi in sorted({r["smiles"] for r in selected.values()}):
            try:
                labels = encode_smiles(smi, model.spec)
            except MoleculeRejected as exc:
                scores[smi] = dict(error=str(exc))
                continue
            hard = HardGraphBatch(
                *(
                    torch.from_numpy(labels[k])[None].long()
                    for k in ("atom_types", "charges", "bond_types")
                )
            )
            assert torch.equal(hard.atoms[0] != 0, mask)
            g = hard.to_relaxed(model.spec)
            assert _observe(g, None, mask, model.spec)["smiles"] == smi
            scores[smi] = dict(values=[scorer.value(permute(g, mask, order)) for order in orders])
            write_json(dest / "scores.json", scores)
        check_model(model, original["vae"])
    write_json(dest / "scores.json", scores)
    write_json(
        dest / "finished.json",
        dict(unique=len(scores), selected=len(selected), native_shutdown=scorer.shutdown_status),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("plan", "checkpoint", "output", "control"):
        p.add_argument("--" + key, type=Path, required=True)
    for key in ("plan-sha256", "manifest"):
        p.add_argument("--" + key, required=True)
    run(p.parse_args())

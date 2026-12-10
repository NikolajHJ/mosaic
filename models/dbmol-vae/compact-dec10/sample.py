"""Load the immutable December 10 compact VAE and sample its raw argmax."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import torch
from experiments.vae.compact_aromatic_common import Experiment, random_points
from experiments.vae.compact_motif_combined import load_stages, predict
from experiments.vae.compact_motif_gaps import load_baseline
from experiments.vae.compact_motif_pilot import CompactMotifs
from experiments.vae.reconstruction_slot_latent import load_slot_reconstruction
from experiments.vae.reconstruction_study import inspect_batch
from latentmol.experiments import file_sha256

ROOT = Path(__file__).resolve().parent
ASSETS = ROOT.parents[1] / "vae" / "coordinated_control"


def load(device="cpu"):
    """Return the compact encoder and a differentiable staged decoder callable."""
    for row in (ROOT / "SHA256SUMS").read_text().splitlines():
        digest, name = row.split("  ", 1)
        if file_sha256(ROOT / name) != digest:
            raise ValueError(f"Checkpoint bundle digest mismatch for {name}")
    model = load_slot_reconstruction(
        ASSETS, ROOT / "checkpoint-validated.pt", device=device,
        shared_latent=True, cycle_threshold=0.17, cycle_width=0.02,
    )
    exp = Experiment(CompactMotifs(model).eval().requires_grad_(False), torch.device(device))
    baseline = ROOT / "baseline"
    args = SimpleNamespace(
        head=baseline / "neural-real-priority-head.pt",
        head_sha="0e88d5696d31984616f412d862e5c68f16f3454338dacc500b7ba5934433e99f",
        fixed_head=baseline / "edit-head.pt",
        fixed_sha="f28d9580150555aed5748534f81383e5258b949ad6e7931ab47f96c4405acbce",
        growth_dir=baseline / "growth",
        growth_sha="71dc5480f3ee52832c7c185145fafdc1911803d72ae7cf6c648cd43cf6460e46",
        pair_sha="959fdfc956bea0f39545c5d2959d3e19aa74bca04cdf5cb5b00871c871f0cf69",
        fragment_dir=baseline / "fragments",
        fragment_policy=baseline / "fragments",
        fragment_sha="106e3b9523a85881c4d3489e8c24be047cb7925c98081eb90e2cbc3b5acfb0f4",
        catalog_sha="3df1b1b03599fab7bd99443beb9218c5c23d11adf1c86f66db605d03f825d2d2",
    )
    plan = json.loads((ROOT / "specialists.json").read_text())
    for item in plan.values():
        for key in ("directory", "decision"):
            item[key] = str(ROOT / item[key])
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "specialists.json"
        path.write_text(json.dumps(plan), encoding="utf-8")
        stages, _ = load_stages(path, exp)
    order = tuple(json.loads((ROOT / "combined-order.json").read_text())["order"])
    decode = predict(load_baseline(args, exp), stages, {"combined": order})
    return model, lambda z: decode(z, exp.model.prepare(z))["combined"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--count", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.count < 1:
        parser.error("--count must be positive")
    torch.set_num_threads(2)
    model, decode = load(args.device)
    rows = []
    with torch.no_grad():
        for z in random_points(args.count, args.seed).split(16):
            output = decode(z.to(args.device)).harden(model.spec)
            rows.extend(
                {"smiles": value.smiles, "failure": value.failure_reason}
                for value in inspect_batch(output, model.spec)
            )
    print(json.dumps({"attempts": len(rows), "valid": sum(bool(r["smiles"]) for r in rows), "draws": rows}))


if __name__ == "__main__":
    main()

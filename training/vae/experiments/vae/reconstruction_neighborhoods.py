"""Audit valid graphs near input-molecule encodings using paired latent perturbations."""

import argparse
import os
from collections import Counter
from pathlib import Path

import torch
from experiments.vae.cuda_ownership import resolve_visibility
from experiments.vae.portable import load_control
from experiments.vae.reconstruction_fit import features, take_cohort
from experiments.vae.reconstruction_study import packed, size_bin
from experiments.vae.research_panel import score
from latentmol.experiments import file_sha256, write_json
from latentmol.models.confirmed_tail import load_refinement
from latentmol.models.degree_presence import DegreePresence
from latentmol.models.size_calibration import SizeCalibratedPresence


@torch.no_grad()
def main(args):
    os.environ["CUDA_VISIBLE_DEVICES"] = resolve_visibility(os.environ)[
        "selected_cuda_visible_devices"
    ]
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Single scheduler GPU required")
    torch.set_float32_matmul_precision("highest")
    model = load_control(args.assets / "checkpoint.pt", "cuda")
    tail = load_refinement(model.spec, "motifs", args.assets, "cuda")
    data = torch.load(args.degree, map_location="cpu", weights_only=True)
    net = DegreePresence(data["features"]).cuda().eval().requires_grad_(False)
    net.load_state_dict(data["state"])
    calibration = SizeCalibratedPresence(*data["calibration"])
    cohort = args.cohorts / "val.json"
    rows = take_cohort(cohort, args.per_bin, args.seed, "val")
    args.output.mkdir(exist_ok=False)
    write_json(
        args.output / "inputs.json",
        {
            "args": {k: str(v) for k, v in vars(args).items()},
            "cohort_sha256": file_sha256(cohort),
            "degree_sha256": file_sha256(args.degree),
            "job": os.environ["LSB_JOBID"],
            "gpu": torch.cuda.get_device_name(),
        },
    )
    out = {}
    for i in range(0, len(rows), 16):
        batch = rows[i : i + 16]
        _, mu, lv = features(model, packed(batch, model.spec, "cuda"))
        noise = torch.stack(
            [
                torch.randn(
                    mu.shape[-1],
                    generator=torch.Generator().manual_seed(
                        args.seed + 65537 * r["index"]
                    ),
                )
                for r in batch
            ]
        ).to(mu)
        for radius in args.noise:
            z = mu + radius * lv.mul(0.5).exp() * noise
            raw, states = model.decode_with_features(z)
            parent = tail(raw)
            arms = {
                "motifs": parent,
                "degree": net.decode(parent, states.atom_hidden, calibration),
            }
            by_radius = out.setdefault(str(radius), {})
            cached = {}
            for name, logits in arms.items():
                hard = logits.harden(model.spec).to("cpu")
                for row, sample in zip(
                    batch, zip(hard.atoms, hard.charges, hard.bonds), strict=True
                ):
                    a, c, b = (x.numpy() for x in sample)
                    key = (a.tobytes(), c.tobytes(), b.tobytes())
                    if key not in cached:
                        cached[key] = score((a, c, b), model.spec)
                    r = cached[key]
                    s = by_radius.setdefault(size_bin(row["atoms"]), {}).setdefault(
                        name, Counter()
                    )
                    s["points"] += 1
                    s["valid"] += int(r["smiles"] is not None)
                    s["exact"] += int(r["smiles"] == row["smiles"])
                    s["aromatic"] += int(r["rings"] > 0)
                    s["amide"] += int(r["amide"])
        if i % 1024 == 0:
            print(i + len(batch), len(rows), flush=True)
    write_json(args.output / "neighborhoods.json", out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--assets", type=Path, required=True)
    p.add_argument("--cohorts", type=Path, required=True)
    p.add_argument("--degree", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--seed", type=int, default=26121307)
    p.add_argument("--per-bin", type=int, default=512)
    p.add_argument("--noise", type=float, nargs="+", default=[0.0, 0.25, 0.5, 1.0])
    main(p.parse_args())

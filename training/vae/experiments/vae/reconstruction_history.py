"""Compare the published epoch-45 graph VAE with the coordinated checkpoint."""

import argparse
import os
from pathlib import Path

import torch
from experiments.vae.cuda_ownership import resolve_visibility
from experiments.vae.portable import load_control
from experiments.vae.reconstruction_fit import take_cohort
from experiments.vae.reconstruction_panels import matched_panel
from experiments.vae.reconstruction_study import packed
from latentmol.evaluation.evaluate import load_model
from latentmol.experiments import file_sha256, write_json
from latentmol.models.confirmed_tail import load_refinement


@torch.no_grad()
def main(args):
    os.environ["CUDA_VISIBLE_DEVICES"] = resolve_visibility(os.environ)[
        "selected_cuda_visible_devices"
    ]
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Single scheduler GPU required")
    torch.set_float32_matmul_precision("highest")
    current = load_control(args.assets / "checkpoint.pt", "cuda")
    if file_sha256(args.epoch45) != args.epoch45_sha:
        raise ValueError("Wrong historical checkpoint")
    older = load_model(args.epoch45, "cpu")[0].eval().requires_grad_(False).cuda()
    if current.spec != older.spec or current.config.latent != older.config.latent:
        raise ValueError("Graph and latent dimensions differ")
    tail = load_refinement(current.spec, "motifs", args.assets, "cuda")
    args.output.mkdir(exist_ok=False)
    write_json(
        args.output / "inputs.json",
        {
            "args": {k: str(v) for k, v in vars(args).items()},
            "cohort_sha256": file_sha256(args.cohorts / "val.json"),
            "job": os.environ["LSB_JOBID"],
            "gpu": torch.cuda.get_device_name(),
            "epoch45_sha256": args.epoch45_sha,
        },
    )
    for part in ("val", "prior"):
        z = None
        if part == "prior":
            z = torch.randn(
                args.prior,
                current.config.latent,
                generator=torch.Generator().manual_seed(args.seed + 1),
            )
            rows = [{"index": i, "smiles": None, "atoms": None} for i in range(len(z))]
        else:
            rows = take_cohort(
                args.cohorts / "val.json", args.per_bin, args.seed, "val"
            )

        def predict(batch, i, part=part, z=z):
            if part == "val":
                truth = packed(batch, current.spec, "cuda")
                old_code, _ = older.encoder(truth.to_relaxed(older.spec))
                new_code, _ = current.encoder(truth, from_canonical_cache=True)
            else:
                new_code = old_code = z[i : i + len(batch)].cuda()
            raw = current.decode(new_code)
            return {
                "epoch45": older.decode(old_code),
                "coordinated": raw,
                "motifs": tail(raw),
            }

        summary = matched_panel(
            args.output / (part + ".jsonl.gz"), rows, current.spec, predict
        )
        write_json(args.output / (part + ".json"), summary)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--assets", type=Path, required=True)
    p.add_argument("--cohorts", type=Path, required=True)
    p.add_argument("--epoch45", type=Path, required=True)
    p.add_argument("--epoch45-sha", required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--seed", type=int, default=26120744)
    p.add_argument("--per-bin", type=int, default=1024)
    p.add_argument("--prior", type=int, default=8192)
    main(p.parse_args())

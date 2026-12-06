"""Evaluate placement of the same degree correction before or after motif layers."""

import argparse
import os
from pathlib import Path

import torch
from experiments.vae.cuda_ownership import resolve_visibility
from experiments.vae.portable import load_control
from experiments.vae.reconstruction_fit import features, take_cohort
from experiments.vae.reconstruction_panels import matched_panel
from experiments.vae.reconstruction_study import packed
from latentmol.experiments import file_sha256, write_json
from latentmol.models.confirmed_tail import load_refinement
from latentmol.models.degree_presence import DegreePresence
from latentmol.models.size_calibration import SizeCalibratedPresence


def forward_sequence(raw, states, tail, degree, calibration):
    """Reuse prefix work. Each candidate is one fixed decoder schedule."""
    first = tail.layers["g"](raw)
    for k in "AAA":
        first = tail.step(first, k)

    def after(x, keys):
        for k in keys:
            x = tail.step(x, k)
        return x

    motif = after(first, "MA")
    parent = after(motif, "SS")
    return {
        "parent": parent,
        "end": degree.decode(parent, states, calibration),
        "before_selection": after(degree.decode(motif, states, calibration), "SS"),
        "before_motifs": after(degree.decode(first, states, calibration), "MASS"),
    }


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
    if tail.sequence != "AAAMASS":
        raise ValueError("Placement test requires the fixed motif schedule")
    payload = torch.load(args.degree, map_location="cpu", weights_only=True)
    degree = DegreePresence(payload["features"]).cuda().eval().requires_grad_(False)
    degree.load_state_dict(payload["state"])
    calibration = SizeCalibratedPresence(*payload["calibration"])
    args.output.mkdir(exist_ok=False)
    write_json(
        args.output / "inputs.json",
        {
            "args": {k: str(v) for k, v in vars(args).items()},
            "cohort_sha256": file_sha256(args.cohorts / "val.json"),
            "degree": file_sha256(args.degree),
            "job": os.environ["LSB_JOBID"],
            "gpu": torch.cuda.get_device_name(),
        },
    )
    for part in ("val", "prior"):
        z = None
        if part == "prior":
            z = torch.randn(
                args.prior,
                model.config.latent,
                generator=torch.Generator().manual_seed(args.seed + 31),
            )
            rows = [{"index": i, "smiles": None, "atoms": None} for i in range(len(z))]
        else:
            rows = take_cohort(
                args.cohorts / "val.json", args.per_bin, args.seed, "val"
            )

        def predict(batch, i, part=part, z=z):
            code = (
                z[i : i + len(batch)].cuda()
                if part == "prior"
                else features(model, packed(batch, model.spec, "cuda"))[1]
            )
            raw, h = model.decode_with_features(code)
            outputs = forward_sequence(raw, h.atom_hidden, tail, degree, calibration)
            if i == 0:
                torch.testing.assert_close(
                    outputs["parent"].bonds, tail(raw).bonds, atol=0, rtol=0
                )
            return outputs

        summary = matched_panel(
            args.output / (part + ".jsonl.gz"), rows, model.spec, predict
        )
        write_json(args.output / (part + ".json"), summary)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--assets", type=Path, required=True)
    p.add_argument("--cohorts", type=Path, required=True)
    p.add_argument("--degree", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--seed", type=int, default=26120744)
    p.add_argument("--per-bin", type=int, default=1024)
    p.add_argument("--prior", type=int, default=8192)
    main(p.parse_args())

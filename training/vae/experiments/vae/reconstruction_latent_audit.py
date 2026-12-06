"""Measure decoder-only latency and relaxed gradients for the frozen degree candidate."""

import argparse
import os
import statistics
import time
from pathlib import Path
from types import SimpleNamespace

import torch
from experiments.vae.cuda_ownership import resolve_visibility
from experiments.vae.portable import load_control
from experiments.vae.reconstruction_fit import features, take_cohort
from experiments.vae.reconstruction_study import packed
from experiments.vae.research_quality import gradients
from latentmol.experiments import file_sha256, write_json
from latentmol.models.confirmed_tail import load_refinement
from latentmol.models.degree_presence import DegreeCalibratedDecoder, DegreePresence
from latentmol.models.size_calibration import SizeCalibratedPresence


@torch.inference_mode()
def latency(decoders, points):
    times = {key: [] for key in decoders}
    for i in range(32):
        order = list(decoders) if i % 2 else list(reversed(decoders))
        for key in order:
            torch.cuda.synchronize()
            start = time.perf_counter()
            decoders[key](points)
            torch.cuda.synchronize()
            if i >= 6:
                times[key].append((time.perf_counter() - start) * 1000)
    return {k: statistics.median(v) for k, v in times.items()}


def main(args):
    os.environ["CUDA_VISIBLE_DEVICES"] = resolve_visibility(os.environ)[
        "selected_cuda_visible_devices"
    ]
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Single scheduler GPU required")
    model = load_control(args.assets / "checkpoint.pt", "cuda")
    tail = load_refinement(model.spec, "motifs", args.assets, "cuda")
    torch.set_float32_matmul_precision("highest")
    data = torch.load(args.degree, map_location="cpu", weights_only=True)
    layer = DegreePresence(data["features"]).cuda()
    layer.load_state_dict(data["state"])
    updated = (
        DegreeCalibratedDecoder(
            model.decoder, tail, layer, SizeCalibratedPresence(*data["calibration"])
        )
        .cuda()
        .eval()
        .requires_grad_(False)
    )

    def parent(z):
        return tail(model.decode(z))

    decoders = {"motifs": parent, "degree": updated}
    gen = torch.Generator().manual_seed(args.seed)
    prior = torch.randn(128, model.config.latent, generator=gen).cuda()
    cohort = args.cohorts / "val.json"
    real = take_cohort(cohort, 64, args.seed, "val")
    large = [r for r in real if r["atoms"] > 30]
    with torch.no_grad():
        codes = torch.cat(
            [
                features(model, packed(large[i : i + 16], model.spec, "cuda"))[1]
                for i in range(0, len(large), 16)
            ]
        )
    out = {"median_ms": {}, "gradients": {}}
    for key, points in (("prior", prior), ("large", codes)):
        out["median_ms"][key] = {str(n): latency(decoders, points[:n]) for n in (1, 16)}
        out["gradients"][key] = {
            k: gradients(SimpleNamespace(decode=f), points, args.seed + 1)
            for k, f in decoders.items()
        }
    args.output.mkdir(exist_ok=False)
    write_json(
        args.output / "inputs.json",
        {
            "gpu": torch.cuda.get_device_name(),
            "torch": str(torch.__version__),
            "job": os.environ["LSB_JOBID"],
            "degree": file_sha256(args.degree),
            "seed": args.seed,
            "cohort": file_sha256(cohort),
        },
    )
    write_json(args.output / "latency_and_gradients.json", out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--assets", type=Path, required=True)
    p.add_argument("--cohorts", type=Path, required=True)
    p.add_argument("--degree", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--seed", type=int, default=26121518)
    main(p.parse_args())

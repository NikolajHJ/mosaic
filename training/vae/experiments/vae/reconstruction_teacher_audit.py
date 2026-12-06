"""Check whether the one-pass encoder students reproduced their own latent teacher."""

import argparse
import json
import os
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from experiments.vae.cuda_ownership import resolve_visibility
from experiments.vae.portable import load_control
from experiments.vae.reconstruction_fit import features
from experiments.vae.reconstruction_study import inspect_batch, packed, size_bin
from latentmol.experiments import file_sha256, write_json
from latentmol.models.confirmed_tail import load_refinement
from latentmol.models.reconstruction_adapter import MeanCorrection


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
    teacher = torch.load(
        args.training / "teacher.pt", map_location="cpu", weights_only=True
    )
    students = torch.load(
        args.training / "adapters.pt", map_location="cpu", weights_only=True
    )
    comparison = {}
    for key, state in students["states"].items():
        m = MeanCorrection(
            students["features"], model.config.latent, radius=students["radius"]
        )
        m.load_state_dict(state, strict=True)
        comparison[key] = m.cuda().eval()
    samples = {
        x["index"]: x
        for x in json.loads((args.cohorts / "train.json").read_text())["rows"]
    }
    targets = [samples[k] for k in teacher["training_indices"]]
    report = defaultdict(Counter)
    distance = defaultdict(list)
    mismatch = 0
    for i in range(0, len(targets), 16):
        rows = targets[i : i + 16]
        pos = teacher["proved"][i : i + len(rows)].cuda()
        wanted = teacher["corrected"][i : i + len(rows)].cuda()
        original = teacher["original"][i : i + len(rows)].cuda()
        h, mu, _ = features(model, packed(rows, model.spec, "cuda"))
        torch.testing.assert_close(mu, original, rtol=1e-3, atol=2e-4)
        for key, z in {
            "parent": mu,
            "teacher": wanted,
            **{k: m(h, mu) for k, m in comparison.items()},
        }.items():
            exact = [
                v.smiles == r["smiles"]
                for v, r in zip(
                    inspect_batch(tail(model.decode(z)).harden(model.spec), model.spec),
                    rows,
                    strict=True,
                )
            ]
            if key == "teacher":
                mismatch += sum(
                    bool(flag) and not hit
                    for flag, hit in zip(pos.tolist(), exact, strict=True)
                )
            d = (z - wanted).norm(dim=-1).tolist()
            for row, flag, hit, movement in zip(
                rows, pos.tolist(), exact, d, strict=True
            ):
                for label in ("all", size_bin(row["atoms"])):
                    values = report[label + "/" + key]
                    values["points"] += 1
                    values["exact"] += int(hit)
                    values["teacher_solved"] += int(flag)
                    values["exact_on_teacher_solved"] += int(flag and hit)
                    if flag:
                        distance[label + "/" + key].append(movement)
    args.output.mkdir(exist_ok=False)
    write_json(
        args.output / "inputs.json",
        {
            "job": os.environ["LSB_JOBID"],
            "gpu": torch.cuda.get_device_name(),
            "teacher_sha256": file_sha256(args.training / "teacher.pt"),
            "student_sha256": file_sha256(args.training / "adapters.pt"),
        },
    )
    data = {
        k: dict(
            **v, median_error=float(np.median(distance[k])) if distance[k] else None
        )
        for k, v in report.items()
    }
    write_json(
        args.output / "students.json",
        {"teacher_replay_misses": mismatch, "results": data},
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--assets", type=Path, required=True)
    p.add_argument("--cohorts", type=Path, required=True)
    p.add_argument("--training", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    main(p.parse_args())

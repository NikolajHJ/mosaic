"""Isolate whether a larger weight helps the encoder student fit stored teacher codes."""

import argparse
import copy
import json
import os
from collections import Counter
from pathlib import Path

import torch
from experiments.vae.cuda_ownership import resolve_visibility
from experiments.vae.portable import load_control
from experiments.vae.reconstruction_fit import eval_panel, features
from experiments.vae.reconstruction_study import inspect_batch, packed, size_bin
from latentmol.experiments import file_sha256, write_json
from latentmol.models.confirmed_tail import load_refinement
from latentmol.models.reconstruction_adapter import MeanCorrection


def main(args):
    os.environ["CUDA_VISIBLE_DEVICES"] = resolve_visibility(os.environ)[
        "selected_cuda_visible_devices"
    ]
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Single scheduler GPU required")
    model = load_control(args.assets / "checkpoint.pt", "cuda")
    tail = load_refinement(model.spec, args.head, args.assets, "cuda")
    torch.set_float32_matmul_precision("highest")
    teacher = torch.load(args.teacher, map_location="cpu", weights_only=True)
    records = {
        r["index"]: r
        for r in json.loads((args.cohorts / "train.json").read_text())["rows"]
    }
    train = [records[i] for i in teacher["training_indices"]]
    pooled, mean = [], []
    with torch.no_grad():
        for i in range(0, len(train), 16):
            h, mu, _ = features(model, packed(train[i : i + 16], model.spec, "cuda"))
            pooled.append(h)
            mean.append(mu)
        h, mu = torch.cat(pooled), torch.cat(mean)
        torch.testing.assert_close(mu, teacher["original"].cuda(), rtol=1e-3, atol=2e-4)
    want = teacher["corrected"].cuda()
    solved = teacher["proved"].cuda()
    exact = teacher["baseline"].cuda()
    args.output.mkdir(exist_ok=False)
    write_json(
        args.output / "inputs.json",
        {
            "args": {k: str(v) for k, v in vars(args).items()},
            "cohorts": {
                k: file_sha256(args.cohorts / (k + ".json"))
                for k in ("train", "val", "test")
            },
            "teacher_sha256": file_sha256(args.teacher),
            "job": os.environ["LSB_JOBID"],
            "gpu": torch.cuda.get_device_name(),
        },
    )
    torch.manual_seed(args.seed)
    base = MeanCorrection(h.shape[-1], mu.shape[-1], radius=5.0).cuda()
    policy = {"target_only": 1.0, "anchor": 0.5, "strong_anchor": 0.125}
    arms = {k: copy.deepcopy(base) for k in policy}
    opt = {
        k: torch.optim.AdamW(v.parameters(), lr=args.lr, weight_decay=0.0001)
        for k, v in arms.items()
    }
    select = solved.nonzero().flatten()
    protect = exact.nonzero().flatten()
    if not len(select) or not len(protect):
        raise ValueError("Both recovered and preserved examples are required")
    gen = torch.Generator(device="cuda").manual_seed(args.seed + 1)
    for step in range(1, args.steps + 1):
        ids = select[torch.randint(len(select), (32,), generator=gen, device="cuda")]
        stay = protect[torch.randint(len(protect), (32,), generator=gen, device="cuda")]
        for k, net in arms.items():
            optimizer = opt[k]
            optimizer.zero_grad(set_to_none=True)
            z = net(h[ids], mu[ids])
            keep = net(h[stay], mu[stay])
            factor = policy[k]
            loss = (
                factor * (z - want[ids]).square().mean()
                + (1 - factor) * (keep - mu[stay]).square().mean()
            )
            if not loss.isfinite():
                raise FloatingPointError(k)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1, error_if_nonfinite=True)
            optimizer.step()
        if step == 1 or step % 250 == 0 or step == args.steps:
            print(step, float(loss), flush=True)
    for net in arms.values():
        net.eval().requires_grad_(False)
    torch.save(
        {
            "kind": "mean",
            "features": h.shape[-1],
            "radius": 5.0,
            "states": {k: v.state_dict() for k, v in arms.items()},
        },
        args.output / "adapters.pt",
    )
    counts = {}
    with torch.no_grad():
        for k, net in arms.items():
            candidates = net(h, mu)
            by_size = {}
            exact_count = Counter()
            for i in range(0, len(train), 16):
                batch = train[i : i + 16]
                outs = inspect_batch(
                    tail(model.decode(candidates[i : i + 16])).harden(model.spec),
                    model.spec,
                )
                for j, (row, r) in enumerate(zip(batch, outs, strict=True)):
                    hit = r.smiles == row["smiles"]
                    target = by_size.setdefault(size_bin(row["atoms"]), Counter())
                    target["exact"] += int(hit)
                    target["points"] += 1
                    exact_count["solved_teacher"] += int(hit and bool(solved[i + j]))
                    exact_count["old_exact"] += int(hit and bool(exact[i + j]))
            counts[k] = {
                "sizes": by_size,
                **exact_count,
                "median_teacher_distance": float(
                    (candidates - want).norm(dim=1)[solved].median()
                ),
            }
    write_json(args.output / "training.json", counts)
    args.kind = "mean"
    eval_panel(args, model, tail, arms, "val")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--assets", type=Path, required=True)
    p.add_argument("--cohorts", type=Path, required=True)
    p.add_argument("--teacher", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--head", choices=("competition", "motifs"), default="motifs")
    p.add_argument("--seed", type=int, default=26120744)
    p.add_argument("--steps", type=int, default=1500)
    p.add_argument("--eval-limit", type=int, default=1024)
    p.add_argument("--lr", type=float, default=0.0005)
    main(p.parse_args())

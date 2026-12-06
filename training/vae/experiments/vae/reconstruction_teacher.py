"""Distill successful latent refinement on training molecules into the encoder mean."""

import argparse
import copy
import os
import time
from pathlib import Path

import torch
from experiments.vae.cuda_ownership import resolve_visibility
from experiments.vae.portable import load_control
from experiments.vae.reconstruction_fit import (
    eval_panel,
    features,
    hard_labels,
    take_cohort,
)
from experiments.vae.reconstruction_study import inspect_batch, inversion_cost, packed
from latentmol.experiments import file_sha256, write_json
from latentmol.models.confirmed_tail import load_refinement
from latentmol.models.reconstruction_adapter import MeanCorrection
from latentmol.representation import HardGraphBatch
from latentmol.training.losses import LossConfig, reconstruction_losses
from latentmol.training.matching import align_targets


def teacher(decoder, mu, aligned, rows, model, args):
    """Record the first verified exact graph for each point."""
    z = mu.clone().detach().requires_grad_()
    opt = torch.optim.Adam([z], lr=0.045)
    solved = torch.zeros(len(z), dtype=torch.bool, device=z.device)
    target = mu.clone().detach()
    initially_exact = None
    for step in range(args.teacher_steps + 1):
        output = decoder(z)
        if step % 8 == 0 or step == args.teacher_steps:
            with torch.no_grad():
                hit = torch.tensor(
                    [
                        p.smiles == row["smiles"]
                        for p, row in zip(
                            inspect_batch(output.harden(model.spec), model.spec),
                            rows,
                            strict=True,
                        )
                    ],
                    device=z.device,
                )
                if initially_exact is None:
                    initially_exact = hit
                target[hit & ~solved] = z.detach()[hit & ~solved]
                solved |= hit
            if bool(solved.all()):
                break
        if step == args.teacher_steps:
            break
        opt.zero_grad(set_to_none=True)
        loss = (inversion_cost(output, aligned) * ~solved).sum()
        if not loss.isfinite():
            raise FloatingPointError("Teacher objective diverged")
        loss.backward()
        z.grad.div_(z.grad.norm(dim=-1, keepdim=True).clamp_min(1.0))
        opt.step()
        with torch.no_grad():
            dz = z - mu
            z.copy_(
                mu
                + dz
                * (args.radius / dz.norm(dim=-1, keepdim=True).clamp_min(args.radius))
            )
    return target, solved & ~initially_exact, initially_exact


def main(args):
    os.environ["CUDA_VISIBLE_DEVICES"] = resolve_visibility(os.environ)[
        "selected_cuda_visible_devices"
    ]
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Single scheduler GPU required")
    torch.set_float32_matmul_precision("highest")
    model = load_control(args.assets / "checkpoint.pt", "cuda")
    tail = load_refinement(model.spec, args.head, args.assets, "cuda")
    decoder = lambda z: tail(model.decode(z))
    rows = take_cohort(
        args.cohorts / "train.json", args.train_limit, args.seed, "train"
    )
    args.output.mkdir(exist_ok=False)
    write_json(
        args.output / "inputs.json",
        {
            "args": {k: str(v) for k, v in vars(args).items()},
            "job": os.environ["LSB_JOBID"],
            "gpu": torch.cuda.get_device_name(),
            "cohorts": {
                k: file_sha256(args.cohorts / (k + ".json"))
                for k in ("train", "val", "test")
            },
        },
    )
    began = time.monotonic()
    arrays = []
    for i in range(0, len(rows), 16):
        batch = rows[i : i + 16]
        with torch.no_grad():
            truth = packed(batch, model.spec, "cuda")
            pooled, mu, lv = features(model, truth)
            ref = decoder(mu)
            target, _ = align_targets(ref, truth, LossConfig(), preserve_exact=True)
        optimal, valid, original = teacher(decoder, mu, target, batch, model, args)
        arrays.append(
            (
                pooled,
                mu,
                optimal,
                valid,
                original,
                target.atoms,
                target.charges,
                target.bonds,
            )
        )
        if i % 128 == 0:
            print(
                "teacher",
                i + len(batch),
                len(rows),
                sum(int(x[3].sum()) for x in arrays),
                flush=True,
            )
    pooled, original_mu, teacher_mu, distill_mask, original_hit, *labels = tuple(
        torch.cat(a) for a in zip(*arrays, strict=True)
    )
    target = HardGraphBatch(*labels)
    torch.save(
        {
            "corrected": teacher_mu.cpu(),
            "original": original_mu.cpu(),
            "proved": distill_mask.cpu(),
            "baseline": original_hit.cpu(),
            "training_indices": [r["index"] for r in rows],
        },
        args.output / "teacher.pt",
    )
    if not distill_mask.any():
        raise ValueError("No verified latent supervision")
    write_json(
        args.output / "teacher.json",
        dict(
            train=len(rows),
            baseline=int(original_hit.sum()),
            newly_exact=int(distill_mask.sum()),
            median_movement=float(
                (teacher_mu - original_mu).norm(dim=-1)[distill_mask].median()
            ),
        ),
    )
    torch.manual_seed(args.seed)
    base = MeanCorrection(
        pooled.shape[-1], original_mu.shape[-1], radius=args.radius
    ).cuda()
    arms = {k: copy.deepcopy(base) for k in ("direct", "distilled")}
    opt = {
        k: torch.optim.AdamW(v.parameters(), lr=args.lr, weight_decay=0.0001)
        for k, v in arms.items()
    }
    gen = torch.Generator(device="cuda").manual_seed(args.seed + 47)
    positive = distill_mask.nonzero().flatten()
    for step in range(1, args.steps + 1):
        indices = torch.cat(
            (
                positive[
                    torch.randint(
                        len(positive), (args.batch // 2,), generator=gen, device="cuda"
                    )
                ],
                torch.randint(
                    len(rows),
                    (args.batch - args.batch // 2,),
                    generator=gen,
                    device="cuda",
                ),
            )
        )
        h = pooled[indices]
        mu = original_mu[indices]
        wanted = teacher_mu[indices]
        proved = distill_mask[indices]
        g = hard_labels(target, indices, "cuda")
        values = {}
        for name, net in arms.items():
            optimizer = opt[name]
            optimizer.zero_grad(set_to_none=True)
            z = net(h, mu)
            loss = reconstruction_losses(decoder(z), g, LossConfig())["reconstruction"]
            loss = loss + 0.001 * (z - mu).square().sum(-1).mean()
            if name == "distilled" and proved.any():
                loss = loss + 0.4 * (z[proved] - wanted[proved]).square().mean()
            if not loss.isfinite():
                raise FloatingPointError(name)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1, error_if_nonfinite=True)
            optimizer.step()
            values[name] = float(loss)
        if step == 1 or step % 100 == 0 or step == args.steps:
            print(step, values, flush=True)
    torch.save(
        {
            "kind": "mean",
            "features": pooled.shape[-1],
            "radius": args.radius,
            "states": {k: v.state_dict() for k, v in arms.items()},
        },
        args.output / "adapters.pt",
    )
    for v in arms.values():
        v.eval().requires_grad_(False)
    args.kind = "mean"
    eval_panel(args, model, tail, arms, "val")
    write_json(args.output / "done.json", dict(seconds=time.monotonic() - began))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cohorts", type=Path, required=True)
    p.add_argument("--assets", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--head", choices=("competition", "motifs"), default="motifs")
    p.add_argument("--seed", type=int, default=26120744)
    p.add_argument("--train-limit", type=int, default=192)
    p.add_argument("--eval-limit", type=int, default=1024)
    p.add_argument("--teacher-steps", type=int, default=48)
    p.add_argument("--radius", type=float, default=5.0)
    p.add_argument("--steps", type=int, default=650)
    p.add_argument("--lr", type=float, default=0.00035)
    p.add_argument("--batch", type=int, default=16)
    main(p.parse_args())

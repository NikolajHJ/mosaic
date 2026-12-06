"""Evaluate initializing a latent from a known graph with bounded refinement."""

import argparse
import gzip
import json
import os
import time
from collections import Counter
from pathlib import Path

import torch
from experiments.vae.cuda_ownership import resolve_visibility
from experiments.vae.portable import load_control
from experiments.vae.reconstruction_fit import features, take_cohort
from experiments.vae.reconstruction_study import (
    inspect_batch,
    inversion_cost,
    packed,
    size_bin,
)
from latentmol.experiments import file_sha256, write_json
from latentmol.models.confirmed_tail import load_refinement
from latentmol.models.degree_presence import DegreeCalibratedDecoder, DegreePresence
from latentmol.models.size_calibration import SizeCalibratedPresence
from latentmol.representation import HardGraphBatch
from latentmol.training.losses import LossConfig
from latentmol.training.matching import align_targets


def per_graph_topology(logits, g):
    """Add pressure to the largest wrong presence decisions in each molecule."""
    edge = logits.symmetric_bond_logits
    margin = edge[..., 1:].amax(-1) - edge[..., 0]
    occupied = g.atoms.ne(0)
    mask = (occupied[:, :, None] & occupied[:, None, :]).triu(1)
    sign = 2 * g.bonds.ne(0).float() - 1
    errors = (0.15 - sign * margin).relu() * mask
    top = errors.flatten(1).topk(8, dim=-1).values.mean(-1)
    return inversion_cost(logits, g) + 0.4 * top


def selected(target, mask):
    return HardGraphBatch(target.atoms[mask], target.charges[mask], target.bonds[mask])


def refine_known(decode, z0, target, rows, model, args, mode):
    """Find the first exact hard graph or use the lowest-cost checked latent."""
    z = z0.clone().detach().requires_grad_()
    opt = torch.optim.Adam([z], lr=args.lr)
    solved = torch.zeros(len(z), dtype=torch.bool, device=z.device)
    first = torch.full(solved.shape, -1, device=z.device, dtype=torch.int)
    best = z0.clone().detach()
    cost = torch.full(solved.shape, torch.inf, device=z.device)
    first_live = torch.zeros_like(solved)
    objective = inversion_cost if mode == "margin" else per_graph_topology
    trace = {}
    for step in range(args.steps + 1):
        active = ~solved
        if not active.any():
            break
        indices = active.nonzero().flatten().tolist()
        decoded = decode(z[active])
        g = selected(target, active)
        values = objective(decoded, g)
        if not values.isfinite().all():
            raise FloatingPointError("Nonfinite latent objective")
        check = step % 4 == 0 or step == args.steps
        if check:
            with torch.no_grad():
                outcome = inspect_batch(decoded.harden(model.spec), model.spec)
                exact = torch.tensor(
                    [
                        v.smiles == rows[i]["smiles"]
                        for i, v in zip(indices, outcome, strict=True)
                    ],
                    dtype=torch.bool,
                    device=z.device,
                )
                better = (values < cost[active]) | exact
                active_ids = active.nonzero().flatten()
                chosen = active_ids[better]
                best[chosen] = z[chosen].detach()
                cost[chosen] = values[better]
                hit = active_ids[exact]
                first[hit] = step
                solved[hit] = True
                if step == 0:
                    first_live[active_ids] = torch.tensor(
                        [v.smiles is not None for v in outcome], device=z.device
                    )
                trace[str(step)] = int(solved.sum())
        if step == args.steps or solved.all():
            break
        opt.zero_grad(set_to_none=True)
        (values * (~solved[active])).sum().backward()
        z.grad.div_(z.grad.norm(dim=-1, keepdim=True).clamp_min(1))
        opt.step()
        with torch.no_grad():
            move = z - z0
            z.copy_(
                z0
                + move
                * (args.radius / move.norm(dim=-1, keepdim=True).clamp_min(args.radius))
            )
    with torch.no_grad():
        final = inspect_batch(decode(best).harden(model.spec), model.spec)
        distance = (best - z0).norm(dim=-1).tolist()
    results = []
    for row, status, v, d, was_live in zip(
        rows, first.tolist(), final, distance, first_live.tolist(), strict=True
    ):
        exact = v.smiles == row["smiles"]
        # Changing the active batch can alter a near-tied GPU argmax.
        # Report such cases and count only solutions verified on replay.
        replay_disagreed = status >= 0 and not exact
        results.append(
            {
                "first_exact": -1 if replay_disagreed else status,
                "replay_disagreed": replay_disagreed,
                "exact": exact,
                "valid": v.smiles is not None,
                "start_valid": was_live,
                "movement": d,
                "smiles": v.smiles,
            }
        )
    return results, trace, best


def main(args):
    os.environ["CUDA_VISIBLE_DEVICES"] = resolve_visibility(os.environ)[
        "selected_cuda_visible_devices"
    ]
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Single scheduler GPU required")
    torch.set_float32_matmul_precision("highest")
    model = load_control(args.assets / "checkpoint.pt", "cuda")
    tail = load_refinement(model.spec, args.head, args.assets, "cuda")
    calibrated = SizeCalibratedPresence(*args.calibration) if args.calibration else None
    degree_decoder = None
    if args.degree:
        if calibrated:
            raise ValueError("The saved degree candidate includes calibration")
        payload = torch.load(args.degree, map_location="cpu", weights_only=True)
        degree = DegreePresence(payload["features"])
        degree.load_state_dict(payload["state"])
        degree_decoder = (
            DegreeCalibratedDecoder(
                model.decoder,
                tail,
                degree,
                SizeCalibratedPresence(*payload["calibration"]),
            )
            .cuda()
            .eval()
            .requires_grad_(False)
        )

    def run_decoder(z):
        if degree_decoder is not None:
            return degree_decoder(z)
        out = tail(model.decode(z))
        return calibrated(out) if calibrated else out

    rows = take_cohort(args.cohorts / "val.json", args.per_bin, args.seed, "val")
    args.output.mkdir(exist_ok=False)
    write_json(
        args.output / "inputs.json",
        {
            "args": {k: str(v) for k, v in vars(args).items()},
            "job": os.environ["LSB_JOBID"],
            "gpu": torch.cuda.get_device_name(),
            "data": file_sha256(args.cohorts / "val.json"),
            "degree": file_sha256(args.degree) if args.degree else None,
        },
    )
    data = {}
    started = time.monotonic()
    with gzip.open(args.output / "refined.jsonl.gz", "wt", compresslevel=1) as stream:
        for i in range(0, len(rows), args.batch):
            batch = rows[i : i + args.batch]
            with torch.no_grad():
                truth = packed(batch, model.spec, "cuda")
                _, mu, _ = features(model, truth)
                aligned, _ = align_targets(
                    run_decoder(mu), truth, LossConfig(), preserve_exact=True
                )
            out = {
                k: refine_known(run_decoder, mu, aligned, batch, model, args, k)[0]
                for k in args.objectives
            }
            for offset, ex in enumerate(batch):
                entry = {k: v[offset] for k, v in out.items()}
                record = ex | {"outcomes": entry}
                print(json.dumps(record, separators=(",", ":")), file=stream)
                for k, v in entry.items():
                    counts = data.setdefault(size_bin(ex["atoms"]), {}).setdefault(
                        k, Counter()
                    )
                    counts["size"] += 1
                    counts["baseline_exact"] += int(v["first_exact"] == 0)
                    counts["final_valid"] += int(v["valid"])
                    counts["final_exact"] += int(v["exact"])
                    for step in sorted({4, 8, 16, 24, 32, 48, args.steps}):
                        if step > args.steps:
                            break
                        counts[str(step)] += int(0 <= v["first_exact"] <= step)
            if i % (args.batch * 8) == 0:
                stream.flush()
                print(
                    i + len(batch),
                    len(rows),
                    round(time.monotonic() - started, 1),
                    flush=True,
                )
    write_json(
        args.output / "refined.json",
        {"seconds": time.monotonic() - started, "size": data},
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cohorts", type=Path, required=True)
    p.add_argument("--assets", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--head", choices=("competition", "motifs"), default="motifs")
    p.add_argument("--seed", type=int, default=26120899)
    p.add_argument("--per-bin", type=int, default=192)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--steps", type=int, default=32)
    p.add_argument("--lr", type=float, default=0.045)
    p.add_argument("--radius", type=float, default=5.0)
    p.add_argument("--calibration", type=float, nargs=3)
    p.add_argument("--degree", type=Path)
    p.add_argument(
        "--objectives",
        choices=("margin", "topology"),
        nargs="+",
        default=["margin", "topology"],
    )
    main(p.parse_args())

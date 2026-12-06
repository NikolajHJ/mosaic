"""Fit a 256-dimensional latent translation on fresh generated chemistry scores.

An alternative prior only. The fixed-prior benchmark and decoder weights
are unchanged. No rejection sampling, molecule ranking or search at inference.
"""

from collections import Counter
from pathlib import Path

import torch
from experiments.vae.research_panel import entry, evaluate, models, score, write_json
from experiments.vae.research_quality import View, roundtrip
from experiments.vae.research_sequence import assemble
from experiments.vae.research_sequence import extra as sequence_args
from latentmol.training.occupancy_monitor import _generated_roundtrip_metrics


def reward(row, invalid_cost=4.0):
    """Weak shape preferences and a steep penalty for unreadable/invalid outputs.

    Training-only proxies. A triangle or large ring is not itself invalid.
    Reward presence once per molecule. Do not reward repeated copies.
    """
    if not row["readable"] or row.get("radical"):
        return -invalid_cost
    return (
        2 * bool(row["rings"])
        + 0.4 * row["amide"]
        - 0.8 * row["large_ring"]
        - 0.6 * row["triangle"]
        - 0.03 * abs(row["atoms"] - 22)
    )


@torch.no_grad()
def fit(args, model, tail):
    gen = torch.Generator().manual_seed(args.seed)
    origin = (
        torch.load(args.initial, map_location="cpu", weights_only=True)
        if args.initial
        else torch.zeros(model.config.latent)
    )
    ema = torch.zeros_like(origin)
    history = []
    for step in range(1, args.steps + 1):
        # Antithetic Gaussian pairs remove constant offsets from the score gradient.
        half = torch.randn(args.draws // 2, len(origin), generator=gen)
        eps = torch.cat((half, -half))
        records = []
        for z in (origin + args.scale * eps).split(16):
            hard = tail(model.decode(z.cuda())).harden(model.spec).to("cpu")
            records.extend(
                score(tuple(x.numpy() for x in row), model.spec)
                for row in zip(hard.atoms, hard.charges, hard.bonds)
            )
        scaffolds = Counter(r["scaffold"] for r in records if r["readable"])
        value = torch.tensor(
            [
                reward(r, args.invalid_cost)
                - args.repeat_cost * (r["readable"] and scaffolds[r["scaffold"]] > 1)
                for r in records
            ]
        )
        grad = eps.T @ (value - value.mean()) / len(eps) / args.scale
        ema = 0.75 * ema + 0.25 * grad
        origin = origin + args.rate * ema / ema.norm().clamp_min(1e-8)
        origin = origin * (args.radius / origin.norm().clamp_min(args.radius))
        hist = {
            "step": step,
            "score": value.mean().item(),
            "norm": origin.norm().item(),
            "valid": sum(r["smiles"] is not None for r in records),
            "aromatic": sum(bool(r["rings"]) for r in records),
            "triangles": sum(r.get("triangle", False) for r in records),
            "large_rings": sum(r.get("large_ring", False) for r in records),
        }
        print(hist, flush=True)
        history.append(hist)
    torch.save(origin.cpu(), args.output / "origin.pt")
    write_json(args.output / "trajectory.json", history)
    return origin


def main(args, cfg):
    model, head = models(cfg)
    tail = assemble(args, model, head)
    if args.saved:
        origin = torch.load(args.saved, weights_only=True, map_location="cpu")
    else:
        origin = fit(args, model, tail)
    origin = origin.cuda()

    def outputs(z, raw):
        yield "original", tail(raw)
        for s in args.scales:
            yield f"shift{s}", tail(model.decode(s * z + origin))

    evaluate(cfg, model, outputs, args.output, args.count, args.seed + 5000, "prior")
    with torch.no_grad():
        points = min(512, args.count)
        noise = torch.randn(
            points,
            model.config.latent,
            generator=torch.Generator().manual_seed(args.seed + 5001),
        ).cuda()
        view = View(model, tail, args.sequences[0])
        report = {}
        for name, z in [("original", noise)] + [
            (f"shift{s}", s * noise + origin) for s in args.scales
        ]:
            p, rejected = roundtrip(view, z)
            report[name] = dict(
                rejected=rejected,
                **_generated_roundtrip_metrics(
                    view, p, "cuda", points, cycle_bins=True
                ),
            )
        write_json(args.output / "cycle.json", report)


def extra(p):
    sequence_args(p)
    p.add_argument("--saved", type=Path)
    p.add_argument("--initial", type=Path)
    p.add_argument("--invalid-cost", type=float, default=4.0)
    p.add_argument("--repeat-cost", type=float, default=0.0)
    p.add_argument("--rate", type=float, default=1.0)
    p.add_argument("--scale", type=float, default=0.80)
    p.add_argument("--radius", type=float, default=7.0)
    p.add_argument("--steps", type=int, default=20)
    p.add_argument("--draws", type=int, default=1024)
    p.add_argument("--scales", type=float, nargs="+", default=[0.80, 1.0])


if __name__ == "__main__":
    entry(main, extra)

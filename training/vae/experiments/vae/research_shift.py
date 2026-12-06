"""An explicitly changed prior, evaluated separately from the raw Gaussian benchmark."""

from pathlib import Path

import torch
from experiments.vae.research_panel import (
    CORRECTION,
    entry,
    evaluate,
    models,
    score,
    write_json,
)
from experiments.vae.research_sequence import assemble
from experiments.vae.research_sequence import extra as sequence_args


def directions(data, spec):
    """Regression on training-generated labels only. Remove the linear size direction."""
    points = []
    targets = []
    for key in ("valid", "amide", "aromatic"):
        for z, _, b, a, c in data["groups"][key]:
            r = score((a.numpy(), c.numpy(), b.numpy()), spec)
            if not r["readable"]:
                continue
            points.append(z)
            targets.append(
                [
                    int(r["rings"] > 0),
                    r["amide"],
                    r["triangle"],
                    r["large_ring"],
                    r["atoms"],
                ]
            )
    x = torch.stack(points).double()
    y = torch.tensor(targets, dtype=torch.double)
    counts = y[:, :4].sum(0).tolist()
    x = x - x.mean(0)
    # A positive ridge and Euclidean normalization make the shift magnitude interpretable.
    coef = torch.linalg.solve(
        x.T @ x + 100 * torch.eye(x.size(1)), x.T @ (y - y.mean(0))
    )
    unit = lambda v: v / v.norm(dim=0).clamp_min(1e-12)
    size = unit(coef[:, 4:])
    ar, am, tri, large = unit((coef - size @ (size.T @ coef))[:, :4]).T
    shifts = {
        "ar": ar,
        "shape": unit(-tri - large),
        "mixed": unit(ar + am - tri - large),
    }
    return {k: v.float() for k, v in shifts.items()}, {
        "train_points": len(x),
        "counts": counts,
    }


def main(args, cfg):
    model, head = models(cfg)
    tail = assemble(args, model, head)
    if args.saved:
        shifts = torch.load(args.saved, map_location="cpu", weights_only=True)
    else:
        data = torch.load(args.bank, weights_only=True, map_location="cpu")
        assert data["correction"] == CORRECTION
        shifts, meta = directions(data, model.spec)
        torch.save(shifts, args.output / "shifts.pt")
        write_json(args.output / "training.json", meta)

    def outputs(z, raw):
        yield "original", tail(raw)
        for name in args.moves:
            key, distance, scale = name.split("_")
            shift = float(distance) * shifts[key].to(z)
            yield name, tail(model.decode(z * float(scale) + shift))

    evaluate(cfg, model, outputs, args.output, args.count, args.seed, "prior")


def extra(p):
    sequence_args(p)
    p.add_argument("--bank", type=Path)
    p.add_argument("--saved", type=Path)
    p.add_argument(
        "--moves",
        nargs="+",
        default=[
            "ar_2_1",
            "ar_4_1",
            "shape_4_1",
            "mixed_2_1",
            "mixed_4_1",
            "mixed_2_0.85",
            "ar_0_0.85",
        ],
    )


if __name__ == "__main__":
    entry(main, extra)

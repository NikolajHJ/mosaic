"""Screen continuous Gaussian-to-latent maps with a frozen compact decoder."""

import argparse
import gzip
import json
from pathlib import Path

import torch
from experiments.vae.compact_aromatic_common import (
    add_common_arguments,
    matched_generation,
    prepare_experiment,
    random_points,
)
from latentmol.experiments import write_json
from torch import nn
from torch.nn import functional as F


def prior_labels(path, arm):
    with gzip.open(path, "rt") as source:
        rows = [json.loads(line) for line in source]
    for index, row in enumerate(rows):
        if row["index"] != index or row["target"] is not None:
            raise ValueError(f"Expected ordered Gaussian draws at row {index}")
    outputs = [row["outputs"][arm] for row in rows]
    return torch.tensor(
        [[x["rings"] > 0, x["smiles"] is None] for x in outputs],
        dtype=torch.float32,
    )


def fit_predictor(inputs, labels, hidden, steps, seed):
    """Predict valid aromatic output and chemical failure on the training draws."""
    torch.manual_seed(seed)
    if hidden:
        model = nn.Sequential(
            nn.Linear(inputs.shape[-1], hidden),
            nn.SiLU(),
            nn.Linear(hidden, 2),
        )
    else:
        model = nn.Linear(inputs.shape[-1], 2)
    model.to(inputs.device)
    opt = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.02)
    rng = torch.Generator().manual_seed(seed + 1)
    positives = labels.sum(0).clamp_min(1)
    balance = ((len(labels) - positives) / positives).sqrt()
    for _ in range(steps):
        ix = torch.randint(len(inputs), (512,), generator=rng).to(inputs.device)
        loss = F.binary_cross_entropy_with_logits(
            model(inputs[ix]), labels[ix], pos_weight=balance
        )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    return model.eval().requires_grad_(False)


def typical_norm(point, original):
    """Keep the original Gaussian radius while moving its direction."""
    return F.normalize(point, dim=-1) * original.norm(dim=-1, keepdim=True)


def score_shift(model, z, radius, risk, updates=2):
    x = z
    for _ in range(updates):
        with torch.enable_grad():
            u = x.detach().requires_grad_(True)
            p = model(u)
            score = p[:, 0] - risk * F.softplus(p[:, 1])
            (direction,) = torch.autograd.grad(score.sum(), u)
        x = typical_norm(x + (radius / updates) * F.normalize(direction, dim=-1), z)
    return x


def conditional_gaussian(inputs, mask, shrink=0.5):
    """Estimate a regularized conditional covariance from aromatic draws."""
    subset = inputs[mask]
    if len(subset) < inputs.shape[-1]:
        raise ValueError("Too few aromatic draws for a conditional covariance fit")
    mean = subset.mean(0)
    residuals = subset - mean
    cov = residuals.T @ residuals / (len(subset) - 1)
    root, basis = torch.linalg.eigh(cov)
    transform = (basis * (1 + shrink * (root - 1)).sqrt()) @ basis.T
    return mean, transform


def mean_shift(mean, z, radius):
    return typical_norm(z + F.normalize(mean, dim=0) * radius, z)


def evaluate(args, experiment, maps, count, offset, split):
    def predictions(z, prepared):
        return {
            "compact": prepared[1],
            "joint": experiment.joint(prepared),
            **{
                name: experiment.joint(experiment.model.prepare(transform(z)))
                for name, transform in maps.items()
            },
        }

    return matched_generation(args, experiment, count, offset, split, predictions)


def main(args):
    experiment = prepare_experiment(args)
    if args.smoke:
        return
    labels = prior_labels(args.train_panel, args.train_arm).to(experiment.device)
    if args.train_seed in {args.seed + 101, args.seed + 701}:
        raise ValueError("The training prior is also an evaluation prior")
    z = random_points(len(labels), args.train_seed).to(experiment.device)
    mean, cov = conditional_gaussian(z, labels[:, 0].bool())
    linear = fit_predictor(z, labels, 0, args.steps, args.seed)
    nonlinear = fit_predictor(z, labels, 96, args.steps, args.seed)
    torch.save(
        {
            "mean": mean.cpu(),
            "covariance_root": cov.cpu(),
            "linear": linear.state_dict(),
            "nonlinear": nonlinear.state_dict(),
        },
        args.output / "prior-fits.pt",
    )
    write_json(
        args.output / "training-summary.json",
        {
            "points": len(z),
            "aromatic": int(labels[:, 0].sum()),
            "invalid": int(labels[:, 1].sum()),
            "mean_shift_norm": float(mean.norm()),
        },
    )
    maps = {"conditional-gaussian": lambda x: typical_norm(x @ cov + mean, x)}
    for radius in args.radii:
        maps[f"mean-{radius:g}"] = lambda x, r=radius: mean_shift(mean, x, r)
        maps[f"linear-{radius:g}"] = lambda x, r=radius: score_shift(
            linear, x, r, args.risk
        )
        maps[f"nonlinear-{radius:g}"] = lambda x, r=radius: score_shift(
            nonlinear, x, r, args.risk
        )
    screen = evaluate(args, experiment, maps, args.screen, 101, "prior-screen")
    count = screen["results"]
    eligible = [
        name
        for name in maps
        if count[name]["valid"] / count[name]["points"] > 0.99
        and count[name]["aromatic"] > count["joint"]["aromatic"]
    ]
    winner = max(eligible, key=lambda a: count[a]["aromatic"], default=None)
    exploratory = max(maps, key=lambda a: count[a]["aromatic"])
    decision = {"screen_winner": winner, "largest_aromatic_yield": exploratory}
    write_json(args.output / "selection.json", decision)
    if args.confirm and winner is not None:
        decision["confirmation"] = evaluate(
            args, experiment, {winner: maps[winner]}, args.confirm, 701, "prior-confirm"
        )["results"][winner]
        write_json(args.output / "decision.json", decision)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_arguments(parser)
    parser.add_argument("--train-panel", type=Path, required=True)
    parser.add_argument("--train-seed", type=int, default=26124607)
    parser.add_argument("--train-arm", default="joint-3.45")
    parser.add_argument("--steps", type=int, default=600)
    parser.add_argument("--radii", type=float, nargs="+", default=[2.5, 5.0, 7.5])
    parser.add_argument("--risk", type=float, default=0.5)
    main(parser.parse_args())

"""Explore novel aromatic graphs around successful Gaussian latents."""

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
from experiments.vae.compact_aromatic_posterior import mixed_output
from experiments.vae.compact_aromatic_prior import typical_norm
from latentmol.experiments import file_sha256, write_json
from torch.nn import functional as F


def centers_from_panel(path, arm, n, seed):
    """Keep distinct successful outputs and recover the exact pre-decode draws."""
    with gzip.open(path, "rt") as source:
        rows = [json.loads(line) for line in source]
    points = random_points(len(rows), seed)
    identities = {}
    seen = set()
    for i, row in enumerate(rows):
        if row["index"] != i or row["target"] is not None:
            raise ValueError(f"Expected ordered Gaussian draws at row {i}")
        output = row["outputs"][arm]
        if output["smiles"] is not None:
            seen.add(output["smiles"])
        if output["rings"] and output["smiles"] is not None:
            identities.setdefault(output["smiles"], i)
    keys, values = list(identities), list(identities.values())
    if not values:
        raise ValueError("The training panel has no aromatic centers")
    generator = torch.Generator().manual_seed(seed + 47)
    select = torch.randperm(len(values), generator=generator)[:n].tolist()
    return points[[values[i] for i in select]], [keys[i] for i in select], seen


def aromatic_directions(experiment, centers, batch):
    """Measure which latent direction most increases the weakest aromatic margin."""
    directions = []
    count = 0
    category = experiment.model.compact.spec.bond_names.index("AROMATIC")
    for block in centers.split(batch):
        z = block.to(experiment.device).requires_grad_(True)
        out = experiment.joint(experiment.model.prepare(z))
        bonds = out.symmetric_bond_logits
        living = out.atoms.detach().argmax(-1).ne(0)
        edge = bonds.detach().argmax(-1).eq(category) & (
            living[:, :, None] & living[:, None, :]
        ).triu(1)
        count += int(edge.flatten(1).any(-1).sum())
        alternative = torch.cat(
            (bonds[..., :category], bonds[..., category + 1 :]), -1
        ).amax(-1)
        margins = bonds[..., category] - alternative
        loss = (F.softplus(1 - margins) * edge).sum()
        (direction,) = torch.autograd.grad(loss, z)
        if not direction.isfinite().all():
            raise RuntimeError("Nonfinite aromatic margin derivatives")
        # Preserve base Gaussian radius when projecting noise in the sphere.
        center = F.normalize(z.detach(), dim=-1)
        alignment = (direction * center).sum(-1, keepdim=True)
        directions.append(F.normalize(direction - alignment * center, dim=-1).detach())
    return torch.cat(directions), count


def neighborhoods(center, direction, jitter, radius):
    """Move by a fixed radius on the typical Gaussian sphere and optional tangent."""
    radial = F.normalize(center, dim=-1)
    tangent = jitter - (jitter * radial).sum(-1, keepdim=True) * radial
    specific = tangent - (tangent * direction).sum(-1, keepdim=True) * direction
    return typical_norm(center + radius * F.normalize(specific, dim=-1), center)


def novelty(path, prior, train, origins):
    stats = {}
    compounds, scaffolds = {}, {}
    with gzip.open(path, "rt") as source:
        for i, line in enumerate(source):
            for name, row in json.loads(line)["outputs"].items():
                counter = stats.setdefault(
                    name, {"aromatic": 0, "seen": 0, "replay": 0, "novel": 0}
                )
                if row["smiles"] is None or row["rings"] == 0:
                    continue
                compound = row["smiles"]
                counter["aromatic"] += 1
                counter["seen"] += compound in prior or compound in train
                counter["replay"] += compound == origins[i]
                if compound not in prior and compound not in train:
                    counter["novel"] += 1
                    compounds.setdefault(name, set()).add(compound)
                    if row["scaffold"]:
                        scaffolds.setdefault(name, set()).add(row["scaffold"])
    for name, result in stats.items():
        result.update(
            distinct_novel_aromatics=len(compounds.get(name, ())),
            distinct_novel_aromatic_scaffolds=len(scaffolds.get(name, ())),
        )
    return stats


def evaluate(args, experiment, center_info, directions, variants, split):
    centers, center_names, prior = center_info
    train = {
        r["smiles"]
        for r in json.loads((args.cohorts / "train.json").read_text())["rows"]
    }
    origins = []

    def predictions(z, prepared):
        joint = experiment.joint(prepared)
        selector = torch.special.ndtr(z[:, -1])
        indices = (selector * len(centers)).long().clamp_max(len(centers) - 1)
        use = torch.special.ndtr(z[:, -2]) < args.mixture
        origins.extend(
            center_names[i] if active else None
            for i, active in zip(indices.tolist(), use.tolist(), strict=True)
        )
        base = centers[indices]
        jitter = z.clone()
        jitter[:, -2:] = 0
        result = {"joint": joint}
        selected = use.nonzero().flatten()
        for name, radius, use_tangent in variants:
            if len(selected):
                part = base[selected]
                d = (
                    directions[indices[selected]]
                    if use_tangent
                    else torch.zeros_like(part)
                )
                moved = neighborhoods(part, d, jitter[selected], radius)
                posterior = experiment.joint(experiment.model.prepare(moved))
                result[name] = mixed_output(joint, posterior, selected)
            else:
                result[name] = joint
        return result

    count = args.screen if split == "prior-screen" else args.confirm
    offset = 101 if split == "prior-screen" else 701
    results = matched_generation(args, experiment, count, offset, split, predictions)
    stats = novelty(args.output / f"{split}.jsonl.gz", prior, train, origins)
    write_json(args.output / f"{split}-novelty.json", stats)
    return results, stats


def main(args):
    experiment = prepare_experiment(args)
    if args.smoke:
        return
    if args.train_seed in {args.seed + 101, args.seed + 701}:
        raise ValueError("The center bank cannot be drawn from an evaluation panel")
    centers, names, prior = centers_from_panel(
        args.train_panel, args.train_arm, args.bank, args.train_seed
    )
    centers = centers.to(experiment.device)
    tangent, active = aromatic_directions(experiment, centers, min(args.batch, 12))
    torch.save(
        {"centers": centers.cpu(), "tangent": tangent.cpu(), "smiles": names},
        args.output / "neighborhoods.pt",
    )
    write_json(
        args.output / "bank.json",
        {
            "centers": len(centers),
            "explicit_aromatic_graphs": active,
            "sha256": file_sha256(args.train_panel),
        },
    )
    variants = [
        (f"{name}-{radius:g}", radius, tangent_flag)
        for name, tangent_flag in (("isotropic", False), ("tangent", True))
        for radius in args.radii
    ]
    results, stats = evaluate(
        args, experiment, (centers, names, prior), tangent, variants, "prior-screen"
    )
    viable = [
        name
        for name, _, _ in variants
        if results["results"][name]["valid"] / args.screen > 0.99
        and stats[name]["novel"] > stats["joint"]["novel"]
    ]
    chosen = max(viable, key=lambda a: stats[a]["novel"], default=None)
    write_json(args.output / "selection.json", {"screen_winner": chosen})
    if args.confirm and chosen is not None:
        evaluate(
            args,
            experiment,
            (centers, names, prior),
            tangent,
            [v for v in variants if v[0] == chosen],
            "prior-confirm",
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_arguments(parser)
    parser.add_argument("--train-panel", type=Path, required=True)
    parser.add_argument("--train-seed", type=int, default=26124607)
    parser.add_argument("--train-arm", default="joint-3.45")
    parser.add_argument("--bank", type=int, default=2500)
    parser.add_argument("--mixture", type=float, default=0.4)
    parser.add_argument("--radii", type=float, nargs="+", default=[0.6, 1.2, 2.4])
    main(parser.parse_args())

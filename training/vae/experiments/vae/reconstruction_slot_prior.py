"""Probe whether an affine Gaussian prior can drive the slot decoder alone."""

import argparse
import json
from collections import Counter
from pathlib import Path

import torch
from experiments.vae.reconstruction_fit import take_cohort
from experiments.vae.reconstruction_slot_latent import load_slot_checkpoint
from experiments.vae.reconstruction_study import packed, size_bin
from experiments.vae.research_panel import score
from latentmol.experiments import file_sha256, write_json
from latentmol.representation import GraphSpec


def affine(sample, noise, variance, *, correlate):
    """Push Gaussian noise through the empirical posterior's first two moments."""
    mean = sample.mean(dim=0)
    center = (sample - mean).double()
    covariance = center.T @ center / (len(sample) - 1)
    # The posterior variance regularizes occupied and padding coordinates alike.
    covariance.diagonal().add_(variance)
    if correlate:
        factor = torch.linalg.cholesky(covariance)
        deviations = noise.double() @ factor.T
    else:
        deviations = noise * covariance.diagonal().sqrt()
    return mean + deviations.float()


@torch.no_grad()
def evaluate(slot, codes, known, anchor_identities=None):
    stats = Counter(points=len(codes))
    valid_identities = set()
    by_size = Counter()
    for offset in range(0, len(codes), 32):
        z = codes[offset : offset + 32].reshape(-1, slot.spec.max_nodes, slot.width)
        hard = slot.decode(z).harden(slot.spec)
        for i, labels in enumerate(
            zip(hard.atoms, hard.charges, hard.bonds, strict=True)
        ):
            result = score(tuple(t.numpy() for t in labels), slot.spec)
            identity = result["smiles"]
            by_size[size_bin(result["atoms"])] += 1
            if identity is None:
                stats[f"failure: {result['reason']}"] += 1
                continue
            valid_identities.add(identity)
            stats["valid"] += 1
            stats["aromatic"] += result["rings"] > 0
            stats["amide"] += result["amide"]
            stats["outside_fit_cohort"] += identity not in known
            if anchor_identities is not None:
                stats["exact_anchor"] += identity == anchor_identities[offset + i]
    stats["unique_valid"] = len(valid_identities)
    return {"counts": stats, "output_size": by_size}


@torch.no_grad()
def main(args):
    torch.set_num_threads(4)
    spec = GraphSpec()
    slot = load_slot_checkpoint(args.slot, spec, "cpu")
    rows = take_cohort(args.train, args.fit_per_bin, args.seed + 11, "train")
    known = {r["smiles"] for r in json.loads(args.train.read_text())["rows"]}
    sample = torch.cat(
        [
            slot.encode(packed(rows[i : i + 64], spec, "cpu"))[0].flatten(1)
            for i in range(0, len(rows), 64)
        ]
    )
    generator = torch.Generator().manual_seed(args.seed)
    width = sample.shape[-1]
    noise = torch.randn((args.draws, width), generator=generator)
    variance = slot.logvar.clamp(-8, 2).exp().repeat(spec.max_nodes).double()
    matched = {
        "standard": noise,
        "diagonal": affine(sample, noise, variance, correlate=False),
        "full_covariance": affine(sample, noise, variance, correlate=True),
    }
    for key in ("20", "30", "40", "50"):
        index = [i for i, r in enumerate(rows) if size_bin(r["atoms"]) == key]
        matched[f"full_covariance_{key}"] = affine(
            sample[index], noise, variance, correlate=True
        )
    results = {name: evaluate(slot, points, known) for name, points in matched.items()}
    anchors = torch.randint(len(rows), (args.draws,), generator=generator)
    identities = [rows[a]["smiles"] for a in anchors.tolist()]
    for factor in (0.25, 1.0, 2.0):
        points = sample[anchors] + factor * noise * variance.float().sqrt()
        results[f"posterior_{factor}"] = evaluate(slot, points, known, identities)
    write_json(
        args.output,
        {
            "slot_sha256": file_sha256(args.slot),
            "train_sha256": file_sha256(args.train),
            "seed": args.seed,
            "fit_points": len(rows),
            "results": results,
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("slot", "train", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--seed", type=int, default=26123081)
    p.add_argument("--fit-per-bin", type=int, default=512)
    p.add_argument("--draws", type=int, default=512)
    main(p.parse_args())

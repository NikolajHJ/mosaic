"""Measure whether global prior/posterior mismatch contributes to poor motif yield.

This changes only the Gaussian used to draw a latent. No fitted molecule is
retrieved at generation time, and the raw categorical graph is never repaired.
"""

import argparse
import hashlib
import json
from pathlib import Path
import time

import torch

from latentmol.chemistry import encode_smiles
from latentmol.datasets.data import collate_graphs
from latentmol.evaluation.evaluate import load_model
from latentmol.experiments import write_json
from latentmol.sampling import sample_hard_graph
from latentmol.training.occupancy_monitor import _inspect, _motif_panel


def encode_panel(model, smiles, device):
    means, variances = [], []
    for i in range(0, len(smiles), 16):
        encoded = [encode_smiles(s, model.spec) for s in smiles[i : i + 16]]
        batch = collate_graphs(
            [
                dict(
                    atoms=torch.as_tensor(g["atom_types"]).long(),
                    bonds=torch.as_tensor(g["bond_types"]).long(),
                    charges=torch.as_tensor(g["charges"]).long(),
                )
                for g in encoded
            ]
        )
        mu, logvar = model.encoder(batch.to(device), from_canonical_cache=True)
        means.append(mu.cpu().double())
        variances.append(logvar.exp().cpu().double())
    return torch.cat(means), torch.cat(variances)


def moments(means, posterior_variances, shrinkage=0.5):
    """Moments of an equally weighted Gaussian mixture, shrunk toward unit covariance."""
    mean = means.mean(0)
    centered = means - mean
    covariance = centered.T @ centered / len(means) + posterior_variances.mean(0).diag()
    covariance = (1 - shrinkage) * covariance + shrinkage * torch.eye(len(mean), dtype=covariance.dtype)
    values, directions = torch.linalg.eigh(covariance)
    if not torch.isfinite(values).all() or values.min() <= 0:
        raise ValueError("Non-positive or nonfinite aggregate covariance")
    root = (directions * values.sqrt()) @ directions.T
    return mean.float(), root.float(), values


@torch.inference_mode()
def run(args):
    args.output.mkdir(parents=True, exist_ok=False)
    if hashlib.sha256(args.checkpoint.read_bytes()).hexdigest() != args.sha256:
        raise ValueError("Unexpected checkpoint bytes")
    model, _ = load_model(args.checkpoint, args.device)
    val = {r[2] for r in json.loads(args.validation.read_text())["rows"]}
    train = json.loads(args.train.read_text())
    if train["split"] != "train":
        raise ValueError("Prior estimation needs a training-only panel")
    training = sorted({r[2] for r in train["rows"]} - val)
    start = time.perf_counter()
    means, variances = encode_panel(model, training, args.device)
    mean, root, values = moments(means, variances)
    fit_seconds = time.perf_counter() - start
    eps = torch.randn(args.draws, model.config.latent, generator=torch.Generator().manual_seed(args.seed))
    results = {}
    for arm, points in (
        ("standard", eps),
        ("mean_only", mean + eps),
        ("mean_and_covariance", mean + eps @ root.T),
    ):
        rng = torch.Generator(device=args.device).manual_seed(args.seed + 1)
        raw = {"argmax": [], "categorical": []}
        start = time.perf_counter()
        for z in points.split(16):
            out = model.decode(z.to(args.device))
            for name, hard in (
                ("argmax", out.harden(model.spec)),
                ("categorical", sample_hard_graph(out, model.spec, generator=rng)),
            ):
                raw[name].extend(x.smiles for x in _inspect(hard, model.spec))
        summary = {}
        for key, values_smiles in raw.items():
            metrics = _motif_panel(values_smiles, count_distinct_motifs=True, monitor_ring_sizes=True)
            unique = {s for s in values_smiles if s}
            metrics.update(
                distinct_valid=len(unique),
                distinct_fit_matches=len(unique.intersection(training)),
                distinct_validation_matches=len(unique.intersection(val)),
            )
            summary[key] = metrics
        write_json(args.output / (arm + "-draws.json"), raw)
        results[arm] = dict(seconds=time.perf_counter() - start, **summary)
        print(
            arm,
            summary["categorical"]["valid"],
            summary["categorical"]["distinct_valid_aromatic"],
            flush=True,
        )
    write_json(
        args.output / "summary.json",
        dict(
            checkpoint_sha256=args.sha256,
            seed=args.seed,
            draws=args.draws,
            training_molecules=len(training),
            validation_excluded=len(val),
            mean_norm=mean.norm().item(),
            eigen_min=values.min().item(),
            eigen_max=values.max().item(),
            posterior_variance_mean=variances.mean().item(),
            shrinkage=0.5,
            fit_seconds=fit_seconds,
            results=results,
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "train", "validation", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--draws", type=int, default=4096)
    parser.add_argument("--seed", type=int, default=2026112693)
    run(parser.parse_args())

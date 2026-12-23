"""Compare saved endpoint latents and raw-graph encodings to the VAE prior."""

import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path

import numpy as np
import torch
from scipy.stats import chi2

from mosaic.small_molecule.VAE.provider import load_provider


def encode_graph(provider, row):
    n = int(row["n_atoms"])
    size = provider.capacity
    elements = torch.tensor(json.loads(row["element_indices"]), dtype=torch.long)
    categories = torch.tensor(json.loads(row["bond_upper_indices"]), dtype=torch.long)
    i, j = torch.triu_indices(n, n, offset=1)
    if elements.numel() != n or categories.numel() != i.numel() or not 1 <= n <= size:
        raise ValueError(f"Bad graph dimensions for {row['run']} at update {row['update']}")
    atoms = torch.zeros((1, size), dtype=torch.long)
    charges = torch.full_like(atoms, provider.charges.index(0))
    bonds = torch.full((1, size, size), provider.bonds.index("NONE"), dtype=torch.long)
    atoms[0, :n] = torch.tensor(provider.element_indices)[elements]
    bonds[0, i, j] = bonds[0, j, i] = torch.tensor(provider.bond_indices)[categories]
    return provider.module.encode(atoms, charges, bonds).numpy().reshape(-1)


def distances(vector, width):
    z = np.asarray(vector, dtype=np.float64)
    if z.shape != (width,) or not np.isfinite(z).all():
        raise ValueError("Expected one finite latent vector of the correct width")
    l2 = float(np.linalg.norm(z))
    return l2, l2 / math.sqrt(width)


def describe(values):
    if not values:
        return {"n": 0}
    quantiles = np.quantile(values, [0, 0.25, 0.5, 0.75, 1]).tolist()
    return {"n": len(values), **dict(zip(("min", "p25", "median", "p75", "max"), quantiles))}


@torch.inference_mode()
def run(input_path, output, checkpoint):
    torch.set_num_threads(1)
    provider = load_provider(checkpoint)
    width = provider.latent_dim
    with input_path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    by_selection = {key: [r for r in rows if r["selection"] == key] for key in ("best_loss", "final")}
    if len(rows) != 94 or any(len({r["run"] for r in group}) != 47 for group in by_selection.values()):
        raise ValueError("Expected best and final rows for the 47 verified runs")
    if {r["vae_checkpoint_sha256"] for r in rows} != {provider.identity["sha256"]}:
        raise ValueError("Endpoint checkpoint identity differs from the encoder")

    cache = {}
    for row in rows:
        graph = (row["element_indices"], row["bond_upper_indices"])
        if graph not in cache:
            cache[graph] = encode_graph(provider, row)
        encoded = cache[graph]
        encoded_l2, encoded_rms = distances(encoded, width)
        original = json.loads(row["latent_vector"]) if row["latent_vector"] else None
        original_l2, original_rms = distances(original, width) if original is not None else (None, None)
        if original is not None and not math.isclose(original_rms, float(row["latent_rms"]), rel_tol=1e-10):
            raise ValueError("Recomputed checkpoint RMS differs from the endpoint export")
        row.update(
            original_l2=original_l2,
            encoded_l2=encoded_l2,
            encoded_rms=encoded_rms,
            encoded_vector=json.dumps(encoded.tolist(), separators=(",", ":")),
            selected_latent_source="original_checkpoint" if original is not None else "encoder_posterior_mean",
            selected_l2=original_l2 if original is not None else encoded_l2,
            selected_rms=original_rms if original is not None else encoded_rms,
        )

    groups = {
        "best_missing_encoded": ([r for r in by_selection["best_loss"] if not r["latent_vector"]], "encoded_rms"),
        "best_all_encoded": (by_selection["best_loss"], "encoded_rms"),
        "final_all_encoded": (by_selection["final"], "encoded_rms"),
        "best_saved": ([r for r in by_selection["best_loss"] if r["latent_vector"]], "latent_rms"),
        "final_saved": (by_selection["final"], "latent_rms"),
    }
    if len(groups["best_missing_encoded"][0]) != 30 or len(groups["best_saved"][0]) != 17:
        raise ValueError("Expected 30 best-state substitutions and 17 saved best-state latents")
    prior = dict(zip(("p025", "p25", "median", "p75", "p975"),
                     np.sqrt(chi2.ppf([0.025, 0.25, 0.5, 0.75, 0.975], width) / width).tolist()))
    summaries = {}
    for name, (group, column) in groups.items():
        summaries[name] = {
            "all": describe([float(r[column]) for r in group]),
            "rdkit_valid": describe([float(r[column]) for r in group if r["rdkit_valid"] == "True"]),
            "rdkit_invalid": describe([float(r[column]) for r in group if r["rdkit_valid"] == "False"]),
            "below_prior_95pct": sum(float(r[column]) < prior["p025"] for r in group),
            "above_prior_95pct": sum(float(r[column]) > prior["p975"] for r in group),
        }
    summary = {
        "input_sha256": hashlib.sha256(input_path.read_bytes()).hexdigest(),
        "model": provider.identity,
        "encoding": "Posterior mean, raw neutral argmax labels in saved graph order, compact prefix with padding.",
        "distance": "L2 distance from zero divided by sqrt(latent dimension).",
        "standard_normal_prior_rms": prior,
        "groups": summaries,
    }
    with (output / "endpoint-prior-distances.csv").open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    with (output / "summary.json").open("x") as stream:
        json.dump(summary, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    if not (os.environ.get("PBS_JOBID") or os.environ.get("LSB_JOBID")):
        raise SystemExit("Use an allocated DTU HPC CPU session.")
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("input", "output", "checkpoint"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    run(args.input, args.output, args.checkpoint)

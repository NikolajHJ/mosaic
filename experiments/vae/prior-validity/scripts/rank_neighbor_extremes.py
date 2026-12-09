"""Rank saved draws by absolute deviation from their class's random-neighbor baseline."""

import argparse
import json
from pathlib import Path

import numpy as np

from plot_neighbor_agreement import neighbor_counts, whitened_embeddings


def run(latents, labels, previous, out):
    with np.load(latents, allow_pickle=False) as data:
        z, valid = data["z"], data["valid"]
    with labels.open() as stream:
        records = [json.loads(line) for line in stream]
    if [row["draw"] for row in records] != list(range(len(z))) or not np.array_equal(
        [row["valid"] for row in records], valid
    ):
        raise ValueError("The validity labels do not match the saved draw IDs")

    reference = json.loads(previous.read_text())
    ks = np.array(reference["k"])
    embeddings, whitening = whitened_embeddings(z)
    counts = neighbor_counts(embeddings, valid, ks)
    rankings = {}
    for flag, name in ((True, "valid"), (False, "invalid")):
        ids = np.flatnonzero(valid == flag)
        baseline = (len(ids) - 1) / (len(z) - 1)
        if not np.allclose(counts[ids].mean(axis=0), reference[name]["mean_same_class_count"]):
            raise ValueError(f"{name} counts differ from the original whitened analysis")
        group = {}
        for column, k in enumerate(ks):
            same_class = counts[ids, column].astype(np.int64)
            # Rank in integer arithmetic so ties do not depend on floating-point rounding.
            absolute_deviation = np.abs(same_class * (len(z) - 1) - k * (len(ids) - 1))
            order = np.lexsort((ids, -absolute_deviation))[:10]
            group[str(k)] = [
                records[int(ids[i])] | {
                    "same_class_neighbors": int(same_class[i]),
                    "same_class_fraction": float(same_class[i] / k),
                    "deviation_pp": float(100 * (same_class[i] / k - baseline)),
                }
                for i in order
            ]
        rankings[name] = {"baseline": baseline, "top_10_by_k": group}
    (out / "extreme-draws.json").write_text(json.dumps({
        "similarity": "whitened inner product", "whitening": whitening,
        "draw_ids": "zero-based", "includes_self": False,
        "headline_k": 1601, "rankings": rankings,
    }, indent=2) + "\n")
    for name, result in rankings.items():
        print(name, [(r["draw"], round(r["deviation_pp"], 2)) for r in result["top_10_by_k"]["1601"]])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for file in ("latents", "labels", "previous", "out"):
        parser.add_argument(file, type=Path)
    run(**vars(parser.parse_args()))

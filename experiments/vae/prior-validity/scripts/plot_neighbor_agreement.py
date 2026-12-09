"""Plot mean same-class cosine neighbor counts for each validity class."""
import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def whitened_embeddings(z):
    """Svendsen et al., Appendix B. Fit one unlabeled covariance for all draws."""
    centered = z.astype(np.float64) - z.mean(axis=0, dtype=np.float64)
    eigenvalues, eigenvectors = np.linalg.eigh(np.cov(centered, rowvar=False))
    shrinkage, epsilon = 0.15, 5e-8
    regularized = (1 - shrinkage) * eigenvalues + shrinkage * eigenvalues.mean() + epsilon
    return (centered @ eigenvectors) / np.sqrt(regularized), {
        "shrinkage": shrinkage, "epsilon": epsilon, "fit_count": len(z),
    }


def neighbor_counts(embeddings, valid, ks):
    z = embeddings
    n_neighbors = int(ks.max())
    counts = np.empty((len(z), len(ks)), dtype=np.int16)
    for start in range(0, len(z), 256):
        stop = min(start + 256, len(z))
        similarities = embeddings[start:stop] @ embeddings.T
        similarities[np.arange(stop - start), np.arange(start, stop)] = -np.inf
        top = np.argpartition(-similarities, n_neighbors - 1, axis=1)[:, :n_neighbors]
        top_similarity = np.take_along_axis(similarities, top, axis=1)
        order = np.argsort(-top_similarity, axis=1)
        neighbors = np.take_along_axis(top, order, axis=1)
        hits = valid[neighbors] == valid[start:stop, None]
        counts[start:stop] = np.cumsum(hits, axis=1, dtype=np.int16)[:, ks - 1]

    return counts


def run(latents, grid, out, *, similarity):
    with np.load(latents, allow_pickle=False) as data:
        z, valid = data["z"], data["valid"]
    ks = np.array([row["k"] for row in json.loads(grid.read_text())["cv"]])
    n_neighbors = int(ks.max())
    norms = np.linalg.norm(z, axis=1)
    if n_neighbors >= len(z) or np.any(norms == 0):
        raise ValueError("Cosine neighborhoods require nonzero vectors and k < sample count")
    if similarity == "wip":
        embeddings, whitening = whitened_embeddings(z)
    else:
        embeddings, whitening = z / norms[:, None], None
    counts = neighbor_counts(embeddings, valid, ks)

    summary = {"k": ks.tolist(), "similarity": similarity, "whitening": whitening, "includes_self": False}
    fig, axes = plt.subplots(2, 2, figsize=(13.2, 7.3), sharex=True, sharey="row", layout="constrained")
    title = "Whitened inner product" if similarity == "wip" else "Cosine similarity"
    fig.suptitle(f"Same-class neighbors among 10,000 VAE prior draws | {title}")
    positions = np.arange(len(ks))
    for column, (flag, label, color) in enumerate(((True, "Valid", "#006680"), (False, "Invalid", "#b94e2c"))):
        mask = valid == flag
        n = int(mask.sum())
        mean = counts[mask].mean(axis=0)
        baseline = (n - 1) / (len(z) - 1)
        summary[label.lower()] = {
            "points": n, "mean_same_class_count": mean.tolist(),
            "mean_same_class_fraction": (mean / ks).tolist(),
            "random_neighbor_fraction": baseline,
        }
        ax_count, ax_fraction = axes[:, column]
        ax_count.set_title(f"{label} draws (n={n:,})")
        ax_count.bar(positions, mean, bottom=0, color=color, alpha=0.86, label="Observed")
        ax_count.plot(positions, ks * baseline, color="#242424", linestyle="--", label="Random neighbors")
        ax_count.set_yscale("log")
        ax_count.set_ylim(0.2, max(ks) * 0.95)
        if column == 0:
            ax_count.legend(frameon=False, loc="upper left")
        ax_fraction.plot(positions, 100 * mean / ks, color=color, marker="o", markersize=4)
        ax_fraction.axhline(100 * baseline, color="#242424", linestyle="--")
        ax_fraction.set_xticks(positions, [f"{k:,}" for k in ks], rotation=43, ha="right")
        ax_fraction.set_xlabel("Number of nearest neighbors (k)")
        ax_fraction.set_ylim(0, 100)
        for ax in (ax_count, ax_fraction):
            ax.set_axisbelow(True)
            ax.grid(axis="y", alpha=0.2)
            ax.spines[["top", "right"]].set_visible(False)
    axes[0, 0].set_ylabel("Mean same-class count (log scale)")
    axes[1, 0].set_ylabel("Mean same-class fraction (%)")
    fig.savefig(out / f"{similarity}-neighbor-agreement.png", dpi=210)
    plt.close(fig)
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("latents", "grid", "out"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--similarity", choices=("cosine", "wip"), default="cosine")
    run(**vars(parser.parse_args()))

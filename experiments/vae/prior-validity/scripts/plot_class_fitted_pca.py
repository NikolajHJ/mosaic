"""Fit PCA separately on each validity class and project all draws into both spaces."""

import sys
from pathlib import Path

import matplotlib
import numpy as np
from sklearn.decomposition import PCA

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


def run(latents, out):
    with np.load(latents, allow_pickle=False) as data:
        z, valid = data["z"], data["valid"]

    fits = {"valid": PCA(n_components=2, svd_solver="full").fit(z[valid]),
            "invalid": PCA(n_components=2, svd_solver="full").fit(z[~valid])}
    projections = {name: pca.transform(z) for name, pca in fits.items()}
    bound = max(float(np.max(np.abs(points))) for points in projections.values()) * 1.04
    order = np.random.default_rng(17).permutation(len(z))
    palette = {False: "#b94e2c", True: "#006680"}
    colors = np.where(valid[order], palette[True], palette[False])
    figure, axes = plt.subplots(1, 2, figsize=(10.7, 5.5), sharex=True, sharey=True,
                               layout="constrained")
    figure.suptitle("All 10,000 VAE prior draws in two PCA spaces")
    for ax, (name, pca) in zip(axes, fits.items(), strict=True):
        ax.scatter(*projections[name][order].T, c=colors, s=6, alpha=0.28, linewidths=0)
        count = int(valid.sum()) if name == "valid" else int((~valid).sum())
        ax.set(title=f"PCA fitted on {count:,} {name} draws",
               xlabel=f"PC1 ({pca.explained_variance_ratio_[0]:.2%})",
               ylabel=f"PC2 ({pca.explained_variance_ratio_[1]:.2%})",
               xlim=(-bound, bound), ylim=(-bound, bound), aspect="equal")
        ax.grid(alpha=0.18)
        ax.set_axisbelow(True)
    handles = [
        Line2D([], [], marker="o", linestyle="none", color=palette[flag],
               label=f"{label} (n={np.count_nonzero(valid == flag):,})")
        for flag, label in ((True, "Valid"), (False, "Invalid"))
    ]
    figure.legend(handles=handles, ncols=2, loc="outside lower center", frameon=False)
    figure.savefig(out / "valid-and-invalid-pca.png", dpi=210)
    plt.close(figure)
    np.savez_compressed(out / "projections.npz", validity_mask=valid, **projections,
                        **{f"{name}_components": pca.components_ for name, pca in fits.items()},
                        **{f"{name}_mean": pca.mean_ for name, pca in fits.items()},
                        **{f"{name}_variance_ratio": pca.explained_variance_ratio_
                           for name, pca in fits.items()})
    print(f"Plotted {len(z):,} draws in each PCA space", flush=True)


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))

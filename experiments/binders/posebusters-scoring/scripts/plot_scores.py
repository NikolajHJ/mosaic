"""Render distributions and a pairwise matrix from the collected panel."""

import argparse
import csv
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator


MEASURES = (
    ("vina_kcal_mol", "Vina (kcal/mol)"),
    ("atom_contact", "Atom contact"),
    ("residue_contact", "Residue contact"),
    ("boltz_affinity_log10_ic50_um", "Boltz-2 affinity\nlog₁₀(IC₅₀ / µM)"),
    ("boltz_binder_probability", "Boltz-2 binder probability"),
    ("protenix_interface_pae_angstrom", "Protenix interface PAE (Å)"),
    ("protenix_pocket_pae_angstrom", "Protenix pocket PAE (Å)"),
)


def read_scores(path):
    with path.open(newline="") as stream:
        reader = csv.DictReader(stream, delimiter="\t")
        if not {"pair_id", *(key for key, _ in MEASURES)}.issubset(reader.fieldnames or ()):
            raise ValueError("Missing expected score columns")
        rows = list(reader)
    if not rows or len({row["pair_id"] for row in rows}) != len(rows):
        raise ValueError("Expected distinct protein–ligand pair IDs")
    values = {}
    for key, _ in MEASURES:
        scores = [(row["pair_id"], float(row[key])) for row in rows if row[key]]
        values[key] = {pair: score for pair, score in scores if math.isfinite(score)}
    return values, len(rows)


def style(ax, integer_y=False):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(alpha=0.17, linewidth=0.65)
    ax.set_axisbelow(True)
    ax.tick_params(labelsize=8, length=3)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=4, integer=integer_y))


def histogram(ax, values):
    ax.hist(values, bins=10, color="#087E8B", edgecolor="white", linewidth=0.7)
    ax.set_ylabel("Count")
    style(ax, integer_y=True)


def distributions(values, total, output):
    fig, grid = plt.subplots(2, 4, figsize=(13.6, 6), layout="constrained")
    fig.suptitle(f"Score distributions | {total} docked PoseBusters pairs", fontsize=16, fontweight="bold")
    for ax, (key, label) in zip(grid.flat, MEASURES):
        scores = values[key]
        histogram(ax, list(scores.values()))
        ax.set_title(label.replace("\n", " "), fontsize=10, loc="left")
        ax.text(0.98, 0.96, f"n = {len(scores)}", transform=ax.transAxes,
                ha="right", va="top", fontsize=8)
    grid.flat[-1].set_axis_off()
    fig.savefig(output, dpi=220)
    plt.close(fig)


def matrix(values, total, output):
    size = len(MEASURES)
    fig, grid = plt.subplots(size, size, figsize=(17, 15), layout="constrained")
    fig.suptitle(f"Pairwise scores | {total} docked PoseBusters pairs", fontsize=17, fontweight="bold")
    for i, (y_key, y_label) in enumerate(MEASURES):
        for j, (x_key, x_label) in enumerate(MEASURES):
            ax = grid[i, j]
            if j > i:
                ax.set_axis_off()
                continue
            x, y = values[x_key], values[y_key]
            if j == i:
                histogram(ax, list(x.values()))
                ax.set_title(x_label, fontsize=9, loc="left")
                if j:
                    ax.set_ylabel("")
                ax.text(0.98, 0.97, f"n = {len(x)}", transform=ax.transAxes,
                        ha="right", va="top", fontsize=7)
            else:
                common = [pair for pair in x if pair in y]
                ax.scatter([x[pair] for pair in common], [y[pair] for pair in common],
                           s=19, color="#086F89", alpha=0.67, linewidths=0)
                style(ax)
                if j == 0:
                    ax.set_ylabel(y_label, fontsize=9)
                if len(common) != total:
                    ax.text(0.98, 0.97, f"n = {len(common)}", transform=ax.transAxes,
                            ha="right", va="top", fontsize=7)
            if i == size - 1:
                ax.set_xlabel(x_label, fontsize=9)
    fig.savefig(output, dpi=210)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scores", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    values, total = read_scores(args.scores)
    args.output.mkdir(parents=True, exist_ok=True)
    distributions(values, total, args.output / "score-histograms.png")
    matrix(values, total, args.output / "score-pairs.png")
    print(f"Plotted {len(MEASURES)} distributions and {len(MEASURES) * (len(MEASURES) - 1) // 2} pairs from {total} rows")


if __name__ == "__main__":
    main()

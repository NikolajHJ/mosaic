"""Plot the seven grouped binding-control scores using available observations."""

import argparse
from collections import defaultdict
import csv
import math
from pathlib import Path

from plot_scores import MEASURES, plt, style

import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter


CLASSES = (
    ("negative", "Negative controls", "#087E8B"),
    ("positive", "Positive binders", "#B74415"),
)

LOWER_IS_BETTER = {
    "vina_kcal_mol",
    "boltz_affinity_log10_ic50_um",
    "protenix_interface_pae_angstrom",
    "protenix_pocket_pae_angstrom",
}


def load_scores(path, measures=MEASURES):
    with path.open(newline="") as stream:
        reader = csv.DictReader(stream, delimiter="\t")
        required = {"uniprot", "pair_id", "class", *(key for key, _ in measures)}
        if not required.issubset(reader.fieldnames or ()):
            raise ValueError("Missing grouped score columns")
        rows = list(reader)
    identities = {(row["uniprot"], row["pair_id"]) for row in rows}
    if not rows or len(identities) != len(rows):
        raise ValueError("Expected distinct protein–ligand assignments")
    if {row["class"] for row in rows} != {label for label, _, _ in CLASSES}:
        raise ValueError("Expected both positive binders and negative controls")

    scores = {}
    for key, _ in measures:
        measurements = {}
        for row in rows:
            cell = row[key]
            if cell:
                score = float(cell)
                if math.isfinite(score):
                    measurements[row["uniprot"], row["pair_id"]] = (row["class"], score)
        if not measurements:
            raise ValueError(f"No finite measurements for {key}")
        scores[key] = measurements
    return scores, len({row["uniprot"] for row in rows}), len(rows)


def paired_scores(measurements, key):
    """Yield the binder and available control scores, with higher always better."""
    direction = -1 if key in LOWER_IS_BETTER else 1
    binders = {}
    controls = defaultdict(list)
    for (protein, _), (kind, score) in measurements.items():
        oriented_score = direction * score
        if kind == "positive":
            if protein in binders:
                raise ValueError(f"Expected one known binder for {protein}")
            binders[protein] = oriented_score
        else:
            controls[protein].append(oriented_score)

    for protein in sorted(binders.keys() & controls.keys()):
        yield binders[protein], np.asarray(controls[protein])


def legend(ax):
    handles = [Line2D([], [], marker="o", linestyle="", color=color, label=label)
               for _, label, color in CLASSES]
    ax.set_axis_off()
    ax.legend(handles=handles, loc="center", frameon=False, fontsize=11)


def hist(ax, values, limits=None):
    edges = np.histogram_bin_edges([value for _, value in values.values()], bins=28, range=limits)
    for kind, _, color in CLASSES:
        data = np.asarray([value for label, value in values.values() if label == kind])
        if data.size:
            ax.hist(data, bins=edges, weights=np.full(data.size, 1 / data.size),
                    color=color, alpha=0.16, histtype="stepfilled")
            ax.hist(data, bins=edges, weights=np.full(data.size, 1 / data.size),
                    color=color, linewidth=1.3, histtype="step")
    style(ax)
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    if limits is not None:
        ax.set_xlim(limits)


def scatter(ax, x, y, x_limits=None):
    common = x.keys() & y.keys()
    for kind, _, color in CLASSES:
        paired = [(x[pair][1], y[pair][1]) for pair in sorted(common) if x[pair][0] == kind]
        if paired:
            x_values, y_values = zip(*paired)
            ax.scatter(x_values, y_values, s=8 if kind == "negative" else 14,
                       color=color, alpha=0.23 if kind == "negative" else 0.7,
                       linewidths=0)
    ax.text(0.98, 0.97, f"n = {len(common):,}", transform=ax.transAxes,
            ha="right", va="top", fontsize=7,
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.85, "pad": 1.5})
    style(ax)
    if x_limits is not None:
        ax.set_xlim(x_limits)


def distributions(scores, targets, output, vina_limits=None):
    fig, grid = plt.subplots(2, 4, figsize=(14.5, 6), layout="constrained")
    fig.suptitle(f"Score distributions | {targets} proteins", fontsize=16, fontweight="bold")
    for ax, (key, label) in zip(grid.flat, MEASURES):
        values = scores[key]
        hist(ax, values, vina_limits if key == "vina_kcal_mol" else None)
        ax.set_title(label.replace("\n", " "), fontsize=10, loc="left")
        ax.set_ylabel("Share of class")
        counts = {kind: sum(item[0] == kind for item in values.values()) for kind, _, _ in CLASSES}
        ax.set_xlabel(f"{counts['positive']:,} binders · {counts['negative']:,} controls", fontsize=8)
    legend(grid.flat[-1])
    fig.savefig(output, dpi=220)
    plt.close(fig)


def matrix(scores, targets, output, vina_limits=None, *, measures=MEASURES, title=None):
    size = len(measures)
    fig, grid = plt.subplots(size, size, figsize=(17, 15), layout="constrained")
    fig.suptitle(title or f"Pairwise scores | {targets} proteins", fontsize=17, fontweight="bold")
    for i, (y_key, y_label) in enumerate(measures):
        for j, (x_key, x_label) in enumerate(measures):
            ax = grid[i, j]
            if j > i:
                ax.set_axis_off()
                continue
            x_limits = vina_limits if x_key == "vina_kcal_mol" else None
            if i == j:
                hist(ax, scores[x_key], x_limits)
                ax.set_title(x_label, fontsize=9, loc="left")
                if i == 0:
                    ax.set_ylabel("Share of class")
            else:
                scatter(ax, scores[x_key], scores[y_key], x_limits)
                if j == 0:
                    ax.set_ylabel(y_label, fontsize=9)
            if i == size - 1:
                ax.set_xlabel(x_label, fontsize=9)
    legend(grid[0, 3])
    fig.savefig(output, dpi=210)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scores", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--vina-max", type=float, help="Upper visible limit for Vina panels")
    args = parser.parse_args()
    scores, targets, assignments = load_scores(args.scores)
    args.output.mkdir(parents=True, exist_ok=True)
    vina_limits = None
    if args.vina_max is not None:
        energies = [value for _, value in scores["vina_kcal_mol"].values()]
        minimum = min(energies)
        if not math.isfinite(args.vina_max) or args.vina_max <= minimum:
            parser.error("--vina-max must be finite and greater than the minimum Vina score")
        vina_limits = (minimum - 0.02 * (args.vina_max - minimum), args.vina_max)
        hidden = sum(value > args.vina_max for value in energies)
        print(f"Vina display upper limit {args.vina_max:g} kcal/mol. {hidden} scores above the axis limit.")
    distributions(scores, targets, args.output / "score-histograms.png", vina_limits)
    matrix(scores, targets, args.output / "score-pairs.png", vina_limits)
    print(f"Plotted seven distributions and 21 measure pairs from {assignments} assignments.")
    for key, _ in MEASURES:
        print(f"{key}: {len(scores[key])} finite values")


if __name__ == "__main__":
    main()

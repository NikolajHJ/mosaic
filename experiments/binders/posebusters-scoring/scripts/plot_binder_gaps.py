"""Plot within-protein score gaps to the median and strongest scored control."""

import argparse
from pathlib import Path

from plot_grouped_scores import load_scores, paired_scores
from plot_scores import MEASURES, plt, style

import numpy as np
from matplotlib.ticker import PercentFormatter


def plot_gaps(scores, targets, output):
    fig, grid = plt.subplots(len(MEASURES), 2, figsize=(10.5, 15.4), sharex="row", sharey="row")
    fig.subplots_adjust(left=0.11, right=0.97, top=0.903, bottom=0.081, wspace=0.15, hspace=0.79)
    fig.suptitle("Within-protein binder score gaps", fontsize=18, fontweight="bold", y=0.981)
    fig.text(0.54, 0.951, "Positive gaps favor the known binder. Both panels in a row use the same scale.",
             ha="center", color="#46535B", fontsize=10)
    fig.text(0.31, 0.925, "vs. median control", ha="center", fontsize=13, fontweight="semibold")
    fig.text(0.77, 0.925, "vs. strongest control", ha="center", fontsize=13, fontweight="semibold")
    fig.supylabel("Share of proteins per bin", x=0.025, fontsize=11)
    fig.supxlabel("Score gap in the metric’s original units", x=0.54, y=0.042, fontsize=11)
    fig.text(0.11, 0.017, f"{targets} proteins in the panel · One gap per protein and comparison · "
             "Dashed line marks equal scores", color="#46535B", fontsize=9)

    for axes, (key, label) in zip(grid, MEASURES):
        gaps = np.asarray([
            (binder - np.median(controls), binder - np.max(controls))
            for binder, controls in paired_scores(scores[key], key)
        ])
        axes[0].set_title(label.replace("\n", " "), loc="left", fontsize=10, fontweight="semibold")
        axes[0].set_title(f"n = {len(gaps)}", loc="right", fontsize=9, color="#46535B")
        limit = np.max(np.abs(gaps)) if gaps.size else 0
        edges = np.linspace(-(limit or 0.01), limit or 0.01, 29)

        for column, ax in enumerate(axes):
            style(ax)
            ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
            ax.set_xlim(edges[0], edges[-1])
            if gaps.size:
                counts, _ = np.histogram(gaps[:, column], bins=edges)
                ax.stairs(counts / len(gaps), edges, fill=True, color="#087E8B")
            else:
                ax.text(0.5, 0.5, "No paired scores", transform=ax.transAxes, ha="center", va="center")
            ax.axvline(0, color="#A54421", linestyle="--", linewidth=1.25, zorder=3)

        if gaps.size:
            print(f"{key}: n={len(gaps)}, median gaps = {np.median(gaps, axis=0).tolist()}, "
                  f"positive gaps = {np.count_nonzero(gaps > 0, axis=0).tolist()}")

    fig.savefig(output, dpi=220)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scores", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    scores, targets, _ = load_scores(args.scores)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    plot_gaps(scores, targets, args.output)


if __name__ == "__main__":
    main()

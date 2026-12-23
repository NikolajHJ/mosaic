"""Plot histograms of known binder ranks against each protein's scored controls."""

import argparse
from pathlib import Path

from plot_grouped_scores import load_scores, paired_scores
from plot_scores import MEASURES, plt, style

import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter


RANK_CENTERS = np.arange(0, 101, 10) / 100
RANK_EDGES = np.arange(-5, 106, 10) / 100
UNIFORM_REFERENCE = 1 / RANK_CENTERS.size
REFERENCE_STYLE = {"color": "#A54421", "linestyle": "--", "linewidth": 1.4}


def control_win_share(binder, negatives):
    wins = np.count_nonzero(binder > negatives, axis=0)
    ties = np.count_nonzero(binder == negatives, axis=0)
    return (wins + 0.5 * ties) / len(negatives)


def binder_ranks(measurements, key):
    return np.asarray([
        control_win_share(binder, negatives)
        for binder, negatives in paired_scores(measurements, key)
    ])


def rank_histogram(ax, ranks, label):
    style(ax)
    ax.set_title(label, loc="left", fontsize=10, fontweight="semibold", pad=10)
    ax.set(xlim=(RANK_EDGES[0], RANK_EDGES[-1]), xticks=RANK_CENTERS[::2])
    ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.tick_params(labelbottom=True)
    ax.axhline(UNIFORM_REFERENCE, zorder=3, **REFERENCE_STYLE)
    counts, _ = np.histogram(ranks, bins=RANK_EDGES)
    if ranks.size:
        ax.bar(RANK_CENTERS, counts / ranks.size, width=0.083, color="#087E8B")
        ax.text(0, -0.21, f"n = {ranks.size}  ·  median {np.median(ranks):.0%}",
                transform=ax.transAxes, fontsize=8.5, color="#46535B")
    else:
        ax.text(0.5, 0.5, "No paired scores", transform=ax.transAxes, ha="center", va="center")
    return counts


def rank_reference_handle():
    return Line2D([], [], label=f"Uniform rank reference ({UNIFORM_REFERENCE:.1%} per bin)",
                  **REFERENCE_STYLE)


def plot_ranks(scores, targets, output):
    fig, grid = plt.subplots(2, 4, figsize=(13.8, 6.7), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.075, right=0.98, bottom=0.17, top=0.84, wspace=0.2, hspace=0.45)
    fig.suptitle("How each known binder ranks against its own controls", y=0.965,
                 fontsize=17, fontweight="bold")
    fig.text(0.5, 0.9, "A rank of 20% means the binder beat about one fifth of its scored controls.",
             ha="center", fontsize=10, color="#46535B")
    fig.supxlabel("Share of the same protein’s negative controls beaten", y=0.081, fontsize=11)
    fig.supylabel("Share of proteins per bin", x=0.018, fontsize=11)
    fig.text(0.075, 0.026, f"One binder per protein · {targets} proteins in the panel · "
             "Bins are centered every 10 percentage points · Ties count as half a win",
             fontsize=9, color="#46535B")
    for ax, (key, label) in zip(grid.flat, MEASURES):
        ranks = binder_ranks(scores[key], key)
        counts = rank_histogram(ax, ranks, label.split("\n")[0])
        print(f"{key}: n={ranks.size}, bin counts={counts.tolist()}")

    legend_ax = grid.flat[-1]
    legend_ax.set_axis_off()
    legend_ax.legend(
        handles=[rank_reference_handle()],
        loc="center", frameon=False, handlelength=2.6, fontsize=10,
    )
    fig.savefig(output, dpi=220)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scores", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    scores, targets, _ = load_scores(args.scores)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    plot_ranks(scores, targets, args.output)


if __name__ == "__main__":
    main()

"""Compare weighted Boltz and Vina ensembles on matched within-protein ranks."""

import argparse
from collections import defaultdict
from pathlib import Path

from plot_binder_ranks import control_win_share, rank_histogram, rank_reference_handle
from plot_grouped_scores import LOWER_IS_BETTER, load_scores
from plot_scores import plt

import numpy as np


METRICS = (
    "boltz_affinity_log10_ic50_um",
    "boltz_binder_probability",
    "vina_kcal_mol",
)

ENSEMBLES = (
    ("Equal weights", (1, 1, 1)),
    ("More weight on Boltz affinity", (3, 1, 1)),
    ("More weight on Boltz binder probability", (1, 3, 1)),
    ("More weight on Vina", (1, 1, 3)),
)


def ensemble_ranks(scores):
    common_pairs = set.intersection(*(set(scores[key]) for key in METRICS))
    directions = [-1 if key in LOWER_IS_BETTER else 1 for key in METRICS]
    weights = np.asarray([weights for _, weights in ENSEMBLES]).T
    groups = defaultdict(list)
    for pair in sorted(common_pairs):
        kind = scores[METRICS[0]][pair][0]
        values = [scores[key][pair][1] * direction for key, direction in zip(METRICS, directions)]
        groups[pair[0]].append((kind, values))

    rank_rows = []
    control_count = 0
    for protein, group in groups.items():
        kinds, values = zip(*group)
        positive = np.asarray(kinds) == "positive"
        if not positive.any() or positive.all():
            continue
        if np.count_nonzero(positive) != 1:
            raise ValueError(f"Expected one known binder for {protein}")
        values = np.asarray(values)
        # Twice the midrank keeps ties exact. All three share the same scale within a protein.
        wins = np.count_nonzero(values[:, None, :] > values[None, :, :], axis=1)
        ties = np.count_nonzero(values[:, None, :] == values[None, :, :], axis=1) - 1
        ensemble_scores = (2 * wins + ties) @ weights
        binder, = ensemble_scores[positive]
        controls = ensemble_scores[~positive]
        rank_rows.append(control_win_share(binder, controls))
        control_count += len(controls)

    if not rank_rows:
        raise ValueError("No proteins have a binder and negative controls scored by all three metrics")
    return np.asarray(rank_rows).T, control_count


def plot_ensembles(ranks, control_count, output):
    fig, grid = plt.subplots(2, 2, figsize=(10.8, 7.3), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.1, right=0.98, bottom=0.2, top=0.82, wspace=0.16, hspace=0.55)
    fig.suptitle("Binder ranks from Boltz-2 and Vina ensembles", fontsize=17, fontweight="bold", y=0.965)
    fig.text(0.5, 0.907, "Weights shown as Boltz affinity / Boltz binder probability / Vina",
             ha="center", color="#46535B", fontsize=10)
    fig.supxlabel("Share of the same protein’s negative controls beaten", y=0.103, fontsize=11)
    fig.supylabel("Share of proteins per bin", x=0.02, fontsize=11)
    fig.legend(handles=[rank_reference_handle()], loc="lower center",
               bbox_to_anchor=(0.5, 0.045), frameon=False, fontsize=9)
    fig.text(0.5, 0.025, f"Same {ranks.shape[1]} proteins and {control_count:,} scored controls in every panel · "
             "Ties count as half a win", ha="center", fontsize=9, color="#46535B")

    for ax, rank, (name, weights) in zip(grid.flat, ranks, ENSEMBLES):
        percentages = " / ".join(f"{weight / sum(weights):.0%}" for weight in weights)
        weight_label = "⅓ / ⅓ / ⅓" if name == "Equal weights" else percentages
        counts = rank_histogram(ax, rank, f"{name}  ·  {weight_label}")
        print(f"{name}: n={rank.size}, median={np.median(rank):.1%}, "
              f"beats every scored control={np.mean(rank == 1):.1%}, bins={counts.tolist()}")

    fig.savefig(output, dpi=220)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scores", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    scores, _, _ = load_scores(args.scores)
    ranks, control_count = ensemble_ranks(scores)
    print(f"Matched set: {ranks.shape[1]} proteins, {control_count} controls")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    plot_ensembles(ranks, control_count, args.output)


if __name__ == "__main__":
    main()

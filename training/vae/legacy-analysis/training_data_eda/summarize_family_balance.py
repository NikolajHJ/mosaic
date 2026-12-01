"""Report family prevalence and the contribution of the size distribution."""

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


BANDS = {"all": (1, 50), "1–10": (1, 10), "11–14": (11, 14), "1–14": (1, 14), "15–31": (15, 31),
         "32–40": (32, 40), "41–50": (41, 50)}


def summarize(path):
    rows = defaultdict(lambda: np.zeros((51, 2), dtype=np.int64))
    with path.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            rows[row["family"]][int(row["heavy_atoms"])] = [row["in_parent"], row["in_training"]]
    counts = rows.pop("all")
    estimates = []
    for family, values in sorted(rows.items()):
        if np.any(values > counts) or np.any(values[:, 1] > values[:, 0]):
            raise ValueError(f"Inconsistent counts for {family}")
        for band, (lo, hi) in BANDS.items():
            parent_by_size, train_by_size = counts[lo:hi+1].T
            parent_pos, train_pos = values[lo:hi+1].T
            n_parent, n_train = int(parent_by_size.sum()), int(train_by_size.sum())
            if not n_train:
                continue
            parent_rate = 100 * int(parent_pos.sum()) / n_parent
            train_rate = 100 * int(train_pos.sum()) / n_train
            by_size = np.divide(parent_pos, parent_by_size, out=np.zeros(len(parent_pos)), where=parent_by_size > 0)
            expected = 100 * float(by_size @ train_by_size) / n_train
            estimates.append({
                "family": family, "heavy_atom_band": band,
                "parent_n": n_parent, "training_n": n_train,
                "parent_hits": int(parent_pos.sum()), "training_hits": int(train_pos.sum()),
                "parent_pct": parent_rate, "training_pct": train_rate,
                "training_to_parent_ratio": train_rate / parent_rate if parent_rate else None,
                "expected_training_pct_from_size_mix": expected,
                "training_minus_size_expected_pp": train_rate - expected,
            })
    return estimates


def plot(exact, sample, output):
    by_family = {(r["family"], r["heavy_atom_band"]): r for r in exact}
    bands = ["1–10", "11–14", "15–31", "32–40", "41–50"]
    fields = ("parent", "training")
    colors = ("#aabbbd", "#16766b")
    fig, (acid, motifs) = plt.subplots(1, 2, figsize=(11.4, 4.7), layout="constrained")
    for offset, field, color in zip((-.18, .18), fields, colors):
        acid_values = [1000 * by_family["simple_fatty_acid_c4plus", band][field+"_pct"] for band in bands]
        acid.bar(np.arange(len(bands)) + offset, acid_values, width=.35, label=field.capitalize(), color=color)
    acid.set(xticks=range(len(bands)), xticklabels=bands, xlabel="Heavy atoms",
             ylabel="Molecules per 100,000 at that size",
             title="Simple free fatty acids · full census")
    acid.legend(frameon=False)
    rows_by_name = {r["family"]: r for r in sample if r["heavy_atom_band"] == "all"}
    keys = ("acyclic_carboxyl", "acyclic_8_carbon_path", "acyclic_20plus_rotatable_bonds",
            "alpha_amino_acid_motif", "carboxyl")
    labels = ("Acyclic acid / carboxylate", "Acyclic, 8-carbon path", "Acyclic, ≥20 rotatable bonds",
              "α-amino acid motif", "Any acid / carboxylate")
    for offset, field, color in zip((-.18, .18), fields, colors):
        motifs.barh(np.arange(len(keys)) + offset, [rows_by_name[name][field+"_pct"] for name in keys],
                    height=.34, color=color)
    motifs.set(yticks=range(len(keys)), yticklabels=labels, xlabel="Share of molecules (%)",
               title="Related motifs · uniform parent sample")
    motifs.invert_yaxis()
    for ax in (acid, motifs):
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Fatty acids and flexible chemistry in the VAE training view", fontsize=15)
    with output.open("xb") as handle:
        fig.savefig(handle, format="png", dpi=170, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    exact, sample = (summarize(args.directory / name) for name in ("exact.csv", "sample.csv"))
    with (args.directory / "comparison.json").open("x", encoding="utf-8") as handle:
        json.dump(dict(exact=exact, sample=sample), handle, indent=2, allow_nan=False)
    plot(exact, sample, args.directory / "family_balance.png")

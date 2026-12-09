"""Join predicted scores by sample ID and render a scatterplot matrix."""

import csv
import json
import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator


VARIABLES = (
    ("vina_kcal_mol", "Vina (kcal/mol)"),
    ("atom_contact", "Atom contact probability"),
    ("residue_contact", "Residue contact probability"),
    ("boltz_affinity_log10_ic50_um", "Boltz-2 log₁₀(IC₅₀ / µM)"),
    ("protenix_ipae_angstrom", "Protenix iPAE (Å)"),
)


def join(attempt):
    samples = json.loads((attempt / "score-inputs.json").read_text())["samples"]
    ipae = {}
    for path in sorted((attempt / "ipae").glob("group-*.jsonl")):
        for line in path.read_text().splitlines():
            row = json.loads(line)
            if row["sample_id"] in ipae:
                raise ValueError(f"Duplicate iPAE for {row['sample_id']}")
            ipae[row["sample_id"]] = row["protenix_ipae_angstrom"]

    rows, missing = [], []
    for sample in samples:
        group = f"group-{sample['group']:02d}"
        identifier = sample["boltz_id"]
        file = (attempt / "boltz" / group / f"boltz_results_{group}"
                / "predictions" / identifier / f"affinity_{identifier}.json")
        if not file.exists() or sample["sample_id"] not in ipae:
            missing.append({"sample_id": sample["sample_id"], "boltz_id": identifier,
                            "boltz_missing": not file.exists(), "ipae_missing": sample["sample_id"] not in ipae})
            continue
        affinity = json.loads(file.read_text())
        record = {key: sample[key] for key in ("sample_id", "kind", "smiles", "vina_kcal_mol",
                                               "atom_contact", "residue_contact")}
        record.update({
            "boltz_affinity_log10_ic50_um": affinity["affinity_pred_value"],
            "boltz_binder_probability": affinity["affinity_probability_binary"],
            "protenix_ipae_angstrom": ipae[sample["sample_id"]],
        })
        if any(not math.isfinite(record[key]) for key, _ in VARIABLES):
            raise ValueError(f"Nonfinite score for {sample['sample_id']}")
        rows.append(record)

    if missing:
        (attempt / "missing-scores.json").write_text(json.dumps(missing, indent=2) + "\n")
        raise ValueError(f"Missing Boltz or iPAE scores for {len(missing)} samples")
    return rows


def plot(rows, output, *, expected_prior=1000):
    colors = {"prior": "#006680", "optimized": "#d97706", "jq1": "#a61b62"}
    prior = [row for row in rows if row["kind"] == "prior"]
    highlights = [row for row in rows if row["kind"] != "prior"]
    if len(prior) != expected_prior or sum(row["kind"] == "jq1" for row in highlights) != 1:
        raise ValueError("Unexpected count of prior samples or JQ1 controls")
    limits = {}
    for key, _ in VARIABLES:
        lo, hi = min(row[key] for row in rows), max(row[key] for row in rows)
        padding = max((hi - lo) * 0.045, 1e-4)
        limits[key] = (lo - padding, hi + padding)

    size = len(VARIABLES)
    fig, grid = plt.subplots(size, size, figsize=(13.1, 12.15), layout="constrained")
    fig.suptitle("BRD4 ligand scoring", fontsize=18, fontweight="bold")
    for y_index, (y, y_label) in enumerate(VARIABLES):
        for x_index, (x, x_label) in enumerate(VARIABLES):
            ax = grid[y_index, x_index]
            if x_index > y_index:
                ax.set_axis_off()
                continue
            if x_index == y_index:
                ax.hist([row[x] for row in prior], bins=25, color=colors["prior"], alpha=0.72)
                for row in highlights:
                    ax.axvline(row[x], color=colors[row["kind"]], linewidth=1.8, alpha=0.85)
                ax.set_title(x_label, loc="left", fontsize=10)
                if x_index == 0:
                    ax.set_ylabel("Count")
            else:
                ax.scatter([row[x] for row in prior], [row[y] for row in prior],
                           s=5 if expected_prior > 1000 else 7, color=colors["prior"],
                           alpha=0.12 if expected_prior > 1000 else 0.34, linewidths=0)
                for row in highlights:
                    kind = row["kind"]
                    ax.scatter(row[x], row[y], s=76 if kind == "jq1" else 48, color=colors[kind],
                               edgecolors="#241921", linewidths=0.65, zorder=4)
                ax.set_ylim(limits[y])
                if x_index == 0:
                    ax.set_ylabel(y_label)
            if y_index == size - 1:
                ax.set_xlabel(x_label)
            ax.set_xlim(limits[x])
            ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
            ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
            ax.tick_params(labelsize=8, length=3)
            ax.spines[["top", "right"]].set_visible(False)
            ax.set_axisbelow(True)
            ax.grid(alpha=0.16, linewidth=0.55)

    groups = [("prior", f"{expected_prior:,} VAE prior samples"), ("jq1", "JQ1")]
    count = sum(row["kind"] == "optimized" for row in highlights)
    if count:
        groups.append(("optimized", f"Optimized molecules above 0.40 ({count})"))
    handles = [
        Line2D([0], [0], color=colors[kind], marker="o", markersize=8, linewidth=0, label=label)
        for kind, label in groups
    ]
    grid[0, 3].legend(handles=handles, loc="center left", frameon=False, fontsize=10)
    fig.savefig(output, dpi=220)
    plt.close(fig)


def run(attempt):
    rows = join(attempt)
    with (attempt / "all-scores.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    plot(rows, attempt / "score-matrix.png")
    print(f"Plotted {len(rows)} matched molecules")


if __name__ == "__main__":
    run(Path(sys.argv[1]))

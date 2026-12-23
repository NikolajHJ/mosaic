"""Compare saved Boltz and Vina scores with exact experimental assay values."""

import argparse
from collections import Counter
import csv
import json
import math
from pathlib import Path

from plot_scores import plt, style


ENDPOINTS = ("IC50", "Kd", "Ki")
TEMPERATURE_K = 298.15
GAS_CONSTANT = 0.00198720425864083  # kcal mol^-1 K^-1


def finite(value):
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError):
        return False


def exact_measurements(scores_path, groups_path):
    groups = json.loads(groups_path.read_text())
    evidence = {}
    for group in groups:
        for index, record in enumerate([group["binder"], *group["negatives"]]):
            pair = f"negative-{index:02d}" if index else "positive"
            evidence[group["uniprot"], pair] = record

    selected = []
    with scores_path.open(newline="") as stream:
        for row in csv.DictReader(stream, delimiter="\t"):
            record = evidence[row["uniprot"], row["pair_id"]]
            if record["smiles"] != row["smiles"]:
                raise ValueError(f"Assay identity mismatch for {row['uniprot']} {row['pair_id']}")
            value = record.get("value_nM")
            endpoint = record.get("endpoint")
            if record.get("relation") != "=" or endpoint not in ENDPOINTS or not finite(value) or float(value) <= 0:
                continue
            nm = float(value)
            selected.append({
                "uniprot": row["uniprot"], "pair_id": row["pair_id"], "class": row["class"],
                "endpoint": endpoint, "experimental_nM": nm,
                "experimental_log10_uM": math.log10(nm / 1000),
                "boltz_affinity_log10_ic50_um": float(row["boltz_affinity_log10_ic50_um"])
                if finite(row["boltz_affinity_log10_ic50_um"]) else None,
                "vina_kcal_mol": float(row["vina_kcal_mol"]) if finite(row["vina_kcal_mol"]) else None,
                "experimental_delta_g_kcal_mol": GAS_CONSTANT * TEMPERATURE_K * math.log(nm * 1e-9)
                if endpoint == "Kd" else None,
            })
    return selected


def identity_line(ax, x, y):
    low, high = min(min(x), min(y)), max(max(x), max(y))
    margin = max((high - low) * 0.06, 0.1)
    limits = (low - margin, high + margin)
    ax.plot(limits, limits, "--", color="#777C83", linewidth=1, zorder=0)
    ax.set(xlim=limits, ylim=limits, aspect="equal")


def plot(rows, output):
    affinity = [row for row in rows if row["boltz_affinity_log10_ic50_um"] is not None]
    energy = [row for row in rows if row["experimental_delta_g_kcal_mol"] is not None
              and row["vina_kcal_mol"] is not None]
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.4), layout="constrained")
    title = "Predicted versus experimentally measured binding"
    if {row["class"] for row in affinity + energy} == {"positive"}:
        title = "Known binders | predicted versus experimentally measured binding"
    fig.suptitle(title, fontsize=16, fontweight="bold")
    ax = axes[0]
    for endpoint, color, marker in zip(ENDPOINTS, ("#087E8B", "#B74415", "#5B69AD"), ("o", "s", "^")):
        values = [row for row in affinity if row["endpoint"] == endpoint]
        if values:
            ax.scatter([row["experimental_log10_uM"] for row in values],
                       [row["boltz_affinity_log10_ic50_um"] for row in values],
                       label=f"{endpoint} (n={len(values)})", color=color, marker=marker,
                       s=24, alpha=0.75, linewidths=0)
    if affinity:
        identity_line(ax, [row["experimental_log10_uM"] for row in affinity],
                      [row["boltz_affinity_log10_ic50_um"] for row in affinity])
        ax.legend(frameon=False, loc="best", fontsize=8)
    ax.set(title=f"Boltz-2 affinity | n = {len(affinity)}",
           xlabel="Experimental log₁₀(affinity / µM)", ylabel="Predicted log₁₀(IC₅₀ / µM)")
    ax = axes[1]
    if energy:
        x = [row["experimental_delta_g_kcal_mol"] for row in energy]
        y = [row["vina_kcal_mol"] for row in energy]
        ax.scatter(x, y, color="#B74415", s=27, alpha=0.75, linewidths=0)
        identity_line(ax, x, y)
    ax.set(title=f"Vina vs. Kd-derived free energy | n = {len(energy)}",
           xlabel="Experimental ΔG° at 298.15 K (kcal/mol)", ylabel="Vina (kcal/mol)")
    for ax in axes:
        style(ax)
    fig.supxlabel("Exact assay values (=) only. Dashed lines indicate numerical equality.", fontsize=9)
    fig.savefig(output, dpi=220)
    plt.close(fig)
    print(f"Exact evidence: {len(rows)} assignments; endpoints {dict(Counter(row['endpoint'] for row in rows))}")
    print(f"Affinity panel: {len(affinity)} assignments; endpoints {dict(Counter(row['endpoint'] for row in affinity))}")
    print(f"Vina/Kd panel: {len(energy)} assignments")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scores", type=Path)
    parser.add_argument("groups", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    rows = exact_measurements(args.scores, args.groups)
    if not rows:
        raise ValueError("No exact experimental affinity measurements")
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "experimental-score-pairs.tsv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys(), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)
    plot(rows, args.output / "experimental-vs-predicted.png")


if __name__ == "__main__":
    main()

"""Export the matched scores and three paired scatter plots."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def build(attempt):
    rows = []
    for group in range(1, 6):
        path = attempt / "contacts" / f"group-{group}.jsonl"
        with path.open() as stream:
            rows.extend(json.loads(line) for line in stream)
    if len(rows) != 1000 or len({row["sample_id"] for row in rows}) != 1000:
        raise ValueError("The plots require all 1,000 matched samples")
    with (attempt / "paired-scores.csv").open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    axes_spec = (
        ("vina_kcal_mol", "atom_contact", "Vina (kcal/mol)", "Atom contact probability"),
        ("vina_kcal_mol", "residue_contact", "Vina (kcal/mol)", "Residue contact probability"),
        ("atom_contact", "residue_contact", "Atom contact probability", "Residue contact probability"),
    )
    fig, panels = plt.subplots(1, 3, figsize=(13.2, 4.25), layout="constrained")
    fig.suptitle("BRD4 JQ1 pocket | 1,000 VAE prior samples", fontsize=15, fontweight="bold")
    for ax, (x, y, x_label, y_label) in zip(panels, axes_spec, strict=True):
        ax.scatter([row[x] for row in rows], [row[y] for row in rows],
                   s=12, alpha=0.4, color="#006680", linewidths=0, rasterized=True)
        ax.set(xlabel=x_label, ylabel=y_label)
        ax.grid(alpha=0.2)
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(attempt / "paired-plots.png", dpi=210)
    fig.savefig(attempt / "paired-plots.pdf")
    plt.close(fig)
    (attempt / "summary.json").write_text(json.dumps({
        "matched_samples": len(rows),
        "unique_canonical_smiles": len({row["smiles"] for row in rows}),
        "contact_scores": "relaxed decoded graphs",
        "vina_scores": "connected sanitized argmax SMILES",
    }, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("attempt", type=Path)
    build(parser.parse_args().attempt)


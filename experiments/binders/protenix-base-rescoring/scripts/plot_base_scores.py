"""Render the grouped pairwise matrix with Protenix-Base scores."""

import argparse
import csv
import math
from pathlib import Path

from plot_grouped_scores import load_scores, matrix


MEASURES = (
    ("vina_kcal_mol", "Vina (kcal/mol)"),
    ("base_atom_contact", "Base atom contact"),
    ("base_residue_contact", "Base residue contact"),
    ("boltz_affinity_log10_ic50_um", "Boltz-2 affinity\nlog₁₀(IC₅₀ / µM)"),
    ("boltz_binder_probability", "Boltz-2 binder probability"),
    ("base_protenix_interface_pae_angstrom", "Base interface PAE (Å)"),
    ("base_protenix_pocket_pae_angstrom", "Base pocket PAE (Å)"),
)


def merge_base_scores(original, additional, output):
    with original.open(newline="") as stream:
        rows = list(csv.DictReader(stream, delimiter="\t"))
    identities = {(row["uniprot"], row["pair_id"]): row for row in rows}
    if len(identities) != len(rows):
        raise ValueError("Duplicate assignments in the original score table")
    base_keys = [key for key, _ in MEASURES if key.startswith("base_")]
    with additional.open(newline="") as stream:
        seen = set()
        for row in csv.DictReader(stream, delimiter="\t"):
            identity = (row["uniprot"], row["pair_id"])
            if identity in seen or identity not in identities:
                raise ValueError(f"Unexpected retry assignment {identity}")
            seen.add(identity)
            saved = identities[identity]
            if (saved["class"], saved["smiles"]) != (row["class"], row["smiles"]):
                raise ValueError(f"Retry assignment does not match {identity}")
            for key in base_keys:
                cell = row[key]
                if cell and math.isfinite(float(cell)):
                    saved[key] = cell

    fields = ("uniprot", "pair_id", "class", "smiles", *(key for key, _ in MEASURES))
    with output.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, delimiter="\t", extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scores", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--additional-scores", type=Path, help="Merge finite Base results from a retry")
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    source = args.scores
    if args.additional_scores is not None:
        source = args.output.parent / "merged-plot-scores.tsv"
        merge_base_scores(args.scores, args.additional_scores, source)
    scores, targets, assignments = load_scores(source, measures=MEASURES)
    base_sets = [set(scores[key]) for key, _ in MEASURES if key.startswith("base_")]
    complete = len(set.intersection(*base_sets))
    energies = [value for _, value in scores["vina_kcal_mol"].values()]
    minimum = min(energies)
    vina_limits = (1.02 * minimum, 0) if minimum < 0 else None
    title = f"Protenix-Base pairwise scores | {targets} proteins\n{complete:,} of {assignments:,} assignments with all four Base scores"
    matrix(scores, targets, args.output, vina_limits, measures=MEASURES, title=title)
    print(f"Rendered {assignments} assignments with {complete} complete Base readouts.")


if __name__ == "__main__":
    main()

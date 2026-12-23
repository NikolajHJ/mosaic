"""Screen an independently curated ChEMBL35 benchmark for measured controls."""

import argparse
from collections import defaultdict, Counter
import csv
import json
import math
from pathlib import Path

from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator


def read(path):
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def number(value):
    try:
        result = float(value)
        return result if math.isfinite(result) else None
    except (TypeError, ValueError):
        return None


def candidates(path, max_similarity=0.70, weak_min_um=10):
    proteins = {r["UniProt_ID"]: r for r in read(path / "Data_S1_target_aaseq.csv")}
    measurements = defaultdict(list)
    for row in read(path / "Data_S2_curated_data_records.csv"):
        if row["Activity_type"] in {"Kd", "Ki", "IC50"}:
            measurements[row["UniProt_ID"], row["ChEMBL_ID"]].append(row)

    result = []
    for (target, ligand), records in measurements.items():
        protein = proteins[target]
        if not protein["PDB_ID"]:
            continue
        scores = [number(row["pChEMBL_value"]) for row in records]
        similarities = [number(row["Compound_structural_similarity"]) for row in records]
        if None in scores or None in similarities:
            continue
        if max(similarities) > max_similarity:
            continue
        if min(scores) >= 6:
            kind = "strong"
        elif max(scores) <= 6 - math.log10(weak_min_um):
            kind = "weak"
        else:
            continue
        result.append({
            "uniprot": target, "chembl_id": ligand, "class": kind,
            "target_name": protein["Target_name"], "pdb_id": protein["PDB_ID"],
            "pdb_chain": protein["PDB_strand_ID"], "smiles": records[0]["SMILES"],
            "endpoints": ",".join(sorted({row["Activity_type"] for row in records})),
            "min_pchembl": min(scores), "max_pchembl": max(scores),
            "max_chembl34_tanimoto": max(similarities),
            "max_pre_cutoff_pdb_sequence_identity_pct": number(protein["Sequence_identity"]),
        })
    return result


def matched(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["uniprot"]].append(row)
    return {key: values for key, values in groups.items()
            if {r["class"] for r in values} == {"strong", "weak"}}


def diverse(groups, max_similarity=0.70):
    generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    selected = []
    for rows in groups.values():
        by_class = defaultdict(list)
        for row in sorted(rows, key=lambda row: (row["max_chembl34_tanimoto"], row["chembl_id"])):
            mol = Chem.MolFromSmiles(row["smiles"])
            if mol is not None:
                by_class[row["class"]].append((row, generator.GetFingerprint(mol)))
        strong, weak = by_class["strong"], by_class["weak"]
        if not strong or not weak:
            continue
        best = min((DataStructs.TanimotoSimilarity(p[1], n[1]), i, j)
                   for i, p in enumerate(strong) for j, n in enumerate(weak))
        similarity, i, j = best
        if similarity > max_similarity:
            continue
        chosen = [strong[i], weak[j]]
        for row, fp in strong + weak:
            if max(DataStructs.BulkTanimotoSimilarity(fp, [item[1] for item in chosen])) <= max_similarity:
                chosen.append((row, fp))
        selected.extend(row for row, _ in chosen)
    return selected


def stats(rows):
    groups = matched(rows)
    return {"pairs": len(rows), "targets": len({r["uniprot"] for r in rows}),
            "classes": dict(Counter(r["class"] for r in rows)),
            "matched_targets": len(groups),
            "matched_pairs": sum(map(len, groups.values())),
            "matched_classes": dict(Counter(r["class"] for group in groups.values() for r in group))}


def write_rows(path, rows):
    if not rows:
        return
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys(), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    args = parser.parse_args()
    rows = candidates(args.data)
    groups = matched(rows)
    diverse_rows = diverse(groups)
    novel_proteins = [row for row in diverse_rows
                      if row["max_pre_cutoff_pdb_sequence_identity_pct"] is not None
                      and row["max_pre_cutoff_pdb_sequence_identity_pct"] <= 70]
    summary = {"chemically_novel": stats(rows),
               "per_target_diverse": stats(diverse_rows),
               "per_target_diverse_protein_identity_le_70": stats(novel_proteins)}
    for name, entries in (("candidates.tsv", rows), ("diverse-matched.tsv", diverse_rows),
                          ("diverse-protein-novel.tsv", novel_proteins)):
        write_rows(args.data / name, entries)
    (args.data / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

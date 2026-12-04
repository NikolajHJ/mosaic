"""Freeze sample identities, shard inputs and record matched Boltz YAMLs."""

import csv
import json
import sys
from pathlib import Path


SHARD_SIZE = 20


def run(attempt, background, highlights, target_file):
    target = json.loads(target_file.read_text())
    with (background / "paired-scores.csv").open(newline="") as stream:
        samples = []
        for record in csv.DictReader(stream):
            shard, name = record["sample_id"].split("/")
            samples.append({
                "sample_id": record["sample_id"], "kind": "prior", "smiles": record["smiles"],
                "vina_kcal_mol": float(record["vina_kcal_mol"]),
                "atom_contact": float(record["atom_contact"]),
                "residue_contact": float(record["residue_contact"]),
                "archive": str(background / "samples" / f"shard-{shard}" / f"{name}.npz"),
            })

    selected = json.loads(highlights.read_text())
    controls = []
    for i, record in enumerate([selected["jq1"], *selected["optimized"]]):
        kind = "optimized" if i else "jq1"
        bounds = {field: record[field] for field in ("smiles", "vina_kcal_mol", "atom_contact", "residue_contact")}
        if i:
            bounds["archive"] = str(Path(record["stage"]) / "trajectory.npz")
            bounds["state"] = record["state"]
        controls.append({"sample_id": f"optimized-{i:02d}" if i else "jq1", "kind": kind, **bounds})

    if len(samples) != 1000:
        raise ValueError(f"Expected 1,000 prior samples, got {len(samples)}")
    records = controls + samples
    if len({row["sample_id"] for row in records}) != len(records):
        raise ValueError("Duplicate sample ID")

    for i, row in enumerate(records):
        row["boltz_id"] = f"brd4-{i:04d}"
        row["group"] = 1 + i // SHARD_SIZE
        folder = attempt / "inputs" / f"group-{row['group']:02d}"
        folder.mkdir(parents=True, exist_ok=True)
        config = {
            "version": 1,
            "sequences": [
                {"protein": {"id": "A", "sequence": target["protein_sequence"], "msa": "empty"}},
                {"ligand": {"id": "B", "smiles": row["smiles"]}},
            ],
            "properties": [{"affinity": {"binder": "B"}}],
        }
        # JSON uses a subset of YAML and keeps charged/aromatic SMILES quoted.
        (folder / f"{row['boltz_id']}.yaml").write_text(json.dumps(config, indent=2) + "\n")

    with (attempt / "score-inputs.json").open("x") as stream:
        json.dump({"protein_sequence": target["protein_sequence"], "samples": records}, stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))

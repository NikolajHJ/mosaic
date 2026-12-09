"""Find archived BRD4 pocket hits and dock their saved argmax molecules."""

import csv
import json
import math
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from rdkit import Chem, RDLogger

from mosaic.small_molecule.Stage1.diagnostics import raw_readout
from mosaic.small_molecule.core.state import RelaxedGraph, graph_from_hard
from score_vina import dock


CUTOFF = 0.4


def jsonl(path):
    if path.is_file():
        with path.open() as stream:
            return [json.loads(line) for line in stream if line.strip()]
    return []


def saved_graphs(stage, states, have_report):
    missing = {state for state in states if state not in have_report}
    for path in (stage / "trajectory.npz", stage / "trajectory.partial.npz"):
        if not (missing and path.is_file()):
            continue
        with np.load(path, allow_pickle=False) as archive:
            x, e = archive["X"], archive["E_upper"]
            if "atom_offsets" in archive:
                ao, eo = archive["atom_offsets"], archive["bond_offsets"]
                graphs = {
                    i: (x[ao[i]:ao[i+1]], e[eo[i]:eo[i+1]])
                    for i in missing if i < len(ao)-1
                }
            else:
                graphs = {i: (x[i], e[i]) for i in missing if i < len(x)}
            for i, (atoms, bonds) in graphs.items():
                _, have_report[i] = raw_readout(RelaxedGraph(atoms, bonds))
                missing.remove(i)
    checkpoint = stage / "checkpoint.npz"
    if missing and checkpoint.is_file():
        with np.load(checkpoint, allow_pickle=False) as archive:
            state = int(archive["state"])
            if state in missing:
                _, have_report[state] = raw_readout(RelaxedGraph(archive["X"], archive["E_upper"]))


def get_status(row, report):
    if report is None:
        return row | {"status": "no_saved_graph"}
    smile = report["canonical_smiles"]
    if not smile:
        return row | {"status": "invalid_argmax", "detail": report.get("sanitization_error")}
    if report["fragment_count"] != 1:
        return row | {"status": "disconnected_argmax", "smiles": smile}
    mol = Chem.MolFromSmiles(smile)
    if mol is None or any(atom.GetNumRadicalElectrons() for atom in mol.GetAtoms()):
        return row | {"status": "invalid_or_radical", "smiles": smile}
    return row | {"status": "dockable_graph", "smiles": Chem.MolToSmiles(mol, isomericSmiles=True)}


def stage_records(stage):
    trace = jsonl(stage / "trace.jsonl")
    high = []
    for row in trace:
        value = row.get("atom_contact_score", row.get("contact_score"))
        if value is not None and math.isfinite(value) and value > CUTOFF:
            high.append({"source": str(stage), "state": row["state"], "contact": value})
    report = {r["state"]: r for r in jsonl(stage / "hard_readouts.jsonl")}
    saved_graphs(stage, [row["state"] for row in high], report)
    return [get_status(row, report.get(row["state"])) for row in high]


def run(attempt, pocket, search):
    RDLogger.DisableLog("rdApp.error")
    legacy = json.loads((attempt / "legacy-category-candidates.json").read_text())
    rows = []
    for row in legacy["rows"]:
        _, report = raw_readout(graph_from_hard(row["elements"], row["bonds"]))
        record = {key: row[key] for key in ("source", "state", "contact")}
        rows.append(get_status(record, report))
    paths = [Path(p) for p in search.read_text().splitlines() if p]
    for stage in paths:
        rows.extend(stage_records(stage))
    rows.sort(key=lambda row: -row["contact"])
    (attempt / "candidate-audit.json").write_text(json.dumps({
        "cutoff": CUTOFF, "legacy_run_coverage": legacy["coverage"],
        "source_stage_count": len(paths), "rows": rows,
    }, indent=2, allow_nan=False) + "\n")

    unique = {}
    for row in rows:
        if row["status"] == "dockable_graph":
            unique.setdefault(row["smiles"], row)
    print(f"Candidate audit: {dict(Counter(row['status'] for row in rows))}; {len(unique)} unique valid graphs.", flush=True)

    box = json.loads((pocket / "box.json").read_text())
    results = []
    with (attempt / "vina-attempts.jsonl").open("x", buffering=1) as stream:
        for i, row in enumerate(unique.values(), start=1):
            pose = attempt / f"candidate-{i:03d}.pdbqt"
            try:
                score = dock(row["smiles"], pocket / "receptor.pdbqt", box, pose)
                if not math.isfinite(score):
                    raise ValueError("Vina returned a nonfinite score")
            except (ValueError, RuntimeError, TypeError, IndexError) as error:
                record = row | {"status": "vina_failed", "detail": str(error)}
            else:
                record = row | {"status": "ok", "vina_kcal_mol": score, "pose": pose.name}
            stream.write(json.dumps(record, allow_nan=False) + "\n")
            results.append(record)
            print(f"{i}/{len(unique)} {record['status']} {row['contact']:.4f} {record.get('vina_kcal_mol', '')}", flush=True)

    with (attempt / "dockable-high-contact.csv").open("x", newline="") as stream:
        columns = ["source", "state", "contact", "smiles", "vina_kcal_mol", "pose"]
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(row for row in results if row["status"] == "ok")


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))

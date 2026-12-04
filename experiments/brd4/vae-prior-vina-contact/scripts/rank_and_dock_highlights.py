"""Rank archived Stage 1 states by atom contact and obtain matched Vina scores."""

import csv
import json
import math
import multiprocessing
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path


CCD_JQ1_INCHI = (
    "InChI=1S/C23H25ClN4O2S/c1-12-13(2)31-22-19(12)20(15-7-9-16(24)10-8-15)"
    "25-17(11-18(29)30-23(4,5)6)21-27-26-14(3)28(21)22/h7-10,17H,11H2,1-6H3"
    "/p+1/t17-/m0/s1"
)


def jq1_smiles():
    from rdkit import Chem

    neutral_inchi = CCD_JQ1_INCHI.replace("/p+1/", "/")
    molecule = Chem.MolFromInchi(neutral_inchi)
    if (molecule is None or molecule.GetNumHeavyAtoms() != 31
            or Chem.GetFormalCharge(molecule) or Chem.MolToInchi(molecule) != neutral_inchi):
        raise ValueError("Could not recover the neutral crystallographic JQ1 stereoisomer")
    return Chem.MolToSmiles(molecule, isomericSmiles=True)


def read_jsonl(path):
    with path.open() as stream:
        return [json.loads(line) for line in stream]


def ranked_states(paths):
    import numpy as np
    from rdkit import RDLogger

    from mosaic.small_molecule.Stage1.diagnostics import raw_readout
    from mosaic.small_molecule.core.state import RelaxedGraph

    RDLogger.DisableLog("rdApp.error")
    states = []
    for path in paths:
        trace = read_jsonl(path / "trace.jsonl")
        hard = {row["state"]: row for row in read_jsonl(path / "hard_readouts.jsonl")}
        with np.load(path / "trajectory.npz", allow_pickle=False) as archive:
            atoms, bonds = archive["X"], archive["E_upper"]
        if [row["state"] for row in trace] != list(range(len(atoms))) or len(atoms) != len(bonds):
            raise ValueError(f"Trace and trajectory disagree for {path}")
        for row in trace:
            state = row["state"]
            report = hard.get(state)
            if report is None:
                _, report = raw_readout(RelaxedGraph(atoms[state], bonds[state]))
            states.append({
                "stage": str(path),
                "state": state,
                "logged_atom_contact": row.get("atom_contact_score", row["contact_score"]),
                "smiles": report["canonical_smiles"],
                "fragment_count": report["fragment_count"],
            })
    return sorted(states, key=lambda row: -row["logged_atom_contact"])


def try_dock(smiles, pocket, pose):
    from score_vina import dock

    box = json.loads((pocket / "box.json").read_text())
    try:
        score = dock(smiles, pocket / "receptor.pdbqt", box, pose)
        if not math.isfinite(score):
            raise ValueError("Vina returned a nonfinite score")
    except (ValueError, RuntimeError, TypeError, IndexError) as error:
        return {"vina_kcal_mol": None, "vina_error": str(error)}
    return {"vina_kcal_mol": score, "vina_source": str(pose)}


def run(attempt, source_list, background, pocket):
    paths = [Path(line) for line in source_list.read_text().splitlines()]
    states = ranked_states(paths)
    unique = {}
    for row in states:
        if row["smiles"] and row["fragment_count"] == 1:
            unique.setdefault(row["smiles"], row)
    with (background / "paired-scores.csv").open(newline="") as stream:
        cached = {
            row["smiles"]: {"vina_kcal_mol": float(row["vina_kcal_mol"]),
                            "vina_source": row["sample_id"]}
            for row in csv.DictReader(stream)
        }
    for log in sorted(Path("results/brd4/vae-stage1-pocket-residue-sweep")
                      .glob("20261202T104400Z-vae-residue-readouts-01/residue-*/vina/vina.jsonl")):
        for record in read_jsonl(log):
            if record["vina_status"] == "ok" and math.isfinite(record["vina_kcal_mol"]):
                cached[record["smiles"]] = {
                    "vina_kcal_mol": record["vina_kcal_mol"],
                    "vina_source": f"{log}:{record['state']}",
                }
    control_smiles = jq1_smiles()
    candidates = iter(row for row in unique.values() if row["smiles"] != control_smiles)
    accepted, failed = [], []
    with ProcessPoolExecutor(max_workers=8, mp_context=multiprocessing.get_context("spawn")) as pool:
        control = pool.submit(try_dock, control_smiles, pocket, attempt / "jq1.pdbqt")
        while len(accepted) < 10:
            batch = []
            for _ in range(10 - len(accepted)):
                row = next(candidates, None)
                if row is None:
                    break
                score = cached.get(row["smiles"])
                if score is None:
                    pose = attempt / f"candidate-{len(accepted) + len(failed) + len(batch) + 1:02d}.pdbqt"
                    score = pool.submit(try_dock, row["smiles"], pocket, pose)
                batch.append((row, score))
            if not batch:
                raise RuntimeError(f"Only {len(accepted)} optimized molecules could be docked")
            for row, score in batch:
                result = row | (score if isinstance(score, dict) else score.result())
                (accepted if result["vina_kcal_mol"] is not None else failed).append(result)
        jq1 = {"smiles": control_smiles} | control.result()
    if jq1["vina_kcal_mol"] is None:
        raise RuntimeError(f"JQ1 docking failed: {jq1['vina_error']}")
    (attempt / "selected.json").write_text(json.dumps({
        "jq1": jq1, "optimized": accepted, "vina_failed": failed,
        "max_logged_state": states[0], "states_ranked": len(states),
        "unique_valid_smiles": len(unique),
    }, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))

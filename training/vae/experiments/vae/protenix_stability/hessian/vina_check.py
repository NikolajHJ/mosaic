"""Redock all distinct valid pilot SMILES with the report's BRD4 receptor and box."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
from pathlib import Path
import sys
import tempfile

from rdkit import Chem, rdBase
from docking import Docking  # sealed copy of the archived report evaluator


def read(path):
    return json.loads(path.read_bytes())


def main(root, control, executable):
    labels = read(control/"labels.json")
    protocol = labels["protocol"]
    receptor = control/"receptor.pdbqt"
    if hashlib.sha256(receptor.read_bytes()).hexdigest() != protocol["receptor_sha256"]:
        raise ValueError("Receptor differs from training labels")
    if hashlib.sha256(executable.read_bytes()).hexdigest() != "f31f774f723bba7bbe6e9d1c47577020eea9a8da16424284c043d22593570644":
        raise ValueError("DTU Vina executable changed")
    if read(root/"finished.json")["physical_updates"] != 400:
        raise ValueError("Pilot incomplete")
    founder = read(root/"founder.json")
    trajectory = {}
    for method in ("gradient", "hessian"):
        for policy in ("joint", "control"):
            key = f"{policy}-{method}"
            trajectory[key] = [founder] + [read(root/key/f"step-{i:04d}.json") for i in range(1,101)]
    unique = sorted({r["smiles"] for rows in trajectory.values() for r in rows if r["valid"]})
    training = set(read(root/"validation.json")["training"])
    prior = {r["smiles"]:r["score"] for r in labels["rows"]}
    target = dict(docking=dict(receptor_pdbqt=str(receptor), box=protocol["box"]))
    with tempfile.TemporaryDirectory() as work:
        evaluator = Docking(target, Path(work), executable=executable, exhaustiveness=1, num_modes=3, timeout=90)
        metadata = dict(evaluator.metadata, rdkit=rdBase.rdkitVersion, receptor_sha256=protocol["receptor_sha256"])
        if metadata["seed"] != 42:
            raise ValueError("Changed Vina seed")

        def dock(item):
            index, smiles = item
            result = dict(training=smiles in training, prior=prior.get(smiles))
            try:
                mol = Chem.MolFromSmiles(smiles)
                if mol is None or len(Chem.GetMolFrags(mol)) != 1:
                    raise ValueError("Invalid or disconnected structure")
                score = float(evaluator.evaluate(mol,index)[0]["vina"])
                if not math.isfinite(score):
                    raise ValueError("Nonfinite Vina score")
                result.update(score=score)
            except (RuntimeError, ValueError) as error:
                result.update(score=None, failure=str(error))
            return smiles, result

        results = {}
        with ThreadPoolExecutor(max_workers=4) as pool, (root/"docking.jsonl").open("x") as f:
            for smiles, result in pool.map(dock, enumerate(unique)):
                results[smiles] = result
                print(json.dumps(dict(smiles=smiles, **result)), file=f, flush=True)
    reference = results[founder["smiles"]]["score"]
    summary = {}
    for key, rows in trajectory.items():
        valid = [r for r in rows if r["valid"] and results[r["smiles"]]["score"] is not None]
        improved = [r for r in valid if reference is not None and
                    results[r["smiles"]]["score"] < reference and r["hard_contact"] < founder["hard_contact"]-1e-7]
        summary[key] = dict(distinct_docked=len({r["smiles"] for r in valid}),
                            endpoint_vina=results.get(rows[-1]["smiles"], {}).get("score"),
                            valid_updates=sum(r["valid"] for r in rows[1:]),
                            both_improved_steps=[r["step"] for r in improved] if reference is not None else None,
                            new_both_improved=sorted({r["smiles"] for r in improved if r["smiles"] not in prior}))
    (root/"docking.json").write_text(json.dumps(dict(protocol=metadata, molecules=results, founder=reference,
                                                     arms=summary), allow_nan=False))


if __name__ == "__main__":
    main(*(Path(x) for x in sys.argv[1:]))

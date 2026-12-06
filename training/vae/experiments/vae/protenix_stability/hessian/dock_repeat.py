"""Independent repeated BRD4 docking of preselected finalists and controls."""

from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import tempfile

from rdkit import Chem, rdBase
from docking import Docking


def read(p):
    return json.loads(p.read_bytes())


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def choose(runs):
    # No Vina-based selection. Keep the same selected graph for all replicates.
    chosen = {"JQ1": read(Path("ligand-recovery.json"))["ligand_smiles"]}
    for seed in (17, 18, 29):
        d = runs / "20261204-base-gap-01" / f"base-{seed}"
        chosen[f"base-{seed}-founder"] = read(d / "founder.json")["smiles"]
        for arm, r in read(d / "finished.json")["arms"].items():
            t = read(d / arm / f"step-{r['best_step']:04d}.json")
            assert t["valid"] and t["hard_contact"] == r["best_valid_hard"]
            chosen[f"base-{seed}-{arm}"] = t["smiles"]
    d = runs / "20261204-vae-vina-balance-01" / "seed-18"
    chosen["vina-founder"] = read(d / "founder.json")["smiles"]
    for arm in ("joint-hessian", "joint-gradient", "control-hessian", "control-gradient"):
        t = read(d / arm / "step-0100.json")
        assert t["valid"]
        chosen["vina-" + arm] = t["smiles"]
    t = read(runs / "20261204-vae-hardmix-01/seed-29/hessian-fixed/step-0045.json")
    chosen["tiny-29-best"] = t["smiles"]
    return chosen


def main(out, executable):
    ctrl = Path.home() / "dbmol-control/protenix-vina-balance-20261204a"
    protocol = read(ctrl / "labels.json")["protocol"]
    receptor = ctrl / "receptor.pdbqt"
    assert sha(receptor) == protocol["receptor_sha256"]
    assert sha(executable) == "f31f774f723bba7bbe6e9d1c47577020eea9a8da16424284c043d22593570644"
    seed = (101, 202, 303, 404, 505)[int(os.environ["LSB_JOBINDEX"]) - 1]
    chosen = choose(out.parent)
    directory = out / f"dock-{seed}"
    directory.mkdir()
    target = dict(docking=dict(receptor_pdbqt=str(receptor), box=protocol["box"]))
    with tempfile.TemporaryDirectory() as work:
        evaluator = Docking(
            target,
            Path(work),
            executable=executable,
            exhaustiveness=8,
            num_modes=3,
            seed=seed,
            timeout=600,
        )
        meta = dict(evaluator.metadata, rdkit=rdBase.rdkitVersion, receptor_sha256=sha(receptor))
        (directory / "plan.json").write_text(
            json.dumps(dict(protocol=meta, selected=chosen), indent=2)
        )

        def score(item):
            i, s = item
            result = dict(smiles=s, index=i)
            try:
                mol = Chem.MolFromSmiles(s)
                if mol is None or len(Chem.GetMolFrags(mol)) != 1:
                    raise ValueError("Invalid molecule")
                metrics, pose = evaluator.evaluate(mol, i)
                if not math.isfinite(metrics["vina"]):
                    raise ValueError("Nonfinite score")
                pose.SetProp("score", str(metrics["vina"]))
                with Chem.SDWriter(str(directory / f"{i:02d}.sdf")) as writer:
                    writer.write(pose)
                result.update(vina=metrics["vina"], mmff_status=metrics["mmff_status"])
            except Exception as error:
                result.update(vina=None, error=str(error))
            return result

        with ThreadPoolExecutor(max_workers=4) as pool, (directory / "scores.jsonl").open("x") as f:
            for row in pool.map(score, enumerate(sorted(set(chosen.values())))):
                print(json.dumps(row), file=f, flush=True)
    (directory / "finished.json").write_text(
        json.dumps(dict(seed=seed, n=len(set(chosen.values()))))
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))

"""Independent held-out Boltz-2 (ipSAE, ipTM, Affinity) + GNINA CNN evaluation for stitched candidates."""
import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, "/work3/s224177/overnight_20261217/scoring")

from rdkit import Chem, RDLogger
from archive_code.ip_score import ligand_ipsae

RDLogger.DisableLog("rdApp.*")

ROOT = Path("/work3/s224177/stitching_mol_20261219")
SCORING = Path("/work3/s224177/overnight_20261217/scoring")
FIX = SCORING / "fixtures"
BOLTZ_PY = SCORING / "envs/boltz/bin/python"
BOLTZ_READOUT = SCORING / "boltz_fixed_readout.py"
BOLTZ_CACHE = SCORING / "cache/boltz"


def score_one_boltz(label: str, smiles: str, target: str, work_dir: Path):
    pocket = json.loads((FIX / target / "pocket.json").read_text())
    seq = pocket["protein_sequence"]
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return {"ok": False, "err": "bad_smiles"}
    n_atoms = mol.GetNumHeavyAtoms()
    can_smi = Chem.MolToSmiles(mol, canonical=True)

    case_dir = work_dir / label
    case_dir.mkdir(parents=True, exist_ok=True)
    yaml_path = case_dir / f"{label}.yaml"
    yaml_path.write_text(
        json.dumps(
            {
                "version": 1,
                "sequences": [
                    {"protein": {"id": "A", "sequence": seq, "msa": "empty"}},
                    {"ligand": {"id": "B", "smiles": can_smi}},
                ],
                "properties": [{"affinity": {"binder": "B"}}],
            }
        )
    )

    cmd = [
        str(BOLTZ_PY),
        str(BOLTZ_READOUT),
        "predict",
        str(yaml_path),
        "--cache", str(BOLTZ_CACHE),
        "--out_dir", str(case_dir),
        "--accelerator", "gpu",
        "--model", "boltz2",
        "--recycling_steps", "0",
        "--sampling_steps", "25",
        "--diffusion_samples", "1",
        "--sampling_steps_affinity", "25",
        "--diffusion_samples_affinity", "1",
        "--seed", "17",
        "--no_kernels",
        "--output_format", "pdb",
        "--num_workers", "0",
        "--write_full_pae",
    ]
    t0 = time.time()
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    except subprocess.TimeoutExpired:
        return {"ok": False, "err": "timeout"}

    preds = list(case_dir.glob(f"boltz_results_*/predictions/{label}"))
    if len(preds) != 1:
        return {"ok": False, "err": proc.stderr[-300:] or proc.stdout[-300:]}
    pred = preds[0]

    res = {"ok": True, "smiles": can_smi, "target": target, "elapsed_s": round(time.time() - t0, 1)}
    try:
        res["ipsae"] = float(ligand_ipsae(pred, label, n_atoms, len(seq)))
    except Exception as e:
        res["ipsae"] = None
        res["ipsae_err"] = str(e)
    try:
        res["iptm"] = float(json.loads((pred / f"confidence_{label}_model_0.json").read_text())["iptm"])
    except Exception:
        res["iptm"] = None
    try:
        aff = json.loads((pred / f"affinity_{label}.json").read_text())
        res["aff_prob"] = float(aff.get("affinity_probability_binary"))
        res["aff_val"] = float(aff.get("affinity_pred_value"))
    except Exception:
        res["aff_prob"] = None
        res["aff_val"] = None
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input-json", required=True)
    ap.add_argument("--output-json", required=True)
    args = ap.parse_args()

    items = json.loads(Path(args.input_json).read_text())
    out_path = Path(args.output_json)
    work_dir = ROOT / "data" / "boltz_work" / out_path.stem
    work_dir.mkdir(parents=True, exist_ok=True)

    results = []
    for i, item in enumerate(items, 1):
        res = score_one_boltz(item["label"], item["smiles"], item["target"], work_dir)
        row = {**item, **res}
        results.append(row)
        print(
            f"[{i}/{len(items)}] {item['arm']:28s} | ok={res['ok']} "
            f"ipsae={res.get('ipsae')} iptm={res.get('iptm')} "
            f"aff_prob={res.get('aff_prob')} aff_val={res.get('aff_val')}",
            flush=True,
        )
        out_path.write_text(json.dumps(results, indent=2) + "\n")
    print(f"Saved Boltz-2 results to {out_path}", flush=True)


if __name__ == "__main__":
    main()

"""Parallel CPU docking of Pilot 1 molecules + test reference ligand on BRD4 via GNINA (--no_gpu)."""
import argparse
import concurrent.futures
import json
import re
import subprocess
import tempfile
import time
from pathlib import Path

from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem

RDLogger.DisableLog("rdApp.*")

ROOT = Path("/work3/s224177/stitching_mol_20261219")
SCORING = Path("/work3/s224177/overnight_20261217/scoring")
DOCK_BIN = SCORING / "dock_binary.sh"


def dock_one(args):
    if len(args) == 3:
        idx, smiles, target = args
        cnn_mode = "none"
    else:
        idx, smiles, target, cnn_mode = args
    tdir = SCORING / "fixtures" / target
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return {"idx": idx, "smiles": smiles, "ok": False, "err": "bad_smiles"}
    mol = Chem.AddHs(mol)
    params = AllChem.ETKDGv3()
    params.randomSeed = 35471
    if AllChem.EmbedMolecule(mol, params) != 0:
        params.useRandomCoords = True
        if AllChem.EmbedMolecule(mol, params) != 0:
            return {"idx": idx, "smiles": smiles, "ok": False, "err": "embed_fail"}
    try:
        if AllChem.UFFHasAllMoleculeParams(mol):
            AllChem.UFFOptimizeMolecule(mol, maxIters=200)
    except Exception:
        pass

    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        in_sdf = td / "in.sdf"
        out_sdf = td / "out.sdf"
        with Chem.SDWriter(str(in_sdf)) as w:
            w.write(mol)
        cmd = [
            str(DOCK_BIN),
            "-r", str(tdir / "protein.pdb"),
            "-l", str(in_sdf),
            "--autobox_ligand", str(tdir / "reference.sdf"),
            "--autobox_add", "4",
            "--exhaustiveness", "8",
            "--num_modes", "1",
            "--seed", "35471",
            "--cpu", "1",
            "--no_gpu",
            "--cnn_scoring", cnn_mode,
            "-o", str(out_sdf),
        ]
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=90)
        except subprocess.TimeoutExpired:
            return {"idx": idx, "smiles": smiles, "ok": False, "err": "timeout"}
        if proc.returncode != 0 or not out_sdf.exists():
            return {"idx": idx, "smiles": smiles, "ok": False, "err": proc.stderr[-200:]}
        suppl = Chem.SDMolSupplier(str(out_sdf), removeHs=True)
        pmol = next((m for m in suppl if m is not None), None)
        if pmol is None:
            return {"idx": idx, "smiles": smiles, "ok": False, "err": "empty_out"}
        vina = float(pmol.GetProp("minimizedAffinity")) if pmol.HasProp("minimizedAffinity") else None
        cnn_score = float(pmol.GetProp("CNNscore")) if pmol.HasProp("CNNscore") else None
        cnn_aff = float(pmol.GetProp("CNNaffinity")) if pmol.HasProp("CNNaffinity") else None
        return {
            "idx": idx,
            "smiles": smiles,
            "ok": vina is not None,
            "vina": vina,
            "cnn_score": cnn_score,
            "cnn_aff": cnn_aff,
        }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", default="brd4")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--cnn-scoring", default="none")
    args = ap.parse_args()

    t0 = time.time()
    mols = json.loads((ROOT / "data" / "pilot1_molecules.json").read_text())
    refs = json.loads((ROOT / "data" / "reference_ligands.json").read_text())

    tasks = [(m["idx"], m["smiles"], args.target, args.cnn_scoring) for m in mols]
    # Also score the reference crystal ligand strictly as test-only reference (-1)
    if args.target in refs:
        tasks.append((-1, refs[args.target]["smiles"], args.target, args.cnn_scoring))

    out_path = ROOT / "data" / f"pilot1_vina_{args.target}.json"
    results = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
        for done, res in enumerate(ex.map(dock_one, tasks, chunksize=4), 1):
            results.append(res)
            if done % 200 == 0 or done == len(tasks):
                ok_v = [r["vina"] for r in results if r["ok"]]
                print(
                    f"[{args.target}] {done}/{len(tasks)} ok={len(ok_v)} "
                    f"mean_vina={sum(ok_v)/max(len(ok_v),1):.2f} best_vina={min(ok_v) if ok_v else 0:.2f} "
                    f"elapsed={time.time()-t0:.1f}s",
                    flush=True,
                )
                out_path.write_text(json.dumps(results, indent=2) + "\n")

    print(f"Saved {out_path} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()

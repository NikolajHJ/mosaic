#!/usr/bin/env python3
"""Co-Folded Induced-Fit GNINA Audit (CPU-only, Zero GPU Cost).

Scores actual 3D Boltz-2+MSA co-folded protein-ligand PDBs (persisted by
`v2_cross_model_pose_audit.py --save-pdb-dir`) with unseen GNINA (Vina + CNNscore + CNNaffinity)
under the exact same protocol as Graph Search v4.13 (`audit_cofolded_gnina.py`):
  1. `--score_only`: zero-movement Vina & CNN on the raw co-folded 3D pose (exposes steric clashes).
  2. `--minimize`: local BFGS relaxation inside the fixed co-folded pocket + unaligned heavy-atom
     drift `min_rmsd_A` (distinguishes ~0.2 A diffusion jitter from genuine binding clashes).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import statistics
import subprocess
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import gemmi
import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem

RDLogger.DisableLog("rdApp.*")

DEFAULT_GNINA = "/work3/s224177/overnight_20261217/scoring/dock_binary.sh"


def _split_complex_and_build_sdf(struct_path: Path, smi: str, out_dir: Path) -> tuple[Path, Path, bool]:
    out_dir.mkdir(parents=True, exist_ok=True)
    st = gemmi.read_structure(str(struct_path))
    model = st[0]
    prot_chains = [c for c in model if len(c.get_polymer()) >= 20]
    prot_names = {c.name for c in prot_chains} if prot_chains else {"A"}

    rec_st = gemmi.Structure()
    rec_st.name = "rec"
    rec_model = gemmi.Model("1")
    lig_st = gemmi.Structure()
    lig_st.name = "lig"
    lig_model = gemmi.Model("1")

    for ch in model:
        if ch.name in prot_names:
            new_ch = gemmi.Chain(ch.name)
            for res in ch.get_polymer():
                new_ch.add_residue(res.clone())
            rec_model.add_chain(new_ch)
            for res in ch.get_ligands():
                if res.name.upper() not in {"HOH", "WAT"}:
                    lch = gemmi.Chain("L")
                    lch.add_residue(res.clone())
                    lig_model.add_chain(lch)
        else:
            new_ch = gemmi.Chain("L")
            for res in ch:
                if res.name.upper() not in {"HOH", "WAT"}:
                    new_ch.add_residue(res.clone())
            if len(new_ch) > 0:
                lig_model.add_chain(new_ch)

    rec_st.add_model(rec_model)
    lig_st.add_model(lig_model)

    rec_pdb = out_dir / "rec.pdb"
    rec_pdb.write_text(rec_st.make_pdb_string())

    lig_pdb_str = lig_st.make_pdb_string()
    lig_pdb = out_dir / "lig_raw.pdb"
    lig_pdb.write_text(lig_pdb_str)

    lig_sdf = out_dir / "lig.sdf"
    bond_ok = False
    try:
        tpl = Chem.MolFromSmiles(smi)
        raw = Chem.MolFromPDBBlock(lig_pdb_str, sanitize=False, removeHs=True, proximityBonding=True)
        if tpl is not None and raw is not None and raw.GetNumAtoms() == tpl.GetNumAtoms():
            try:
                mol = AllChem.AssignBondOrdersFromTemplate(tpl, raw)
                Chem.SanitizeMol(mol)
                mol_h = Chem.AddHs(mol, addCoords=True)
                mol_h.SetProp("_Name", "lig")
                with Chem.SDWriter(str(lig_sdf)) as w:
                    w.write(mol_h)
                bond_ok = True
            except Exception:
                try:
                    from rdkit.Chem import rdDetermineBonds
                    raw2 = Chem.MolFromPDBBlock(lig_pdb_str, sanitize=False, removeHs=True, proximityBonding=False)
                    rdDetermineBonds.DetermineConnectivity(raw2)
                    mol = AllChem.AssignBondOrdersFromTemplate(tpl, raw2)
                    Chem.SanitizeMol(mol)
                    mol_h = Chem.AddHs(mol, addCoords=True)
                    mol_h.SetProp("_Name", "lig")
                    with Chem.SDWriter(str(lig_sdf)) as w:
                        w.write(mol_h)
                    bond_ok = True
                except Exception:
                    bond_ok = False
    except Exception:
        bond_ok = False

    return rec_pdb, (lig_sdf if bond_ok else lig_pdb), bond_ok


def _heavy_coords(mol: Chem.Mol) -> np.ndarray:
    m = Chem.RemoveHs(mol)
    conf = m.GetConformer()
    return np.array(
        [[conf.GetAtomPosition(i).x, conf.GetAtomPosition(i).y, conf.GetAtomPosition(i).z]
         for i in range(m.GetNumAtoms())],
        dtype=np.float64,
    )


def _eval_one(task: tuple[str, str, str, str]) -> tuple[str, dict]:
    key, pdb_str, smi, gnina_bin = task
    res: dict = {"ok": False, "pdb": pdb_str}
    env = dict(os.environ)
    env["OMP_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    try:
        with tempfile.TemporaryDirectory(prefix="cf_gnina_") as td:
            wd = Path(td)
            rec_pdb, lig_in, bond_ok = _split_complex_and_build_sdf(Path(pdb_str), smi, wd)
            res["bond_order_ok"] = bond_ok
            so_sdf = wd / "score_only.sdf"
            min_sdf = wd / "minimized.sdf"
            subprocess.run(
                [gnina_bin, "-r", str(rec_pdb), "-l", str(lig_in), "--score_only", "--cnn_scoring", "rescore", "--no_gpu", "--cpu", "1", "-o", str(so_sdf)],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True, timeout=180, env=env,
            )
            subprocess.run(
                [gnina_bin, "-r", str(rec_pdb), "-l", str(lig_in), "--minimize", "--cnn_scoring", "rescore", "--no_gpu", "--cpu", "1", "-o", str(min_sdf)],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True, timeout=180, env=env,
            )
            so_mols = [m for m in Chem.SDMolSupplier(str(so_sdf), sanitize=False) if m is not None]
            min_mols = [m for m in Chem.SDMolSupplier(str(min_sdf), sanitize=False) if m is not None]
            if not so_mols or not min_mols:
                res["err"] = "empty_gnina_sdf"
                return key, res
            sm, mm = so_mols[0], min_mols[0]
            res["raw_vina"] = round(float(sm.GetProp("minimizedAffinity")), 3)
            res["raw_cnn_score"] = round(float(sm.GetProp("CNNscore")), 4)
            res["raw_cnn_aff"] = round(float(sm.GetProp("CNNaffinity")), 3)
            res["min_vina"] = round(float(mm.GetProp("minimizedAffinity")), 3)
            res["min_cnn_score"] = round(float(mm.GetProp("CNNscore")), 4)
            res["min_cnn_aff"] = round(float(mm.GetProp("CNNaffinity")), 3)
            try:
                c0, c1 = _heavy_coords(sm), _heavy_coords(mm)
                if c0.shape == c1.shape and c0.shape[0] > 0:
                    res["min_rmsd_A"] = round(float(np.sqrt(np.mean(np.sum((c0 - c1) ** 2, axis=1)))), 3)
            except Exception:
                pass
            res["ok"] = True
            return key, res
    except Exception as e:
        res["err"] = str(e)[:160]
        return key, res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--panel-json", required=True, help="Colon-separated panel JSONs")
    ap.add_argument("--pdb-dir", required=True, help="Directory holding <target>_<key>_bz_model_0.pdb files")
    ap.add_argument("--output-json", required=True)
    ap.add_argument("--gnina-bin", default=os.environ.get("V4_GNINA", DEFAULT_GNINA))
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    t0 = time.time()
    pdb_dir = Path(args.pdb_dir)
    all_rows = []
    tasks: dict[str, tuple[str, str, str, str]] = {}
    for p_str in [s.strip() for s in args.panel_json.split(":") if s.strip()]:
        d = json.loads(Path(p_str).read_text())
        rows = d["rows"] if isinstance(d, dict) and "rows" in d else d
        for r in rows:
            tgt = r["target"].lower()
            smi = r["smiles"]
            k = hashlib.sha256(f"{tgt}:{smi}".encode()).hexdigest()[:14]
            pbp = pdb_dir / f"{tgt}_{k}_bz_model_0.pdb"
            rc = dict(r)
            rc["_cf_key"] = k
            all_rows.append(rc)
            if pbp.exists() and k not in tasks:
                tasks[k] = (k, str(pbp), smi, args.gnina_bin)

    print(f"[COFOLD-GNINA] Scoring {len(tasks)} unique Boltz-2+MSA complexes with {args.workers} CPU workers...", flush=True)
    res_map: dict[str, dict] = {}
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(_eval_one, t) for t in tasks.values()]
        done = 0
        for f in as_completed(futs):
            k, res = f.result()
            res_map[k] = res
            done += 1
            if done % 10 == 0 or done == len(tasks):
                print(f"  done {done}/{len(tasks)} ({time.time()-t0:.1f}s)", flush=True)

    out_rows = []
    for r in all_rows:
        rc = dict(r)
        k = rc.pop("_cf_key")
        rc["bz_cofold_gnina"] = res_map.get(k)
        out_rows.append(rc)

    summary = {}
    for arm in sorted({r["arm"] for r in out_rows}):
        sub = [r["bz_cofold_gnina"] for r in out_rows if r["arm"] == arm and r.get("bz_cofold_gnina", {}).get("ok")]
        if not sub:
            continue
        tgt = next(r["target"].lower() for r in out_rows if r["arm"] == arm)
        rmsds = [x["min_rmsd_A"] for x in sub if x.get("min_rmsd_A") is not None]
        summary[arm] = {
            "target": tgt,
            "n": len(sub),
            "raw_vina_mean": round(statistics.mean(x["raw_vina"] for x in sub), 3),
            "raw_vina_med": round(statistics.median(x["raw_vina"] for x in sub), 3),
            "raw_cnn_mean": round(statistics.mean(x["raw_cnn_score"] for x in sub), 4),
            "min_vina_mean": round(statistics.mean(x["min_vina"] for x in sub), 3),
            "min_vina_med": round(statistics.median(x["min_vina"] for x in sub), 3),
            "min_cnn_mean": round(statistics.mean(x["min_cnn_score"] for x in sub), 4),
            "min_rmsd_med_A": round(statistics.median(rmsds), 3) if rmsds else None,
        }

    out_p = Path(args.output_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps({"summary": summary, "rows": out_rows, "elapsed_s": round(time.time() - t0, 1)}, indent=2) + "\n")
    print("\n=== CO-FOLDED INDUCED-FIT GNINA AUDIT (Boltz-2+MSA PDBs) ===")
    for arm, s in summary.items():
        print(
            f"  {s['target'].upper():4s} {arm:48s} n={s['n']} | "
            f"rawV={s['raw_vina_mean']:+6.2f} (med {s['raw_vina_med']:+6.2f}) rawCNN={s['raw_cnn_mean']:.3f} | "
            f"minV={s['min_vina_mean']:+6.2f} minCNN={s['min_cnn_mean']:.3f} dR={s['min_rmsd_med_A']}A"
        )


if __name__ == "__main__":
    main()

"""Co-Folded Induced-Fit GNINA Audit (CPU-only, Zero GPU Cost).

Evaluates the ACTUAL 3D protein-ligand complexes co-folded by Boltz-2 (+MSA) and
independently by Protenix-Base (+MSA) using unseen GNINA (Vina physics + CNNscore/CNNaffinity):
  1. `--score_only`: exact zero-movement physics & CNN score on the raw co-folded 3D pose
     (immediately exposes steric clashes without hiding them behind relaxation).
  2. `--minimize`: local BFGS relaxation of the ligand inside the fixed co-folded pocket,
     measuring post-relaxation Vina/CNN plus exact unaligned heavy-atom RMSD drift (`min_rmsd_A`)
     to distinguish minor ~0.2 A diffusion jitter from genuine binding-mode clashes.

Compares designed elites directly against co-folded crystal ligands on the exact same protocol.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import statistics
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import gemmi
import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem


def _bz_msa_cid(target: str, smi: str, seed: int = 42) -> str:
    mode_tag = f"msa_blind_r3_s50_sd{seed}"
    h = hashlib.sha256(f"{mode_tag}:{target}:{smi}".encode()).hexdigest()[:16]
    return f"{target}_mb_{h}"


def _px_msa_name(target: str, smi: str) -> str:
    h = hashlib.sha256(f"protenix_base_default_v1.0.0:c4:s25:sd17:msa:{target}:{smi}".encode()).hexdigest()[:14]
    return f"{target}_{h}"


def _split_complex_and_build_sdf(struct_path: Path, smi: str, out_dir: Path) -> tuple[Path, Path, bool]:
    """Extract polymer receptor PDB and bond-order-assigned ligand SDF (exact co-folded 3D coords)."""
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
            # Also check if ligand sits inside chain A as non-polymer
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
                # Fallback: try rdDetermineBonds connectivity then template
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


def _eval_one_complex(task: dict) -> tuple[str, dict]:
    key = task["key"]
    struct_path = Path(task["struct_path"])
    smi = task["smi"]
    work_dir = Path(task["work_dir"])
    gnina_bin = task["gnina_bin"]
    res: dict = {
        "ok": False,
        "model": task["model"],
        "struct_path": str(struct_path),
    }
    try:
        rec_pdb, lig_in, bond_ok = _split_complex_and_build_sdf(struct_path, smi, work_dir)
        res["bond_order_ok"] = bond_ok

        so_sdf = work_dir / "score_only.sdf"
        min_sdf = work_dir / "minimized.sdf"

        subprocess.run(
            [
                gnina_bin, "-r", str(rec_pdb), "-l", str(lig_in),
                "--score_only", "--cnn_scoring", "rescore",
                "--no_gpu", "--cpu", "1",
                "-o", str(so_sdf),
            ],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True, timeout=180,
        )
        subprocess.run(
            [
                gnina_bin, "-r", str(rec_pdb), "-l", str(lig_in),
                "--minimize", "--cnn_scoring", "rescore",
                "--no_gpu", "--cpu", "1",
                "-o", str(min_sdf),
            ],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True, timeout=180,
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

        # Unaligned heavy-atom RMSD shift during local minimization in the fixed co-folded pocket
        try:
            c0 = _heavy_coords(sm)
            c1 = _heavy_coords(mm)
            if c0.shape == c1.shape and c0.shape[0] > 0:
                rmsd = float(np.sqrt(np.mean(np.sum((c0 - c1) ** 2, axis=1))))
                res["min_rmsd_A"] = round(rmsd, 3)
        except Exception:
            pass

        res["ok"] = True
        return key, res
    except Exception as e:
        res["err"] = str(e)[:160]
        return key, res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--final-jsons", type=str, required=True, help="Colon-separated paths to phase9_v47_oracle_scaling_final.json")
    ap.add_argument("--search-roots", type=str, required=True, help="Colon-separated dirs to index *_model_0.pdb and *_sample_0.cif")
    ap.add_argument("--work-dir", type=Path, required=True)
    ap.add_argument("--out-json", type=Path, required=True)
    ap.add_argument("--gnina-bin", type=str, default=os.environ.get("V4_GNINA", "/work3/s224177/overnight_20261217/scoring/dock_binary.sh"))
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    roots = [Path(p.strip()) for p in args.search_roots.split(":") if p.strip()]
    bz_pdbs: dict[str, Path] = {}
    px_cifs: dict[str, Path] = {}
    for root in roots:
        if not root.exists():
            continue
        for p in root.rglob("*_model_0.pdb"):
            cid = p.name.replace("_model_0.pdb", "")
            if cid not in bz_pdbs:
                bz_pdbs[cid] = p
        for p in root.rglob("*_sample_0.cif"):
            nm = p.name.replace("_sample_0.cif", "")
            if nm not in px_cifs:
                px_cifs[nm] = p

    print(f"[INDEX] Found {len(bz_pdbs)} Boltz-2 PDBs and {len(px_cifs)} Protenix mmCIFs", flush=True)

    rows = []
    unique_tasks: dict[str, dict] = {}
    for jp_str in [s.strip() for s in args.final_jsons.split(":") if s.strip()]:
        jp = Path(jp_str)
        if not jp.exists():
            print(f"[WARN] Missing json: {jp}", flush=True)
            continue
        d = json.loads(jp.read_text())
        phase_tag = jp.parent.name
        for ev in d.get("evaluations", []):
            t = ev["target"]
            smi = ev["smi"]
            bz_cid = _bz_msa_cid(t, smi, seed=42)
            bz_p = bz_pdbs.get(bz_cid)
            if bz_p is None:
                bz_cid101 = _bz_msa_cid(t, smi, seed=101)
                if bz_cid101 in bz_pdbs:
                    bz_cid, bz_p = bz_cid101, bz_pdbs[bz_cid101]
            px_nm = _px_msa_name(t, smi)
            px_p = px_cifs.get(px_nm)
            row = {
                "phase": phase_tag,
                "target": t,
                "arm": ev["arm"],
                "rank": ev["rank"],
                "smi": smi,
                "msa_bz_ipsae": ev.get("msa_bz_ipsae"),
                "px_msa_pkt_ipsae": ev.get("px_msa_pkt_ipsae"),
                "pb75_pass": ev.get("msa_bz_pb"),
                "mmff_strain_kcal": ev.get("msa_bz_mmff_strain"),
                "ertl_sa": ev.get("ertl_sa"),
                "tanimoto_to_crystal": ev.get("tanimoto_to_crystal"),
                "rigid_vina": ev.get("vina_2s_mean"),
                "rigid_cnn": ev.get("cnn_score_2s"),
                "bz_key": f"bz|{bz_cid}" if bz_p else None,
                "px_key": f"px|{px_nm}" if px_p else None,
            }
            rows.append(row)
            if bz_p and row["bz_key"] not in unique_tasks:
                unique_tasks[row["bz_key"]] = {
                    "key": row["bz_key"],
                    "model": "boltz2_msa_s42",
                    "struct_path": str(bz_p),
                    "smi": smi,
                    "work_dir": str(args.work_dir / "bz" / bz_cid),
                    "gnina_bin": args.gnina_bin,
                }
            if px_p and row["px_key"] not in unique_tasks:
                unique_tasks[row["px_key"]] = {
                    "key": row["px_key"],
                    "model": "protenix_msa_s17",
                    "struct_path": str(px_p),
                    "smi": smi,
                    "work_dir": str(args.work_dir / "px" / px_nm),
                    "gnina_bin": args.gnina_bin,
                }

    print(f"[RUN] Evaluating {len(unique_tasks)} unique co-folded complexes across {args.workers} CPU workers...", flush=True)
    eval_map: dict[str, dict] = {}
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(_eval_one_complex, t) for t in unique_tasks.values()]
        done = 0
        for f in as_completed(futs):
            k, r = f.result()
            eval_map[k] = r
            done += 1
            if done % 15 == 0 or done == len(unique_tasks):
                print(f"  progress {done}/{len(unique_tasks)}", flush=True)

    # Attach back to rows
    for row in rows:
        row["bz_cofold_gnina"] = eval_map.get(row["bz_key"]) if row["bz_key"] else None
        row["px_cofold_gnina"] = eval_map.get(row["px_key"]) if row["px_key"] else None

    # Build arm x target summary
    summary: dict[str, dict[str, dict]] = {}
    groups: dict[tuple[str, str], list[dict]] = {}
    for r in rows:
        groups.setdefault((r["target"], r["arm"]), []).append(r)

    def _m(vals):
        v = [x for x in vals if x is not None]
        return round(statistics.mean(v), 3) if v else None

    for (t, arm), rs in sorted(groups.items()):
        bz_ok = [r["bz_cofold_gnina"] for r in rs if r["bz_cofold_gnina"] and r["bz_cofold_gnina"].get("ok")]
        px_ok = [r["px_cofold_gnina"] for r in rs if r["px_cofold_gnina"] and r["px_cofold_gnina"].get("ok")]
        summary.setdefault(t, {})[arm] = {
            "n": len(rs),
            "rigid_vina": _m([r["rigid_vina"] for r in rs]),
            "rigid_cnn": _m([r["rigid_cnn"] for r in rs]),
            "bz_n": len(bz_ok),
            "bz_raw_vina": _m([x.get("raw_vina") for x in bz_ok]),
            "bz_raw_cnn": _m([x.get("raw_cnn_score") for x in bz_ok]),
            "bz_min_vina": _m([x.get("min_vina") for x in bz_ok]),
            "bz_min_cnn": _m([x.get("min_cnn_score") for x in bz_ok]),
            "bz_min_rmsd": _m([x.get("min_rmsd_A") for x in bz_ok]),
            "px_n": len(px_ok),
            "px_raw_vina": _m([x.get("raw_vina") for x in px_ok]),
            "px_raw_cnn": _m([x.get("raw_cnn_score") for x in px_ok]),
            "px_min_vina": _m([x.get("min_vina") for x in px_ok]),
            "px_min_cnn": _m([x.get("min_cnn_score") for x in px_ok]),
            "px_min_rmsd": _m([x.get("min_rmsd_A") for x in px_ok]),
        }

    out = {
        "n_rows": len(rows),
        "n_unique_complexes": len(unique_tasks),
        "n_ok": sum(1 for v in eval_map.values() if v.get("ok")),
        "summary_by_target_arm": summary,
        "rows": rows,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(out, indent=2))
    print(f"\n[DONE] Saved co-folded GNINA audit ({out['n_ok']}/{out['n_unique_complexes']} ok) -> {args.out_json}", flush=True)
    for t, arms in summary.items():
        print(f"\n=== TARGET {t.upper()} ===")
        for arm, s in arms.items():
            print(
                f"  {arm:22s} | rigid V={s['rigid_vina']} C={s['rigid_cnn']} | "
                f"BZ_cofold raw(V={s['bz_raw_vina']},C={s['bz_raw_cnn']}) min(V={s['bz_min_vina']},C={s['bz_min_cnn']},dR={s['bz_min_rmsd']}) | "
                f"PX_cofold raw(V={s['px_raw_vina']},C={s['px_raw_cnn']}) min(V={s['px_min_vina']},C={s['px_min_cnn']},dR={s['px_min_rmsd']})"
            )


if __name__ == "__main__":
    main()

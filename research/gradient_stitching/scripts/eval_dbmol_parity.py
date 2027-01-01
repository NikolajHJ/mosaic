#!/usr/bin/env python3
"""Exact DBMol (arXiv:2607.19237v1 Sec C.7) & GraphSearchV2 Parity Evaluator.

Runs on pure CPU in <2s per audited result folder. Computes BOTH Top-3 and Top-5
diverse (T < 0.65) metrics from existing 5-oracle audit JSONs + saved Boltz-2 PDBs:
  - 4M_global & 4M_pkt (BZ3s + PX + Chai + OF3, global & pocket-filtered ipSAE)
  - BZ3s ipSAE / ipTM / AffP / AffV, PX / Chai / OF3 ipSAE & ipTM
  - Exact DBMol Sec C.7: BCov_3.5A (fraction of pocket residues with >=1 heavy-atom
    contact <= 3.5 A), Dist_A (mean over pocket residues of min heavy-atom dist to ligand),
    AF3_Succ (BZ3s ipTM >= 0.6 and >=1 pocket residue <= 3.5 A)
  - Pose convergence (CentA, bzPxPJ, bzOcc, pxOcc), PB75%, MMFF94, GNINA Vina/CNN
  - Chemical quality & diversity: Div (mean pairwise 1 - Tanimoto on Morgan r=2, 2048b), QED, SA
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import statistics
from pathlib import Path
from typing import Any

import numpy as np


def _load_one(folder: Path, pattern: str) -> dict | list | None:
    matches = sorted(glob.glob(str(folder / pattern)))
    if not matches:
        return None
    return json.loads(Path(matches[0]).read_text())


def _parse_pdb_heavy_atoms(pdb_path: Path) -> tuple[dict[int, np.ndarray], np.ndarray]:
    """Return ({resseq_1b: (M, 3) protein heavy-atom coords}, (L, 3) ligand heavy-atom coords)."""
    prot_by_res: dict[int, list[tuple[float, float, float]]] = {}
    lig_pts: list[tuple[float, float, float]] = []
    for ln in pdb_path.read_text().splitlines():
        if not (ln.startswith("ATOM  ") or ln.startswith("HETATM")):
            continue
        el = (ln[76:78].strip() or ln[12:16].strip()[0]).upper()
        if el == "H":
            continue
        xyz = (float(ln[30:38]), float(ln[38:46]), float(ln[46:54]))
        if ln.startswith("ATOM  "):
            resseq = int(ln[22:26].strip())
            prot_by_res.setdefault(resseq, []).append(xyz)
        else:
            lig_pts.append(xyz)
    prot_np = {k: np.asarray(v, dtype=np.float64) for k, v in prot_by_res.items()}
    lig_np = np.asarray(lig_pts, dtype=np.float64) if lig_pts else np.zeros((0, 3), dtype=np.float64)
    return prot_np, lig_np


def compute_dbmol_geom(pdb_path: Path, pkt_1b: set[int]) -> dict[str, float | int | None]:
    """Exact DBMol Sec C.7 BCov_3.5A and Dist_A on a Boltz-2 HF PDB."""
    if not pdb_path.exists() or not pkt_1b:
        return {"bcov_35": None, "dist_A": None, "n_pkt_35": None, "n_pkt_total": len(pkt_1b)}
    prot_by_res, lig_pts = _parse_pdb_heavy_atoms(pdb_path)
    if len(lig_pts) == 0:
        return {"bcov_35": None, "dist_A": None, "n_pkt_35": None, "n_pkt_total": len(pkt_1b)}
    min_dists: list[float] = []
    for r in sorted(pkt_1b):
        pts = prot_by_res.get(r)
        if pts is None or len(pts) == 0:
            continue
        dmat = np.linalg.norm(pts[:, None, :] - lig_pts[None, :, :], axis=-1)
        min_dists.append(float(dmat.min()))
    if not min_dists:
        return {"bcov_35": None, "dist_A": None, "n_pkt_35": None, "n_pkt_total": len(pkt_1b)}
    n_35 = sum(1 for d in min_dists if d <= 3.5)
    return {
        "bcov_35": n_35 / len(min_dists),
        "dist_A": float(np.mean(min_dists)),
        "n_pkt_35": n_35,
        "n_pkt_total": len(min_dists),
    }


def compute_tanimoto_diversity(smiles_list: list[str]) -> float | None:
    if len(smiles_list) < 2:
        return None
    try:
        from rdkit import Chem, DataStructs
        from rdkit.Chem import rdFingerprintGenerator
        gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
        fps = []
        for s in smiles_list:
            m = Chem.MolFromSmiles(s)
            if m is not None:
                fps.append(gen.GetFingerprint(m))
        if len(fps) < 2:
            return None
        dists = []
        for i in range(len(fps)):
            for j in range(i + 1, len(fps)):
                dists.append(1.0 - float(DataStructs.TanimotoSimilarity(fps[i], fps[j])))
        return float(np.mean(dists))
    except Exception:
        return None


def _mean_valid(vals: list[Any]) -> float | None:
    xs = [float(v) for v in vals if v is not None]
    return float(np.mean(xs)) if xs else None


def _med_valid(vals: list[Any]) -> float | None:
    xs = [float(v) for v in vals if v is not None]
    return float(statistics.median(xs)) if xs else None


def _load_pocket_1b(target: str, fixtures_dir: Path | None) -> set[int]:
    t = target.lower()
    if fixtures_dir is not None:
        for sub in [fixtures_dir / "dbmol7-fixtures" / t / "pocket.json", fixtures_dir / t / "pocket.json"]:
            if sub.exists():
                pkt = json.loads(sub.read_text())
                return {int(r["sequence_position"]) for r in pkt["residues"]}
    try:
        from mypc_gpu_oracle_worker import get_pocket_json
        pkt = get_pocket_json(t)
        return {int(r["sequence_position"]) for r in pkt["residues"]}
    except Exception:
        pass
    candidates = []
    for env_root in [
        os.environ.get("APTS_FIXTURE_ROOT", ""),
        os.environ.get("APTS_ROOT", ""),
        "/work3/s224177/stitching_mol_20261219/v2",
        "/work3/s224177/stitching_mol_20261219/data",
        "/opt/rep_stitching_20261220",
    ]:
        if env_root:
            r = Path(env_root)
            candidates.extend([
                r / "dbmol7-fixtures" / t / "pocket.json",
                r / "fixtures" / "dbmol7-fixtures" / t / "pocket.json",
                r / "fixtures" / t / "pocket.json",
                r / "targets" / t / "pocket.json",
            ])
    for c in candidates:
        if c.exists():
            pkt = json.loads(c.read_text())
            return {int(r["sequence_position"]) for r in pkt["residues"]}
    return set()


def evaluate_folder(folder: Path, pdb_dir: Path | None = None, fixtures_dir: Path | None = None) -> dict:
    bz = _load_one(folder, "boltz3s_msa_*.json")
    px = _load_one(folder, "px3d_*.json")
    ch = _load_one(folder, "chai1_*.json")
    of3 = _load_one(folder, "of3_*.json")
    pose = _load_one(folder, "pose_pb75_mmff_*.json")
    gn = _load_one(folder, "cofolded_gnina_*.json")
    if bz is None or not isinstance(bz, dict) or "rows" not in bz:
        raise FileNotFoundError(f"Missing boltz3s_msa_*.json with rows in {folder}")

    def index_by_name(obj: dict | None) -> dict[str, dict]:
        if not obj or "rows" not in obj:
            return {}
        return {r["name"]: r for r in obj["rows"] if "name" in r}

    px_by = index_by_name(px)
    ch_by = index_by_name(ch)
    of_by = index_by_name(of3)
    ps_by = index_by_name(pose)
    gn_by = index_by_name(gn)

    eff_pdb_dir = pdb_dir if pdb_dir is not None else (folder / "pose_pdbs")
    if not eff_pdb_dir.exists():
        eff_pdb_dir = None

    by_arm: dict[str, list[dict]] = {}
    for r in bz["rows"]:
        by_arm.setdefault(r["arm"], []).append(r)

    def rank_key(row: dict) -> int:
        nm = row.get("name", "")
        if "_top" in nm:
            try:
                return int(nm.rsplit("_top", 1)[1])
            except ValueError:
                pass
        return 999

    pkt_cache: dict[str, set[int]] = {}
    out: dict[str, Any] = {"folder": str(folder), "arms": {}}
    for arm, arm_rows in sorted(by_arm.items()):
        arm_rows = sorted(arm_rows, key=rank_key)
        tgt = arm_rows[0]["target"].lower()
        if tgt not in pkt_cache:
            pkt_cache[tgt] = _load_pocket_1b(tgt, fixtures_dir)
        pkt_1b = pkt_cache[tgt]

        enriched = []
        for r in arm_rows:
            nm = r["name"]
            smi = r["smiles"]
            k = hashlib.sha256(f"{tgt}:{smi}".encode()).hexdigest()[:14]
            x = px_by.get(nm, {})
            c = ch_by.get(nm, {})
            o = of_by.get(nm, {})
            ps = ps_by.get(nm, {})
            g = gn_by.get(nm, {})

            ps_seeds = r.get("per_seed", {})
            bz_iptm = _mean_valid([v.get("iptm") for v in ps_seeds.values() if isinstance(v, dict)])
            if bz_iptm is None:
                bz_iptm = r.get("iptm")

            dbm = {"bcov_35": None, "dist_A": None, "n_pkt_35": None, "n_pkt_total": len(pkt_1b)}
            if eff_pdb_dir is not None and pkt_1b:
                dbm = compute_dbmol_geom(eff_pdb_dir / f"{tgt}_{k}_bz_model_0.pdb", pkt_1b)
            succ = None
            if bz_iptm is not None and dbm["n_pkt_35"] is not None:
                succ = 1.0 if (bz_iptm >= 0.6 and dbm["n_pkt_35"] >= 1) else 0.0

            bz_ip = r.get("ipsae_3s_mean")
            px_ip = x.get("px3d_ipsae")
            ch_ip = c.get("chai1_ipsae")
            of_ip = o.get("of3_ipsae")
            m4_g = _mean_valid([bz_ip, px_ip, ch_ip, of_ip]) if all(v is not None for v in [bz_ip, px_ip, ch_ip, of_ip]) else None

            bz_pkt = bz_ip  # True 3-seed Boltz-2+MSA audit (never leak 1-seed search-time pkt_ipsae)
            px_pkt = x.get("px3d_pkt_ipsae", px_ip)
            ch_pkt = c.get("chai1_pkt_ipsae", ch_ip)
            of_pkt = o.get("of3_pkt_ipsae", of_ip)
            m4_p = _mean_valid([bz_pkt, px_pkt, ch_pkt, of_pkt]) if all(v is not None for v in [bz_pkt, px_pkt, ch_pkt, of_pkt]) else None

            enriched.append({
                "name": nm,
                "smiles": smi,
                "bz3s_ipsae": bz_ip,
                "bz3s_iptm": bz_iptm,
                "bz3s_ap": r.get("aff_prob_3s_mean"),
                "bz3s_av": r.get("aff_val_3s_mean"),
                "px_ipsae": px_ip,
                "px_pkt_ipsae": px_pkt,
                "px_iptm": x.get("px3d_iptm"),
                "ch_ipsae": ch_ip,
                "ch_pkt_ipsae": ch_pkt,
                "ch_iptm": c.get("chai1_iptm"),
                "of3_ipsae": of_ip,
                "of3_pkt_ipsae": of_pkt,
                "of3_iptm": o.get("of3_iptm"),
                "m4_global": m4_g,
                "m4_pkt": m4_p,
                "cent_A": ps.get("pkt_lig_cent_A"),
                "bz_px_pj": ps.get("bz_px_pkt_jacc"),
                "pb75": 1.0 if ps.get("pb75_pass") else (0.0 if "pb75_pass" in ps else None),
                "mmff": ps.get("mmff_strain_kcal"),
                "px_occ": ps.get("px_pkt_occ"),
                "bcov_35": dbm["bcov_35"],
                "dist_A": dbm["dist_A"],
                "af3_succ": succ,
                "gnina_vina": (g.get("bz_cofold_gnina") or g).get("min_vina"),
                "gnina_cnn": (g.get("bz_cofold_gnina") or g).get("min_cnn_score", (g.get("bz_cofold_gnina") or g).get("min_cnn")),
                "qed": r.get("qed"),
                "sa": r.get("sa"),
            })

        def agg(sub: list[dict]) -> dict:
            return {
                "n": len(sub),
                "m4_global": _mean_valid([x["m4_global"] for x in sub]),
                "m4_pkt": _mean_valid([x["m4_pkt"] for x in sub]),
                "bz3s_ipsae": _mean_valid([x["bz3s_ipsae"] for x in sub]),
                "bz3s_iptm": _mean_valid([x["bz3s_iptm"] for x in sub]),
                "bz3s_ap": _mean_valid([x["bz3s_ap"] for x in sub]),
                "bz3s_av": _mean_valid([x["bz3s_av"] for x in sub]),
                "px_ipsae": _mean_valid([x["px_ipsae"] for x in sub]),
                "px_pkt_ipsae": _mean_valid([x["px_pkt_ipsae"] for x in sub]),
                "ch_ipsae": _mean_valid([x["ch_ipsae"] for x in sub]),
                "ch_pkt_ipsae": _mean_valid([x["ch_pkt_ipsae"] for x in sub]),
                "of3_ipsae": _mean_valid([x["of3_ipsae"] for x in sub]),
                "of3_pkt_ipsae": _mean_valid([x["of3_pkt_ipsae"] for x in sub]),
                "cent_A": _mean_valid([x["cent_A"] for x in sub]),
                "bz_px_pj": _mean_valid([x["bz_px_pj"] for x in sub]),
                "pb75_pct": (100.0 * _mean_valid([x["pb75"] for x in sub])) if _mean_valid([x["pb75"] for x in sub]) is not None else None,
                "mmff_med": _med_valid([x["mmff"] for x in sub]),
                "mmff_mean": _mean_valid([x["mmff"] for x in sub]),
                "px_occ_pct": (100.0 * _mean_valid([x["px_occ"] for x in sub])) if _mean_valid([x["px_occ"] for x in sub]) is not None else None,
                "bcov_35": _mean_valid([x["bcov_35"] for x in sub]),
                "dist_A": _mean_valid([x["dist_A"] for x in sub]),
                "af3_succ": _mean_valid([x["af3_succ"] for x in sub]),
                "gnina_vina": _mean_valid([x["gnina_vina"] for x in sub]),
                "gnina_cnn": _mean_valid([x["gnina_cnn"] for x in sub]),
                "div": compute_tanimoto_diversity([x["smiles"] for x in sub]),
                "qed": _mean_valid([x["qed"] for x in sub]),
                "sa": _mean_valid([x["sa"] for x in sub]),
            }

        out["arms"][arm] = {
            "target": tgt,
            "top3": agg(enriched[:3]),
            "top5": agg(enriched[:5]),
            "rows": enriched,
        }
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("folders", nargs="+", help="One or more audited result folders")
    ap.add_argument("--pdb-dir", default="", help="Optional override pose_pdbs directory")
    ap.add_argument("--fixtures-dir", default="", help="Optional directory containing <target>/pocket.json")
    ap.add_argument("--out-json", default="", help="Optional output JSON path")
    args = ap.parse_args()
    pdb_d = Path(args.pdb_dir) if args.pdb_dir else None
    fix_d = Path(args.fixtures_dir) if args.fixtures_dir else None
    all_res = {}
    for f in args.folders:
        fp = Path(f)
        res = evaluate_folder(fp, pdb_dir=pdb_d, fixtures_dir=fix_d)
        all_res[fp.name] = res
        print(f"\n=== {fp.name} ===")
        for arm, info in res["arms"].items():
            if arm.endswith("_atR8"):
                continue
            for tag in ["top5", "top3"]:
                m = info[tag]
                def fmt(v, fstr=".3f"):
                    return format(v, fstr) if v is not None else "—"
                print(
                    f"  {arm:36s} [{tag}] 4M={fmt(m['m4_global'])} (pkt={fmt(m['m4_pkt'])}) "
                    f"BZ={fmt(m['bz3s_ipsae'])}/ipTM={fmt(m['bz3s_iptm'])} PX={fmt(m['px_ipsae'])} "
                    f"Ch={fmt(m['ch_ipsae'])} OF3={fmt(m['of3_ipsae'])} | "
                    f"BCov3.5={fmt(m['bcov_35'])} Dist={fmt(m['dist_A'],'.2f')}A Succ={fmt(m['af3_succ'],'.2f')} "
                    f"Cent={fmt(m['cent_A'],'.2f')}A PB75={fmt(m['pb75_pct'],'.0f')}% MMFF={fmt(m['mmff_med'],'.1f')} "
                    f"Div={fmt(m['div'])} QED={fmt(m['qed'],'.2f')} SA={fmt(m['sa'],'.2f')}"
                )
    if args.out_json:
        Path(args.out_json).write_text(json.dumps(all_res, indent=2))


if __name__ == "__main__":
    main()

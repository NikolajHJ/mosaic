"""Stage 8 (Post-Hoc CPU Audit): 3D Boltz-2 Geometry/Steric-Clash + RDKit PAINS/Brenk + Lipinski Ro5 Audit.

Runs read-only across ALL existing Stage 4 held-out Boltz-2 (seed=42, 3 recycles / 50 steps)
predicted PDB complexes and all 8 target crystal references on HPC, using exact Bondi vdW
radii (0.65x sum threshold), ligand bond-length deviation (<0.25 A vs MMFF94 reference),
internal non-bonded steric clash check (<1.15 A for atoms >=3 bonds apart), and RDKit
PAINS + Brenk medicinal-chemistry liability filters.
"""
from __future__ import annotations

import hashlib
import json
import os
import statistics
import sys
from pathlib import Path

import numpy as np
from rdkit import Chem, rdBase
from rdkit.Chem import AllChem, Descriptors, FilterCatalog, QED, RDConfig, rdMolDescriptors, rdMolTransforms

rdBase.DisableLog("rdApp.*")
sys.path.append(os.path.join(RDConfig.RDContribDir, "SA_Score"))
import sascorer  # type: ignore

SCORING = Path("/work3/s224177/overnight_20261217/scoring")
FIX = SCORING / "fixtures"
WORK = Path("/work3/s224177/research_v3_20261218")
STAGE4 = WORK / "stage4_heldout"
BZ_CACHE = STAGE4 / "boltz_s42_cache"
OUT_DIR = WORK / "stage8_geom_pains_audit"

_PAINS_PARAMS = FilterCatalog.FilterCatalogParams()
_PAINS_PARAMS.AddCatalog(FilterCatalog.FilterCatalogParams.FilterCatalogs.PAINS)
PAINS_CATALOG = FilterCatalog.FilterCatalog(_PAINS_PARAMS)

_BRENK_PARAMS = FilterCatalog.FilterCatalogParams()
_BRENK_PARAMS.AddCatalog(FilterCatalog.FilterCatalogParams.FilterCatalogs.BRENK)
BRENK_CATALOG = FilterCatalog.FilterCatalog(_BRENK_PARAMS)

VDW_RADII = {
    "H": 1.20, "C": 1.70, "N": 1.55, "O": 1.52, "F": 1.47,
    "P": 1.80, "S": 1.80, "Cl": 1.75, "Br": 1.85, "I": 1.98,
    "B": 1.92, "Si": 2.10, "Se": 1.90,
}


def pains_brenk_detail(smi: str) -> dict:
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return {
            "pains_ok": False, "brenk_ok": False, "pains_brenk_ok": False,
            "pains_alerts": [], "brenk_alerts": [],
            "mw": None, "logp": None, "hbd": None, "hba": None,
            "tpsa": None, "rot_bonds": None, "ro5_violations": None, "ro5_pass": False,
        }
    p_matches = [m.GetDescription() for m in PAINS_CATALOG.GetMatches(mol)]
    b_matches = [m.GetDescription() for m in BRENK_CATALOG.GetMatches(mol)]
    mw = float(Descriptors.MolWt(mol))
    logp = float(Descriptors.MolLogP(mol))
    hbd = int(rdMolDescriptors.CalcNumHBD(mol))
    hba = int(rdMolDescriptors.CalcNumHBA(mol))
    tpsa = float(rdMolDescriptors.CalcTPSA(mol))
    rot = int(rdMolDescriptors.CalcNumRotatableBonds(mol))
    ro5_v = int(mw > 500.0) + int(logp > 5.0) + int(hbd > 5) + int(hba > 10)
    return {
        "pains_ok": len(p_matches) == 0,
        "brenk_ok": len(b_matches) == 0,
        "pains_brenk_ok": (len(p_matches) == 0 and len(b_matches) == 0),
        "pains_alerts": p_matches[:5],
        "brenk_alerts": b_matches[:5],
        "mw": round(mw, 1),
        "logp": round(logp, 2),
        "hbd": hbd,
        "hba": hba,
        "tpsa": round(tpsa, 1),
        "rot_bonds": rot,
        "ro5_violations": ro5_v,
        "ro5_pass": ro5_v <= 1,
        "qed": round(float(QED.qed(mol)), 4),
        "ertl_sa": round(float(sascorer.calculateScore(mol)), 3),
    }


def check_boltz2_pdb_geometry_clash(pdb_path: Path, smiles: str) -> dict:
    out = {
        "pdb_exists": pdb_path.exists(),
        "geom_checked": False,
        "lig_sanitized": False,
        "max_bond_err_A": None,
        "n_internal_clashes": None,
        "n_pl_clashes_lt2A": None,
        "n_pl_vdw_clashes": None,
        "min_pl_dist_A": None,
        "geom_clash_pass": False,
    }
    if not pdb_path.exists():
        return out
    try:
        lines = pdb_path.read_text().splitlines()
        prot_coords, prot_elems = [], []
        lig_lines, lig_coords, lig_elems = [], [], []
        for ln in lines:
            if not (ln.startswith("ATOM  ") or ln.startswith("HETATM")):
                continue
            chain = ln[21:22].strip()
            elem = ln[76:78].strip() if len(ln) >= 78 else ln[12:16].strip()[0]
            elem = elem.capitalize() if len(elem) <= 2 else elem[0].upper()
            if elem == "H":
                continue
            x = float(ln[30:38])
            y = float(ln[38:46])
            z = float(ln[46:54])
            if chain == "A":
                prot_coords.append((x, y, z))
                prot_elems.append(elem)
            elif chain == "B":
                lig_coords.append((x, y, z))
                lig_elems.append(elem)
                lig_lines.append(ln)

        if not prot_coords or not lig_coords:
            return out

        P = np.asarray(prot_coords, dtype=np.float64)
        L = np.asarray(lig_coords, dtype=np.float64)
        dmat = np.linalg.norm(P[:, None, :] - L[None, :, :], axis=-1)
        min_pl = float(dmat.min())
        n_lt2 = int((dmat < 2.0).sum())
        p_rad = np.asarray([VDW_RADII.get(e, 1.70) for e in prot_elems], dtype=np.float64)
        l_rad = np.asarray([VDW_RADII.get(e, 1.70) for e in lig_elems], dtype=np.float64)
        vdw_thresh = 0.65 * (p_rad[:, None] + l_rad[None, :])
        n_vdw_clash = int((dmat < vdw_thresh).sum())

        out["min_pl_dist_A"] = round(min_pl, 3)
        out["n_pl_clashes_lt2A"] = n_lt2
        out["n_pl_vdw_clashes"] = n_vdw_clash

        mol_3d = Chem.MolFromPDBBlock("\n".join(lig_lines) + "\nEND\n", sanitize=False, removeHs=True)
        ref_mol = Chem.MolFromSmiles(smiles)
        sanitized = False
        max_bond_err = None
        n_int_clash = None

        if mol_3d is not None and ref_mol is not None:
            try:
                mol_bo = AllChem.AssignBondOrdersFromTemplate(ref_mol, mol_3d)
                Chem.SanitizeMol(mol_bo)
                sanitized = True
                conf = mol_bo.GetConformer()
                ref_h = Chem.AddHs(ref_mol)
                AllChem.EmbedMolecule(ref_h, randomSeed=17)
                try:
                    AllChem.MMFFOptimizeMolecule(ref_h, maxIters=200)
                except Exception:
                    pass
                ref_nh = Chem.RemoveHs(ref_h)
                match = mol_bo.GetSubstructMatch(ref_nh)
                if len(match) == ref_nh.GetNumAtoms():
                    ref_conf = ref_nh.GetConformer()
                    errs = [
                        abs(
                            rdMolTransforms.GetBondLength(conf, match[b.GetBeginAtomIdx()], match[b.GetEndAtomIdx()])
                            - rdMolTransforms.GetBondLength(ref_conf, b.GetBeginAtomIdx(), b.GetEndAtomIdx())
                        )
                        for b in ref_nh.GetBonds()
                    ]
                    if errs:
                        max_bond_err = float(max(errs))
                else:
                    errs = []
                    for b in mol_bo.GetBonds():
                        d_pred = rdMolTransforms.GetBondLength(conf, b.GetBeginAtomIdx(), b.GetEndAtomIdx())
                        errs.append(abs(d_pred - 1.5) if (d_pred < 1.0 or d_pred > 2.15) else 0.0)
                    max_bond_err = float(max(errs)) if errs else 0.0

                dm = Chem.GetDistanceMatrix(mol_bo)
                pos = conf.GetPositions()
                pdist = np.linalg.norm(pos[:, None, :] - pos[None, :, :], axis=-1)
                nb_mask = (dm >= 3.0) & np.triu(np.ones_like(dm, dtype=bool), k=1)
                n_int_clash = int((pdist[nb_mask] < 1.15).sum()) if nb_mask.any() else 0
            except Exception:
                pdist = np.linalg.norm(L[:, None, :] - L[None, :, :], axis=-1)
                tri = np.triu(np.ones_like(pdist, dtype=bool), k=1)
                n_int_clash = int((pdist[tri] < 0.90).sum()) if tri.any() else 0

        out["geom_checked"] = True
        out["lig_sanitized"] = sanitized
        out["max_bond_err_A"] = round(max_bond_err, 3) if max_bond_err is not None else None
        out["n_internal_clashes"] = n_int_clash
        bond_ok = (max_bond_err is not None and max_bond_err < 0.25)
        int_ok = (n_int_clash is not None and n_int_clash == 0)
        pl_ok = (n_vdw_clash == 0 and min_pl >= 1.80 and min_pl <= 5.00)
        out["geom_clash_pass"] = bool(sanitized and bond_ok and int_ok and pl_ok)
    except Exception as e:
        out["geom_err"] = str(e)[:150]
    return out


def find_pdb_for(target: str, smi: str) -> Path:
    h = hashlib.sha256(f"heldout42:{target}:{smi}".encode()).hexdigest()[:20]
    case_dir = BZ_CACHE / f"{target}_{h}" / "pred"
    if case_dir.exists():
        pdbs = list(case_dir.rglob("*_model_0.pdb"))
        if pdbs:
            return pdbs[0]
    return Path("/nonexistent")


def method_group(method: str) -> str:
    m = method.lower()
    if m == "crystal_ref":
        return "crystal_ref"
    if "v33_deep30" in m:
        return "v33_deep30_clean"
    if "v32_clean" in m:
        return "v32_clean_pains_gate"
    if "deep30" in m:
        return "stage7_deep30"
    if "sa40" in m:
        return "stage7b_sa40"
    if m.startswith("p2_"):
        return m
    if "logprod" in m and ("v3.2" in m or "v32" in m):
        return "v32_logprod"
    if "v3.2" in m or "v32" in m:
        return "v32_linear"
    if "v3.1" in m or "v31" in m:
        return "v31_twotier"
    if m.startswith("s3_"):
        return "stage3_single_tier"
    return m


def main():
    OUT_DIR.mkdir(exist_ok=True, parents=True)
    rows = []
    seen = set()

    # 1. All 8 target crystal references
    for t in ["brd4", "2iok", "2p15", "2v3d", "3a2i", "3zme", "4zzn", "5l2m"]:
        tdir = FIX / t
        ref_mol = Chem.SDMolSupplier(str(tdir / "reference.sdf"))[0]
        ref_smi = Chem.MolToSmiles(Chem.RemoveHs(ref_mol), isomericSmiles=True)
        pdb = find_pdb_for(t, ref_smi)
        chem = pains_brenk_detail(ref_smi)
        geom = check_boltz2_pdb_geometry_clash(pdb, ref_smi)
        rows.append({
            "batch": "crystal_ref",
            "group": "crystal_ref",
            "target": t,
            "method": "crystal_ref",
            "start_id": "crystal",
            "smiles": ref_smi,
            **chem,
            **geom,
        })

    # 2. All Stage 4 batches dynamically
    for p in sorted(STAGE4.glob("stage4_batch*_manifest_results.json")):
        b = p.name.replace("_manifest_results.json", "")
        data = json.loads(p.read_text())
        for r in data:
            t = r["target"]
            smi = r.get("smi") or r.get("smiles")
            meth = r["method"]
            sid = r.get("start_id", "")
            lbl = r.get("label", f"{meth}_{t}_{sid}")
            key = (t, meth, sid, smi)
            if key in seen:
                continue
            seen.add(key)
            pdb = find_pdb_for(t, smi)
            chem = pains_brenk_detail(smi)
            geom = check_boltz2_pdb_geometry_clash(pdb, smi)
            rows.append({
                "batch": f"batch{b}",
                "group": method_group(meth),
                "target": t,
                "method": meth,
                "label": lbl,
                "start_id": sid,
                "smiles": smi,
                "ipsae_s42": r.get("ipsae_s42"),
                "iptm_s42": r.get("iptm_s42"),
                "aff_prob_s42": r.get("aff_prob_s42"),
                "vina_2s_mean": r.get("vina_2s_mean"),
                "cnn_score_2s": r.get("cnn_score_2s"),
                **chem,
                **geom,
            })

    # Summarize by group
    by_g = {}
    for r in rows:
        by_g.setdefault(r["group"], []).append(r)

    summary = {}
    print("=== STAGE 8 POST-HOC 3D GEOMETRY CLASH & PAINS/BRENK AUDIT ===")
    for g, rs in sorted(by_g.items()):
        n = len(rs)
        checked = [r for r in rs if r["geom_checked"]]
        gpass = [1.0 if r["geom_clash_pass"] else 0.0 for r in checked]
        p_ok = [1.0 if r["pains_ok"] else 0.0 for r in rs]
        b_ok = [1.0 if r["brenk_ok"] else 0.0 for r in rs]
        pb_ok = [1.0 if r["pains_brenk_ok"] else 0.0 for r in rs]
        ro5_ok = [1.0 if r["ro5_pass"] else 0.0 for r in rs]
        vdw_c = [r["n_pl_vdw_clashes"] for r in checked if r["n_pl_vdw_clashes"] is not None]
        int_c = [r["n_internal_clashes"] for r in checked if r["n_internal_clashes"] is not None]
        berr = [r["max_bond_err_A"] for r in checked if r["max_bond_err_A"] is not None]
        # Top Brenk alerts
        brenk_counts = {}
        for r in rs:
            for a in r["brenk_alerts"]:
                brenk_counts[a] = brenk_counts.get(a, 0) + 1
        top_brenk = sorted(brenk_counts.items(), key=lambda kv: -kv[1])[:5]
        s = {
            "n": n,
            "geom_checked": len(checked),
            "geom_clash_pass_pct": round(100.0 * sum(gpass) / max(len(gpass), 1), 1),
            "pains_ok_pct": round(100.0 * sum(p_ok) / n, 1),
            "brenk_ok_pct": round(100.0 * sum(b_ok) / n, 1),
            "pains_brenk_ok_pct": round(100.0 * sum(pb_ok) / n, 1),
            "ro5_pass_pct": round(100.0 * sum(ro5_ok) / n, 1),
            "mean_vdw_clashes": round(statistics.mean(vdw_c), 3) if vdw_c else None,
            "mean_int_clashes": round(statistics.mean(int_c), 3) if int_c else None,
            "mean_max_bond_err_A": round(statistics.mean(berr), 4) if berr else None,
            "top_brenk_alerts": top_brenk,
        }
        summary[g] = s
        print(
            f"  {g:20s} n={n:2d} (3D={len(checked):2d}) | 3D_Pass={s['geom_clash_pass_pct']:5.1f}% "
            f"| PAINS_ok={s['pains_ok_pct']:5.1f}% | Brenk_ok={s['brenk_ok_pct']:5.1f}% "
            f"| P+B_ok={s['pains_brenk_ok_pct']:5.1f}% | Ro5={s['ro5_pass_pct']:5.1f}% "
            f"| vdW_clash={s['mean_vdw_clashes']} | bondErr={s['mean_max_bond_err_A']}A"
        )
        if top_brenk:
            print(f"      top Brenk alerts: {top_brenk}")

    out_payload = {"summary": summary, "rows": rows}
    out_file = OUT_DIR / "stage8_geom_pains_audit.json"
    out_file.write_text(json.dumps(out_payload, indent=2))
    print(f"\nSaved {len(rows)} audited complexes -> {out_file}")


if __name__ == "__main__":
    main()

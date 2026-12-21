"""Stage 11D Snapshot Held-Out Audit (RunPod RTX A5000): Strict Held-Out on All 18 Current Stage 11 Leaders.

Reads all 18 `run_*.json` or `ckpt_*.json` files in STAGE11_WORK, runs:
  1. ONE single batched `boltz predict` (seed=42, 3 recycles, 50 steps, 50 affinity steps, write_full_pae)
     over all 18 leaders + 3 crystal references (`brd4`, `4zzn`, `2v3d`) = 21 complexes.
  2. 2-seed held-out GNINA (`exhaustiveness=8`, `seed 7771 & 7772`, `--cnn_scoring rescore`).
  3. Exact Stage 8 3D vdW Clash / MMFF94 Bond-Error + RDKit PAINS/Brenk + Lipinski Ro5 + USRCAT.
  4. Saves `stage11_m4_heldout_results.json` and `STAGE11D_DONE.txt`.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from rdkit import Chem, rdBase
from rdkit.Chem import AllChem

rdBase.DisableLog("rdApp.*")
SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
import runpod_stage11_suite as s11


def main():
    t0 = time.monotonic()
    work = s11.WORK
    ho_dir = work / "heldout_s42"
    ho_ydir = ho_dir / "yamls"
    ho_ydir.mkdir(exist_ok=True, parents=True)
    for old in ho_ydir.glob("*.yaml"):
        old.unlink()

    # Load assets for brd4, 4zzn, 2v3d
    assets = {}
    for t in ("brd4", "4zzn", "2v3d"):
        td = s11.FIX / t
        seq = json.loads((td / "pocket.json").read_text())["protein_sequence"]
        assets[t] = (str(td / "protein.pdb"), str(td / "reference.sdf"), seq)

    # Collect all 18 leaders from run_*.json or ckpt_*.json
    leaders = []
    for label, arm, t, sid, allow_chg in s11.ROSTER:
        rfile = work / f"run_{label}.json"
        cfile = work / f"ckpt_{label}.json"
        if rfile.exists():
            d = json.loads(rfile.read_text())
            leaders.append({
                "label": label, "arm": arm, "target": t, "start_id": sid,
                "allow_charges": allow_chg, "m_step": d["final"]["macro"],
                "outer": d["final"]["outer"], "smi": d["end"],
            })
        elif cfile.exists():
            ck = json.loads(cfile.read_text())
            best = ck["beam"][0]
            leaders.append({
                "label": label, "arm": arm, "target": t, "start_id": sid,
                "allow_charges": allow_chg, "m_step": ck["last_m_step"],
                "outer": round(float(best[0]), 4), "smi": best[1],
            })

    print(f"[STAGE 11D] Loaded {len(leaders)} Stage 11 leaders -> writing batched Boltz-2 s42 YAMLs...", flush=True)
    ref_cids, ho_meta = {}, {}
    for t in ("brd4", "4zzn", "2v3d"):
        rm = Chem.SDMolSupplier(assets[t][1])[0]
        rsmi = Chem.MolToSmiles(Chem.RemoveHs(rm), isomericSmiles=True)
        rcid = f"{t}_{hashlib.sha256(f'heldout42:{t}:{rsmi}'.encode()).hexdigest()[:20]}"
        ref_cids[t] = rcid
        s11.write_boltz_yaml(ho_ydir / f"{rcid}.yaml", assets[t][2], rsmi)
        ho_meta[rcid] = (t, rsmi)

    dock_jobs = []
    for idx, r in enumerate(leaders):
        t, smi = r["target"], r["smi"]
        cid = f"{t}_{hashlib.sha256(f'heldout42:{t}:{smi}'.encode()).hexdigest()[:20]}"
        r["cid"] = cid
        if cid not in ho_meta:
            s11.write_boltz_yaml(ho_ydir / f"{cid}.yaml", assets[t][2], smi)
            ho_meta[cid] = (t, smi)
        dock_jobs.append((f"{idx}:{cid}", t, smi, assets[t][0], assets[t][1]))

    # 1. Single batched GPU Boltz-2 strict held-out (seed=42, 3 recycles, 50 steps)
    dt_gpu = s11.run_boltz_batch(ho_ydir, ho_dir / "boltz_out", recycles=3, steps=50, seed=42, write_pae=True)
    print(f"[STAGE 11D] Batched GPU Boltz-2 ({len(ho_meta)} complexes, 3 rec/50 steps) done in {dt_gpu}s!", flush=True)

    # 2. Parallel 2-seed held-out GNINA across 4 workers
    t_gn = time.monotonic()
    with ProcessPoolExecutor(max_workers=4) as pool:
        gn2_map = dict(pool.map(s11._dock_2seed_heldout, dock_jobs))
    print(f"[STAGE 11D] 2-seed held-out GNINA ({len(dock_jobs)} complexes) done in {time.monotonic()-t_gn:.1f}s!", flush=True)

    # 3. Parse all Boltz-2 outputs + exact 3D Clash / Bond-Error + RDKit PAINS/Brenk
    bz_ho = {}
    for cid, (t, smi) in ho_meta.items():
        pdirs = list((ho_dir / "boltz_out").glob(f"boltz_results_*/predictions/{cid}"))
        if not pdirs:
            bz_ho[cid] = {"status": "failed"}
            continue
        pdir = pdirs[0]
        af = list(pdir.glob("affinity_*.json"))
        cf = list(pdir.glob("confidence_*.json"))
        pf = list(pdir.glob("pae_*.npz"))
        pdb = list(pdir.glob("*_model_0.pdb"))
        ad = json.loads(af[0].read_text()) if af else {}
        cd = json.loads(cf[0].read_text()) if cf else {}
        ipsae = s11.compute_ipsae_from_pae(pf[0], len(assets[t][2])) if pf else 0.0
        contacts, hbonds = s11.parse_pdb_contacts(pdb[0]) if pdb else (set(), [])
        geom = s11.check_3d_geometry(pdb[0], smi) if pdb else {"geom_clash_pass": False}
        bz_ho[cid] = {
            "status": "ok", "ipsae_s42": ipsae,
            "iptm_s42": round(float(cd.get("iptm", 0.0)), 4),
            "aff_prob_s42": round(float(ad.get("affinity_probability_binary", 0.0)), 4),
            "aff_val_s42": round(float(ad.get("affinity_pred_value", 9.0)), 3),
            "contacts": sorted(contacts), "hbonds": hbonds, **geom,
        }

    ref_contacts = {t: set(bz_ho.get(ref_cids[t], {}).get("contacts", [])) for t in ("brd4", "4zzn", "2v3d")}

    rows = []
    for idx, r in enumerate(leaders):
        t, smi, cid = r["target"], r["smi"], r["cid"]
        bz = bz_ho.get(cid, {})
        gn = gn2_map.get(f"{idx}:{cid}", {})
        ch = s11.pains_brenk_chem(smi, assets[t][1])
        cset = set(bz.get("contacts", []))
        rset = ref_contacts.get(t, set())
        jacc = round(len(cset & rset) / max(len(cset | rset), 1), 4) if rset else 0.0
        row = {
            "label": r["label"], "arm": r["arm"], "target": t, "start_id": r["start_id"],
            "allow_charges": r["allow_charges"], "m_step": r["m_step"], "outer": r["outer"],
            "smi": smi, **ch, **gn,
            "ipsae_s42": bz.get("ipsae_s42"), "iptm_s42": bz.get("iptm_s42"),
            "aff_prob_s42": bz.get("aff_prob_s42"), "aff_val_s42": bz.get("aff_val_s42"),
            "pocket_jaccard_vs_crystal": jacc, "n_hbonds": len(bz.get("hbonds", [])),
            "top_hbonds": bz.get("hbonds", [])[:5],
            "contacts": bz.get("contacts", []),
            "max_bond_err_A": bz.get("max_bond_err_A"),
            "n_internal_clashes": bz.get("n_internal_clashes"),
            "n_pl_vdw_clashes": bz.get("n_pl_vdw_clashes"),
            "min_pl_dist_A": bz.get("min_pl_dist_A"),
            "geom_clash_pass": bz.get("geom_clash_pass"),
        }
        rows.append(row)
        print(
            f"  [S11D] {row['label']:20s} ({row['arm']:10s},{t:4s},m{row['m_step']}) | "
            f"ipSAE={row['ipsae_s42']} ipTM={row['iptm_s42']} AffP={row['aff_prob_s42']} "
            f"Vina={row['vina_2s_mean']} CNN={row['cnn_score_2s']} PktJ={jacc} "
            f"chg={row['net_charge']:+d} QED={row['qed']} SA={row['ertl_sa']} "
            f"3D={row['geom_clash_pass']} P+B={row['pains_brenk_ok']}",
            flush=True,
        )

    out_path = work / "stage11_m4_heldout_results.json"
    out_path.write_text(json.dumps({"crystals": {t: bz_ho.get(ref_cids[t], {}) for t in ref_cids}, "results": rows}, indent=2))
    (work / "STAGE11D_DONE.txt").write_text(f"STAGE11D DONE in {time.monotonic()-t0:.1f}s\n")
    print(f"\n[STAGE 11D COMPLETE] {len(rows)} rows saved -> {out_path} ({time.monotonic()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()

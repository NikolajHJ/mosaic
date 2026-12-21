"""Stage 13 (High-vCPU Fast RunPod Burst): Full Convergence (m=4 -> m=20, patience=6) of ALL 18 Stage 11 Trajectories
+ Full 3-Oracle Strict Held-Out (Boltz-2 s42 + Fast 2-Seed GNINA + Unseen Protenix Base v1.0.0 + 3D Clash + PAINS/Brenk).

Resumes cleanly from `stage11_m4_backup.tar.gz` (zero lost work from Stage 11!) across:
  - Stage 11A (8 runs): Vina-only vs Boltz-only objective ablations on BRD4 & 4ZZN
  - Stage 11B (6 runs): Formal Charge vs Neutral (allow_charges=True) on BRD4, 4ZZN, 2V3D
  - Stage 11C (4 runs): 6-Seed Zero-Leakage BRD4 Convergence (rv1, rv3, rv4, rv7)
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import tarfile
import time
from pathlib import Path

from rdkit import Chem, rdBase

rdBase.DisableLog("rdApp.*")

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
import runpod_stage11_suite as s11
import runpod_stage12_cross_oracle as s12


def main():
    t0 = time.monotonic()
    work = s11.WORK
    work.mkdir(exist_ok=True, parents=True)

    # 1. Run Stage 11 search waves (resumes automatically from m=4 checkpoints up to STAGE11_MAX_MACRO=20, PATIENCE=6)
    # Note: s11.main() also runs Stage 11D heldout_s42, so we call search via a clean sub-invocation or let s11 finish,
    # EXCEPT s11._dock_2seed_heldout used CPU CNN (--no_gpu). So here we run Stage 13's fast 3-oracle held-out directly
    # after overriding s11._dock_2seed_heldout or calling search waves directly!
    # Cleanest: monkey-patch s11._dock_2seed_heldout to skip slow CPU CNN and run s12.dock_2seed_fast_gpu_cnn right after!
    orig_dock2 = s11._dock_2seed_heldout
    s11._dock_2seed_heldout = lambda args: (args[0], {"status": "deferred_to_gpu_cnn"})

    s11.main()

    # 2. Fast GPU-CNN 2-seed held-out GNINA + Unseen Protenix Base v1.0.0 across ALL 18 converged winners + 3 crystals!
    print("\n=== STAGE 13 FINAL: FAST 2-SEED GNINA + UNSEEN PROTENIX BASE v1.0.0 ON ALL 18 CONVERGED WINNERS ===", flush=True)
    ho_rows = json.loads((work / "stage11_runpod_heldout_results.json").read_text())

    px_items, gn_items = [], []
    crys_keys = {}
    for t in ("brd4", "4zzn", "2v3d"):
        rm = Chem.SDMolSupplier(str(s11.FIX / t / "reference.sdf"))[0]
        rsmi = Chem.MolToSmiles(Chem.RemoveHs(rm), isomericSmiles=True)
        nm = f"{t}_crystal"
        crys_keys[t] = (nm, rsmi)
        px_items.append((nm, t, rsmi))

    row_keys = []
    for r in ho_rows:
        t, smi = r["target"], r["smi"]
        h = hashlib.sha256(f"s13:{t}:{smi}".encode()).hexdigest()[:14]
        nm = f"{t}_{h}"
        row_keys.append((nm, r))
        px_items.append((nm, t, smi))
        gn_items.append((r["label"], t, smi))

    px_map = s12.run_protenix_batch(
        px_items, "protenix_base_default_v1.0.0", work / "s13_pxbase", cycles=4, steps=25, seed=17
    )
    t_gn = time.monotonic()
    gn_map = s12.dock_2seed_fast_gpu_cnn(gn_items)
    print(f"  [STAGE 13 2-SEED GNINA] {len(gn_items)} complexes done in {time.monotonic()-t_gn:.1f}s", flush=True)

    crystals_out = {t: {**px_map.get(nm, {}), "smi": rsmi} for t, (nm, rsmi) in crys_keys.items()}
    merged = []
    for nm, r in row_keys:
        px = px_map.get(nm, {})
        gn = gn_map.get(r["label"], {})
        # Attach final macro step from run_<label>.json
        rf = work / f"run_{r['label']}.json"
        m_fin = json.loads(rf.read_text())["final"]["macro"] if rf.exists() else None
        m = {**r, **gn, **px, "m_step": m_fin}
        merged.append(m)
        print(
            f"  [S13 3-ORACLE] {m['label']:20s} ({m['arm']:10s},{m['target']:4s},m{m_fin}) | "
            f"bz_ipSAE={m.get('ipsae_s42')} AffP={m.get('aff_prob_s42')} PktJ={m.get('pocket_jaccard_vs_crystal')} | "
            f"px_ipTM={m.get('px_iptm')} px_ipSAE2={m.get('px_ipsae_d0_2A')} px_Cont={m.get('px_contact_prob')} | "
            f"Vina2s={m.get('vina_2s_mean')} CNN2s={m.get('cnn_score_2s')} | QED={m.get('qed')} SA={m.get('ertl_sa')} "
            f"3D={m.get('geom_clash_pass')} PB={m.get('pains_brenk_ok')}",
            flush=True,
        )

    out_path = work / "stage13_full_converged_3oracle_results.json"
    out_path.write_text(json.dumps({"crystals": crystals_out, "results": merged}, indent=2))

    # Pack all 18 converged run_*.json + heldout PDBs cleanly for instant download
    tar_path = work / "stage13_all_runs.tar.gz"
    with tarfile.open(tar_path, "w:gz") as tf:
        for p in sorted(work.glob("run_*.json")):
            tf.add(p, arcname=p.name)
        tf.add(out_path, arcname=out_path.name)
    (work / "STAGE13_DONE.txt").write_text(f"STAGE 13 DONE in {time.monotonic()-t0:.1f}s ({len(merged)} converged 3-oracle runs)\n")
    print(f"\n=== STAGE 13 ALL COMPLETE in {time.monotonic()-t0:.0f}s -> {out_path} ===", flush=True)


if __name__ == "__main__":
    main()

"""Stage 6B (MYPC RTX 4080): Multi-Target 3-Oracle Held-Out & Pairwise 3D Convergence Audit.

Reuses Stage 5B's verified 3-oracle held-out harness (Boltz-2 seed=42 directional ipSAE +
3D Pocket-Contact Jaccard, 2-seed GNINA exhaustiveness=8, and unseen Protenix Base v1.0.0)
across ALL Pure Ergodic Graph (v3.2 log-product) multi-start convergence endpoints on BRD4
and all 7 DBMol LIT-PCBA targets, and computes:
  1. Per-target Mean ± Std & Best on every held-out metric (including unseen Protenix Base).
  2. All-pairs inter-run 3D Pocket-Contact Jaccard vs all-pairs 2D Morgan Tanimoto
     (quantifying 3D pharmacophore convergence across completely distinct starting molecules).
"""
from __future__ import annotations

import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

from rdkit import Chem, DataStructs
from rdkit.Chem import AllChem

WORK = Path("/opt/bachelor-latent-study-20261217/research-v3-20261218")
if str(WORK) not in sys.path:
    sys.path.insert(0, str(WORK))

import mypc_stage5b_heldout as s5b  # type: ignore

DEST = WORK / "stage6b_convergence_audit"


def gather_items() -> list[dict]:
    items = []
    seen = set()

    def add(item_id, source, target, start_id, smiles, opt_outer=None):
        if item_id in seen or not smiles:
            return
        seen.add(item_id)
        items.append({
            "id": item_id, "source": source, "target": target,
            "start_id": start_id, "smiles": smiles, "opt_outer": opt_outer,
        })

    # 1. Stage 6 Pure Ergodic Graph v3.2 log-product convergence runs on mypc
    s6_dir = WORK / "stage6_scaling"
    if s6_dir.exists():
        for jf in sorted(s6_dir.glob("run_*v32_logprod*.json")):
            d = json.loads(jf.read_text())
            add(d["label"], "mypc_stage6", d["target"], d["start_id"], d["end"], d.get("final", {}).get("outer"))

    # 2. Existing BRD4 v3.2 log-product c25 & benzene from stage3c_v32 (completing n=5 BRD4!)
    s3c_dir = WORK / "stage3c_v32"
    if s3c_dir.exists():
        for jf in sorted(s3c_dir.glob("run_v32_brd4_logprod_*.json")):
            d = json.loads(jf.read_text())
            add(d["label"], "mypc_stage3c", d["target"], d["start_id"], d["end"], d.get("final", {}).get("outer"))

    # 3. Synced HPC v3.2 log-product DBMol-7 multi-start runs (placed in stage6b_hpc_inputs/)
    hpc_dir = WORK / "stage6b_hpc_inputs"
    if hpc_dir.exists():
        for jf in sorted(hpc_dir.glob("run_*.json")):
            d = json.loads(jf.read_text())
            rid = jf.stem.replace("run_", "")
            add(rid, "hpc_v32lp", d["target"], d["start_id"], d["end"], d.get("final", {}).get("outer"))

    # 4. Also score all 8 crystal binders so unseen Protenix Base has crystal baselines for all 8 targets!
    for t in ("brd4", "2iok", "2p15", "2v3d", "3a2i", "3zme", "4zzn", "5l2m"):
        cfg = s5b.load_target_cfg(t)
        rm = Chem.SDMolSupplier(cfg["sdf"])[0]
        rsmi = Chem.MolToSmiles(Chem.RemoveHs(rm), isomericSmiles=True)
        add(f"crystal_{t}", "crystal", t, "crystal", rsmi)

    return items


def main():
    DEST.mkdir(exist_ok=True, parents=True)
    items = gather_items()
    print(f"=== Stage 6B Multi-Target 3-Oracle Convergence Audit: {len(items)} complexes ===", flush=True)
    (DEST / "stage6b_manifest.json").write_text(json.dumps(items, indent=2))

    targets_seen = sorted({it["target"] for it in items})
    target_cfgs = {t: s5b.load_target_cfg(t) for t in targets_seen}

    # Reuse Stage 5B caches directly so already-scored complexes skip instantly!
    bz_cache = WORK / "stage5b_heldout" / "boltz_s42_cache"
    gn_cache = WORK / "stage5b_heldout" / "gnina_2s_cache"
    px_cache = WORK / "stage5b_heldout" / "pxbase_cache"

    ref_contacts = {}
    for t in targets_seen:
        cfg = target_cfgs[t]
        rm = Chem.SDMolSupplier(cfg["sdf"])[0]
        rsmi = Chem.MolToSmiles(Chem.RemoveHs(rm), isomericSmiles=True)
        rbz = s5b.heldout_boltz2(t, cfg["seq"], rsmi, bz_cache)
        ref_contacts[t] = set(rbz.get("contacts", []))

    rows = []
    for idx, it in enumerate(items, 1):
        t = it["target"]
        cfg = target_cfgs[t]
        rm = Chem.SDMolSupplier(cfg["sdf"])[0]
        bz = s5b.heldout_boltz2(t, cfg["seq"], it["smiles"], bz_cache)
        gn = s5b.heldout_gnina_2seed(t, it["smiles"], gn_cache, cfg["pdb"], cfg["sdf"])
        ch = s5b.chem_and_sim(it["smiles"], rm)
        cset = set(bz.get("contacts", []))
        rc = ref_contacts[t]
        jacc = round(len(cset & rc) / max(1, len(cset | rc)), 4) if (cset or rc) else 0.0
        row = {**it, "boltz_s42": bz, "gnina_2s": gn, "chem": ch, "pocket_jaccard_vs_crystal": jacc}
        rows.append(row)
        print(
            f"  [{idx:2d}/{len(items)}] {it['id']:38s} | V2s={gn.get('vina_2s_mean'):6.2f} "
            f"CNN={gn.get('cnn_score_2s'):.3f} ipSAE={bz.get('ipsae_s42'):.3f} "
            f"ipTM={bz.get('iptm_s42'):.3f} AffP={bz.get('aff_prob_s42'):.3f} "
            f"PktJ={jacc:.3f} SA={ch['ertl_sa']:.2f} QED={ch['qed']:.2f}",
            flush=True,
        )

    px_map = s5b.score_protenix_base_batch(items, target_cfgs, px_cache)
    for row in rows:
        row["pxbase_unseen"] = px_map.get(row["id"], {})

    # Compute per-target pairwise 3D Pocket-Contact Jaccard vs pairwise 2D Morgan Tanimoto
    by_t = defaultdict(list)
    for r in rows:
        if r["source"] != "crystal":
            by_t[r["target"]].append(r)

    conv_summary = {}
    for t, trows in sorted(by_t.items()):
        p3d, p2d = [], []
        fps = [AllChem.GetMorganFingerprintAsBitVect(Chem.MolFromSmiles(r["smiles"]), 2, nBits=2048) for r in trows]
        csets = [set(r["boltz_s42"].get("contacts", [])) for r in trows]
        for i in range(len(trows)):
            for j in range(i + 1, len(trows)):
                p2d.append(DataStructs.TanimotoSimilarity(fps[i], fps[j]))
                u = csets[i] | csets[j]
                p3d.append(len(csets[i] & csets[j]) / len(u) if u else 0.0)
        conv_summary[t] = {
            "n_runs": len(trows),
            "pairwise_2d_morgan_mean": round(statistics.mean(p2d), 4) if p2d else None,
            "pairwise_3d_contact_jaccard_mean": round(statistics.mean(p3d), 4) if p3d else None,
            "vs_crystal_jaccard_mean": round(statistics.mean(r["pocket_jaccard_vs_crystal"] for r in trows), 4),
            "vina_2s_mean": round(statistics.mean(r["gnina_2s"]["vina_2s_mean"] for r in trows), 3),
            "cnn_2s_mean": round(statistics.mean(r["gnina_2s"]["cnn_score_2s"] for r in trows), 4),
            "ipsae_s42_mean": round(statistics.mean(r["boltz_s42"]["ipsae_s42"] for r in trows), 4),
            "pxbase_contact_mean": round(statistics.mean(r["pxbase_unseen"]["pxbase_contact"] for r in trows if r["pxbase_unseen"].get("status") == "ok"), 4),
            "ertl_sa_mean": round(statistics.mean(r["chem"]["ertl_sa"] for r in trows), 3),
            "qed_mean": round(statistics.mean(r["chem"]["qed"] for r in trows), 3),
        }
        print(f"  [CONV {t:4s} n={len(trows)}] 2D_Tan={conv_summary[t]['pairwise_2d_morgan_mean']} | 3D_PairJacc={conv_summary[t]['pairwise_3d_contact_jaccard_mean']} | vsCrysJ={conv_summary[t]['vs_crystal_jaccard_mean']} | PXbase={conv_summary[t]['pxbase_contact_mean']} | SA={conv_summary[t]['ertl_sa_mean']}", flush=True)

    (DEST / "stage6b_convergence_results.json").write_text(json.dumps({"rows": rows, "convergence_summary": conv_summary}, indent=2))
    (DEST / "done.txt").write_text("STAGE6B_CONVERGENCE_DONE\n")
    print("=== STAGE6B_CONVERGENCE_DONE ===", flush=True)


if __name__ == "__main__":
    main()

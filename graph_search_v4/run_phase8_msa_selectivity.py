"""Phase 8: True MSA-Folded Protenix Base v1.0.0 3D Cross-Validation (All 8 Targets) + 6x6 v4.6 Selectivity Matrix.

Motivation:
  Our Phase 7A 3D coordinate audit uncovered that standard single-sequence (`--use_msa false`)
  Protenix Base v1.0.0 fails to fold most targets (`pLDDT 37-49`, `CA-RMSD 17-20 A`), compressing
  `px_contact_prob` even for experimental crystal ligands (`0.075-0.158`). Providing real ligand-free
  protein MSAs (`unpairedMsaPath`, `--use_msa true`) restores sub-Angstrom AF3-class folding so we can:
    1. Re-audit ALL 8 targets (`BRD4`, `4ZZN`, `21ER`, `9O0Z`, `2P15full`, `3ZMEfull`, `9THT`, `36EN`)
       under a truly folded, completely unseen second all-atom co-folding model (`Protenix Base + MSA`)
       across Crystal, `Vina-500->Top-60`, `MolPAL-GP`, `Graph GA`, `DBMol`, `BRICS-GPBO`, and `v4.x`.
    2. Compute exact cross-model 3D structural pose agreement (`Boltz-2` vs `Folded Protenix Base`
       ligand centroid distance in Angstroms, pocket CA RMSD, and shared contact Jaccard).
    3. Compute the full `6x6` cross-target selectivity matrix (`2-seed blind HF Boltz-2`) for both
       `v46_cons_2s` and `brics_gpbo` Top-1 winners across all 6 Phase 7A/7B targets
       (`2P15full`, `3ZMEfull`, `36EN`, `9THT`, `21ER`, `9O0Z`).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

import gemmi
import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
import audit_cross_model_3d as a3d
import oracles_v4 as orc
import run_phase4_v43 as p4

ALL8_TARGETS = ["brd4", "4zzn", "21er", "9o0z", "2p15full", "3zmefull", "9tht", "36en"]
SEL6_TARGETS = ["2p15full", "3zmefull", "36en", "9tht", "21er", "9o0z"]
TPL_TARGETS = {"3zmefull", "9tht", "9o0z"}


def _load_top3(json_path: Path, target: str, arm: str) -> list[dict]:
    if not json_path.exists():
        return []
    d = json.loads(json_path.read_text())
    rows = d.get("evaluations", d.get("records", []))
    out = [r for r in rows if r.get("target", "").lower() == target and r.get("arm") == arm]
    out.sort(key=lambda r: int(r.get("rank", 99)))
    return out[:3]


def build_msa_audit_panel(root: Path, assets: dict[str, dict]) -> list[dict]:
    """Assemble the unified cross-paradigm champion panel across all 8 targets (Crystal + baselines + v4.x)."""
    p1 = root / "phase1_pilot/phase1_pilot_2seed_3oracle_final.json"
    p3 = root / "phase3_v42/phase3_v42_budget_scaling_final.json"
    p4j = root / "phase4_v43/phase4_v43_dbmol_template_final.json"
    p5 = root / "phase5_v44/phase5_v44_consensus_3seed_final.json"
    p6 = root / "phase6_v45/phase6_v45_postcutoff_final.json"
    p7a = root / "phase7_v46/phase7_v46_brics_2seed_final.json"
    p7b = root / "phase7b_v46/phase7_v46_brics_2seed_final.json"

    specs: list[tuple[str, str, Path, str]] = [
        # (target, label, source_json, arm_in_json)
        ("brd4", "vina500_bz60", p3, "vina500_bz60_N60"),
        ("brd4", "v42_blind_clust", p3, "v42_blind_clust_N108"),
        ("4zzn", "vina500_bz60", p3, "vina500_bz60_N60"),
        ("4zzn", "v42_2stage_s1", p3, "v42_2stage_union_N108"),
        ("4zzn", "v44_2stage_s3", p5, "v44_2stage_s3_N108"),
        ("21er", "vina500_bz60", p3, "vina500_bz60_N60"),
        ("21er", "v42_2stage_s1", p3, "v42_2stage_union_N108"),
        ("21er", "v46_cons_2s", p7b, "v46_cons_2s_N108_2s"),
        ("21er", "brics_gpbo", p7b, "brics_gpbo_N108_2s"),
        ("9o0z", "vina500_bz60", p3, "vina500_bz60_N60"),
        ("9o0z", "v43_2stage_tpl", p4j, "v43_2stage_tpl_N108"),
        ("9o0z", "v46_cons_2s", p7b, "v46_cons_2s_N108_2s"),
        ("9o0z", "brics_gpbo", p7b, "brics_gpbo_N108_2s"),
        ("2p15full", "dbmol_arxiv2607", p7a, "dbmol_arxiv2607"),
        ("2p15full", "vina500_bz60", p6, "vina500_bz60_N60"),
        ("2p15full", "v44_single_bz", p5, "v44_single_bz_N108"),
        ("2p15full", "v46_cons_2s", p7a, "v46_cons_2s_N108_2s"),
        ("2p15full", "brics_gpbo", p7a, "brics_gpbo_N108_2s"),
        ("3zmefull", "dbmol_arxiv2607", p7a, "dbmol_arxiv2607"),
        ("3zmefull", "vina500_bz60", p6, "vina500_bz60_N60"),
        ("3zmefull", "v44_consensus", p5, "v44_consensus_bz_pxt_N108"),
        ("3zmefull", "v46_cons_2s", p7a, "v46_cons_2s_N108_2s"),
        ("3zmefull", "brics_gpbo", p7a, "brics_gpbo_N108_2s"),
        ("9tht", "vina500_bz60", p6, "vina500_bz60_N60"),
        ("9tht", "molpal_gp", p6, "molpal_gp_N108"),
        ("9tht", "v45_2stage_union", p6, "v45_2stage_union_N108"),
        ("9tht", "v46_cons_2s", p7b, "v46_cons_2s_N108_2s"),
        ("9tht", "brics_gpbo", p7b, "brics_gpbo_N108_2s"),
        ("36en", "vina500_bz60", p6, "vina500_bz60_N60"),
        ("36en", "molpal_gp", p6, "molpal_gp_N108"),
        ("36en", "v46_cons_2s", p7a, "v46_cons_2s_N108_2s"),
        ("36en", "brics_gpbo", p7a, "brics_gpbo_N108_2s"),
    ]

    panel: list[dict] = []
    for t in ALL8_TARGETS:
        panel.append({
            "key": f"{t}__crystal__r0", "target": t, "arm": "crystal", "rank": 0,
            "smi": assets[t]["ref_smi"], "use_tpl": (t in TPL_TARGETS),
        })
    for t, label, jp, arm in specs:
        rows = _load_top3(jp, t, arm)
        for idx, r in enumerate(rows, 1):
            smi = r.get("smi", r.get("smiles", ""))
            if not smi:
                continue
            panel.append({
                "key": f"{t}__{label}__r{idx}", "target": t, "arm": label, "rank": idx,
                "smi": smi, "use_tpl": bool(r.get("use_tpl", t in TPL_TARGETS)),
                "bz_ipsae": r.get("blind_ipsae"), "bz_aff_prob": r.get("blind_aff_prob"),
                "bz_aff_val": r.get("blind_aff_val"), "gnina_vina": r.get("vina_2s_mean"),
                "gnina_cnn": r.get("cnn_score_2s"), "ertl_sa": r.get("ertl_sa"), "qed": r.get("qed"),
            })
    return panel


def run_msa_protenix_and_3d(p8_dir: Path, root: Path, shared_cache: Path, msa_dir: Path, fix_dirs: str) -> None:
    p8_dir.mkdir(exist_ok=True, parents=True)
    assets = p4.load_assets(fix_dirs, ALL8_TARGETS)
    panel = build_msa_audit_panel(root, assets)
    print(f"[P8 MSA PROTENIX] Panel has {len(panel)} target-ligand entries across {len(ALL8_TARGETS)} targets", flush=True)

    ho_px_msa = shared_cache / "heldout_protenix_base_msa_cache"
    uniq_items = [(it["key"], it["target"], it["smi"]) for it in panel]
    all_px: dict[str, dict] = {}
    for ci in range(0, len(uniq_items), 24):
        res = orc.score_protenix_batch(
            uniq_items[ci:ci + 24], assets, p8_dir / f"px_msa_c{ci}",
            model_name="protenix_base_default_v1.0.0", cycles=4, steps=25, seed=17,
            cache_dir=ho_px_msa, msa_dir=msa_dir,
        )
        all_px.update(res)
        (p8_dir / "eval_protenix_msa_p8.json").write_text(json.dumps(all_px, indent=2))

    # Cross-model 3D alignment (Boltz-2 HF PDB vs Folded MSA Protenix Base CIF + Crystal backbone RMSD!)
    px_cifs: dict[str, Path] = {}
    for p in p8_dir.rglob("*_sample_0.cif"):
        px_cifs[p.name.replace("_sample_0.cif", "")] = p
    bz_pdbs: dict[str, Path] = {}
    for base in (root / "phase7_v46/heldout_bz", root / "phase7b_v46/heldout_bz", root / "phase6_v45/heldout_bz", root / "phase5_v44/heldout_bz", root / "phase4_v43/heldout_bz", root / "phase3_v42/heldout_bz", shared_cache / "heldout_blind_hf_cache"):
        if base.exists():
            for p in base.rglob("*_model_0.pdb"):
                bz_pdbs[p.parent.name] = p

    enriched = []
    for it in panel:
        t, smi, ut = it["target"], it["smi"], bool(it.get("use_tpl", False))
        pxd = all_px.get(it["key"], {})
        tp = "tpl_" if ut else ""
        bz_cid = f"{t}_{'t' if ut else ''}b_{hashlib.sha256(f'{tp}blind_r3_s50_sd42:{t}:{smi}'.encode()).hexdigest()[:16]}"
        px_h = hashlib.sha256(f"protenix_base_default_v1.0.0:c4:s25:sd17:msa:{t}:{smi}".encode()).hexdigest()[:14]
        px_nm = f"{t}_{px_h}"
        geom_3d = {}
        bz_p = bz_pdbs.get(bz_cid)
        px_p = px_cifs.get(px_nm)
        if bz_p and px_p:
            try:
                bz_ca, bz_lig = a3d._extract_ca_and_lig(bz_p)
                px_ca, px_lig = a3d._extract_ca_and_lig(px_p)
                common = sorted(set(bz_ca) & set(px_ca))
                if len(common) >= 20 and bz_lig.size > 0 and px_lig.size > 0:
                    P = np.array([bz_ca[i] for i in common])
                    Q = np.array([px_ca[i] for i in common])
                    g_rmsd, R, Pm, Qm = a3d._kabsch(P, Q)
                    pkt = set(assets[t]["pocket_positions"])
                    p_common = [i for i in common if i in pkt]
                    Pp = (np.array([bz_ca[i] for i in p_common]) - Pm) @ R.T + Qm if p_common else P
                    Qp = np.array([px_ca[i] for i in p_common]) if p_common else Q
                    p_rmsd = float(np.sqrt(np.mean(np.sum((Pp - Qp) ** 2, axis=1))))
                    bz_lig_al = (bz_lig - Pm) @ R.T + Qm
                    cent_dist = float(np.linalg.norm(bz_lig_al.mean(0) - px_lig.mean(0)))
                    c_bz = a3d._contact_residues(bz_ca, bz_lig, 8.0) & pkt
                    c_px = a3d._contact_residues(px_ca, px_lig, 8.0) & pkt
                    jacc = len(c_bz & c_px) / max(1, len(c_bz | c_px))
                    geom_3d = {
                        "bz_vs_pxmsa_glob_ca_A": round(g_rmsd, 2),
                        "bz_vs_pxmsa_pkt_ca_A": round(p_rmsd, 2),
                        "bz_vs_pxmsa_lig_cent_A": round(cent_dist, 2),
                        "bz_vs_pxmsa_pkt_jacc": round(jacc, 3),
                    }
            except Exception:
                pass
        enriched.append({**it, **pxd, **geom_3d})

    out_p = p8_dir / "phase8_msa_protenix_3d_audit.json"
    out_p.write_text(json.dumps({"targets": ALL8_TARGETS, "records": enriched}, indent=2))

    # Print clean summary by target & arm
    for t in ALL8_TARGETS:
        t_rows = [r for r in enriched if r["target"] == t]
        if not t_rows:
            continue
        print(f"\n--- PHASE 8 MSA-FOLDED PROTENIX BASE 3D AUDIT: {t.upper()} ---")
        for arm in list(dict.fromkeys(r["arm"] for r in t_rows)):
            sub = [r for r in t_rows if r["arm"] == arm]
            def av(f):
                vs = [float(r[f]) for r in sub if r.get(f) is not None]
                return statistics.mean(vs) if vs else float("nan")
            print(
                f"  {arm:18s} | px_pTM={av('px_ptm'):5.3f} px_pLDDT={av('px_plddt'):5.1f} px_ipTM={av('px_iptm'):5.3f} "
                f"px_pktIP={av('px_pocket_ipsae'):5.3f} pxC={av('px_contact_prob'):5.3f} | "
                f"3D_globCA={av('bz_vs_pxmsa_glob_ca_A'):4.2f}A ligCent={av('bz_vs_pxmsa_lig_cent_A'):5.2f}A pktJacc={av('bz_vs_pxmsa_pkt_jacc'):4.2f}"
            )
    print(f"\nSaved -> {out_p}", flush=True)


def run_6x6_selectivity(p8_dir: Path, root: Path, shared_cache: Path, fix_dirs: str) -> None:
    """Run 6x6 cross-target selectivity (2-seed blind HF Boltz-2) for v46_cons_2s & brics_gpbo Top-1 winners."""
    p8_dir.mkdir(exist_ok=True, parents=True)
    assets = p4.load_assets(fix_dirs, SEL6_TARGETS)
    p7a = root / "phase7_v46/phase7_v46_brics_2seed_final.json"
    p7b = root / "phase7b_v46/phase7_v46_brics_2seed_final.json"

    ligs: list[tuple[str, str, str]] = []  # (arm_tag, src_target, smi)
    for t in SEL6_TARGETS:
        src = p7a if t in ("2p15full", "3zmefull", "36en") else p7b
        for arm_tag, arm_name in (("v46_cons_2s", "v46_cons_2s_N108_2s"), ("brics_gpbo", "brics_gpbo_N108_2s")):
            top = _load_top3(src, t, arm_name)
            if top:
                ligs.append((arm_tag, t, top[0]["smi"]))

    bz_items = list(dict.fromkeys(
        (eval_t, smi, False, eval_t in TPL_TARGETS)
        for _, _, smi in ligs
        for eval_t in SEL6_TARGETS
    ))
    print(f"\n[P8 6x6 SELECTIVITY] Scoring {len(bz_items)} unique target-ligand pairs (2-seed blind HF Boltz-2)...", flush=True)
    ho_bz = shared_cache / "heldout_blind_hf_cache"
    res_sd = {}
    for sd in (42, 101):
        res_sd[sd] = orc.score_boltz_mixed_batch(
            bz_items, assets, ho_bz, p8_dir / "sel6_bz", f"p8_sel6_s{sd}",
            recycles=3, steps=50, seed=sd, write_pae=True,
        )

    summary = {"targets": SEL6_TARGETS, "paradigms": {}}
    for arm_tag in ("v46_cons_2s", "brics_gpbo"):
        arm_ligs = [(src_t, smi) for at, src_t, smi in ligs if at == arm_tag]
        mat = {}
        print(f"\n=== 6x6 CROSS-TARGET SELECTIVITY: {arm_tag.upper()} (Top-1, 2-seed blind HF Boltz-2) ===")
        for src_t, smi in arm_ligs:
            row = {}
            for ev_t in SEL6_TARGETS:
                oks = [res_sd[sd].get((ev_t, smi, False, ev_t in TPL_TARGETS), {}) for sd in (42, 101)]
                oks = [r for r in oks if r.get("status") == "ok"]
                def _m(f):
                    vs = [float(r[f]) for r in oks if r.get(f) is not None]
                    return round(statistics.mean(vs), 4) if vs else 0.0
                row[ev_t] = {"ipsae": _m("ipsae"), "aff_prob": _m("aff_prob"), "aff_val": _m("aff_val")}
            on_ip = row[src_t]["ipsae"]
            off_ip = statistics.mean(row[et]["ipsae"] for et in SEL6_TARGETS if et != src_t)
            on_ap = row[src_t]["aff_prob"]
            off_ap = statistics.mean(row[et]["aff_prob"] for et in SEL6_TARGETS if et != src_t)
            mat[src_t] = {
                "smi": smi, "scores": row,
                "on_ipsae": round(on_ip, 4), "off_mean_ipsae": round(off_ip, 4), "d_ipsae": round(on_ip - off_ip, 4),
                "on_aff_prob": round(on_ap, 4), "off_mean_aff_prob": round(off_ap, 4), "d_aff_prob": round(on_ap - off_ap, 4),
            }
            print(f"  {src_t:9s} | on_ipSAE={on_ip:.3f} off={off_ip:.3f} dIpSAE={on_ip-off_ip:+.3f} | on_AffP={on_ap:.3f} off={off_ap:.3f} dAffP={on_ap-off_ap:+.3f}")
        summary["paradigms"][arm_tag] = mat

    out_p = p8_dir / "phase8_selectivity_6x6_v46.json"
    out_p.write_text(json.dumps(summary, indent=2))
    print(f"Saved -> {out_p}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["msa_px", "sel6", "all"], default="all")
    ap.add_argument("--p8-dir", type=Path, required=True)
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--shared-cache", type=Path, required=True)
    ap.add_argument("--msa-dir", type=Path, required=True)
    ap.add_argument("--fix-dirs", type=str, required=True)
    args = ap.parse_args()
    if args.mode in ("msa_px", "all"):
        run_msa_protenix_and_3d(args.p8_dir, args.root, args.shared_cache, args.msa_dir, args.fix_dirs)
    if args.mode in ("sel6", "all"):
        run_6x6_selectivity(args.p8_dir, args.root, args.shared_cache, args.fix_dirs)


if __name__ == "__main__":
    main()

"""Phase 3 Completion + Phase 4 (v4.3) Controlled Scientific Study.

Tests four concrete, publishable scientific hypotheses grounded in Phase 1-3 findings:
  1. **Phase 3 100% Completion (`phase3_finish`):**
     - Finishes remaining Vina-500->Top-60 blind Boltz-2 (`4ZZN` 30 + `9O0Z` 60) + 2-seed blind HF Boltz-2
       on all 12 `vina500_bz60` winners + 4x4 cross-target selectivity for `v4.2 N=108` winners.
  2. **Apo-Protein-Template Boltz-2 Diagnostic (`template_diag`):**
     - Compares single-sequence blind Boltz-2 vs apo-protein-template (`protein.pdb`, HETATM=0, force=false)
       blind Boltz-2 across all 7 crystal ligands (`9O0Z`, `21ER`, `4ZZN`, `BRD4`, `2P15full`, `3ZMEfull`, `5L2M`).
     - Directly tests whether apo protein templating rescues 2026-12-16 buried-tunnel `9O0Z` crystal (`ipSAE 0.104`).
  3. **Phase 4 (`v4.3`) Controlled Breakthroughs (`search_gpu`, N=108 = 9 waves x 12, ZERO Vina!):**
     Uses `v4.3` structural-confidence & PoseBusters gating (`struct_gate=True`) + 3 surgical SMARTS
     (cyclopropanone, non-aromatic cyclic azo/tetrazoline, fulvene) across 6 controlled arms:
       - `2p15full:v43_2stage_union`    -> Head-to-head vs published DBMol (arXiv:2607.19237) on Estrogen Receptor alpha
       - `3zmefull:v43_2stage_union`    -> Head-to-head vs published DBMol (arXiv:2607.19237) on ALDH1A1
       - `9o0z:v43_2stage_tpl`          -> Apo-protein-template rescue on 2026-12-16 TEAD1 buried tunnel
       - `4zzn:v43_blind_clust`         -> Controlled v4.2 -> v4.3 anti-hack ablation (curing fulvene collapse)
       - `4zzn:v43_2stage_union_s2`     -> Independent Seed 2 on 4ZZN (PMO multi-seed variance)
       - `21er:v43_2stage_union_s2`     -> Independent Seed 2 on 2026-12-16 21ER (PMO multi-seed variance)
  4. **Full Neutral 3-Oracle Audit (`eval_boltz`, `eval_protenix`, `eval_gnina`, `finalize`):**
     Evaluates all Phase 4 winners + DBMol's archived top-3 on `2p15full`/`3zmefull` under identical
     2-seed unconstrained blind HF Boltz-2 + unseen Protenix Base v1.0.0 + unseen 2-seed GNINA + PoseBusters 3D.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import statistics
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from rdkit import Chem, DataStructs, rdBase
from rdkit.Chem import AllChem

rdBase.DisableLog("rdApp.*")

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
import chem_v4 as cv4
import optimizers_v4 as opt
import oracles_v4 as orc
import run_phase2_benchmark as p2
import run_phase3_v42 as p3

# Archived DBMol (arXiv:2607.19237) top-3 molecules from local_dbmol_archived_full (by Boltz-2 AffP)
DBMOL_TOP3 = {
    "2p15full": [
        "Cc1ccc(OCC(=O)C(C#N)c2cnn(-c3ccccc3)c2)cc1",
        "CCOCCOc1ccc(C(=O)Nc2cc(C)ccc2OC)c([O-])c1",
        "O=C(Nc1ccccc1)c1nc2ccccc2nc1N1CCCCC1",
    ],
    "3zmefull": [
        "N#Cc1ccc(Sc2ccc(C(=O)NCC3CC3)cc2)cc1[N+](=O)[O-]",
        "CCOc1ccc(NC(=O)c2[nH]c3ccccc3c(=O)c2C)cc1Cl",
        "N#Cc1ccc(-c2nc(C(=O)Nc3ccc(C(N)=O)cc3)c[nH]2)cc1",
    ],
}

# Exact 6 Phase 4 (v4.3) arms: (target, arm_name, is_2stage, auto_tpl, seed_offset)
P4_ARMS = [
    ("2p15full", "v43_2stage_union", True, False, 0),
    ("3zmefull", "v43_2stage_union", True, True,  0),
    ("9o0z",     "v43_2stage_tpl",   True, True,  0),
    ("4zzn",     "v43_blind_clust",  False, False, 0),
    ("4zzn",     "v43_2stage_union_s2", True, False, 777),
    ("21er",     "v43_2stage_union_s2", True, False, 777),
]
P4_CHECKPOINTS = [4, 8]  # N=60 and N=108


def load_assets(fix_dirs: str, targets: list[str]) -> dict[str, dict]:
    os.environ["V4_FIX_DIRS"] = fix_dirs
    roots = [Path(p) for p in fix_dirs.split(":") if p.strip()]
    return {t: orc.load_target_asset(roots[0], t, extra_roots=roots[1:]) for t in targets}


def run_phase3_finish(p3_dir: Path, shared_cache: Path, fix_dirs: str) -> None:
    """Finish Phase 3 Vina-500->Top-60 (4zzn + 9o0z), 12 Vina500 HF evals, and 4x4 Selectivity."""
    t0 = time.monotonic()
    targets = ["brd4", "21er", "4zzn", "9o0z"]
    assets = load_assets(fix_dirs, targets)
    vp = json.loads((p3_dir / "vina_prescreen_top60.json").read_text())
    vp_scored_path = p3_dir / "vina_prescreen_boltz_scored.json"
    vp_sc = json.loads(vp_scored_path.read_text()) if vp_scored_path.exists() else {}

    # 1. Finish remaining Vina-500 -> Top-60 fast blind Boltz-2 (reuses cache!)
    for t in targets:
        if t in vp_sc and len(vp_sc[t]) >= 60:
            print(f"[P3 FINISH {t}] Vina500 already scored ({len(vp_sc[t])})", flush=True)
            continue
        entries = vp.get(t, [])
        pairs = list(dict.fromkeys((t, e["smi"], False) for e in entries))
        print(f"[P3 FINISH {t}] Scoring {len(pairs)} Vina-500->Top-60 ligands (cached ones skipped)...", flush=True)
        bz_res = orc.score_boltz_mixed_batch(
            pairs, assets, shared_cache / "boltz_search_pae_cache",
            p3_dir / "vina_prescreen_bz", f"vp_{t}_fin",
            recycles=1, steps=20, seed=29, write_pae=True, struct_gate=False,
        )
        rows = []
        for e in entries:
            bz = bz_res.get((t, e["smi"], False), {"status": "failed", "fold_score": 0.0})
            tot, mc, prof = orc.compute_total_objective(float(bz.get("fold_score", 0.0)), e["smi"])
            rows.append({
                "smi": e["smi"], "vina_prescreen": e["vina"],
                "fold_score": float(bz.get("fold_score", 0.0)), "total_score": tot, "m_chem": mc, **prof,
            })
        vp_sc[t] = rows
        vp_scored_path.write_text(json.dumps(vp_sc, indent=2))
        best = max(rows, key=lambda r: r["total_score"])
        print(f"  [VINA500->BZ60 {t:4s}] best_tot={best['total_score']:.3f} fs={best['fold_score']:.3f} vina={best['vina_prescreen']:+.2f} QED={best['qed']:.2f} SA={best['ertl_sa']:.2f}", flush=True)

    # 2. 2-seed blind HF Boltz-2 on all 12 Vina500->BZ60 winners + 4x4 selectivity off-targets
    ho_cache = shared_cache / "heldout_blind_hf_cache"
    prog = json.loads((p3_dir / "search_progress_v42.json").read_text())
    # Refresh full 4-target phase3_eval_manifest.json (v4.2 N=60/N=108 + all 4 Vina500->BZ60)
    man_items = []
    vp_pairs = []
    for t in targets:
        for arm in ("v42_2stage_union", "v42_blind_clust"):
            ev = prog[f"{t}:{arm}"]["evaluated"]
            for cw in (4, 8):
                sub = [e for e in ev if e["wave"] <= cw]
                blind_sub = [e for e in sub if not e.get("used_pkt", False)]
                pool = blind_sub if blind_sub else sub
                for rk, ent in enumerate(p2.select_top_k_diverse(pool, k=3, max_tan=0.65), 1):
                    b_n = (cw + 1) * 12
                    man_items.append({"key": f"{t}_{arm}_N{b_n}_top{rk}", "target": t, "arm": f"{arm}_N{b_n}", "budget": b_n, "rank": rk, "smi": ent["smi"]})
        for rk, ent in enumerate(p2.select_top_k_diverse(vp_sc.get(t, []), k=3, max_tan=0.65), 1):
            vp_pairs.append((t, ent["smi"]))
            man_items.append({"key": f"{t}_vina500_bz60_top{rk}", "target": t, "arm": "vina500_bz60_N60", "budget": 60, "rank": rk, "smi": ent["smi"]})
    (p3_dir / "phase3_eval_manifest.json").write_text(json.dumps(man_items, indent=2))

    sel_ligs = []  # (home_target, arm_label, smi)
    for t in targets:
        for arm in ("v42_2stage_union", "v42_blind_clust"):
            if arm == "v42_blind_clust" and t != "brd4":
                continue
            sub = [e for e in prog[f"{t}:{arm}"]["evaluated"] if e["wave"] <= 8 and not e.get("used_pkt", False)]
            top1 = max(sub, key=lambda e: e["total_score"])
            sel_ligs.append((t, f"{arm}_N108", top1["smi"]))

    sel_pairs = [(ot, smi) for ht, _, smi in sel_ligs for ot in targets]
    all_hf_pairs = list(dict.fromkeys(vp_pairs + sel_pairs))
    print(f"[P3 FINISH HF] 2-seed blind HF Boltz-2 on {len(all_hf_pairs)} unique pairs (Vina500 winners + 4x4 selectivity)...", flush=True)
    for sd in (42, 101):
        orc.score_boltz_batch(
            all_hf_pairs, assets, ho_cache, p3_dir / "heldout_bz", f"p3_fin_s{sd}",
            use_pocket_constraint=False, recycles=3, steps=50, seed=sd, write_pae=True,
        )

    # Compute 4x4 selectivity summary
    def _load_hf(t, smi):
        vals = []
        for sd in (42, 101):
            cid = f"{t}_b_{hashlib.sha256(f'blind_r3_s50_sd{sd}:{t}:{smi}'.encode()).hexdigest()[:16]}"
            rp = ho_cache / cid / "result.json"
            if rp.exists():
                d = json.loads(rp.read_text())
                if d.get("status") == "ok":
                    vals.append(d)
        if not vals:
            return {"aff_prob": None, "aff_val": None, "ipsae": None}
        return {
            "aff_prob": round(statistics.mean(v["aff_prob"] for v in vals), 4),
            "aff_val": round(statistics.mean(v["aff_val"] for v in vals), 3),
            "ipsae": round(statistics.mean(v["ipsae"] for v in vals if v.get("ipsae") is not None), 4),
        }

    sel_out = []
    print("\n=== PHASE 3 v4.2 4x4 CROSS-TARGET SELECTIVITY ===", flush=True)
    for ht, albl, smi in sel_ligs:
        scores = {ot: _load_hf(ot, smi) for ot in targets}
        on_ap = scores[ht]["aff_prob"] or 0.0
        off_aps = [scores[ot]["aff_prob"] for ot in targets if ot != ht and scores[ot]["aff_prob"] is not None]
        d_ap = round(on_ap - statistics.mean(off_aps), 4) if off_aps else 0.0
        on_ip = scores[ht]["ipsae"] or 0.0
        off_ips = [scores[ot]["ipsae"] for ot in targets if ot != ht and scores[ot]["ipsae"] is not None]
        d_ip = round(on_ip - statistics.mean(off_ips), 4) if off_ips else 0.0
        rec = {"home_target": ht, "arm": albl, "smi": smi, "dAffP": d_ap, "dIpSAE": d_ip, "matrix": scores}
        sel_out.append(rec)
        print(f"  {ht:4s} {albl:22s} | on_AffP={on_ap:.3f} dAffP={d_ap:+.3f} | on_ipSAE={on_ip:.3f} dIpSAE={d_ip:+.3f} | {smi}", flush=True)
    (p3_dir / "selectivity_4x4_v42.json").write_text(json.dumps(sel_out, indent=2))
    print(f"[P3 FINISH DONE in {time.monotonic()-t0:.0f}s]", flush=True)


def run_template_diag(p4_dir: Path, shared_cache: Path, fix_dirs: str) -> dict:
    """2-seed blind HF Boltz-2 diagnostic: single-seq vs apo-protein-template across 7 crystals."""
    p4_dir.mkdir(exist_ok=True, parents=True)
    targets = ["9o0z", "21er", "4zzn", "brd4", "2p15full", "3zmefull", "5l2m"]
    assets = load_assets(fix_dirs, targets)
    ho_cache = shared_cache / "heldout_blind_hf_cache"
    items_all = []
    for t in targets:
        smi = assets[t]["ref_smi"]
        items_all.append((t, smi, False, False))  # single-seq blind
        items_all.append((t, smi, False, True))   # apo-protein-template blind (HETATM=0, force=false)
    res_by_sd = {}
    for sd in (42, 101):
        res_by_sd[sd] = orc.score_boltz_mixed_batch(
            items_all, assets, ho_cache, p4_dir / "tpl_diag_bz", f"tpl_diag_s{sd}",
            recycles=3, steps=50, seed=sd, write_pae=True,
        )
    summary = {}
    print("\n=== APO-PROTEIN-TEMPLATE vs SINGLE-SEQ CRYSTAL DIAGNOSTIC (2-seed blind HF Boltz-2) ===", flush=True)
    for t in targets:
        smi = assets[t]["ref_smi"]
        row = {}
        for mode_k, use_tpl in (("single_seq", False), ("apo_template", True)):
            oks = [res_by_sd[sd].get((t, smi, False, use_tpl), {}) for sd in (42, 101)]
            oks = [r for r in oks if r.get("status") == "ok"]
            def _m(f):
                vs = [float(r[f]) for r in oks if r.get(f) is not None]
                return round(statistics.mean(vs), 4) if vs else None
            row[mode_k] = {
                "ipsae": _m("ipsae"), "pocket_ipsae": _m("pocket_ipsae"),
                "aff_prob": _m("aff_prob"), "aff_val": _m("aff_val"),
                "in_pkt": _m("in_pocket_atom_frac"),
                "pb_pass": round(sum(1 for r in oks if r.get("geom_pb_pass")) / max(1, len(oks)), 2),
            }
        summary[t] = row
        ss, tp = row["single_seq"], row["apo_template"]
        print(
            f"  {t:9s} | SS: ipSAE={ss['ipsae']} pktIP={ss['pocket_ipsae']} AffP={ss['aff_prob']} AffV={ss['aff_val']} PB={ss['pb_pass']} "
            f"|| TPL: ipSAE={tp['ipsae']} pktIP={tp['pocket_ipsae']} AffP={tp['aff_prob']} AffV={tp['aff_val']} PB={tp['pb_pass']}",
            flush=True,
        )
    (p4_dir / "template_crystal_diagnostic.json").write_text(json.dumps(summary, indent=2))
    return summary


def run_v43_search(p4_dir: Path, shared_cache: Path, zinc_path: Path, fix_dirs: str, n_waves: int = 8) -> None:
    """Run Phase 4 (v4.3) 6-arm controlled study up to N = (n_waves+1)*12 (default N=108, ZERO Vina)."""
    p4_dir.mkdir(exist_ok=True, parents=True)
    diag_p = p4_dir / "template_crystal_diagnostic.json"
    diag = json.loads(diag_p.read_text()) if diag_p.exists() else {}
    # Decide per auto-template target whether apo-template rescued crystal pocket_ipsae (>= +0.10 lift)
    tpl_decision = {}
    for t in ("9o0z", "3zmefull"):
        if t in diag:
            ss_ip = diag[t]["single_seq"].get("pocket_ipsae") or 0.0
            tp_ip = diag[t]["apo_template"].get("pocket_ipsae") or 0.0
            tpl_decision[t] = (tp_ip >= ss_ip + 0.10)
            print(f"  [{t.upper()} TEMPLATE DECISION] single_seq={ss_ip:.3f} vs apo_template={tp_ip:.3f} -> use_template={tpl_decision[t]}", flush=True)
        else:
            tpl_decision[t] = True

    targets = list(dict.fromkeys(t for t, *_ in P4_ARMS))
    assets = load_assets(fix_dirs, targets)
    lib_smis, lib_x2, lib_x3, lib_xp, lib_mchem = p3.load_or_build_zinc_features(
        zinc_path, shared_cache / "zinc10k_feats_v41.npz"
    )
    prog_path = p4_dir / "search_progress_v43.json"
    existing = json.loads(prog_path.read_text()) if prog_path.exists() else {}

    runs = {}
    arm_meta = {}
    for t, arm, is_2s, req_tpl, soff in P4_ARMS:
        use_tpl = bool(req_tpl and tpl_decision.get(t, True))
        arm_meta[(t, arm)] = {"is_2stage": is_2s, "use_tpl": use_tpl, "seed_offset": soff}
        k = f"{t}:{arm}"
        if k in existing:
            st = existing[k]
            st["seen"] = {e["smi"] for e in st.get("evaluated", [])}
            st["seen_blind"] = {e["smi"] for e in st.get("evaluated", []) if not e.get("used_pkt", False)}
            runs[(t, arm)] = st
        else:
            runs[(t, arm)] = {
                "target": t, "arm": arm, "use_template": use_tpl, "seed_offset": soff,
                "evaluated": [], "seen": set(), "seen_blind": set(),
                "pkt_shift_delta": 0.0, "wave_stats": [],
            }

    bz_cache = shared_cache / "boltz_search_pae_cache"
    batch_size = 12

    for wave in range(0, n_waves + 1):
        if all(any(w["wave"] == wave for w in st["wave_stats"]) for st in runs.values()):
            continue
        tw = time.monotonic()
        print(f"\n================ [v4.3] WAVE {wave}/{n_waves} (target N={(wave+1)*batch_size}) ================", flush=True)
        proposals = {}
        bz_items = []
        for (t, arm), st in runs.items():
            if any(w["wave"] == wave for w in st["wave_stats"]):
                continue
            meta = arm_meta[(t, arm)]
            soff = meta["seed_offset"]
            rng = random.Random(400009 * (wave + 1) + soff * 1009 + abs(hash(f"v43:{t}:{arm}")) % 99991)
            use_pkt = bool(meta["is_2stage"] and wave <= 1)
            use_tpl = meta["use_tpl"]

            if wave == 0:
                batch = p3.select_clustered_zinc_init(lib_smis, lib_x2, batch_size=batch_size, n_anchors=4, seed=20261222 + soff)
                loo_r2 = None
            elif meta["is_2stage"] and wave == 2:
                elites = p2.select_top_k_diverse(st["evaluated"], k=3, max_tan=0.65)
                cal_smis = [e["smi"] for e in elites]
                new_batch, loo_r2, _ = opt.propose_gpbo_union_batch(
                    st["evaluated"], lib_smis, lib_x2, lib_x3, lib_xp, lib_mchem,
                    st["seen"], batch_size - len(cal_smis), rng,
                )
                batch = cal_smis + new_batch
            else:
                gp_evals = []
                delta = float(st.get("pkt_shift_delta", 0.0))
                blind_map = {e["smi"]: e for e in st["evaluated"] if not e.get("used_pkt", False)}
                seen_gp = set()
                for e in st["evaluated"]:
                    s = e["smi"]
                    if s in seen_gp:
                        continue
                    seen_gp.add(s)
                    if s in blind_map:
                        gp_evals.append(blind_map[s])
                    else:
                        ec = dict(e)
                        ec["fold_score"] = max(0.0, float(e["fold_score"]) - delta)
                        ec["total_score"] = round(ec["fold_score"] * float(e["m_chem"]), 5)
                        gp_evals.append(ec)
                batch, loo_r2, _ = opt.propose_gpbo_union_batch(
                    gp_evals, lib_smis, lib_x2, lib_x3, lib_xp, lib_mchem,
                    st["seen_blind"] if not use_pkt else st["seen"], batch_size, rng,
                )

            proposals[(t, arm)] = (batch, use_pkt, use_tpl)
            st["_last_loo_r2"] = loo_r2
            for smi in batch:
                bz_items.append((t, smi, use_pkt, use_tpl))

        if not bz_items:
            continue

        bz_res = orc.score_boltz_mixed_batch(
            list(dict.fromkeys(bz_items)), assets, bz_cache, p4_dir / "waves_bz",
            f"v43_w{wave:02d}", recycles=1, steps=20, seed=29, write_pae=True, struct_gate=True,
        )

        for (t, arm), (batch, use_pkt, use_tpl) in proposals.items():
            st = runs[(t, arm)]
            pkt_by_smi = {e["smi"]: e for e in st["evaluated"] if e.get("used_pkt", False)}
            deltas = []
            for smi in batch:
                bz = bz_res.get((t, smi, use_pkt, use_tpl), {"status": "failed", "fold_score": 0.0})
                fs = float(bz.get("fold_score", 0.0))
                tot, mc, prof = orc.compute_total_objective(fs, smi)
                entry = {
                    "wave": wave, "used_pkt": use_pkt, "used_tpl": use_tpl, "smi": smi,
                    "fold_score": fs, "m_chem": mc, "total_score": tot,
                    "iptm": bz.get("iptm", 0.0), "pocket_ipsae": bz.get("pocket_ipsae"),
                    "soft_pocket_ipsae": bz.get("soft_pocket_ipsae"),
                    "aff_prob": bz.get("aff_prob", 0.0), "aff_val": bz.get("aff_val", 9.0),
                    "in_pocket_atom_frac": bz.get("in_pocket_atom_frac", 0.0),
                    "geom_pb_pass": bz.get("geom_pb_pass", False),
                    "qed": prof.get("qed", 0.0), "ertl_sa": prof.get("ertl_sa", 10.0),
                    "rings": prof.get("rings", 0), "atoms": prof.get("atoms", 0),
                }
                st["evaluated"].append(entry)
                st["seen"].add(smi)
                if not use_pkt:
                    st["seen_blind"].add(smi)
                    if smi in pkt_by_smi:
                        deltas.append(float(pkt_by_smi[smi]["fold_score"]) - fs)

            if deltas and arm_meta[(t, arm)]["is_2stage"] and wave == 2:
                st["pkt_shift_delta"] = round(max(0.0, statistics.mean(deltas)), 4)
                print(f"  [CALIBRATION {t}:{arm}] pkt->blind shift = {st['pkt_shift_delta']:+.4f}", flush=True)

            blind_only = [e for e in st["evaluated"] if not e.get("used_pkt", False)]
            rank_pool = blind_only if blind_only else st["evaluated"]
            best = max(rank_pool, key=lambda e: e["total_score"])
            top3_m = statistics.mean(e["total_score"] for e in sorted(rank_pool, key=lambda e: e["total_score"], reverse=True)[:3])
            st["wave_stats"].append({
                "wave": wave, "used_pkt": use_pkt, "used_tpl": use_tpl,
                "n_eval": len(st["evaluated"]), "best_total": round(best["total_score"], 4),
                "top3_mean": round(top3_m, 4), "gp_loo_r2": st["_last_loo_r2"],
                "pkt_shift_delta": st.get("pkt_shift_delta", 0.0),
            })
            print(
                f"  [{t:8s} | {arm:20s} w{wave:02d} {'PKT' if use_pkt else 'BLD'}{'+TPL' if use_tpl else ''}] N={len(st['evaluated']):3d} "
                f"top3={top3_m:.3f} best={best['total_score']:.3f} (pktIP={best.get('pocket_ipsae')} AffP={best.get('aff_prob'):.3f} "
                f"AffV={best.get('aff_val'):+.2f} QED={best['qed']:.2f} SA={best['ertl_sa']:.2f} 3D={best.get('geom_pb_pass')}) LOO={st['_last_loo_r2']}",
                flush=True,
            )

        out_save = {f"{t}:{a}": {k: v for k, v in st.items() if k not in ("seen", "seen_blind")} for (t, a), st in runs.items()}
        tmp = prog_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(out_save, indent=2))
        tmp.replace(prog_path)
        print(f"  [v4.3 WAVE {wave:02d} DONE in {time.monotonic()-tw:.0f}s]", flush=True)


def build_p4_eval_items(p4_dir: Path, assets: dict[str, dict]) -> list[dict]:
    prog = json.loads((p4_dir / "search_progress_v43.json").read_text())
    items = []
    targets = list(dict.fromkeys(t for t, *_ in P4_ARMS))
    for t in targets:
        items.append({"key": f"crystal_{t}", "target": t, "arm": "crystal", "budget": 0, "rank": 0, "smi": assets[t]["ref_smi"], "use_tpl": False})
        if t in ("9o0z", "3zmefull"):
            items.append({"key": f"crystal_{t}_tpl", "target": t, "arm": "crystal_tpl", "budget": 0, "rank": 0, "smi": assets[t]["ref_smi"], "use_tpl": True})
        if t in DBMOL_TOP3:
            for rk, smi in enumerate(DBMOL_TOP3[t], 1):
                items.append({"key": f"{t}_dbmol_top{rk}", "target": t, "arm": "dbmol_arxiv2607", "budget": 2048, "rank": rk, "smi": smi, "use_tpl": False})
                if t == "3zmefull":
                    items.append({"key": f"{t}_dbmol_tpl_top{rk}", "target": t, "arm": "dbmol_arxiv2607_tpl", "budget": 2048, "rank": rk, "smi": smi, "use_tpl": True})
    for t, arm, *_ in P4_ARMS:
        k = f"{t}:{arm}"
        if k not in prog:
            continue
        ev = prog[k]["evaluated"]
        use_tpl = bool(prog[k].get("use_template", False))
        for cw in P4_CHECKPOINTS:
            sub = [e for e in ev if e["wave"] <= cw]
            if not sub or max(e["wave"] for e in sub) < cw:
                continue
            blind_sub = [e for e in sub if not e.get("used_pkt", False)]
            pool = blind_sub if blind_sub else sub
            topk = p2.select_top_k_diverse(pool, k=3, max_tan=0.65)
            b_n = (cw + 1) * 12
            for rk, ent in enumerate(topk, 1):
                items.append({"key": f"{t}_{arm}_N{b_n}_top{rk}", "target": t, "arm": f"{arm}_N{b_n}", "budget": b_n, "rank": rk, "smi": ent["smi"], "use_tpl": use_tpl})
                if use_tpl:
                    # Also evaluate single-seq unconstrained blind for strict honesty!
                    items.append({"key": f"{t}_{arm}_N{b_n}_ss_top{rk}", "target": t, "arm": f"{arm}_N{b_n}_ss_eval", "budget": b_n, "rank": rk, "smi": ent["smi"], "use_tpl": False})
    return items


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["phase3_finish", "template_diag", "search_gpu", "eval_boltz", "eval_protenix", "eval_gnina", "finalize"], required=True)
    ap.add_argument("--p3-dir", type=Path, required=True)
    ap.add_argument("--p4-dir", type=Path, required=True)
    ap.add_argument("--shared-cache", type=Path, required=True)
    ap.add_argument("--zinc", type=Path, required=True)
    ap.add_argument("--fix-dirs", type=str, required=True)
    ap.add_argument("--n-waves", type=int, default=8)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    if args.mode == "phase3_finish":
        run_phase3_finish(args.p3_dir, args.shared_cache, args.fix_dirs)
        return
    if args.mode == "template_diag":
        run_template_diag(args.p4_dir, args.shared_cache, args.fix_dirs)
        return
    if args.mode == "search_gpu":
        run_v43_search(args.p4_dir, args.shared_cache, args.zinc, args.fix_dirs, n_waves=args.n_waves)
        return

    targets = list(dict.fromkeys(t for t, *_ in P4_ARMS))
    assets = load_assets(args.fix_dirs, targets)
    items = build_p4_eval_items(args.p4_dir, assets)
    ho_bz = args.shared_cache / "heldout_blind_hf_cache"
    ho_px = args.shared_cache / "heldout_protenix_base_cache"
    ho_gn = args.shared_cache / "heldout_gnina_2s_cache"

    if args.mode == "eval_boltz":
        bz_items = list(dict.fromkeys((it["target"], it["smi"], False, it["use_tpl"]) for it in items))
        print(f"[P4 EVAL BOLTZ] 2-seed blind HF Boltz-2 on {len(bz_items)} unique items...", flush=True)
        for sd in (42, 101):
            orc.score_boltz_mixed_batch(
                bz_items, assets, ho_bz, args.p4_dir / "heldout_bz", f"p4_hf_s{sd}",
                recycles=3, steps=50, seed=sd, write_pae=True,
            )
    elif args.mode == "eval_protenix":
        # Run unseen Protenix Base v1.0.0 on BOTH Phase 3 + Phase 4 items!
        p3_assets = load_assets(args.fix_dirs, ["brd4", "4zzn", "21er", "9o0z"])
        all_assets = {**p3_assets, **assets}
        px_items = []
        p3_keys = set()
        p3_man = args.p3_dir / "phase3_eval_manifest.json"
        if p3_man.exists():
            for it in json.loads(p3_man.read_text()):
                px_items.append((it["key"], it["target"], it["smi"]))
                p3_keys.add(it["key"])
            for t in ("brd4", "4zzn", "21er", "9o0z"):
                px_items.append((f"crystal_{t}", t, all_assets[t]["ref_smi"]))
                p3_keys.add(f"crystal_{t}")
        for it in items:
            if not it["key"].endswith("_tpl") and "_ss_top" not in it["key"]:
                px_items.append((it["key"], it["target"], it["smi"]))
        px_map = orc.score_protenix_batch(
            px_items, all_assets, args.p4_dir / "heldout_px_all",
            model_name="protenix_base_default_v1.0.0", cycles=4, steps=25, seed=17, cache_dir=ho_px,
        )
        (args.p3_dir / "eval_protenix_v42.json").write_text(json.dumps({k: v for k, v in px_map.items() if k in p3_keys}, indent=2))
        (args.p4_dir / "eval_protenix_v43.json").write_text(json.dumps(px_map, indent=2))
        print(f"[P3+P4 EVAL PROTENIX] DONE {len(px_map)} items", flush=True)
    elif args.mode == "eval_gnina":
        uniq_items = [it for it in items if not it["key"].endswith("_tpl") and "_ss_top" not in it["key"]]
        tasks = [(it["key"], it["target"], it["smi"], assets[it["target"]]["pdb"], assets[it["target"]]["sdf"], str(ho_gn), str(orc.GNINA_BIN)) for it in uniq_items]
        out = {}
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            for key, res in ex.map(p2._dock_one_gnina_2seed, tasks):
                out[key] = res
        (args.p4_dir / "eval_gnina_v43.json").write_text(json.dumps(out, indent=2))
        print(f"[P4 EVAL GNINA] DONE {len(out)} complexes", flush=True)
    elif args.mode == "finalize":
        px_map = json.loads((args.p4_dir / "eval_protenix_v43.json").read_text()) if (args.p4_dir / "eval_protenix_v43.json").exists() else {}
        gn_map = json.loads((args.p4_dir / "eval_gnina_v43.json").read_text()) if (args.p4_dir / "eval_gnina_v43.json").exists() else {}
        def _load_bz(t, smi, sd, use_tpl):
            tp = "tpl_" if use_tpl else ""
            cid = f"{t}_{'t' if use_tpl else ''}b_{hashlib.sha256(f'{tp}blind_r3_s50_sd{sd}:{t}:{smi}'.encode()).hexdigest()[:16]}"
            rp = ho_bz / cid / "result.json"
            return json.loads(rp.read_text()) if rp.exists() else {}
        rows = []
        for it in items:
            t, smi, ut = it["target"], it["smi"], it["use_tpl"]
            oks = [r for r in (_load_bz(t, smi, 42, ut), _load_bz(t, smi, 101, ut)) if r.get("status") == "ok"]
            prof = cv4.medchem_profile(smi)
            m = Chem.MolFromSmiles(smi)
            fp = AllChem.GetMorganFingerprintAsBitVect(m, 2, nBits=2048) if m is not None else None
            tan_c = round(float(DataStructs.TanimotoSimilarity(fp, assets[t]["ref_fp"])), 4) if fp is not None else 0.0
            def _m(f):
                vs = [float(r[f]) for r in oks if r.get(f) is not None]
                return round(statistics.mean(vs), 4) if vs else None
            base_k = it["key"].replace("_ss_top", "_top").replace("_tpl_top", "_top")
            if base_k.endswith("_tpl"):
                base_k = base_k[:-4]
            rows.append({
                **it, **prof, "tan_to_crystal": tan_c,
                "blind_ipsae": _m("ipsae"), "blind_pkt_ipsae": _m("pocket_ipsae"),
                "blind_aff_prob": _m("aff_prob"), "blind_aff_val": _m("aff_val"),
                "blind_in_pkt_frac": _m("in_pocket_atom_frac"),
                "blind_pb_pass_rate": round(sum(1 for r in oks if r.get("geom_pb_pass")) / max(1, len(oks)), 2) if oks else None,
                **px_map.get(base_k, {}), **gn_map.get(base_k, {}),
            })
        out_p = args.p4_dir / "phase4_v43_dbmol_template_final.json"
        out_p.write_text(json.dumps({"targets": targets, "evaluations": rows}, indent=2))
        for t in targets:
            print(f"\n--- PHASE 4 v4.3 SUMMARY: {t.upper()} ---")
            for arm in list(dict.fromkeys(r["arm"] for r in rows if r["target"] == t)):
                sub = [r for r in rows if r["target"] == t and r["arm"] == arm]
                def av(f):
                    vs = [r[f] for r in sub if r.get(f) is not None]
                    return statistics.mean(vs) if vs else float("nan")
                print(f"  {arm:28s} | ipSAE={av('blind_ipsae'):5.3f} AffP={av('blind_aff_prob'):5.3f} AffV={av('blind_aff_val'):+5.2f} inPkt={av('blind_in_pkt_frac'):4.2f} | pxC={av('px_contact_prob'):5.3f} | Vina={av('vina_2s_mean'):+6.2f} CNN={av('cnn_score_2s'):5.3f} | QED={av('qed'):4.2f} SA={av('ertl_sa'):4.2f} PB={av('blind_pb_pass_rate'):4.2f}")
        print(f"\nSaved -> {out_p}", flush=True)


if __name__ == "__main__":
    main()

"""Phase 6 (v4.5): Head-to-Head on Two New 2026-12-16 Post-Cutoff PDBs (9THT NUDT5 & 36EN KRas) + 4-Target Vina-500 Completion.

Scientific goals:
  1. **Broaden 2026-12-16 Post-Cutoff Generalization to 4 Distinct Protein Families:**
     Adds `9THT` (NUDT5 ADP-sugar pyrophosphatase, 1.60 A, 195 aa, zero cofactors) and `36EN`
     (GTPase KRas Switch-II allosteric oncology pocket, 1.43 A, 170 aa) — both verified 0/10,000
     ZINC compounds >= 0.40 Tanimoto — head-to-head against published `MolPAL-GP` (Graff 2021),
     published `Graph GA` (Jensen 2019), and classical pharma `Vina-500 -> Top-60 Boltz-2` at exact
     budget parity (`N = 60` and `N = 108`, ZERO Vina in search!).
  2. **Pareto-Tuned True-ipSAE Gate (`ipsae_ramp = 0.50`) + GIL-Free ProcessPool GP-BO (>90% GPU):**
     Retains `v4.4`'s zero-drift true-`pocket_ipsae` gating while letting `AffP/AffV` reach full
     weight at `pocket_ipsae >= 0.50`, and moves GP-BO proposals onto a 4-process pool to maximize
     HPC GPU duty cycle.
  3. **Complete Classical Pharma `Vina-500 -> Top-60` Across All 8 Targets:**
     Scores the pre-docked CPU `vina_prescreen_top60.json` for `2p15full`, `3zmefull`, `9tht`, and
     `36en` (0 GPU time spent on Vina!), then audits all winners with 2-seed blind HF Boltz-2,
     unseen `Protenix Base v1.0.0`, and CPU `-q hpc` unseen 2-seed GNINA.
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
import run_phase4_v43 as p4

P6_TARGETS = ["9tht", "36en"]
P6_ARMS = ["molpal_gp", "graph_ga", "v45_2stage_union"]
P6_CHECKPOINTS = [4, 8]  # N=60 and N=108
VINA_TARGETS = ["2p15full", "3zmefull", "9tht", "36en"]

# Worker-process shared read-only ZINC library (forked cleanly on Linux HPC, zero pickling overhead!)
_G_LIB = None


def _propose_worker(task: tuple) -> tuple:
    t, arm, wave, is_2stage, use_tpl, evals, seen, seen_blind, delta = task
    lib_smis, lib_x2, lib_x3, lib_xp, lib_mchem = _G_LIB
    batch_size = 12
    rng = random.Random(600011 * (wave + 1) + abs(hash(f"v45:{t}:{arm}")) % 99991)
    use_pkt = bool(is_2stage and wave <= 1)

    if wave == 0:
        batch = p3.select_clustered_zinc_init(lib_smis, lib_x2, batch_size=batch_size, n_anchors=4, seed=20261222)
        return (t, arm), batch, use_pkt, use_tpl, None

    if arm == "molpal_gp":
        batch, loo_r2 = opt.propose_molpal_batch(evals, lib_smis, lib_x2, lib_x3, lib_xp, lib_mchem, seen, batch_size, rng)
        return (t, arm), batch, False, use_tpl, loo_r2

    if arm == "graph_ga":
        batch = opt.propose_graph_ga_batch(evals, seen, batch_size, rng)
        return (t, arm), batch, False, use_tpl, None

    # v45_2stage_union
    if is_2stage and wave == 2:
        elites = p2.select_top_k_diverse(evals, k=3, max_tan=0.65)
        cal_smis = [e["smi"] for e in elites]
        new_batch, loo_r2, _ = opt.propose_gpbo_union_batch(
            evals, lib_smis, lib_x2, lib_x3, lib_xp, lib_mchem,
            seen, batch_size - len(cal_smis), rng,
        )
        return (t, arm), cal_smis + new_batch, False, use_tpl, loo_r2

    gp_evals = []
    blind_map = {e["smi"]: e for e in evals if not e.get("used_pkt", False)}
    seen_gp = set()
    for e in evals:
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
        seen_blind if not use_pkt else seen, batch_size, rng,
    )
    return (t, arm), batch, use_pkt, use_tpl, loo_r2


def run_crystal_diag(p6_dir: Path, shared_cache: Path, fix_dirs: str) -> dict:
    """2-seed blind HF Boltz-2 diagnostic (single-seq vs apo_template.cif) on 9THT & 36EN crystals."""
    p6_dir.mkdir(exist_ok=True, parents=True)
    diag_p = p6_dir / "crystal_template_diag_p6.json"
    if diag_p.exists():
        return json.loads(diag_p.read_text())
    assets = p4.load_assets(fix_dirs, P6_TARGETS)
    ho_bz = shared_cache / "heldout_blind_hf_cache"
    items_all = [(t, assets[t]["ref_smi"], False, ut) for t in P6_TARGETS for ut in (False, True)]
    res_sd = {}
    for sd in (42, 101):
        res_sd[sd] = orc.score_boltz_mixed_batch(
            items_all, assets, ho_bz, p6_dir / "diag_bz", f"p6_diag_s{sd}",
            recycles=3, steps=50, seed=sd, write_pae=True,
        )
    summary = {}
    print("\n=== PHASE 6 CRYSTAL DIAGNOSTIC (9THT NUDT5 & 36EN KRAS) ===", flush=True)
    for t in P6_TARGETS:
        smi = assets[t]["ref_smi"]
        row = {}
        for mk, ut in (("single_seq", False), ("apo_template", True)):
            oks = [res_sd[sd].get((t, smi, False, ut), {}) for sd in (42, 101)]
            oks = [r for r in oks if r.get("status") == "ok"]
            def _m(f):
                vs = [float(r[f]) for r in oks if r.get(f) is not None]
                return round(statistics.mean(vs), 4) if vs else None
            row[mk] = {
                "ipsae": _m("ipsae"), "pocket_ipsae": _m("pocket_ipsae"),
                "aff_prob": _m("aff_prob"), "aff_val": _m("aff_val"),
                "in_pkt": _m("in_pocket_atom_frac"),
                "pb_pass": round(sum(1 for r in oks if r.get("geom_pb_pass")) / max(1, len(oks)), 2),
            }
        ss_ip = row["single_seq"]["pocket_ipsae"] or 0.0
        tp_ip = row["apo_template"]["pocket_ipsae"] or 0.0
        row["use_template"] = bool(ss_ip < 0.45 and tp_ip >= ss_ip + 0.10)
        summary[t] = row
        ss, tp = row["single_seq"], row["apo_template"]
        print(
            f"  {t:6s} | SS: ipSAE={ss['ipsae']} AffP={ss['aff_prob']} AffV={ss['aff_val']} PB={ss['pb_pass']} "
            f"|| TPL: ipSAE={tp['ipsae']} AffP={tp['aff_prob']} AffV={tp['aff_val']} PB={tp['pb_pass']} "
            f"-> use_tpl={row['use_template']}",
            flush=True,
        )
    diag_p.write_text(json.dumps(summary, indent=2))
    return summary


def run_v45_search(p6_dir: Path, shared_cache: Path, zinc_path: Path, fix_dirs: str, n_waves: int = 8) -> None:
    """Run Phase 6 (v4.5) 6-arm head-to-head on 9THT & 36EN (MolPAL-GP vs Graph GA vs v4.5, N=108, ZERO Vina)."""
    global _G_LIB
    p6_dir.mkdir(exist_ok=True, parents=True)
    diag = run_crystal_diag(p6_dir, shared_cache, fix_dirs)
    assets = p4.load_assets(fix_dirs, P6_TARGETS)
    _G_LIB = p3.load_or_build_zinc_features(zinc_path, shared_cache / "zinc10k_feats_v41.npz")

    prog_path = p6_dir / "search_progress_v45.json"
    existing = json.loads(prog_path.read_text()) if prog_path.exists() else {}
    runs = {}
    for t in P6_TARGETS:
        ut = bool(diag.get(t, {}).get("use_template", False))
        for arm in P6_ARMS:
            k = f"{t}:{arm}"
            if k in existing:
                st = existing[k]
                st["seen"] = {e["smi"] for e in st.get("evaluated", [])}
                st["seen_blind"] = {e["smi"] for e in st.get("evaluated", []) if not e.get("used_pkt", False)}
                runs[(t, arm)] = st
            else:
                runs[(t, arm)] = {
                    "target": t, "arm": arm, "use_template": ut,
                    "evaluated": [], "seen": set(), "seen_blind": set(),
                    "pkt_shift_delta": 0.0, "wave_stats": [],
                }

    bz_cache = shared_cache / "boltz_search_pae_cache"
    batch_size = 12

    for wave in range(0, n_waves + 1):
        if all(any(w["wave"] == wave for w in st["wave_stats"]) for st in runs.values()):
            continue
        tw = time.monotonic()
        print(f"\n================ [v4.5] WAVE {wave}/{n_waves} (target N={(wave+1)*batch_size}) ================", flush=True)
        tasks = []
        for (t, arm), st in runs.items():
            if any(w["wave"] == wave for w in st["wave_stats"]):
                continue
            tasks.append((
                t, arm, wave, (arm == "v45_2stage_union"), bool(st["use_template"]),
                st["evaluated"], st["seen"], st["seen_blind"], float(st.get("pkt_shift_delta", 0.0)),
            ))

        t_prop = time.monotonic()
        proposals = {}
        bz_items = []
        with ProcessPoolExecutor(max_workers=min(4, max(1, len(tasks)))) as ex:
            for (t, arm), batch, use_pkt, use_tpl, loo_r2 in ex.map(_propose_worker, tasks):
                proposals[(t, arm)] = (batch, use_pkt, use_tpl)
                runs[(t, arm)]["_last_loo_r2"] = loo_r2
                for smi in batch:
                    bz_items.append((t, smi, use_pkt, use_tpl))
        print(f"  [PROPOSE 4-PROC] {len(proposals)} arms in {time.monotonic()-t_prop:.1f}s", flush=True)

        if not bz_items:
            continue

        bz_res = orc.score_boltz_mixed_batch(
            list(dict.fromkeys(bz_items)), assets, bz_cache, p6_dir / "waves_bz",
            f"v45_w{wave:02d}", recycles=1, steps=20, seed=29, write_pae=True,
            struct_gate=True, strict_ipsae_gate=True, ipsae_ramp=0.50,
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

            if deltas and arm == "v45_2stage_union" and wave == 2:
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
                f"  [{t:4s} | {arm:17s} w{wave:02d} {'PKT' if use_pkt else 'BLD'}{'+TPL' if use_tpl else ''}] N={len(st['evaluated']):3d} "
                f"top3={top3_m:.3f} best={best['total_score']:.3f} (pktIP={best.get('pocket_ipsae')} AffP={best.get('aff_prob'):.3f} "
                f"AffV={best.get('aff_val'):+.2f} QED={best['qed']:.2f} SA={best['ertl_sa']:.2f} 3D={best.get('geom_pb_pass')}) LOO={st['_last_loo_r2']}",
                flush=True,
            )

        out_save = {f"{t}:{a}": {k: v for k, v in st.items() if k not in ("seen", "seen_blind")} for (t, a), st in runs.items()}
        tmp = prog_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(out_save, indent=2))
        tmp.replace(prog_path)
        print(f"  [v4.5 WAVE {wave:02d} DONE in {time.monotonic()-tw:.0f}s]", flush=True)


def run_score_vina500_gpu(p6_dir: Path, prep_dir: Path, shared_cache: Path, fix_dirs: str) -> None:
    """Score pre-docked CPU Vina-500->Top-60 (2p15full, 3zmefull, 9tht, 36en) with fast blind Boltz-2."""
    p6_dir.mkdir(exist_ok=True, parents=True)
    diag = json.loads((p6_dir / "crystal_template_diag_p6.json").read_text()) if (p6_dir / "crystal_template_diag_p6.json").exists() else {}
    assets = p4.load_assets(fix_dirs, VINA_TARGETS)
    vp = json.loads((prep_dir / "vina_prescreen_top60.json").read_text())
    vp_sc_path = p6_dir / "vina_prescreen_boltz_scored_p6.json"
    vp_sc = json.loads(vp_sc_path.read_text()) if vp_sc_path.exists() else {}

    for t in VINA_TARGETS:
        if t in vp_sc and len(vp_sc[t]) >= 60:
            print(f"[VINA500-GPU {t}] already scored ({len(vp_sc[t])})", flush=True)
            continue
        use_tpl = (t == "3zmefull") or bool(diag.get(t, {}).get("use_template", False))
        entries = vp.get(t, [])
        pairs = list(dict.fromkeys((t, e["smi"], False, use_tpl) for e in entries))
        print(f"[VINA500-GPU {t}] Scoring {len(pairs)} pre-screened ligands (tpl={use_tpl})...", flush=True)
        bz_res = orc.score_boltz_mixed_batch(
            pairs, assets, shared_cache / "boltz_search_pae_cache",
            p6_dir / "vina_prescreen_bz", f"vp6_{t}", recycles=1, steps=20, seed=29,
            write_pae=True, struct_gate=True, strict_ipsae_gate=True, ipsae_ramp=0.50,
        )
        rows = []
        for e in entries:
            bz = bz_res.get((t, e["smi"], False, use_tpl), {"status": "failed", "fold_score": 0.0})
            tot, mc, prof = orc.compute_total_objective(float(bz.get("fold_score", 0.0)), e["smi"])
            rows.append({
                "smi": e["smi"], "vina_prescreen": e["vina"], "used_tpl": use_tpl,
                "fold_score": float(bz.get("fold_score", 0.0)), "total_score": tot, "m_chem": mc, **prof,
            })
        vp_sc[t] = rows
        vp_sc_path.write_text(json.dumps(vp_sc, indent=2))
        best = max(rows, key=lambda r: r["total_score"])
        print(f"  [VINA500->BZ60 {t:8s}] best_tot={best['total_score']:.3f} fs={best['fold_score']:.3f} vina={best['vina_prescreen']:+.2f} QED={best['qed']:.2f} SA={best['ertl_sa']:.2f}", flush=True)


def build_p6_eval_items(p6_dir: Path, assets: dict[str, dict]) -> list[dict]:
    prog = json.loads((p6_dir / "search_progress_v45.json").read_text()) if (p6_dir / "search_progress_v45.json").exists() else {}
    vp_sc = json.loads((p6_dir / "vina_prescreen_boltz_scored_p6.json").read_text()) if (p6_dir / "vina_prescreen_boltz_scored_p6.json").exists() else {}
    diag = json.loads((p6_dir / "crystal_template_diag_p6.json").read_text()) if (p6_dir / "crystal_template_diag_p6.json").exists() else {}
    items = []
    for t in VINA_TARGETS:
        ut = (t == "3zmefull") or bool(diag.get(t, {}).get("use_template", False))
        items.append({"key": f"crystal_{t}", "target": t, "arm": "crystal", "budget": 0, "rank": 0, "smi": assets[t]["ref_smi"], "use_tpl": ut})
        if t in vp_sc:
            for rk, ent in enumerate(p2.select_top_k_diverse(vp_sc[t], k=3, max_tan=0.65), 1):
                items.append({"key": f"{t}_vina500_bz60_top{rk}", "target": t, "arm": "vina500_bz60_N60", "budget": 60, "rank": rk, "smi": ent["smi"], "use_tpl": bool(ent.get("used_tpl", ut))})
        if t in P6_TARGETS:
            for arm in P6_ARMS:
                k = f"{t}:{arm}"
                if k not in prog:
                    continue
                ev = prog[k]["evaluated"]
                arm_ut = bool(prog[k].get("use_template", ut))
                for cw in P6_CHECKPOINTS:
                    sub = [e for e in ev if e["wave"] <= cw]
                    if not sub or max(e["wave"] for e in sub) < cw:
                        continue
                    blind_sub = [e for e in sub if not e.get("used_pkt", False)]
                    pool = blind_sub if blind_sub else sub
                    b_n = (cw + 1) * 12
                    for rk, ent in enumerate(p2.select_top_k_diverse(pool, k=3, max_tan=0.65), 1):
                        items.append({"key": f"{t}_{arm}_N{b_n}_top{rk}", "target": t, "arm": f"{arm}_N{b_n}", "budget": b_n, "rank": rk, "smi": ent["smi"], "use_tpl": arm_ut})
    return items


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["search_gpu", "vina_gpu", "eval_gpu", "eval_gnina", "finalize"], required=True)
    ap.add_argument("--p6-dir", type=Path, required=True)
    ap.add_argument("--prep-dir", type=Path, required=True)
    ap.add_argument("--shared-cache", type=Path, required=True)
    ap.add_argument("--zinc", type=Path, required=True)
    ap.add_argument("--fix-dirs", type=str, required=True)
    ap.add_argument("--n-waves", type=int, default=8)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    if args.mode == "search_gpu":
        run_v45_search(args.p6_dir, args.shared_cache, args.zinc, args.fix_dirs, n_waves=args.n_waves)
        return
    if args.mode == "vina_gpu":
        run_score_vina500_gpu(args.p6_dir, args.prep_dir, args.shared_cache, args.fix_dirs)
        return

    assets = p4.load_assets(args.fix_dirs, VINA_TARGETS)
    items = build_p6_eval_items(args.p6_dir, assets)
    ho_bz = args.shared_cache / "heldout_blind_hf_cache"
    ho_px = args.shared_cache / "heldout_protenix_base_cache"
    ho_gn = args.shared_cache / "heldout_gnina_2s_cache"

    if args.mode == "eval_gpu":
        bz_items = list(dict.fromkeys((it["target"], it["smi"], False, it["use_tpl"]) for it in items))
        print(f"[P6 EVAL BOLTZ] 2-seed blind HF Boltz-2 on {len(bz_items)} unique items...", flush=True)
        for sd in (42, 101):
            orc.score_boltz_mixed_batch(
                bz_items, assets, ho_bz, args.p6_dir / "heldout_bz", f"p6_hf_s{sd}",
                recycles=3, steps=50, seed=sd, write_pae=True,
            )
        uniq_px = [(it["key"], it["target"], it["smi"]) for it in items]
        all_px = {}
        for ci in range(0, len(uniq_px), 24):
            res = orc.score_protenix_batch(
                uniq_px[ci:ci + 24], assets, args.p6_dir / f"heldout_px_c{ci}",
                model_name="protenix_base_default_v1.0.0", cycles=4, steps=25, seed=17, cache_dir=ho_px,
            )
            all_px.update(res)
            (args.p6_dir / "eval_protenix_v45.json").write_text(json.dumps(all_px, indent=2))
        print(f"[P6 EVAL GPU] DONE {len(bz_items)} Boltz + {len(all_px)} Protenix", flush=True)
    elif args.mode == "eval_gnina":
        tasks = [(it["key"], it["target"], it["smi"], assets[it["target"]]["pdb"], assets[it["target"]]["sdf"], str(ho_gn), str(orc.GNINA_BIN)) for it in items]
        out = {}
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            for key, res in ex.map(p2._dock_one_gnina_2seed, tasks):
                out[key] = res
        (args.p6_dir / "eval_gnina_v45.json").write_text(json.dumps(out, indent=2))
        print(f"[P6 EVAL GNINA] DONE {len(out)} complexes", flush=True)
    elif args.mode == "finalize":
        px_map = json.loads((args.p6_dir / "eval_protenix_v45.json").read_text()) if (args.p6_dir / "eval_protenix_v45.json").exists() else {}
        gn_map = json.loads((args.p6_dir / "eval_gnina_v45.json").read_text()) if (args.p6_dir / "eval_gnina_v45.json").exists() else {}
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
            rows.append({
                **it, **prof, "tan_to_crystal": tan_c,
                "blind_ipsae": _m("ipsae"), "blind_pkt_ipsae": _m("pocket_ipsae"),
                "blind_aff_prob": _m("aff_prob"), "blind_aff_val": _m("aff_val"),
                "blind_in_pkt_frac": _m("in_pocket_atom_frac"),
                "blind_pb_pass_rate": round(sum(1 for r in oks if r.get("geom_pb_pass")) / max(1, len(oks)), 2) if oks else None,
                **px_map.get(it["key"], {}), **gn_map.get(it["key"], {}),
            })
        out_p = args.p6_dir / "phase6_v45_postcutoff_final.json"
        out_p.write_text(json.dumps({"targets": VINA_TARGETS, "evaluations": rows}, indent=2))
        for t in VINA_TARGETS:
            print(f"\n--- PHASE 6 v4.5 SUMMARY: {t.upper()} ---")
            for arm in list(dict.fromkeys(r["arm"] for r in rows if r["target"] == t)):
                sub = [r for r in rows if r["target"] == t and r["arm"] == arm]
                def av(f):
                    vs = [r[f] for r in sub if r.get(f) is not None]
                    return statistics.mean(vs) if vs else float("nan")
                print(f"  {arm:22s} | ipSAE={av('blind_ipsae'):5.3f} AffP={av('blind_aff_prob'):5.3f} AffV={av('blind_aff_val'):+5.2f} inPkt={av('blind_in_pkt_frac'):4.2f} | pxC={av('px_contact_prob'):5.3f} | Vina={av('vina_2s_mean'):+6.2f} CNN={av('cnn_score_2s'):5.3f} | QED={av('qed'):4.2f} SA={av('ertl_sa'):4.2f} PB={av('blind_pb_pass_rate'):4.2f}")
        print(f"\nSaved -> {out_p}", flush=True)


if __name__ == "__main__":
    main()

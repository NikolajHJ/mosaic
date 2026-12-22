"""Phase 7 (v4.6): Winner's-Curse 2-Seed Elite Confirmation, BRICS-Augmented Consensus, & Pure BRICS-GPBO Baseline.

Scientific goals:
  1. **Eliminate Single-Seed Diffusion Winner's Curse at 0% Extra Oracle Budget (N = 96 + 12 = 108):**
     Phase 5 revealed that `v44_consensus_bz_pxt` on `2P15full` suffered a single-seed Boltz-2 spike
     (`sd=29 AffP 0.633 -> 2-seed HF 0.259`) that stole Rank #1 from solid thienopyridinones.
     In `v4.6`, Waves 0..7 perform 96 search evaluations (`sd=29`) and Wave 8 re-evaluates the
     top-12 blind elites on an independent seed (`sd=73`, plus `Protenix-Tiny sd=42` for consensus),
     selecting final Top-3 winners strictly by 2-seed mean. Evaluating BOTH `N96_1s` (pre-confirmation)
     and `N108_2s` (post-confirmation) measures winner's-curse reduction causally on identical runs.
  2. **Synthesizable-by-Construction Published Paradigm (`BRICS-GPBO`, SynFlowNet/SynFormer/f-RAG):**
     Compares pure RDKit BRICS reaction-bond fragment assembly (`propose_brics_gpbo_batch`, ZERO
     arbitrary atom mutations) head-to-head against our BRICS-augmented `v46_cons_2s` (`GPBO-Union`
     + `BRICS` + `Boltz-2 x Protenix-Tiny` consensus) across `2P15full`, `3ZMEfull` (direct DBMol
     `arXiv:2607.19237` targets), and `36EN` (`2026-12-16` post-cutoff KRas Switch-II oncology pocket).
"""
from __future__ import annotations

import argparse
import hashlib
import json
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

P7_TARGETS = ["2p15full", "3zmefull", "36en"]
P7_ARMS = [
    ("v46_cons_2s", True, True),    # (arm_name, use_pxt_consensus, is_hybrid_union_brics)
    ("brics_gpbo", False, False),   # pure reaction-constrained BRICS-GPBO (zero atom mutations!)
]

_G_LIB = None


def _select_confirm_candidates(evals: list[dict], k: int = 12) -> list[str]:
    """Select top-k blind elites for Wave-8 second-seed confirmation (8 diverse + 4 top-ranked)."""
    blind = [e for e in evals if not e.get("used_pkt", False)]
    pool = blind if blind else evals
    div = p2.select_top_k_diverse(pool, k=min(8, k), max_tan=0.72)
    chosen = [e["smi"] for e in div]
    chosen_set = set(chosen)
    for e in sorted(pool, key=lambda x: x["total_score"], reverse=True):
        if len(chosen) >= k:
            break
        if e["smi"] not in chosen_set:
            chosen.append(e["smi"])
            chosen_set.add(e["smi"])
    return chosen


def _propose_worker(task: tuple) -> tuple:
    t, arm, use_pxt, is_hybrid, wave, use_tpl, need_pkt_w1, evals, seen, seen_blind, delta = task
    lib_smis, lib_x2, lib_x3, lib_xp, lib_mchem = _G_LIB
    batch_size = 12
    rng = random.Random(700001 * (wave + 1) + abs(hash(f"v46:{t}:{arm}")) % 99991)
    # Adaptive blind-first entry: Wave 0 ALWAYS runs blind (zero crystal leakage!).
    # Only if Wave 0 blind ligands miss the pocket (`need_pkt_w1=True`) do we run a 1-wave PKT warm-start.
    use_pkt = bool(wave == 1 and need_pkt_w1)
    # Portfolio global scaffold-hop quota so local mutants never starve global discovery (fixes Phase 6 36EN lock!)
    n_gmin = 4 if len(evals) < 60 else 2

    if wave == 0:
        batch = p3.select_clustered_zinc_init(lib_smis, lib_x2, batch_size=batch_size, n_anchors=4, seed=20261223)
        return (t, arm), batch, False, use_tpl, use_pxt, None

    if wave == 2 and need_pkt_w1:
        elites = p2.select_top_k_diverse(evals, k=3, max_tan=0.65)
        cal_smis = [e["smi"] for e in elites]
        rem = batch_size - len(cal_smis)
        if is_hybrid:
            new_batch, loo_r2, _ = opt.propose_gpbo_union_batch(
                evals, lib_smis, lib_x2, lib_x3, lib_xp, lib_mchem,
                seen, rem, rng, use_brics=True, brics_target=260, n_global_min=min(3, rem // 2),
            )
        else:
            new_batch, loo_r2, _ = opt.propose_brics_gpbo_batch(
                evals, lib_smis, lib_x2, lib_x3, lib_xp, lib_mchem,
                seen, rem, rng,
            )
        return (t, arm), cal_smis + new_batch, False, use_tpl, use_pxt, loo_r2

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

    s_mask = seen_blind if not use_pkt else seen
    if is_hybrid:
        batch, loo_r2, _ = opt.propose_gpbo_union_batch(
            gp_evals, lib_smis, lib_x2, lib_x3, lib_xp, lib_mchem,
            s_mask, batch_size, rng, use_brics=True, brics_target=260, n_global_min=n_gmin,
        )
    else:
        batch, loo_r2, _ = opt.propose_brics_gpbo_batch(
            gp_evals, lib_smis, lib_x2, lib_x3, lib_xp, lib_mchem,
            s_mask, batch_size, rng,
        )
    return (t, arm), batch, use_pkt, use_tpl, use_pxt, loo_r2


def run_v46_search(p7_dir: Path, shared_cache: Path, zinc_path: Path, fix_dirs: str, targets: list[str] | None = None) -> None:
    """Run Phase 7 (v4.6): Waves 0..7 search (N=96, sd=29) + Wave 8 2-seed elite confirmation (N=108, sd=73)."""
    global _G_LIB
    p7_dir.mkdir(exist_ok=True, parents=True)
    t_list = targets if targets else P7_TARGETS
    assets = p4.load_assets(fix_dirs, t_list)
    _G_LIB = p3.load_or_build_zinc_features(zinc_path, shared_cache / "zinc10k_feats_v41.npz")

    prog_path = p7_dir / "search_progress_v46.json"
    existing = json.loads(prog_path.read_text()) if prog_path.exists() else {}
    runs = {}
    arm_meta = {}
    for t in t_list:
        use_tpl = (t in ("3zmefull", "9tht", "9o0z"))
        for arm, use_pxt, is_hybrid in P7_ARMS:
            arm_meta[(t, arm)] = {"use_pxt": use_pxt, "is_hybrid": is_hybrid, "use_tpl": use_tpl}
            k = f"{t}:{arm}"
            if k in existing:
                st = existing[k]
                st["seen"] = {e["smi"] for e in st.get("evaluated", [])}
                st["seen_blind"] = {e["smi"] for e in st.get("evaluated", []) if not e.get("used_pkt", False)}
                runs[(t, arm)] = st
            else:
                runs[(t, arm)] = {
                    "target": t, "arm": arm, "use_template": use_tpl,
                    "use_pxt_consensus": use_pxt, "is_hybrid": is_hybrid,
                    "need_pkt_w1": False,
                    "evaluated": [], "confirmed_w8": [], "seen": set(), "seen_blind": set(),
                    "pkt_shift_delta": 0.0, "wave_stats": [],
                }

    bz_cache = shared_cache / "boltz_search_pae_cache"
    pxt_cache = shared_cache / "protenix_tiny_search_cache"
    batch_size = 12

    # Waves 0..7: 96 search evaluations per arm (seed=29)
    for wave in range(0, 8):
        if all(any(w["wave"] == wave for w in st["wave_stats"]) for st in runs.values()):
            continue
        tw = time.monotonic()
        print(f"\n================ [v4.6] WAVE {wave}/8 (search N={(wave+1)*batch_size}) ================", flush=True)
        tasks = []
        for (t, arm), st in runs.items():
            if any(w["wave"] == wave for w in st["wave_stats"]):
                continue
            meta = arm_meta[(t, arm)]
            tasks.append((
                t, arm, meta["use_pxt"], meta["is_hybrid"], wave, meta["use_tpl"],
                bool(st.get("need_pkt_w1", False)),
                st["evaluated"], st["seen"], st["seen_blind"], float(st.get("pkt_shift_delta", 0.0)),
            ))

        t_prop = time.monotonic()
        proposals = {}
        bz_items = []
        pxt_items = []
        with ProcessPoolExecutor(max_workers=min(4, max(1, len(tasks)))) as ex:
            for (t, arm), batch, use_pkt, use_tpl, use_pxt, loo_r2 in ex.map(_propose_worker, tasks):
                proposals[(t, arm)] = (batch, use_pkt, use_tpl, use_pxt)
                runs[(t, arm)]["_last_loo_r2"] = loo_r2
                for smi in batch:
                    bz_items.append((t, smi, use_pkt, use_tpl))
                    if use_pxt:
                        pxt_items.append((f"{t}_{hashlib.sha256(smi.encode()).hexdigest()[:12]}", t, smi))
        print(f"  [PROPOSE 4-PROC] {len(proposals)} arms in {time.monotonic()-t_prop:.1f}s", flush=True)

        if not bz_items:
            continue

        bz_res = orc.score_boltz_mixed_batch(
            list(dict.fromkeys(bz_items)), assets, bz_cache, p7_dir / "waves_bz",
            f"v46_w{wave:02d}", recycles=1, steps=20, seed=29, write_pae=True,
            struct_gate=True, strict_ipsae_gate=True, ipsae_ramp=0.50,
        )

        pxt_res = {}
        if pxt_items:
            dedup_pxt = list({k: (k, t, s) for k, t, s in pxt_items}.values())
            pxt_res = orc.score_protenix_batch(
                dedup_pxt, assets, p7_dir / "waves_pxt" / f"w{wave:02d}",
                model_name="protenix_tiny_default_v0.5.0", cycles=2, steps=15, seed=17,
                cache_dir=pxt_cache,
            )

        for (t, arm), (batch, use_pkt, use_tpl, use_pxt) in proposals.items():
            st = runs[(t, arm)]
            pkt_by_smi = {e["smi"]: e for e in st["evaluated"] if e.get("used_pkt", False)}
            deltas = []
            for smi in batch:
                bz = bz_res.get((t, smi, use_pkt, use_tpl), {"status": "failed", "fold_score": 0.0})
                bz_fs = float(bz.get("fold_score", 0.0))
                pxt_fs = None
                pxt_c = None
                if use_pxt:
                    pk = f"{t}_{hashlib.sha256(smi.encode()).hexdigest()[:12]}"
                    pxd = pxt_res.get(pk, {"px_status": "failed"})
                    pxt_fs = orc.compute_protenix_fold_score(pxd)
                    pxt_c = pxd.get("px_contact_prob")
                    fs = orc.compute_consensus_fold_score(bz_fs, pxt_fs)
                else:
                    fs = bz_fs
                tot, mc, prof = orc.compute_total_objective(fs, smi)
                entry = {
                    "wave": wave, "used_pkt": use_pkt, "used_tpl": use_tpl, "used_pxt": use_pxt, "smi": smi,
                    "bz_fold_score": bz_fs, "pxt_fold_score": pxt_fs, "pxt_contact_prob": pxt_c,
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

            if wave == 0:
                w0_hits = sum(
                    1 for e in st["evaluated"]
                    if e["wave"] == 0 and e.get("in_pocket_atom_frac", 0.0) >= 0.50 and (e.get("pocket_ipsae") or 0.0) >= 0.10
                )
                st["need_pkt_w1"] = (w0_hits < 3)
                print(f"  [ADAPTIVE ENTRY {t}:{arm}] w0_blind_pocket_hits={w0_hits}/12 -> need_pkt_w1={st['need_pkt_w1']}", flush=True)

            if deltas and wave == 2 and st.get("need_pkt_w1", False):
                st["pkt_shift_delta"] = round(max(0.0, statistics.mean(deltas)), 4)
                print(f"  [CALIBRATION {t}:{arm}] pkt->blind shift = {st['pkt_shift_delta']:+.4f}", flush=True)

            blind_only = [e for e in st["evaluated"] if not e.get("used_pkt", False)]
            rank_pool = blind_only if blind_only else st["evaluated"]
            best = max(rank_pool, key=lambda e: e["total_score"])
            top3_m = statistics.mean(e["total_score"] for e in sorted(rank_pool, key=lambda e: e["total_score"], reverse=True)[:3])
            st["wave_stats"].append({
                "wave": wave, "used_pkt": use_pkt, "used_tpl": use_tpl, "used_pxt": use_pxt,
                "n_eval": len(st["evaluated"]), "best_total": round(best["total_score"], 4),
                "top3_mean": round(top3_m, 4), "gp_loo_r2": st["_last_loo_r2"],
                "pkt_shift_delta": st.get("pkt_shift_delta", 0.0),
            })
            print(
                f"  [{t:8s} | {arm:12s} w{wave:02d} {'PKT' if use_pkt else 'BLD'}{'+TPL' if use_tpl else ''}{'+PXT' if use_pxt else ''}] N={len(st['evaluated']):3d} "
                f"top3={top3_m:.3f} best={best['total_score']:.3f} (pktIP={best.get('pocket_ipsae')} AffP={best.get('aff_prob'):.3f} "
                f"AffV={best.get('aff_val'):+.2f} QED={best['qed']:.2f} SA={best['ertl_sa']:.2f} 3D={best.get('geom_pb_pass')}) LOO={st['_last_loo_r2']}",
                flush=True,
            )

        out_save = {f"{t}:{a}": {k: v for k, v in st.items() if k not in ("seen", "seen_blind")} for (t, a), st in runs.items()}
        tmp = prog_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(out_save, indent=2))
        tmp.replace(prog_path)
        print(f"  [v4.6 WAVE {wave:02d} DONE in {time.monotonic()-tw:.0f}s]", flush=True)

    # Wave 8: 2-Seed Elite Confirmation (seed=73 Boltz-2 + seed=42 Protenix-Tiny, strictly N = 96 + 12 = 108!)
    if not all(len(st.get("confirmed_w8", [])) > 0 for st in runs.values()):
        tw = time.monotonic()
        print("\n================ [v4.6] WAVE 8/8 (2-SEED ELITE CONFIRMATION, N=96->108, sd=73) ================", flush=True)
        confirm_map = {}
        bz_items = []
        pxt_items = []
        for (t, arm), st in runs.items():
            if st.get("confirmed_w8"):
                continue
            meta = arm_meta[(t, arm)]
            cands = _select_confirm_candidates(st["evaluated"], k=batch_size)
            confirm_map[(t, arm)] = cands
            for smi in cands:
                bz_items.append((t, smi, False, meta["use_tpl"]))
                if meta["use_pxt"]:
                    pxt_items.append((f"{t}_{hashlib.sha256(smi.encode()).hexdigest()[:12]}", t, smi))

        bz_res2 = orc.score_boltz_mixed_batch(
            list(dict.fromkeys(bz_items)), assets, bz_cache, p7_dir / "waves_bz",
            "v46_w08_confirm_sd73", recycles=1, steps=20, seed=73, write_pae=True,
            struct_gate=True, strict_ipsae_gate=True, ipsae_ramp=0.50,
        )
        pxt_res2 = {}
        if pxt_items:
            dedup_pxt = list({k: (k, t, s) for k, t, s in pxt_items}.values())
            pxt_res2 = orc.score_protenix_batch(
                dedup_pxt, assets, p7_dir / "waves_pxt" / "w08_confirm_sd42",
                model_name="protenix_tiny_default_v0.5.0", cycles=2, steps=15, seed=42,
                cache_dir=pxt_cache,
            )

        for (t, arm), cands in confirm_map.items():
            st = runs[(t, arm)]
            meta = arm_meta[(t, arm)]
            blind_by_smi = {e["smi"]: e for e in st["evaluated"] if not e.get("used_pkt", False)}
            conf_rows = []
            for smi in cands:
                e1 = blind_by_smi.get(smi) or max((e for e in st["evaluated"] if e["smi"] == smi), key=lambda x: x["total_score"])
                bz2 = bz_res2.get((t, smi, False, meta["use_tpl"]), {"status": "failed", "fold_score": 0.0})
                bz_fs2 = float(bz2.get("fold_score", 0.0))
                if meta["use_pxt"]:
                    pk = f"{t}_{hashlib.sha256(smi.encode()).hexdigest()[:12]}"
                    pxd2 = pxt_res2.get(pk, {"px_status": "failed"})
                    pxt_fs2 = orc.compute_protenix_fold_score(pxd2)
                    fs2 = orc.compute_consensus_fold_score(bz_fs2, pxt_fs2)
                else:
                    pxt_fs2 = None
                    fs2 = bz_fs2
                tot2, mc, prof = orc.compute_total_objective(fs2, smi)
                tot1 = float(e1["total_score"])
                mean_tot = round(0.5 * (tot1 + tot2), 5)
                conf_rows.append({
                    "smi": smi, "total_sd29": tot1, "total_sd73": tot2,
                    "total_score": mean_tot,  # 2-seed verified selection score!
                    "fold_sd29": float(e1["fold_score"]), "fold_sd73": fs2,
                    "ipsae_sd29": e1.get("pocket_ipsae"), "ipsae_sd73": bz2.get("pocket_ipsae"),
                    "affP_sd29": e1.get("aff_prob"), "affP_sd73": bz2.get("aff_prob"),
                    "qed": prof.get("qed", 0.0), "ertl_sa": prof.get("ertl_sa", 10.0),
                })
            conf_rows.sort(key=lambda x: x["total_score"], reverse=True)
            st["confirmed_w8"] = conf_rows
            st["wave_stats"].append({
                "wave": 8, "used_pkt": False, "used_tpl": meta["use_tpl"], "used_pxt": meta["use_pxt"],
                "n_eval": len(st["evaluated"]) + len(conf_rows),
                "best_total": round(conf_rows[0]["total_score"], 4),
                "top3_mean": round(statistics.mean(r["total_score"] for r in conf_rows[:3]), 4),
                "gp_loo_r2": st.get("_last_loo_r2"),
                "pkt_shift_delta": st.get("pkt_shift_delta", 0.0),
            })
            c0 = conf_rows[0]
            print(
                f"  [CONFIRM {t:8s} | {arm:12s}] best_2s={c0['total_score']:.3f} (sd29={c0['total_sd29']:.3f} sd73={c0['total_sd73']:.3f}, "
                f"ipSAE={c0['ipsae_sd29']}/{c0['ipsae_sd73']} SA={c0['ertl_sa']:.2f})",
                flush=True,
            )

        out_save = {f"{t}:{a}": {k: v for k, v in st.items() if k not in ("seen", "seen_blind")} for (t, a), st in runs.items()}
        tmp = prog_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(out_save, indent=2))
        tmp.replace(prog_path)
        print(f"  [v4.6 WAVE 08 CONFIRM DONE in {time.monotonic()-tw:.0f}s]", flush=True)


def build_p7_eval_items(p7_dir: Path, assets: dict[str, dict], targets: list[str] | None = None) -> list[dict]:
    prog = json.loads((p7_dir / "search_progress_v46.json").read_text())
    items = []
    t_list = targets if targets else P7_TARGETS
    for t in t_list:
        ut = (t in ("3zmefull", "9tht", "9o0z"))
        items.append({"key": f"crystal_{t}", "target": t, "arm": "crystal", "budget": 0, "rank": 0, "smi": assets[t]["ref_smi"], "use_tpl": ut})
        if t in p4.DBMOL_TOP3:
            for rk, smi in enumerate(p4.DBMOL_TOP3[t], 1):
                items.append({"key": f"{t}_dbmol_top{rk}", "target": t, "arm": "dbmol_arxiv2607", "budget": 2048, "rank": rk, "smi": smi, "use_tpl": ut})
        for arm, _, _ in P7_ARMS:
            k = f"{t}:{arm}"
            if k not in prog:
                continue
            ev = prog[k]["evaluated"]
            arm_ut = bool(prog[k].get("use_template", ut))
            # N=60 (Wave 4) and N=96_1s (Wave 7 pre-confirmation control)
            for cw, label in ((4, "N60"), (7, "N96_1s")):
                sub = [e for e in ev if e["wave"] <= cw]
                if not sub or max(e["wave"] for e in sub) < cw:
                    continue
                blind_sub = [e for e in sub if not e.get("used_pkt", False)]
                pool = blind_sub if blind_sub else sub
                for rk, ent in enumerate(p2.select_top_k_diverse(pool, k=3, max_tan=0.65), 1):
                    items.append({"key": f"{t}_{arm}_{label}_top{rk}", "target": t, "arm": f"{arm}_{label}", "budget": (cw + 1) * 12, "rank": rk, "smi": ent["smi"], "use_tpl": arm_ut})
            # N=108_2s (Wave 8 2-seed verified elites!)
            conf = prog[k].get("confirmed_w8", [])
            if conf:
                for rk, ent in enumerate(p2.select_top_k_diverse(conf, k=3, max_tan=0.65), 1):
                    items.append({"key": f"{t}_{arm}_N108_2s_top{rk}", "target": t, "arm": f"{arm}_N108_2s", "budget": 108, "rank": rk, "smi": ent["smi"], "use_tpl": arm_ut})
    return items


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["search_gpu", "eval_gpu", "eval_gnina", "finalize"], required=True)
    ap.add_argument("--p7-dir", type=Path, required=True)
    ap.add_argument("--shared-cache", type=Path, required=True)
    ap.add_argument("--zinc", type=Path, required=True)
    ap.add_argument("--fix-dirs", type=str, required=True)
    ap.add_argument("--targets", type=str, default=",".join(P7_TARGETS))
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    t_list = [x.strip() for x in args.targets.split(",") if x.strip()]

    if args.mode == "search_gpu":
        run_v46_search(args.p7_dir, args.shared_cache, args.zinc, args.fix_dirs, targets=t_list)
        return

    assets = p4.load_assets(args.fix_dirs, t_list)
    items = build_p7_eval_items(args.p7_dir, assets, targets=t_list)
    ho_bz = args.shared_cache / "heldout_blind_hf_cache"
    ho_px = args.shared_cache / "heldout_protenix_base_cache"
    ho_gn = args.shared_cache / "heldout_gnina_2s_cache"

    if args.mode == "eval_gpu":
        bz_items = list(dict.fromkeys((it["target"], it["smi"], False, it["use_tpl"]) for it in items))
        print(f"[P7 EVAL BOLTZ] 2-seed blind HF Boltz-2 on {len(bz_items)} unique items...", flush=True)
        for sd in (42, 101):
            orc.score_boltz_mixed_batch(
                bz_items, assets, ho_bz, args.p7_dir / "heldout_bz", f"p7_hf_s{sd}",
                recycles=3, steps=50, seed=sd, write_pae=True,
            )
        uniq_px = [(it["key"], it["target"], it["smi"]) for it in items]
        all_px = {}
        for ci in range(0, len(uniq_px), 24):
            res = orc.score_protenix_batch(
                uniq_px[ci:ci + 24], assets, args.p7_dir / f"heldout_px_c{ci}",
                model_name="protenix_base_default_v1.0.0", cycles=4, steps=25, seed=17, cache_dir=ho_px,
            )
            all_px.update(res)
            (args.p7_dir / "eval_protenix_v46.json").write_text(json.dumps(all_px, indent=2))
        print(f"[P7 EVAL GPU] DONE {len(bz_items)} Boltz + {len(all_px)} Protenix", flush=True)
    elif args.mode == "eval_gnina":
        tasks = [(it["key"], it["target"], it["smi"], assets[it["target"]]["pdb"], assets[it["target"]]["sdf"], str(ho_gn), str(orc.GNINA_BIN)) for it in items]
        out = {}
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            for key, res in ex.map(p2._dock_one_gnina_2seed, tasks):
                out[key] = res
        (args.p7_dir / "eval_gnina_v46.json").write_text(json.dumps(out, indent=2))
        print(f"[P7 EVAL GNINA] DONE {len(out)} complexes", flush=True)
    elif args.mode == "finalize":
        px_map = json.loads((args.p7_dir / "eval_protenix_v46.json").read_text()) if (args.p7_dir / "eval_protenix_v46.json").exists() else {}
        gn_map = json.loads((args.p7_dir / "eval_gnina_v46.json").read_text()) if (args.p7_dir / "eval_gnina_v46.json").exists() else {}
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
        out_p = args.p7_dir / "phase7_v46_brics_2seed_final.json"
        out_p.write_text(json.dumps({"targets": t_list, "evaluations": rows}, indent=2))
        for t in t_list:
            print(f"\n--- PHASE 7 v4.6 SUMMARY: {t.upper()} ---")
            for arm in list(dict.fromkeys(r["arm"] for r in rows if r["target"] == t)):
                sub = [r for r in rows if r["target"] == t and r["arm"] == arm]
                def av(f):
                    vs = [r[f] for r in sub if r.get(f) is not None]
                    return statistics.mean(vs) if vs else float("nan")
                print(f"  {arm:22s} | ipSAE={av('blind_ipsae'):5.3f} AffP={av('blind_aff_prob'):5.3f} AffV={av('blind_aff_val'):+5.2f} inPkt={av('blind_in_pkt_frac'):4.2f} | pxC={av('px_contact_prob'):5.3f} | Vina={av('vina_2s_mean'):+6.2f} CNN={av('cnn_score_2s'):5.3f} | QED={av('qed'):4.2f} SA={av('ertl_sa'):4.2f} PB={av('blind_pb_pass_rate'):4.2f}")
        print(f"\nSaved -> {out_p}", flush=True)


if __name__ == "__main__":
    main()

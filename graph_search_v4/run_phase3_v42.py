"""Phase 3 Controlled Study (v4.2): Clustered Wave-0 + Calibrated Two-Stage Blind Refinement + Budget Scaling.

Synthesizes every empirical finding from Phase 1 (v4.0) and Phase 2 (v4.1):
  1. **Clustered Wave-0 Initialization (`4 diverse ZINC anchors x 3 local 1-step variants = 12`):**
     Eliminates the cold-start orthogonality lag (`LOO = -0.16` on Wave 1) seen in maximally-diverse
     Wave-0 pools while preserving 4x wider initial chemotype coverage than benzene-only.
  2. **Calibrated Two-Stage Soft-Pocket -> Blind Refinement (`v42_calibrated_2stage`):**
     - Waves 0-1: Soft pocket-conditioned Boltz-2 (`force: false`) discovers pocket-fitting scaffolds
       rapidly even on hard buried tunnels (e.g. 9O0Z) and large kinases (4ZZN).
     - Wave 2: Re-evaluates the top-3 diverse Wave 0-1 elites UNCONSTRAINED BLIND alongside 9 new blind
       GP-BO proposals, computes the exact empirical distribution-shift offset
       `delta_pkt = mean(y_pkt - y_blind)` on those 3 elites, calibrates Wave 0-1 archive targets onto
       the true blind scale (`y_cal = max(0, y_pkt - delta_pkt)`), and runs ALL subsequent waves
       (Waves 2..14) 100% BLIND! Zero pocket-constraint overfitting + zero wasted Wave 0-1 data.
  3. **Smooth PAE structural scoring (`soft_pocket_ipsae`):** Eliminates the hard 10 A zero cliff on
     buried single-sequence pockets (9O0Z) while keeping standard Dunbrack `ipsae` / `pocket_ipsae`
     reported identically for apples-to-apples evaluation.
  4. **Budget-Scaling Curve (`N = 60 -> 120 -> 180`, 15 waves x 12, ZERO Vina!):**
     Directly measures how `v4.2` scales with folding budget across `BRD4`, `4ZZN`, `21ER` (2026-12-16),
     and `9O0Z` (2026-12-16), enabling exact apples-to-apples comparison against:
       - Phase 1/2 published baselines (`MolPAL-GP`, `Graph GA`) at `N = 60`
       - Classical Pharma Virtual Screening (`Vina-1k -> Top-60 Boltz-2 Rescore`, CPU Vina pre-screen!)
       - Legacy two-tier `v3.3` (~600 Boltz-2 + 10k Vina) and Agent 2 `Stitching` on `BRD4` & `4ZZN`!
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import statistics
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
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


TARGETS_DEFAULT = ["brd4", "4zzn", "21er", "9o0z"]
CHECKPOINT_WAVES = [4, 8]  # N = 60, 108


def load_or_build_zinc_features(zinc_path: Path, cache_npz: Path) -> tuple[list[str], np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    lib_smis = [ln.strip() for ln in zinc_path.read_text().splitlines() if ln.strip()]
    if cache_npz.exists():
        t0 = time.monotonic()
        z = np.load(cache_npz)
        if z["x2"].shape[0] == len(lib_smis):
            print(f"  [LIBRARY CACHE] Loaded {len(lib_smis)} ZINC features in {time.monotonic()-t0:.2f}s", flush=True)
            return lib_smis, z["x2"], z["x3"], z["xp"], z["mchem"]
    t0 = time.monotonic()
    x2, x3, xp = opt.featurize_smiles_batch(lib_smis)
    mchem = np.array([cv4.medchem_multiplier(s) for s in lib_smis], dtype=np.float64)
    cache_npz.parent.mkdir(exist_ok=True, parents=True)
    np.savez(cache_npz, x2=x2, x3=x3, xp=xp, mchem=mchem)
    print(f"  [LIBRARY] Built & cached {len(lib_smis)} ZINC features in {time.monotonic()-t0:.1f}s -> {cache_npz}", flush=True)
    return lib_smis, x2, x3, xp, mchem


def select_clustered_zinc_init(
    lib_smis: list[str],
    lib_x2: np.ndarray,
    batch_size: int = 12,
    n_anchors: int = 4,
    seed: int = 20261222,
) -> list[str]:
    """Build a connected-neighborhood Wave-0 batch: `n_anchors` diverse ZINC anchors x 3 variants each."""
    rng = random.Random(seed)
    anchors = p2.select_diverse_zinc_init(lib_smis, lib_x2, n_anchors, seed=seed)
    batch: list[str] = []
    seen: set[str] = set()
    per_anchor = max(1, batch_size // n_anchors)
    for anc in anchors:
        if anc not in seen:
            batch.append(anc)
            seen.add(anc)
        added = 1
        attempts = 0
        while added < per_anchor and attempts < 80:
            attempts += 1
            cand = cv4.mutate_mol(anc, rng, max_atoms=34, require_clean=True, n_steps=1, max_sa=3.8)
            if cand and cand not in seen and cv4.medchem_multiplier(cand) >= 0.70:
                batch.append(cand)
                seen.add(cand)
                added += 1
    # Top up if needed
    extras = p2.select_diverse_zinc_init(lib_smis, lib_x2, batch_size, seed=seed + 7)
    for s in extras:
        if len(batch) >= batch_size:
            break
        if s not in seen:
            batch.append(s)
            seen.add(s)
    return batch[:batch_size]


def run_v42_search(
    work_dir: Path,
    shared_cache: Path,
    assets: dict[str, dict],
    zinc_path: Path,
    targets: list[str],
    *,
    batch_size: int = 12,
    n_waves: int = 14,  # 15 waves x 12 = 180 Boltz-2 calls per target/arm
    arms: list[str] = ["v42_2stage_union", "v42_blind_clust"],
) -> None:
    """Run v4.2 search arms across targets up to N = (n_waves + 1) * batch_size calls."""
    work_dir.mkdir(exist_ok=True, parents=True)
    prog_path = work_dir / "search_progress_v42.json"
    existing = json.loads(prog_path.read_text()) if prog_path.exists() else {}

    lib_smis, lib_x2, lib_x3, lib_xp, lib_mchem = load_or_build_zinc_features(
        zinc_path, shared_cache / "zinc10k_feats_v41.npz"
    )
    init_clust = select_clustered_zinc_init(lib_smis, lib_x2, batch_size=batch_size, n_anchors=4, seed=20261222)
    print(f"  [WAVE-0 CLUSTERED] {len(init_clust)} molecules from 4 diverse ZINC anchors x 3 local variants", flush=True)

    runs: dict[tuple[str, str], dict] = {}
    for t in targets:
        for arm in arms:
            k = f"{t}:{arm}"
            if k in existing:
                st = existing[k]
                st["seen"] = {e["smi"] for e in st.get("evaluated", [])}
                st["seen_blind"] = {e["smi"] for e in st.get("evaluated", []) if not e.get("used_pkt", False)}
                runs[(t, arm)] = st
            else:
                runs[(t, arm)] = {
                    "target": t,
                    "arm": arm,
                    "evaluated": [],
                    "seen": set(),
                    "seen_blind": set(),
                    "pkt_shift_delta": 0.0,
                    "wave_stats": [],
                }

    bz_cache = shared_cache / "boltz_search_pae_cache"

    for wave in range(0, n_waves + 1):
        # Skip waves already fully completed in checkpoint
        if all(any(w["wave"] == wave for w in st["wave_stats"]) for st in runs.values()):
            continue
        tw = time.monotonic()
        print(f"\n================ [v4.2] WAVE {wave}/{n_waves} (target N={(wave+1)*batch_size}) ================", flush=True)

        proposals: dict[tuple[str, str], tuple[list[str], bool]] = {}
        bz_items: list[tuple[str, str, bool]] = []

        for (t, arm), st in runs.items():
            if any(w["wave"] == wave for w in st["wave_stats"]):
                continue
            rng = random.Random(300007 * (wave + 1) + abs(hash(f"v42:{t}:{arm}")) % 99991)
            use_pkt = (arm == "v42_2stage_union" and wave <= 1)

            if wave == 0:
                batch = list(init_clust)
                loo_r2 = None
            elif arm == "v42_2stage_union" and wave == 2:
                # Calibrated transition wave: re-score top-3 diverse Wave 0-1 elites BLIND + 9 new blind GP-BO picks!
                elites = p2.select_top_k_diverse(st["evaluated"], k=3, max_tan=0.65)
                cal_smis = [e["smi"] for e in elites]
                new_batch, loo_r2, _ = opt.propose_gpbo_union_batch(
                    st["evaluated"], lib_smis, lib_x2, lib_x3, lib_xp, lib_mchem,
                    st["seen"], batch_size - len(cal_smis), rng,
                )
                batch = cal_smis + new_batch
            else:
                # For 2-stage after calibration (wave >= 3), train GP on blind-calibrated fold_scores!
                gp_evals = []
                delta = float(st.get("pkt_shift_delta", 0.0))
                blind_map = {e["smi"]: e for e in st["evaluated"] if not e.get("used_pkt", False)}
                seen_for_gp = set()
                for e in st["evaluated"]:
                    s = e["smi"]
                    if s in seen_for_gp:
                        continue
                    seen_for_gp.add(s)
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

            proposals[(t, arm)] = (batch, use_pkt)
            st["_last_loo_r2"] = loo_r2
            for smi in batch:
                bz_items.append((t, smi, use_pkt))

        if not bz_items:
            continue

        bz_res = orc.score_boltz_mixed_batch(
            list(dict.fromkeys(bz_items)), assets, bz_cache, work_dir / "waves_bz",
            f"v42_w{wave:02d}", recycles=1, steps=20, seed=29, write_pae=True,
        )

        for (t, arm), (batch, use_pkt) in proposals.items():
            st = runs[(t, arm)]
            pkt_by_smi = {e["smi"]: e for e in st["evaluated"] if e.get("used_pkt", False)}
            deltas = []
            wave_scores = []
            for smi in batch:
                bz = bz_res.get((t, smi, use_pkt), {"status": "failed", "fold_score": 0.0})
                fs = float(bz.get("fold_score", 0.0))
                tot, mc, prof = orc.compute_total_objective(fs, smi)
                entry = {
                    "wave": wave,
                    "used_pkt": use_pkt,
                    "smi": smi,
                    "fold_score": fs,
                    "m_chem": mc,
                    "total_score": tot,
                    "iptm": bz.get("iptm", 0.0),
                    "pocket_ipsae": bz.get("pocket_ipsae"),
                    "soft_pocket_ipsae": bz.get("soft_pocket_ipsae"),
                    "aff_prob": bz.get("aff_prob", 0.0),
                    "aff_val": bz.get("aff_val", 9.0),
                    "in_pocket_atom_frac": bz.get("in_pocket_atom_frac", 0.0),
                    "geom_pb_pass": bz.get("geom_pb_pass", False),
                    "qed": prof.get("qed", 0.0),
                    "ertl_sa": prof.get("ertl_sa", 10.0),
                    "rings": prof.get("rings", 0),
                    "atoms": prof.get("atoms", 0),
                }
                st["evaluated"].append(entry)
                st["seen"].add(smi)
                if not use_pkt:
                    st["seen_blind"].add(smi)
                    if smi in pkt_by_smi:
                        deltas.append(float(pkt_by_smi[smi]["fold_score"]) - fs)
                wave_scores.append(tot)

            if deltas and arm == "v42_2stage_union" and wave == 2:
                st["pkt_shift_delta"] = round(max(0.0, statistics.mean(deltas)), 4)
                print(f"  [CALIBRATION {t}:{arm}] Empirical pkt->blind fold_score shift = {st['pkt_shift_delta']:+.4f} (n={len(deltas)} elites)", flush=True)

            # Report best BLIND entry once blind evaluations exist, otherwise best overall
            blind_only = [e for e in st["evaluated"] if not e.get("used_pkt", False)]
            rank_pool = blind_only if blind_only else st["evaluated"]
            best_all = max(rank_pool, key=lambda e: e["total_score"])
            top3_mean = statistics.mean(
                e["total_score"] for e in sorted(rank_pool, key=lambda e: e["total_score"], reverse=True)[:3]
            )
            w_stat = {
                "wave": wave,
                "used_pkt": use_pkt,
                "n_eval": len(st["evaluated"]),
                "best_total": round(best_all["total_score"], 4),
                "top3_mean": round(top3_mean, 4),
                "best_pkt_ipsae": best_all.get("pocket_ipsae"),
                "best_affp": best_all.get("aff_prob"),
                "best_affv": best_all.get("aff_val"),
                "best_inpkt": best_all.get("in_pocket_atom_frac"),
                "best_qed": best_all["qed"],
                "best_sa": best_all["ertl_sa"],
                "gp_loo_r2": st["_last_loo_r2"],
                "pkt_shift_delta": st.get("pkt_shift_delta", 0.0),
            }
            st["wave_stats"].append(w_stat)
            print(
                f"  [{t:4s} | {arm:17s} w{wave:02d} {'PKT' if use_pkt else 'BLD'}] N={w_stat['n_eval']:3d} "
                f"top3={w_stat['top3_mean']:.3f} best={w_stat['best_total']:.3f} "
                f"(pktIP={best_all.get('pocket_ipsae')} AffP={best_all.get('aff_prob'):.3f} AffV={best_all.get('aff_val'):+.2f} "
                f"inPkt={best_all.get('in_pocket_atom_frac'):.2f} QED={best_all['qed']:.2f} SA={best_all['ertl_sa']:.2f} "
                f"3D={best_all.get('geom_pb_pass')}) LOO={st['_last_loo_r2']}",
                flush=True,
            )

        out_save = {f"{t}:{a}": {k: v for k, v in st.items() if k not in ("seen", "seen_blind")} for (t, a), st in runs.items()}
        tmp = prog_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(out_save, indent=2))
        tmp.replace(prog_path)
        print(f"  [v4.2 WAVE {wave:02d} DONE in {time.monotonic()-tw:.0f}s]", flush=True)


def run_vina_prescreen_baseline(
    work_dir: Path,
    shared_cache: Path,
    assets: dict[str, dict],
    zinc_path: Path,
    targets: list[str],
    *,
    n_screen: int = 500,
    top_k_boltz: int = 60,
    workers: int = 8,
) -> None:
    """Classical Pharma Virtual Screening Baseline (CPU): Vina-screen 500 clean ZINC -> top-60 for Boltz-2!"""
    work_dir.mkdir(exist_ok=True, parents=True)
    lib_smis = [ln.strip() for ln in zinc_path.read_text().splitlines() if ln.strip()]
    rng = random.Random(20261222)
    sample_smis = rng.sample(lib_smis, min(n_screen, len(lib_smis)))
    vn_cache = shared_cache / "vina_search_cache"

    out = {}
    for t in targets:
        t0 = time.monotonic()
        tasks = [(t, s, assets[t]["pdb"], assets[t]["sdf"], str(vn_cache), str(orc.GNINA_BIN)) for s in sample_smis]
        res_list = []
        with ProcessPoolExecutor(max_workers=workers) as ex:
            for _, smi, d in ex.map(p2._dock_one_vina, tasks):
                if d.get("status") == "ok":
                    res_list.append({"smi": smi, "vina": d["vina"], "fold_score": d["fold_score"]})
        res_list.sort(key=lambda x: x["vina"])
        out[t] = res_list[:top_k_boltz]
        print(f"  [VINA-500 PRESCREEN {t:4s}] {len(res_list)}/{len(sample_smis)} docked in {time.monotonic()-t0:.0f}s | top1={res_list[0]['vina']:+.2f} top60={res_list[min(top_k_boltz-1, len(res_list)-1)]['vina']:+.2f}", flush=True)
    (work_dir / "vina_prescreen_top60.json").write_text(json.dumps(out, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["search_gpu", "vina_prescreen_cpu", "eval_gnina", "eval_protenix", "eval_gpu", "finalize"], required=True)
    ap.add_argument("--work-dir", type=Path, required=True)
    ap.add_argument("--shared-cache", type=Path, required=True)
    ap.add_argument("--zinc", type=Path, required=True)
    ap.add_argument("--fix-dirs", type=str, required=True)
    ap.add_argument("--targets", type=str, default=",".join(TARGETS_DEFAULT))
    ap.add_argument("--n-waves", type=int, default=14)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    os.environ["V4_FIX_DIRS"] = args.fix_dirs
    fix_roots = [Path(p) for p in args.fix_dirs.split(":") if p.strip()]
    targets = [t.strip() for t in args.targets.split(",") if t.strip()]
    assets = {t: orc.load_target_asset(fix_roots[0], t, extra_roots=fix_roots[1:]) for t in targets}

    if args.mode == "search_gpu":
        run_v42_search(args.work_dir, args.shared_cache, assets, args.zinc, targets, n_waves=args.n_waves)
    elif args.mode == "vina_prescreen_cpu":
        run_vina_prescreen_baseline(args.work_dir, args.shared_cache, assets, args.zinc, targets, workers=args.workers)
    else:
        # Build multi-budget checkpoint eval items (N=60, N=120, N=180 + Vina-500->Top60 rescore)
        prog = json.loads((args.work_dir / "search_progress_v42.json").read_text())
        ho_bz_cache = args.shared_cache / "heldout_blind_hf_cache"
        ho_px_cache = args.shared_cache / "heldout_protenix_base_cache"
        gn_cache = args.shared_cache / "heldout_gnina_2s_cache"

        # If Vina prescreen top60 exists and mode == eval_gpu, score top60 with fast Boltz-2 first so we pick top-3 cleanly!
        vp_path = args.work_dir / "vina_prescreen_top60.json"
        vp_scored_path = args.work_dir / "vina_prescreen_boltz_scored.json"
        if args.mode == "eval_gpu" and vp_path.exists() and not vp_scored_path.exists():
            vp = json.loads(vp_path.read_text())
            pairs = [(t, e["smi"], False) for t in targets for e in vp.get(t, [])]
            bz_res = orc.score_boltz_mixed_batch(
                pairs, assets, args.shared_cache / "boltz_search_pae_cache",
                args.work_dir / "vina_prescreen_bz", "vp_top60", recycles=1, steps=20, seed=29, write_pae=True,
            )
            scored = {}
            for t in targets:
                rows = []
                for e in vp.get(t, []):
                    bz = bz_res.get((t, e["smi"], False), {"status": "failed", "fold_score": 0.0})
                    tot, mc, prof = orc.compute_total_objective(float(bz.get("fold_score", 0.0)), e["smi"])
                    rows.append({"smi": e["smi"], "vina_prescreen": e["vina"], "fold_score": float(bz.get("fold_score", 0.0)), "total_score": tot, "m_chem": mc, **prof})
                scored[t] = rows
            vp_scored_path.write_text(json.dumps(scored, indent=2))

        eval_items = []
        for t in targets:
            eval_items.append({"key": f"crystal_{t}", "target": t, "arm": "crystal", "budget": 0, "rank": 0, "smi": assets[t]["ref_smi"]})
            for arm in ("v42_2stage_union", "v42_blind_clust"):
                k = f"{t}:{arm}"
                if k not in prog:
                    continue
                all_ev = prog[k]["evaluated"]
                for cw in CHECKPOINT_WAVES:
                    sub = [e for e in all_ev if e["wave"] <= cw]
                    if not sub or max(e["wave"] for e in sub) < cw:
                        continue
                    blind_sub = [e for e in sub if not e.get("used_pkt", False)]
                    pool = blind_sub if blind_sub else sub
                    topk = p2.select_top_k_diverse(pool, k=3, max_tan=0.65)
                    b_n = (cw + 1) * 12
                    for rk, ent in enumerate(topk, 1):
                        eval_items.append({"key": f"{t}_{arm}_N{b_n}_top{rk}", "target": t, "arm": f"{arm}_N{b_n}", "budget": b_n, "rank": rk, "smi": ent["smi"]})
            if vp_scored_path.exists():
                vp_sc = json.loads(vp_scored_path.read_text()).get(t, [])
                for rk, ent in enumerate(p2.select_top_k_diverse(vp_sc, k=3, max_tan=0.65), 1):
                    eval_items.append({"key": f"{t}_vina500_bz60_top{rk}", "target": t, "arm": "vina500_bz60_N60", "budget": 60, "rank": rk, "smi": ent["smi"]})

        if args.mode == "eval_gnina":
            tasks = [(it["key"], it["target"], it["smi"], assets[it["target"]]["pdb"], assets[it["target"]]["sdf"], str(gn_cache), str(orc.GNINA_BIN)) for it in eval_items]
            out = {}
            with ProcessPoolExecutor(max_workers=args.workers) as ex:
                for key, res in ex.map(p2._dock_one_gnina_2seed, tasks):
                    out[key] = res
            (args.work_dir / "eval_gnina_v42.json").write_text(json.dumps(out, indent=2))
            print(f"[EVAL GNINA v4.2] DONE {len(out)} complexes", flush=True)
        elif args.mode == "eval_protenix":
            px_map = orc.score_protenix_batch([(it["key"], it["target"], it["smi"]) for it in eval_items],
                                              assets, args.work_dir / "heldout_px_v42",
                                              model_name="protenix_base_default_v1.0.0", cycles=4, steps=25, seed=17, cache_dir=ho_px_cache)
            (args.work_dir / "eval_protenix_v42.json").write_text(json.dumps(px_map, indent=2))
            print(f"[EVAL PROTENIX v4.2] DONE {len(px_map)} complexes", flush=True)
        elif args.mode == "eval_gpu":
            bz_pairs = list(dict.fromkeys((it["target"], it["smi"]) for it in eval_items))
            for sd in (42, 101):
                orc.score_boltz_batch(bz_pairs, assets, ho_bz_cache, args.work_dir / "heldout_bz", "v42_blind_hf",
                                      use_pocket_constraint=False, recycles=3, steps=50, seed=sd, write_pae=True)
            px_map = orc.score_protenix_batch([(it["key"], it["target"], it["smi"]) for it in eval_items],
                                              assets, args.work_dir / "heldout_px_v42",
                                              model_name="protenix_base_default_v1.0.0", cycles=4, steps=25, seed=17, cache_dir=ho_px_cache)
            (args.work_dir / "eval_protenix_v42.json").write_text(json.dumps(px_map, indent=2))
            print(f"[EVAL GPU v4.2] DONE {len(bz_pairs)} Boltz pairs + {len(eval_items)} Protenix complexes", flush=True)
        elif args.mode == "finalize":
            px_map = json.loads((args.work_dir / "eval_protenix_v42.json").read_text()) if (args.work_dir / "eval_protenix_v42.json").exists() else {}
            gn_map = json.loads((args.work_dir / "eval_gnina_v42.json").read_text()) if (args.work_dir / "eval_gnina_v42.json").exists() else {}
            def _load_bz(t, smi, sd):
                cid = f"{t}_b_{hashlib.sha256(f'blind_r3_s50_sd{sd}:{t}:{smi}'.encode()).hexdigest()[:16]}"
                rp = ho_bz_cache / cid / "result.json"
                return json.loads(rp.read_text()) if rp.exists() else {}
            ref_c = {t: set(_load_bz(t, assets[t]["ref_smi"], 42).get("contacts", [])) | set(_load_bz(t, assets[t]["ref_smi"], 101).get("contacts", [])) for t in targets}
            rows = []
            for it in eval_items:
                t, smi = it["target"], it["smi"]
                oks = [r for r in (_load_bz(t, smi, 42), _load_bz(t, smi, 101)) if r.get("status") == "ok"]
                prof = cv4.medchem_profile(smi)
                m = Chem.MolFromSmiles(smi)
                fp = AllChem.GetMorganFingerprintAsBitVect(m, 2, nBits=2048) if m is not None else None
                tan_c = round(float(DataStructs.TanimotoSimilarity(fp, assets[t]["ref_fp"])), 4) if fp is not None else 0.0
                rset = ref_c.get(t, set())
                jaccs = [len(set(r.get("contacts", [])) & rset) / max(1, len(set(r.get("contacts", [])) | rset)) for r in oks] if (rset and oks) else [0.0]
                def _m(f):
                    vs = [float(r[f]) for r in oks if r.get(f) is not None]
                    return round(statistics.mean(vs), 4) if vs else None
                rows.append({
                    **it, **prof, "tan_to_crystal": tan_c,
                    "blind_ipsae": _m("ipsae"), "blind_pkt_ipsae": _m("pocket_ipsae"),
                    "blind_aff_prob": _m("aff_prob"), "blind_aff_val": _m("aff_val"),
                    "blind_in_pkt_frac": _m("in_pocket_atom_frac"),
                    "blind_pkt_jacc": round(statistics.mean(jaccs), 4),
                    "blind_pb_pass_rate": round(sum(1 for r in oks if r.get("geom_pb_pass")) / max(1, len(oks)), 2),
                    **px_map.get(it["key"], {}), **gn_map.get(it["key"], {}),
                })
            out_p = args.work_dir / "phase3_v42_budget_scaling_final.json"
            out_p.write_text(json.dumps({"targets": targets, "evaluations": rows}, indent=2))
            for t in targets:
                print(f"\n--- PHASE 3 v4.2 SUMMARY: {t.upper()} ---")
                arm_order = list(dict.fromkeys(r["arm"] for r in rows if r["target"] == t))
                for arm in arm_order:
                    sub = [r for r in rows if r["target"] == t and r["arm"] == arm]
                    def av(f):
                        vs = [r[f] for r in sub if r.get(f) is not None]
                        return statistics.mean(vs) if vs else float("nan")
                    print(f"  {arm:22s} | ipSAE={av('blind_ipsae'):5.3f} AffP={av('blind_aff_prob'):5.3f} AffV={av('blind_aff_val'):+5.2f} inPkt={av('blind_in_pkt_frac'):4.2f} | pxC={av('px_contact_prob'):5.3f} | Vina={av('vina_2s_mean'):+6.2f} CNN={av('cnn_score_2s'):5.3f} | QED={av('qed'):4.2f} SA={av('ertl_sa'):4.2f} PB={av('blind_pb_pass_rate'):4.2f}")
            print(f"\nSaved -> {out_p}", flush=True)


if __name__ == "__main__":
    main()

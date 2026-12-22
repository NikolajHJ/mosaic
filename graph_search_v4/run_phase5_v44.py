"""Phase 5 (v4.4): Strict True-ipSAE Gating, Two-Model Co-Folding Consensus (Boltz-2 x Protenix-Tiny), & 3-Seed PMO Rigor.

Directly addresses the three empirical findings uncovered in Phase 4 (v4.3):
  1. **True-ipSAE Structural Gating (`strict_ipsae_gate=True`):**
     Phase 4 showed `ipSAE` & unseen GNINA `CNN` drifting down between N=60 and N=108 on 2P15full,
     3ZMEfull, and 4ZZN_s2 because `soft_pocket_ipsae / 0.35` saturated `struct_conf_gate` too early.
     `v4.4` gates affinity by TRUE Dunbrack `pocket_ipsae` ramping up to 0.65 and raises structural
     weight to 0.45, preventing the optimizer from trading 3D pose confidence for marginal AffP/AffV.
  2. **Two-Model Co-Folding Consensus (`Boltz-2 x Protenix-Tiny v0.5.0`):**
     Controlled A/B test on `2P15full` and `3ZMEfull` comparing single-oracle `v4.4` (Boltz-2 only)
     against cheap two-model consensus (`Boltz-2 x Protenix-Tiny`, ~15% overhead, ZERO Vina), testing
     whether multi-foundation-model agreement eliminates single-oracle blind spots (like Phase 4's
     `2P15full` Boltz-2 vs Protenix-Base split) while keeping `Protenix Base v1.0.0` and `2-seed GNINA`
     strictly held out as unseen neutral judges.
  3. **Hardened MedChem (`[#7;X2]=O` C-nitroso block)** + **3-Seed PMO Statistical Completeness (`Seed 3`):**
     Adds independent Search Seed 3 on `4ZZN` (DBMol LIT-PCBA kinase) and `21ER` (2026-12-16 Hsp90a),
     yielding 3-seed mean +/- SD across both an in-distribution kinase and a post-cutoff target.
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
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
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

# Exact 6 Phase 5 (v4.4) arms: (target, arm_name, is_2stage, use_tpl, use_pxt_consensus, seed_offset)
P5_ARMS = [
    ("2p15full", "v44_single_bz",        True, False, False, 0),
    ("2p15full", "v44_consensus_bz_pxt", True, False, True,  0),
    ("3zmefull", "v44_single_bz",        True, True,  False, 0),
    ("3zmefull", "v44_consensus_bz_pxt", True, True,  True,  0),
    ("4zzn",     "v44_2stage_s3",        True, False, False, 1555),
    ("21er",     "v44_2stage_s3",        True, False, False, 1555),
]
P5_CHECKPOINTS = [4, 8]  # N=60 and N=108


def run_v44_search(p5_dir: Path, shared_cache: Path, zinc_path: Path, fix_dirs: str, n_waves: int = 8) -> None:
    """Run Phase 5 (v4.4) 6-arm controlled study up to N = (n_waves+1)*12 (default N=108, ZERO Vina)."""
    p5_dir.mkdir(exist_ok=True, parents=True)
    targets = list(dict.fromkeys(t for t, *_ in P5_ARMS))
    assets = p4.load_assets(fix_dirs, targets)
    lib_smis, lib_x2, lib_x3, lib_xp, lib_mchem = p3.load_or_build_zinc_features(
        zinc_path, shared_cache / "zinc10k_feats_v41.npz"
    )
    prog_path = p5_dir / "search_progress_v44.json"
    existing = json.loads(prog_path.read_text()) if prog_path.exists() else {}

    runs = {}
    arm_meta = {}
    for t, arm, is_2s, use_tpl, use_pxt, soff in P5_ARMS:
        arm_meta[(t, arm)] = {"is_2stage": is_2s, "use_tpl": use_tpl, "use_pxt": use_pxt, "seed_offset": soff}
        k = f"{t}:{arm}"
        if k in existing:
            st = existing[k]
            st["seen"] = {e["smi"] for e in st.get("evaluated", [])}
            st["seen_blind"] = {e["smi"] for e in st.get("evaluated", []) if not e.get("used_pkt", False)}
            runs[(t, arm)] = st
        else:
            runs[(t, arm)] = {
                "target": t, "arm": arm, "use_template": use_tpl, "use_pxt_consensus": use_pxt,
                "seed_offset": soff, "evaluated": [], "seen": set(), "seen_blind": set(),
                "pkt_shift_delta": 0.0, "wave_stats": [],
            }

    bz_cache = shared_cache / "boltz_search_pae_cache"
    pxt_cache = shared_cache / "protenix_tiny_search_cache"
    batch_size = 12

    for wave in range(0, n_waves + 1):
        if all(any(w["wave"] == wave for w in st["wave_stats"]) for st in runs.values()):
            continue
        tw = time.monotonic()
        print(f"\n================ [v4.4] WAVE {wave}/{n_waves} (target N={(wave+1)*batch_size}) ================", flush=True)
        proposals = {}
        bz_items = []
        pxt_items = []

        todo_arms = [((t, arm), st) for (t, arm), st in runs.items() if not any(w["wave"] == wave for w in st["wave_stats"])]

        def _propose_one(pair_and_st):
            (t, arm), st = pair_and_st
            meta = arm_meta[(t, arm)]
            soff = meta["seed_offset"]
            rng = random.Random(500009 * (wave + 1) + soff * 1009 + abs(hash(f"v44:{t}:{arm}")) % 99991)
            use_pkt = bool(meta["is_2stage"] and wave <= 1)
            use_tpl = meta["use_tpl"]
            use_pxt = meta["use_pxt"]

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
            return (t, arm), batch, use_pkt, use_tpl, use_pxt, loo_r2

        with ThreadPoolExecutor(max_workers=min(4, max(1, len(todo_arms)))) as ex:
            for (t, arm), batch, use_pkt, use_tpl, use_pxt, loo_r2 in ex.map(_propose_one, todo_arms):
                proposals[(t, arm)] = (batch, use_pkt, use_tpl, use_pxt)
                runs[(t, arm)]["_last_loo_r2"] = loo_r2
                for smi in batch:
                    bz_items.append((t, smi, use_pkt, use_tpl))
                    if use_pxt:
                        pxt_items.append((f"{t}_{hashlib.sha256(smi.encode()).hexdigest()[:12]}", t, smi))

        if not bz_items:
            continue

        # 1. Single batched Boltz-2 call with v4.4 strict true-ipSAE gate
        bz_res = orc.score_boltz_mixed_batch(
            list(dict.fromkeys(bz_items)), assets, bz_cache, p5_dir / "waves_bz",
            f"v44_w{wave:02d}", recycles=1, steps=20, seed=29, write_pae=True,
            struct_gate=True, strict_ipsae_gate=True,
        )

        # 2. Cheap batched Protenix-Tiny v0.5.0 call ONLY for consensus arms (24 complexes/wave, ~45s total!)
        pxt_res = {}
        if pxt_items:
            dedup_pxt = list({k: (k, t, s) for k, t, s in pxt_items}.values())
            pxt_res = orc.score_protenix_batch(
                dedup_pxt, assets, p5_dir / "waves_pxt" / f"w{wave:02d}",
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

            if deltas and arm_meta[(t, arm)]["is_2stage"] and wave == 2:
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
            pxt_tag = f" pxtC={best.get('pxt_contact_prob')}" if use_pxt else ""
            print(
                f"  [{t:8s} | {arm:20s} w{wave:02d} {'PKT' if use_pkt else 'BLD'}{'+TPL' if use_tpl else ''}{'+PXT' if use_pxt else ''}] N={len(st['evaluated']):3d} "
                f"top3={top3_m:.3f} best={best['total_score']:.3f} (pktIP={best.get('pocket_ipsae')} AffP={best.get('aff_prob'):.3f} "
                f"AffV={best.get('aff_val'):+.2f}{pxt_tag} QED={best['qed']:.2f} SA={best['ertl_sa']:.2f} 3D={best.get('geom_pb_pass')}) LOO={st['_last_loo_r2']}",
                flush=True,
            )

        out_save = {f"{t}:{a}": {k: v for k, v in st.items() if k not in ("seen", "seen_blind")} for (t, a), st in runs.items()}
        tmp = prog_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(out_save, indent=2))
        tmp.replace(prog_path)
        print(f"  [v4.4 WAVE {wave:02d} DONE in {time.monotonic()-tw:.0f}s]", flush=True)


def build_p5_eval_items(p5_dir: Path, assets: dict[str, dict]) -> list[dict]:
    prog = json.loads((p5_dir / "search_progress_v44.json").read_text())
    items = []
    targets = list(dict.fromkeys(t for t, *_ in P5_ARMS))
    for t in targets:
        items.append({"key": f"crystal_{t}", "target": t, "arm": "crystal", "budget": 0, "rank": 0, "smi": assets[t]["ref_smi"], "use_tpl": False})
        if t == "3zmefull":
            items.append({"key": f"crystal_{t}_tpl", "target": t, "arm": "crystal_tpl", "budget": 0, "rank": 0, "smi": assets[t]["ref_smi"], "use_tpl": True})
        if t in p4.DBMOL_TOP3:
            for rk, smi in enumerate(p4.DBMOL_TOP3[t], 1):
                items.append({"key": f"{t}_dbmol_top{rk}", "target": t, "arm": "dbmol_arxiv2607", "budget": 2048, "rank": rk, "smi": smi, "use_tpl": (t == "3zmefull")})
    for t, arm, *_ in P5_ARMS:
        k = f"{t}:{arm}"
        if k not in prog:
            continue
        ev = prog[k]["evaluated"]
        use_tpl = bool(prog[k].get("use_template", False))
        for cw in P5_CHECKPOINTS:
            sub = [e for e in ev if e["wave"] <= cw]
            if not sub or max(e["wave"] for e in sub) < cw:
                continue
            blind_sub = [e for e in sub if not e.get("used_pkt", False)]
            pool = blind_sub if blind_sub else sub
            topk = p2.select_top_k_diverse(pool, k=3, max_tan=0.65)
            b_n = (cw + 1) * 12
            for rk, ent in enumerate(topk, 1):
                items.append({"key": f"{t}_{arm}_N{b_n}_top{rk}", "target": t, "arm": f"{arm}_N{b_n}", "budget": b_n, "rank": rk, "smi": ent["smi"], "use_tpl": use_tpl})
    return items


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["search_gpu", "eval_boltz", "eval_protenix", "eval_gnina", "finalize"], required=True)
    ap.add_argument("--p5-dir", type=Path, required=True)
    ap.add_argument("--shared-cache", type=Path, required=True)
    ap.add_argument("--zinc", type=Path, required=True)
    ap.add_argument("--fix-dirs", type=str, required=True)
    ap.add_argument("--n-waves", type=int, default=8)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    if args.mode == "search_gpu":
        run_v44_search(args.p5_dir, args.shared_cache, args.zinc, args.fix_dirs, n_waves=args.n_waves)
        return

    targets = list(dict.fromkeys(t for t, *_ in P5_ARMS))
    assets = p4.load_assets(args.fix_dirs, targets)
    items = build_p5_eval_items(args.p5_dir, assets)
    ho_bz = args.shared_cache / "heldout_blind_hf_cache"
    ho_px = args.shared_cache / "heldout_protenix_base_cache"
    ho_gn = args.shared_cache / "heldout_gnina_2s_cache"

    if args.mode == "eval_boltz":
        bz_items = list(dict.fromkeys((it["target"], it["smi"], False, it["use_tpl"]) for it in items))
        print(f"[P5 EVAL BOLTZ] 2-seed blind HF Boltz-2 on {len(bz_items)} unique items...", flush=True)
        for sd in (42, 101):
            orc.score_boltz_mixed_batch(
                bz_items, assets, ho_bz, args.p5_dir / "heldout_bz", f"p5_hf_s{sd}",
                recycles=3, steps=50, seed=sd, write_pae=True,
            )
    elif args.mode == "eval_protenix":
        uniq_px = [(it["key"], it["target"], it["smi"]) for it in items if not it["key"].endswith("_tpl")]
        all_px = {}
        CHUNK = 24
        for ci in range(0, len(uniq_px), CHUNK):
            chunk = uniq_px[ci:ci + CHUNK]
            res = orc.score_protenix_batch(
                chunk, assets, args.p5_dir / f"heldout_px_c{ci}",
                model_name="protenix_base_default_v1.0.0", cycles=4, steps=25, seed=17, cache_dir=ho_px,
            )
            all_px.update(res)
            (args.p5_dir / "eval_protenix_v44.json").write_text(json.dumps(all_px, indent=2))
        print(f"[P5 EVAL PROTENIX] DONE {len(all_px)} complexes", flush=True)
    elif args.mode == "eval_gnina":
        uniq_gn = [it for it in items if not it["key"].endswith("_tpl")]
        tasks = [(it["key"], it["target"], it["smi"], assets[it["target"]]["pdb"], assets[it["target"]]["sdf"], str(ho_gn), str(orc.GNINA_BIN)) for it in uniq_gn]
        out = {}
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            for key, res in ex.map(p2._dock_one_gnina_2seed, tasks):
                out[key] = res
        (args.p5_dir / "eval_gnina_v44.json").write_text(json.dumps(out, indent=2))
        print(f"[P5 EVAL GNINA] DONE {len(out)} complexes", flush=True)
    elif args.mode == "finalize":
        px_map = json.loads((args.p5_dir / "eval_protenix_v44.json").read_text()) if (args.p5_dir / "eval_protenix_v44.json").exists() else {}
        gn_map = json.loads((args.p5_dir / "eval_gnina_v44.json").read_text()) if (args.p5_dir / "eval_gnina_v44.json").exists() else {}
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
            base_k = it["key"][:-4] if it["key"].endswith("_tpl") else it["key"]
            rows.append({
                **it, **prof, "tan_to_crystal": tan_c,
                "blind_ipsae": _m("ipsae"), "blind_pkt_ipsae": _m("pocket_ipsae"),
                "blind_aff_prob": _m("aff_prob"), "blind_aff_val": _m("aff_val"),
                "blind_in_pkt_frac": _m("in_pocket_atom_frac"),
                "blind_pb_pass_rate": round(sum(1 for r in oks if r.get("geom_pb_pass")) / max(1, len(oks)), 2) if oks else None,
                **px_map.get(base_k, {}), **gn_map.get(base_k, {}),
            })
        out_p = args.p5_dir / "phase5_v44_consensus_3seed_final.json"
        out_p.write_text(json.dumps({"targets": targets, "evaluations": rows}, indent=2))
        for t in targets:
            print(f"\n--- PHASE 5 v4.4 SUMMARY: {t.upper()} ---")
            for arm in list(dict.fromkeys(r["arm"] for r in rows if r["target"] == t)):
                sub = [r for r in rows if r["target"] == t and r["arm"] == arm]
                def av(f):
                    vs = [r[f] for r in sub if r.get(f) is not None]
                    return statistics.mean(vs) if vs else float("nan")
                print(f"  {arm:28s} | ipSAE={av('blind_ipsae'):5.3f} AffP={av('blind_aff_prob'):5.3f} AffV={av('blind_aff_val'):+5.2f} inPkt={av('blind_in_pkt_frac'):4.2f} | pxC={av('px_contact_prob'):5.3f} | Vina={av('vina_2s_mean'):+6.2f} CNN={av('cnn_score_2s'):5.3f} | QED={av('qed'):4.2f} SA={av('ertl_sa'):4.2f} PB={av('blind_pb_pass_rate'):4.2f}")
        print(f"\nSaved -> {out_p}", flush=True)


if __name__ == "__main__":
    main()

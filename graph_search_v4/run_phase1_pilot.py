"""Phase 1 Controlled Pilot (v4): Folding-First Surrogate Graph Optimization vs. Published Baselines.

Directly tests FOUR critical scientific questions on BRD4 (127 aa) and 4ZZN (338 aa kinase) under
an IDENTICAL folding-oracle budget (B = 80 Boltz-2 calls per arm = 16 init + 4 active waves x 16)
with ZERO Vina/GNINA used anywhere during optimization:

  1. `molpal_vs`           — Published MolPAL-GP Active Virtual Screening (10k zero-leakage ZINC250k)
  2. `graph_ga`            — Published Jensen (2019) Graph GA directly on pocket-conditioned Boltz-2
  3. `gpbo_graphga_pkt`    — Our Gray-Box Multi-Output Tanimoto-GP-BO + GraphGA (pocket-conditioned Boltz-2)
  4. `gpbo_graphga_blind`  — Exact same GP-BO + GraphGA on BLIND Boltz-2 + explicit 3D pocket occupancy gate
  5. `gpbo_graphga_benz`   — Pure ab initio GP-BO + GraphGA starting strictly from `benzene` (zero ZINC seeds!)

Strict Independent Post-Optimization Evaluation (ALL arms + Crystal references evaluated identically):
  - **2-Seed UNCONSTRAINED BLIND High-Fidelity Boltz-2** (`seeds 42 & 101`, `3 rec / 50 steps`,
    `--affinity_mw_correction`, pocket constraints COMPLETELY STRIPPED!) -> mean/SD `ipSAE`,
    `pocket_ipSAE`, `ipTM`, `AffProb`, `AffVal`, `in_pocket_atom_frac`, `PktJacc vs crystal`,
    and **PoseBusters-grade 3D geometry** (`bond err`, `angle err`, `arom planarity`, `vdW clashes`).
  - **Completely Unseen 3rd Structural Oracle: `Protenix Base v1.0.0`** (`seed=17, 4 rec / 25 steps`).
  - **Completely Unseen Physics Oracle: 2-Seed `GNINA`** (`Vina` + `CNNscore`, NEVER seen in search!).
  - **Cross-Target Pocket Selectivity Check:** Fold top `BRD4` hits against `4ZZN` and top `4ZZN` hits
    against `BRD4` (blind Boltz-2) to rule out promiscuous universal binders!
"""
from __future__ import annotations

import json
import os
import random
import statistics
import sys
import time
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

WORK = Path(os.environ.get("V4_WORK", "/workspace/v4_phase1"))
FIX = Path(os.environ.get("V4_FIX", "/workspace/fixtures"))
ZINC_POOL_PATH = Path(os.environ.get("V4_ZINC", "/workspace/v4_code/zinc10k_clean_noleak.smi"))

TARGETS = os.environ.get("V4_TARGETS", "brd4,4zzn").split(",")
BATCH_SIZE = int(os.environ.get("V4_BATCH_SIZE", "16"))
N_WAVES = int(os.environ.get("V4_N_WAVES", "4"))  # Wave 0 (16) + 4 active waves (64) = 80 Boltz-2 calls/arm
TOP_K_EVAL = int(os.environ.get("V4_TOP_K_EVAL", "3"))

ARMS = [
    ("molpal_vs",          "molpal",      True,  "zinc"),
    ("graph_ga",           "graph_ga",    True,  "zinc"),
    ("gpbo_graphga_pkt",   "gpbo_ga",     True,  "zinc"),
    ("gpbo_graphga_blind", "gpbo_ga",     False, "zinc"),
    ("gpbo_graphga_benz",  "gpbo_ga",     True,  "benzene"),
]


def build_benzene_init_batch(batch_size: int, seed: int) -> list[str]:
    """Generate a pure ab initio Wave-0 batch strictly from `benzene` + clean legal-graph mutations."""
    rng = random.Random(seed)
    smis = ["c1ccccc1"]
    seen = set(smis)
    # Grow 1..4 clean mutation steps from benzene (zero external library molecules!)
    attempts = 0
    while len(smis) < batch_size and attempts < 800:
        attempts += 1
        parent = rng.choice(smis)
        cand = cv4.mutate_mol(parent, rng, max_atoms=28, require_clean=True, n_steps=rng.choice((1, 2)), max_sa=4.0)
        if cand and cand not in seen:
            seen.add(cand)
            smis.append(cand)
    return smis[:batch_size]


def select_diverse_zinc_init(lib_smis: list[str], lib_x2: np.ndarray, batch_size: int, seed: int) -> list[str]:
    """Pick a deterministic, target-blind, chemically diverse Wave-0 batch from the clean ZINC pool."""
    rng = random.Random(seed)
    idxs = list(range(len(lib_smis)))
    rng.shuffle(idxs)
    chosen_smis = []
    chosen_vecs = []
    for idx in idxs:
        v = lib_x2[idx]
        s = float(v.sum())
        if chosen_vecs:
            if any(float(np.dot(v, pv)) / max(s + float(pv.sum()) - float(np.dot(v, pv)), 1e-8) >= 0.45 for pv in chosen_vecs):
                continue
        chosen_smis.append(lib_smis[idx])
        chosen_vecs.append(v)
        if len(chosen_smis) >= batch_size:
            break
    return chosen_smis


def select_top_k_diverse(evaluated: list[dict], k: int = 3, max_tan: float = 0.65) -> list[dict]:
    ranked = sorted(evaluated, key=lambda e: e["total_score"], reverse=True)
    out, fps = [], []
    for e in ranked:
        m = Chem.MolFromSmiles(e["smi"])
        if m is None:
            continue
        fp = AllChem.GetMorganFingerprintAsBitVect(m, 2, nBits=2048)
        if fps and any(DataStructs.TanimotoSimilarity(fp, f) >= max_tan for f in fps):
            continue
        out.append(e)
        fps.append(fp)
        if len(out) >= k:
            break
    return out


def main() -> None:
    t0_all = time.monotonic()
    WORK.mkdir(exist_ok=True, parents=True)
    bz_cache = WORK / "boltz_cache"
    bz_cache.mkdir(exist_ok=True, parents=True)

    print(
        f"=== V4 PHASE 1 PILOT === targets={TARGETS} arms={len(ARMS)} "
        f"batch={BATCH_SIZE} waves=0..{N_WAVES} (total {(N_WAVES+1)*BATCH_SIZE} calls/arm)",
        flush=True,
    )

    assets = {t: orc.load_target_asset(FIX, t) for t in TARGETS}
    for t, a in assets.items():
        print(f"  [TARGET {t:4s}] seq_len={len(a['sequence'])} pocket_res={len(a['pocket_positions'])} ref={a['ref_smi'][:40]}...", flush=True)

    # Load zero-leakage clean ZINC pool and precompute features ONCE (~1.5s)
    t_lib = time.monotonic()
    lib_smis = [ln.strip() for ln in ZINC_POOL_PATH.read_text().splitlines() if ln.strip()]
    lib_x2, lib_x3 = opt.featurize_smiles_batch(lib_smis)
    lib_mchem = np.array([cv4.medchem_multiplier(s) for s in lib_smis], dtype=np.float64)
    print(f"  [LIBRARY] Loaded {len(lib_smis)} zero-leakage clean drug-like ZINC molecules in {time.monotonic()-t_lib:.1f}s", flush=True)

    # Shared initial Wave-0 pools (target-blind!)
    init_zinc = select_diverse_zinc_init(lib_smis, lib_x2, BATCH_SIZE, seed=20261222)
    init_benz = build_benzene_init_batch(BATCH_SIZE, seed=20261222)

    # State per (target, arm_name)
    runs: dict[tuple[str, str], dict] = {}
    for t in TARGETS:
        for arm_name, algo, use_pkt, init_kind in ARMS:
            runs[(t, arm_name)] = {
                "target": t,
                "arm": arm_name,
                "algo": algo,
                "use_pocket_constraint": use_pkt,
                "init_kind": init_kind,
                "evaluated": [],
                "seen": set(),
                "wave_stats": [],
            }

    # --- LOCKSTEP WAVE LOOP (Batches ALL pocket-conditioned pairs together + ALL blind pairs together!) ---
    for wave in range(0, N_WAVES + 1):
        tw = time.monotonic()
        print(f"\n================ WAVE {wave}/{N_WAVES} ================", flush=True)

        proposals: dict[tuple[str, str], list[str]] = {}
        mixed_items: list[tuple[str, str, bool]] = []

        for t in TARGETS:
            for arm_name, algo, use_pkt, init_kind in ARMS:
                st = runs[(t, arm_name)]
                rng = random.Random(100003 * (wave + 1) + abs(hash(f"{t}:{arm_name}")) % 99991)
                if wave == 0:
                    batch = list(init_zinc) if init_kind == "zinc" else list(init_benz)
                    loo_r2, n_gen = None, len(batch)
                else:
                    if algo == "molpal":
                        batch, loo_r2 = opt.propose_molpal_batch(
                            st["evaluated"], lib_smis, lib_x2, lib_x3, lib_mchem, st["seen"], BATCH_SIZE, rng
                        )
                        n_gen = len(lib_smis)
                    elif algo == "graph_ga":
                        batch = opt.propose_graph_ga_batch(st["evaluated"], st["seen"], BATCH_SIZE, rng)
                        loo_r2, n_gen = None, BATCH_SIZE
                    else:
                        batch, loo_r2, n_gen = opt.propose_gpbo_graphga_batch(
                            st["evaluated"], st["seen"], BATCH_SIZE, rng
                        )
                proposals[(t, arm_name)] = batch
                st["seen"].update(batch)
                st["_last_loo_r2"] = loo_r2
                st["_last_n_gen"] = n_gen
                for smi in batch:
                    mixed_items.append((t, smi, use_pkt))

        # Execute ONLY ONE single batched GPU Boltz-2 call per wave (mixes pkt + blind YAMLs in one pass!)
        mixed_res = orc.score_boltz_mixed_batch(
            list(dict.fromkeys(mixed_items)), assets, bz_cache, WORK / "waves",
            f"w{wave:02d}", recycles=1, steps=20, seed=29, write_pae=False,
        )

        # Record wave results
        for t in TARGETS:
            for arm_name, algo, use_pkt, init_kind in ARMS:
                st = runs[(t, arm_name)]
                wave_scores = []
                for smi in proposals[(t, arm_name)]:
                    bz = mixed_res.get((t, smi, use_pkt), {"status": "failed", "fold_score": 0.0})
                    fs = float(bz.get("fold_score", 0.0))
                    tot, mc, prof = orc.compute_total_objective(fs, smi)
                    entry = {
                        "wave": wave,
                        "smi": smi,
                        "fold_score": fs,
                        "m_chem": mc,
                        "total_score": tot,
                        "iptm": bz.get("iptm", 0.0),
                        "aff_prob": bz.get("aff_prob", 0.0),
                        "aff_val": bz.get("aff_val", 9.0),
                        "in_pocket_atom_frac": bz.get("in_pocket_atom_frac", 0.0),
                        "geom_pb_pass": bz.get("geom_pb_pass", False),
                        "qed": prof.get("qed", 0.0),
                        "ertl_sa": prof.get("ertl_sa", 10.0),
                        "logp": prof.get("logp", 0.0),
                        "rings": prof.get("rings", 0),
                        "atoms": prof.get("atoms", 0),
                    }
                    st["evaluated"].append(entry)
                    wave_scores.append(tot)

                best_all = max(st["evaluated"], key=lambda e: e["total_score"])
                top3_mean = statistics.mean(
                    e["total_score"] for e in sorted(st["evaluated"], key=lambda e: e["total_score"], reverse=True)[:3]
                )
                w_stat = {
                    "wave": wave,
                    "n_eval": len(st["evaluated"]),
                    "wave_mean": round(statistics.mean(wave_scores), 4) if wave_scores else 0.0,
                    "best_total": round(best_all["total_score"], 4),
                    "top3_mean": round(top3_mean, 4),
                    "best_affp": best_all["aff_prob"],
                    "best_affv": best_all["aff_val"],
                    "best_iptm": best_all["iptm"],
                    "best_inpkt": best_all["in_pocket_atom_frac"],
                    "best_qed": best_all["qed"],
                    "best_sa": best_all["ertl_sa"],
                    "gp_loo_r2": st["_last_loo_r2"],
                }
                st["wave_stats"].append(w_stat)
                print(
                    f"  [{t:4s} | {arm_name:19s} w{wave}] N={w_stat['n_eval']:2d} "
                    f"top3={w_stat['top3_mean']:.3f} best={w_stat['best_total']:.3f} "
                    f"(AffP={best_all['aff_prob']:.3f} AffV={best_all['aff_val']:+.2f} ipTM={best_all['iptm']:.3f} "
                    f"inPkt={best_all['in_pocket_atom_frac']:.2f} QED={best_all['qed']:.2f} SA={best_all['ertl_sa']:.2f} "
                    f"R={best_all['rings']} 3D={best_all['geom_pb_pass']}) LOO_R2={st['_last_loo_r2']}",
                    flush=True,
                )

        # Save intermediate checkpoint after every wave
        ckpt_out = {f"{t}:{arm}": {k: v for k, v in st.items() if k != "seen"} for (t, arm), st in runs.items()}
        (WORK / "phase1_search_progress.json").write_text(json.dumps(ckpt_out, indent=2))
        print(f"  [WAVE {wave} DONE in {time.monotonic()-tw:.0f}s]", flush=True)

    # --- STRICT INDEPENDENT BLIND 3-ORACLE + POSEBUSTERS + SELECTIVITY EVALUATION ---
    print("\n================ STRICT BLIND 3-ORACLE + SELECTIVITY EVALUATION ================", flush=True)
    eval_items: list[dict] = []

    # 1. Crystal references
    for t in TARGETS:
        eval_items.append({
            "key": f"crystal_{t}",
            "target": t,
            "arm": "crystal",
            "rank": 0,
            "smi": assets[t]["ref_smi"],
            "is_cross_target": False,
            "design_target": t,
        })

    # 2. Top-K diverse winners per (target, arm)
    top1_by_target_arm: dict[tuple[str, str], str] = {}
    for t in TARGETS:
        for arm_name, _, _, _ in ARMS:
            st = runs[(t, arm_name)]
            topk = select_top_k_diverse(st["evaluated"], k=TOP_K_EVAL, max_tan=0.65)
            for rk, ent in enumerate(topk, 1):
                if rk == 1:
                    top1_by_target_arm[(t, arm_name)] = ent["smi"]
                eval_items.append({
                    "key": f"{t}_{arm_name}_top{rk}",
                    "target": t,
                    "arm": arm_name,
                    "rank": rk,
                    "smi": ent["smi"],
                    "search_total_score": ent["total_score"],
                    "search_fold_score": ent["fold_score"],
                    "is_cross_target": False,
                    "design_target": t,
                })

    # 3. Cross-target selectivity pairs (evaluate top-1 winner of each arm on the OTHER target(s)!)
    if len(TARGETS) >= 2:
        for t_des in TARGETS:
            for t_other in TARGETS:
                if t_other == t_des:
                    continue
                for arm_name, _, _, _ in ARMS:
                    smi = top1_by_target_arm.get((t_des, arm_name))
                    if smi:
                        eval_items.append({
                            "key": f"xtarget_{t_des}_to_{t_other}_{arm_name}",
                            "target": t_other,
                            "arm": arm_name,
                            "rank": 1,
                            "smi": smi,
                            "is_cross_target": True,
                            "design_target": t_des,
                        })

    # A. 2-Seed UNCONSTRAINED BLIND High-Fidelity Boltz-2 (seeds 42 & 101, 3 rec / 50 steps, NO pocket constraints!)
    bz_pairs_all = list(dict.fromkeys((it["target"], it["smi"]) for it in eval_items))
    ho_cache = WORK / "heldout_blind_cache"
    bz_s42 = orc.score_boltz_batch(
        bz_pairs_all, assets, ho_cache, WORK / "heldout", "blind_hf",
        use_pocket_constraint=False, recycles=3, steps=50, seed=42, write_pae=True,
    )
    bz_s101 = orc.score_boltz_batch(
        bz_pairs_all, assets, ho_cache, WORK / "heldout", "blind_hf",
        use_pocket_constraint=False, recycles=3, steps=50, seed=101, write_pae=True,
    )

    # Crystal blind contact sets for PktJacc
    ref_contacts: dict[str, set[str]] = {}
    for t in TARGETS:
        rsmi = assets[t]["ref_smi"]
        c1 = set(bz_s42.get((t, rsmi), {}).get("contacts", []))
        c2 = set(bz_s101.get((t, rsmi), {}).get("contacts", []))
        ref_contacts[t] = c1 | c2

    # B. Unseen Protenix Base v1.0.0 on all on-target items + crystals
    on_target_items = [it for it in eval_items if not it["is_cross_target"]]
    px_map = orc.score_protenix_batch(
        [(it["key"], it["target"], it["smi"]) for it in on_target_items],
        assets, WORK / "heldout" / "protenix_base",
        model_name="protenix_base_default_v1.0.0", cycles=4, steps=25, seed=17,
    )

    # C. Unseen 2-Seed GNINA (Vina + CNNscore) on all on-target items + crystals
    gn_map = orc.score_gnina_2seed_heldout(
        [(it["key"], it["target"], it["smi"]) for it in on_target_items],
        assets, WORK / "heldout" / "gnina_2s", cpus=8,
    )

    # Assemble full enriched results table
    final_rows = []
    for it in eval_items:
        t, smi = it["target"], it["smi"]
        r1 = bz_s42.get((t, smi), {})
        r2 = bz_s101.get((t, smi), {})
        oks = [r for r in (r1, r2) if r.get("status") == "ok"]
        prof = cv4.medchem_profile(smi)
        m = Chem.MolFromSmiles(smi)
        fp = AllChem.GetMorganFingerprintAsBitVect(m, 2, nBits=2048) if m is not None else None
        tan_crys = round(float(DataStructs.TanimotoSimilarity(fp, assets[t]["ref_fp"])), 4) if fp is not None else 0.0

        rset = ref_contacts.get(t, set())
        jaccs = [
            len(set(r.get("contacts", [])) & rset) / max(1, len(set(r.get("contacts", [])) | rset))
            for r in oks
        ] if rset else [0.0]

        def _mean(field):
            vals = [float(r[field]) for r in oks if r.get(field) is not None]
            return round(statistics.mean(vals), 4) if vals else None

        row = {
            **it,
            **prof,
            "tan_to_crystal": tan_crys,
            "blind_ipsae": _mean("ipsae"),
            "blind_pkt_ipsae": _mean("pocket_ipsae"),
            "blind_iptm": _mean("iptm"),
            "blind_aff_prob": _mean("aff_prob"),
            "blind_aff_val": _mean("aff_val"),
            "blind_in_pkt_frac": _mean("in_pocket_atom_frac"),
            "blind_pkt_jacc": round(statistics.mean(jaccs), 4) if jaccs else 0.0,
            "blind_pb_pass_rate": round(sum(1 for r in oks if r.get("geom_pb_pass")) / max(1, len(oks)), 2),
            "blind_max_bond_err": _mean("max_bond_err_A"),
            "blind_max_ang_err": _mean("max_angle_err_deg"),
            "blind_vdw_clashes": _mean("n_pl_vdw_clashes"),
            **px_map.get(it["key"], {}),
            **gn_map.get(it["key"], {}),
        }
        final_rows.append(row)
        if not it["is_cross_target"]:
            print(
                f"  [EVAL] {t:4s} {it['arm']:19s} #{it['rank']} | "
                f"ipSAE={row['blind_ipsae']} pktIP={row['blind_pkt_ipsae']} AffP={row['blind_aff_prob']} "
                f"AffV={row['blind_aff_val']} inPkt={row['blind_in_pkt_frac']} PktJ={row['blind_pkt_jacc']} | "
                f"pxTM={row.get('px_iptm')} pxC={row.get('px_contact_prob')} | "
                f"Vina={row.get('vina_2s_mean')} CNN={row.get('cnn_score_2s')} | "
                f"QED={row['qed']:.2f} SA={row['ertl_sa']:.2f} R={row['rings']} PB3D={row['blind_pb_pass_rate']} Cln={row['pains_brenk_ok']}",
                flush=True,
            )

    out_path = WORK / "phase1_pilot_full_results.json"
    out_path.write_text(json.dumps({
        "config": {"targets": TARGETS, "batch_size": BATCH_SIZE, "n_waves": N_WAVES, "calls_per_arm": (N_WAVES + 1) * BATCH_SIZE},
        "elapsed_s": round(time.monotonic() - t0_all, 1),
        "wave_trajectories": {f"{t}:{arm}": st["wave_stats"] for (t, arm), st in runs.items()},
        "evaluations": final_rows,
    }, indent=2))
    (WORK / "PHASE1_DONE.txt").write_text(f"DONE in {time.monotonic()-t0_all:.1f}s\n")
    print(f"\n=== V4 PHASE 1 PILOT COMPLETE in {time.monotonic()-t0_all:.0f}s -> {out_path} ===", flush=True)


if __name__ == "__main__":
    main()

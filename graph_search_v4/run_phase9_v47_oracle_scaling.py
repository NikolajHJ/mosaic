"""Phase 9 (v4.7): Direct Same-Model Oracle-Fidelity Scaling Proof & Template-Free MSA Consensus / BRICS-GPBO.

Scientific goals:
  1. **Direct Same-Model Oracle-Quality Scaling Proof (Core Thesis Hypothesis):**
     Hold the EXACT same black-box discrete optimizer (`v4.6` Portfolio + BRICS GP-BO, `N = 108`
     with Wave-8 2-seed confirmation, ZERO Vina, identical Wave-0 ZINC anchors) completely fixed
     on three strict `2026-12-16` post-cutoff targets (`21er` Hsp90a, `9tht` NUDT5, `36en` KRas
     Switch-II) and swap ONLY oracle folding accuracy within the same model architecture:
       - `pxbase_nomsa`: Single-sequence `Protenix-Base v1.0.0` (`pLDDT ~ 38`, weak unfolded oracle)
       - `pxbase_msa`:   MSA-folded `Protenix-Base v1.0.0` (`pLDDT ~ 93`, identical weights & budget,
                         with v4.7 3D `px_in_pocket_frac` gating!)
     Evaluating both under completely unseen held-out 2-seed blind HF `Boltz-2` and unseen 2-seed
     `GNINA` proves causally that better folding oracles immediately yield better ligands.

  2. **Template-Free Sequence-Only MSA Flagship (`v47_boltz_msa`) & Upgraded Pure `BRICS-GPBO` (`v47_brics_msa`):**
     Tests whether real ligand-free protein MSAs (`msa: {t}.a3m`, ZERO experimental crystal
     coordinates even on `9THT`!) + 3D `px_in_pocket_frac`-gated `Protenix-Tiny-MSA` consensus +
     guaranteed `n_global_min` portfolio scaffold hops cure `v4.6 brics_gpbo`'s `36EN`/`9THT`
     weaknesses while preserving 100% reaction-constrained synthesizability (`SA ~ 1.8–2.5`).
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

P9_TARGETS = ["21er", "9tht", "36en"]
DIAG_TARGETS = ["21er", "9o0z", "9tht", "36en"]
# (arm_name, oracle_mode, is_hybrid_union)
# oracle_mode in {"pxbase_nomsa", "pxbase_msa", "boltz_msa_cons", "boltz_pxbase_msa_cons"}
P9_ARMS = [
    ("pxbase_nomsa", "pxbase_nomsa", True),
    ("pxbase_msa", "pxbase_msa", True),
    ("v47_boltz_msa", "boltz_msa_cons", True),
    ("v47_brics_msa", "boltz_msa_cons", False),
    ("v48_dual_msa", "boltz_pxbase_msa_cons", True),
    ("v49_comp_dual", "boltz_pxbase_msa_cons", True),
    ("v49_brics_dual", "boltz_pxbase_msa_cons", False),
    # v4.10: 100% compute-matched, oracle-matched ablation & baseline suite (gate_floor=0.15, exact MC DualGP, fixed KB)
    ("molpal_dual_v410", "boltz_pxbase_msa_v410", False),
    ("ga_dual_v410", "boltz_pxbase_msa_v410", False),
    ("v410_1gp_dual", "boltz_pxbase_msa_v410", True),
    ("v410_comp_dual", "boltz_pxbase_msa_v410", True),
    ("v410_brics_dual", "boltz_pxbase_msa_v410", False),
    # v4.11: Multi-oracle Pareto parent breeding + LOO-adaptive DualGP/1-GP + Phase 12A 0-FP guards
    ("v411_pareto_comp", "boltz_pxbase_msa_v410", True),
    ("v411_pareto_brics", "boltz_pxbase_msa_v410", False),
    # v4.12: Parsimonious 1-GP Pure BRICS + Pareto parent breeding (Occam's razor champion)
    ("v412_brics_1gp", "boltz_pxbase_msa_v410", False),
    # v4.13: Clean MedChem-BRICS (BRICS + safe R-group/bioisostere edits only, 0 ring/bond-order mutations) + 7-ring strain guard
    ("v413_medchem_brics", "boltz_pxbase_msa_v410", False),
    ("v413_1gp_clean", "boltz_pxbase_msa_v410", True),
    # v4.14: Adaptive cold-start ZINC exploration (6/12 global hops when best<0.15) + zero-FP S=S / hemithio / bis-exo-5ring guards
    ("v414_medchem_brics", "boltz_pxbase_msa_v410", False),
    ("v414_1gp_clean", "boltz_pxbase_msa_v410", True),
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
    t, arm, omode, is_hybrid, wave, need_pkt_w1, evals, seen, seen_blind, delta, run_seed = task
    lib_smis, lib_x2, lib_x3, lib_xp, lib_mchem = _G_LIB
    batch_size = 12
    # Identical RNG for pxbase_nomsa & pxbase_msa; deterministic SHA-256 seed for v4.10 arms
    seed_arm = "pxbase_shared" if omode.startswith("pxbase_") else arm
    if omode == "boltz_pxbase_msa_v410":
        arm_hash = int(hashlib.sha256(f"v410:{t}:{seed_arm}".encode()).hexdigest()[:8], 16) % 99991
    else:
        arm_hash = abs(hash(f"v47:{t}:{seed_arm}")) % 99991
    rng = random.Random(900001 * (wave + 1) + 10007 * int(run_seed) + arm_hash)
    # Adaptive blind-first entry (only applicable to Boltz-2 arms; Protenix is always blind)
    is_bz = omode in ("boltz_msa_cons", "boltz_pxbase_msa_cons", "boltz_pxbase_msa_v410")
    use_pkt = bool(is_bz and wave == 1 and need_pkt_w1)
    use_comp = arm.startswith("v49_") or arm in ("v410_comp_dual", "v410_brics_dual", "v411_pareto_comp", "v411_pareto_brics")
    use_adapt = arm.startswith("v411_")
    use_pareto = arm.startswith("v411_") or arm.startswith("v412_") or arm.startswith("v413_") or arm.startswith("v414_")
    use_rgroup = arm in ("v413_medchem_brics", "v414_medchem_brics")
    use_cold_adapt = (arm == "v414_medchem_brics")
    brics_max_sa = 3.5 if use_rgroup else 3.3
    g_floor = 0.15 if omode == "boltz_pxbase_msa_v410" else 0.35
    n_gmin = 4 if len(evals) < 60 else 2

    if wave == 0:
        batch = p3.select_clustered_zinc_init(lib_smis, lib_x2, batch_size=batch_size, n_anchors=4, seed=20261224 + int(run_seed) * 131)
        return (t, arm), batch, False, None

    if wave == 2 and is_bz and need_pkt_w1:
        elites = p2.select_top_k_diverse(evals, k=3, max_tan=0.65)
        cal_smis = [e["smi"] for e in elites]
        rem = batch_size - len(cal_smis)
        if arm == "molpal_dual_v410":
            new_batch, loo_r2 = opt.propose_molpal_batch(evals, lib_smis, lib_x2, lib_x3, lib_xp, lib_mchem, seen, rem, rng)
        elif arm == "ga_dual_v410":
            new_batch, loo_r2 = opt.propose_graph_ga_batch(evals, seen, rem, rng), None
        elif is_hybrid:
            new_batch, loo_r2, _ = opt.propose_gpbo_union_batch(
                evals, lib_smis, lib_x2, lib_x3, lib_xp, lib_mchem,
                seen, rem, rng, use_brics=True, brics_target=260, n_global_min=min(3, rem // 2),
                composite_dual=use_comp, adaptive_dual=use_adapt, pareto_parents=use_pareto, gate_floor=g_floor,
            )
        else:
            w2_blind_best = max((float(e.get("total_score", 0.0)) for e in evals if not e.get("used_pkt", False)), default=0.0)
            w2_ng = min(5 if (use_cold_adapt and w2_blind_best < 0.15) else 3, rem // 2)
            new_batch, loo_r2, _ = opt.propose_brics_gpbo_batch(
                evals, lib_smis, lib_x2, lib_x3, lib_xp, lib_mchem,
                seen, rem, rng, n_global_min=w2_ng, max_sa=brics_max_sa,
                composite_dual=use_comp, adaptive_dual=use_adapt, pareto_parents=use_pareto,
                gate_floor=g_floor, rgroup_refine=use_rgroup,
            )
        return (t, arm), cal_smis + new_batch, False, loo_r2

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
            if ec.get("bz_fold_score") is not None:
                ec["bz_fold_score"] = max(0.0, float(ec["bz_fold_score"]) - delta)
            ec["total_score"] = round(ec["fold_score"] * float(e["m_chem"]), 5)
            gp_evals.append(ec)

    s_mask = seen_blind if not use_pkt else seen
    if arm == "molpal_dual_v410":
        batch, loo_r2 = opt.propose_molpal_batch(gp_evals, lib_smis, lib_x2, lib_x3, lib_xp, lib_mchem, s_mask, batch_size, rng)
    elif arm == "ga_dual_v410":
        batch, loo_r2 = opt.propose_graph_ga_batch(gp_evals, s_mask, batch_size, rng), None
    elif is_hybrid:
        batch, loo_r2, _ = opt.propose_gpbo_union_batch(
            gp_evals, lib_smis, lib_x2, lib_x3, lib_xp, lib_mchem,
            s_mask, batch_size, rng, use_brics=True, brics_target=260, n_global_min=n_gmin,
            composite_dual=use_comp, adaptive_dual=use_adapt, pareto_parents=use_pareto, gate_floor=g_floor,
        )
    else:
        best_obs = max((float(e.get("total_score", 0.0)) for e in gp_evals), default=0.0)
        n_g_eff = max(n_gmin, batch_size // 2) if (use_cold_adapt and best_obs < 0.15) else n_gmin
        batch, loo_r2, _ = opt.propose_brics_gpbo_batch(
            gp_evals, lib_smis, lib_x2, lib_x3, lib_xp, lib_mchem,
            s_mask, batch_size, rng, n_global_min=n_g_eff, max_sa=brics_max_sa,
            composite_dual=use_comp, adaptive_dual=use_adapt, pareto_parents=use_pareto,
            gate_floor=g_floor, rgroup_refine=use_rgroup,
        )
    return (t, arm), batch, use_pkt, loo_r2


def run_msa_crystal_diagnostic(p9_dir: Path, shared_cache: Path, fix_dirs: str, msa_dir: Path) -> None:
    """Step 0 (~45s): Test whether sequence-only MSA (zero crystal template!) rescues all 4 2026-12-16 crystals."""
    p9_dir.mkdir(exist_ok=True, parents=True)
    out_p = p9_dir / "crystal_msa_diagnostic_p9.json"
    if out_p.exists():
        print(f"[P9 DIAG] Already exists: {out_p}", flush=True)
        return
    assets = p4.load_assets(fix_dirs, DIAG_TARGETS)
    ho_bz = shared_cache / "heldout_blind_hf_cache"
    pxt_cache = shared_cache / "protenix_tiny_msa_cache"

    print("\n================ [P9 STEP 0] TEMPLATE-FREE MSA CRYSTAL DIAGNOSTIC (4 2026-12-16 PDBs) ================", flush=True)
    bz_items = [(t, assets[t]["ref_smi"], False, False) for t in DIAG_TARGETS]
    bz_msa_s42 = orc.score_boltz_mixed_batch(
        bz_items, assets, ho_bz, p9_dir / "diag_bz_msa", "diag_msa_s42",
        recycles=3, steps=50, seed=42, write_pae=True, msa_dir=msa_dir,
    )
    bz_msa_s101 = orc.score_boltz_mixed_batch(
        bz_items, assets, ho_bz, p9_dir / "diag_bz_msa", "diag_msa_s101",
        recycles=3, steps=50, seed=101, write_pae=True, msa_dir=msa_dir,
    )
    pxt_items = [(f"cryst_{t}", t, assets[t]["ref_smi"]) for t in DIAG_TARGETS]
    pxt_msa = orc.score_protenix_batch(
        pxt_items, assets, p9_dir / "diag_pxt_msa",
        model_name="protenix_tiny_default_v0.5.0", cycles=2, steps=15, seed=17,
        cache_dir=pxt_cache, msa_dir=msa_dir,
    )
    rows = []
    for t in DIAG_TARGETS:
        k = (t, assets[t]["ref_smi"], False, False)
        r1, r2 = bz_msa_s42.get(k, {}), bz_msa_s101.get(k, {})
        pt = pxt_msa.get(f"cryst_{t}", {})
        ip = statistics.mean([x for x in (r1.get("pocket_ipsae"), r2.get("pocket_ipsae")) if x is not None] or [0.0])
        ap = statistics.mean([x for x in (r1.get("aff_prob"), r2.get("aff_prob")) if x is not None] or [0.0])
        av = statistics.mean([x for x in (r1.get("aff_val"), r2.get("aff_val")) if x is not None] or [0.0])
        inp = statistics.mean([x for x in (r1.get("in_pocket_atom_frac"), r2.get("in_pocket_atom_frac")) if x is not None] or [0.0])
        pb = statistics.mean([1.0 if x.get("geom_pb_pass") else 0.0 for x in (r1, r2)])
        rec = {
            "target": t, "bz_msa_ipsae": round(ip, 4), "bz_msa_aff_prob": round(ap, 4),
            "bz_msa_aff_val": round(av, 3), "bz_msa_in_pkt": round(inp, 3), "bz_msa_pb": round(pb, 2),
            "pxt_msa_plddt": pt.get("px_plddt"), "pxt_msa_iptm": pt.get("px_iptm"),
            "pxt_msa_pktIP": pt.get("px_pocket_ipsae"), "pxt_msa_pxC": pt.get("px_contact_prob"),
            "pxt_msa_inPkt": pt.get("px_in_pocket_frac"), "pxt_msa_fold": pt.get("fold_score"),
        }
        rows.append(rec)
        print(
            f"  [DIAG {t:6s}] BZ+MSA(no-tpl): ipSAE={ip:.3f} AffP={ap:.3f} AffV={av:+.2f} inPkt={inp:.2f} PB={pb:.2f} | "
            f"PXT+MSA: pLDDT={pt.get('px_plddt')} ipTM={pt.get('px_iptm')} pktIP={pt.get('px_pocket_ipsae')} pxC={pt.get('px_contact_prob')} inPkt={pt.get('px_in_pocket_frac')}",
            flush=True,
        )
    out_p.write_text(json.dumps({"targets": DIAG_TARGETS, "records": rows}, indent=2))


def run_v47_search(
    p9_dir: Path,
    shared_cache: Path,
    zinc_path: Path,
    fix_dirs: str,
    msa_dir: Path,
    targets: list[str] | None = None,
    arm_filter: set[str] | None = None,
    run_seed: int = 0,
    no_w8_confirm: bool = False,
    n_waves_override: int = 0,
) -> None:
    """Run Phase 9-12 search: Waves 0..7 (N=96) + Wave 8 (either 2-seed elite confirmation OR 9th active search wave when `no_w8_confirm=True`, N=108)."""
    global _G_LIB
    p9_dir.mkdir(exist_ok=True, parents=True)
    t_list = targets if targets else P9_TARGETS
    active_arms = [a for a in P9_ARMS if (arm_filter is None or a[0] in arm_filter)]
    assets = p4.load_assets(fix_dirs, t_list)
    _G_LIB = p3.load_or_build_zinc_features(zinc_path, shared_cache / "zinc10k_feats_v41.npz")

    prog_path = p9_dir / "search_progress_v47.json"
    existing = json.loads(prog_path.read_text()) if prog_path.exists() else {}
    runs = {}
    arm_meta = {}
    for t in t_list:
        for arm, omode, is_hybrid in active_arms:
            arm_meta[(t, arm)] = {"omode": omode, "is_hybrid": is_hybrid}
            k = f"{t}:{arm}"
            if k in existing:
                st = existing[k]
                st["seen"] = {e["smi"] for e in st.get("evaluated", [])}
                st["seen_blind"] = {e["smi"] for e in st.get("evaluated", []) if not e.get("used_pkt", False)}
                runs[(t, arm)] = st
            else:
                runs[(t, arm)] = {
                    "target": t, "arm": arm, "oracle_mode": omode, "is_hybrid": is_hybrid,
                    "need_pkt_w1": False, "evaluated": [], "confirmed_w8": [],
                    "seen": set(), "seen_blind": set(), "pkt_shift_delta": 0.0, "wave_stats": [],
                }

    bz_msa_cache = shared_cache / "boltz_msa_search_pae_cache"
    pxt_msa_cache = shared_cache / "protenix_tiny_msa_cache"
    pxb_nomsa_cache = shared_cache / "protenix_base_search_nomsa_cache"
    pxb_msa_cache = shared_cache / "protenix_base_search_msa_cache"
    batch_size = 12

    n_search_waves = int(n_waves_override) if int(n_waves_override) > 0 else (9 if no_w8_confirm else 8)
    for wave in range(0, n_search_waves):
        if all(any(w["wave"] == wave for w in st["wave_stats"]) for st in runs.values()):
            continue
        tw = time.monotonic()
        print(f"\n================ [v4.7] WAVE {wave}/{n_search_waves - 1} (search N={(wave+1)*batch_size}) ================", flush=True)
        tasks = []
        for (t, arm), st in runs.items():
            if any(w["wave"] == wave for w in st["wave_stats"]):
                continue
            meta = arm_meta[(t, arm)]
            tasks.append((
                t, arm, meta["omode"], meta["is_hybrid"], wave,
                bool(st.get("need_pkt_w1", False)),
                st["evaluated"], st["seen"], st["seen_blind"], float(st.get("pkt_shift_delta", 0.0)), run_seed,
            ))

        t_prop = time.monotonic()
        proposals = {}
        bz_items, pxt_items, pxb_nomsa_items, pxb_msa_items = [], [], [], []
        with ProcessPoolExecutor(max_workers=min(4, max(1, len(tasks)))) as ex:
            for (t, arm), batch, use_pkt, loo_r2 in ex.map(_propose_worker, tasks):
                omode = arm_meta[(t, arm)]["omode"]
                proposals[(t, arm)] = (batch, use_pkt, omode)
                runs[(t, arm)]["_last_loo_r2"] = loo_r2
                for smi in batch:
                    pk = f"{t}_{hashlib.sha256(smi.encode()).hexdigest()[:12]}"
                    if omode == "boltz_msa_cons":
                        bz_items.append((t, smi, use_pkt, False))  # Template-free MSA!
                        pxt_items.append((pk, t, smi))
                    elif omode in ("boltz_pxbase_msa_cons", "boltz_pxbase_msa_v410"):
                        bz_items.append((t, smi, use_pkt, False))  # Template-free MSA!
                        pxb_msa_items.append((pk, t, smi))         # Full Protenix-Base + MSA consensus!
                    elif omode == "pxbase_nomsa":
                        pxb_nomsa_items.append((pk, t, smi))
                    elif omode == "pxbase_msa":
                        pxb_msa_items.append((pk, t, smi))
        print(f"  [PROPOSE 4-PROC] {len(proposals)} arms in {time.monotonic()-t_prop:.1f}s", flush=True)

        # Single batched GPU calls per oracle (zero wasted reloads!)
        bz_res = orc.score_boltz_mixed_batch(
            list(dict.fromkeys(bz_items)), assets, bz_msa_cache, p9_dir / "waves_bz_msa",
            f"v47_w{wave:02d}", recycles=1, steps=20, seed=29, write_pae=True,
            msa_dir=msa_dir, struct_gate=True, strict_ipsae_gate=True, ipsae_ramp=0.50,
        ) if bz_items else {}

        pxt_res = orc.score_protenix_batch(
            list({k: (k, t, s) for k, t, s in pxt_items}.values()), assets,
            p9_dir / "waves_pxt_msa" / f"w{wave:02d}",
            model_name="protenix_tiny_default_v0.5.0", cycles=2, steps=15, seed=17,
            cache_dir=pxt_msa_cache, msa_dir=msa_dir,
        ) if pxt_items else {}

        pxb_nomsa_res = orc.score_protenix_batch(
            list({k: (k, t, s) for k, t, s in pxb_nomsa_items}.values()), assets,
            p9_dir / "waves_pxb_nomsa" / f"w{wave:02d}",
            model_name="protenix_base_default_v1.0.0", cycles=2, steps=15, seed=17,
            cache_dir=pxb_nomsa_cache, msa_dir=None,
        ) if pxb_nomsa_items else {}

        pxb_msa_res = orc.score_protenix_batch(
            list({k: (k, t, s) for k, t, s in pxb_msa_items}.values()), assets,
            p9_dir / "waves_pxb_msa" / f"w{wave:02d}",
            model_name="protenix_base_default_v1.0.0", cycles=2, steps=15, seed=17,
            cache_dir=pxb_msa_cache, msa_dir=msa_dir,
        ) if pxb_msa_items else {}

        for (t, arm), (batch, use_pkt, omode) in proposals.items():
            st = runs[(t, arm)]
            pkt_by_smi = {e["smi"]: e for e in st["evaluated"] if e.get("used_pkt", False)}
            deltas = []
            for smi in batch:
                pk = f"{t}_{hashlib.sha256(smi.encode()).hexdigest()[:12]}"
                if omode in ("boltz_msa_cons", "boltz_pxbase_msa_cons", "boltz_pxbase_msa_v410"):
                    bz = bz_res.get((t, smi, use_pkt, False), {"status": "failed", "fold_score": 0.0})
                    bz_fs = float(bz.get("fold_score", 0.0))
                    pxd = (pxt_res if omode == "boltz_msa_cons" else pxb_msa_res).get(pk, {"px_status": "failed"})
                    pxt_fs = orc.compute_protenix_fold_score(pxd)
                    if omode in ("boltz_pxbase_msa_cons", "boltz_pxbase_msa_v410"):
                        gf = 0.15 if omode == "boltz_pxbase_msa_v410" else 0.35
                        px_gate = gf + (1.0 - gf) * min(1.0, max(0.0, pxt_fs / 0.65))
                        fs = round(float(bz_fs * px_gate), 5)
                    else:
                        fs = orc.compute_consensus_fold_score(bz_fs, pxt_fs)
                    tot, mc, prof = orc.compute_total_objective(fs, smi)
                    entry = {
                        "wave": wave, "used_pkt": use_pkt, "smi": smi,
                        "bz_fold_score": bz_fs, "pxt_fold_score": pxt_fs,
                        "pxt_contact_prob": pxd.get("px_contact_prob"), "pxt_in_pkt": pxd.get("px_in_pocket_frac"),
                        "fold_score": fs, "m_chem": mc, "total_score": tot,
                        "iptm": bz.get("iptm", 0.0), "pocket_ipsae": bz.get("pocket_ipsae"),
                        "aff_prob": bz.get("aff_prob", 0.0), "aff_val": bz.get("aff_val", 9.0),
                        "in_pocket_atom_frac": bz.get("in_pocket_atom_frac", 0.0),
                        "geom_pb_pass": bz.get("geom_pb_pass", False),
                        "qed": prof.get("qed", 0.0), "ertl_sa": prof.get("ertl_sa", 10.0),
                    }
                else:
                    pxd = (pxb_nomsa_res if omode == "pxbase_nomsa" else pxb_msa_res).get(pk, {"px_status": "failed"})
                    fs = orc.compute_protenix_fold_score(pxd)
                    tot, mc, prof = orc.compute_total_objective(fs, smi)
                    entry = {
                        "wave": wave, "used_pkt": False, "smi": smi,
                        "fold_score": fs, "m_chem": mc, "total_score": tot,
                        "px_plddt": pxd.get("px_plddt"), "px_iptm": pxd.get("px_iptm"),
                        "px_pocket_ipsae": pxd.get("px_pocket_ipsae"), "px_contact_prob": pxd.get("px_contact_prob"),
                        "px_in_pocket_frac": pxd.get("px_in_pocket_frac"),
                        "qed": prof.get("qed", 0.0), "ertl_sa": prof.get("ertl_sa", 10.0),
                    }
                st["evaluated"].append(entry)
                st["seen"].add(smi)
                if not use_pkt:
                    st["seen_blind"].add(smi)
                    if smi in pkt_by_smi:
                        deltas.append(float(pkt_by_smi[smi]["fold_score"]) - fs)

            if wave == 0 and omode in ("boltz_msa_cons", "boltz_pxbase_msa_cons", "boltz_pxbase_msa_v410"):
                w0_hits = sum(
                    1 for e in st["evaluated"]
                    if e["wave"] == 0 and e.get("in_pocket_atom_frac", 0.0) >= 0.50 and (e.get("pocket_ipsae") or 0.0) >= 0.10
                )
                st["need_pkt_w1"] = (w0_hits < 3)
                print(f"  [ADAPTIVE ENTRY {t}:{arm}] w0_blind_pocket_hits={w0_hits}/12 -> need_pkt_w1={st['need_pkt_w1']}", flush=True)

            if deltas and wave == 2 and st.get("need_pkt_w1", False):
                st["pkt_shift_delta"] = round(max(0.0, statistics.mean(deltas)), 4)

            blind_only = [e for e in st["evaluated"] if not e.get("used_pkt", False)]
            rank_pool = blind_only if blind_only else st["evaluated"]
            best = max(rank_pool, key=lambda e: e["total_score"])
            top3_m = statistics.mean(e["total_score"] for e in sorted(rank_pool, key=lambda e: e["total_score"], reverse=True)[:3])
            st["wave_stats"].append({
                "wave": wave, "used_pkt": use_pkt, "n_eval": len(st["evaluated"]),
                "best_total": round(best["total_score"], 4), "top3_mean": round(top3_m, 4),
                "gp_loo_r2": st["_last_loo_r2"],
            })
            if omode in ("boltz_msa_cons", "boltz_pxbase_msa_cons", "boltz_pxbase_msa_v410"):
                print(
                    f"  [{t:5s} | {arm:14s} w{wave:02d}] N={len(st['evaluated']):3d} top3={top3_m:.3f} best={best['total_score']:.3f} "
                    f"(pktIP={best.get('pocket_ipsae')} AffP={best.get('aff_prob'):.3f} inPkt={best.get('in_pocket_atom_frac'):.2f} "
                    f"pxtInP={best.get('pxt_in_pkt')} SA={best['ertl_sa']:.2f}) LOO={st['_last_loo_r2']}",
                    flush=True,
                )
            else:
                print(
                    f"  [{t:5s} | {arm:14s} w{wave:02d}] N={len(st['evaluated']):3d} top3={top3_m:.3f} best={best['total_score']:.3f} "
                    f"(pLDDT={best.get('px_plddt')} px_pktIP={best.get('px_pocket_ipsae')} pxC={best.get('px_contact_prob')} "
                    f"pxInP={best.get('px_in_pocket_frac')} SA={best['ertl_sa']:.2f}) LOO={st['_last_loo_r2']}",
                    flush=True,
                )

        out_save = {f"{t}:{a}": {k: v for k, v in st.items() if k not in ("seen", "seen_blind")} for (t, a), st in runs.items()}
        tmp = prog_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(out_save, indent=2))
        tmp.replace(prog_path)
        print(f"  [v4.7 WAVE {wave:02d} DONE in {time.monotonic()-tw:.0f}s]", flush=True)

    # Wave 8: 2-Seed Elite Confirmation (N = 96 -> 108), skipped when Wave 8 was used as an active search wave
    if (not no_w8_confirm) and (not all(len(st.get("confirmed_w8", [])) > 0 for st in runs.values())):
        tw = time.monotonic()
        print("\n================ [v4.7] WAVE 8/8 (2-SEED ELITE CONFIRMATION, N=96->108) ================", flush=True)
        confirm_map = {}
        bz_items, pxt_items, pxb_nomsa_items, pxb_msa_items = [], [], [], []
        for (t, arm), st in runs.items():
            if st.get("confirmed_w8"):
                continue
            omode = arm_meta[(t, arm)]["omode"]
            cands = _select_confirm_candidates(st["evaluated"], k=batch_size)
            confirm_map[(t, arm)] = cands
            for smi in cands:
                pk = f"{t}_{hashlib.sha256(smi.encode()).hexdigest()[:12]}"
                if omode == "boltz_msa_cons":
                    bz_items.append((t, smi, False, False))
                    pxt_items.append((pk, t, smi))
                elif omode in ("boltz_pxbase_msa_cons", "boltz_pxbase_msa_v410"):
                    bz_items.append((t, smi, False, False))
                    pxb_msa_items.append((pk, t, smi))
                elif omode == "pxbase_nomsa":
                    pxb_nomsa_items.append((pk, t, smi))
                elif omode == "pxbase_msa":
                    pxb_msa_items.append((pk, t, smi))

        bz_res2 = orc.score_boltz_mixed_batch(
            list(dict.fromkeys(bz_items)), assets, bz_msa_cache, p9_dir / "waves_bz_msa",
            "v47_w08_confirm_sd73", recycles=1, steps=20, seed=73, write_pae=True,
            msa_dir=msa_dir, struct_gate=True, strict_ipsae_gate=True, ipsae_ramp=0.50,
        ) if bz_items else {}
        pxt_res2 = orc.score_protenix_batch(
            list({k: (k, t, s) for k, t, s in pxt_items}.values()), assets,
            p9_dir / "waves_pxt_msa" / "w08_confirm_sd42",
            model_name="protenix_tiny_default_v0.5.0", cycles=2, steps=15, seed=42,
            cache_dir=pxt_msa_cache, msa_dir=msa_dir,
        ) if pxt_items else {}
        pxb_nomsa_res2 = orc.score_protenix_batch(
            list({k: (k, t, s) for k, t, s in pxb_nomsa_items}.values()), assets,
            p9_dir / "waves_pxb_nomsa" / "w08_confirm_sd42",
            model_name="protenix_base_default_v1.0.0", cycles=2, steps=15, seed=42,
            cache_dir=pxb_nomsa_cache, msa_dir=None,
        ) if pxb_nomsa_items else {}
        pxb_msa_res2 = orc.score_protenix_batch(
            list({k: (k, t, s) for k, t, s in pxb_msa_items}.values()), assets,
            p9_dir / "waves_pxb_msa" / "w08_confirm_sd42",
            model_name="protenix_base_default_v1.0.0", cycles=2, steps=15, seed=42,
            cache_dir=pxb_msa_cache, msa_dir=msa_dir,
        ) if pxb_msa_items else {}

        for (t, arm), cands in confirm_map.items():
            st = runs[(t, arm)]
            omode = arm_meta[(t, arm)]["omode"]
            blind_by_smi = {e["smi"]: e for e in st["evaluated"] if not e.get("used_pkt", False)}
            conf_rows = []
            for smi in cands:
                e1 = blind_by_smi.get(smi) or max((e for e in st["evaluated"] if e["smi"] == smi), key=lambda x: x["total_score"])
                pk = f"{t}_{hashlib.sha256(smi.encode()).hexdigest()[:12]}"
                if omode in ("boltz_msa_cons", "boltz_pxbase_msa_cons", "boltz_pxbase_msa_v410"):
                    bz2 = bz_res2.get((t, smi, False, False), {"status": "failed", "fold_score": 0.0})
                    pxd2 = (pxt_res2 if omode == "boltz_msa_cons" else pxb_msa_res2).get(pk, {"px_status": "failed"})
                    px2_fs = orc.compute_protenix_fold_score(pxd2)
                    if omode in ("boltz_pxbase_msa_cons", "boltz_pxbase_msa_v410"):
                        gf = 0.15 if omode == "boltz_pxbase_msa_v410" else 0.35
                        px_gate2 = gf + (1.0 - gf) * min(1.0, max(0.0, px2_fs / 0.65))
                        fs2 = round(float(float(bz2.get("fold_score", 0.0)) * px_gate2), 5)
                    else:
                        fs2 = orc.compute_consensus_fold_score(float(bz2.get("fold_score", 0.0)), px2_fs)
                else:
                    pxd2 = (pxb_nomsa_res2 if omode == "pxbase_nomsa" else pxb_msa_res2).get(pk, {"px_status": "failed"})
                    fs2 = orc.compute_protenix_fold_score(pxd2)
                tot2, mc, prof = orc.compute_total_objective(fs2, smi)
                tot1 = float(e1["total_score"])
                conf_rows.append({
                    "smi": smi, "total_sd1": tot1, "total_sd2": tot2,
                    "total_score": round(0.5 * (tot1 + tot2), 5),
                    "fold_sd1": float(e1["fold_score"]), "fold_sd2": fs2,
                    "qed": prof.get("qed", 0.0), "ertl_sa": prof.get("ertl_sa", 10.0),
                })
            conf_rows.sort(key=lambda x: x["total_score"], reverse=True)
            st["confirmed_w8"] = conf_rows
            st["wave_stats"].append({
                "wave": 8, "used_pkt": False, "n_eval": len(st["evaluated"]) + len(conf_rows),
                "best_total": round(conf_rows[0]["total_score"], 4),
                "top3_mean": round(statistics.mean(r["total_score"] for r in conf_rows[:3]), 4),
            })
            c0 = conf_rows[0]
            print(f"  [CONFIRM {t:5s} | {arm:14s}] best_2s={c0['total_score']:.3f} (sd1={c0['total_sd1']:.3f} sd2={c0['total_sd2']:.3f} SA={c0['ertl_sa']:.2f})", flush=True)

        out_save = {f"{t}:{a}": {k: v for k, v in st.items() if k not in ("seen", "seen_blind")} for (t, a), st in runs.items()}
        tmp = prog_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(out_save, indent=2))
        tmp.replace(prog_path)
        print(f"  [v4.7 WAVE 08 CONFIRM DONE in {time.monotonic()-tw:.0f}s]", flush=True)


def build_p9_eval_items(
    p9_dir: Path,
    assets: dict[str, dict],
    targets: list[str] | None = None,
    arm_filter: set[str] | None = None,
) -> list[dict]:
    prog = json.loads((p9_dir / "search_progress_v47.json").read_text())
    items = []
    t_list = targets if targets else P9_TARGETS
    active_arms = [a for a in P9_ARMS if (arm_filter is None or a[0] in arm_filter)]
    for t in t_list:
        std_tpl = (t in ("9tht", "9o0z", "3zmefull"))  # Standard Phase 1-8 evaluation protocol for apples-to-apples comparison
        items.append({"key": f"crystal_{t}", "target": t, "arm": "crystal", "budget": 0, "rank": 0, "smi": assets[t]["ref_smi"], "std_tpl": std_tpl})
        for arm, _, _ in active_arms:
            k = f"{t}:{arm}"
            if k not in prog:
                continue
            ev = prog[k]["evaluated"]
            # Wave 7 pre-confirm (N96_1s) + Wave 8 confirmed (N108_2s)
            sub = [e for e in ev if e["wave"] <= 7]
            if sub:
                blind_sub = [e for e in sub if not e.get("used_pkt", False)]
                pool = blind_sub if blind_sub else sub
                for rk, ent in enumerate(p2.select_top_k_diverse(pool, k=3, max_tan=0.65), 1):
                    items.append({"key": f"{t}_{arm}_N96_1s_top{rk}", "target": t, "arm": f"{arm}_N96_1s", "budget": 96, "rank": rk, "smi": ent["smi"], "std_tpl": std_tpl})
            conf = prog[k].get("confirmed_w8", [])
            if conf:
                for rk, ent in enumerate(p2.select_top_k_diverse(conf, k=3, max_tan=0.65), 1):
                    items.append({"key": f"{t}_{arm}_N108_2s_top{rk}", "target": t, "arm": f"{arm}_N108_2s", "budget": 108, "rank": rk, "smi": ent["smi"], "std_tpl": std_tpl})
            elif any(e["wave"] >= 8 for e in ev):
                sub108 = [e for e in ev if e["wave"] <= 8]
                blind_108 = [e for e in sub108 if not e.get("used_pkt", False)]
                pool_108 = blind_108 if blind_108 else sub108
                for rk, ent in enumerate(p2.select_top_k_diverse(pool_108, k=3, max_tan=0.65), 1):
                    items.append({"key": f"{t}_{arm}_N108_1s_top{rk}", "target": t, "arm": f"{arm}_N108_1s", "budget": 108, "rank": rk, "smi": ent["smi"], "std_tpl": std_tpl})
                max_w = max(int(e["wave"]) for e in ev)
                for m_wave in (17, 26, 35):
                    if max_w >= m_wave:
                        n_m = (m_wave + 1) * 12
                        sub_m = [e for e in ev if int(e["wave"]) <= m_wave]
                        blind_m = [e for e in sub_m if not e.get("used_pkt", False)]
                        pool_m = blind_m if blind_m else sub_m
                        for rk, ent in enumerate(p2.select_top_k_diverse(pool_m, k=3, max_tan=0.65), 1):
                            items.append({"key": f"{t}_{arm}_N{n_m}_1s_top{rk}", "target": t, "arm": f"{arm}_N{n_m}_1s", "budget": n_m, "rank": rk, "smi": ent["smi"], "std_tpl": std_tpl})
                if max_w >= 11 and max_w not in (17, 26, 35):
                    n_tot = (max_w + 1) * 12
                    blind_all = [e for e in ev if not e.get("used_pkt", False)]
                    pool_all = blind_all if blind_all else ev
                    for rk, ent in enumerate(p2.select_top_k_diverse(pool_all, k=3, max_tan=0.65), 1):
                        items.append({"key": f"{t}_{arm}_N{n_tot}_1s_top{rk}", "target": t, "arm": f"{arm}_N{n_tot}_1s", "budget": n_tot, "rank": rk, "smi": ent["smi"], "std_tpl": std_tpl})
    return items


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["diag_gpu", "search_gpu", "eval_gpu", "eval_gnina", "finalize"], required=True)
    ap.add_argument("--p9-dir", type=Path, required=True)
    ap.add_argument("--shared-cache", type=Path, required=True)
    ap.add_argument("--zinc", type=Path, required=True)
    ap.add_argument("--fix-dirs", type=str, required=True)
    ap.add_argument("--msa-dir", type=Path, required=True)
    ap.add_argument("--targets", type=str, default=",".join(P9_TARGETS))
    ap.add_argument("--arms", type=str, default="")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-w8-confirm", action="store_true", help="Use Wave 8 as a 9th active search wave (N=108) instead of 2-seed confirmation")
    ap.add_argument("--n-waves", type=int, default=0, help="Optional override for total search waves (e.g. 18 for N=216 budget scaling)")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    t_list = [x.strip() for x in args.targets.split(",") if x.strip()]
    arm_filter = {x.strip() for x in args.arms.split(",") if x.strip()} if args.arms.strip() else None

    if args.mode == "diag_gpu":
        run_msa_crystal_diagnostic(args.p9_dir, args.shared_cache, args.fix_dirs, args.msa_dir)
        return
    if args.mode == "search_gpu":
        run_v47_search(args.p9_dir, args.shared_cache, args.zinc, args.fix_dirs, args.msa_dir, targets=t_list, arm_filter=arm_filter, run_seed=args.seed, no_w8_confirm=args.no_w8_confirm, n_waves_override=args.n_waves)
        return

    assets = p4.load_assets(args.fix_dirs, t_list)
    items = build_p9_eval_items(args.p9_dir, assets, targets=t_list, arm_filter=arm_filter)
    use_v410_eval = bool(arm_filter and all(("v410" in a or "v411" in a or "v412" in a or "v413" in a or "v414" in a) for a in arm_filter))
    ho_bz = args.shared_cache / ("heldout_blind_hf_cache_v410" if use_v410_eval else "heldout_blind_hf_cache")
    ho_px_msa = args.shared_cache / "heldout_protenix_base_msa_v47_cache"
    ho_gn = args.shared_cache / "heldout_gnina_2s_cache"

    if args.mode == "eval_gpu":
        # 1) Standard 2-seed blind HF Boltz-2 (exact Phases 1-8 protocol: single-seq 21er/36en, apo_tpl 9tht)
        bz_std = list(dict.fromkeys((it["target"], it["smi"], False, it["std_tpl"]) for it in items))
        print(f"[P9 EVAL BOLTZ-STD] 2-seed blind HF Boltz-2 on {len(bz_std)} unique items...", flush=True)
        for sd in (42, 101):
            orc.score_boltz_mixed_batch(
                bz_std, assets, ho_bz, args.p9_dir / "heldout_bz_std", f"p9_std_s{sd}",
                recycles=3, steps=50, seed=sd, write_pae=True,
            )
        # 2) Template-free MSA 2-seed blind HF Boltz-2 on ALL items (N96_1s, N108_2s/1s, and crystals!)
        bz_msa = list(dict.fromkeys((it["target"], it["smi"], False, False) for it in items))
        print(f"[P9 EVAL BOLTZ-MSA] 2-seed template-free MSA HF Boltz-2 on {len(bz_msa)} unique items...", flush=True)
        for sd in (42, 101):
            orc.score_boltz_mixed_batch(
                bz_msa, assets, ho_bz, args.p9_dir / "heldout_bz_msa", f"p9_msa_s{sd}",
                recycles=3, steps=50, seed=sd, write_pae=True, msa_dir=args.msa_dir,
            )
        # 3) Unseen MSA-folded Protenix Base v1.0.0 (c4 s25 sd17, with 3D px_in_pocket_frac!)
        uniq_px = [(it["key"], it["target"], it["smi"]) for it in items]
        all_px = {}
        for ci in range(0, len(uniq_px), 24):
            res = orc.score_protenix_batch(
                uniq_px[ci:ci + 24], assets, args.p9_dir / f"heldout_px_msa_c{ci}",
                model_name="protenix_base_default_v1.0.0", cycles=4, steps=25, seed=17,
                cache_dir=ho_px_msa, msa_dir=args.msa_dir,
            )
            all_px.update(res)
            (args.p9_dir / "eval_protenix_msa_v47.json").write_text(json.dumps(all_px, indent=2))
        print(f"[P9 EVAL GPU] DONE {len(bz_std)} Boltz-STD + {len(bz_msa)} Boltz-MSA + {len(all_px)} Protenix-MSA", flush=True)

    elif args.mode == "eval_gnina":
        tasks = [
            (it["key"], it["target"], it["smi"], assets[it["target"]]["pdb"], assets[it["target"]]["sdf"], str(ho_gn), str(orc.GNINA_BIN))
            for it in items
        ]
        out = {}
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            for key, res in ex.map(p2._dock_one_gnina_2seed, tasks):
                out[key] = res
        (args.p9_dir / "eval_gnina_v47.json").write_text(json.dumps(out, indent=2))
        print(f"[P9 EVAL GNINA] DONE {len(out)} complexes", flush=True)

    elif args.mode == "finalize":
        px_map = json.loads((args.p9_dir / "eval_protenix_msa_v47.json").read_text()) if (args.p9_dir / "eval_protenix_msa_v47.json").exists() else {}
        gn_map = json.loads((args.p9_dir / "eval_gnina_v47.json").read_text()) if (args.p9_dir / "eval_gnina_v47.json").exists() else {}
        zinc_set = set(Path(args.zinc).read_text().splitlines())

        def _read_bz(t: str, smi: str, tpl: bool, msa: bool) -> dict:
            ms, tp = ("msa_" if msa else ""), ("tpl_" if tpl else "")
            vals = []
            for sd in (42, 101):
                mt = f"{ms}{tp}blind_r3_s50_sd{sd}"
                cid = f"{t}_{'m' if msa else ''}{'t' if tpl else ''}b_{hashlib.sha256(f'{mt}:{t}:{smi}'.encode()).hexdigest()[:16]}"
                rp = ho_bz / cid / "result.json"
                if rp.exists():
                    d = json.loads(rp.read_text())
                    if d.get("status") == "ok":
                        vals.append(d)
            if not vals:
                return {}
            strains = [float(v["mmff_strain_kcal"]) for v in vals if v.get("mmff_strain_kcal") is not None]
            return {
                "ipsae": round(statistics.mean(v["pocket_ipsae"] for v in vals if v.get("pocket_ipsae") is not None), 4),
                "aff_prob": round(statistics.mean(v["aff_prob"] for v in vals), 4),
                "aff_val": round(statistics.mean(v["aff_val"] for v in vals), 3),
                "in_pkt": round(statistics.mean(v["in_pocket_atom_frac"] for v in vals), 3),
                "pb": round(statistics.mean(1.0 if v.get("geom_pb_pass") else 0.0 for v in vals), 2),
                "strain": round(statistics.mean(strains), 2) if strains else None,
            }

        evals = []
        for it in items:
            t, smi, k = it["target"], it["smi"], it["key"]
            b_std = _read_bz(t, smi, it["std_tpl"], False)
            b_msa = _read_bz(t, smi, False, True)
            px = px_map.get(k, {})
            gn = gn_map.get(k, {})
            prof = cv4.medchem_profile(smi)
            fp = AllChem.GetMorganFingerprintAsBitVect(Chem.MolFromSmiles(smi), 2, nBits=2048)
            sim_cryst = round(float(DataStructs.TanimotoSimilarity(fp, assets[t]["ref_fp"])), 3)
            rec = {
                **it,
                "novel_vs_zinc": smi not in zinc_set,
                "tanimoto_to_crystal": sim_cryst,
                "blind_ipsae": b_std.get("ipsae"), "blind_aff_prob": b_std.get("aff_prob"),
                "blind_aff_val": b_std.get("aff_val"), "in_pocket_atom_frac": b_std.get("in_pkt"),
                "pb_pass_rate": b_std.get("pb"),
                "msa_bz_ipsae": b_msa.get("ipsae"), "msa_bz_aff_prob": b_msa.get("aff_prob"),
                "msa_bz_aff_val": b_msa.get("aff_val"), "msa_bz_in_pkt": b_msa.get("in_pkt"),
                "msa_bz_pb": b_msa.get("pb"), "msa_bz_mmff_strain": b_msa.get("strain"),
                "px_msa_plddt": px.get("px_plddt"), "px_msa_iptm": px.get("px_iptm"),
                "px_msa_pkt_ipsae": px.get("px_pocket_ipsae"), "px_msa_contact_prob": px.get("px_contact_prob"),
                "px_msa_in_pkt": px.get("px_in_pocket_frac"),
                "vina_2s_mean": gn.get("vina_2s_mean"), "cnn_score_2s": gn.get("cnn_score_2s"),
                "qed": prof.get("qed"), "ertl_sa": prof.get("ertl_sa"),
                "logp": prof.get("logp"), "unspec_chiral": prof.get("unspec_chiral"),
                "pains_alerts": prof.get("pains_n"), "brenk_alerts": prof.get("brenk_n"),
            }
            evals.append(rec)

        out_p = args.p9_dir / "phase9_v47_oracle_scaling_final.json"
        out_p.write_text(json.dumps({"targets": t_list, "evaluations": evals}, indent=2))
        print(f"\nSaved {len(evals)} Phase 9 evaluations -> {out_p}")
        for t in t_list:
            print(f"\n=== PHASE 9 (v4.7) SUMMARY: {t.upper()} ===")
            arm_order = ["crystal"] + [f"{a}_{suf}" for a, _, _ in P9_ARMS for suf in ("N96_1s", "N108_2s", "N108_1s")]
            for a in arm_order:
                rs = [r for r in evals if r["target"] == t and r["arm"] == a]
                if not rs:
                    continue
                def m(key):
                    vs = [x[key] for x in rs if x.get(key) is not None]
                    return statistics.mean(vs) if vs else float("nan")
                print(
                    f"  {a:22s} | BZ_std: ipSAE={m('blind_ipsae'):.3f} AffP={m('blind_aff_prob'):.3f} AffV={m('blind_aff_val'):+.2f} inP={m('in_pocket_atom_frac'):.2f} PB={m('pb_pass_rate'):.2f} | "
                    f"BZ_MSA: ipSAE={m('msa_bz_ipsae'):.3f} AffP={m('msa_bz_aff_prob'):.3f} | "
                    f"PX_MSA: pktIP={m('px_msa_pkt_ipsae'):.3f} pxC={m('px_msa_contact_prob'):.3f} inP={m('px_msa_in_pkt'):.2f} | "
                    f"GNINA: Vina={m('vina_2s_mean'):+5.2f} CNN={m('cnn_score_2s'):.3f} | SA={m('ertl_sa'):.2f}"
                )


if __name__ == "__main__":
    main()

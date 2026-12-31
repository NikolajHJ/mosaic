"""Phase 22 (v4.15): Richer Multi-Oracle Combinations INSIDE Active Search with Strictly Held-Out Unseen Judges.

Holds the discrete `MedChem-BRICS` (`v4.14`) optimizer, Wave-0 ZINC anchors, `N = 108` molecule budget
(9 active waves x 12), and deterministic `medchem_multiplier(smi)` strictly fixed while comparing
richer active-search oracle combinations, ALWAYS preserving at least one completely independent
AF3-class co-folding model strictly unseen as a held-out judge and anchoring all scores to the real
experimental crystal ligand:

  - `v415_bz_px`:              Boltz-2 + Protenix-Base (v4.14 baseline; unseen: OpenFold3, Chai-1, GNINA)
  - `v415_bz_px_cfgnina`:      Boltz-2 + Protenix-Base + in-loop template-free Co-Folded GNINA (0 extra GPU s;
                               unseen: OpenFold3, Chai-1, crystal rigid GNINA)
  - `v415_bz_px_of3`:          Boltz-2 + Protenix-Base + OpenFold3 (3 AF3 co-folders on V100/A100;
                               unseen: Chai-1, Co-Folded GNINA, rigid GNINA)
  - `v415_bz_px_of3_cfgnina`:  Boltz-2 + Protenix-Base + OpenFold3 + Co-Folded GNINA (unseen: Chai-1)
  - `v415_bz_px_chai1`:        Boltz-2 + Protenix-Base + Chai-1 (3 AF3 co-folders on A100/L40S;
                               unseen: OpenFold3, Co-Folded GNINA, rigid GNINA)
  - `v415_bz_px_chai1_cfgnina`:Boltz-2 + Protenix-Base + Chai-1 + Co-Folded GNINA (unseen: OpenFold3)
  - `v415_of3_px_noboltz`:     OpenFold3 + Protenix-Base (ZERO Boltz-2!; unseen: Boltz-2+Aff, Chai-1, GNINA)
  - `v415_chai1_px_noboltz`:   Chai-1 + Protenix-Base (ZERO Boltz-2!; unseen: Boltz-2+Aff, OpenFold3, GNINA)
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
import oracles_extra_v4 as oex
import run_phase2_benchmark as p2
import run_phase3_v42 as p3
import run_phase4_v43 as p4

ARM_SPECS: dict[str, dict] = {
    "v415_bz_px": {
        "oracles": ["boltz2", "protenix"],
        "unseen_judges": ["openfold3", "chai1", "cofold_gnina", "rigid_gnina"],
    },
    "v415_bz_px_cfgnina": {
        "oracles": ["boltz2", "protenix", "cofold_gnina"],
        "unseen_judges": ["openfold3", "chai1", "rigid_gnina"],
    },
    "v415_bz_px_of3": {
        "oracles": ["boltz2", "protenix", "openfold3"],
        "unseen_judges": ["chai1", "cofold_gnina", "rigid_gnina"],
    },
    "v415_bz_px_of3_cfgnina": {
        "oracles": ["boltz2", "protenix", "openfold3", "cofold_gnina"],
        "unseen_judges": ["chai1", "rigid_gnina"],
    },
    "v415_bz_px_chai1": {
        "oracles": ["boltz2", "protenix", "chai1"],
        "unseen_judges": ["openfold3", "cofold_gnina", "rigid_gnina"],
    },
    "v415_bz_px_chai1_cfgnina": {
        "oracles": ["boltz2", "protenix", "chai1", "cofold_gnina"],
        "unseen_judges": ["openfold3", "rigid_gnina"],
    },
    "v415_of3_px_noboltz": {
        "oracles": ["openfold3", "protenix"],
        "unseen_judges": ["boltz2", "chai1", "cofold_gnina", "rigid_gnina"],
    },
    "v415_chai1_px_noboltz": {
        "oracles": ["chai1", "protenix"],
        "unseen_judges": ["boltz2", "openfold3", "cofold_gnina", "rigid_gnina"],
    },
    "v416_sym3_af3": {
        "oracles": ["boltz2", "protenix", "openfold3"],
        "unseen_judges": ["chai1", "cofold_gnina", "rigid_gnina"],
    },
    "v416_sym3_chai1": {
        "oracles": ["boltz2", "protenix", "chai1"],
        "unseen_judges": ["openfold3", "cofold_gnina", "rigid_gnina"],
    },
    "v417_mult3_strain": {
        "oracles": ["boltz2", "protenix", "openfold3"],
        "unseen_judges": ["chai1", "cofold_gnina", "rigid_gnina"],
    },
    "v417_mult3_chai1_strain": {
        "oracles": ["boltz2", "protenix", "chai1"],
        "unseen_judges": ["openfold3", "cofold_gnina", "rigid_gnina"],
    },
    "v418_strict3_strain": {
        "oracles": ["boltz2", "protenix", "openfold3"],
        "unseen_judges": ["chai1", "cofold_gnina", "rigid_gnina"],
    },
    "v50_clean_3af3": {
        "oracles": ["boltz2", "protenix", "openfold3"],
        "unseen_judges": ["chai1", "cofold_gnina", "rigid_gnina"],
    },
    "v50_clean_2af3": {
        "oracles": ["boltz2", "protenix"],
        "unseen_judges": ["openfold3", "chai1", "cofold_gnina", "rigid_gnina"],
    },
    "v50_clean_1af3": {
        "oracles": ["boltz2"],
        "unseen_judges": ["protenix", "openfold3", "chai1", "cofold_gnina", "rigid_gnina"],
    },
    "v51_clean_3af3": {
        "oracles": ["boltz2", "protenix", "openfold3"],
        "unseen_judges": ["chai1", "cofold_gnina", "rigid_gnina"],
    },
    "v52_clean_3af3": {
        "oracles": ["boltz2", "protenix", "openfold3"],
        "unseen_judges": ["chai1", "cofold_gnina", "rigid_gnina"],
    },
    "v52_clean_2af3": {
        "oracles": ["boltz2", "protenix"],
        "unseen_judges": ["openfold3", "chai1", "cofold_gnina", "rigid_gnina"],
    },
    "v52_clean_1af3": {
        "oracles": ["boltz2"],
        "unseen_judges": ["protenix", "openfold3", "chai1", "cofold_gnina", "rigid_gnina"],
    },
    "v53_clean_3af3": {
        "oracles": ["boltz2", "protenix", "openfold3"],
        "unseen_judges": ["chai1", "cofold_gnina", "rigid_gnina"],
    },
    "v53_clean_2af3": {
        "oracles": ["boltz2", "protenix"],
        "unseen_judges": ["openfold3", "chai1", "cofold_gnina", "rigid_gnina"],
    },
    "v53_clean_1af3": {
        "oracles": ["boltz2"],
        "unseen_judges": ["protenix", "openfold3", "chai1", "cofold_gnina", "rigid_gnina"],
    },
}

_G_LIB = None


def fuse_multioracle_score(
    arm: str,
    os_map: dict[str, float],
    clash_both: bool = False,
    mean_strain_kcal: float | None = None,
) -> float:
    """Clean, bounded, smooth multi-oracle fusion tailored to each arm's active oracle set."""
    bz = float(os_map.get("boltz2", 0.0))
    px = float(os_map.get("protenix", 0.0))
    of3 = float(os_map.get("openfold3", 0.0))
    ch = float(os_map.get("chai1", 0.0))
    cfg = float(os_map.get("cofold_gnina", 0.0))

    if arm == "v415_bz_px":
        g_px = 0.15 + 0.85 * min(1.0, max(0.0, px / 0.65))
        return round(bz * g_px, 5)

    if arm == "v415_bz_px_cfgnina":
        g_px = 0.15 + 0.85 * min(1.0, max(0.0, px / 0.65))
        # v4.15.1: pocket-gated & gently weighted physics refinement multiplier (prevents r1/s20 steric jitter
        # from wrecking GP smoothness while still rewarding physically favorable, non-clashing induced-fit poses)
        g_cfg = 0.70 + 0.30 * min(1.0, max(0.0, cfg / 0.75))
        if clash_both:
            g_cfg *= 0.75
        return round(bz * g_px * g_cfg, 5)

    if arm in ("v415_bz_px_of3", "v415_bz_px_of3_cfgnina"):
        g_px = (0.15 + 0.85 * min(1.0, max(0.0, px / 0.65))) ** 0.65
        g_of3 = (0.15 + 0.85 * min(1.0, max(0.0, of3 / 0.65))) ** 0.65
        base = bz * g_px * g_of3
        if arm == "v415_bz_px_of3_cfgnina":
            g_cfg = 0.72 + 0.28 * min(1.0, max(0.0, cfg / 0.75))
            if clash_both:
                g_cfg *= 0.75
            base *= g_cfg
        return round(base, 5)

    if arm in ("v415_bz_px_chai1", "v415_bz_px_chai1_cfgnina"):
        g_px = (0.15 + 0.85 * min(1.0, max(0.0, px / 0.65))) ** 0.65
        g_ch = (0.15 + 0.85 * min(1.0, max(0.0, ch / 0.65))) ** 0.65
        base = bz * g_px * g_ch
        if arm == "v415_bz_px_chai1_cfgnina":
            g_cfg = 0.72 + 0.28 * min(1.0, max(0.0, cfg / 0.75))
            if clash_both:
                g_cfg *= 0.75
            base *= g_cfg
        return round(base, 5)

    if arm == "v415_of3_px_noboltz":
        avg = 0.5 * (of3 + px)
        g_min = 0.20 + 0.80 * min(1.0, max(0.0, min(of3, px) / 0.55))
        return round(avg * g_min, 5)

    if arm == "v415_chai1_px_noboltz":
        avg = 0.5 * (ch + px)
        g_min = 0.20 + 0.80 * min(1.0, max(0.0, min(ch, px) / 0.55))
        return round(avg * g_min, 5)

    if arm in ("v416_sym3_af3", "v416_sym3_chai1"):
        # v4.16: symmetric 2-of-3 / 3-of-3 consensus (eliminates single-oracle veto dead-zones on cryptic pockets
        # while still suppressing single-oracle hallucination) + smooth MMFF94 conformational strain guard
        third = of3 if arm == "v416_sym3_af3" else ch
        s0, s1, s2 = sorted([bz, px, third])
        mean_3 = (s0 + s1 + s2) / 3.0
        g_med = 0.25 + 0.75 * min(1.0, max(0.0, s1 / 0.55))
        g_min = 0.50 + 0.50 * min(1.0, max(0.0, s0 / 0.45))
        g_strain = 1.0
        if mean_strain_kcal is not None and mean_strain_kcal > 25.0:
            g_strain = max(0.55, 1.0 - 0.012 * (float(mean_strain_kcal) - 25.0))
        return round(mean_3 * g_med * g_min * g_strain, 5)

    if arm in ("v417_mult3_strain", "v417_mult3_chai1_strain", "v418_strict3_strain"):
        # v4.17/v4.18: strict multiplicative 3-AF3 gate + MMFF94 strain guard
        # (v4.18 additionally applies strict Dunbrack pocket_ipSAE gating inside PX & OF3 fold scores)
        third = of3 if arm in ("v417_mult3_strain", "v418_strict3_strain") else ch
        g_px = (0.15 + 0.85 * min(1.0, max(0.0, px / 0.65))) ** 0.65
        g_3 = (0.15 + 0.85 * min(1.0, max(0.0, third / 0.65))) ** 0.65
        g_strain = 1.0
        if mean_strain_kcal is not None and mean_strain_kcal > 25.0:
            g_strain = max(0.55, 1.0 - 0.012 * (float(mean_strain_kcal) - 25.0))
        return round(bz * g_px * g_3 * g_strain, 5)

    raise ValueError(f"Unknown arm: {arm}")


def _propose_v415(task: tuple) -> tuple:
    t, arm, wave, need_pkt_w1, evals, seen, seen_blind, delta, run_seed = task
    lib_smis, lib_x2, lib_x3, lib_xp, lib_mchem = _G_LIB
    batch_size = 12
    uses_bz = "boltz2" in ARM_SPECS[arm]["oracles"]
    # Exact same deterministic Wave-0 anchor seed as v4.10-v4.14; per-arm independent search RNG after Wave 0
    arm_hash = int(hashlib.sha256(f"v415:{t}:{arm}".encode()).hexdigest()[:8], 16) % 99991
    rng = random.Random(900001 * (wave + 1) + 10007 * int(run_seed) + arm_hash)

    if wave == 0:
        batch = p3.select_clustered_zinc_init(
            lib_smis, lib_x2, batch_size=batch_size, n_anchors=4, seed=20261224 + int(run_seed) * 131,
        )
        return (t, arm), batch, False, None

    use_pkt = bool(uses_bz and wave == 1 and need_pkt_w1)
    n_gmin = 4 if len(evals) < 60 else 2

    if wave == 2 and uses_bz and need_pkt_w1:
        elites = p2.select_top_k_diverse(evals, k=3, max_tan=0.65)
        cal_smis = [e["smi"] for e in elites]
        rem = batch_size - len(cal_smis)
        w2_blind_best = max((float(e.get("total_score", 0.0)) for e in evals if not e.get("used_pkt", False)), default=0.0)
        w2_ng = min(5 if w2_blind_best < 0.15 else 3, rem // 2)
        new_batch, loo_r2, _ = opt.propose_brics_gpbo_batch(
            evals, lib_smis, lib_x2, lib_x3, lib_xp, lib_mchem,
            seen, rem, rng, n_global_min=w2_ng, max_sa=3.5,
            composite_dual=False, adaptive_dual=False, pareto_parents=True,
            gate_floor=0.15, rgroup_refine=True,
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
            ec["total_score"] = round(ec["fold_score"] * float(e["m_chem"]), 5)
            gp_evals.append(ec)

    s_mask = seen_blind if not use_pkt else seen
    best_obs = max((float(e.get("total_score", 0.0)) for e in gp_evals), default=0.0)
    n_g_eff = max(n_gmin, batch_size // 2) if best_obs < 0.15 else n_gmin
    batch, loo_r2, _ = opt.propose_brics_gpbo_batch(
        gp_evals, lib_smis, lib_x2, lib_x3, lib_xp, lib_mchem,
        s_mask, batch_size, rng, n_global_min=n_g_eff, max_sa=3.5,
        composite_dual=False, adaptive_dual=False, pareto_parents=True,
        gate_floor=0.15, rgroup_refine=True,
    )
    return (t, arm), batch, use_pkt, loo_r2


def run_search_gpu(args: argparse.Namespace, t_list: list[str], arms: list[str]) -> None:
    global _G_LIB
    args.run_dir.mkdir(parents=True, exist_ok=True)
    assets = p4.load_assets(args.fix_dirs, t_list)
    _G_LIB = p3.load_or_build_zinc_features(args.zinc, args.shared_cache / "zinc10k_feats_v41.npz")

    prog_path = args.run_dir / "search_progress_v415.json"
    existing = json.loads(prog_path.read_text()) if prog_path.exists() else {}
    runs = {}
    for t in t_list:
        for arm in arms:
            k = f"{t}:{arm}"
            if k in existing:
                st = existing[k]
                st["seen"] = {e["smi"] for e in st.get("evaluated", [])}
                st["seen_blind"] = {e["smi"] for e in st.get("evaluated", []) if not e.get("used_pkt", False)}
                runs[(t, arm)] = st
            else:
                runs[(t, arm)] = {
                    "target": t, "arm": arm,
                    "active_oracles": ARM_SPECS[arm]["oracles"],
                    "unseen_judges": ARM_SPECS[arm]["unseen_judges"],
                    "need_pkt_w1": False, "evaluated": [],
                    "seen": set(), "seen_blind": set(),
                    "pkt_shift_delta": 0.0, "wave_stats": [],
                }

    bz_cache = args.shared_cache / "boltz_msa_search_pae_cache"
    px_cache = args.shared_cache / "protenix_base_search_msa_cache"
    of3_search_cache = args.shared_cache / "openfold3_search_msa_cache"
    chai_search_cache = args.shared_cache / "chai1_search_msa_cache"
    cfg_cache = args.shared_cache / "cofold_gnina_search_cache"

    for wave in range(0, args.n_waves):
        if all(any(w["wave"] == wave for w in st["wave_stats"]) for st in runs.values()):
            continue
        tw = time.monotonic()
        print(f"\n================ [v4.15] WAVE {wave}/{args.n_waves - 1} (N={(wave + 1) * 12}) ================", flush=True)
        tasks = []
        for (t, arm), st in runs.items():
            if any(w["wave"] == wave for w in st["wave_stats"]):
                continue
            tasks.append((
                t, arm, wave, bool(st.get("need_pkt_w1", False)),
                st["evaluated"], st["seen"], st["seen_blind"],
                float(st.get("pkt_shift_delta", 0.0)), args.seed,
            ))

        proposals = {}
        bz_items, px_items, of3_items, chai_items = [], [], [], []
        need_strain_search = any(a.startswith(("v416_", "v417_", "v418_")) for _, a in runs)
        need_bz_struct = any("cofold_gnina" in ARM_SPECS[a]["oracles"] for _, a in runs) or need_strain_search
        need_px_struct = any("cofold_gnina" in ARM_SPECS[a]["oracles"] for _, a in runs)
        with ProcessPoolExecutor(max_workers=min(4, max(1, len(tasks)))) as ex:
            for (t, arm), batch, use_pkt, loo_r2 in ex.map(_propose_v415, tasks):
                proposals[(t, arm)] = (batch, use_pkt)
                runs[(t, arm)]["_last_loo_r2"] = loo_r2
                orcs = ARM_SPECS[arm]["oracles"]
                for smi in batch:
                    pk = f"{t}_{hashlib.sha256(smi.encode()).hexdigest()[:12]}"
                    if "boltz2" in orcs:
                        bz_items.append((t, smi, use_pkt, False))
                    if "protenix" in orcs:
                        px_items.append((pk, t, smi))
                    if "openfold3" in orcs:
                        of3_items.append((pk, t, smi))
                    if "chai1" in orcs:
                        chai_items.append((pk, t, smi))

        # Batched GPU calls (each active model loads weights ONCE per wave!)
        bz_res = orc.score_boltz_mixed_batch(
            list(dict.fromkeys(bz_items)), assets, bz_cache, args.run_dir / "waves_bz",
            f"v415_w{wave:02d}", recycles=1, steps=20, seed=29, write_pae=True,
            msa_dir=args.msa_dir, struct_gate=True, strict_ipsae_gate=True, ipsae_ramp=0.50,
            require_struct=need_bz_struct,
        ) if bz_items else {}

        px_res = orc.score_protenix_batch(
            list({k: (k, t, s) for k, t, s in px_items}.values()), assets,
            args.run_dir / "waves_px" / f"w{wave:02d}",
            model_name="protenix_base_default_v1.0.0", cycles=2, steps=15, seed=17,
            cache_dir=px_cache, msa_dir=args.msa_dir, require_struct=need_px_struct,
        ) if px_items else {}

        of3_res = oex.score_openfold3_batch(
            list({k: (k, t, s) for k, t, s in of3_items}.values()), assets,
            args.run_dir / "waves_of3" / f"w{wave:02d}",
            cache_dir=of3_search_cache, msa_dir=args.msa_dir,
            recycles=args.of3_search_recycles, diffusion_steps=args.of3_search_steps, seed=17,
            compute_strain=need_strain_search,
        ) if of3_items else {}

        chai_res = oex.score_chai1_batch(
            list({k: (k, t, s) for k, t, s in chai_items}.values()), assets,
            args.run_dir / "waves_chai" / f"w{wave:02d}",
            cache_dir=chai_search_cache,
            trunk_recycles=args.chai_search_recycles, diff_timesteps=args.chai_search_steps, seed=17,
            compute_strain=need_strain_search,
        ) if chai_items else {}

        # Optional in-loop Template-Free Co-Folded GNINA (CPU-only, ~4s/wave across 4 cores!)
        cfg_items = []
        for (t, arm), (batch, use_pkt) in proposals.items():
            orcs = ARM_SPECS[arm]["oracles"]
            if "cofold_gnina" not in orcs:
                continue
            for smi in batch:
                pk = f"{t}_{hashlib.sha256(smi.encode()).hexdigest()[:12]}"
                if "boltz2" in orcs:
                    sp = bz_res.get((t, smi, use_pkt, False), {}).get("struct_path")
                    if sp:
                        cfg_items.append((f"bz|{pk}|{int(use_pkt)}", sp, smi))
                if "protenix" in orcs:
                    sp = px_res.get(pk, {}).get("struct_path")
                    if sp:
                        cfg_items.append((f"px|{pk}", sp, smi))
                if "openfold3" in orcs:
                    sp = of3_res.get(pk, {}).get("struct_path")
                    if sp:
                        cfg_items.append((f"of3|{pk}", sp, smi))
                if "chai1" in orcs:
                    sp = chai_res.get(pk, {}).get("struct_path")
                    if sp:
                        cfg_items.append((f"ch|{pk}", sp, smi))
        cfg_res = oex.score_cofolded_gnina_batch(
            list({k: (k, sp, s) for k, sp, s in cfg_items}.values()),
            args.run_dir / "waves_cfgnina" / f"w{wave:02d}",
            cache_dir=cfg_cache, do_minimize=True, workers=4,
        ) if cfg_items else {}

        # Fuse active oracle signals & record archive
        for (t, arm), (batch, use_pkt) in proposals.items():
            st = runs[(t, arm)]
            orcs = ARM_SPECS[arm]["oracles"]
            pkt_by_smi = {e["smi"]: e for e in st["evaluated"] if e.get("used_pkt", False)}
            deltas = []
            for smi in batch:
                pk = f"{t}_{hashlib.sha256(smi.encode()).hexdigest()[:12]}"
                os_map: dict[str, float] = {}
                bz = bz_res.get((t, smi, use_pkt, False), {}) if "boltz2" in orcs else {}
                pxd = px_res.get(pk, {}) if "protenix" in orcs else {}
                of3d = of3_res.get(pk, {}) if "openfold3" in orcs else {}
                chd = chai_res.get(pk, {}) if "chai1" in orcs else {}
                strict_3 = arm.startswith("v418_")
                if "boltz2" in orcs:
                    os_map["boltz2"] = float(bz.get("fold_score", 0.0))
                if "protenix" in orcs:
                    os_map["protenix"] = orc.compute_protenix_fold_score(pxd, strict_ipsae_gate=strict_3)
                if "openfold3" in orcs:
                    os_map["openfold3"] = oex.compute_openfold3_fold_score(of3d, strict_ipsae_gate=strict_3) if of3d.get("of3_status") == "ok" else 0.0
                if "chai1" in orcs:
                    os_map["chai1"] = float(chd.get("fold_score", 0.0))

                clash_both = False
                cfg_scores, cfg_vinas, cfg_cnns = [], [], []
                if "cofold_gnina" in orcs:
                    tag_inpkt = [
                        (f"bz|{pk}|{int(use_pkt)}", float(bz.get("in_pocket_atom_frac") or 0.0)),
                        (f"px|{pk}", float(pxd.get("px_in_pocket_frac") or 0.0)),
                        (f"of3|{pk}", float(of3d.get("in_pocket_atom_frac") or 0.0)),
                        (f"ch|{pk}", float(chd.get("in_pocket_atom_frac") or 0.0)),
                    ]
                    for tag_k, in_p in tag_inpkt:
                        g = cfg_res.get(tag_k)
                        if g and g.get("ok"):
                            # v4.15.1: pocket-gate Co-Folded GNINA so off-pocket sites (e.g. KRAS GDP site)
                            # can NEVER emit high CNN scores, and prefer locally minimized Vina/CNN with drift guard
                            pkt_w = min(1.0, max(0.0, in_p / 0.60))
                            v_use = float(g["min_vina"]) if g.get("min_vina") is not None else float(g["raw_vina"])
                            c_use = float(g["min_cnn_score"]) if g.get("min_cnn_score") is not None else float(g["raw_cnn_score"])
                            drift = float(g.get("min_rmsd_A") or 0.0)
                            drift_w = 1.0 if drift <= 1.5 else max(0.40, 1.0 - 0.30 * (drift - 1.5))
                            v_norm = min(1.0, max(0.0, (-v_use - 3.0) / 8.0))
                            sc_clean = pkt_w * drift_w * (0.55 * c_use + 0.45 * v_norm)
                            cfg_scores.append(sc_clean)
                            cfg_vinas.append(v_use)
                            cfg_cnns.append(c_use)
                    os_map["cofold_gnina"] = round(statistics.mean(cfg_scores), 5) if cfg_scores else 0.0
                    clash_both = bool(len(cfg_vinas) >= 2 and all(v > -2.0 for v in cfg_vinas))

                mean_strain = None
                if arm.startswith(("v416_", "v417_", "v418_")):
                    strains = []
                    for od, sp_key in [(bz, "struct_path"), (of3d, "struct_path"), (chd, "struct_path")]:
                        if not od:
                            continue
                        st_v = od.get("mmff_strain_kcal")
                        if st_v is None and od.get(sp_key):
                            sp_p = Path(od[sp_key])
                            if sp_p.exists():
                                try:
                                    pdb_p = sp_p if sp_p.suffix.lower() == ".pdb" else (sp_p.parent / "normalized.pdb")
                                    if pdb_p.exists():
                                        st_v = cv4.audit_complex_pdb(
                                            pdb_p, smi, assets[t]["pocket_positions"], compute_strain=True
                                        ).get("mmff_strain_kcal")
                                except Exception:
                                    st_v = None
                        if st_v is not None:
                            strains.append(float(st_v))
                    if strains:
                        mean_strain = round(statistics.mean(strains), 2)

                fs = fuse_multioracle_score(arm, os_map, clash_both=clash_both, mean_strain_kcal=mean_strain)
                tot, mc, prof = orc.compute_total_objective(fs, smi)
                entry = {
                    "wave": wave, "used_pkt": use_pkt, "smi": smi,
                    "oracle_scores": os_map,
                    "bz_fold_score": os_map.get("boltz2"),
                    "pxt_fold_score": os_map.get("protenix"),
                    "of3_fold_score": os_map.get("openfold3"),
                    "chai_fold_score": os_map.get("chai1"),
                    "cofold_gnina_score": os_map.get("cofold_gnina"),
                    "cofold_raw_vina": round(statistics.mean(cfg_vinas), 2) if cfg_vinas else None,
                    "cofold_raw_cnn": round(statistics.mean(cfg_cnns), 3) if cfg_cnns else None,
                    "search_strain_kcal": mean_strain,
                    "fold_score": fs, "m_chem": mc, "total_score": tot,
                    "pocket_ipsae": bz.get("pocket_ipsae"),
                    "aff_prob": bz.get("aff_prob"),
                    "in_pocket_atom_frac": bz.get("in_pocket_atom_frac"),
                    "px_in_pkt": pxd.get("px_in_pocket_frac"),
                    "of3_pkt_ipsae": of3d.get("of3_pocket_ipsae"),
                    "of3_in_pkt": of3d.get("in_pocket_atom_frac"),
                    "chai_pkt_ipsae": chd.get("chai_pocket_ipsae"),
                    "chai_in_pkt": chd.get("in_pocket_atom_frac"),
                    "qed": prof.get("qed", 0.0), "ertl_sa": prof.get("ertl_sa", 10.0),
                }
                st["evaluated"].append(entry)
                st["seen"].add(smi)
                if not use_pkt:
                    st["seen_blind"].add(smi)
                    if smi in pkt_by_smi:
                        deltas.append(float(pkt_by_smi[smi]["fold_score"]) - fs)

            if wave == 0 and "boltz2" in orcs:
                if arm.startswith("v416_"):
                    # Trigger Boltz-2 Wave-1 pocket prompt ONLY if ALL active co-folding oracles miss blind at Wave 0
                    w0_hits = sum(
                        1 for e in st["evaluated"]
                        if e["wave"] == 0 and (
                            ((e.get("in_pocket_atom_frac") or 0.0) >= 0.50 and (e.get("pocket_ipsae") or 0.0) >= 0.10)
                            or ((e.get("px_in_pkt") or 0.0) >= 0.50 and (e.get("pxt_fold_score") or 0.0) >= 0.20)
                            or ((e.get("of3_in_pkt") or 0.0) >= 0.50 and (e.get("of3_fold_score") or 0.0) >= 0.20)
                            or ((e.get("chai_in_pkt") or 0.0) >= 0.50 and (e.get("chai_fold_score") or 0.0) >= 0.20)
                        )
                    )
                else:
                    w0_hits = sum(
                        1 for e in st["evaluated"]
                        if e["wave"] == 0 and (e.get("in_pocket_atom_frac") or 0.0) >= 0.50 and (e.get("pocket_ipsae") or 0.0) >= 0.10
                    )
                st["need_pkt_w1"] = (w0_hits < 3)
                print(f"  [ADAPTIVE ENTRY {t}:{arm}] w0_blind_hits={w0_hits}/12 -> need_pkt_w1={st['need_pkt_w1']}", flush=True)
            if deltas and wave == 2 and st.get("need_pkt_w1", False):
                st["pkt_shift_delta"] = round(max(0.0, statistics.mean(deltas)), 4)

            blind_only = [e for e in st["evaluated"] if not e.get("used_pkt", False)]
            pool = blind_only if blind_only else st["evaluated"]
            best = max(pool, key=lambda e: e["total_score"])
            top3 = statistics.mean(e["total_score"] for e in sorted(pool, key=lambda e: e["total_score"], reverse=True)[:3])
            st["wave_stats"].append({
                "wave": wave, "used_pkt": use_pkt, "n_eval": len(st["evaluated"]),
                "best_total": round(best["total_score"], 4), "top3_mean": round(top3, 4),
                "gp_loo_r2": st["_last_loo_r2"],
            })
            print(
                f"  [{t:5s} | {arm:24s} w{wave:02d}] N={len(st['evaluated']):3d} top3={top3:.3f} best={best['total_score']:.3f} "
                f"orcs={ {k: round(v, 3) for k, v in best['oracle_scores'].items()} } SA={best['ertl_sa']:.2f} LOO={st['_last_loo_r2']}",
                flush=True,
            )

        out_save = {f"{t}:{a}": {k: v for k, v in st.items() if k not in ("seen", "seen_blind")} for (t, a), st in runs.items()}
        tmp = prog_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(out_save, indent=2))
        tmp.replace(prog_path)
        print(f"  [v4.15 WAVE {wave:02d} DONE in {time.monotonic() - tw:.0f}s]", flush=True)


def build_eval_items(
    run_dir: Path,
    assets: dict[str, dict],
    t_list: list[str],
    arms: list[str],
    *,
    max_wave: int | None = None,
    top_k: int = 3,
) -> list[dict]:
    prog = json.loads((run_dir / "search_progress_v415.json").read_text())
    items = []
    for t in t_list:
        items.append({"key": f"crystal_{t}", "target": t, "arm": "crystal", "rank": 0, "smi": assets[t]["ref_smi"]})
        for arm in arms:
            k = f"{t}:{arm}"
            if k not in prog:
                continue
            ev = prog[k]["evaluated"]
            if max_wave is not None:
                ev = [e for e in ev if int(e.get("wave", 0)) <= int(max_wave)]
            blind = [e for e in ev if not e.get("used_pkt", False)]
            pool = blind if blind else ev
            if arm.startswith("v53_") and len(ARM_SPECS.get(arm, {}).get("oracles", [])) >= 2:
                # Strict unshifted geometric mean (eps = 0) for final Top-3 selection so zero single-oracle
                # pocket misses leak into Top-3; falls back smoothly to search total_score if < 3 hits exist.
                orcs_a = ARM_SPECS[arm]["oracles"]
                def _strict_geo(ent: dict) -> float:
                    om = ent.get("oracle_scores") or {}
                    p = 1.0
                    for o in orcs_a:
                        v = max(0.0, float(om.get(o, 0.0)))
                        if v <= 0.0:
                            return 0.0
                        p *= v
                    return p ** (1.0 / len(orcs_a))
                ranked = []
                for e in pool:
                    sg = _strict_geo(e)
                    ec = dict(e)
                    ec["total_score"] = (1.0 + sg) if sg > 0.0 else float(e.get("total_score", 0.0))
                    ranked.append(ec)
                top3_ent = p2.select_top_k_diverse(ranked, k=int(top_k), max_tan=0.65)
            else:
                top3_ent = p2.select_top_k_diverse(pool, k=int(top_k), max_tan=0.65)
            for rk, ent in enumerate(top3_ent, 1):
                items.append({"key": f"{t}_{arm}_top{rk}", "target": t, "arm": arm, "rank": rk, "smi": ent["smi"]})
    return items


def run_eval_gpu(args: argparse.Namespace, t_list: list[str], arms: list[str]) -> None:
    assets = p4.load_assets(args.fix_dirs, t_list)
    items = build_eval_items(args.run_dir, assets, t_list, arms)
    ho_bz = args.shared_cache / "heldout_blind_hf_cache_v410"
    ho_px = args.shared_cache / "heldout_protenix_base_msa_v47_cache"
    ho_of3 = args.shared_cache / "openfold3_msa_cache"
    ho_chai = args.shared_cache / "chai1_msa_cache"

    if args.eval_bz_px:
        bz_msa = list(dict.fromkeys((it["target"], it["smi"], False, False) for it in items))
        print(f"[v4.15 EVAL BOLTZ-MSA] 2-seed HF Boltz-2 on {len(bz_msa)} items...", flush=True)
        for sd in (42, 101):
            orc.score_boltz_mixed_batch(
                bz_msa, assets, ho_bz, args.run_dir / "eval_bz_msa", f"v415_msa_s{sd}",
                recycles=3, steps=50, seed=sd, write_pae=True, msa_dir=args.msa_dir, require_struct=True,
            )
        uniq_px = [(it["key"], it["target"], it["smi"]) for it in items]
        px_out = orc.score_protenix_batch(
            uniq_px, assets, args.run_dir / "eval_px_msa",
            model_name="protenix_base_default_v1.0.0", cycles=4, steps=25, seed=17,
            cache_dir=ho_px, msa_dir=args.msa_dir, require_struct=True,
        )
        (args.run_dir / "eval_px_msa.json").write_text(json.dumps(px_out, indent=2))

    if args.eval_of3:
        uniq_of3 = [(it["key"], it["target"], it["smi"]) for it in items]
        of3_out = oex.score_openfold3_batch(
            uniq_of3, assets, args.run_dir / "eval_of3_msa",
            cache_dir=ho_of3, msa_dir=args.msa_dir, recycles=3, diffusion_steps=50, seed=42, compute_strain=True,
        )
        (args.run_dir / "eval_of3_msa.json").write_text(json.dumps(of3_out, indent=2))

    if args.eval_chai1:
        uniq_ch = [(it["key"], it["target"], it["smi"]) for it in items]
        ch_out = oex.score_chai1_batch(
            uniq_ch, assets, args.run_dir / "eval_chai1_msa",
            cache_dir=ho_chai, trunk_recycles=3, diff_timesteps=100, seed=42, compute_strain=True,
        )
        (args.run_dir / "eval_chai1_msa.json").write_text(json.dumps(ch_out, indent=2))


def run_eval_cpu_and_finalize(
    args: argparse.Namespace,
    t_list: list[str],
    arms: list[str],
    *,
    checkpoint_tag: str = "",
    max_wave: int | None = None,
    top_k: int = 3,
    bz_seeds: tuple[int, ...] = (42, 101),
) -> None:
    sfx = f"_{checkpoint_tag}" if checkpoint_tag else ""
    assets = p4.load_assets(args.fix_dirs, t_list)
    items = build_eval_items(args.run_dir, assets, t_list, arms, max_wave=max_wave, top_k=top_k)
    ho_bz = args.shared_cache / "heldout_blind_hf_cache_v410"
    ho_gn = args.shared_cache / "heldout_gnina_2s_cache"
    zinc_set = set(args.zinc.read_text().splitlines())

    # 1) Rigid 2-seed GNINA (CPU, checkpoint-safe JSON while sharing global GNINA cache; retry any failed entries)
    gn_path = args.run_dir / f"eval_gnina_rigid{sfx}.json"
    gn_map = json.loads(gn_path.read_text()) if gn_path.exists() else {}
    todo_gn = [
        (it["key"], it["target"], it["smi"], assets[it["target"]]["pdb"], assets[it["target"]]["sdf"], str(ho_gn), str(orc.GNINA_BIN))
        for it in items
        if not (isinstance(gn_map.get(it["key"]), dict) and gn_map[it["key"]].get("gnina_ok"))
    ]
    if todo_gn:
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            for k, r in ex.map(p2._dock_one_gnina_2seed, todo_gn):
                gn_map[k] = r
        gn_path.write_text(json.dumps(gn_map, indent=2))

    px_map = json.loads((args.run_dir / f"eval_px_msa{sfx}.json").read_text()) if (args.run_dir / f"eval_px_msa{sfx}.json").exists() else {}
    of3_map = json.loads((args.run_dir / f"eval_of3_msa{sfx}.json").read_text()) if (args.run_dir / f"eval_of3_msa{sfx}.json").exists() else {}
    ch_map = json.loads((args.run_dir / f"eval_chai1_msa{sfx}.json").read_text()) if (args.run_dir / f"eval_chai1_msa{sfx}.json").exists() else {}

    def _read_bz(t: str, smi: str) -> tuple[dict, str | None]:
        vals = []
        sp = None
        for sd in bz_seeds:
            mt = f"msa_blind_r3_s50_sd{sd}"
            cid = f"{t}_mb_{hashlib.sha256(f'{mt}:{t}:{smi}'.encode()).hexdigest()[:16]}"
            rp = ho_bz / cid / "result.json"
            if rp.exists():
                d = json.loads(rp.read_text())
                if d.get("status") == "ok":
                    vals.append(d)
                    if sp is None:
                        cand_p = d.get("struct_path") or str(ho_bz / cid / "model.pdb")
                        if cand_p and Path(cand_p).exists():
                            sp = cand_p
        if not vals:
            return {}, sp
        strains = [float(v["mmff_strain_kcal"]) for v in vals if v.get("mmff_strain_kcal") is not None]
        iptms = [float(v["iptm"]) for v in vals if v.get("iptm") is not None]
        return {
            "ipsae": round(statistics.mean(v["pocket_ipsae"] for v in vals if v.get("pocket_ipsae") is not None), 4),
            "iptm": round(statistics.mean(iptms), 4) if iptms else None,
            "aff_prob": round(statistics.mean(v["aff_prob"] for v in vals), 4),
            "aff_val": round(statistics.mean(v["aff_val"] for v in vals), 3),
            "in_pkt": round(statistics.mean(v["in_pocket_atom_frac"] for v in vals), 3),
            "pb": round(statistics.mean(1.0 if v.get("geom_pb_pass") else 0.0 for v in vals), 2),
            "strain": round(statistics.mean(strains), 2) if strains else None,
        }, sp

    # 2) Co-folded GNINA (--score_only + --minimize) on BZ & PX HF complexes
    cf_tasks = []
    bz_cache_read = {}
    for it in items:
        k, t, smi = it["key"], it["target"], it["smi"]
        b_d, bz_sp = _read_bz(t, smi)
        bz_cache_read[k] = (b_d, bz_sp)
        if bz_sp:
            cf_tasks.append((f"bz|{k}", bz_sp, smi))
        px_sp = px_map.get(k, {}).get("struct_path")
        if px_sp and Path(px_sp).exists():
            cf_tasks.append((f"px|{k}", px_sp, smi))
    cf_gnina = oex.score_cofolded_gnina_batch(
        cf_tasks, args.run_dir / f"eval_cfgnina{sfx}", do_minimize=True, workers=args.workers,
    ) if cf_tasks else {}

    # 3) Assemble full crystal-anchored records + 4-way 3D RMSD
    evals = []
    for it in items:
        k, t, smi = it["key"], it["target"], it["smi"]
        a = assets[t]
        b_d, bz_sp = bz_cache_read[k]
        px = px_map.get(k, {})
        of3 = of3_map.get(k, {})
        ch = ch_map.get(k, {})
        gn = gn_map.get(k, {})
        prof = cv4.medchem_profile(smi)
        fp = AllChem.GetMorganFingerprintAsBitVect(Chem.MolFromSmiles(smi), 2, nBits=2048)
        sim_cryst = round(float(DataStructs.TanimotoSimilarity(fp, a["ref_fp"])), 3)

        # Cross-model 3D ligand RMSDs (pocket-CA aligned)
        structs = {}
        if bz_sp and Path(bz_sp).exists():
            structs["bz"] = Path(bz_sp)
        if px.get("struct_path") and Path(px["struct_path"]).exists():
            structs["px"] = Path(px["struct_path"])
        if of3.get("struct_path") and Path(of3["struct_path"]).exists():
            structs["of3"] = Path(of3["struct_path"])
        if ch.get("struct_path") and Path(ch["struct_path"]).exists():
            structs["ch"] = Path(ch["struct_path"])

        rmsds = {}
        s_keys = sorted(structs.keys())
        for i in range(len(s_keys)):
            for j in range(i + 1, len(s_keys)):
                m1, m2 = s_keys[i], s_keys[j]
                r_info = oex.compute_complex_ligand_rmsd(structs[m1], structs[m2], smi, a["pocket_positions"])
                if r_info.get("rmsd_ok"):
                    rmsds[f"{m1}_vs_{m2}"] = r_info["lig_rmsd_A"]

        # DBMol Binding Coverage (BCov 3.5 A) & mean pocket-residue min distance on HF structures
        bcov_map = {}
        for mk, sp_m in structs.items():
            bi = oex.compute_pocket_bcov_dist(sp_m, a["pocket_positions"], cutoff=3.5)
            if bi.get("ok"):
                bcov_map[mk] = bi

        rec = {
            **it,
            "active_oracles": ARM_SPECS[it["arm"]]["oracles"] if it["arm"] in ARM_SPECS else [],
            "unseen_judges": ARM_SPECS[it["arm"]]["unseen_judges"] if it["arm"] in ARM_SPECS else [],
            "novel_vs_zinc": smi not in zinc_set,
            "tanimoto_to_crystal": sim_cryst,
            "msa_bz_ipsae": b_d.get("ipsae"), "msa_bz_iptm": b_d.get("iptm"),
            "msa_bz_aff_prob": b_d.get("aff_prob"),
            "msa_bz_aff_val": b_d.get("aff_val"), "msa_bz_in_pkt": b_d.get("in_pkt"),
            "msa_bz_pb": b_d.get("pb"), "msa_bz_mmff_strain": b_d.get("strain"),
            "bz_bcov_35A": bcov_map.get("bz", {}).get("bcov_35A"),
            "bz_pkt_dist_A": bcov_map.get("bz", {}).get("pkt_dist_A"),
            "px_bcov_35A": bcov_map.get("px", {}).get("bcov_35A"),
            "of3_bcov_35A": bcov_map.get("of3", {}).get("bcov_35A"),
            "ch_bcov_35A": bcov_map.get("ch", {}).get("bcov_35A"),
            "dbmol_succ_bz": (
                bool(b_d.get("iptm") is not None and b_d["iptm"] >= 0.6 and (bcov_map.get("bz", {}).get("bcov_35A") or 0.0) > 0.0)
                if b_d.get("iptm") is not None and bcov_map.get("bz", {}).get("bcov_35A") is not None else None
            ),
            "dbmol_succ_ch": (
                bool(ch.get("chai_iptm") is not None and ch["chai_iptm"] >= 0.6 and (bcov_map.get("ch", {}).get("bcov_35A") or 0.0) > 0.0)
                if ch.get("chai_iptm") is not None and bcov_map.get("ch", {}).get("bcov_35A") is not None else None
            ),
            "px_msa_pkt_ipsae": px.get("px_pocket_ipsae"), "px_msa_iptm": px.get("px_iptm"),
            "px_msa_contact_prob": px.get("px_contact_prob"),
            "px_msa_in_pkt": px.get("px_in_pocket_frac"),
            "of3_pkt_ipsae": of3.get("of3_pocket_ipsae"), "of3_iptm": of3.get("of3_iptm"),
            "of3_in_pkt": of3.get("in_pocket_atom_frac"), "of3_pb75": of3.get("geom_pb_pass"),
            "of3_strain": of3.get("mmff_strain_kcal"),
            "chai_pkt_ipsae": ch.get("chai_pocket_ipsae"), "chai_iptm": ch.get("chai_iptm"),
            "chai_in_pkt": ch.get("in_pocket_atom_frac"), "chai_pb75": ch.get("geom_pb_pass"),
            "chai_strain": ch.get("mmff_strain_kcal"),
            "vina_2s_mean": gn.get("vina_2s_mean"), "cnn_score_2s": gn.get("cnn_score_2s"),
            "bz_cofold_gnina": cf_gnina.get(f"bz|{k}"),
            "px_cofold_gnina": cf_gnina.get(f"px|{k}"),
            "cross_model_rmsd_A": rmsds,
            "qed": prof.get("qed"), "ertl_sa": prof.get("ertl_sa"),
            "unspec_chiral": prof.get("unspec_chiral"),
            "pains_alerts": prof.get("pains_n"), "brenk_alerts": prof.get("brenk_n"),
        }
        evals.append(rec)

    out_p = args.run_dir / f"phase22_v415_final{sfx}.json"
    out_p.write_text(json.dumps({"targets": t_list, "arms": arms, "checkpoint_tag": checkpoint_tag, "max_wave": max_wave, "evaluations": evals}, indent=2))
    print(f"\nSaved {len(evals)} Phase 22 evaluations -> {out_p}", flush=True)
    for t in t_list:
        print(f"\n=== PHASE 22 (v4.15) SUMMARY: {t.upper()} ===", flush=True)
        for a in ["crystal"] + arms:
            rs = [r for r in evals if r["target"] == t and r["arm"] == a]
            if not rs:
                continue
            def _m(fld):
                vs = [x[fld] for x in rs if x.get(fld) is not None]
                return statistics.mean(vs) if vs else float("nan")
            print(
                f"  {a:24s} | BZ_MSA={_m('msa_bz_ipsae'):.3f}(AffP={_m('msa_bz_aff_prob'):.3f}) "
                f"PX_MSA={_m('px_msa_pkt_ipsae'):.3f} OF3={_m('of3_pkt_ipsae'):.3f} "
                f"CHAI={_m('chai_pkt_ipsae'):.3f} | Vina={_m('vina_2s_mean'):+5.2f} CNN={_m('cnn_score_2s'):.3f} "
                f"| SA={_m('ertl_sa'):.2f} QED={_m('qed'):.2f}",
                flush=True,
            )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["search_gpu", "eval_gpu", "finalize_cpu"], required=True)
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--shared-cache", type=Path, required=True)
    ap.add_argument("--zinc", type=Path, required=True)
    ap.add_argument("--fix-dirs", type=str, required=True)
    ap.add_argument("--msa-dir", type=Path, required=True)
    ap.add_argument("--targets", type=str, required=True)
    ap.add_argument("--arms", type=str, required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-waves", type=int, default=9)
    ap.add_argument("--of3-search-recycles", type=int, default=2)
    ap.add_argument("--of3-search-steps", type=int, default=20)
    ap.add_argument("--chai-search-recycles", type=int, default=2)
    ap.add_argument("--chai-search-steps", type=int, default=40)
    ap.add_argument("--eval-bz-px", action="store_true")
    ap.add_argument("--eval-of3", action="store_true")
    ap.add_argument("--eval-chai1", action="store_true")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    t_list = [x.strip() for x in args.targets.split(",") if x.strip()]
    arms = [x.strip() for x in args.arms.split(",") if x.strip()]
    for a in arms:
        if a not in ARM_SPECS:
            raise ValueError(f"Unknown arm '{a}'. Valid: {sorted(ARM_SPECS)}")

    if args.mode == "search_gpu":
        run_search_gpu(args, t_list, arms)
    elif args.mode == "eval_gpu":
        run_eval_gpu(args, t_list, arms)
    elif args.mode == "finalize_cpu":
        run_eval_cpu_and_finalize(args, t_list, arms)


if __name__ == "__main__":
    main()

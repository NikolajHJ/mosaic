#!/usr/bin/env python3
"""Compile canonical zero-hand-copy summary JSON for:
  1. 8-Protein Gradient Anatomy & 3D Pocket Topography (Proof P1)
  2. 4-Protein End-to-End Full Boltz-2 Finite-Difference Causal Proof (Proof P2 + P3, N=1,007)
  3. 4-Protein Unseen Protenix-Base + MSA Causal Transfer Proof (N=1,005)
  4. 7-Ablation Live 5-Oracle ML Simplification Audit Matrix (24+ runs across 5 targets)
  5. Complete 8/8 Fixed-DBMol & 40/40 Clean-v5.3 Top-5 Parity

Outputs:
  data_dumps/results_ml_simplification_and_causal_proofs_20270102.json
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path("/Users/bumblebee/Github_repos/DTU/Bachelor/mosaic-gradient-stitching/research/gradient_stitching")
DD = ROOT / "data_dumps"
PDIR = ROOT / "results" / "proofs_20270101"


def _within_anchor_perm(rows: list[dict], x_key: str, y_key: str, n_perm: int = 10000, seed: int = 42) -> dict[str, Any]:
    """Within-anchor permutation test controlling anchor fixed effects AND realized |dz| norm."""
    # Group by (target, anchor_smi)
    by_anc: dict[tuple[str, str], list[dict]] = {}
    for r in rows:
        xv = r.get(x_key)
        yv = r.get(y_key)
        step = r.get("realized_step")
        if xv is None or yv is None or step is None or step <= 1e-8:
            continue
        by_anc.setdefault((r["target"], r["anchor_smi"]), []).append(r)

    xs_res, ys_res, groups = [], [], []
    for k, grp in sorted(by_anc.items()):
        if len(grp) < 4:
            continue
        x = np.array([float(g[x_key]) for g in grp], dtype=float)
        y = np.array([float(g[y_key]) for g in grp], dtype=float)
        s = np.array([float(g["realized_step"]) for g in grp], dtype=float)
        # Residualize both x and y on [1, realized_step] within each anchor
        A = np.column_stack([np.ones_like(s), s])
        bx, *_ = np.linalg.lstsq(A, x, rcond=None)
        by, *_ = np.linalg.lstsq(A, y, rcond=None)
        xr = x - A @ bx
        yr = y - A @ by
        start = len(xs_res)
        xs_res.extend(xr.tolist())
        ys_res.extend(yr.tolist())
        groups.append((start, len(xs_res)))

    X = np.asarray(xs_res, dtype=float)
    Y = np.asarray(ys_res, dtype=float)
    n = len(X)
    if n < 10 or X.std() < 1e-12 or Y.std() < 1e-12:
        return {"n": n, "r": None, "p_one_sided": None}
    r_obs = float(np.corrcoef(X, Y)[0, 1])
    rng = np.random.default_rng(seed)
    ge = 0
    Xn = X - X.mean()
    Xden = np.linalg.norm(Xn)
    Yn = Y - Y.mean()
    Yden = np.linalg.norm(Yn)
    Yp = Yn.copy()
    for _ in range(n_perm):
        for a, b in groups:
            Yp[a:b] = rng.permutation(Yn[a:b])
        rp = float(np.dot(Xn, Yp) / (Xden * Yden))
        if rp >= r_obs - 1e-12:
            ge += 1
    return {"n": n, "r": r_obs, "p_one_sided": (ge + 1) / (n_perm + 1)}


def _paired_dir_signflip(rows: list[dict], dir_a: str, dir_b: str, y_key: str, n_perm: int = 20000, seed: int = 42) -> dict[str, Any]:
    """Matched (target, anchor_smi, radius) paired exact/MC sign-flip test of dir_a vs dir_b."""
    mp_a, mp_b = {}, {}
    for r in rows:
        key = (r["target"], r["anchor_smi"], round(float(r["radius"]), 3))
        yv = r.get(y_key)
        if yv is None:
            continue
        if r.get("dir") == dir_a:
            mp_a[key] = float(yv)
        elif r.get("dir") == dir_b:
            mp_b[key] = float(yv)
    common = sorted(set(mp_a) & set(mp_b))
    if not common:
        return {"n": 0}
    a = np.array([mp_a[k] for k in common], dtype=float)
    b = np.array([mp_b[k] for k in common], dtype=float)
    d = a - b
    rng = np.random.default_rng(seed)
    signs = rng.choice([-1.0, 1.0], size=(n_perm, len(d)))
    pm = (signs * d[None, :]).mean(axis=1)
    p_1s = float((np.sum(pm >= float(d.mean()) - 1e-12) + 1) / (n_perm + 1))
    p_2s = float((np.sum(np.abs(pm) >= abs(float(d.mean())) - 1e-12) + 1) / (n_perm + 1))
    return {
        "n": len(d),
        "mean_a": float(a.mean()),
        "mean_b": float(b.mean()),
        "delta": float(d.mean()),
        "win_frac": float(np.mean(d > 0)),
        "p_one_sided": p_1s,
        "p_two_sided": p_2s,
    }


def main() -> None:
    # Persist raw Protenix folds alongside summaries if still in /tmp
    for fn in ("px_raw_21_9o.json", "px_raw_2p15.json", "px_raw_3zme.json"):
        src = Path("/tmp") / fn
        dst = PDIR / fn
        if src.exists() and not dst.exists():
            shutil.copy2(src, dst)

    master = json.loads((DD / "results_master_20270101.json").read_text())
    p1 = json.loads((PDIR / "p1_anatomy_8p.json").read_text())

    # --- 1. Proof P1 (8-protein anatomy) ---
    p1_targets = list(p1["per_target"].keys())
    ca_corrs = {t: p1["per_target"][t]["spatial_pae_rank"]["spearman_3d_dist_vs_cos"] for t in p1_targets}
    eff_ranks = {t: p1["per_target"][t]["spatial_pae_rank"]["eff_rank_v_p"] for t in p1_targets}
    top1_vars = {t: p1["per_target"][t]["spatial_pae_rank"]["top1_var_frac"] for t in p1_targets}
    bn_ratios = {}
    for t in p1_targets:
        ba = p1["per_target"][t]["bottleneck_adaptation"]
        bn_ratios[t] = {
            "hi_ip_lo_ap_ip_pct": ba["hi_ip_lo_ap_ip_pct"],
            "lo_ip_hi_ap_ip_pct": ba["lo_ip_hi_ap_ip_pct"],
            "ratio": round(ba["lo_ip_hi_ap_ip_pct"] / max(ba["hi_ip_lo_ap_ip_pct"], 1e-6), 3),
        }
    s2_locked = [p1["per_target"][t]["stage2_oof"]["L63_4Comp_locked"]["rho_J"] for t in p1_targets]
    s2_nocmean = [p1["per_target"][t]["stage2_oof"]["L63_NoCMean_4Comp"]["rho_J"] for t in p1_targets]
    s2_1scal = [p1["per_target"][t]["stage2_oof"]["L63_1Scalar_J3D"]["rho_J"] for t in p1_targets]

    p1_summary = {
        "n_targets": len(p1_targets),
        "targets": p1_targets,
        "coati_z_geometry": p1["coati_z_geometry"],
        "xprot_offdiag_cos": p1["xprot_offdiag_cos"],
        "ca_dist_vs_pullback_cos_spearman": ca_corrs,
        "ca_dist_vs_pullback_cos_mean": float(np.mean(list(ca_corrs.values()))),
        "ca_dist_neg_count": sum(1 for v in ca_corrs.values() if v < 0),
        "eff_rank_range": [float(min(eff_ranks.values())), float(max(eff_ranks.values()))],
        "top1_var_frac_range": [float(min(top1_vars.values())), float(max(top1_vars.values()))],
        "bottleneck_adaptation": bn_ratios,
        "stage2_oof_8t_mean_rho_J": {
            "L63_4Comp_locked": float(np.mean(s2_locked)),
            "L63_NoCMean_4Comp": float(np.mean(s2_nocmean)),
            "L63_1Scalar_J3D": float(np.mean(s2_1scal)),
        },
    }

    # --- 2. Proof P2 + P3 (4-protein Full Boltz-2 Live Finite Differences, N=1,007) ---
    p2_rows = []
    p2_per_target = {}
    p3_per_target = {}
    term_d_per_target = {}
    for t in ("21er", "9o0z", "2p15", "3zme"):
        d = json.loads((PDIR / f"p2_p3_{t}_live.json").read_text())
        term_d_per_target[t] = {
            "cos_mean": d["term_d_1s_vs_5s_cos_mean"],
            "cos_std": d["term_d_1s_vs_5s_cos_std"],
        }
        p3_per_target[t] = {
            "subpocket_ab_dist_A": d["p3_spatial"]["subpocket_ab_dist_A"],
            "double_diff_dPAE": d["p3_spatial"]["double_diff_dPAE"],
        }
        t_rows = []
        for r in d["records"]:
            if r.get("part") == "P2":
                rr = dict(r)
                rr["target"] = t
                t_rows.append(rr)
                p2_rows.append(rr)
        p2_per_target[t] = {
            "n_p2": len(t_rows),
            "all_dJ": _within_anchor_perm(t_rows, "lin_pred_dL", "dJ"),
            "all_d_ip": _within_anchor_perm(t_rows, "lin_pred_dL", "d_ip"),
            "all_d_ap": _within_anchor_perm(t_rows, "lin_pred_dL", "d_ap"),
            "all_d_neg_av": _within_anchor_perm(t_rows, "lin_pred_dL", "d_neg_av"),
            "mid_dJ": _within_anchor_perm([r for r in t_rows if r.get("role") == "mid"], "lin_pred_dL", "dJ"),
            "elite_dJ": _within_anchor_perm([r for r in t_rows if r.get("role") == "elite"], "lin_pred_dL", "dJ"),
            "elite_d_ip": _within_anchor_perm([r for r in t_rows if r.get("role") == "elite"], "lin_pred_dL", "d_ip"),
        }

    p2_mid = [r for r in p2_rows if r.get("role") == "mid"]
    p2_elite = [r for r in p2_rows if r.get("role") == "elite"]
    p2_boltz_pooled = {
        "n_total": len(p2_rows),
        "n_mid": len(p2_mid),
        "n_elite": len(p2_elite),
        "all": {
            "dJ": _within_anchor_perm(p2_rows, "lin_pred_dL", "dJ"),
            "d_ip": _within_anchor_perm(p2_rows, "lin_pred_dL", "d_ip"),
            "d_ap": _within_anchor_perm(p2_rows, "lin_pred_dL", "d_ap"),
            "d_neg_av": _within_anchor_perm(p2_rows, "lin_pred_dL", "d_neg_av"),
        },
        "mid": {
            "dJ": _within_anchor_perm(p2_mid, "lin_pred_dL", "dJ"),
            "d_ip": _within_anchor_perm(p2_mid, "lin_pred_dL", "d_ip"),
            "d_ap": _within_anchor_perm(p2_mid, "lin_pred_dL", "d_ap"),
            "d_neg_av": _within_anchor_perm(p2_mid, "lin_pred_dL", "d_neg_av"),
        },
        "elite": {
            "dJ": _within_anchor_perm(p2_elite, "lin_pred_dL", "dJ"),
            "d_ip": _within_anchor_perm(p2_elite, "lin_pred_dL", "d_ip"),
            "d_ap": _within_anchor_perm(p2_elite, "lin_pred_dL", "d_ap"),
            "d_neg_av": _within_anchor_perm(p2_elite, "lin_pred_dL", "d_neg_av"),
        },
        "paired_signflip_dJ": {
            "pos_1hZ_5seed_vs_neg_1hZ": _paired_dir_signflip(p2_rows, "pos_1hZ_5seed", "neg_1hZ", "dJ"),
            "pos_1hZ_vs_neg_1hZ": _paired_dir_signflip(p2_rows, "pos_1hZ", "neg_1hZ", "dJ"),
            "pos_1hZ_5seed_vs_orth_rand": _paired_dir_signflip(p2_rows, "pos_1hZ_5seed", "orth_rand", "dJ"),
            "scalar4_raw_vs_neg_1hZ": _paired_dir_signflip(p2_rows, "scalar4_raw", "neg_1hZ", "dJ"),
            "head_ipSAE_vs_neg_1hZ": _paired_dir_signflip(p2_rows, "head_ipSAE", "neg_1hZ", "dJ"),
            "const_meanG_vs_neg_1hZ": _paired_dir_signflip(p2_rows, "const_meanG", "neg_1hZ", "dJ"),
        },
        "per_target": p2_per_target,
        "term_d_1s_vs_5s": term_d_per_target,
        "p3_spatial": p3_per_target,
    }

    # --- 3. Proof P2 Unseen Protenix-Base + MSA Causal Transfer (N=1,005 across 4 proteins) ---
    px_map: dict[tuple[str, str], dict] = {}
    for fn in ("px_raw_21_9o.json", "px_raw_2p15.json", "px_raw_3zme.json"):
        p = PDIR / fn
        if not p.exists():
            continue
        raw = json.loads(p.read_text())
        for row in raw.get("rows", []):
            if row.get("px3d_ok") and row.get("target") and row.get("smiles"):
                px_map[(row["target"].lower(), row["smiles"])] = row

    px_joined = []
    for r in p2_rows:
        t = r["target"]
        a_px = px_map.get((t, r["anchor_smi"]))
        p_px = px_map.get((t, r["pert_smi"]))
        if a_px is None or p_px is None:
            continue
        ap = a_px.get("px3d_pkt_ipsae")
        pp = p_px.get("px3d_pkt_ipsae")
        if ap is None or pp is None:
            continue
        rr = dict(r)
        rr["d_px_pkt"] = float(pp) - float(ap)
        px_joined.append(rr)

    px_mid = [r for r in px_joined if r.get("role") == "mid"]
    px_elite = [r for r in px_joined if r.get("role") == "elite"]
    px_per_target = {}
    for t in ("21er", "9o0z", "2p15", "3zme"):
        sub = [r for r in px_joined if r["target"] == t]
        px_per_target[t] = {
            "n": len(sub),
            "all": _within_anchor_perm(sub, "lin_pred_dL", "d_px_pkt"),
            "mid": _within_anchor_perm([r for r in sub if r.get("role") == "mid"], "lin_pred_dL", "d_px_pkt"),
            "elite": _within_anchor_perm([r for r in sub if r.get("role") == "elite"], "lin_pred_dL", "d_px_pkt"),
        }
    px_summary = {
        "n_total": len(px_joined),
        "n_mid": len(px_mid),
        "n_elite": len(px_elite),
        "pooled_all": _within_anchor_perm(px_joined, "lin_pred_dL", "d_px_pkt"),
        "pooled_mid": _within_anchor_perm(px_mid, "lin_pred_dL", "d_px_pkt"),
        "pooled_elite": _within_anchor_perm(px_elite, "lin_pred_dL", "d_px_pkt"),
        "per_target": px_per_target,
        "head_selectivity_mid_21er_9o0z": {
            d_name: float(np.mean([r["d_px_pkt"] for r in px_mid if r["target"] in ("21er", "9o0z") and r.get("dir") == d_name]))
            for d_name in ("head_ipSAE", "pos_1hZ", "pos_1hZ_5seed", "scalar4_raw", "const_meanG", "head_aff", "orth_rand", "neg_1hZ")
            if any(r["target"] in ("21er", "9o0z") and r.get("dir") == d_name for r in px_mid)
        },
    }

    # --- 4. Live 5-Oracle ML Simplification Audit Matrix ---
    mp = json.loads((DD / "overnight_simp_mypc_parity.json").read_text())
    hp = json.loads((DD / "overnight_simp_hpc_parity.json").read_text())
    both = {**mp, **hp}

    def _get_m4p(key: str) -> dict[str, Any] | None:
        obj = both.get(key)
        if not obj or "arms" not in obj:
            return None
        for arm, ad in obj["arms"].items():
            if not arm.endswith("_atR8"):
                t5 = ad["top5"]
                return {
                    "arm": arm,
                    "m4_pkt": t5["m4_pkt"],
                    "m4_global": t5["m4_global"],
                    "bz3s": t5["bz3s_ipsae"],
                    "px_pkt": t5["px_pkt_ipsae"],
                    "ch_pkt": t5["ch_pkt_ipsae"],
                    "of3_pkt": t5["of3_pkt_ipsae"],
                    "pb75": t5["pb75_pct"],
                    "mmff_med": t5["mmff_med"],
                    "cent_A": t5["cent_A"],
                }
        return None

    locked_s0 = {
        t: {
            "m4_pkt": master["ul63_per_target"][t]["seeds"]["0"]["top5"]["m4_pkt"],
            "m4_global": master["ul63_per_target"][t]["seeds"]["0"]["top5"]["m4_global"],
            "bz3s": master["ul63_per_target"][t]["seeds"]["0"]["top5"]["bz3s_ipsae"],
            "px_pkt": master["ul63_per_target"][t]["seeds"]["0"]["top5"]["px_pkt_ipsae"],
            "ch_pkt": master["ul63_per_target"][t]["seeds"]["0"]["top5"]["ch_pkt_ipsae"],
            "of3_pkt": master["ul63_per_target"][t]["seeds"]["0"]["top5"]["of3_pkt_ipsae"],
            "pb75": master["ul63_per_target"][t]["seeds"]["0"]["top5"]["pb75_pct"],
            "mmff_med": master["ul63_per_target"][t]["seeds"]["0"]["top5"]["mmff_med"],
            "cent_A": master["ul63_per_target"][t]["seeds"]["0"]["top5"]["cent_A"],
        }
        for t in ("21er", "9o0z", "36en", "3zme", "2p15")
    }

    ABLATION_MAP = {
        "A1_ZeroGrad": {
            "label": "ZeroGrad (No Stage 1 grad)",
            "runs": {"21er": "results_dse_21er_s0_0gul63", "9o0z": "results_dse_9o0z_s0_0gul63", "3zme": "results_m2lab_simp_3zme_s0_0gul63"},
        },
        "A2b_ConstMeanG": {
            "label": "ConstMeanG (Constant head grad)",
            "runs": {"21er": "results_dse_21er_s0_cmul63", "9o0z": "results_dse_9o0z_s0_cmul63", "3zme": "results_m2lab_simp_3zme_s0_cmul63"},
        },
        "A3_Scalar1Grad": {
            "label": "Scalar1Grad (0 hooks, 1 ridge)",
            "runs": {"21er": "results_dse_21er_s0_s1ul63", "9o0z": "results_dse_9o0z_s0_s1ul63", "36en": "results_dse_36en_s0_s1ul63", "3zme": "results_m2lab_simp_3zme_s0_s1ul63"},
        },
        "A2_Scalar4CompGrad": {
            "label": "Scalar4CompGrad (0 hooks, 4 ridges)",
            "runs": {"21er": "results_dse_21er_s0_s4ul63", "9o0z": "results_dse_9o0z_s0_s4ul63", "36en": "results_dse_36en_s0_s4ul63", "3zme": "results_m2lab_simp_3zme_s0_s4ul63", "2p15": "results_m2lab_simp_2p15_s0_s4ul63"},
        },
        "A5_SimpleStage2": {
            "label": "SimpleStage2 (1-scalar L63)",
            "runs": {"21er": "results_dse_21er_s0_sims2", "9o0z": "results_dse_9o0z_s0_sims2", "36en": "results_dse_36en_s0_sims2", "3zme": "results_m2lab_simp_3zme_s0_sims2"},
        },
        "A6_OnlineStage1": {
            "label": "OnlineStage1 (Online W_z->G refit)",
            "runs": {"21er": "results_dse_21er_s0_online", "9o0z": "results_dse_9o0z_s0_online", "3zme": "results_m2lab_simp_3zme_s0_online"},
        },
        "A4_SimpleSampler": {
            "label": "SimpleSampler (Single fixed step)",
            "runs": {"21er": "results_dse_21er_s0_simdec_v2", "9o0z": "results_dse_9o0z_s0_simdec", "3zme": "results_m2lab_simp_3zme_s0_simdec"},
        },
    }

    ablation_summary = {}
    for code, spec in ABLATION_MAP.items():
        per_t = {}
        deltas = []
        wins = 0
        for t, k in spec["runs"].items():
            res = _get_m4p(k)
            if res is None:
                continue
            ref = locked_s0[t]["m4_pkt"]
            dlt = res["m4_pkt"] - ref
            per_t[t] = {**res, "locked_m4_pkt": ref, "delta_m4_pkt": dlt}
            deltas.append(dlt)
            if dlt > 0:
                wins += 1
        # Also 3-target core mean ({21er, 9o0z, 3zme}) for apples-to-apples cross-ablation comparison
        core3 = [t for t in ("21er", "9o0z", "3zme") if t in per_t]
        ablation_summary[code] = {
            "label": spec["label"],
            "n_targets": len(per_t),
            "wins_vs_locked": wins,
            "mean_m4_pkt": float(np.mean([per_t[t]["m4_pkt"] for t in per_t])),
            "mean_locked_m4_pkt": float(np.mean([per_t[t]["locked_m4_pkt"] for t in per_t])),
            "mean_delta_m4_pkt": float(np.mean(deltas)),
            "core3_mean_m4_pkt": float(np.mean([per_t[t]["m4_pkt"] for t in core3])) if len(core3) == 3 else None,
            "core3_locked_mean": float(np.mean([locked_s0[t]["m4_pkt"] for t in core3])) if len(core3) == 3 else None,
            "core3_delta": float(np.mean([per_t[t]["delta_m4_pkt"] for t in core3])) if len(core3) == 3 else None,
            "per_target": per_t,
        }

    # Add optional GS-Clean / GS-Min spot checks if audited
    spot_checks = {}
    for k in ("results_gsclean_21er_s2", "results_gsclean_36en_s0", "results_gsmin_36en_s0", "results_m2lab_gsclean_2p15_s0", "results_m2lab_gsclean_3zme_s0"):
        r = _get_m4p(k)
        if r is not None:
            spot_checks[k] = r

    # --- 5. Fixed-DBMol 8-target exact parity ---
    p4_dbm = json.loads((DD / "fixed_dbmol_post4_5oracle_summary.json").read_text())["arms"]["DBMol_FixedMSA_Guided"]
    d4_dbm = json.loads((DD / "fixed_dbmol_dbm4_5oracle_summary.json").read_text())["arms"]["DBMol_FixedMSA_Guided"]
    dbm8_pt = {**p4_dbm["per_target"], **d4_dbm["per_target"]}
    ul63_8t = [master["ul63_per_target"][t]["mean_top5_m4p"] for t in ("21er", "9o0z", "9tht", "36en", "2p15", "3zme", "4zzn", "2iok")]
    dbm_8t = [dbm8_pt[t]["m4_pkt"] for t in ("21er", "9o0z", "9tht", "36en", "2p15", "3zme", "4zzn", "2iok")]
    diff_dbm = np.array(ul63_8t) - np.array(dbm_8t)
    signs8 = np.array(np.meshgrid(*[[-1, 1]] * 8)).T.reshape(-1, 8)
    p_dbm = float(np.mean(np.abs((signs8 * diff_dbm[None, :]).mean(axis=1)) >= abs(float(diff_dbm.mean())) - 1e-12))

    fixed_dbmol_8t = {
        "all8_m4_pkt": float(np.mean(dbm_8t)),
        "dbmol4_m4_pkt": d4_dbm["macro_all"]["m4_pkt"],
        "post4_m4_pkt": p4_dbm["macro_all"]["m4_pkt"],
        "bz_pkt_ipsae": 0.5 * (p4_dbm["macro_all"]["bz_pkt_ipsae"] + d4_dbm["macro_all"]["bz_pkt_ipsae"]),
        "px_pkt_ipsae": 0.5 * (p4_dbm["macro_all"]["px_pkt_ipsae"] + d4_dbm["macro_all"]["px_pkt_ipsae"]),
        "ch_pkt_ipsae": 0.5 * (p4_dbm["macro_all"]["ch_pkt_ipsae"] + d4_dbm["macro_all"]["ch_pkt_ipsae"]),
        "of3_pkt_ipsae": 0.5 * (p4_dbm["macro_all"]["of3_pkt_ipsae"] + d4_dbm["macro_all"]["of3_pkt_ipsae"]),
        "pb75_pct": 100.0 * 0.5 * (p4_dbm["macro_all"]["pb75"] + d4_dbm["macro_all"]["pb75"]),
        "mmff_mean": 0.5 * (p4_dbm["macro_all"]["strain"] + d4_dbm["macro_all"]["strain"]),
        "vina": 0.5 * (p4_dbm["macro_all"]["vina"] + d4_dbm["macro_all"]["vina"]),
        "cnn": 0.5 * (p4_dbm["macro_all"]["cnn"] + d4_dbm["macro_all"]["cnn"]),
        "bcov_35": 0.5 * (p4_dbm["macro_all"]["bcov35_sh_bz"] + d4_dbm["macro_all"]["bcov35_sh_bz"]),
        "qed": 0.5 * (p4_dbm["macro_all"]["qed"] + d4_dbm["macro_all"]["qed"]),
        "sa": 0.5 * (p4_dbm["macro_all"]["sa"] + d4_dbm["macro_all"]["sa"]),
        "ul63_vs_fixed_dbmol_delta": float(diff_dbm.mean()),
        "ul63_vs_fixed_dbmol_wins": int(np.sum(diff_dbm > 0)),
        "ul63_vs_fixed_dbmol_p_2s": p_dbm,
        "per_target": {t: dbm8_pt[t]["m4_pkt"] for t in sorted(dbm8_pt)},
    }

    out = {
        "p1_anatomy_8p": p1_summary,
        "p2_p3_boltz2_4p": p2_boltz_pooled,
        "p2_unseen_protenix_4p": px_summary,
        "locked_s0_reference": locked_s0,
        "ml_simplification_ablations": ablation_summary,
        "spot_checks": spot_checks,
        "fixed_dbmol_all8": fixed_dbmol_8t,
        "clean_v53_5s_parity": master["paired_vs_external"]["vs_clean_v53_5s_8t_m4p"],
        "clean_v53_5s_40blk_parity": master["paired_vs_external"]["vs_clean_v53_5s_40blk_m4p"],
    }
    out_path = DD / "results_ml_simplification_and_causal_proofs_20270102.json"
    out_path.write_text(json.dumps(out, indent=2))

    # Crisp verification print
    print("=== P1 8-PROTEIN ANATOMY ===")
    print(f"  3D Cα dist vs pullback cos: {p1_summary['ca_dist_neg_count']}/8 negative, mean={p1_summary['ca_dist_vs_pullback_cos_mean']:.4f}")
    print(f"  XProt off-diag cos: ip={p1_summary['xprot_offdiag_cos']['ip']:.4f} vs aff={p1_summary['xprot_offdiag_cos']['aff']:.4f}")
    print(f"  Stage 2 OOF 8t rho_J: locked={p1_summary['stage2_oof_8t_mean_rho_J']['L63_4Comp_locked']:.4f} vs NoCMean={p1_summary['stage2_oof_8t_mean_rho_J']['L63_NoCMean_4Comp']:.4f} vs 1Scalar={p1_summary['stage2_oof_8t_mean_rho_J']['L63_1Scalar_J3D']:.4f}")
    print("\n=== P2 FULL BOLTZ-2 (N=1,007) ===")
    for grp in ("all", "mid", "elite"):
        g = p2_boltz_pooled[grp]
        print(f"  {grp:5s}: dJ r={g['dJ']['r']:+.4f} (p={g['dJ']['p_one_sided']:.4f}) | d_ip r={g['d_ip']['r']:+.4f} (p={g['d_ip']['p_one_sided']:.4f}) | d_ap r={g['d_ap']['r']:+.4f} (p={g['d_ap']['p_one_sided']:.4f}) | d_-av r={g['d_neg_av']['r']:+.4f} (p={g['d_neg_av']['p_one_sided']:.4f})")
    print("  Paired sign-flip dJ:")
    for k, v in p2_boltz_pooled["paired_signflip_dJ"].items():
        print(f"    {k:28s}: n={v['n']} Δ={v['delta']:+.4f} win={100*v['win_frac']:.1f}% p_1s={v['p_one_sided']:.4f} p_2s={v['p_two_sided']:.4f}")
    print("\n=== P2 UNSEEN PROTENIX-BASE + MSA (N=1,005) ===")
    for grp in ("pooled_all", "pooled_mid", "pooled_elite"):
        g = px_summary[grp]
        print(f"  {grp:12s}: n={g['n']} r={g['r']:+.4f} (p={g['p_one_sided']:.4f})")
    for t, td in px_summary["per_target"].items():
        print(f"  {t.upper()}: all r={td['all']['r']:+.3f} (p={td['all']['p_one_sided']:.4f}) | mid r={td['mid']['r']:+.3f} (p={td['mid']['p_one_sided']:.4f}) | elite r={td['elite']['r']:+.3f} (p={td['elite']['p_one_sided']:.4f})")
    print("  Head selectivity (21ER+9O0Z mid):", px_summary["head_selectivity_mid_21er_9o0z"])
    print("\n=== ML SIMPLIFICATION ABLATION MATRIX (LIVE 5-ORACLE m4_pkt) ===")
    for code, a in ablation_summary.items():
        c3 = f"core3={a['core3_mean_m4_pkt']:.3f} ({a['core3_delta']:+.3f})" if a["core3_mean_m4_pkt"] is not None else ""
        print(f"  {code:20s}: {a['wins_vs_locked']}/{a['n_targets']} wins | mean={a['mean_m4_pkt']:.3f} vs lock={a['mean_locked_m4_pkt']:.3f} (Δ={a['mean_delta_m4_pkt']:+.3f}) | {c3}")
    print(f"\n=== FIXED-DBMOL ALL-8: {fixed_dbmol_8t['all8_m4_pkt']:.3f} (UL63 wins {fixed_dbmol_8t['ul63_vs_fixed_dbmol_wins']}/8, Δ={fixed_dbmol_8t['ul63_vs_fixed_dbmol_delta']:+.3f}, p={fixed_dbmol_8t['ul63_vs_fixed_dbmol_p_2s']:.4f}) ===")
    print(f"WROTE {out_path}")


if __name__ == "__main__":
    main()

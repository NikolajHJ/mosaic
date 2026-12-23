#!/usr/bin/env python3
"""Direction D: Cross-Pocket Anchor Reusability, Pooled Sigma_fold, & Transfer-Residual Bridges (2P15 <-> 21ER).

Tests strictly WITHOUT molecule leakage (val_500 excluded from both source & target; disjoint molecule pools
tested alongside shared molecule pools):
  - D1: Zero-Shot Cross-Pocket Transfer (N_target = 0) in s_lig (768-d) & pocket-invariant (2,305-d) features,
        both raw and 30-seed mean-aligned (unsupervised pocket shift correction).
  - D2: Cross-Pocket Pooled Sigma_fold Whitening at small N_target = 30, 64, 256, 1000 (enriching target
        pocket covariance with 10k source-protein invariant trunks).
  - D3: Transfer-Residual Bridge T_0(U_inv; source 10k) + Delta_T(U_full; target N) vs Target-Only full_raw
        from scratch across N_target = 30, 64, 256, 1000, 3000, 10000!

Usage:
  python3 v2_cross_pocket_transfer.py \
    --bank-pt .../coati_unpaired_50k.pt \
    --trunks-a .../wide_trunks_2p15_pocket.pt --name-a 2p15 \
    --trunks-b .../wide_trunks_21er_blind.pt  --name-b 21er \
    --out-json .../iter12_cross_pocket_transfer.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from v2_wide_bridges import (
    AnchorSVD,
    _bw_transport_matrix,
    _solve_wsrc_loo_given_gamma,
    _tune_wsrc_gamma_and_alpha,
    compute_anchor_svd,
    fit_bridge,
    fit_pocket_feature_transform,
    participation_ratio,
)


def extract_invariant_raw(trunks: dict, pos: list[int], mode: str = "inv2305") -> torch.Tensor:
    """Build pocket-count-invariant raw trunk features [N, D_inv] with identical schema across all proteins."""
    sl = trunks["s_lig"][pos].float()  # [N, 768]
    if mode == "slig768":
        return sl
    zpl = trunks["z_pl"][pos].float()
    sp = trunks["s_pkt"][pos].float()
    cm = trunks["c_mean"][pos].float().reshape(-1, 1)
    n = len(pos)
    z3 = zpl.reshape(n, -1, 256)
    s3 = sp.reshape(n, -1, 384)
    feats = [
        sl,
        z3.mean(dim=1),
        z3.std(dim=1, unbiased=False),
        z3.amax(dim=1),
        s3.mean(dim=1),
        s3.std(dim=1, unbiased=False),
        cm,
    ]
    return torch.cat(feats, dim=1)  # 768 + 768 + 768 + 1 = 2305


def block_scale_fit_apply(X_tr: torch.Tensor, X_qs: list[torch.Tensor], mode: str):
    """Center & block-RMS-scale invariant features (NO per-sample F.normalize!)."""
    if mode == "slig768":
        slices = [(0, 768, 1.0)]
    else:
        slices = [
            (0, 768, 1.0),      # s_lig
            (768, 1024, 1.0),   # z_pl mean
            (1024, 1280, 1.0),  # z_pl std
            (1280, 1536, 1.0),  # z_pl max
            (1536, 1920, 1.0),  # s_pkt mean
            (1920, 2304, 1.0),  # s_pkt std
            (2304, 2305, 0.25), # c_mean
        ]
    mus, scales = [], []
    tr_parts = []
    for a, b, w in slices:
        blk = X_tr[:, a:b]
        mu = blk.mean(0, keepdim=True)
        bc = blk - mu
        sc = max(float(bc.pow(2).sum(1).mean().sqrt().item()), 1e-6)
        mus.append(mu)
        scales.append((a, b, w, sc))
        tr_parts.append((bc / sc) * w)
    out_tr = torch.cat(tr_parts, dim=1)

    outs = []
    for Xq in X_qs:
        parts = []
        for (mu, (a, b, w, sc)) in zip(mus, scales):
            parts.append(((Xq[:, a:b] - mu) / sc) * w)
        outs.append(torch.cat(parts, dim=1))
    return out_tr, outs, (mus, scales)


def eval_preds(Z_hat: torch.Tensor, Z_val: torch.Tensor, Y_ref_mu: torch.Tensor) -> dict:
    """Standard upstream diagnostics (strictly telemetry — downstream folding decides!)."""
    Zh = Z_hat.float()
    Zv = Z_val.float()
    mu = Y_ref_mu.float().reshape(1, -1)
    sse = float(((Zh - Zv) ** 2).sum().item())
    sst = float(((Zv - Zv.mean(0, keepdim=True)) ** 2).sum().item())
    fve = 1.0 - sse / max(sst, 1e-12)
    Sh = F.normalize(Zh - mu, dim=1) @ F.normalize(Zv - mu, dim=1).T
    ranks = (Sh.argsort(dim=1, descending=True) == torch.arange(len(Zv), device=Zv.device)[:, None]).nonzero()[:, 1]
    r1 = float((ranks == 0).float().mean().item())
    r5 = float((ranks < 5).float().mean().item())
    pr_hat = participation_ratio(Zh)
    pr_real = participation_ratio(Zv)
    rel_norm = float((Zh - mu).norm(dim=1).mean().item() / max((Zv - mu).norm(dim=1).mean().item(), 1e-8))
    # Local delta cosine on 500 deterministic pairs
    rng = np.random.default_rng(20261222)
    i1 = torch.from_numpy(rng.integers(0, len(Zv), 500)).to(Zv.device)
    i2 = torch.from_numpy(rng.integers(0, len(Zv), 500)).to(Zv.device)
    m = i1 != i2
    dh = Zh[i1[m]] - Zh[i2[m]]
    dv = Zv[i1[m]] - Zv[i2[m]]
    ld_cos = float(F.cosine_similarity(dh, dv, dim=1).mean().item())
    ld_l2 = float(((dh - dv).norm(dim=1) / dv.norm(dim=1).clamp_min(1e-6)).mean().item())
    return {
        "val_fve": round(fve, 4),
        "val_r1": round(r1, 4),
        "val_r5": round(r5, 4),
        "val_pr": round(pr_hat, 1),
        "real_pr": round(pr_real, 1),
        "rel_norm": round(rel_norm, 3),
        "ld_cos": round(ld_cos, 4),
        "ld_rel_l2": round(ld_l2, 3),
    }


@torch.no_grad()
def fit_pooled_sigma_bridge(
    U_tgt: torch.Tensor,
    Y_tgt: torch.Tensor,
    U_src_pool: torch.Tensor,
    Sigma_coati: torch.Tensor,
    mu_coati: torch.Tensor,
    with_covmatch: bool = True,
):
    """D2: Enrich target Sigma_fold using source-protein invariant trunks U_src_pool, tune beta & alpha on held-out target."""
    dev = U_tgt.device
    n_t, d = U_tgt.shape
    mu_xt = U_tgt.double().mean(0, keepdim=True)
    Xc_t = U_tgt.double() - mu_xt
    mu_yt = Y_tgt.double().mean(0, keepdim=True)
    Yc_t = Y_tgt.double() - mu_yt

    Xc_s = U_src_pool.double() - U_src_pool.double().mean(0, keepdim=True)
    C_s = (Xc_s.T @ Xc_s) / float(len(Xc_s))
    C_t = (Xc_t.T @ Xc_t) / float(n_t)
    # Rescale C_s to same trace as C_t so beta is a clean dimensionless mixing weight
    C_s = C_s * (C_t.trace() / C_s.trace().clamp_min(1e-12))

    # 20% holdout on target anchors to tune (beta, gamma, alpha) cleanly
    rng = np.random.default_rng(20261222)
    perm = rng.permutation(n_t)
    n_ho = max(8, min(200, n_t // 5))
    ho = torch.from_numpy(perm[:n_ho]).to(dev)
    fi = torch.from_numpy(perm[n_ho:]).to(dev)

    Xf = U_tgt[fi].double()
    mxf = Xf.mean(0, keepdim=True)
    Xfc = Xf - mxf
    Xhc = U_tgt[ho].double() - mxf
    Yf = Y_tgt[fi].double()
    myf = Yf.mean(0, keepdim=True)
    Yfc = Yf - myf
    Yhc = Y_tgt[ho].double() - myf
    C_tf = (Xfc.T @ Xfc) / float(len(fi))
    C_sf = C_s * (C_tf.trace() / C_s.trace().clamp_min(1e-12))
    eye_d = torch.eye(d, dtype=torch.float64, device=dev)

    best = None
    for beta in (0.0, 0.25, 0.50, 0.75, 0.90, 0.98):
        C_mix = (1.0 - beta) * C_tf + beta * C_sf
        C_mix = 0.5 * (C_mix + C_mix.T)
        ev, V = torch.linalg.eigh(C_mix)
        ev = ev.clamp_min(0.0)
        lam_bar = float(ev.sum().item()) / float(d)
        # Whitened coordinates of Xfc via regularized C_mix:
        for gamma in (0.10, 0.30, 0.60, 0.85, 1.0):
            ell = ((1.0 - gamma) * ev + gamma * lam_bar).clamp_min(1e-12 * max(lam_bar, 1e-12))
            # Solve (Xfc^T Xfc + a * V diag(ell) V^T) W = Xfc^T Yfc -> transform Xw = Xfc @ V @ ell^-1/2
            Xw_f = (Xfc @ V) * ell.rsqrt()[None, :]
            Xw_h = (Xhc @ V) * ell.rsqrt()[None, :]
            svd_w = compute_anchor_svd(Xw_f)
            sol = _solve_wsrc_loo_given_gamma(svd_w, Yfc, gamma=1.0)
            pred_h = Xw_h @ sol["W_lin"]
            mse = float(((pred_h - Yhc) ** 2).mean().item())
            if best is None or mse < best["mse"]:
                best = {"mse": mse, "beta": beta, "gamma": gamma}

    # Final refit on all n_t anchors
    beta, gamma = best["beta"], best["gamma"]
    C_mix = 0.5 * (((1.0 - beta) * C_t + beta * C_s) + ((1.0 - beta) * C_t + beta * C_s).T)
    ev, V = torch.linalg.eigh(C_mix)
    ev = ev.clamp_min(0.0)
    lam_bar = float(ev.sum().item()) / float(d)
    ell = ((1.0 - gamma) * ev + gamma * lam_bar).clamp_min(1e-12 * max(lam_bar, 1e-12))
    Xw = (Xc_t @ V) * ell.rsqrt()[None, :]
    svd_w = compute_anchor_svd(Xw)
    sol = _solve_wsrc_loo_given_gamma(svd_w, Yc_t, gamma=1.0)
    W_lin = (V * ell.rsqrt()[None, :]) @ sol["W_lin"]  # [d, 256]

    if with_covmatch:
        Y_oof = sol["loo_pred_c"]
        C_oof = ((Y_oof - Y_oof.mean(0)).T @ (Y_oof - Y_oof.mean(0))) / max(n_t - 1, 1)
        d_y = Y_tgt.shape[1]
        reg_src = min(0.35, float(d_y) / float(d_y + n_t))
        T_bw = _bw_transport_matrix(C_oof, Sigma_coati.to(dev, torch.float64), reg_src=reg_src, reg_tgt=1e-4)
        T_eff = 0.15 * torch.eye(d_y, dtype=torch.float64, device=dev) + 0.85 * T_bw
        W_lin = W_lin @ T_eff

    W_f = W_lin.float()
    mx_f = mu_xt.float()
    my_f = mu_yt.float()
    return (lambda Uq: my_f + (Uq.float() - mx_f) @ W_f), {"beta": beta, "gamma": gamma, "alpha_rel": sol["alpha_rel"]}


@torch.no_grad()
def run_direction(
    src_name: str,
    tgt_name: str,
    trunks_src: dict,
    trunks_tgt: dict,
    Z_50k: torch.Tensor,
    mu_coati: torch.Tensor,
    Sigma_coati: torch.Tensor,
    dev: torch.device,
) -> list[dict]:
    results = []
    ok_s = trunks_src["ok_mask"].numpy()
    ok_t = trunks_tgt["ok_mask"].numpy()
    bidx_s = trunks_src["bank_indices"]
    bidx_t = trunks_tgt["bank_indices"]
    assert bidx_s == bidx_t, "Source and target trunks must index the same anchor union!"

    val_pos = [p for p in trunks_tgt["val_500_union_pos"] if ok_s[p] and ok_t[p]]
    rand_all = [p for p in trunks_tgt["rand_10k_union_pos"] if ok_s[p] and ok_t[p]]
    # Strict molecule-disjoint split: src gets positions [2000:10000] (8,000 mols), tgt gets [0:2000] (up to 2,000 mols)!
    src_disjoint_pos = rand_all[2000:10000]
    tgt_pool_pos = rand_all[:2000]
    src_full_pos = rand_all[:10000]

    Z_val = Z_50k[[bidx_t[p] for p in val_pos]].to(dev)
    mu_y_ref = mu_coati.to(dev)

    print(f"\n==================== {src_name.upper()} -> {tgt_name.upper()} (val={len(val_pos)}) ====================", flush=True)

    # ---- D1: Zero-Shot Cross-Pocket Transfer (N_target = 0!) ----
    for feat_mode in ("slig768", "inv2305"):
        X_src_raw = extract_invariant_raw(trunks_src, src_full_pos, feat_mode).to(dev)
        X_tgt_val_raw = extract_invariant_raw(trunks_tgt, val_pos, feat_mode).to(dev)
        X_tgt_30_raw = extract_invariant_raw(trunks_tgt, tgt_pool_pos[:30], feat_mode).to(dev)
        Y_src = Z_50k[[bidx_s[p] for p in src_full_pos]].to(dev)

        U_src, [U_tgt_val, U_tgt_30], _ = block_scale_fit_apply(X_src_raw, [X_tgt_val_raw, X_tgt_30_raw], feat_mode)
        # Unsupervised 30-seed mean alignment (zero paired labels on target!)
        U_tgt_val_aligned = U_tgt_val - U_tgt_30.mean(0, keepdim=True) + U_src.mean(0, keepdim=True)

        svd_s = compute_anchor_svd(U_src)
        for op in ("PlainRidge", "wsrc_tuned", "CovMatch_BW_wsrc"):
            br = fit_bridge(op, U_src, Y_src, svd=svd_s, mu_coati=mu_coati, Sigma_coati=Sigma_coati)
            m_raw = eval_preds(br(U_tgt_val), Z_val, mu_y_ref)
            m_aln = eval_preds(br(U_tgt_val_aligned), Z_val, mu_y_ref)
            for tag, m in (("zero_shot_raw", m_raw), ("zero_shot_mean30", m_aln)):
                row = {"exp": "D1", "dir": f"{src_name}->{tgt_name}", "feat": feat_mode, "n_tgt": 0, "op": f"{op}_{tag}", **m}
                results.append(row)
                print(f"  [D1 {feat_mode:7s} N=    0] {row['op']:34s} | FVE={m['val_fve']:+6.3f} R@1={m['val_r1']:.3f} R@5={m['val_r5']:.3f} PR={m['val_pr']:4.1f} ldCos={m['ld_cos']:+6.3f}", flush=True)

    # Pre-fit BOTH inv2305 AND slig768 8,000-anchor molecule-disjoint source priors T_0 (100% unseen protein + unseen mols!)
    priors = {}
    for pmode in ("slig768", "inv2305"):
        X_sd_raw = extract_invariant_raw(trunks_src, src_disjoint_pos, pmode).to(dev)
        Y_sd = Z_50k[[bidx_s[p] for p in src_disjoint_pos]].to(dev)
        X_tv_raw = extract_invariant_raw(trunks_tgt, val_pos, pmode).to(dev)
        U_sd, [U_tv_s], p_stats = block_scale_fit_apply(X_sd_raw, [X_tv_raw], pmode)
        svd_sd = compute_anchor_svd(U_sd)
        priors[pmode] = {
            "U_sd": U_sd,
            "U_tv_s": U_tv_s,
            "stats": p_stats,
            "wsrc": fit_bridge("wsrc_tuned", U_sd, Y_sd, svd=svd_sd, mu_coati=mu_coati, Sigma_coati=Sigma_coati),
            "cm": fit_bridge("CovMatch_BW_wsrc", U_sd, Y_sd, svd=svd_sd, mu_coati=mu_coati, Sigma_coati=Sigma_coati),
        }

    # ---- D2 & D3: Small-N Target Adaptation (N_tgt = 30, 64, 256, 1000) vs Target-Only (30..10000) ----
    for n_tgt in (30, 64, 256, 1000, 3000, 10000):
        pos_t = rand_all[:n_tgt]
        Y_tgt = Z_50k[[bidx_t[p] for p in pos_t]].to(dev)

        # (A) Target-Only full_raw baseline (with our FIXED leak-free bridges!)
        tfm_full = fit_pocket_feature_transform(
            trunks_tgt["z_pl"][pos_t], trunks_tgt["s_pkt"][pos_t], trunks_tgt["s_lig"][pos_t], trunks_tgt["c_mean"][pos_t],
            dim_mode="full_raw", device=dev,
        )
        U_t_full = tfm_full.transform_blocks(
            trunks_tgt["z_pl"][pos_t], trunks_tgt["s_pkt"][pos_t], trunks_tgt["s_lig"][pos_t], trunks_tgt["c_mean"][pos_t]
        )
        U_v_full = tfm_full.transform_blocks(
            trunks_tgt["z_pl"][val_pos], trunks_tgt["s_pkt"][val_pos], trunks_tgt["s_lig"][val_pos], trunks_tgt["c_mean"][val_pos]
        )
        svd_tf = compute_anchor_svd(U_t_full)
        for op in ("PlainRidge", "wsrc_tuned", "CovMatch_BW_wsrc"):
            br = fit_bridge(op, U_t_full, Y_tgt, svd=svd_tf, mu_coati=mu_coati, Sigma_coati=Sigma_coati)
            m = eval_preds(br(U_v_full), Z_val, mu_y_ref)
            row = {"exp": "TargetOnly_Full", "dir": f"{src_name}->{tgt_name}", "feat": "full_raw", "n_tgt": n_tgt, "op": op, **m}
            results.append(row)
            print(f"  [TgtOnly  N={n_tgt:5d}] {op:34s} | FVE={m['val_fve']:+6.3f} R@1={m['val_r1']:.3f} R@5={m['val_r5']:.3f} PR={m['val_pr']:4.1f} ldCos={m['ld_cos']:+6.3f}", flush=True)

        if n_tgt > 1000:
            continue

        # (B) & (C): Test BOTH slig768 (pure ligand channel!) and inv2305 for D2 (Pooled Sigma_fold) and D3 (Transfer-Residual)!
        for pmode in ("slig768", "inv2305"):
            Pinfo = priors[pmode]
            X_t_p_raw = extract_invariant_raw(trunks_tgt, pos_t, pmode).to(dev)
            mus_s, scales_s = Pinfo["stats"]
            U_t_p_s = torch.cat([((X_t_p_raw[:, a:b] - mu) / sc) * w for mu, (a, b, w, sc) in zip(mus_s, scales_s)], dim=1)
            shift = U_t_p_s.mean(0, keepdim=True) - Pinfo["U_sd"].mean(0, keepdim=True)
            U_t_p_aln = U_t_p_s - shift
            U_v_p_aln = Pinfo["U_tv_s"] - shift

            # (B) D2: Pooled Cross-Pocket Sigma_fold Whitening
            for with_cm in (False, True):
                pred_d2, meta_d2 = fit_pooled_sigma_bridge(
                    U_t_p_aln, Y_tgt, Pinfo["U_sd"], Sigma_coati, mu_coati, with_covmatch=with_cm
                )
                m = eval_preds(pred_d2(U_v_p_aln), Z_val, mu_y_ref)
                op_nm = f"D2_Pool_{pmode}_CovMatch" if with_cm else f"D2_Pool_{pmode}_wsrc"
                row = {"exp": "D2_PooledSigma", "dir": f"{src_name}->{tgt_name}", "feat": pmode, "n_tgt": n_tgt, "op": op_nm, "meta": meta_d2, **m}
                results.append(row)
                print(f"  [D2 Pool  N={n_tgt:5d}] {op_nm:34s} | FVE={m['val_fve']:+6.3f} R@1={m['val_r1']:.3f} R@5={m['val_r5']:.3f} PR={m['val_pr']:4.1f} ldCos={m['ld_cos']:+6.3f} beta={meta_d2['beta']}", flush=True)

            # (C) D3: Transfer-Residual Bridge: Z_hat = wp * T_0(U_p; src 8k disjoint) + Delta_T(U_full; tgt N)!
            for prior_name, br_p in ((f"{pmode}_wsrc", Pinfo["wsrc"]), (f"{pmode}_CM", Pinfo["cm"])):
                P_t = br_p(U_t_p_aln).double()
                P_v = br_p(U_v_p_aln).double()
                Yc_t = Y_tgt.double() - Y_tgt.double().mean(0, keepdim=True)
                Pc_t = P_t - P_t.mean(0, keepdim=True)
                Pc_v = P_v - P_t.mean(0, keepdim=True)

                best_wp = None
                for wp in (0.25, 0.50, 0.75, 0.90, 1.0):
                    R_t = Yc_t - wp * Pc_t
                    sol_r = _solve_wsrc_loo_given_gamma(svd_tf, R_t, gamma=1.0)
                    total_loo_err = Yc_t - (wp * Pc_t + sol_r["loo_pred_c"])
                    mse = float((total_loo_err ** 2).sum().item())
                    if best_wp is None or mse < best_wp["mse"]:
                        best_wp = {"mse": mse, "wp": wp, "sol": sol_r}

                wp = best_wp["wp"]
                sol_r = best_wp["sol"]
                my_t = Y_tgt.double().mean(0, keepdim=True)
                pred_v = (my_t + wp * Pc_v + (U_v_full.double() - svd_tf.mu_x) @ sol_r["W_lin"]).float()
                m_plain = eval_preds(pred_v, Z_val, mu_y_ref)
                row1 = {"exp": "D3_TransferRes", "dir": f"{src_name}->{tgt_name}", "feat": f"{pmode}+full", "n_tgt": n_tgt, "op": f"D3_TrRes_{prior_name}", "wp": wp, **m_plain}
                results.append(row1)
                print(f"  [D3 TrRes N={n_tgt:5d}] {row1['op']:34s} | FVE={m_plain['val_fve']:+6.3f} R@1={m_plain['val_r1']:.3f} R@5={m_plain['val_r5']:.3f} PR={m_plain['val_pr']:4.1f} ldCos={m_plain['ld_cos']:+6.3f} wp={wp}", flush=True)

                Y_oof_tot = wp * Pc_t + sol_r["loo_pred_c"]
                C_oof = ((Y_oof_tot - Y_oof_tot.mean(0)).T @ (Y_oof_tot - Y_oof_tot.mean(0))) / max(n_tgt - 1, 1)
                d_y = Y_tgt.shape[1]
                T_bw = _bw_transport_matrix(C_oof, Sigma_coati.to(dev, torch.float64), reg_src=min(0.35, float(d_y) / float(d_y + n_tgt)), reg_tgt=1e-4)
                T_eff = 0.15 * torch.eye(d_y, dtype=torch.float64, device=dev) + 0.85 * T_bw
                pred_v_cm = (my_t + (wp * Pc_v + (U_v_full.double() - svd_tf.mu_x) @ sol_r["W_lin"]) @ T_eff).float()
                m_cm = eval_preds(pred_v_cm, Z_val, mu_y_ref)
                row2 = {"exp": "D3_TransferRes", "dir": f"{src_name}->{tgt_name}", "feat": f"{pmode}+full", "n_tgt": n_tgt, "op": f"D3_TrRes_{prior_name}_BW", "wp": wp, **m_cm}
                results.append(row2)
                print(f"  [D3 TrRes N={n_tgt:5d}] {row2['op']:34s} | FVE={m_cm['val_fve']:+6.3f} R@1={m_cm['val_r1']:.3f} R@5={m_cm['val_r5']:.3f} PR={m_cm['val_pr']:4.1f} ldCos={m_cm['ld_cos']:+6.3f} wp={wp}", flush=True)

    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bank-pt", required=True)
    ap.add_argument("--trunks-a", required=True)
    ap.add_argument("--name-a", default="2p15")
    ap.add_argument("--trunks-b", required=True)
    ap.add_argument("--name-b", default="21er")
    ap.add_argument("--out-json", required=True)
    args = ap.parse_args()

    t0 = time.time()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    bank = torch.load(args.bank_pt, map_location="cpu", weights_only=False)
    trunks_a = torch.load(args.trunks_a, map_location="cpu", weights_only=False)
    trunks_b = torch.load(args.trunks_b, map_location="cpu", weights_only=False)

    Z_50k = bank["Z_50k"].float()
    mu_coati = bank["mu_coati"].double()
    Sigma_coati = bank["Sigma_coati"].double()

    rows = []
    rows.extend(run_direction(args.name_a, args.name_b, trunks_a, trunks_b, Z_50k, mu_coati, Sigma_coati, dev))
    rows.extend(run_direction(args.name_b, args.name_a, trunks_b, trunks_a, Z_50k, mu_coati, Sigma_coati, dev))

    out = {"elapsed_s": round(time.time() - t0, 1), "rows": rows}
    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps(out, indent=2))
    print(f"\nSAVED {args.out_json} ({len(rows)} rows) in {out['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()

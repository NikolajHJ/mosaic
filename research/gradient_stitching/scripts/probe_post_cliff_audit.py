#!/usr/bin/env python3
"""Post-Cliff-Fix Mechanistic & Fairness Audit (Free HPC CPU, ~4 min/protein).

Closes every pre-lockdown theoretical & adversarial-exam CPU gap under the EXACT
post-cliff-fix Tikhonov condition-number floor:
    lam_floor = max(1.0 * tr_m, kappa_floor * ev_max)  (default kappa_floor = 0.01)

Blocks per protein (strictly 5-fold OOF on N=1,500 anchors):
  B1. Pre-fix vs Post-fix Spectral Cliff & Sensitivity Sweep (kappa_floor in {0.0, 0.003, 0.01, 0.03}):
      - cliff_W_pct (% ||W||_F^2 in dead subspace s^2 <= 1e-3 * ev_max), ||W||_F, cond(Sigma+gam I),
        per-block OOF R^2, local neighbor dir_spearman, lift_all, lift_elite.
      - Also runs the identical sweep on CDDD (512-D) and LOL-BO (256-D) on 21ER/9THT/36EN!
  B2. 2-Hop W_z2u_raw Hidden-Asymmetry Audit (both N=1,500 and full trunks if available):
      - Exact chosen_a, effective lam/n, cliff_W_pct for W_z2u_raw (with current tr_mz=sum/dx vs tr_m=sum/n).
  B3. Post-Cliff-Fix Block 1 Signal Anatomy:
      - 1hZ_RawDual_fix vs 1hZ_RawDual_prefix vs 1hZ_ConstMeanG_fix vs M1_ScalarZ_Jbal vs raw2hZ_fix
        across all 3 objectives (balanced, affinity, interface).
      - Exact per-block span vs joint span OutOfSpan decomposition (corrects .tex overclaim).
      - 40->10 surrogate screening OOF Spearman rho (1hZ linear vs 2hZ Pairformer) explaining 3ZME Goodhart.
  B4. Post-Cliff-Fix 1-Step vs 24-Step (msSat) Trajectory Curve:
      - Traces steps t in {1, 2, 4, 8, 16, 24} for BOTH pre-fix and post-fix bridges:
        sat_rate, ms_active_end, dM_Z50k, norm_ratio, dir_spearman, lift_all, lift_elite.
      - Directly proves WHY msSat flipped from winning pre-fix to losing post-fix!
  B5. De-Handicapped NNMLP Fairness Test (Examiner Attack #5):
      - Compares RawDual_fix vs (a) original NNMLP (z-scored 1/sx, joint MSE) vs
        (b) NNMLP_fair (isotropic RMS scaling X/x_rms, separate Conf/Aff heads, Dropout=0.3, wd in {0.05, 0.3, 1.0}).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

APTS_ROOT = Path(os.environ.get("APTS_ROOT", "/work3/s224177/stitching_mol_20261219/v2"))
PILOT_ROOT = Path("/work3/s224177/grad_stitch_pilot_20261227")
sys.path.insert(0, str(APTS_ROOT / "scripts"))
sys.path.insert(0, str(PILOT_ROOT / "scripts"))

from grad_stitch_m2_lab import spearman_np
from load_anchors import load_ready_anchors
from probe_fast5m import TARGETS, CPUFrozenBoltzHeads, fit_dual_ridge, make_folds, scale_views, split_g_blocks
from probe_oscar3_7p import eval_dz_alignment
from probe_signal_anatomy_7p import compute_readout_grads, train_nn_bridge_cpu, nn_predict_and_pullback
from v2_iter17_v3_active import extract_ml3_views

BANKS = {
    "coati": "/work3/s224177/stitching_mol_20261219/v2/data/coati_bank_50k/coati_unpaired_50k.pt",
    "cddd": "/work3/s224177/xgen_bench_20261224/cddd_unpaired_50k.pt",
    "lolbo": "/work3/s224177/smited_check_20261224/lolbo_unpaired_50k.pt",
}


def fit_primal_ridge_cliff(
    X: torch.Tensor,
    Y: torch.Tensor,
    kappa_floor: float = 0.01,
    tr_floor_mult: float = 1.0,
    lam_grid: tuple[float, ...] = (1e-2, 3e-2, 1e-1, 3e-1, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0),
) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
    """Exact primal SVD LOO ridge with optional spectral condition-number floor."""
    Xd, Yd = X.double(), Y.double()
    n, dx = int(Xd.shape[0]), int(Xd.shape[1])
    xm = Xd.mean(0, keepdim=True)
    ym = Yd.mean(0, keepdim=True)
    Xc, Yc = Xd - xm, Yd - ym
    U, S, Vh = torch.linalg.svd(Xc, full_matrices=False)
    s2 = S * S
    UtY = U.T @ Yc
    tr_m = max(float(s2.sum().item()) / max(n, 1), 1e-12)
    ev_max = float(s2.max().item()) if s2.numel() > 0 else tr_m
    if kappa_floor > 0.0 or tr_floor_mult > 0.0:
        lam_floor = max(float(tr_floor_mult) * tr_m, float(kappa_floor) * ev_max)
    else:
        lam_floor = 0.0
    eff_grid = [float(m) * tr_m for m in lam_grid if float(m) * tr_m >= lam_floor * 0.999]
    if lam_floor > 0.0 and (not eff_grid or abs(eff_grid[0] - lam_floor) > 1e-6 * lam_floor):
        eff_grid = [lam_floor] + [l for l in eff_grid if l > lam_floor * 1.001]
    if not eff_grid:
        eff_grid = [max(tr_m, lam_floor)]

    U32, Yc32, UtY32, s2_32 = U.float(), Yc.float(), UtY.float(), s2.float()
    best_lam, best_err = eff_grid[0], float("inf")
    for lam in eff_grid:
        filt = s2_32 / (s2_32 + float(lam))
        h = (U32 * U32) @ filt + 1.0 / max(n, 1)
        Yh = U32 @ (filt[:, None] * UtY32)
        res = (Yc32 - Yh) / (1.0 - h).clamp_min(1e-4)[:, None]
        err = float(res.pow(2).mean().item())
        if err < best_err:
            best_err, best_lam = err, float(lam)
    w_s = S / (s2 + best_lam)
    W = ((Vh.T * w_s[None, :]) @ UtY).float()
    b = (ym - xm @ W.double()).reshape(-1).float()

    # Diagnostics
    n_act = int((s2 > 1e-3 * max(ev_max, 1e-12)).sum().item())
    w_tot = float(W.pow(2).sum().item()) + 1e-12
    if n_act < int(Vh.shape[0]):
        V_act = Vh[:n_act].float()
        w_in = float((V_act @ W).pow(2).sum().item())
        cliff_pct = round(100.0 * max(0.0, 1.0 - w_in / w_tot), 2)
    else:
        cliff_pct = 0.0
    y_var = max(float(Yc.pow(2).mean().item()), 1e-12)
    diag = {
        "lam": round(best_lam, 3),
        "a_eff": round(best_lam / tr_m, 4),
        "lam_over_evmax": round(best_lam / max(ev_max, 1e-12), 5),
        "cond_bound": round((ev_max + best_lam) / max(best_lam, 1e-12), 1),
        "n_active": n_act,
        "dx": dx,
        "cliff_W_pct": cliff_pct,
        "W_fro": round(math.sqrt(w_tot), 3),
        "loo_r2": round(1.0 - best_err / y_var, 4),
    }
    return W, b, diag


def fit_blockwise_cliff(
    X: torch.Tensor, G_views: list[torch.Tensor], kappa_floor: float = 0.01, tr_floor_mult: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor, list[dict[str, Any]]]:
    Ws, bs, diags = [], [], []
    for gv in G_views:
        Wi, bi, di = fit_primal_ridge_cliff(X, gv, kappa_floor=kappa_floor, tr_floor_mult=tr_floor_mult)
        Ws.append(Wi)
        bs.append(bi)
        diags.append(di)
    return torch.cat(Ws, dim=1), torch.cat(bs, dim=0), diags


def train_fair_nnmlp_blocks(
    X_tr: torch.Tensor, G_views_tr: list[torch.Tensor], seed: int = 0, wd: float = 0.3, dropout: float = 0.3, steps: int = 400,
) -> tuple[list[nn.Module], dict[str, Any]]:
    """De-handicapped MLP baseline:
    1) Isotropic RMS input scaling (NO per-coord 1/sx dead-dim blow-up!).
    2) Two separate heads: Conf head (z_pl, z_lp, s_lig) and Aff head (g1, g2) so 4,992 noisy conf dims cannot drown 256 aff dims.
    3) Tuned weight decay + Dropout(0.3) + cosine LR with validation early stopping.
    """
    torch.manual_seed(seed)
    n, dx = int(X_tr.shape[0]), int(X_tr.shape[1])
    perm = torch.randperm(n, generator=torch.Generator().manual_seed(seed + 13))
    n_va = max(32, int(0.12 * n))
    va_i, tr_i = perm[:n_va], perm[n_va:]

    mx = X_tr[tr_i].mean(0, keepdim=True)
    x_rms = float((X_tr[tr_i] - mx).pow(2).sum(1).mean().sqrt().item()) / math.sqrt(float(dx))
    x_rms = max(x_rms, 1e-4)
    Xn_tr = (X_tr[tr_i] - mx) / x_rms
    Xn_va = (X_tr[va_i] - mx) / x_rms

    Y_groups = [torch.cat(G_views_tr[:3], dim=1), torch.cat(G_views_tr[3:], dim=1)]
    nets, y_stats = [], []
    for gi, Yg in enumerate(Y_groups):
        my = Yg[tr_i].mean(0, keepdim=True)
        # Per-group scalar RMS (preserves relative block weighting without blowing up tiny coords)
        sy = max(float((Yg[tr_i] - my).pow(2).mean().sqrt().item()), 1e-4)
        Yn_tr = (Yg[tr_i] - my) / sy
        Yn_va = (Yg[va_i] - my) / sy
        dy = int(Yg.shape[1])
        h = 256 if gi == 1 else 384
        net = nn.Sequential(
            nn.Linear(dx, h), nn.LayerNorm(h), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(h, h), nn.LayerNorm(h), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(h, dy),
        )
        opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=float(wd))
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=1e-4)
        best_va, best_st = float("inf"), None
        bs = min(256, len(tr_i))
        for st in range(1, steps + 1):
            net.train()
            bi = torch.randint(0, len(tr_i), (bs,))
            loss = F.mse_loss(net(Xn_tr[bi]), Yn_tr[bi])
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            opt.step()
            sched.step()
            if st % 20 == 0 or st == steps:
                net.eval()
                with torch.no_grad():
                    vl = float(F.mse_loss(net(Xn_va), Yn_va).item())
                if vl < best_va:
                    best_va = vl
                    best_st = {k: v.detach().clone() for k, v in net.state_dict().items()}
        if best_st is not None:
            net.load_state_dict(best_st)
        net.eval()
        nets.append(net)
        y_stats.append((my, sy, best_va))
    return nets, {"mx": mx, "x_rms": x_rms, "y_stats": y_stats, "dims": [int(g.shape[1]) for g in Y_groups]}


def eval_fair_nnmlp_blocks(
    nets: list[nn.Module], meta: dict[str, Any], X: torch.Tensor, grad_G: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    mx, x_rms = meta["mx"], meta["x_rms"]
    d0 = meta["dims"][0]
    g_parts = [grad_G[:, :d0].float(), grad_G[:, d0:].float()]
    Xn = ((X.float() - mx) / x_rms).detach().clone().requires_grad_(True)
    y_hats = []
    tot_dot = 0.0
    for net, (my, sy, _), gp in zip(nets, meta["y_stats"], g_parts):
        yh = net(Xn) * sy + my
        y_hats.append(yh)
        tot_dot = tot_dot + (yh * gp).sum()
    (grad_Xn,) = torch.autograd.grad(tot_dot, Xn)
    dX = (grad_Xn / x_rms).detach()
    return torch.cat(y_hats, dim=1).detach(), dX


def trace_multistep_curve(
    heads: CPUFrozenBoltzHeads,
    Z_sel: torch.Tensor,
    G_sel: torch.Tensor,
    W_fold: dict[int, torch.Tensor],
    fold_groups: list[tuple[int, torch.Tensor]],
    g_dims: list[int],
    P: int,
    mw_s: list[float],
    nl_s: list[int],
    c_aff: float,
    z_rms: float,
    Z_anc: torch.Tensor,
    J_true: np.ndarray,
    sel_idx: list[int],
    nn_loc_sel: torch.Tensor,
    Z_mean_50k: torch.Tensor,
    Vt_50k: torch.Tensor,
    sig_50k: torch.Tensor,
    n_low_split: int = 40,
) -> dict[str, Any]:
    """Exact mirror of grad_stitch_m2_lab msSat ascent at steps {1,2,4,8,16,24}."""
    K, dx = int(Z_sel.shape[0]), int(Z_sel.shape[1])
    Z_cur = Z_sel.clone().float()
    G_cur = G_sel.clone().float()
    active = torch.ones(K, dtype=torch.bool)
    step_lr = 0.03 * z_rms
    r_cap = 0.50 * z_rms
    out: dict[str, Any] = {}
    checkpoints = {1, 2, 4, 8, 16, 24}

    for st in range(1, 25):
        G_var = G_cur.detach().clone().requires_grad_(True)
        zc_pl, zc_lp, sc_lig, g1, g2 = split_g_blocks(G_var, g_dims, P)
        L_cur, info = heads.eval_heads(zc_pl, zc_lp, sc_lig, g1, g2, mw=mw_s, n_lig_tokens=nl_s, obj_name="balanced", c_aff=c_aff)
        (gG,) = torch.autograd.grad(L_cur.sum(), G_var)
        sat_mask = (info["pkt_ip"].detach() >= 0.92) | (info["aff_prob"].detach() >= 0.92)
        active = active & (~sat_mask)

        dZ_step = torch.zeros_like(Z_cur)
        for f, idxf in fold_groups:
            dZ_step[idxf] = gG[idxf].float() @ W_fold[f].float().T
        dZ_n = F.normalize(dZ_step, dim=1)
        dz_add = dZ_n * step_lr * active.float()[:, None]
        Z_new = Z_cur + dz_add
        delta_tot = Z_new - Z_sel
        d_norm = delta_tot.norm(dim=1, keepdim=True).clamp_min(1e-8)
        scale = torch.clamp(r_cap / d_norm, max=1.0)
        Z_new = Z_sel + delta_tot * scale
        dz_actual = Z_new - Z_cur
        # Linear update to G_cur via W
        for f, idxf in fold_groups:
            G_cur[idxf] = G_cur[idxf] + dz_actual[idxf] @ W_fold[f].float()
        Z_cur = Z_new

        if st in checkpoints:
            dZ_cum = Z_cur - Z_sel
            al = eval_dz_alignment(dZ_cum, sel_idx, Z_anc, J_true, nn_loc_sel, n_low_split=n_low_split)
            # Mahalanobis distance in 50k active subspace
            zc_50 = (Z_cur - Z_mean_50k) @ Vt_50k.T
            dM = float((zc_50 / sig_50k[None, :]).norm(dim=1).mean().item()) / math.sqrt(float(len(sig_50k)))
            nr = float((Z_cur.norm(dim=1) / Z_sel.norm(dim=1).clamp_min(1e-6)).mean().item())
            out[f"t{st}"] = {
                **al,
                "active_frac": round(float(active.float().mean().item()), 3),
                "sat_frac": round(float(sat_mask.float().mean().item()), 3),
                "dM_norm": round(dM, 3),
                "norm_ratio": round(nr, 4),
                "step_disp_over_zrms": round(float((Z_cur - Z_sel).norm(dim=1).mean().item() / max(z_rms, 1e-6)), 3),
            }
    return out


def audit_w_z2u_raw(Z_trk: torch.Tensor, v_trk: list[torch.Tensor]) -> dict[str, Any]:
    """Exact audit of grad_stitch_m2_lab.py:2274-2298 W_z2u_raw (Hop 1 of raw2hZ)."""
    Zd = Z_trk.double()
    n, dx = int(Zd.shape[0]), int(Zd.shape[1])
    Zc = Zd - Zd.mean(0, keepdim=True)
    Uz, sz, Vtz = torch.linalg.svd(Zc, full_matrices=False)
    s2z = sz * sz
    ev_max = float(s2z.max().item())
    n_act = int((s2z > 1e-3 * max(ev_max, 1e-12)).sum().item())
    V_act = Vtz[:n_act].float()
    tr_mz_dx = max(float(s2z.sum().item()) / float(dx), 1e-12)
    tr_mz_n = max(float(s2z.sum().item()) / float(n), 1e-12)

    means = [v.float().mean(0, keepdim=True) for v in v_trk]
    scales = [
        max(float((v.float() - mu).pow(2).sum(1).mean().sqrt().item()), 1e-6) * (4.0 if int(v.shape[1]) == 1 else 1.0)
        for v, mu in zip(v_trk, means)
    ]
    chosen_as, cliff_pcts, lam_over_ev = [], [], []
    for v, mu, sc in zip(v_trk, means, scales):
        Yc = ((v.float() - mu) / sc).double()
        Yc = Yc - Yc.mean(0, keepdim=True)
        UtY = Uz.T @ Yc
        best_v = None
        for a in (0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0):
            lam = float(a) * tr_mz_dx
            f = s2z / (s2z + lam)
            h = (Uz * Uz) @ f + (1.0 / float(n))
            Y_hat = Uz @ (f[:, None] * UtY)
            loo_err = (Yc - Y_hat) / (1.0 - h).clamp_min(1e-4)[:, None]
            mse = float(loo_err.pow(2).mean().item())
            if best_v is None or mse < best_v[0]:
                best_v = (mse, a, lam, loo_err)
        _, a_v, lam_v, loo_err_v = best_v
        r2_coord = 1.0 - (loo_err_v.pow(2).sum(dim=0) / Yc.pow(2).sum(dim=0).clamp_min(1e-12))
        W_v = (Vtz.T @ ((sz / (s2z + lam_v))[:, None] * UtY)).float()
        W_v[:, ~(r2_coord > 0.005)] = 0.0
        w_tot = float(W_v.pow(2).sum().item()) + 1e-12
        w_in = float((V_act @ W_v).pow(2).sum().item()) if n_act < dx else w_tot
        chosen_as.append(a_v)
        cliff_pcts.append(round(100.0 * max(0.0, 1.0 - w_in / w_tot), 2))
        lam_over_ev.append(round(lam_v / max(ev_max, 1e-12), 5))
    return {
        "N_trk": n,
        "dx": dx,
        "n_active": n_act,
        "scale_ratio_n_over_dx": round(float(n) / float(dx), 2),
        "chosen_a_per_view": chosen_as,
        "cliff_W_pct_per_view": cliff_pcts,
        "cliff_W_pct_mean": round(float(np.mean(cliff_pcts)), 2),
        "lam_over_evmax_per_view": lam_over_ev,
    }


def run_target(target: str) -> dict[str, Any]:
    t0 = time.time()
    torch.set_num_threads(min(8, os.cpu_count() or 4))
    heads = CPUFrozenBoltzHeads()
    sel = [t for t in TARGETS if t[0] == target.lower()]
    tgt, tpt, adir = sel[0]
    trunks = torch.load(tpt, map_location="cpu", weights_only=False)
    pre_bank = load_ready_anchors(adir, max_anchors=1500)
    Z_50k = torch.load(BANKS["coati"], map_location="cpu", weights_only=False)["Z_50k"].float()

    bidx_to_pos = {int(bi): pi for pi, bi in enumerate(trunks["bank_indices"])}
    keep_i, p_tpos, p_bidx = [], [], []
    for idx_p, (bi, smi_p) in enumerate(zip(pre_bank["bank_idx"].tolist(), pre_bank["smiles"])):
        bi_int = int(bi)
        if bi_int in bidx_to_pos:
            pos_p = bidx_to_pos[bi_int]
            assert trunks["smiles"][pos_p] == smi_p
            keep_i.append(idx_p); p_tpos.append(pos_p); p_bidx.append(bi_int)
    N = len(keep_i)
    idx_t = torch.tensor(keep_i, dtype=torch.long)
    scores = [pre_bank["scores"][i] for i in keep_i]
    G_views = [
        pre_bank["z_conf_pl"][idx_t].reshape(N, -1).float(),
        pre_bank["z_conf_lp"][idx_t].reshape(N, -1).float(),
        pre_bank["s_conf_lig"][idx_t].reshape(N, -1).float(),
        pre_bank["g1_pre"][idx_t].reshape(N, -1).float(),
        pre_bank["g2_pre"][idx_t].reshape(N, -1).float(),
    ]
    P = int(pre_bank["z_conf_pl"].shape[1])
    g_dims = [int(v.shape[1]) for v in G_views]
    G_cat = torch.cat(G_views, dim=1)
    Z_anc = Z_50k[p_bidx].float()
    z_rms = float((Z_anc - Z_anc.mean(0, keepdim=True)).pow(2).sum(1).mean().sqrt().item())

    # 50k Mahalanobis geometry
    Z_mean_50k = Z_50k.mean(0, keepdim=True)
    _, S50, Vh50 = torch.linalg.svd((Z_50k - Z_mean_50k).double(), full_matrices=False)
    sig50 = (S50 / math.sqrt(float(Z_50k.shape[0]))).clamp_min(1e-4)
    km50 = int((sig50 > 1e-3 * sig50[0]).sum().item())
    Vt_50k = Vh50[:km50].float()
    sig_50k = sig50[:km50].float()

    mw_list = [float(s.get("mw", 380.0)) for s in scores]
    nlig_list = [int(pre_bank["n_lig_tokens"][i].item()) for i in keep_i]
    true_aff_v = np.array([float(s["aff_val"]) for s in scores], dtype=np.float64)
    c_aff = float(np.percentile(-true_aff_v, 85))

    grad_G_obj, J_obj = {}, {}
    for oname in ("balanced", "affinity", "interface"):
        gG, inf = compute_readout_grads(heads, G_cat, g_dims, P, mw_list, nlig_list, oname, c_aff)
        grad_G_obj[oname] = gG
        J_obj[oname] = inf["L_head"]

    Z_norm = F.normalize(Z_anc.double(), dim=1)
    cos_ZZ = Z_norm @ Z_norm.T
    cos_ZZ.fill_diagonal_(-2.0)
    nn_all = torch.topk(cos_ZZ, k=60, dim=1).indices
    nn_local_all, nn_shell_all = nn_all[:, :15], nn_all[:, 15:60]

    rng = np.random.default_rng(42)
    order_J = np.argsort(J_obj["balanced"])
    elite_idx = order_J[-40:].tolist()
    rand_pool = [i for i in range(N) if i not in set(elite_idx)]
    rand_idx = rng.choice(rand_pool, size=40, replace=False).tolist()
    sel_80 = rand_idx + elite_idx
    nn_loc_80, nn_sh_80 = nn_local_all[sel_80], nn_shell_all[sel_80]
    fold = make_folds(N, k=5, seed=7)
    fold_sel = [int(fold[i]) for i in sel_80]
    fold_groups = [(f, torch.tensor([ri for ri in range(80) if fold_sel[ri] == f], dtype=torch.long)) for f in range(5)]
    fold_groups = [(f, idx_f) for f, idx_f in fold_groups if len(idx_f) > 0]

    out: dict[str, Any] = {"target": tgt, "N": N, "P": P, "D_G": int(G_cat.shape[1])}

    # -------------------------------------------------------------------------
    # B1: kappa_floor sensitivity sweep on COATI (+ CDDD & LOL-BO on 21er/9tht/36en)
    # -------------------------------------------------------------------------
    b1: dict[str, Any] = {}
    W_folds_by_kappa: dict[str, dict[int, torch.Tensor]] = {}
    Ghat_by_kappa: dict[str, torch.Tensor] = {}
    for label, kf, tf in [("prefix_0", 0.0, 0.0), ("k0003", 0.003, 1.0), ("k001_ours", 0.01, 1.0), ("k003", 0.03, 1.0)]:
        dZ_bal = torch.zeros_like(Z_anc)
        Ghat = torch.zeros_like(G_cat)
        W_f: dict[int, torch.Tensor] = {}
        f_diags = []
        for f in range(5):
            tr = torch.tensor([i for i in range(N) if fold[i] != f], dtype=torch.long)
            va = torch.tensor([i for i in range(N) if fold[i] == f], dtype=torch.long)
            W, b, diags = fit_blockwise_cliff(Z_anc[tr], [gv[tr] for gv in G_views], kappa_floor=kf, tr_floor_mult=tf)
            W_f[f] = W
            f_diags.append(diags)
            Ghat[va] = Z_anc[va] @ W + b[None, :]
            dZ_bal[va] = grad_G_obj["balanced"][va] @ W.T
        W_folds_by_kappa[label] = W_f
        Ghat_by_kappa[label] = Ghat
        al = eval_dz_alignment(dZ_bal[sel_80], sel_80, Z_anc, J_obj["balanced"], nn_loc_80, nn_sh_80, n_low_split=40)
        # Surrogate 40->10 OOF rho via frozen heads on Ghat
        with torch.no_grad():
            zc_pl, zc_lp, sc_lig, g1, g2 = split_g_blocks(Ghat, g_dims, P)
            L_hat, _ = heads.eval_heads(zc_pl, zc_lp, sc_lig, g1, g2, mw=mw_list, n_lig_tokens=nlig_list, obj_name="balanced", c_aff=c_aff)
        surr_rho = round(spearman_np(L_hat.numpy(), J_obj["balanced"]), 4)
        cliff_b = [round(float(np.mean([fd[bi]["cliff_W_pct"] for fd in f_diags])), 2) for bi in range(5)]
        r2_b = [round(float(np.mean([fd[bi]["loo_r2"] for fd in f_diags])), 4) for bi in range(5)]
        wfro_b = [round(float(np.mean([fd[bi]["W_fro"] for fd in f_diags])), 2) for bi in range(5)]
        b1[label] = {
            **al, "surr_oof_rho": surr_rho, "cliff_W_pct_blocks": cliff_b,
            "cliff_W_pct_mean": round(float(np.mean(cliff_b)), 2),
            "r2_blocks": r2_b, "W_fro_blocks": wfro_b,
            "cond_bound_mean": round(float(np.mean([fd[bi]["cond_bound"] for fd in f_diags for bi in range(5)])), 1),
        }
    out["B1_coati_kappa_sweep"] = b1

    # Multi-decoder kappa sweep on 21er/9tht/36en
    if tgt in ("21er", "9tht", "36en"):
        dec_out = {}
        for dec_name in ("cddd", "lolbo"):
            bk = torch.load(BANKS[dec_name], map_location="cpu", weights_only=False)
            Z_d50, okm = bk["Z_50k"].float(), bk.get("ok_mask")
            vpos = [i for i, bi in enumerate(p_bidx) if (okm is None or bool(okm[bi])) and bool(torch.isfinite(Z_d50[bi]).all())]
            idx_v = torch.tensor(vpos, dtype=torch.long)
            Zd = Z_d50[[p_bidx[i] for i in vpos]].float()
            Gv_d = [gv[idx_v] for gv in G_views]
            gG_d = grad_G_obj["balanced"][idx_v]
            J_d = J_obj["balanced"][vpos]
            Nd = len(vpos)
            fd_d = make_folds(Nd, k=5, seed=7)
            Zdn = F.normalize(Zd.double(), dim=1)
            cs = Zdn @ Zdn.T; cs.fill_diagonal_(-2.0)
            nn_d = torch.topk(cs, k=15, dim=1).indices
            ord_d = np.argsort(J_d)
            sel_d = ord_d[:40].tolist() + ord_d[-40:].tolist()
            d_res = {}
            for label, kf, tf in [("prefix_0", 0.0, 0.0), ("k001_ours", 0.01, 1.0), ("k003", 0.03, 1.0)]:
                dZ_d = torch.zeros_like(Zd)
                f_dg = []
                for f in range(5):
                    tr = torch.tensor([i for i in range(Nd) if fd_d[i] != f], dtype=torch.long)
                    va = torch.tensor([i for i in range(Nd) if fd_d[i] == f], dtype=torch.long)
                    W, _, dg = fit_blockwise_cliff(Zd[tr], [gv[tr] for gv in Gv_d], kappa_floor=kf, tr_floor_mult=tf)
                    f_dg.append(dg)
                    dZ_d[va] = gG_d[va] @ W.T
                al_d = eval_dz_alignment(dZ_d[sel_d], sel_d, Zd, J_d, nn_d[sel_d], n_low_split=40)
                d_res[label] = {
                    **al_d,
                    "n_active": f_dg[0][0]["n_active"],
                    "dx": f_dg[0][0]["dx"],
                    "cliff_W_pct_mean": round(float(np.mean([fd[bi]["cliff_W_pct"] for fd in f_dg for bi in range(5)])), 2),
                }
            dec_out[dec_name] = d_res
        out["B1_other_decoders_kappa"] = dec_out

    # -------------------------------------------------------------------------
    # B2: 2-Hop W_z2u_raw Audit (N=1,500 anchors) + 2-Hop OOF alignment & surrogate rho
    # -------------------------------------------------------------------------
    t_views = extract_ml3_views(trunks, p_tpos, (21, 42, 63))
    out["B2_w_z2u_raw_1500"] = audit_w_z2u_raw(Z_anc, t_views)
    # Also audit full 10k trunks if available
    if len(trunks["bank_indices"]) >= 5000:
        pos_all = list(range(len(trunks["bank_indices"])))
        bidx_all = [int(x) for x in trunks["bank_indices"]]
        t_views_all = extract_ml3_views(trunks, pos_all, (21, 42, 63))
        out["B2_w_z2u_raw_full"] = audit_w_z2u_raw(Z_50k[bidx_all].float(), t_views_all)
        del t_views_all

    # -------------------------------------------------------------------------
    # B3: Post-Cliff-Fix Block 1 Anatomy (1hZ_fix vs ConstMeanG vs ScalarZ vs 2hZ)
    #     + Per-block vs Joint OutOfSpan exact decomposition
    # -------------------------------------------------------------------------
    X_ml3, _, _, _ = scale_views(t_views)
    b3_obj: dict[str, Any] = {}
    # Fit 2hZ OOF surrogate & gradient once (Hop1 Z->X_ml3 with cliff fix, Hop2 X_ml3->G dual ridge)
    Ghat_2hZ = torch.zeros_like(G_cat)
    W2h_chain_folds: dict[int, torch.Tensor] = {}
    for f in range(5):
        tr = torch.tensor([i for i in range(N) if fold[i] != f], dtype=torch.long)
        va = torch.tensor([i for i in range(N) if fold[i] == f], dtype=torch.long)
        W_h1, b_h1, _ = fit_primal_ridge_cliff(Z_anc[tr], X_ml3[tr], kappa_floor=0.01, tr_floor_mult=1.0)
        Ws2, bs2 = [], []
        for gv in G_views:
            w2, b2, _ = fit_dual_ridge(X_ml3[tr], gv[tr])
            Ws2.append(w2); bs2.append(b2)
        W_h2 = torch.cat(Ws2, dim=1)
        b_h2 = torch.cat(bs2, dim=0)
        Ghat_2hZ[va] = X_ml3[va] @ W_h2 + b_h2[None, :]
        W2h_chain_folds[f] = W_h1 @ W_h2  # [dx, D_G]
    with torch.no_grad():
        zc_pl, zc_lp, sc_lig, g1, g2 = split_g_blocks(Ghat_2hZ, g_dims, P)
        L_hat_2h, _ = heads.eval_heads(zc_pl, zc_lp, sc_lig, g1, g2, mw=mw_list, n_lig_tokens=nlig_list, obj_name="balanced", c_aff=c_aff)
    surr_2h_rho = round(spearman_np(L_hat_2h.numpy(), J_obj["balanced"]), 4)

    for oname in ("balanced", "affinity", "interface"):
        gG = grad_G_obj[oname]
        Jv = J_obj[oname]
        dZ_1h_fix = torch.zeros_like(Z_anc)
        dZ_1h_pre = torch.zeros_like(Z_anc)
        dZ_const_fix = torch.zeros_like(Z_anc)
        dZ_scalar = torch.zeros_like(Z_anc)
        dZ_2h_fix = torch.zeros_like(Z_anc)
        for f in range(5):
            tr = torch.tensor([i for i in range(N) if fold[i] != f], dtype=torch.long)
            va = torch.tensor([i for i in range(N) if fold[i] == f], dtype=torch.long)
            W_fix = W_folds_by_kappa["k001_ours"][f]
            W_pre = W_folds_by_kappa["prefix_0"][f]
            dZ_1h_fix[va] = gG[va] @ W_fix.T
            dZ_1h_pre[va] = gG[va] @ W_pre.T
            g_mean = gG[tr].mean(0, keepdim=True)
            dZ_const_fix[va] = (g_mean @ W_fix.T).expand(len(va), -1)
            w_sc, _, _ = fit_primal_ridge_cliff(Z_anc[tr], torch.tensor(Jv[tr.numpy()], dtype=torch.float32)[:, None], kappa_floor=0.01, tr_floor_mult=1.0)
            dZ_scalar[va] = w_sc.T.expand(len(va), -1)
            dZ_2h_fix[va] = gG[va] @ W2h_chain_folds[f].T
        b3_obj[oname] = {
            "1hZ_fix": eval_dz_alignment(dZ_1h_fix[sel_80], sel_80, Z_anc, Jv, nn_loc_80, nn_sh_80, n_low_split=40),
            "1hZ_prefix": eval_dz_alignment(dZ_1h_pre[sel_80], sel_80, Z_anc, Jv, nn_loc_80, nn_sh_80, n_low_split=40),
            "1hZ_ConstMeanG_fix": eval_dz_alignment(dZ_const_fix[sel_80], sel_80, Z_anc, Jv, nn_loc_80, nn_sh_80, n_low_split=40),
            "M1_ScalarZ_fix": eval_dz_alignment(dZ_scalar[sel_80], sel_80, Z_anc, Jv, nn_loc_80, nn_sh_80, n_low_split=40),
            "raw2hZ_fix": eval_dz_alignment(dZ_2h_fix[sel_80], sel_80, Z_anc, Jv, nn_loc_80, nn_sh_80, n_low_split=40),
        }
    # Exact OutOfSpan check: joint span(G_cat) vs direct-sum blockwise span(\bigoplus_b span(G_b))
    tr0 = torch.tensor([i for i in range(N) if fold[i] != 0], dtype=torch.long)
    va0 = torch.tensor([i for i in range(N) if fold[i] == 0], dtype=torch.long)
    G_tr0_c = G_cat[tr0] - G_cat[tr0].mean(0, keepdim=True)
    _, S_j, Vh_j = torch.linalg.svd(G_tr0_c.double(), full_matrices=False)
    r_j = int((S_j > 1e-6 * S_j[0]).sum().item())
    V_j = Vh_j[:r_j].float()
    g_va = grad_G_obj["balanced"][va0]
    g_in_joint = (g_va @ V_j.T) @ V_j
    g_out_joint = g_va - g_in_joint
    W0 = W_folds_by_kappa["k001_ours"][0]
    # Also project per-block!
    g_out_block = torch.zeros_like(g_va)
    off = 0
    for gv, dim in zip(G_views, g_dims):
        gb_tr = gv[tr0] - gv[tr0].mean(0, keepdim=True)
        _, Sb, Vhb = torch.linalg.svd(gb_tr.double(), full_matrices=False)
        rb = int((Sb > 1e-6 * Sb[0]).sum().item())
        Vb = Vhb[:rb].float()
        gb_va = g_va[:, off : off + dim]
        g_out_block[:, off : off + dim] = gb_va - (gb_va @ Vb.T) @ Vb
        off += dim
    dz_tot_e = float((g_va @ W0.T).pow(2).sum().item()) + 1e-12
    dz_out_joint_pct = round(100.0 * float((g_out_joint @ W0.T).pow(2).sum().item()) / dz_tot_e, 3)
    dz_out_block_pct = round(100.0 * float((g_out_block @ W0.T).pow(2).sum().item()) / dz_tot_e, 6)
    out["B3_signal_anatomy_post_fix"] = {
        "objectives": b3_obj,
        "surr_oof_rho_1hZ_fix": b1["k001_ours"]["surr_oof_rho"],
        "surr_oof_rho_2hZ_trunk": surr_2h_rho,
        "surr_rho_gap_2h_minus_1h": round(surr_2h_rho - b1["k001_ours"]["surr_oof_rho"], 4),
        "out_of_joint_span_dZ_leak_pct": dz_out_joint_pct,
        "out_of_block_span_dZ_leak_pct": dz_out_block_pct,
    }

    # -------------------------------------------------------------------------
    # B4: Post-Cliff-Fix vs Pre-Fix Multi-Step Trajectory Curve (t = 1..24)
    # -------------------------------------------------------------------------
    mw_s = [mw_list[i] for i in sel_80]
    nl_s = [nlig_list[i] for i in sel_80]
    out["B4_ms_curve_prefix"] = trace_multistep_curve(
        heads, Z_anc[sel_80], G_cat[sel_80], W_folds_by_kappa["prefix_0"], fold_groups,
        g_dims, P, mw_s, nl_s, c_aff, z_rms, Z_anc, J_obj["balanced"], sel_80, nn_loc_80,
        Z_mean_50k, Vt_50k, sig_50k,
    )
    out["B4_ms_curve_postfix"] = trace_multistep_curve(
        heads, Z_anc[sel_80], G_cat[sel_80], W_folds_by_kappa["k001_ours"], fold_groups,
        g_dims, P, mw_s, nl_s, c_aff, z_rms, Z_anc, J_obj["balanced"], sel_80, nn_loc_80,
        Z_mean_50k, Vt_50k, sig_50k,
    )

    # -------------------------------------------------------------------------
    # B5: De-Handicapped NNMLP Fairness Check (on 21er, 9o0z, 9tht, 3zme)
    # -------------------------------------------------------------------------
    if tgt in ("21er", "9o0z", "9tht", "3zme"):
        b5: dict[str, Any] = {}
        # Original handicapped NNMLP (wd=0.02)
        dZ_orig = torch.zeros_like(Z_anc)
        t_nn = time.time()
        for f in range(5):
            tr = torch.tensor([i for i in range(N) if fold[i] != f], dtype=torch.long)
            va = torch.tensor([i for i in range(N) if fold[i] == f], dtype=torch.long)
            net, st_nn, _ = train_nn_bridge_cpu(Z_anc[tr], G_cat[tr], kind="NNMLP", seed=17 + f, steps=400, wd=2e-2)
            _, dZ_orig[va] = nn_predict_and_pullback(net, st_nn, Z_anc[va], grad_G_obj["balanced"][va])
        b5["NNMLP_orig_zscore_joint"] = {
            **eval_dz_alignment(dZ_orig[sel_80], sel_80, Z_anc, J_obj["balanced"], nn_loc_80, nn_sh_80, n_low_split=40),
            "fit_5f_s": round(time.time() - t_nn, 1),
        }
        # De-handicapped NNMLP_fair across wd in {0.05, 0.3, 1.0}
        for wd_v in (0.05, 0.3, 1.0):
            dZ_fair = torch.zeros_like(Z_anc)
            t_nf = time.time()
            for f in range(5):
                tr = torch.tensor([i for i in range(N) if fold[i] != f], dtype=torch.long)
                va = torch.tensor([i for i in range(N) if fold[i] == f], dtype=torch.long)
                nets, meta = train_fair_nnmlp_blocks(Z_anc[tr], [gv[tr] for gv in G_views], seed=17 + f, wd=wd_v, dropout=0.3, steps=400)
                _, dZ_fair[va] = eval_fair_nnmlp_blocks(nets, meta, Z_anc[va], grad_G_obj["balanced"][va])
            b5[f"NNMLP_fair_isoRMS_split_wd{wd_v}"] = {
                **eval_dz_alignment(dZ_fair[sel_80], sel_80, Z_anc, J_obj["balanced"], nn_loc_80, nn_sh_80, n_low_split=40),
                "fit_5f_s": round(time.time() - t_nf, 1),
            }
        b5["RawDual_fix_ref"] = b1["k001_ours"]
        out["B5_nnmlp_fairness"] = b5

    out["elapsed_s"] = round(time.time() - t0, 1)
    out_p = PILOT_ROOT / "post_cliff_audit_7p" / f"post_cliff_{tgt}.json"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(out, indent=2))
    print(
        f"[{tgt.upper()} {out['elapsed_s']}s] "
        f"cliff: pre={b1['prefix_0']['cliff_W_pct_mean']}% -> fix={b1['k001_ours']['cliff_W_pct_mean']}% | "
        f"dir_rho: pre={b1['prefix_0']['dir_spearman']} fix={b1['k001_ours']['dir_spearman']} "
        f"const={b3_obj['balanced']['1hZ_ConstMeanG_fix']['dir_spearman']} "
        f"2h={b3_obj['balanced']['raw2hZ_fix']['dir_spearman']} | "
        f"surr_rho: 1h={b1['k001_ours']['surr_oof_rho']} 2h={surr_2h_rho} | "
        f"ms_t24_act: pre={out['B4_ms_curve_prefix']['t24']['active_frac']} fix={out['B4_ms_curve_postfix']['t24']['active_frac']}",
        flush=True,
    )
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", type=str, required=True)
    args = ap.parse_args()
    run_target(args.target)


if __name__ == "__main__":
    main()

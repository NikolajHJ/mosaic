#!/usr/bin/env python3
"""7-Protein Signal-Anatomy & Thesis-Defense CPU Suite (strictly OOF, zero GPU, ~4-6 min/target on 4 CPUs).

Directly tests every mechanistic claim and censor attack for the 2-page defense PDF:
  Block 1: Readout gradient anatomy (5-block energy, SVD band leakage vs signal, Jensen pooling gap,
           state-dependence vs constant mean gradient g_bar vs direct scalar ridge M1_ScalarZ across 3 objectives).
  Block 2: Per-residue 3D pocket PAE reconstruction (raw & residue-centered) + 12-descriptor RDKit 2D phys-chem
           confounder ablation (proving 1hZ captures genuine 3D pocket specificity beyond global MW/LogP/TPSA).
  Block 3: Properly tuned neural baselines (`NNLin`, `NNMLP` with AdamW, cosine LR, 12%-val early stopping, WD sweep)
           vs closed-form `RawDual` on raw 256-D Z (OOF rho, exact autograd Jacobian pullback alignment, wall time).
  Block 4: Local kernel-weighted ridge W_loc(z_a) vs global W_1hZ (non-Gaussian Stein & lost local curvature test).
  Block 5: 40->10 screening counterfactual (2x2 factorial {Grad vs Random} x {Screen40 vs Direct10} on held-out pool).
  Block 6: Multi-step forward validity curve vs radius r = ||z-z_a||/rms(Z) + elite vs random 24-step component
           handoff, sat_gate trigger rate, snapped real-molecule L gap, and G-space vs Z-space phantom saturation.
  Block 7: Empirical SNR_g & split-half bootstrap cosine scaling (N=100..740) vs Hsu-Kakade-Zhang theory,
           plus Full_All vs Filt_InPkt vs Filt_InPkt_Soft20 vs Importance-Weighted Ridge (w_off in {0.05..0.5}).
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
from rdkit import Chem, DataStructs
from rdkit.Chem import AllChem, Descriptors, QED

APTS_ROOT = Path(os.environ.get("APTS_ROOT", "/work3/s224177/stitching_mol_20261219/v2"))
PILOT_ROOT = Path("/work3/s224177/grad_stitch_pilot_20261227")
sys.path.insert(0, str(APTS_ROOT / "scripts"))
sys.path.insert(0, str(PILOT_ROOT / "scripts"))

from boltz.model.modules.confidence_utils import compute_aggregated_metric
from grad_stitch_m2_lab import OBJECTIVES, spearman_np
from load_anchors import load_ready_anchors
from probe_fast5m import TARGETS, CPUFrozenBoltzHeads, fit_dual_ridge, make_folds, r2_tensor, scale_views, split_g_blocks
from probe_oscar3_7p import eval_dz_alignment, fit_primal_ridge_loocv
from v2_iter17_v3_active import extract_ml3_views


def pearson_np(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64).reshape(-1)
    b = np.asarray(b, dtype=np.float64).reshape(-1)
    m = np.isfinite(a) & np.isfinite(b)
    if int(m.sum()) < 3:
        return 0.0
    a, b = a[m] - a[m].mean(), b[m] - b[m].mean()
    na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    if na < 1e-12 or nb < 1e-12:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def compute_physchem_12(smiles: list[str]) -> tuple[torch.Tensor, list[Any]]:
    """Compute 12 standard RDKit 2D physicochemical descriptors + Morgan FPs."""
    rows = []
    fps = []
    for smi in smiles:
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            rows.append([0.0] * 12)
            fps.append(None)
            continue
        rows.append([
            float(Descriptors.MolWt(mol)),
            float(Descriptors.MolLogP(mol)),
            float(Descriptors.TPSA(mol)),
            float(Descriptors.NumHDonors(mol)),
            float(Descriptors.NumHAcceptors(mol)),
            float(Descriptors.NumRotatableBonds(mol)),
            float(Descriptors.NumAromaticRings(mol)),
            float(Descriptors.RingCount(mol)),
            float(mol.GetNumHeavyAtoms()),
            float(Descriptors.FractionCSP3(mol)),
            float(QED.qed(mol)),
            float(Descriptors.BertzCT(mol)),
        ])
        fps.append(AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=1024))
    X = torch.tensor(rows, dtype=torch.float32)
    X = (X - X.mean(0, keepdim=True)) / X.std(0, keepdim=True).clamp_min(1e-6)
    return X, fps


def fit_blockwise_rawdual(
    X: torch.Tensor, G_views: list[torch.Tensor], use_primal: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, list[float]]:
    """Fit 5 separate exact LOO ridge maps (one per readout block), concatenated into (W, b)."""
    Ws, bs, lams = [], [], []
    fn = fit_primal_ridge_loocv if (use_primal and X.shape[1] <= X.shape[0]) else fit_dual_ridge
    for gv in G_views:
        Wi, bi, li = fn(X, gv)
        Ws.append(Wi)
        bs.append(bi)
        lams.append(float(li))
    return torch.cat(Ws, dim=1), torch.cat(bs, dim=0), lams


def fit_weighted_primal_ridge(
    X: torch.Tensor, Y: torch.Tensor, w: torch.Tensor,
    lam_grid: tuple[float, ...] = (1e-2, 3e-2, 1e-1, 3e-1, 1.0, 3.0, 10.0, 30.0, 100.0),
) -> tuple[torch.Tensor, torch.Tensor, float]:
    """Importance-weighted ridge regression with weighted analytic GCV/LOO selection."""
    Xd, Yd = X.double(), Y.double()
    wd = w.double().clamp_min(1e-6)
    wd = wd / wd.sum() * float(len(wd))
    ws = wd.sqrt()
    xm = (wd[:, None] * Xd).sum(0, keepdim=True) / wd.sum()
    ym = (wd[:, None] * Yd).sum(0, keepdim=True) / wd.sum()
    Xc = (Xd - xm) * ws[:, None]
    Yc = (Yd - ym) * ws[:, None]
    U, S, Vh = torch.linalg.svd(Xc, full_matrices=False)
    s2 = S * S
    UtY = U.T @ Yc
    n_eff = float((wd.sum() ** 2 / (wd ** 2).sum()).item())
    tr_scale = max(float(s2.sum().item()) / max(n_eff, 1.0), 1e-12)
    U32, Yc32, UtY32, s2_32 = U.float(), Yc.float(), UtY.float(), s2.float()
    best_lam, best_err = tr_scale, float("inf")
    for mult in lam_grid:
        lam = float(mult) * tr_scale
        filt = s2_32 / (s2_32 + lam)
        h = (U32 * U32) @ filt + 1.0 / max(n_eff, 1.0)
        Yh = U32 @ (filt[:, None] * UtY32)
        res = (Yc32 - Yh) / (1.0 - h).clamp_min(1e-3)[:, None]
        err = float(res.pow(2).mean().item())
        if err < best_err:
            best_err, best_lam = err, lam
    w_s = S / (s2 + best_lam)
    W = ((Vh.T * w_s[None, :]) @ UtY).float()
    b = (ym - xm @ W.double()).reshape(-1).float()
    return W, b, float(best_lam)


def compute_readout_grads(
    heads: CPUFrozenBoltzHeads, G_cat: torch.Tensor, g_dims: list[int], P: int,
    mw: list[float], nlig: list[int], obj_name: str, c_aff: float,
) -> tuple[torch.Tensor, dict[str, np.ndarray]]:
    """Exact autograd nabla_G L(G) + scalar head metrics."""
    G_req = G_cat.detach().float().clone().requires_grad_(True)
    zc_pl, zc_lp, sc_lig, g1, g2 = split_g_blocks(G_req, g_dims, P)
    L_head, info = heads.eval_heads(zc_pl, zc_lp, sc_lig, g1, g2, mw, nlig, obj_name=obj_name, c_aff=c_aff)
    (grad_G,) = torch.autograd.grad(L_head.sum(), G_req)
    info_np = {k: v.detach().cpu().numpy() for k, v in info.items()}
    info_np["L_head"] = L_head.detach().cpu().numpy()
    return grad_G.detach(), info_np


def extract_pae_pl(heads: CPUFrozenBoltzHeads, zc_pl: torch.Tensor) -> np.ndarray:
    """Compute per-residue PAE profile [N, P] using Boltz-2's frozen PAE head."""
    ch = heads.conf_heads
    pae_proj = ch.to_pae_inter_logits if ch.use_separate_heads else ch.to_pae_logits
    with torch.no_grad():
        logits = pae_proj(zc_pl.float()).float()
        pae = compute_aggregated_metric(logits, end=32)  # [N, P]
    return pae.cpu().numpy()


def train_nn_bridge_cpu(
    X_tr: torch.Tensor, Y_tr: torch.Tensor, kind: str, wd: float, seed: int = 7, steps: int = 450, bs: int = 128,
) -> tuple[nn.Module, tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor], float]:
    """Exact CPU mirror of grad_stitch_m2_lab._train_nn_bridge_split with configurable weight decay."""
    t0 = time.time()
    torch.manual_seed(int(seed))
    n, dx = X_tr.shape
    dy = Y_tr.shape[1]
    perm = torch.randperm(n, generator=torch.Generator().manual_seed(int(seed)))
    n_val = max(int(0.12 * n), 24)
    val_ix, fit_ix = perm[:n_val], perm[n_val:]

    mx = X_tr[fit_ix].float().mean(0, keepdim=True)
    sx = X_tr[fit_ix].float().std(0, keepdim=True).clamp_min(1e-5)
    my = Y_tr[fit_ix].float().mean(0, keepdim=True)
    sy = Y_tr[fit_ix].float().std(0, keepdim=True).clamp_min(1e-5)

    Xf = (X_tr[fit_ix].float() - mx) / sx
    Yf = (Y_tr[fit_ix].float() - my) / sy
    Xv = (X_tr[val_ix].float() - mx) / sx
    Yv = (Y_tr[val_ix].float() - my) / sy

    if kind == "NNLin":
        net: nn.Module = nn.Linear(dx, dy)
        lr = 3e-3
    elif kind == "NNMLP":
        hid = 512
        net = nn.Sequential(
            nn.Linear(dx, hid), nn.LayerNorm(hid), nn.GELU(), nn.Dropout(0.20),
            nn.Linear(hid, hid), nn.LayerNorm(hid), nn.GELU(), nn.Dropout(0.20),
            nn.Linear(hid, dy),
        )
        lr = 1.5e-3
    else:
        raise ValueError(kind)

    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=float(wd))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
    best_val, best_state = 1e30, None
    g_cpu = torch.Generator().manual_seed(int(seed) + 101)
    for st in range(1, steps + 1):
        net.train()
        ix = torch.randint(0, len(fit_ix), (min(bs, len(fit_ix)),), generator=g_cpu)
        loss = F.mse_loss(net(Xf[ix]), Yf[ix])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        sched.step()
        if st % 15 == 0 or st == steps:
            net.eval()
            with torch.no_grad():
                vl = float(F.mse_loss(net(Xv), Yv).item())
            if vl < best_val:
                best_val = vl
                best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
    if best_state is not None:
        net.load_state_dict(best_state)
    net.eval()
    return net, (mx, sx, my, sy), float(time.time() - t0)


def nn_predict_and_pullback(
    net: nn.Module, stats: tuple[torch.Tensor, ...], X: torch.Tensor, grad_G: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    mx, sx, my, sy = stats
    Xn = ((X.float() - mx) / sx).detach().clone().requires_grad_(True)
    Y_hat = net(Xn) * sy + my
    (grad_Xn,) = torch.autograd.grad((Y_hat * grad_G.float()).sum(), Xn)
    dX = (grad_Xn / sx).detach()
    return Y_hat.detach(), dX


def residualize_ols(Y: np.ndarray, C: np.ndarray) -> np.ndarray:
    """Linearly residualize Y against covariates C (with intercept)."""
    C1 = np.hstack([C, np.ones((C.shape[0], 1))])
    coef, *_ = np.linalg.lstsq(C1, Y, rcond=None)
    return Y - C1 @ coef


def run_target(target: str, trunks_pt: str, anchors_dir: str, heads: CPUFrozenBoltzHeads, Z_50k: torch.Tensor) -> dict[str, Any]:
    t0 = time.time()
    trunks = torch.load(trunks_pt, map_location="cpu", weights_only=False)
    pre_bank = load_ready_anchors(anchors_dir, max_anchors=1500)
    bidx_to_pos = {int(bi): pi for pi, bi in enumerate(trunks["bank_indices"])}
    keep_i, p_tpos, p_bidx = [], [], []
    for idx_p, (bi, smi_p) in enumerate(zip(pre_bank["bank_idx"].tolist(), pre_bank["smiles"])):
        bi_int = int(bi)
        if bi_int in bidx_to_pos:
            pos_p = bidx_to_pos[bi_int]
            assert trunks["smiles"][pos_p] == smi_p
            keep_i.append(idx_p)
            p_tpos.append(pos_p)
            p_bidx.append(bi_int)
    N = len(keep_i)
    idx_t = torch.tensor(keep_i, dtype=torch.long)
    smiles = [pre_bank["smiles"][i] for i in keep_i]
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
    D_G = int(G_cat.shape[1])
    Z_anc = Z_50k[p_bidx].float()
    z_rms = float((Z_anc - Z_anc.mean(0, keepdim=True)).pow(2).sum(1).mean().sqrt().item())

    # Raw ML3 trunk views for 2-hop comparison
    t_views = extract_ml3_views(trunks, p_tpos, ("L21", "L42", "L63"))
    X_ml3, _, _, _ = scale_views(t_views)

    mw_list = [float(s.get("mw", 380.0)) for s in scores]
    nlig_list = [int(pre_bank["n_lig_tokens"][i].item()) for i in keep_i]
    pkt_occs = np.array([float(s.get("pkt_occ", 1.0)) for s in scores], dtype=np.float64)
    true_ipsae = np.array([float(s["pkt_ipsae"]) for s in scores], dtype=np.float64)
    true_aff_p = np.array([float(s["aff_prob"]) for s in scores], dtype=np.float64)
    true_aff_v = np.array([float(s["aff_val"]) for s in scores], dtype=np.float64)
    c_aff = float(np.percentile(-true_aff_v, 85))

    # Exact head gradients & objective values for all 3 objectives
    grad_G_obj: dict[str, torch.Tensor] = {}
    J_obj: dict[str, np.ndarray] = {}
    head_info_bal: dict[str, np.ndarray] = {}
    for oname in ("balanced", "affinity", "interface"):
        gG, inf = compute_readout_grads(heads, G_cat, g_dims, P, mw_list, nlig_list, oname, c_aff)
        grad_G_obj[oname] = gG
        J_obj[oname] = inf["L_head"]
        if oname == "balanced":
            head_info_bal = inf

    # Precompute Z-space local (k=1..15) and shell (k=16..60) neighbors
    Z_norm = F.normalize(Z_anc.double(), dim=1)
    cos_ZZ = Z_norm @ Z_norm.T
    cos_ZZ.fill_diagonal_(-2.0)
    nn_all = torch.topk(cos_ZZ, k=60, dim=1).indices
    nn_local_all = nn_all[:, :15]
    nn_shell_all = nn_all[:, 15:60]

    # Select 80 eval starts (40 random + 40 top elites by balanced J)
    rng = np.random.default_rng(42)
    order_J = np.argsort(J_obj["balanced"])
    elite_idx = order_J[-40:].tolist()
    rand_pool = [i for i in range(N) if i not in set(elite_idx)]
    rand_idx = rng.choice(rand_pool, size=40, replace=False).tolist()
    sel_80 = rand_idx + elite_idx
    nn_loc_80 = nn_local_all[sel_80]
    nn_sh_80 = nn_shell_all[sel_80]

    fold = make_folds(N, k=5, seed=7)
    res: dict[str, Any] = {
        "target": target, "N": N, "P": P, "D_G": D_G, "c_aff": round(c_aff, 3),
        "off_pkt_pct": round(100.0 * float((pkt_occs < 0.25).mean()), 1),
    }
    print(f"[{target}] Loaded N={N}, P={P}, D_G={D_G}, off_pkt={res['off_pkt_pct']}% in {time.time()-t0:.1f}s", flush=True)

    # =========================================================================
    # BLOCK 1: Readout Gradient Anatomy, Band Leakage, State-Dependence & Jensen
    # =========================================================================
    t1 = time.time()
    # 1a. Jensen pooling error (mean-pooled head pkt_ip vs atom-level Boltz-2 pkt_ipsae)
    head_ip = head_info_bal["pkt_ip"]
    top10_mask = true_ipsae >= np.percentile(true_ipsae, 90)
    jensen_stats = {
        "spearman": round(spearman_np(head_ip, true_ipsae), 4),
        "pearson": round(pearson_np(head_ip, true_ipsae), 4),
        "mae": round(float(np.mean(np.abs(head_ip - true_ipsae))), 4),
        "rmse": round(float(np.sqrt(np.mean((head_ip - true_ipsae) ** 2))), 4),
        "bias_mean": round(float(np.mean(head_ip - true_ipsae)), 4),
        "top10_mae": round(float(np.mean(np.abs(head_ip[top10_mask] - true_ipsae[top10_mask]))), 4),
        "top10_bias": round(float(np.mean(head_ip[top10_mask] - true_ipsae[top10_mask])), 4),
    }

    # 1b. Blockwise norm^2 shares of nabla_G L
    block_names = ["z_conf_pl", "z_conf_lp", "s_conf_lig", "g1_pre", "g2_pre"]
    grad_block_shares: dict[str, Any] = {}
    for oname in ("balanced", "affinity", "interface"):
        gG = grad_G_obj[oname]
        for sub_name, sub_ix in [("random40", rand_idx), ("elite40", elite_idx)]:
            sub_g = gG[sub_ix]
            tot = sub_g.pow(2).sum(dim=1).clamp_min(1e-18)
            off = 0
            sh = {}
            for bn, bd in zip(block_names, g_dims):
                e = sub_g[:, off : off + bd].pow(2).sum(dim=1)
                sh[bn] = round(float((e / tot).mean().item()), 4)
                off += bd
            grad_block_shares[f"{oname}_{sub_name}"] = sh

    # 5-fold OOF 1hZ and raw2hZ bridges + spectral band projection
    G_oof_1hZ = torch.zeros_like(G_cat)
    G_oof_2hZ = torch.zeros_like(G_cat)
    dZ_1hZ_obj = {o: torch.zeros_like(Z_anc) for o in ("balanced", "affinity", "interface")}
    dZ_2hZ_obj = {o: torch.zeros_like(Z_anc) for o in ("balanced", "affinity", "interface")}
    dZ_m1_scalar = torch.zeros_like(Z_anc)

    bands = [("PC_1_16", 0, 16), ("PC_17_64", 16, 64), ("PC_65_256", 64, 256), ("PC_257_N", 256, 2000), ("OutOfSpan", -1, -1)]
    cum_ks = [16, 64, 256, 2000]
    band_raw_e = {b[0]: [] for b in bands}
    band_pull_e = {b[0]: [] for b in bands}
    dZ_band = {b[0]: torch.zeros_like(Z_anc) for b in bands}
    dZ_cum = {k: torch.zeros_like(Z_anc) for k in cum_ks}
    W1h_folds: list[torch.Tensor] = []

    J_bal_t = torch.tensor(J_obj["balanced"], dtype=torch.float32)[:, None]

    for fi in range(5):
        tr = np.where(fold != fi)[0]
        va = np.where(fold == fi)[0]
        tr_t, va_t = torch.tensor(tr), torch.tensor(va)

        # 1hZ RawDual
        W_1h, b_1h, _ = fit_blockwise_rawdual(Z_anc[tr_t], [v[tr_t] for v in G_views], use_primal=True)
        W1h_folds.append(W_1h)
        G_oof_1hZ[va_t] = Z_anc[va_t] @ W_1h + b_1h[None, :]

        # 2hZ RawDual (Z -> X_ml3 -> G)
        W_z2x, b_z2x, _ = fit_primal_ridge_loocv(Z_anc[tr_t], X_ml3[tr_t])
        W_x2g, b_x2g, _ = fit_blockwise_rawdual(X_ml3[tr_t], [v[tr_t] for v in G_views], use_primal=False)
        W_comp = (W_z2x.double() @ W_x2g.double()).float()
        G_oof_2hZ[va_t] = X_ml3[va_t] @ W_x2g + b_x2g[None, :]

        # M1 Scalar Linear Ridge (Z -> J_bal)
        w_m1, _, _ = fit_primal_ridge_loocv(Z_anc[tr_t], J_bal_t[tr_t])
        dZ_m1_scalar[va_t] = w_m1.reshape(1, -1).expand(len(va), -1)

        for oname in ("balanced", "affinity", "interface"):
            gG_va = grad_G_obj[oname][va_t]
            dZ_1hZ_obj[oname][va_t] = gG_va @ W_1h.T
            dZ_2hZ_obj[oname][va_t] = gG_va @ W_comp.T

        # SVD of G_tr for exact band decomposition of nabla_G L (balanced)
        Gc_tr = G_cat[tr_t].double()
        Gc_tr = Gc_tr - Gc_tr.mean(0, keepdim=True)
        # Dual eigendecomp of Gc_tr @ Gc_tr.T (faster than 1200x5000 SVD)
        Kg = Gc_tr @ Gc_tr.T
        evals_g, Ug = torch.linalg.eigh(Kg)
        order = torch.argsort(evals_g, descending=True)
        evals_g = evals_g[order].clamp_min(0.0)
        Ug = Ug[:, order]
        keep_r = int((evals_g > 1e-8 * evals_g[0]).sum().item())
        s_g = evals_g[:keep_r].sqrt()
        Vh_g = ((Ug[:, :keep_r] / s_g[None, :]).T @ Gc_tr).float()  # [r, D_G]

        gG_bal_va = grad_G_obj["balanced"][va_t].float()
        coeffs = gG_bal_va @ Vh_g.T  # [n_va, r]
        g_in_span = coeffs @ Vh_g
        g_out_span = gG_bal_va - g_in_span

        tot_raw = gG_bal_va.pow(2).sum(dim=1).clamp_min(1e-18)
        dz_full_va = gG_bal_va @ W_1h.T
        tot_pull = dz_full_va.pow(2).sum(dim=1).clamp_min(1e-18)

        for bname, s0, s1 in bands:
            if bname == "OutOfSpan":
                gb = g_out_span
            else:
                hi = min(s1, keep_r)
                gb = (coeffs[:, s0:hi] @ Vh_g[s0:hi]) if s0 < hi else torch.zeros_like(gG_bal_va)
            dz_b = gb @ W_1h.T
            dZ_band[bname][va_t] = dz_b
            band_raw_e[bname].append(float((gb.pow(2).sum(dim=1) / tot_raw).mean().item()))
            band_pull_e[bname].append(float((dz_b.pow(2).sum(dim=1) / tot_pull).mean().item()))

        for k in cum_ks:
            hi = min(k, keep_r)
            gk = coeffs[:, :hi] @ Vh_g[:hi]
            dZ_cum[k][va_t] = gk @ W_1h.T

    # Spectral band summary
    band_summary = {}
    for bname, _, _ in bands:
        al = eval_dz_alignment(dZ_band[bname][sel_80], sel_80, Z_anc, J_obj["balanced"], nn_loc_80, n_low_split=40)
        band_summary[bname] = {
            "raw_grad_energy_pct": round(100.0 * float(np.mean(band_raw_e[bname])), 2),
            "pullback_dz_energy_pct": round(100.0 * float(np.mean(band_pull_e[bname])), 2),
            **al,
        }
    cum_summary = {}
    for k in cum_ks:
        cum_summary[f"top_{k}"] = eval_dz_alignment(dZ_cum[k][sel_80], sel_80, Z_anc, J_obj["balanced"], nn_loc_80, n_low_split=40)

    # 1d. State-dependence & 3-objective comparison vs Constant Mean Gradient & Scalar Ridge
    state_dep = {}
    for oname in ("balanced", "affinity", "interface"):
        dz_1h = dZ_1hZ_obj[oname]
        dz_2h = dZ_2hZ_obj[oname]
        # Pairwise cosine raw vs mean-subtracted
        dz_n = F.normalize(dz_1h[sel_80].double(), dim=1)
        C_raw = (dz_n @ dz_n.T).numpy()
        off_mask = ~np.eye(len(sel_80), dtype=bool)
        raw_pcos = float(C_raw[off_mask].mean())

        g_bar = dz_1h.mean(0, keepdim=True)
        dz_centered = dz_1h[sel_80] - g_bar
        var_frac = float(dz_centered.pow(2).sum(1).mean().item() / max(float(dz_1h[sel_80].pow(2).sum(1).mean().item()), 1e-12))

        # Strictly OOF constant mean gradient (mean over training fold only)
        dz_const = torch.zeros_like(Z_anc)
        for fi in range(5):
            tr = np.where(fold != fi)[0]
            va = np.where(fold == fi)[0]
            dz_const[va] = dz_1h[tr].mean(0, keepdim=True).expand(len(va), -1)

        state_dep[oname] = {
            "raw_pairwise_cos": round(raw_pcos, 4),
            "state_dep_var_frac": round(var_frac, 4),
            "1hZ_RawDual": eval_dz_alignment(dz_1h[sel_80], sel_80, Z_anc, J_obj[oname], nn_loc_80, nn_sh_80, n_low_split=40),
            "1hZ_ConstMeanG": eval_dz_alignment(dz_const[sel_80], sel_80, Z_anc, J_obj[oname], nn_loc_80, nn_sh_80, n_low_split=40),
            "M1_ScalarZ_Jbal": eval_dz_alignment(dZ_m1_scalar[sel_80], sel_80, Z_anc, J_obj[oname], nn_loc_80, nn_sh_80, n_low_split=40),
            "raw2hZ_RawDual": eval_dz_alignment(dz_2h[sel_80], sel_80, Z_anc, J_obj[oname], nn_loc_80, nn_sh_80, n_low_split=40),
        }

    res["block1_gradient_anatomy"] = {
        "jensen_pooling": jensen_stats,
        "grad_block_shares": grad_block_shares,
        "spectral_bands": band_summary,
        "cumulative_bands": cum_summary,
        "state_dependence_3obj": state_dep,
    }
    print(f"[{target}] Block 1 done in {time.time()-t1:.1f}s | Jensen rho={jensen_stats['spearman']} MAE={jensen_stats['mae']}", flush=True)

    # =========================================================================
    # BLOCK 2: 3D Per-Residue Pocket PAE Reconstruction & 2D Phys-Chem Ablation
    # =========================================================================
    t2 = time.time()
    X_pc12, fps_all = compute_physchem_12(smiles)
    G_oof_pc12 = torch.zeros_like(G_cat)
    G_oof_1h_plus_pc = torch.zeros_like(G_cat)
    dZ_pc12_proj = torch.zeros_like(Z_anc)

    X_cat_1hpc = torch.cat([Z_anc, X_pc12], dim=1)
    for fi in range(5):
        tr = np.where(fold != fi)[0]
        va = np.where(fold == fi)[0]
        tr_t, va_t = torch.tensor(tr), torch.tensor(va)
        W_pc, b_pc, _ = fit_blockwise_rawdual(X_pc12[tr_t], [v[tr_t] for v in G_views], use_primal=True)
        G_oof_pc12[va_t] = X_pc12[va_t] @ W_pc + b_pc[None, :]
        W_both, b_both, _ = fit_blockwise_rawdual(X_cat_1hpc[tr_t], [v[tr_t] for v in G_views], use_primal=True)
        G_oof_1h_plus_pc[va_t] = X_cat_1hpc[va_t] @ W_both + b_both[None, :]

    # True and OOF per-residue PAE profiles [N, P]
    zc_pl_true = G_views[0].reshape(N, P, 128)
    pae_true = extract_pae_pl(heads, zc_pl_true)  # [N, P]
    pae_true_cent = pae_true - pae_true.mean(axis=0, keepdims=True)  # residue-centered!
    C_pc_np = X_pc12.numpy()
    pae_true_res2d = residualize_ols(pae_true, C_pc_np)  # 2D-residualized per-residue PAE!

    block2_models = {}
    for mname, G_hat in [
        ("PhysChem_12", G_oof_pc12),
        ("1hZ_COATI256", G_oof_1hZ),
        ("raw2hZ_ML3", G_oof_2hZ),
        ("1hZ_plus_PhysChem12", G_oof_1h_plus_pc),
    ]:
        zc_pl_h, zc_lp_h, sc_lig_h, g1_h, g2_h = split_g_blocks(G_hat, g_dims, P)
        with torch.no_grad():
            L_h, inf_h = heads.eval_heads(zc_pl_h, zc_lp_h, sc_lig_h, g1_h, g2_h, mw_list, nlig_list, "balanced", c_aff)
        L_h_np = L_h.numpy()
        ip_h_np = inf_h["pkt_ip"].numpy()
        ap_h_np = inf_h["aff_p"].numpy()
        av_h_np = inf_h["aff_v"].numpy()

        # Partial correlations after residualizing out 12 RDKit 2D descriptors
        L_true_r = residualize_ols(J_obj["balanced"], C_pc_np)
        L_hat_r = residualize_ols(L_h_np, C_pc_np)
        ip_true_r = residualize_ols(true_ipsae, C_pc_np)
        ip_hat_r = residualize_ols(ip_h_np, C_pc_np)

        # Per-residue PAE profile correlations
        pae_hat = extract_pae_pl(heads, zc_pl_h)
        pae_hat_cent = pae_hat - pae_hat.mean(axis=0, keepdims=True)
        pae_hat_res2d = residualize_ols(pae_hat, C_pc_np)

        raw_mol_r = [pearson_np(pae_true[i], pae_hat[i]) for i in range(N)]
        cent_mol_r = [pearson_np(pae_true_cent[i], pae_hat_cent[i]) for i in range(N)]
        res2d_mol_r = [pearson_np(pae_true_res2d[i], pae_hat_res2d[i]) for i in range(N)]
        # Also per-residue across molecules (mean across P pocket residues)
        per_res_r = [pearson_np(pae_true[:, j], pae_hat[:, j]) for j in range(P)]
        per_res_res2d_r = [pearson_np(pae_true_res2d[:, j], pae_hat_res2d[:, j]) for j in range(P)]

        conf_dim = sum(g_dims[:3])
        block2_models[mname] = {
            "rho_bal": round(spearman_np(L_h_np, J_obj["balanced"]), 4),
            "rho_ipsae": round(spearman_np(ip_h_np, true_ipsae), 4),
            "rho_aff_p": round(spearman_np(ap_h_np, true_aff_p), 4),
            "rho_aff_v": round(spearman_np(av_h_np, true_aff_v), 4),
            "partial_rho_bal_after_2D": round(spearman_np(L_hat_r, L_true_r), 4),
            "partial_rho_ipsae_after_2D": round(spearman_np(ip_hat_r, ip_true_r), 4),
            "conf_R2": r2_tensor(G_cat[:, :conf_dim], G_hat[:, :conf_dim]),
            "aff_R2": r2_tensor(G_cat[:, conf_dim:], G_hat[:, conf_dim:]),
            "pae_profile_mol_pearson": round(float(np.mean(raw_mol_r)), 4),
            "pae_profile_centered_pearson": round(float(np.mean(cent_mol_r)), 4),
            "pae_profile_after2D_pearson": round(float(np.mean(res2d_mol_r)), 4),
            "pae_per_residue_pearson": round(float(np.mean(per_res_r)), 4),
            "pae_per_residue_after2D_pearson": round(float(np.mean(per_res_res2d_r)), 4),
        }

    # Partial neighbor lift of 1hZ and raw2hZ after residualizing J_bal against 12 2D descriptors
    J_bal_res2d = residualize_ols(J_obj["balanced"], C_pc_np)
    ip_res2d = residualize_ols(true_ipsae, C_pc_np)
    # Also project out the 12-D subspace of Z spanned by 2D descriptors from dZ!
    C_pc_t = X_pc12.double()
    Q_pc, _ = torch.linalg.qr(C_pc_t)  # [N, 12]
    # Regress Z on C_pc to find the 12-D subspace in Z-space correlated with 2D phys-chem
    W_pc2z, _, _ = fit_primal_ridge_loocv(X_pc12, Z_anc)  # [12, 256]
    Q_z_pc, _ = torch.linalg.qr(W_pc2z.double().T)  # [256, 12]
    dZ_1h_orth2d = (dZ_1hZ_obj["balanced"].double() - (dZ_1hZ_obj["balanced"].double() @ Q_z_pc) @ Q_z_pc.T).float()
    frac_dz_in_2d = float((((dZ_1hZ_obj["balanced"].double() @ Q_z_pc).pow(2).sum(1)) / dZ_1hZ_obj["balanced"].double().pow(2).sum(1).clamp_min(1e-12)).mean().item())

    res["block2_3d_vs_2d_physchem"] = {
        "models": block2_models,
        "1hZ_dz_energy_in_2D_subspace_pct": round(100.0 * frac_dz_in_2d, 2),
        "1hZ_align_on_2D_residualized_Jbal": eval_dz_alignment(dZ_1hZ_obj["balanced"][sel_80], sel_80, Z_anc, J_bal_res2d, nn_loc_80, n_low_split=40),
        "1hZ_orth2D_align_on_2D_residualized_Jbal": eval_dz_alignment(dZ_1h_orth2d[sel_80], sel_80, Z_anc, J_bal_res2d, nn_loc_80, n_low_split=40),
        "1hZ_align_on_2D_residualized_ipsae": eval_dz_alignment(dZ_1hZ_obj["balanced"][sel_80], sel_80, Z_anc, ip_res2d, nn_loc_80, n_low_split=40),
        "raw2hZ_align_on_2D_residualized_Jbal": eval_dz_alignment(dZ_2hZ_obj["balanced"][sel_80], sel_80, Z_anc, J_bal_res2d, nn_loc_80, n_low_split=40),
    }
    print(
        f"[{target}] Block 2 done in {time.time()-t2:.1f}s | rho_bal: PC12={block2_models['PhysChem_12']['rho_bal']} "
        f"vs 1hZ={block2_models['1hZ_COATI256']['rho_bal']} (partial_after2D={block2_models['1hZ_COATI256']['partial_rho_bal_after_2D']}) "
        f"| PAE_centered: PC12={block2_models['PhysChem_12']['pae_profile_centered_pearson']} vs 1hZ={block2_models['1hZ_COATI256']['pae_profile_centered_pearson']}",
        flush=True,
    )

    # =========================================================================
    # BLOCK 3: Properly Tuned NNLin & NNMLP vs Closed-Form RawDual (5-fold OOF)
    # =========================================================================
    t3 = time.time()
    # Benchmark wall-clock of RawDual 1-fold fit too
    t_rd0 = time.time()
    tr0 = torch.tensor(np.where(fold != 0)[0])
    fit_blockwise_rawdual(Z_anc[tr0], [v[tr0] for v in G_views], use_primal=True)
    rawdual_fit_s = float(time.time() - t_rd0)

    nn_configs = [
        ("NNLin_wd1e-3", "NNLin", 1e-3),
        ("NNLin_wd1e-2", "NNLin", 1e-2),
        ("NNLin_wd1e-1", "NNLin", 1e-1),
        ("NNMLP_wd1e-3", "NNMLP", 1e-3),
        ("NNMLP_wd2e-2", "NNMLP", 2e-2),
        ("NNMLP_wd1e-1", "NNMLP", 1e-1),
    ]
    conf_dim = sum(g_dims[:3])
    block3_nn: dict[str, Any] = {
        "RawDual_1hZ": {
            "fit_sec_per_fold": round(rawdual_fit_s, 3),
            "rho_bal": block2_models["1hZ_COATI256"]["rho_bal"],
            "conf_R2": block2_models["1hZ_COATI256"]["conf_R2"],
            "aff_R2": block2_models["1hZ_COATI256"]["aff_R2"],
            **state_dep["balanced"]["1hZ_RawDual"],
        }
    }
    for cname, kind, wd in nn_configs:
        G_oof_nn = torch.zeros_like(G_cat)
        dZ_nn = torch.zeros_like(Z_anc)
        fit_secs = []
        for fi in range(5):
            tr = np.where(fold != fi)[0]
            va = np.where(fold == fi)[0]
            tr_t, va_t = torch.tensor(tr), torch.tensor(va)
            net, stats, dt_s = train_nn_bridge_cpu(Z_anc[tr_t], G_cat[tr_t], kind=kind, wd=wd, seed=7 + fi, steps=450, bs=128)
            fit_secs.append(dt_s)
            yh, dx = nn_predict_and_pullback(net, stats, Z_anc[va_t], grad_G_obj["balanced"][va_t])
            G_oof_nn[va_t] = yh
            dZ_nn[va_t] = dx
        zc_pl_h, zc_lp_h, sc_lig_h, g1_h, g2_h = split_g_blocks(G_oof_nn, g_dims, P)
        with torch.no_grad():
            L_h, _ = heads.eval_heads(zc_pl_h, zc_lp_h, sc_lig_h, g1_h, g2_h, mw_list, nlig_list, "balanced", c_aff)
            L_int, _ = heads.eval_heads(zc_pl_h, zc_lp_h, sc_lig_h, g1_h, g2_h, mw_list, nlig_list, "interface", c_aff)
        al = eval_dz_alignment(dZ_nn[sel_80], sel_80, Z_anc, J_obj["balanced"], nn_loc_80, nn_sh_80, n_low_split=40)
        block3_nn[cname] = {
            "fit_sec_per_fold": round(float(np.mean(fit_secs)), 2),
            "rho_bal": round(spearman_np(L_h.numpy(), J_obj["balanced"]), 4),
            "rho_int": round(spearman_np(L_int.numpy(), J_obj["interface"]), 4),
            "conf_R2": r2_tensor(G_cat[:, :conf_dim], G_oof_nn[:, :conf_dim]),
            "aff_R2": r2_tensor(G_cat[:, conf_dim:], G_oof_nn[:, conf_dim:]),
            **al,
        }
    res["block3_nn_baselines"] = block3_nn
    print(f"[{target}] Block 3 (NNLin/NNMLP) done in {time.time()-t3:.1f}s", flush=True)

    # =========================================================================
    # BLOCK 4: Local Kernel Ridge W_loc(z_a) vs Global W_1hZ (Non-Gaussian Stein)
    # =========================================================================
    t4 = time.time()
    dists_all = torch.cdist(Z_anc[sel_80], Z_anc)  # [80, N]
    med_dist = float(dists_all.median().item())
    block4_loc = {"global_1hZ": state_dep["balanced"]["1hZ_RawDual"]}
    for tau_mult in (0.6, 1.0):
        tau = tau_mult * med_dist
        dZ_loc = torch.zeros((len(sel_80), Z_anc.shape[1]), dtype=torch.float32)
        cos_to_glob = []
        for ri, oi in enumerate(sel_80):
            fi = int(fold[oi])
            tr = np.where(fold != fi)[0]
            tr_t = torch.tensor(tr)
            d_i = dists_all[ri, tr_t]
            w_i = torch.exp(-0.5 * (d_i / max(tau, 1e-6)) ** 2)
            # Fit directly to projected scalar y_i = G_i . grad_G(oi) — exact mathematical equivalence to W_loc @ grad_G(oi), 500x faster!
            y_proj = (G_cat[tr_t] @ grad_G_obj["balanced"][oi]).unsqueeze(1)
            w_vec, _, _ = fit_weighted_primal_ridge(Z_anc[tr_t], y_proj, w_i)
            dz_i = w_vec.reshape(-1)
            dZ_loc[ri] = dz_i
            c = float(F.cosine_similarity(dz_i.unsqueeze(0), dZ_1hZ_obj["balanced"][oi].unsqueeze(0)).item())
            cos_to_glob.append(c)
        al = eval_dz_alignment(dZ_loc, sel_80, Z_anc, J_obj["balanced"], nn_loc_80, nn_sh_80, n_low_split=40)
        block4_loc[f"local_ridge_tau{tau_mult}"] = {
            "cos_to_global": round(float(np.mean(cos_to_glob)), 4),
            **al,
        }
    res["block4_local_vs_global"] = block4_loc
    print(f"[{target}] Block 4 (Local vs Global) done in {time.time()-t4:.1f}s", flush=True)

    # =========================================================================
    # BLOCK 5: 40->10 Screening Counterfactual (Zero-Leakage Held-Out Pool 2x2)
    # =========================================================================
    t5 = time.time()
    rng5 = np.random.default_rng(123)
    cf_modes = ("Grad_Direct10", "Rand_Direct10", "Grad_Screen40", "Rand_Screen40")
    cf_stats: dict[str, dict[str, list[float]]] = {m: {"top5_J": [], "top5_ip": [], "top5_occ": []} for m in cf_modes}

    for sp in range(10):
        perm = rng5.permutation(N)
        n_tr = N // 2
        tr_idx = perm[:n_tr]
        pool_idx = perm[n_tr:]  # ~750 unseen molecules
        tr_t, pl_t = torch.tensor(tr_idx), torch.tensor(pool_idx)
        W_cf, b_cf, _ = fit_blockwise_rawdual(Z_anc[tr_t], [v[tr_t] for v in G_views], use_primal=True)

        # Precompute bridge screening score L_hat on unseen pool
        G_pool_hat = Z_anc[pl_t] @ W_cf + b_cf[None, :]
        zc_pl_p, zc_lp_p, sc_lig_p, g1_p, g2_p = split_g_blocks(G_pool_hat, g_dims, P)
        with torch.no_grad():
            L_pool_hat, _ = heads.eval_heads(
                zc_pl_p, zc_lp_p, sc_lig_p, g1_p, g2_p,
                [mw_list[i] for i in pool_idx], [nlig_list[i] for i in pool_idx], "balanced", c_aff,
            )
        L_pool_hat_np = L_pool_hat.numpy()
        Z_pool = Z_anc[pl_t]
        J_pool = J_obj["balanced"][pool_idx]
        ip_pool = true_ipsae[pool_idx]
        occ_pool = pkt_occs[pool_idx]
        grad_pool = grad_G_obj["balanced"][pl_t]
        dZ_pool = grad_pool @ W_cf.T
        cov_Z = torch.cov(Z_anc[tr_t].T).double() + 1e-5 * torch.eye(Z_anc.shape[1], dtype=torch.float64)
        L_cov = torch.linalg.cholesky(cov_Z).float()

        # Identical 30 cold starts for all 4 arms
        cold = rng5.choice(len(pool_idx), size=30, replace=False).tolist()
        for mode in cf_modes:
            use_grad = mode.startswith("Grad")
            use_screen = mode.endswith("Screen40")
            visited = set(cold)
            for rd in range(17):
                vis_list = sorted(visited)
                # Top-5 anchors among visited
                top_a = sorted(vis_list, key=lambda i: J_pool[i], reverse=True)[:5]
                cand_scores: dict[int, float] = {}
                k_harvest = 40 if use_screen else 10
                per_a = max(k_harvest // len(top_a), 2)
                avail = [i for i in range(len(pool_idx)) if i not in visited]
                if len(avail) < 10:
                    break
                avail_t = torch.tensor(avail)
                Z_av = Z_pool[avail_t]
                for ai in top_a:
                    if use_grad:
                        d_vec = F.normalize(dZ_pool[ai : ai + 1], dim=1)
                    else:
                        rv = torch.randn((1, Z_anc.shape[1]), generator=torch.Generator().manual_seed(sp * 10000 + rd * 100 + ai)) @ L_cov.T
                        d_vec = F.normalize(rv, dim=1)
                    target_z = Z_pool[ai : ai + 1] + 0.35 * z_rms * d_vec
                    dists = torch.cdist(target_z, Z_av).reshape(-1)
                    top_local = torch.topk(dists, k=min(per_a, len(avail)), largest=False).indices.tolist()
                    for li in top_local:
                        pi = avail[li]
                        sc_val = float(L_pool_hat_np[pi]) if use_screen else float(-dists[li].item())
                        if pi not in cand_scores or sc_val > cand_scores[pi]:
                            cand_scores[pi] = sc_val
                picked = [pi for pi, _ in sorted(cand_scores.items(), key=lambda kv: kv[1], reverse=True)[:10]]
                visited.update(picked)
            vis_arr = np.array(sorted(visited))
            top5 = vis_arr[np.argsort(J_pool[vis_arr])[-5:]]
            cf_stats[mode]["top5_J"].append(float(np.mean(J_pool[top5])))
            cf_stats[mode]["top5_ip"].append(float(np.mean(ip_pool[top5])))
            cf_stats[mode]["top5_occ"].append(float(np.mean(occ_pool[top5])))

    res["block5_screen_counterfactual"] = {
        m: {k: round(float(np.mean(v)), 4) for k, v in d.items()} for m, d in cf_stats.items()
    }
    print(f"[{target}] Block 5 (Screen 2x2 counterfactual) done in {time.time()-t5:.1f}s", flush=True)

    # =========================================================================
    # BLOCK 6: Forward Validity vs Radius & Elite 24-Step Handoff / Phantom Sat
    # =========================================================================
    t6 = time.time()
    # 6a. Forward validity curve on held-out pairs
    r_bins = [(0.0, 0.35), (0.35, 0.55), (0.55, 0.75), (0.75, 1.00), (1.00, 1.50)]
    bin_rel_err: dict[str, list[float]] = {f"[{a:.2f},{b:.2f})": [] for a, b in r_bins}
    bin_dL_pred: dict[str, list[float]] = {f"[{a:.2f},{b:.2f})": [] for a, b in r_bins}
    bin_dL_true: dict[str, list[float]] = {f"[{a:.2f},{b:.2f})": [] for a, b in r_bins}

    for fi in range(5):
        va = np.where(fold == fi)[0]
        va_t = torch.tensor(va)
        W_f = W1h_folds[fi]
        # Subsample 80 anchors x 25 targets in va fold
        sub_a = va[: min(60, len(va))]
        for ai in sub_a:
            z_a = Z_anc[ai : ai + 1]
            G_a = G_cat[ai : ai + 1]
            d_r = (Z_anc[va_t] - z_a).pow(2).sum(1).sqrt() / max(z_rms, 1e-6)
            G_loc = G_a + (Z_anc[va_t] - z_a) @ W_f
            G_tr_va = G_cat[va_t]
            num = (G_tr_va - G_loc).pow(2).sum(1).sqrt()
            den = (G_tr_va - G_a).pow(2).sum(1).sqrt().clamp_min(1e-6)
            rel_e = (num / den).numpy()
            zc_pl_l, zc_lp_l, sc_lig_l, g1_l, g2_l = split_g_blocks(G_loc, g_dims, P)
            with torch.no_grad():
                L_loc, _ = heads.eval_heads(
                    zc_pl_l, zc_lp_l, sc_lig_l, g1_l, g2_l,
                    [mw_list[j] for j in va], [nlig_list[j] for j in va], "balanced", c_aff,
                )
            dL_p = (L_loc.numpy() - J_obj["balanced"][ai])
            dL_t = (J_obj["balanced"][va] - J_obj["balanced"][ai])
            d_r_np = d_r.numpy()
            for a, b in r_bins:
                key = f"[{a:.2f},{b:.2f})"
                m = (d_r_np >= a) & (d_r_np < b) & (va != ai)
                if np.any(m):
                    bin_rel_err[key].extend(rel_e[m].tolist())
                    bin_dL_pred[key].extend(dL_p[m].tolist())
                    bin_dL_true[key].extend(dL_t[m].tolist())

    fwd_curve = {}
    for a, b in r_bins:
        key = f"[{a:.2f},{b:.2f})"
        p_arr = np.array(bin_dL_pred[key])
        t_arr = np.array(bin_dL_true[key])
        fwd_curve[key] = {
            "n_pairs": int(len(p_arr)),
            "rel_G_err_med": round(float(np.median(bin_rel_err[key])), 4) if len(p_arr) else None,
            "dL_spearman": round(spearman_np(p_arr, t_arr), 4) if len(p_arr) > 5 else None,
            "dL_sign_acc": round(float(np.mean((p_arr > 0) == (t_arr > 0))), 4) if len(p_arr) else None,
        }

    # 6b. Elite vs Random 24-step ascent in Z-space (1hZ msSat) vs unconstrained G-space (phantom saturation!)
    g_rms = float((G_cat - G_cat.mean(0, keepdim=True)).pow(2).sum(1).mean().sqrt().item())
    ms_diag = {}
    for grp_name, grp_ix in [("random40", rand_idx), ("elite40", elite_idx)]:
        z_sat_trig, g_sat_trig = 0, 0
        z_im_gains, z_real_gains = [], []
        g_im_gains, g_proj_im_gains = [], []
        cos_0_24 = []
        shares_t = {0: [[], [], []], 8: [[], [], []], 16: [[], [], []], 24: [[], [], []]}
        for oi in grp_ix:
            fi = int(fold[oi])
            W_f = W1h_folds[fi]
            # Z-space 24-step ascent (exact 1hZ msSat)
            dz = torch.zeros((1, Z_anc.shape[1]), dtype=torch.float32)
            G_a = G_cat[oi : oi + 1]
            L0 = float(J_obj["balanced"][oi])
            g0_z = None
            sat_hit = False
            for step in range(25):
                dz_req = dz.detach().clone().requires_grad_(True)
                G_cur = G_a + dz_req @ W_f
                zc_pl, zc_lp, sc_lig, g1, g2 = split_g_blocks(G_cur, g_dims, P)
                L_cur, inf_c = heads.eval_heads(zc_pl, zc_lp, sc_lig, g1, g2, [mw_list[oi]], [nlig_list[oi]], "balanced", c_aff)
                if step in shares_t:
                    (g_ip,) = torch.autograd.grad(inf_c["L_ip"].sum(), dz_req, retain_graph=True)
                    (g_ap,) = torch.autograd.grad(inf_c["L_ap"].sum(), dz_req, retain_graph=True)
                    (g_av,) = torch.autograd.grad(inf_c["L_av"].sum(), dz_req, retain_graph=True)
                    n_ip, n_ap, n_av = float(g_ip.norm()), float(g_ap.norm()), float(g_av.norm())
                    s_tot = max(n_ip + n_ap + n_av, 1e-12)
                    shares_t[step][0].append(n_ip / s_tot)
                    shares_t[step][1].append(n_ap / s_tot)
                    shares_t[step][2].append(n_av / s_tot)
                (g_z,) = torch.autograd.grad(L_cur.sum(), dz_req)
                if step == 0:
                    g0_z = g_z.detach().clone()
                if step == 24:
                    break
                if max(float(inf_c["pkt_ip"].item()), float(inf_c["aff_p"].item())) >= 0.92:
                    sat_hit = True
                    break
                gn = float(g_z.norm().item())
                if gn > 1e-12:
                    dz = dz + (0.03 * z_rms) * (g_z.detach() / gn)
                    dn = float(dz.norm().item())
                    if dn > 0.50 * z_rms:
                        dz = dz * (0.50 * z_rms / dn)
            if sat_hit:
                z_sat_trig += 1
            if g0_z is not None and float(dz.norm().item()) > 1e-9:
                cos_0_24.append(float(F.cosine_similarity(g0_z, dz).item()))
            # Imagined gain vs nearest real held-out molecule
            with torch.no_grad():
                G_end = G_a + dz @ W_f
                zc_pl, zc_lp, sc_lig, g1, g2 = split_g_blocks(G_end, g_dims, P)
                L_end, _ = heads.eval_heads(zc_pl, zc_lp, sc_lig, g1, g2, [mw_list[oi]], [nlig_list[oi]], "balanced", c_aff)
            z_im_gains.append(float(L_end.item()) - L0)
            va = np.where(fold == fi)[0]
            va_other = [j for j in va if j != oi]
            z_target = Z_anc[oi : oi + 1] + dz
            d_near = torch.cdist(z_target, Z_anc[va_other]).reshape(-1)
            j_near = va_other[int(torch.argmin(d_near).item())]
            z_real_gains.append(float(J_obj["balanced"][j_near]) - L0)

            # Unconstrained G-space 24-step ascent (phantom saturation demo!)
            dG = torch.zeros_like(G_a)
            g_hit = False
            for step in range(24):
                dG_req = dG.detach().clone().requires_grad_(True)
                G_cur = G_a + dG_req
                zc_pl, zc_lp, sc_lig, g1, g2 = split_g_blocks(G_cur, g_dims, P)
                L_cur, inf_c = heads.eval_heads(zc_pl, zc_lp, sc_lig, g1, g2, [mw_list[oi]], [nlig_list[oi]], "balanced", c_aff)
                if max(float(inf_c["pkt_ip"].item()), float(inf_c["aff_p"].item())) >= 0.92:
                    g_hit = True
                    break
                (g_g,) = torch.autograd.grad(L_cur.sum(), dG_req)
                gn = float(g_g.norm().item())
                if gn > 1e-12:
                    dG = dG + (0.03 * g_rms) * (g_g.detach() / gn)
                    dn = float(dG.norm().item())
                    if dn > 0.50 * g_rms:
                        dG = dG * (0.50 * g_rms / dn)
            if g_hit:
                g_sat_trig += 1
            with torch.no_grad():
                zc_pl, zc_lp, sc_lig, g1, g2 = split_g_blocks(G_a + dG, g_dims, P)
                L_gend, _ = heads.eval_heads(zc_pl, zc_lp, sc_lig, g1, g2, [mw_list[oi]], [nlig_list[oi]], "balanced", c_aff)
                # Project dG onto Im(W_f^T) = realizable chemistry subspace!
                Qw, _ = torch.linalg.qr(W_f.double().T)  # [D_G, 256]
                dG_real = ((dG.double() @ Qw) @ Qw.T).float()
                zc_pl, zc_lp, sc_lig, g1, g2 = split_g_blocks(G_a + dG_real, g_dims, P)
                L_gproj, _ = heads.eval_heads(zc_pl, zc_lp, sc_lig, g1, g2, [mw_list[oi]], [nlig_list[oi]], "balanced", c_aff)
            g_im_gains.append(float(L_gend.item()) - L0)
            g_proj_im_gains.append(float(L_gproj.item()) - L0)

        ms_diag[grp_name] = {
            "Z_sat_gate_trigger_pct": round(100.0 * z_sat_trig / len(grp_ix), 1),
            "G_phantom_sat_trigger_pct": round(100.0 * g_sat_trig / len(grp_ix), 1),
            "Z_cos_g0_to_dZ24": round(float(np.mean(cos_0_24)), 4) if cos_0_24 else None,
            "Z_imagined_dL_mean": round(float(np.mean(z_im_gains)), 4),
            "Z_snapped_real_dL_mean": round(float(np.mean(z_real_gains)), 4),
            "G_imagined_dL_mean": round(float(np.mean(g_im_gains)), 4),
            "G_projected_to_ImW_dL_mean": round(float(np.mean(g_proj_im_gains)), 4),
            "G_phantom_loss_pct": round(100.0 * (1.0 - float(np.mean(g_proj_im_gains)) / max(float(np.mean(g_im_gains)), 1e-6)), 1),
            "Z_component_shares": {
                f"t{t}": {
                    "ip": round(float(np.mean(v[0])), 3),
                    "ap": round(float(np.mean(v[1])), 3),
                    "av": round(float(np.mean(v[2])), 3),
                }
                for t, v in shares_t.items() if v[0]
            },
        }
    res["block6_multistep_validity"] = {"forward_radius_curve": fwd_curve, "ascent_diagnostics": ms_diag}
    print(f"[{target}] Block 6 (Multistep validity + phantom sat) done in {time.time()-t6:.1f}s", flush=True)

    # =========================================================================
    # BLOCK 7: SNR_g + Split-Half Bootstrap Scaling & Weighted Ridge vs Soft20
    # =========================================================================
    t7 = time.time()
    # 7a. Split-half bootstrap cosine scaling for N in {100, 163, 256, 400, 600, 740}
    g_mean_bal = grad_G_obj["balanced"].mean(0)
    y_grad = (G_cat @ g_mean_bal).unsqueeze(1)  # [N, 1] scalar along mean readout gradient
    # Estimate d_eff(lam) and SNR_g strictly OOF across all N
    y_oof_g = torch.zeros(N)
    deff_folds = []
    for fi in range(5):
        tr = np.where(fold != fi)[0]
        va = np.where(fold == fi)[0]
        tr_t, va_t = torch.tensor(tr), torch.tensor(va)
        wg, bg, lam_g = fit_primal_ridge_loocv(Z_anc[tr_t], y_grad[tr_t])
        y_oof_g[va_t] = (Z_anc[va_t] @ wg + bg[None, :]).reshape(-1)
        Zc_tr = Z_anc[tr_t].double() - Z_anc[tr_t].double().mean(0, keepdim=True)
        sv2 = torch.linalg.svdvals(Zc_tr) ** 2
        deff_folds.append(float((sv2 / (sv2 + lam_g)).sum().item()))
    r2_g = r2_tensor(y_grad.reshape(-1), y_oof_g)
    snr_g = max(r2_g, 0.01) / max(1.0 - max(r2_g, 0.01), 0.01)
    deff_mean = float(np.mean(deff_folds))

    rng7 = np.random.default_rng(777)
    perm7 = rng7.permutation(N)
    half_A, half_B = perm7[: N // 2], perm7[N // 2 : 2 * (N // 2)]
    scaling_curve = {}
    for n_sub in (100, 163, 256, 400, 600, min(740, len(half_A))):
        if n_sub > len(half_A):
            continue
        coss = []
        for rep in range(10):
            ia = torch.tensor(rng7.choice(half_A, size=n_sub, replace=False))
            ib = torch.tensor(rng7.choice(half_B, size=n_sub, replace=False))
            wa, _, _ = fit_primal_ridge_loocv(Z_anc[ia], y_grad[ia])
            wb, _, _ = fit_primal_ridge_loocv(Z_anc[ib], y_grad[ib])
            coss.append(float(F.cosine_similarity(wa.reshape(1, -1), wb.reshape(1, -1)).item()))
        # Theoretical split-half cosine ~ cos^2(w_hat, w*) = 1 / (1 + d_eff / (N * SNR_g))
        th_cos2 = 1.0 / (1.0 + deff_mean / max(float(n_sub) * snr_g, 1e-6))
        scaling_curve[str(n_sub)] = {
            "empirical_split_half_cos": round(float(np.mean(coss)), 4),
            "theory_cos2_bound": round(float(th_cos2), 4),
        }

    # 7b. Full_All vs Filt_InPkt vs Filt_InPkt_Soft20 vs All-Anchor Importance-Weighted Ridge
    in_pkt_mask = pkt_occs >= 0.25
    n_in_tot = int(in_pkt_mask.sum())
    inpkt_sel = [i for i in range(N) if in_pkt_mask[i]]
    # Subsample up to 80 in-pocket eval points
    eval_in = inpkt_sel[:80] if len(inpkt_sel) >= 80 else inpkt_sel
    nn_loc_in = nn_local_all[eval_in] if eval_in else None

    def mean_tanimoto_div(ix_list: list[int]) -> float:
        sub = [fps_all[i] for i in ix_list[:200] if fps_all[i] is not None]
        if len(sub) < 10:
            return 0.0
        sims = []
        for i in range(min(60, len(sub))):
            s = DataStructs.BulkTanimotoSimilarity(sub[i], sub[i + 1 : min(60, len(sub))])
            sims.extend(s)
        return round(1.0 - float(np.mean(sims)), 4)

    def z_erank(ix_list: list[int]) -> float:
        if len(ix_list) < 10:
            return 0.0
        Zc = Z_anc[ix_list].double() - Z_anc[ix_list].double().mean(0, keepdim=True)
        ev = torch.linalg.svdvals(Zc) ** 2
        p = ev / ev.sum().clamp_min(1e-12)
        return round(float(torch.exp(-(p * p.clamp_min(1e-12).log()).sum()).item()), 2)

    filter_variants = ["Full_All", "Filt_InPkt", "Filt_InPkt_Soft20", "Wgt_off0.05", "Wgt_off0.10", "Wgt_off0.20", "Wgt_off0.50"]
    filter_out: dict[str, Any] = {"n_in_pocket": n_in_tot, "in_pocket_pct": round(100.0 * n_in_tot / N, 1)}
    for vname in filter_variants:
        G_oof_v = torch.zeros_like(G_cat)
        dZ_v = torch.zeros_like(Z_anc)
        n_used_folds = []
        tr_sample_for_div: list[int] = []
        for fi in range(5):
            tr = np.where(fold != fi)[0]
            va = np.where(fold == fi)[0]
            va_t = torch.tensor(va)
            in_tr = tr[in_pkt_mask[tr]]
            off_tr = tr[~in_pkt_mask[tr]]
            if vname == "Full_All":
                use_tr = tr
                w_tr = None
            elif vname == "Filt_InPkt":
                use_tr = in_tr if len(in_tr) >= 30 else tr
                w_tr = None
            elif vname == "Filt_InPkt_Soft20":
                n_keep_off = min(len(off_tr), max(int(round(0.25 * len(in_tr))), 0))
                rng_f = np.random.default_rng(77 + fi)
                pick_off = rng_f.choice(off_tr, size=n_keep_off, replace=False) if n_keep_off > 0 else np.array([], dtype=int)
                use_tr = np.concatenate([in_tr, pick_off]) if len(in_tr) >= 30 else tr
                w_tr = None
            else:
                w_off_val = float(vname.split("off")[1])
                use_tr = tr
                w_arr = np.where(in_pkt_mask[tr], 1.0, w_off_val)
                w_tr = torch.tensor(w_arr, dtype=torch.float32)
            n_used_folds.append(len(use_tr))
            if fi == 0:
                tr_sample_for_div = use_tr.tolist()
            use_t = torch.tensor(use_tr)
            if w_tr is None:
                W_v, b_v, _ = fit_blockwise_rawdual(Z_anc[use_t], [gv[use_t] for gv in G_views], use_primal=True)
            else:
                Ws_v, bs_v = [], []
                for gv in G_views:
                    wi, bi, _ = fit_weighted_primal_ridge(Z_anc[use_t], gv[use_t], w_tr)
                    Ws_v.append(wi)
                    bs_v.append(bi)
                W_v, b_v = torch.cat(Ws_v, dim=1), torch.cat(bs_v, dim=0)
            G_oof_v[va_t] = Z_anc[va_t] @ W_v + b_v[None, :]
            dZ_v[va_t] = grad_G_obj["balanced"][va_t] @ W_v.T

        zc_pl_v, zc_lp_v, sc_lig_v, g1_v, g2_v = split_g_blocks(G_oof_v, g_dims, P)
        with torch.no_grad():
            L_v, _ = heads.eval_heads(zc_pl_v, zc_lp_v, sc_lig_v, g1_v, g2_v, mw_list, nlig_list, "balanced", c_aff)
        L_v_np = L_v.numpy()
        entry: dict[str, Any] = {
            "n_train_mean": round(float(np.mean(n_used_folds)), 1),
            "tanimoto_div": mean_tanimoto_div(tr_sample_for_div),
            "z_erank": z_erank(tr_sample_for_div),
            "oof_rho_all": round(spearman_np(L_v_np, J_obj["balanced"]), 4),
            "oof_rho_inpkt": round(spearman_np(L_v_np[in_pkt_mask], J_obj["balanced"][in_pkt_mask]), 4) if n_in_tot >= 20 else None,
            "align_all_J": eval_dz_alignment(dZ_v[sel_80], sel_80, Z_anc, J_obj["balanced"], nn_loc_80, n_low_split=40),
            "align_all_pkt_occ": eval_dz_alignment(dZ_v[sel_80], sel_80, Z_anc, pkt_occs, nn_loc_80),
        }
        if eval_in and nn_loc_in is not None:
            entry["align_inpkt_J"] = eval_dz_alignment(dZ_v[eval_in], eval_in, Z_anc, J_obj["balanced"], nn_loc_in)
        filter_out[vname] = entry

    res["block7_scaling_and_filtering"] = {
        "r2_grad_proj": r2_g,
        "snr_g": round(snr_g, 4),
        "d_eff_mean": round(deff_mean, 2),
        "split_half_scaling": scaling_curve,
        "filter_vs_weighted_ridge": filter_out,
    }
    res["elapsed_sec"] = round(float(time.time() - t0), 1)
    print(f"[{target}] ALL 7 BLOCKS FINISHED in {res['elapsed_sec']}s! (SNR_g={snr_g:.3f}, d_eff={deff_mean:.1f})", flush=True)
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", required=True)
    ap.add_argument("--out-dir", default=str(PILOT_ROOT / "results_signal_anatomy_7p"))
    args = ap.parse_args()

    tmap = {t[0]: t for t in TARGETS}
    if args.target not in tmap:
        raise ValueError(f"Unknown target {args.target}; choose from {list(tmap)}")
    target, trunks_pt, anchors_dir = tmap[args.target]

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    heads = CPUFrozenBoltzHeads()
    Z_50k = torch.load(APTS_ROOT / "data/coati_bank_50k/coati_unpaired_50k.pt", map_location="cpu", weights_only=False)["Z_50k"].float()
    out = run_target(target, trunks_pt, anchors_dir, heads, Z_50k)
    out_path = out_dir / f"anatomy_{target}.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"Saved {out_path}", flush=True)


if __name__ == "__main__":
    main()

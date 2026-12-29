#!/usr/bin/env python3
"""7-Protein Strictly-OOF CPU Verification of Oscar's 3 Hypotheses + Subagent 1 & 2 Theorems (~2 min across 7 parallel HPC CPU jobs).

Block A (Information Theory & Anchor-Count Scaling):
  - 1-Hop Direct Ridge (50k-whitened B -> G AND raw Z -> G) vs 2-Hop Forward (raw2h: B -> X_ML3 -> G)
    vs 2-Hop Reverse (2hRev: X_ML3 -> B) across N in {250, 500, 750, 1000, 1500}.
  - Semi-supervised crossover check: N_1=1500 trunks with N_2 in {250, 500} folded anchors.
  - Direct misspecification probe (Theorem 1A): OOF R^2 of B -> (G - G_hat_OOF(X_ML3)).

Block B (Generalizable Anchor Filtering + Fair Matched-N Random Controls):
  - Full_All, Filt_InPkt (pkt_occ>=0.25), Filt_InPkt_Soft20 (all in-pkt + 20% off-pkt), Ctrl_Rand_Kin,
    Filt_Top50_ipSAE, Filt_Top50_Bal, Ctrl_Rand_50pct — for BOTH 1-Hop (B->G) and 2-Hop (B->X->G),
    evaluated strictly OOF on BOTH in-pocket held-out molecules and all held-out molecules.

Block C (Intrinsic Manifold Ascent vs Legacy Radial msMP, Local k=1..15 AND Finite-Jump Shell k=16..60):
  - 2h_1s, 2h_ms_Euclid, 2h_ms_RadialProj_msMP (with full-rank dM_full & non-ascent step diagnostics!)
  - Clean Alg A: 2h_ms_AlgA_DualMirror (fixed cotangent theta = C_XX^+ dX pullback, full-rank, zero SVD!)
  - Clean Alg B: 2h_ms_AlgB_Bspace (composed 2-hop W_comp = W_b2x @ W_x2g inside 50k-COATI ||db|| <= r_B!)
  - Pure 1-Hop:  1h_1s and 1h_ms_Bspace (direct B -> G inside 50k-COATI ||db|| <= r_B, zero Pairformer!)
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
import torch.nn.functional as F

APTS_ROOT = Path(os.environ.get("APTS_ROOT", "/work3/s224177/stitching_mol_20261219/v2"))
PILOT_ROOT = Path("/work3/s224177/grad_stitch_pilot_20261227")
sys.path.insert(0, str(APTS_ROOT / "scripts"))
sys.path.insert(0, str(PILOT_ROOT / "scripts"))

from grad_stitch_m2_lab import spearman_np
from load_anchors import load_ready_anchors
from probe_fast5m import (
    TARGETS,
    CPUFrozenBoltzHeads,
    fit_dual_ridge,
    make_folds,
    scale_views,
    split_g_blocks,
)
from v2_iter17_v3_active import extract_ml3_views
from v2_stitch_v3 import GenerativeSpace


def fit_primal_ridge_loocv(
    X: torch.Tensor, Y: torch.Tensor, lam_grid: tuple[float, ...] = (1e-2, 3e-2, 1e-1, 3e-1, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0),
) -> tuple[torch.Tensor, torch.Tensor, float]:
    """Exact primal SVD ridge regression with analytic LOOCV (fast when D <= N). Returns (W, b, best_lam) where Yhat = X @ W + b."""
    Xd = X.double()
    Yd = Y.double()
    n = float(Xd.shape[0])
    xm = Xd.mean(0, keepdim=True)
    ym = Yd.mean(0, keepdim=True)
    Xc = Xd - xm
    Yc = Yd - ym
    U, S, Vh = torch.linalg.svd(Xc, full_matrices=False)
    s2 = S * S
    UtY = U.T @ Yc
    tr_scale = max(float(s2.sum().item()) / n, 1e-12)
    U32, Yc32, UtY32, s2_32 = U.float(), Yc.float(), UtY.float(), s2.float()
    best_lam, best_err = tr_scale, float("inf")
    for mult in lam_grid:
        lam = float(mult) * tr_scale
        filt = s2_32 / (s2_32 + lam)
        h = (U32 * U32) @ filt + 1.0 / n
        Yh = U32 @ (filt[:, None] * UtY32)
        res = (Yc32 - Yh) / (1.0 - h).clamp_min(1e-4)[:, None]
        err = float(res.pow(2).mean().item())
        if err < best_err:
            best_err = err
            best_lam = lam
    w_s = S / (s2 + best_lam)
    W = ((Vh.T * w_s[None, :]) @ UtY).float()
    b = (ym - xm @ W.double()).reshape(-1).float()
    return W, b, float(best_lam)


def eval_dz_alignment(
    dZ: torch.Tensor, sel_idx: list[int], Z_anc: torch.Tensor, J_true: np.ndarray,
    nn_local: torch.Tensor, nn_shell: torch.Tensor | None = None, n_low_split: int | None = None,
) -> dict[str, float]:
    dZn = F.normalize(dZ.double(), dim=1)
    dots_all, djs_all, lifts_all, lifts_low, lifts_hi = [], [], [], [], []
    for ri, oi in enumerate(sel_idx):
        js = nn_local[ri]
        diffs_n = F.normalize(Z_anc[js].double() - Z_anc[oi : oi + 1].double(), dim=1)
        dots = (diffs_n @ dZn[ri]).numpy()
        djs = J_true[js.numpy()] - J_true[oi]
        dots_all.append(dots)
        djs_all.append(djs)
        lift = float(djs[int(np.argmax(dots))] - np.mean(djs))
        lifts_all.append(lift)
        if n_low_split is not None:
            (lifts_low if ri < n_low_split else lifts_hi).append(lift)
    out: dict[str, float] = {
        "dir_spearman": round(spearman_np(np.concatenate(dots_all), np.concatenate(djs_all)), 4),
        "lift_all": round(float(np.mean(lifts_all)), 4),
    }
    if n_low_split is not None:
        out["lift_low"] = round(float(np.mean(lifts_low)), 4)
        out["lift_elite"] = round(float(np.mean(lifts_hi)), 4)
    if nn_shell is not None:
        sdots, sdjs, slifts = [], [], []
        for ri, oi in enumerate(sel_idx):
            js = nn_shell[ri]
            diffs_n = F.normalize(Z_anc[js].double() - Z_anc[oi : oi + 1].double(), dim=1)
            dots = (diffs_n @ dZn[ri]).numpy()
            djs = J_true[js.numpy()] - J_true[oi]
            sdots.append(dots)
            sdjs.append(djs)
            slifts.append(float(djs[int(np.argmax(dots))] - np.mean(djs)))
        out["shell_spearman"] = round(spearman_np(np.concatenate(sdots), np.concatenate(sdjs)), 4)
        out["shell_lift"] = round(float(np.mean(slifts)), 4)
    return out


def run_target(
    target: str, trunks_pt: str, anchors_dir: str, heads: CPUFrozenBoltzHeads, Z_50k: torch.Tensor, Y_space: GenerativeSpace,
) -> dict[str, Any]:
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
    B_anc = Y_space.transform([Z_anc], apply_fresh=False)
    V_s = (Y_space.V.double() * Y_space.var.double().sqrt()[None, :]) * float(Y_space.size[0])
    mw_list = [float(pre_bank["scores"][i].get("mw", 380.0)) for i in keep_i]
    nlig_list = [int(pre_bank["n_lig_tokens"][i].item()) for i in keep_i]
    pkt_occs = np.array([float(pre_bank["scores"][i].get("pkt_occ", 1.0)) for i in keep_i])
    ipsae_arr = np.array([float(pre_bank["scores"][i].get("ipsae", pre_bank["scores"][i].get("ipSAE", 0.0))) for i in keep_i])

    c_aff = float(np.percentile([-float(pre_bank["scores"][i]["aff_val"]) for i in keep_i[:100]], 85))
    with torch.no_grad():
        zc_pl, zc_lp, sc_lig, g1, g2 = split_g_blocks(G_cat, g_dims, P)
        L_true, _ = heads.eval_heads(zc_pl, zc_lp, sc_lig, g1, g2, mw=mw_list, n_lig_tokens=nlig_list, obj_name="balanced", c_aff=c_aff)
    J_true = L_true.numpy()

    v_ML3 = extract_ml3_views(trunks, p_tpos, [21, 42, 63], include_c_mean=False)
    X_ML3, _, _, _ = scale_views(v_ML3)

    G_var = G_cat.detach().clone().requires_grad_(True)
    with torch.enable_grad():
        zc_pl, zc_lp, sc_lig, g1, g2 = split_g_blocks(G_var, g_dims, P)
        L_all, _ = heads.eval_heads(zc_pl, zc_lp, sc_lig, g1, g2, mw=mw_list, n_lig_tokens=nlig_list, obj_name="balanced", c_aff=c_aff)
        L_all.sum().backward()
    dL_dG_all = G_var.grad.detach().float()

    fold = make_folds(N, k=5, seed=7)

    # Precompute COATI neighbors: local k=1..15 AND finite-jump shell k=16..60
    Zn_all = F.normalize(Z_anc.double(), dim=1)
    S_all = Zn_all @ Zn_all.T
    S_all.fill_diagonal_(-2.0)
    _, nn_top60 = torch.topk(S_all, k=60, dim=1)
    nn_local_all = nn_top60[:, :15]
    nn_shell_all = nn_top60[:, 15:60]

    order_j = np.argsort(J_true)
    sel_idx = order_j[:40].tolist() + order_j[-40:].tolist()
    K = len(sel_idx)
    nn_sel = nn_local_all[sel_idx]
    nn_sel_shell = nn_shell_all[sel_idx]
    G_sel = G_cat[sel_idx].float()
    mw_s = [mw_list[i] for i in sel_idx]
    nl_s = [nlig_list[i] for i in sel_idx]
    fold_sel = [int(fold[i]) for i in sel_idx]
    fold_groups = [(f, torch.tensor([ri for ri in range(K) if fold_sel[ri] == f], dtype=torch.long)) for f in range(5)]
    fold_groups = [(f, idx_f) for f, idx_f in fold_groups if len(idx_f) > 0]

    def eval_pred_G_rho(G_hat: torch.Tensor, mask: np.ndarray | None = None) -> float:
        with torch.no_grad():
            if mask is None:
                zc_pl, zc_lp, sc_lig, g1, g2 = split_g_blocks(G_hat, g_dims, P)
                Lp, _ = heads.eval_heads(zc_pl, zc_lp, sc_lig, g1, g2, mw=mw_list, n_lig_tokens=nlig_list, obj_name="balanced", c_aff=c_aff)
                return round(spearman_np(Lp.numpy(), J_true), 4)
            idxs = np.where(mask)[0].tolist()
            if len(idxs) < 20:
                return float("nan")
            zc_pl, zc_lp, sc_lig, g1, g2 = split_g_blocks(G_hat[idxs], g_dims, P)
            Lp, _ = heads.eval_heads(
                zc_pl, zc_lp, sc_lig, g1, g2,
                mw=[mw_list[i] for i in idxs], n_lig_tokens=[nlig_list[i] for i in idxs], obj_name="balanced", c_aff=c_aff,
            )
            return round(spearman_np(Lp.numpy(), J_true[idxs]), 4)

    # =========================================================================
    # BLOCK A: 1-HOP (B->G and Z->G) vs 2-HOP (raw2h & 2hRev) + SCALING + SEMI-SUP
    # =========================================================================
    block_a: dict[str, Any] = {}
    W_x2g_full, W_b2x_full, W_b2g_full, W_z2g_full = [], [], [], []
    Xc_full = []
    Ghat_2h_from_X_full = torch.zeros_like(G_cat)

    # First fit full-fold Hop 1 (B -> X_ML3 on all train anchors) for semi-supervised N_1=1500 test too
    for f in range(5):
        tr = torch.tensor(np.where(fold != f)[0], dtype=torch.long)
        W_b2x_f, _, _ = fit_primal_ridge_loocv(B_anc[tr], X_ML3[tr])
        W_b2x_full.append(W_b2x_f)
        Xc_full.append(X_ML3[tr] - X_ML3[tr].mean(0, keepdim=True))

    for n_tot in (250, 500, 750, 1000, N):
        Ghat_1h_B = torch.zeros_like(G_cat)
        Ghat_1h_Z = torch.zeros_like(G_cat)
        Ghat_2h_from_X = torch.zeros_like(G_cat)
        Ghat_2h_from_B = torch.zeros_like(G_cat)
        dZ_1h_B = torch.zeros((N, Z_anc.shape[1]), dtype=torch.float32)
        dZ_1h_Z = torch.zeros((N, Z_anc.shape[1]), dtype=torch.float32)
        dZ_2h_fwd = torch.zeros((N, Z_anc.shape[1]), dtype=torch.float32)
        dZ_2h_rev = torch.zeros((N, Z_anc.shape[1]), dtype=torch.float32)
        dZ_2h_semisup = torch.zeros((N, Z_anc.shape[1]), dtype=torch.float32)

        for f in range(5):
            tr_all = np.where(fold != f)[0]
            te = torch.tensor(np.where(fold == f)[0], dtype=torch.long)
            n_tr_cap = min(len(tr_all), max(20, int(round(0.8 * n_tot))))
            perm_f = np.random.default_rng(100 + f).permutation(tr_all)[:n_tr_cap]
            tr = torch.tensor(perm_f, dtype=torch.long)

            # 1-Hop Direct Ridge on 50k-whitened B (same COATI metric as 2-hop!) AND on raw Z
            W_b2g, b_b2g, _ = fit_primal_ridge_loocv(B_anc[tr], G_cat[tr])
            W_z2g, b_z2g, _ = fit_primal_ridge_loocv(Z_anc[tr], G_cat[tr])
            Ghat_1h_B[te] = B_anc[te] @ W_b2g + b_b2g
            Ghat_1h_Z[te] = Z_anc[te] @ W_z2g + b_z2g
            gb_1h = dL_dG_all[te].double() @ W_b2g.double().T
            dZ_1h_B[te] = (gb_1h @ V_s.T).float()
            dZ_1h_Z[te] = dL_dG_all[te] @ W_z2g.T

            # 2-Hop Forward (raw2h): B -> X_ML3 (same tr) and X_ML3 -> G_post (same tr)
            W_x2g, b_x2g, _ = fit_dual_ridge(X_ML3[tr], G_cat[tr])
            W_b2x, b_b2x, _ = (W_b2x_full[f], (X_ML3[tr].mean(0) - B_anc[tr].mean(0) @ W_b2x_full[f]), 0.0) if n_tot == N else fit_primal_ridge_loocv(B_anc[tr], X_ML3[tr])
            Ghat_2h_from_X[te] = X_ML3[te] @ W_x2g + b_x2g
            Xhat_te = B_anc[te] @ W_b2x + b_b2x
            Ghat_2h_from_B[te] = Xhat_te @ W_x2g + b_x2g
            gx_te = dL_dG_all[te] @ W_x2g.T
            dZ_2h_fwd[te] = ((gx_te.double() @ W_b2x.double().T) @ V_s.T).float()
            # Semi-supervised Hop 1 (N_1=1500 trunks, N_2=n_tot folded anchors)
            dZ_2h_semisup[te] = ((gx_te.double() @ W_b2x_full[f].double().T) @ V_s.T).float()

            # 2-Hop Reverse (X_ML3 -> B)
            W_x2b, _, _ = fit_dual_ridge(X_ML3[tr], B_anc[tr])
            dZ_2h_rev[te] = ((gx_te.double() @ W_x2b.double()) @ V_s.T).float()

            if n_tot == N:
                W_x2g_full.append(W_x2g)
                W_b2g_full.append(W_b2g)
                W_z2g_full.append(W_z2g)
                Ghat_2h_from_X_full[te] = Ghat_2h_from_X[te]

        block_a[f"N_{n_tot}"] = {
            "n_train_per_fold": int(round(0.8 * n_tot)),
            "oof_G_rho_1h_B2G": eval_pred_G_rho(Ghat_1h_B),
            "oof_G_rho_1h_Z2G": eval_pred_G_rho(Ghat_1h_Z),
            "oof_G_rho_2h_B2X2G": eval_pred_G_rho(Ghat_2h_from_B),
            "oof_G_rho_hop2_X2G": eval_pred_G_rho(Ghat_2h_from_X),
            "align_1h_B_1s": eval_dz_alignment(dZ_1h_B[sel_idx], sel_idx, Z_anc, J_true, nn_sel, nn_sel_shell, n_low_split=40),
            "align_1h_Z_1s": eval_dz_alignment(dZ_1h_Z[sel_idx], sel_idx, Z_anc, J_true, nn_sel, nn_sel_shell, n_low_split=40),
            "align_2h_fwd_1s": eval_dz_alignment(dZ_2h_fwd[sel_idx], sel_idx, Z_anc, J_true, nn_sel, nn_sel_shell, n_low_split=40),
            "align_2h_semisup_1s": eval_dz_alignment(dZ_2h_semisup[sel_idx], sel_idx, Z_anc, J_true, nn_sel, nn_sel_shell, n_low_split=40),
            "align_2h_rev_1s": eval_dz_alignment(dZ_2h_rev[sel_idx], sel_idx, Z_anc, J_true, nn_sel, nn_sel_shell, n_low_split=40),
            "cos_1hB_vs_2h_fwd": round(float(F.cosine_similarity(dZ_1h_B[sel_idx], dZ_2h_fwd[sel_idx], dim=1).mean().item()), 4),
            "cos_1hB_vs_1hZ": round(float(F.cosine_similarity(dZ_1h_B[sel_idx], dZ_1h_Z[sel_idx], dim=1).mean().item()), 4),
        }

    # Theorem 1A direct misspecification probe: OOF R^2 of B -> (G - Ghat_2h_from_X_full)
    eta_oof = G_cat - Ghat_2h_from_X_full
    eta_hat = torch.zeros_like(eta_oof)
    for f in range(5):
        tr = torch.tensor(np.where(fold != f)[0], dtype=torch.long)
        te = torch.tensor(np.where(fold == f)[0], dtype=torch.long)
        W_e, b_e, _ = fit_primal_ridge_loocv(B_anc[tr], eta_oof[tr])
        eta_hat[te] = B_anc[te] @ W_e + b_e
    ss_res = float((eta_oof - eta_hat).pow(2).sum().item())
    ss_tot = float((eta_oof - eta_oof.mean(0, keepdim=True)).pow(2).sum().item())
    block_a["theorem1A_misspec_R2_B_to_eta"] = round(1.0 - ss_res / max(ss_tot, 1e-12), 5)

    # =========================================================================
    # BLOCK B: GENERALIZABLE ANCHOR FILTERING + FAIR MATCHED-N RANDOM CONTROLS
    # =========================================================================
    in_pkt_mask = pkt_occs >= 0.25
    n_in_pkt_tot = int(in_pkt_mask.sum())
    in_pkt_starts = np.where(in_pkt_mask)[0]
    if len(in_pkt_starts) > 120:
        ord_in = in_pkt_starts[np.argsort(J_true[in_pkt_starts])]
        sel_in = ord_in[:40].tolist() + ord_in[-40:].tolist()
        split_in = 40
    else:
        sel_in = in_pkt_starts.tolist()
        split_in = len(sel_in) // 2
    nn_sel_in = nn_local_all[sel_in] if len(sel_in) > 0 else None

    regimes = [
        "Full_All",
        "Filt_InPkt",
        "Filt_InPkt_Soft20",
        "Ctrl_Rand_Kin",
        "Filt_Top50_ipSAE",
        "Filt_Top50_Bal",
        "Ctrl_Rand_50pct",
    ]
    block_b: dict[str, Any] = {
        "n_total": N,
        "n_in_pocket": n_in_pkt_tot,
        "in_pocket_frac": round(n_in_pkt_tot / float(N), 4),
        "regimes": {},
    }

    for reg in regimes:
        Ghat_1h = torch.zeros_like(G_cat)
        Ghat_2h = torch.zeros_like(G_cat)
        dZ_1h = torch.zeros((N, Z_anc.shape[1]), dtype=torch.float32)
        dZ_2h = torch.zeros((N, Z_anc.shape[1]), dtype=torch.float32)
        tr_counts = []

        for f in range(5):
            tr_all = np.where(fold != f)[0]
            te = torch.tensor(np.where(fold == f)[0], dtype=torch.long)
            r_f = np.random.default_rng(500 + f)
            in_tr = tr_all[in_pkt_mask[tr_all]]
            off_tr = tr_all[~in_pkt_mask[tr_all]]
            k_in = len(in_tr)
            k_50 = max(30, len(tr_all) // 2)

            if reg == "Full_All":
                chosen = tr_all
            elif reg == "Filt_InPkt":
                chosen = in_tr if len(in_tr) >= 30 else tr_all
            elif reg == "Filt_InPkt_Soft20":
                n_off_add = min(len(off_tr), max(0, int(round(0.25 * len(in_tr)))))
                chosen = np.concatenate([in_tr, r_f.choice(off_tr, size=n_off_add, replace=False)]) if n_off_add > 0 else in_tr
            elif reg == "Ctrl_Rand_Kin":
                chosen = r_f.choice(tr_all, size=max(30, k_in), replace=False)
            elif reg == "Filt_Top50_ipSAE":
                chosen = tr_all[np.argsort(ipsae_arr[tr_all])[-k_50:]]
            elif reg == "Filt_Top50_Bal":
                chosen = tr_all[np.argsort(J_true[tr_all])[-k_50:]]
            elif reg == "Ctrl_Rand_50pct":
                chosen = r_f.choice(tr_all, size=k_50, replace=False)
            else:
                raise ValueError(reg)

            tr_counts.append(int(len(chosen)))
            tr = torch.tensor(chosen, dtype=torch.long)

            W_b2g, b_b2g, _ = fit_primal_ridge_loocv(B_anc[tr], G_cat[tr])
            Ghat_1h[te] = B_anc[te] @ W_b2g + b_b2g
            dZ_1h[te] = ((dL_dG_all[te].double() @ W_b2g.double().T) @ V_s.T).float()

            W_x2g, b_x2g, _ = fit_dual_ridge(X_ML3[tr], G_cat[tr])
            W_b2x, _, _ = fit_primal_ridge_loocv(B_anc[tr], X_ML3[tr])
            Ghat_2h[te] = X_ML3[te] @ W_x2g + b_x2g
            gx_te = dL_dG_all[te] @ W_x2g.T
            dZ_2h[te] = ((gx_te.double() @ W_b2x.double().T) @ V_s.T).float()

        entry: dict[str, Any] = {
            "mean_n_train": round(float(np.mean(tr_counts)), 1),
            "oof_1h_rho_all": eval_pred_G_rho(Ghat_1h),
            "oof_1h_rho_inpkt": eval_pred_G_rho(Ghat_1h, in_pkt_mask),
            "oof_2h_hop2_rho_all": eval_pred_G_rho(Ghat_2h),
            "oof_2h_hop2_rho_inpkt": eval_pred_G_rho(Ghat_2h, in_pkt_mask),
            "align_1h_all80": eval_dz_alignment(dZ_1h[sel_idx], sel_idx, Z_anc, J_true, nn_sel, n_low_split=40),
            "align_2h_all80": eval_dz_alignment(dZ_2h[sel_idx], sel_idx, Z_anc, J_true, nn_sel, n_low_split=40),
        }
        if nn_sel_in is not None and len(sel_in) >= 20:
            entry["align_1h_inpkt"] = eval_dz_alignment(dZ_1h[sel_in], sel_in, Z_anc, J_true, nn_sel_in, n_low_split=split_in)
            entry["align_2h_inpkt"] = eval_dz_alignment(dZ_2h[sel_in], sel_in, Z_anc, J_true, nn_sel_in, n_low_split=split_in)
        block_b["regimes"][reg] = entry

    # =========================================================================
    # BLOCK C: INTRINSIC MANIFOLD STEPS (ALG A, ALG B, 1H B-SPACE) VS msMP
    # =========================================================================
    # Build FULL-RANK Mahalanobis basis (all r = N_tr - 1 PCs!) to audit msMP's hidden tail drift!
    Vt256_X, sig256_X, VtFull_X, sigFull_X = [], [], [], []
    M_cg_full = []
    W_comp_full = []
    for f in range(5):
        Xcf = Xc_full[f]
        n_tr = float(Xcf.shape[0])
        Xcf_d = Xcf.double()
        ev, U = torch.linalg.eigh(Xcf_d @ Xcf_d.T)
        valid = ev > 1e-6
        r_full = int(valid.sum().item())
        s_full = ev[-r_full:].flip(0).sqrt()
        Vt_f = ((U[:, -r_full:].flip(1).T @ Xcf_d) / s_full[:, None]).float()
        sig_f = (s_full / math.sqrt(n_tr)).clamp_min(1e-4).float()
        VtFull_X.append(Vt_f); sigFull_X.append(sig_f)
        km = min(256, r_full)
        Vt256_X.append(Vt_f[:km]); sig256_X.append(sig_f[:km])
        M_cg_full.append(((Xcf @ W_x2g_full[f]) / math.sqrt(n_tr)).float())
        W_comp_full.append((W_b2x_full[f] @ W_x2g_full[f]).float())

    x_rms = max(float((X_ML3 - X_ML3.mean(0, keepdim=True)).pow(2).sum(1).mean().sqrt().item()), 1e-6)

    def batched_mat(mat: torch.Tensor, Ws: list[torch.Tensor]) -> torch.Tensor:
        chunks, order_idx = [], []
        for f, idx_f in fold_groups:
            chunks.append(mat[idx_f] @ Ws[f])
            order_idx.append(idx_f)
        cat_out = torch.cat(chunks, dim=0)
        cat_idx = torch.cat(order_idx, dim=0)
        inv = torch.empty_like(cat_idx)
        inv[cat_idx] = torch.arange(K)
        return cat_out[inv]

    def measure_mahal_X_both(dX: torch.Tensor) -> tuple[float, float, float]:
        d256, dfull, tail_frac = [], [], []
        for f, idx_f in fold_groups:
            cf = dX[idx_f] @ VtFull_X[f].T
            m_sq = (cf / sigFull_X[f][None, :]).pow(2)
            m256_sq = m_sq[:, :256].sum(dim=1)
            mfull_sq = m_sq.sum(dim=1).clamp_min(1e-12)
            d256.extend(m256_sq.sqrt().tolist())
            dfull.extend(mfull_sq.sqrt().tolist())
            tail_frac.extend(((mfull_sq - m256_sq).clamp_min(0.0) / mfull_sq).tolist())
        return round(float(np.mean(d256)), 2), round(float(np.mean(dfull)), 2), round(float(np.mean(tail_frac)), 3)

    def run_x_mode(mode: str, r_m: float = 3.0, sat_gate: float | None = 0.92) -> dict[str, Any]:
        dx_cur = torch.zeros((K, X_ML3.shape[1]), dtype=torch.float32)
        active = torch.ones((K,), dtype=torch.bool)
        r_cap = 0.50 * x_rms
        step_euc = 0.03 * x_rms
        n_steps = 1 if mode == "1s" else 24
        neg_ascent_steps, total_bnd_steps = 0, 0
        g0 = None

        for st in range(1, n_steps + 1):
            dx_var = dx_cur.detach().clone().requires_grad_(True)
            with torch.enable_grad():
                dG = batched_mat(dx_var, W_x2g_full)
                zc_pl, zc_lp, sc_lig, g1, g2 = split_g_blocks(G_sel + dG, g_dims, P)
                L_tot, inf = heads.eval_heads(zc_pl, zc_lp, sc_lig, g1, g2, mw=mw_s, n_lig_tokens=nl_s, obj_name="balanced", c_aff=c_aff)
                L_tot.sum().backward()
            g = dx_var.grad.detach()
            if g0 is None:
                g0 = g.clone()
            if sat_gate is not None and st >= 2:
                sat_now = (inf["pkt_ip"].detach() >= sat_gate) | (inf["aff_p"].detach() >= sat_gate)
                active = active & (~sat_now)

            dx_prev = dx_cur.clone()
            if mode == "1s":
                gn = g.norm(dim=1, keepdim=True).clamp_min(1e-8)
                dx_cur = step_euc * (g / gn)
            elif mode == "Euclid":
                gn = g.norm(dim=1, keepdim=True).clamp_min(1e-8)
                dx_cur = dx_cur + step_euc * (g / gn) * active.float().unsqueeze(1)
                dn = dx_cur.norm(dim=1, keepdim=True).clamp_min(1e-8)
                dx_cur = dx_cur * (dn.clamp_max(r_cap) / dn)
            elif mode == "RadialProj":
                gn = g.norm(dim=1, keepdim=True).clamp_min(1e-8)
                dx_cur = dx_cur + step_euc * (g / gn) * active.float().unsqueeze(1)
                for f, idx_f in fold_groups:
                    c = dx_cur[idx_f] @ Vt256_X[f].T
                    dm = (c / sig256_X[f][None, :]).norm(dim=1, keepdim=True).clamp_min(1e-8)
                    clipped = (dm.squeeze(1) > r_m) & active[idx_f]
                    if bool(clipped.any()):
                        total_bnd_steps += int(clipped.sum().item())
                    dx_cur[idx_f] = dx_cur[idx_f] * (dm.clamp_max(r_m) / dm)
                    if bool(clipped.any()):
                        delta_act = dx_cur[idx_f][clipped] - dx_prev[idx_f][clipped]
                        dots_asc = (g[idx_f][clipped] * delta_act).sum(dim=1)
                        neg_ascent_steps += int((dots_asc < 0).sum().item())

        dZ_rows = []
        for ri in range(K):
            fi = fold_sel[ri]
            dZ_rows.append(((dx_cur[ri : ri + 1].double() @ W_b2x_full[fi].double().T) @ V_s.T).reshape(-1).float())
        dZ_out = torch.stack(dZ_rows, dim=0)
        d256, dfull, tfrac = measure_mahal_X_both(dx_cur)
        al = eval_dz_alignment(dZ_out, sel_idx, Z_anc, J_true, nn_sel, nn_sel_shell, n_low_split=40)
        return {
            "dM_256": d256, "dM_full": dfull, "tail_gt256_frac": tfrac,
            "bnd_non_ascent_pct": round(100.0 * neg_ascent_steps / max(total_bnd_steps, 1), 1),
            "cos_g0": round(float(F.cosine_similarity(g0, dx_cur, dim=1).mean().item()), 3),
            "active_end_pct": round(float(100.0 * active.float().mean().item()), 1),
            **al,
        }

    def run_alg_a_dual_mirror(r_m: float = 3.0, sat_gate: float | None = 0.92) -> dict[str, Any]:
        """Subagent 1 Clean Algorithm A: exact full-rank Mahalanobis mirror descent in dual c-space
        with exact cotangent theta = C_XX^+ dX pullback (zero SVD, zero type error, exact 1s match at t=1)."""
        c_by_f = {f: torch.zeros((len(idx_f), Xc_full[f].shape[0]), dtype=torch.float32) for f, idx_f in fold_groups}
        th_by_f = {f: torch.zeros((len(idx_f), X_ML3.shape[1]), dtype=torch.float32) for f, idx_f in fold_groups}
        active = torch.ones((K,), dtype=torch.bool)
        step_m = r_m / 12.0
        dZ_0 = None
        for st in range(1, 25):
            # Build dG from c_by_f (strictly inside full-rank anchor manifold!)
            dG_parts, order_idx = [], []
            for f, idx_f in fold_groups:
                dG_parts.append(c_by_f[f] @ M_cg_full[f])
                order_idx.append(idx_f)
            cat_idx = torch.cat(order_idx, dim=0)
            inv = torch.empty_like(cat_idx); inv[cat_idx] = torch.arange(K)
            dG_all = torch.cat(dG_parts, dim=0)[inv].detach().requires_grad_(True)
            with torch.enable_grad():
                zc_pl, zc_lp, sc_lig, g1, g2 = split_g_blocks(G_sel + dG_all, g_dims, P)
                L_tot, inf = heads.eval_heads(zc_pl, zc_lp, sc_lig, g1, g2, mw=mw_s, n_lig_tokens=nl_s, obj_name="balanced", c_aff=c_aff)
                g_G = torch.autograd.grad(L_tot.sum(), dG_all)[0].detach()
            if sat_gate is not None and st >= 2:
                sat_now = (inf["pkt_ip"].detach() >= sat_gate) | (inf["aff_p"].detach() >= sat_gate)
                active = active & (~sat_now)
            for f, idx_f in fold_groups:
                g_x = g_G[idx_f] @ W_x2g_full[f].T
                g_c = (g_x @ Xc_full[f].T) / math.sqrt(float(Xc_full[f].shape[0]))
                inv_n = g_c.norm(dim=1, keepdim=True).clamp_min(1e-8).reciprocal()
                act_f = active[idx_f].float().unsqueeze(1)
                cf = c_by_f[f] + step_m * (g_c * inv_n) * act_f
                thf = th_by_f[f] + step_m * (g_x * inv_n) * act_f
                cn = cf.norm(dim=1, keepdim=True).clamp_min(1e-8)
                sc = cn.clamp_max(r_m) / cn
                c_by_f[f] = cf * sc
                th_by_f[f] = thf * sc
            if dZ_0 is None:
                rows0 = [None] * K
                for f, idx_f in fold_groups:
                    dz_f = ((th_by_f[f].double() @ W_b2x_full[f].double().T) @ V_s.T).float()
                    for li, gi in enumerate(idx_f.tolist()):
                        rows0[gi] = dz_f[li]
                dZ_0 = torch.stack(rows0, dim=0)

        rows_out = [None] * K
        c_norms = []
        for f, idx_f in fold_groups:
            c_norms.extend(c_by_f[f].norm(dim=1).tolist())
            dz_f = ((th_by_f[f].double() @ W_b2x_full[f].double().T) @ V_s.T).float()
            for li, gi in enumerate(idx_f.tolist()):
                rows_out[gi] = dz_f[li]
        dZ_out = torch.stack(rows_out, dim=0)
        al = eval_dz_alignment(dZ_out, sel_idx, Z_anc, J_true, nn_sel, nn_sel_shell, n_low_split=40)
        return {
            "dM_full": round(float(np.mean(c_norms)), 2),
            "cos_dZ0": round(float(F.cosine_similarity(dZ_0, dZ_out, dim=1).mean().item()), 3),
            "active_end_pct": round(float(100.0 * active.float().mean().item()), 1),
            **al,
        }

    def run_bspace_mode(Ws: list[torch.Tensor], r_b: float = 3.0, n_steps: int = 24, sat_gate: float | None = 0.92, slerp_shell: bool = False) -> dict[str, Any]:
        """Intrinsic COATI B-Space Ascent (d_B = B_anc.shape[1], used for BOTH Clean Alg B Composed 2-Hop AND Pure 1-Hop!)."""
        d_b = int(B_anc.shape[1])
        db_cur = torch.zeros((K, d_b), dtype=torch.float32)
        b0_sel = B_anc[sel_idx].float()
        b0_norm = b0_sel.norm(dim=1, keepdim=True).clamp_min(1e-6)
        active = torch.ones((K,), dtype=torch.bool)
        step_b = r_b / 12.0
        g0 = None
        for st in range(1, n_steps + 1):
            db_var = db_cur.detach().clone().requires_grad_(True)
            with torch.enable_grad():
                dG = batched_mat(db_var, Ws)
                zc_pl, zc_lp, sc_lig, g1, g2 = split_g_blocks(G_sel + dG, g_dims, P)
                L_tot, inf = heads.eval_heads(zc_pl, zc_lp, sc_lig, g1, g2, mw=mw_s, n_lig_tokens=nl_s, obj_name="balanced", c_aff=c_aff)
                L_tot.sum().backward()
            g = db_var.grad.detach()
            if g0 is None:
                g0 = g.clone()
            if sat_gate is not None and st >= 2:
                sat_now = (inf["pkt_ip"].detach() >= sat_gate) | (inf["aff_p"].detach() >= sat_gate)
                active = active & (~sat_now)
            if slerp_shell:
                # Project gradient onto tangent space of current shell b_cur = b0 + db, step along great circle!
                b_cur = b0_sel + db_cur
                b_hat = F.normalize(b_cur, dim=1)
                g_tan = g - (g * b_hat).sum(dim=1, keepdim=True) * b_hat
                gt_hat = F.normalize(g_tan, dim=1)
                theta = (step_b / b0_norm) * active.float().unsqueeze(1)
                b_next = b0_norm * (torch.cos(theta) * b_hat + torch.sin(theta) * gt_hat)
                db_try = b_next - b0_sel
                dn = db_try.norm(dim=1, keepdim=True).clamp_min(1e-8)
                db_cur = db_try * (dn.clamp_max(r_b) / dn)
            else:
                gn = g.norm(dim=1, keepdim=True).clamp_min(1e-8)
                if n_steps == 1:
                    db_cur = step_b * (g / gn)
                else:
                    db_cur = db_cur + step_b * (g / gn) * active.float().unsqueeze(1)
                    dn = db_cur.norm(dim=1, keepdim=True).clamp_min(1e-8)
                    db_cur = db_cur * (dn.clamp_max(r_b) / dn)
        dZ_out = (db_cur.double() @ V_s.T).float()
        al = eval_dz_alignment(dZ_out, sel_idx, Z_anc, J_true, nn_sel, nn_sel_shell, n_low_split=40)
        return {
            "dM_B": round(float(db_cur.norm(dim=1).mean().item()), 2),
            "cos_g0": round(float(F.cosine_similarity(g0, db_cur, dim=1).mean().item()), 3),
            "active_end_pct": round(float(100.0 * active.float().mean().item()), 1),
            **al,
        }

    # Quick high-D latent geometry diagnostics (Subagent 3): COATI cone/shell stats + Boltz readout gradient capture in anchor span!
    z_norms = Z_anc.norm(dim=1)
    z_mean_dir = F.normalize(Z_anc.mean(0, keepdim=True), dim=1)
    z_cone_cos = float((F.normalize(Z_anc, dim=1) @ z_mean_dir.T).mean().item())
    # Fraction of Boltz-2 readout gradient dL/dG captured by top-64 & full anchor span of G_cat
    Gc = G_cat - G_cat.mean(0, keepdim=True)
    _, Sg, Vhg = torch.linalg.svd(Gc.double(), full_matrices=False)
    r_g = int((Sg > 1e-6).sum().item())
    gh_proj_full = (dL_dG_all[sel_idx].double() @ Vhg[:r_g].T).pow(2).sum(dim=1)
    gh_proj_64 = (dL_dG_all[sel_idx].double() @ Vhg[:min(64, r_g)].T).pow(2).sum(dim=1)
    gh_tot = dL_dG_all[sel_idx].double().pow(2).sum(dim=1).clamp_min(1e-12)
    geom_diag = {
        "d_B_active": int(B_anc.shape[1]),
        "Z_norm_mean": round(float(z_norms.mean().item()), 3),
        "Z_norm_cv": round(float((z_norms.std() / z_norms.mean()).item()), 4),
        "Z_cone_mean_cos": round(z_cone_cos, 4),
        "dLdG_captured_by_anchor_span_pct": round(float(100.0 * (gh_proj_full / gh_tot).mean().item()), 2),
        "dLdG_captured_by_top64_G_PCs_pct": round(float(100.0 * (gh_proj_64 / gh_tot).mean().item()), 2),
    }

    block_c = {
        "geom_diagnostics": geom_diag,
        "2h_1s": run_x_mode("1s", sat_gate=None),
        "2h_ms_Euclid": run_x_mode("Euclid", sat_gate=None),
        "2h_ms_RadialProj_msMP": run_x_mode("RadialProj", r_m=3.0, sat_gate=0.92),
        "2h_ms_AlgA_DualMirror_r25": run_alg_a_dual_mirror(r_m=2.5, sat_gate=0.92),
        "2h_ms_AlgA_DualMirror_r30": run_alg_a_dual_mirror(r_m=3.0, sat_gate=0.92),
        "2h_ms_AlgB_Bspace_r25": run_bspace_mode(W_comp_full, r_b=2.5, n_steps=24, sat_gate=0.92),
        "2h_ms_AlgB_Bspace_r35": run_bspace_mode(W_comp_full, r_b=3.5, n_steps=24, sat_gate=0.92),
        "2h_ms_AlgB_SLERP_r35": run_bspace_mode(W_comp_full, r_b=3.5, n_steps=24, sat_gate=0.92, slerp_shell=True),
        "1h_1s_Bspace": run_bspace_mode(W_b2g_full, r_b=3.0, n_steps=1, sat_gate=None),
        "1h_ms_Bspace_r25": run_bspace_mode(W_b2g_full, r_b=2.5, n_steps=24, sat_gate=0.92),
        "1h_ms_Bspace_r35": run_bspace_mode(W_b2g_full, r_b=3.5, n_steps=24, sat_gate=0.92),
        "1h_ms_SLERP_r35": run_bspace_mode(W_b2g_full, r_b=3.5, n_steps=24, sat_gate=0.92, slerp_shell=True),
        "1h_ms_Bspace_r35_noGate": run_bspace_mode(W_b2g_full, r_b=3.5, n_steps=24, sat_gate=None),
    }

    a_full = block_a[f"N_{N}"]
    print(
        f"[{target.upper()} {time.time()-t0:.1f}s] "
        f"A(1hB vs 2h): G_rho={a_full['oof_G_rho_1h_B2G']} vs {a_full['oof_G_rho_2h_B2X2G']} (X2G={a_full['oof_G_rho_hop2_X2G']}, misspecR2={block_a['theorem1A_misspec_R2_B_to_eta']}) | "
        f"align 1hB={a_full['align_1h_B_1s']['dir_spearman']} vs 2h={a_full['align_2h_fwd_1s']['dir_spearman']} (cos={a_full['cos_1hB_vs_2h_fwd']}) | "
        f"C: msMP={block_c['2h_ms_RadialProj_msMP']['dir_spearman']}(dM256={block_c['2h_ms_RadialProj_msMP']['dM_256']},dMfull={block_c['2h_ms_RadialProj_msMP']['dM_full']},neg={block_c['2h_ms_RadialProj_msMP']['bnd_non_ascent_pct']}%) | "
        f"AlgA={block_c['2h_ms_AlgA_DualMirror_r30']['dir_spearman']} AlgB={block_c['2h_ms_AlgB_Bspace_r35']['dir_spearman']} 1hMS={block_c['1h_ms_Bspace_r35']['dir_spearman']}",
        flush=True,
    )
    return {
        "target": target, "N": N, "elapsed_s": round(time.time() - t0, 1),
        "block_a_1h_vs_2h_scaling": block_a,
        "block_b_anchor_filtering": block_b,
        "block_c_manifold_steps": block_c,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", type=str, required=True)
    args = ap.parse_args()
    t_all = time.time()
    torch.set_num_threads(min(8, os.cpu_count() or 4))
    heads = CPUFrozenBoltzHeads()
    bank = torch.load(APTS_ROOT / "data/coati_bank_50k/coati_unpaired_50k.pt", map_location="cpu", weights_only=False)
    Z_50k = bank["Z_50k"].float()
    Y_space = GenerativeSpace([Z_50k], cap=256, compute_fresh=False, compute_even=False, device=torch.device("cpu"))
    sel = [t for t in TARGETS if t[0] == args.target.lower()]
    assert sel, f"Unknown target {args.target}"
    tgt, tpt, adir = sel[0]
    res = run_target(tgt, tpt, adir, heads, Z_50k, Y_space)
    out_p = PILOT_ROOT / f"probe_oscar3_{tgt}.json"
    out_p.write_text(json.dumps(res, indent=2))
    print(f"=== DONE {tgt.upper()} IN {time.time()-t_all:.1f}s -> {out_p} ===", flush=True)


if __name__ == "__main__":
    main()

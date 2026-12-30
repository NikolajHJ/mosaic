#!/usr/bin/env python3
"""7-Protein Leave-One-Protein-Out CPU Probe for Cross-Protein Post-Diffusion Anchor Reuse.

Strictly zero-leakage 5-fold CV (all 300 test SMILES excluded from ALL 7 proteins on every fold!)
testing whether reusing post-diffusion anchors (`G_post`) from 6 other proteins improves 1-Hop
(`Z_raw -> G_post`) bridging on target protein T across anchor budgets N_T in {0, 50, 100, 200, 400, 600, 1200}.

Methods compared at every N_T:
  1. TargetOnly              : standard 5-block LOO ridge using ONLY target T's N_T anchors.
  2. PriorRes_Shared         : W_T = gamma* W_prior + dW_T on fixed-dim blocks (s_conf_lig, g1_pre, g2_pre),
                               where W_prior is fit on 6 other proteins (de-meaned) and gamma* in [0,1] + lambda
                               are selected analytically by LOO on target T's N_T anchors.
  3. PriorRes_All5_PktMean   : PriorRes_Shared PLUS pocket-averaged 128-D prior on z_conf_pl & z_conf_lp
                               (broadcast across target T's P_T pocket residues with LOO-selected gamma*).
  4. PriorRes_All5_Disjoint  : STRICT DISJOINT-SMILES control (excludes BOTH test SMILES AND target T's N_T
                               training SMILES from the 6 other proteins -> isolates pure new-molecule value!).
  5. SharedPool_w010         : weighted multi-protein pooling (target w=1.0, other-protein w=0.10, de-meaned)
                               on fixed-dim blocks (s_conf_lig, g1_pre, g2_pre) + target-only z_conf_pl/lp.
  6. SharedPool_w025         : same with other-protein w=0.25.
  7. AnisoBayes_All5         : Empirical-Bayes anisotropic ridge on ALL 5 blocks using the 6-protein
                               readout-predictive chemical covariance in 256-D COATI space (works for any P_T!).

Evaluated strictly OOF on:
  - Frozen Boltz-2 readout ranking: rho_bal, rho_ipsae, rho_aff_p, rho_aff_v
  - 2D-controlled 3D geometry: partial_rho_ipsae_after_2D, pae_per_residue_after2D
  - Realized COATI local-neighbor gradient ascent alignment (120 starts/protein):
    dir_sp_bal/lift_bal, dir_sp_ipsae/lift_ipsae, dir_sp_aff/lift_aff
  - Per-block R^2: z_conf_pl, z_conf_lp, s_conf_lig, g1_pre, g2_pre
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from rdkit import Chem
from rdkit.Chem import Descriptors

APTS_ROOT = Path(os.environ.get("APTS_ROOT", "/work3/s224177/stitching_mol_20261219/v2"))
PILOT_ROOT = Path("/work3/s224177/grad_stitch_pilot_20261227")
sys.path.insert(0, str(APTS_ROOT / "scripts"))
sys.path.insert(0, str(PILOT_ROOT / "scripts"))

from grad_stitch_m2_lab import spearman_np
from load_anchors import load_ready_anchors
from probe_fast5m import TARGETS, CPUFrozenBoltzHeads, fit_dual_ridge, make_folds, r2_tensor, split_g_blocks
from probe_oscar3_7p import eval_dz_alignment, fit_primal_ridge_loocv
from probe_signal_anatomy_7p import (
    compute_physchem_12,
    compute_readout_grads,
    extract_pae_pl,
    fit_weighted_primal_ridge,
    pearson_np,
)


def fit_ridge_loocv_auto(X: torch.Tensor, Y: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, float, float]:
    """Exact closed-form LOO ridge returning (W, b, best_lam, best_loo_mse). Works for any N vs D."""
    Xd, Yd = X.double(), Y.double()
    n, d = Xd.shape
    xm = Xd.mean(0, keepdim=True)
    ym = Yd.mean(0, keepdim=True)
    Xc = Xd - xm
    Yc = Yd - ym
    U, S, Vh = torch.linalg.svd(Xc, full_matrices=False)
    s2 = S * S
    UtY = U.T @ Yc
    tr_scale = max(float(s2.sum().item()) / max(n, 1), 1e-12)
    lam_grid = (1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0)
    U32, Yc32, UtY32, s2_32 = U.float(), Yc.float(), UtY.float(), s2.float()
    best_lam, best_err = tr_scale, float("inf")
    for mult in lam_grid:
        lam = float(mult) * tr_scale
        filt = s2_32 / (s2_32 + lam)
        h = (U32 * U32) @ filt + 1.0 / max(n, 1)
        Yh = U32 @ (filt[:, None] * UtY32)
        res = (Yc32 - Yh) / (1.0 - h).clamp_min(1e-3)[:, None]
        err = float(res.pow(2).mean().item())
        if err < best_err:
            best_err, best_lam = err, lam
    w_s = S / (s2 + best_lam)
    W = ((Vh.T * w_s[None, :]) @ UtY).float()
    b = (ym - xm @ W.double()).reshape(-1).float()
    return W, b, float(best_lam), float(best_err)


def fit_prior_residual_loocv(
    X: torch.Tensor, Y: torch.Tensor, W_prior: torch.Tensor,
    gammas: tuple[float, ...] = (0.0, 0.25, 0.5, 0.75, 1.0),
    svd_cache: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, float, float]:
    """Select prior scale gamma* and residual ridge penalty lambda* jointly by exact analytic LOO (single SVD!)."""
    Xd = X.double()
    n = Xd.shape[0]
    if svd_cache is None:
        xm = Xd.mean(0, keepdim=True)
        Xc = Xd - xm
        U, S, Vh = torch.linalg.svd(Xc, full_matrices=False)
    else:
        xm, U, S, Vh = svd_cache
    s2 = S * S
    tr_scale = max(float(s2.sum().item()) / max(n, 1), 1e-12)
    lam_grid = (1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0)
    U32, s2_32 = U.float(), s2.float()
    # Precompute hat-matrix leverage diagonals and filter vectors once across all lam & gamma!
    filts = [s2_32 / (s2_32 + float(m) * tr_scale) for m in lam_grid]
    inv_1mh = [1.0 / (1.0 - ((U32 * U32) @ flt + 1.0 / max(n, 1))).clamp_min(1e-3) for flt in filts]

    Yd = Y.double()
    Wp = W_prior.double()
    Xp = Xd @ Wp
    best_err = float("inf")
    best_g, best_lam, best_UtY, best_ym = 0.0, tr_scale, None, None
    for g in gammas:
        Y_res = Yd - float(g) * Xp
        ym = Y_res.mean(0, keepdim=True)
        Yc = Y_res - ym
        UtY = U.T @ Yc
        Yc32, UtY32 = Yc.float(), UtY.float()
        for m, flt, inv_d in zip(lam_grid, filts, inv_1mh):
            Yh = U32 @ (flt[:, None] * UtY32)
            err = float(((Yc32 - Yh) * inv_d[:, None]).pow(2).mean().item())
            if err < best_err:
                best_err = err
                best_g = float(g)
                best_lam = float(m) * tr_scale
                best_UtY = UtY
                best_ym = ym
    assert best_UtY is not None and best_ym is not None
    w_s = S / (s2 + best_lam)
    dW = ((Vh.T * w_s[None, :]) @ best_UtY)
    W_tot = (best_g * Wp + dW).float()
    b_tot = (best_ym - xm @ dW).reshape(-1).float()
    return W_tot, b_tot, best_g, best_lam


def fit_aniso_bayes_loocv(
    X: torch.Tensor, Y: torch.Tensor, Sigma_sqrt: torch.Tensor,
    alphas: tuple[float, ...] = (0.0, 0.25, 0.5, 0.8),
) -> tuple[torch.Tensor, torch.Tensor, float]:
    """Empirical-Bayes anisotropic ridge: precondition X by ((1-a)*I + a*Sigma_prior)^{1/2}, select (a, lam) by LOO."""
    # Pre-decompose Sigma_sqrt (symmetric PSD [D, D]): Sigma_prior = S_half @ S_half
    evals, evecs = torch.linalg.eigh(Sigma_sqrt.double())
    s_eig = (evals.clamp_min(0.0) ** 2)  # eigenvalues of Sigma_prior (normalized to mean 1)
    s_eig = s_eig / s_eig.mean().clamp_min(1e-12)
    Xd = X.double()
    best_err = float("inf")
    best_W, best_b, best_a = None, None, 0.0
    for a in alphas:
        scale_half = ((1.0 - a) + a * s_eig).clamp_min(1e-6).sqrt()
        P_half = (evecs * scale_half[None, :]) @ evecs.T  # [D, D]
        Xp = (Xd @ P_half).float()
        Wp, bp, _lam, err = fit_ridge_loocv_auto(Xp, Y)
        if err < best_err:
            best_err = err
            best_W = (P_half @ Wp.double()).float()
            best_b = bp
            best_a = float(a)
    assert best_W is not None and best_b is not None
    return best_W, best_b, best_a


def residualize_1d(y: np.ndarray, X_2d: np.ndarray) -> np.ndarray:
    """OLS residual of y after projecting out X_2d (+ intercept)."""
    X_aug = np.column_stack([np.ones(len(y)), X_2d])
    coef, *_ = np.linalg.lstsq(X_aug, y, rcond=None)
    return y - X_aug @ coef


def eval_2d_controlled_pae(
    heads: CPUFrozenBoltzHeads, zpl_true: torch.Tensor, zpl_pred: torch.Tensor, X_pc12_np: np.ndarray,
) -> float:
    """Mean per-residue Pearson correlation of predicted PAE after residualizing out 12 RDKit 2D descriptors."""
    pae_true = extract_pae_pl(heads, zpl_true)  # [N, P]
    pae_pred = extract_pae_pl(heads, zpl_pred)  # [N, P]
    corrs = []
    for p in range(pae_true.shape[1]):
        rt = residualize_1d(pae_true[:, p], X_pc12_np)
        rp = residualize_1d(pae_pred[:, p], X_pc12_np)
        corrs.append(pearson_np(rt, rp))
    return float(np.mean(corrs))


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", type=str, default="all", help="Single target (e.g. 21er) or 'all'")
    args = ap.parse_args()
    t_start = time.time()
    print("[INIT] Loading frozen Boltz-2 CPU heads & 50k COATI bank...", flush=True)
    heads = CPUFrozenBoltzHeads()
    Z_50k = torch.load(APTS_ROOT / "data/coati_bank_50k/coati_unpaired_50k.pt", map_location="cpu", weights_only=False)["Z_50k"].float()

    # 1) Load all 7 proteins and align onto exact shared SMILES (common bank_idx)
    raw_banks = {}
    bidx_sets = []
    for target, _trunks_pt, anchors_dir in TARGETS:
        b = load_ready_anchors(anchors_dir, max_anchors=1500)
        raw_banks[target] = b
        bidx_sets.append(set(b["bank_idx"].tolist()))
    common_bidx = sorted(set.intersection(*bidx_sets))
    N = len(common_bidx)
    t_names = [t[0] for t in TARGETS]
    print(f"[DATA] Loaded 7 proteins; shared SMILES N={N}", flush=True)

    Z_shared = Z_50k[common_bidx].float()  # [N, 256]
    # Verify shared SMILES and compute MW + 12 RDKit 2D descriptors once
    b0 = raw_banks[t_names[0]]
    map0 = {int(bi): i for i, bi in enumerate(b0["bank_idx"].tolist())}
    shared_smiles = [b0["smiles"][map0[bi]] for bi in common_bidx]
    mw_shared = [float(Descriptors.MolWt(Chem.MolFromSmiles(s))) for s in shared_smiles]
    X_pc12, _ = compute_physchem_12(shared_smiles)
    X_pc12_np = X_pc12.numpy()

    # Precompute COATI local neighbor graph (k=15) for directional alignment
    Z_n = F.normalize(Z_shared.double(), dim=1)
    cos_ZZ = Z_n @ Z_n.T
    cos_ZZ.fill_diagonal_(-2.0)
    nn_loc = torch.topk(cos_ZZ, k=15, dim=1).indices
    rng = np.random.default_rng(42)
    sel_120 = np.sort(rng.choice(N, size=min(120, N), replace=False)).tolist()
    nn_sel = nn_loc[sel_120]

    # Per-protein aligned data structures
    P_map: dict[str, int] = {}
    gdims_map: dict[str, list[int]] = {}
    G_blocks: dict[str, list[torch.Tensor]] = {}  # [zpl_flat, zlp_flat, slig, g1, g2]
    G_cat_map: dict[str, torch.Tensor] = {}
    G_pkt_mean: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}  # (mean_p(zpl), mean_p(zlp)) each [N, 128]
    nlig_map: dict[str, list[int]] = {}
    c_aff_map: dict[str, float] = {}
    true_scores: dict[str, dict[str, np.ndarray]] = {}
    true_grads: dict[str, dict[str, torch.Tensor]] = {}

    for tgt in t_names:
        b = raw_banks[tgt]
        bmap = {int(bi): i for i, bi in enumerate(b["bank_idx"].tolist())}
        ix = [bmap[bi] for bi in common_bidx]
        zpl = b["z_conf_pl"][ix].float()   # [N, P, 128]
        zlp = b["z_conf_lp"][ix].float()   # [N, P, 128]
        slig = b["s_conf_lig"][ix].float() # [N, 384]
        g1 = b["g1_pre"][ix].float()       # [N, 128]
        g2 = b["g2_pre"][ix].float()       # [N, 128]
        P = int(zpl.shape[1])
        P_map[tgt] = P
        blocks = [zpl.reshape(N, -1), zlp.reshape(N, -1), slig, g1, g2]
        G_blocks[tgt] = blocks
        gdims_map[tgt] = [int(v.shape[1]) for v in blocks]
        G_cat = torch.cat(blocks, dim=1)
        G_cat_map[tgt] = G_cat
        G_pkt_mean[tgt] = (zpl.mean(dim=1), zlp.mean(dim=1))
        nlig_map[tgt] = [int(b["n_lig_tokens"][i].item()) for i in ix]

        sc = [b["scores"][i] for i in ix]
        ips = np.array([float(s["pkt_ipsae"]) for s in sc], dtype=np.float64)
        aps = np.array([float(s["aff_prob"]) for s in sc], dtype=np.float64)
        avs = np.array([float(s["aff_val"]) for s in sc], dtype=np.float64)
        c_aff = float(np.median(avs))
        c_aff_map[tgt] = c_aff
        # Exact balanced / affinity / interface scalar targets + exact autograd readout grads
        true_scores[tgt] = {
            "ipsae": ips,
            "aff_p": aps,
            "aff_v": avs,
        }
        true_grads[tgt] = {}
        for obj in ("balanced", "interface", "affinity"):
            grad_all, inf_all = compute_readout_grads(
                heads, G_cat, gdims_map[tgt], P, mw_shared, nlig_map[tgt], obj, c_aff
            )
            true_grads[tgt][obj] = grad_all[sel_120]  # [120, D_G]
            true_scores[tgt][f"L_{obj}"] = inf_all["L_head"]  # [N]
        print(f"  [READY] {tgt.upper():4s} P={P:2d} D_G={G_cat.shape[1]:5d} c_aff={c_aff:+.2f}", flush=True)

    fold = make_folds(N, k=5, seed=7)

    # =========================================================================
    # PART 0: ZERO-SHOT (N_T = 0) CROSS-PROTEIN BLOCK-LEVEL PREDICTABILITY
    # =========================================================================
    print("\n=== PART 0: Zero-Shot (N_T=0) Leave-One-Protein-Out Block Transfer ===", flush=True)
    part0: dict[str, Any] = {}
    for tgt in t_names:
        others = [q for q in t_names if q != tgt]
        P = P_map[tgt]
        preds_0 = [torch.zeros_like(v) for v in G_blocks[tgt]]
        for f in range(5):
            te = np.where(fold == f)[0]
            tr = np.where(fold != f)[0]
            X_tr = Z_shared[tr]
            xm_tr = X_tr.mean(0, keepdim=True)
            for bi in (2, 3, 4):
                Y_bar = torch.stack([G_blocks[q][bi][tr] - G_blocks[q][bi][tr].mean(0, keepdim=True) for q in others]).mean(0)
                Wp, _bp, _lam, _ = fit_ridge_loocv_auto(X_tr, Y_bar)
                y_bar_other = torch.stack([G_blocks[q][bi][tr].mean(0) for q in others]).mean(0, keepdim=True)
                preds_0[bi][te] = (Z_shared[te] - xm_tr) @ Wp + y_bar_other
            for bi, pmi in ((0, 0), (1, 1)):
                Y_bar = torch.stack([G_pkt_mean[q][pmi][tr] - G_pkt_mean[q][pmi][tr].mean(0, keepdim=True) for q in others]).mean(0)
                Wp, _bp, _lam, _ = fit_ridge_loocv_auto(X_tr, Y_bar)
                y_bar_other = torch.stack([G_pkt_mean[q][pmi][tr].mean(0) for q in others]).mean(0, keepdim=True)
                pred_128 = (Z_shared[te] - xm_tr) @ Wp + y_bar_other
                preds_0[bi][te] = pred_128[:, None, :].expand(-1, P, -1).reshape(len(te), -1)

        r2_raw = {nm: round(r2_tensor(G_blocks[tgt][i], preds_0[i]), 4) for i, nm in enumerate(["zpl", "zlp", "slig", "g1", "g2"])}
        r2_cent = {
            nm: round(r2_tensor(G_blocks[tgt][i] - G_blocks[tgt][i].mean(0, keepdim=True),
                                preds_0[i] - preds_0[i].mean(0, keepdim=True)), 4)
            for i, nm in enumerate(["zpl", "zlp", "slig", "g1", "g2"])
        }
        r2_pm_zpl = round(r2_tensor(
            G_pkt_mean[tgt][0] - G_pkt_mean[tgt][0].mean(0, keepdim=True),
            preds_0[0].reshape(N, P, 128).mean(1) - preds_0[0].reshape(N, P, 128).mean(1).mean(0, keepdim=True),
        ), 4)
        with torch.no_grad():
            L_0, info_0 = heads.eval_heads(
                preds_0[0].reshape(N, P, 128), preds_0[1].reshape(N, P, 128),
                preds_0[2], preds_0[3], preds_0[4],
                mw_shared, nlig_map[tgt], obj_name="balanced", c_aff=c_aff_map[tgt],
            )
        p_bal = L_0.cpu().numpy()
        p_ip = info_0["pkt_ip"].cpu().numpy()
        p_ap = info_0["aff_p"].cpu().numpy()
        p_av = info_0["aff_v"].cpu().numpy()
        part0[tgt] = {
            "r2_raw": r2_raw,
            "r2_centered": r2_cent,
            "r2_pktmean_zpl_centered": r2_pm_zpl,
            "rho_bal": round(spearman_np(p_bal, true_scores[tgt]["L_balanced"]), 4),
            "rho_ipsae": round(spearman_np(p_ip, true_scores[tgt]["ipsae"]), 4),
            "rho_aff_p": round(spearman_np(p_ap, true_scores[tgt]["aff_p"]), 4),
            "rho_aff_v": round(spearman_np(p_av, true_scores[tgt]["aff_v"]), 4),
            "partial_rho_ipsae_after_2D": round(spearman_np(
                residualize_1d(p_ip, X_pc12_np), residualize_1d(true_scores[tgt]["ipsae"], X_pc12_np)
            ), 4),
        }
        print(
            f"  [ZERO-SHOT {tgt.upper()}] R2_cent(slig={r2_cent['slig']:+.3f} g1={r2_cent['g1']:+.3f} g2={r2_cent['g2']:+.3f} "
            f"pm_zpl={r2_pm_zpl:+.3f}) | rho_bal={part0[tgt]['rho_bal']:.3f} ip={part0[tgt]['rho_ipsae']:.3f} "
            f"ap={part0[tgt]['rho_aff_p']:.3f} av={part0[tgt]['rho_aff_v']:.3f} part_ip2D={part0[tgt]['partial_rho_ipsae_after_2D']:+.3f}",
            flush=True,
        )

    # =========================================================================
    # PART 1: ANCHOR-BUDGET SWEEP N_T in {50, 100, 200, 400, 600, 1200}
    # =========================================================================
    N_GRID = [50, 100, 200, 400, 600, 1200]
    METHODS = [
        "TargetOnly",
        "PriorRes_Shared",
        "PriorRes_All5_PktMean",
        "PriorRes_All5_Disjoint",
        "SharedPool_w010",
        "SharedPool_w025",
        "AnisoBayes_All5",
    ]
    print(f"\n=== PART 1: Target Budget Sweep N_T={N_GRID} across 7 proteins ===", flush=True)
    results_per_target: dict[str, dict[str, dict[str, Any]]] = {t: {} for t in t_names}

    run_targets = t_names if args.target == "all" else [args.target.lower()]
    # Precompute fold-level 6-protein priors ONCE per (target, fold) -> super fast!
    for tgt in run_targets:
        t_tgt = time.time()
        others = [q for q in t_names if q != tgt]
        P = P_map[tgt]
        gdims = gdims_map[tgt]
        c_aff = c_aff_map[tgt]
        D_G = int(G_cat_map[tgt].shape[1])

        # Precompute full non-test 6-protein priors (5 folds) for blocks 2,3,4 + pkt-mean 0,1 + AnisoBayes Sigma
        fold_priors: list[dict[str, Any]] = []
        for f in range(5):
            tr = np.where(fold != f)[0]
            # Average the 6 other proteins' centered embeddings per molecule -> mathematically identical to stacking
            # all 6*1200 identical-X rows in OLS/ridge (and 6x faster SVD)!
            # Wait: verify! For identical X across K=6 proteins, sum_q ||X W - Y_q||^2 = K ||X W - Y_bar||^2 + const,
            # so ridge with K*n rows and lam_per_row is exact! Still fit on explicit stacked (K*n) for exact LOO scaling.
            X_tr = Z_shared[tr]
            # Mean across 6 other proteins (de-meaned per protein first)
            Y_bar_blocks = {}
            Wp_blocks = {}
            for bi in (2, 3, 4):
                Y_bar = torch.stack([G_blocks[q][bi][tr] - G_blocks[q][bi][tr].mean(0, keepdim=True) for q in others]).mean(0)
                Y_bar_blocks[bi] = Y_bar
                Wp, _, _, _ = fit_ridge_loocv_auto(X_tr, Y_bar)
                Wp_blocks[bi] = Wp
            for bi, pmi in ((0, 0), (1, 1)):
                Y_bar = torch.stack([G_pkt_mean[q][pmi][tr] - G_pkt_mean[q][pmi][tr].mean(0, keepdim=True) for q in others]).mean(0)
                Y_bar_blocks[bi] = Y_bar
                Wp, _, _, _ = fit_ridge_loocv_auto(X_tr, Y_bar)
                Wp_blocks[bi] = Wp  # [256, 128]
            # Anisotropic empirical-Bayes covariance in 256-D COATI space from all 5 shared/pktmean readout maps
            W_stack = torch.cat([
                Wp_blocks[0] / Wp_blocks[0].norm().clamp_min(1e-6),
                Wp_blocks[1] / Wp_blocks[1].norm().clamp_min(1e-6),
                Wp_blocks[2] / Wp_blocks[2].norm().clamp_min(1e-6),
                Wp_blocks[3] / Wp_blocks[3].norm().clamp_min(1e-6),
                Wp_blocks[4] / Wp_blocks[4].norm().clamp_min(1e-6),
            ], dim=1).double()  # [256, 896]
            Sigma_p = W_stack @ W_stack.T
            ev, Uv = torch.linalg.eigh(Sigma_p)
            Sigma_half = (Uv * ev.clamp_min(0.0).sqrt()[None, :]) @ Uv.T
            fold_priors.append({
                "tr": tr,
                "Wp": Wp_blocks,
                "Y_bar": Y_bar_blocks,
                "Sigma_half": Sigma_half.float(),
            })

        # Deterministic per-fold training order so N_T=50 subset N_T=100 subset ... subset N_T=1200
        fold_perm = []
        for f in range(5):
            tr = fold_priors[f]["tr"]
            p_rng = np.random.default_rng(1000 + 31 * t_names.index(tgt) + f)
            fold_perm.append(p_rng.permutation(tr))

        for nt in N_GRID:
            results_per_target[tgt][str(nt)] = {}
            for mname in METHODS:
                if mname == "PriorRes_All5_Disjoint" and nt >= 1200:
                    continue  # no disjoint training SMILES remain when nt=1200!

                oof_pred = [torch.zeros_like(v) for v in G_blocks[tgt]]
                dZ_oof = {obj: torch.zeros((len(sel_120), 256), dtype=torch.float32) for obj in ("balanced", "interface", "affinity")}
                gammas_log: list[float] = []
                alphas_log: list[float] = []

                for f in range(5):
                    te = np.where(fold == f)[0]
                    tr_all = fold_priors[f]["tr"]
                    tr_sub = fold_perm[f][:nt]
                    X_sub = Z_shared[tr_sub]
                    X_te = Z_shared[te]
                    # Precompute single SVD of X_sub once for all 5 blocks!
                    Xd_sub = X_sub.double()
                    xm_sub = Xd_sub.mean(0, keepdim=True)
                    U_sub, S_sub, Vh_sub = torch.linalg.svd(Xd_sub - xm_sub, full_matrices=False)
                    svd_sub = (xm_sub, U_sub, S_sub, Vh_sub)

                    # Disjoint prior if requested (strictly excludes tr_sub AND te!)
                    if mname == "PriorRes_All5_Disjoint":
                        disj_ix = fold_perm[f][nt:]  # strictly disjoint from BOTH tr_sub and te!
                        X_disj = Z_shared[disj_ix]
                        Wp_use = {}
                        for bi in (2, 3, 4):
                            Y_bar = torch.stack([G_blocks[q][bi][disj_ix] - G_blocks[q][bi][disj_ix].mean(0, keepdim=True) for q in others]).mean(0)
                            Wp_use[bi], _, _, _ = fit_ridge_loocv_auto(X_disj, Y_bar)
                        for bi, pmi in ((0, 0), (1, 1)):
                            Y_bar = torch.stack([G_pkt_mean[q][pmi][disj_ix] - G_pkt_mean[q][pmi][disj_ix].mean(0, keepdim=True) for q in others]).mean(0)
                            Wp_use[bi], _, _, _ = fit_ridge_loocv_auto(X_disj, Y_bar)
                    else:
                        Wp_use = fold_priors[f]["Wp"]

                    Ws_f: list[torch.Tensor] = []
                    for bi in range(5):
                        Y_sub = G_blocks[tgt][bi][tr_sub]
                        if mname == "TargetOnly":
                            Wi, b_i, _, _ = fit_prior_residual_loocv(X_sub, Y_sub, torch.zeros((256, Y_sub.shape[1])), gammas=(0.0,), svd_cache=svd_sub)
                        elif mname == "PriorRes_Shared":
                            if bi in (2, 3, 4):
                                Wi, b_i, g_star, _ = fit_prior_residual_loocv(X_sub, Y_sub, Wp_use[bi], svd_cache=svd_sub)
                                gammas_log.append(g_star)
                            else:
                                Wi, b_i, _, _ = fit_prior_residual_loocv(X_sub, Y_sub, torch.zeros((256, Y_sub.shape[1])), gammas=(0.0,), svd_cache=svd_sub)
                        elif mname in ("PriorRes_All5_PktMean", "PriorRes_All5_Disjoint"):
                            if bi in (2, 3, 4):
                                Wi, b_i, g_star, _ = fit_prior_residual_loocv(X_sub, Y_sub, Wp_use[bi], svd_cache=svd_sub)
                                gammas_log.append(g_star)
                            else:
                                Wp_bc = Wp_use[bi][:, None, :].expand(-1, P, -1).reshape(256, P * 128)
                                Wi, b_i, g_star, _ = fit_prior_residual_loocv(X_sub, Y_sub, Wp_bc, svd_cache=svd_sub)
                                gammas_log.append(g_star)
                        elif mname in ("SharedPool_w010", "SharedPool_w025"):
                            if bi in (2, 3, 4):
                                w_o = 0.10 if mname == "SharedPool_w010" else 0.25
                                ym_t = Y_sub.mean(0, keepdim=True)
                                Y_t_c = Y_sub - ym_t
                                X_pool = torch.cat([X_sub, Z_shared[tr_all]], dim=0)
                                Y_pool = torch.cat([Y_t_c, fold_priors[f]["Y_bar"][bi]], dim=0)
                                w_vec = torch.cat([
                                    torch.ones(len(tr_sub)),
                                    torch.full((len(tr_all),), float(w_o)),
                                ])
                                Wi, _b_pool, _ = fit_weighted_primal_ridge(X_pool, Y_pool, w_vec)
                                b_i = (ym_t - X_sub.mean(0, keepdim=True) @ Wi).reshape(-1)
                            else:
                                Wi, b_i, _, _ = fit_prior_residual_loocv(X_sub, Y_sub, torch.zeros((256, Y_sub.shape[1])), gammas=(0.0,), svd_cache=svd_sub)
                        elif mname == "AnisoBayes_All5":
                            Wi, b_i, a_star = fit_aniso_bayes_loocv(X_sub, Y_sub, fold_priors[f]["Sigma_half"])
                            alphas_log.append(a_star)
                        else:
                            raise ValueError(mname)

                        Ws_f.append(Wi)
                        oof_pred[bi][te] = X_te @ Wi + b_i[None, :]

                    W_cat = torch.cat(Ws_f, dim=1)  # [256, D_G]
                    # Pull back exact readout gradients for test starts in this fold!
                    te_set = set(te.tolist())
                    sel_in_f = [idx_s for idx_s, orig_i in enumerate(sel_120) if orig_i in te_set]
                    if sel_in_f:
                        for obj in ("balanced", "interface", "affinity"):
                            g_f = true_grads[tgt][obj][sel_in_f]  # [m, D_G]
                            dZ_oof[obj][sel_in_f] = g_f @ W_cat.T

                # Evaluate strictly OOF head predictions + 2D-controlled 3D metrics + directional alignment!
                with torch.no_grad():
                    L_p, info_p = heads.eval_heads(
                        oof_pred[0].reshape(N, P, 128), oof_pred[1].reshape(N, P, 128),
                        oof_pred[2], oof_pred[3], oof_pred[4],
                        mw_shared, nlig_map[tgt], obj_name="balanced", c_aff=c_aff,
                    )
                p_bal = L_p.cpu().numpy()
                p_ip = info_p["pkt_ip"].cpu().numpy()
                p_ap = info_p["aff_p"].cpu().numpy()
                p_av = info_p["aff_v"].cpu().numpy()

                al_bal = eval_dz_alignment(dZ_oof["balanced"], sel_120, Z_shared, true_scores[tgt]["L_balanced"], nn_sel)
                al_ip  = eval_dz_alignment(dZ_oof["interface"], sel_120, Z_shared, true_scores[tgt]["L_interface"], nn_sel)
                al_aff = eval_dz_alignment(dZ_oof["affinity"], sel_120, Z_shared, true_scores[tgt]["L_affinity"], nn_sel)

                pae_2d = eval_2d_controlled_pae(
                    heads, G_blocks[tgt][0].reshape(N, P, 128), oof_pred[0].reshape(N, P, 128), X_pc12_np
                )
                part_ip_2d = spearman_np(
                    residualize_1d(p_ip, X_pc12_np), residualize_1d(true_scores[tgt]["ipsae"], X_pc12_np)
                )
                r2_blk = {nm: round(r2_tensor(G_blocks[tgt][i], oof_pred[i]), 4) for i, nm in enumerate(["zpl", "zlp", "slig", "g1", "g2"])}

                results_per_target[tgt][str(nt)][mname] = {
                    "rho_bal": round(spearman_np(p_bal, true_scores[tgt]["L_balanced"]), 4),
                    "rho_ipsae": round(spearman_np(p_ip, true_scores[tgt]["ipsae"]), 4),
                    "rho_aff_p": round(spearman_np(p_ap, true_scores[tgt]["aff_p"]), 4),
                    "rho_aff_v": round(spearman_np(p_av, true_scores[tgt]["aff_v"]), 4),
                    "partial_rho_ipsae_after_2D": round(float(part_ip_2d), 4),
                    "pae_per_res_after_2D": round(float(pae_2d), 4),
                    "dir_sp_bal": round(float(al_bal["dir_spearman"]), 4),
                    "lift_bal": round(float(al_bal["lift_all"]), 4),
                    "dir_sp_ipsae": round(float(al_ip["dir_spearman"]), 4),
                    "lift_ipsae": round(float(al_ip["lift_all"]), 4),
                    "dir_sp_aff": round(float(al_aff["dir_spearman"]), 4),
                    "lift_aff": round(float(al_aff["lift_all"]), 4),
                    "r2": r2_blk,
                    "gamma_mean": round(float(np.mean(gammas_log)), 3) if gammas_log else None,
                    "alpha_mean": round(float(np.mean(alphas_log)), 3) if alphas_log else None,
                }
        print(f"  [DONE] {tgt.upper()} in {time.time() - t_tgt:.1f}s", flush=True)

    # Aggregate summary table across run_targets
    agg: dict[str, dict[str, Any]] = {}
    for nt in N_GRID:
        agg[str(nt)] = {}
        for mname in METHODS:
            if mname == "PriorRes_All5_Disjoint" and nt >= 1200:
                continue
            rows = [results_per_target[t][str(nt)][mname] for t in run_targets]
            agg[str(nt)][mname] = {
                k: round(float(np.mean([r[k] for r in rows])), 4)
                for k in (
                    "rho_bal", "rho_ipsae", "rho_aff_p", "rho_aff_v",
                    "partial_rho_ipsae_after_2D", "pae_per_res_after_2D",
                    "dir_sp_bal", "lift_bal", "dir_sp_ipsae", "lift_ipsae", "dir_sp_aff", "lift_aff",
                )
            }
            agg[str(nt)][mname]["r2"] = {
                bk: round(float(np.mean([r["r2"][bk] for r in rows])), 4)
                for bk in ("zpl", "zlp", "slig", "g1", "g2")
            }

    print(f"\n================ SUMMARY ({args.target}, ZERO TEST-SMILES LEAKAGE) ================", flush=True)
    for nt in N_GRID:
        print(f"\n--- Target Anchors N_T = {nt} ---", flush=True)
        for mname, d in agg[str(nt)].items():
            print(
                f"  {mname:24s} | rho(bal={d['rho_bal']:.3f} ip={d['rho_ipsae']:.3f} ap={d['rho_aff_p']:.3f} av={d['rho_aff_v']:.3f}) "
                f"| partIp2D={d['partial_rho_ipsae_after_2D']:+.3f} pae2D={d['pae_per_res_after_2D']:+.3f} "
                f"| dirSp(bal={d['dir_sp_bal']:.3f} ip={d['dir_sp_ipsae']:.3f} aff={d['dir_sp_aff']:.3f}) "
                f"| R2(zpl={d['r2']['zpl']:+.2f} slig={d['r2']['slig']:+.2f} g1={d['r2']['g1']:+.2f} g2={d['r2']['g2']:+.2f})",
                flush=True,
            )

    suffix = "7p" if args.target == "all" else args.target.lower()
    out_path = PILOT_ROOT / f"results_cross_protein_reuse_{suffix}.json"
    out_obj = {
        "targets": run_targets,
        "N_shared": N,
        "N_grid": N_GRID,
        "part0_zeroshot": {t: part0[t] for t in run_targets},
        "agg": agg,
        "per_target": {t: results_per_target[t] for t in run_targets},
        "elapsed_sec": round(time.time() - t_start, 1),
    }
    out_path.write_text(json.dumps(out_obj, indent=2))
    print(f"\n[SAVED] {out_path} in {time.time() - t_start:.1f}s", flush=True)


if __name__ == "__main__":
    main()

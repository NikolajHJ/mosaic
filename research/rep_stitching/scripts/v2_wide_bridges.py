#!/usr/bin/env python3
"""Converged irp_keyswap closed-form bridge operators for wide-anchor (256..10,000+) & full-dim (~13.6k) stitching.

Strict design invariants (from Oscar's 2026-12-22 guidelines & irp_keyswap docs):
  1. NEVER apply per-sample F.normalize inside bridge inputs or outputs.
  2. Support exact full-dimensional raw features (~13.6k dims) with ZERO PCA truncation via thin-SVD / dual form,
     alongside PCA-225 and PCA-1024 for controlled dimensionality scaling ablations.
  3. Support exact unpaired COATI statistics (mu_coati, Sigma_coati from 50,000 unpaired drug-like molecules)
     as well as optional pooled multi-target folding statistics for Sigma_fold when per-pocket N is small.
  4. Give EVERY operator its own held-out-tuned hyperparameters (LOO / K-fold CV on training anchors only).
  5. Log upstream alignment diagnostics + output participation ratio (effective rank) strictly as telemetry.

Operators implemented:
  - PlainRidge          : Dual-SVD Ridge with exact analytical LOO penalty.
  - wsrc_rule           : Whitened-source Ridge (theory.md §2) with gamma = d/(d+n), exact LOO Ridge.
  - wsrc_tuned          : Whitened-source Ridge with held-out LOO-tuned gamma and alpha.
  - CovMatch_BW_Plain   : PlainRidge + LOO out-of-fold covariance -> Bures-Wasserstein transport to unpaired Sigma_COATI.
  - CovMatch_BW_wsrc    : wsrc_tuned + LOO out-of-fold covariance -> Bures-Wasserstein transport to unpaired Sigma_COATI.
  - CCA_Factor1         : Un-shrunk regularized canonical map (standing_t2i.md variant b, factor=1) with tuned (gamma_x, k)
                          and unpaired Sigma_COATI coloring.
  - CCA_Half            : Diagnostic variant (factor = rho^0.5).
  - Fine_Alone          : Pairwise-difference whitened Ridge on nearest-neighbor anchor pairs (Delta U -> Delta Z).
  - Fine_Blend          : Global CovMatch_BW_wsrc blended with Fine_PairwiseDiff (blend weight tuned on held-out diffs).
  - LIRP_LocalResidual  : Global wsrc/CovMatch + regularized local K-NN inverse relative residual c' E_N (wide_gap_anchors.md §2c).
  - GREL_UnpairedBank   : 50,000 unpaired COATI bank retrieval via forward encoding ridge / R0 + decoded local residual
                          (supports both mean-K GREL and per-scaffold GREL).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np
import torch
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Feature Representation Builder (pca225 / pca1024 / full_raw; NO F.normalize)
# ---------------------------------------------------------------------------

@dataclass
class PocketFeatureTransform:
    dim_mode: str
    mu_zpl: torch.Tensor
    s_zpl: float
    mu_sp: torch.Tensor
    s_sp: float
    mu_sl: torch.Tensor
    s_sl: float
    mu_c: float
    s_c: float
    # Optional block PCA bases (None for full_raw)
    V_zpl: Optional[torch.Tensor] = None
    V_sp: Optional[torch.Tensor] = None
    V_sl: Optional[torch.Tensor] = None
    out_dim: int = 0

    def transform_raw_dict(self, d: dict) -> torch.Tensor:
        """Transform a single trunk dict {'z_pl', 's_pkt', 's_lig', 'c_mean'} -> [1, D] float32."""
        zpl = torch.as_tensor(d["z_pl"], dtype=torch.float32).reshape(1, -1)
        sp = torch.as_tensor(d["s_pkt"], dtype=torch.float32).reshape(1, -1)
        sl = torch.as_tensor(d["s_lig"], dtype=torch.float32).reshape(1, -1)
        cm = torch.tensor([float(d.get("c_mean", 0.0))], dtype=torch.float32)
        return self.transform_blocks(zpl, sp, sl, cm)

    def transform_blocks(
        self,
        Zpl: torch.Tensor,
        Sp: torch.Tensor,
        Sl: torch.Tensor,
        Cm: torch.Tensor,
    ) -> torch.Tensor:
        dev = self.mu_zpl.device
        a = (Zpl.to(dev, torch.float32) - self.mu_zpl) / self.s_zpl
        b = (Sp.to(dev, torch.float32) - self.mu_sp) / self.s_sp
        c = (Sl.to(dev, torch.float32) - self.mu_sl) / self.s_sl
        cm = ((Cm.to(dev, torch.float32).reshape(-1, 1) - self.mu_c) / self.s_c) * 0.25
        if self.V_zpl is not None:
            a = a @ self.V_zpl
            b = b @ self.V_sp
            c = c @ self.V_sl
        return torch.cat([a, b, c, cm], dim=1)

    def to(self, device: torch.device) -> "PocketFeatureTransform":
        return PocketFeatureTransform(
            dim_mode=self.dim_mode,
            mu_zpl=self.mu_zpl.to(device),
            s_zpl=self.s_zpl,
            mu_sp=self.mu_sp.to(device),
            s_sp=self.s_sp,
            mu_sl=self.mu_sl.to(device),
            s_sl=self.s_sl,
            mu_c=self.mu_c,
            s_c=self.s_c,
            V_zpl=None if self.V_zpl is None else self.V_zpl.to(device),
            V_sp=None if self.V_sp is None else self.V_sp.to(device),
            V_sl=None if self.V_sl is None else self.V_sl.to(device),
            out_dim=self.out_dim,
        )


def _block_pca_basis(Xc: torch.Tensor, k: int) -> torch.Tensor:
    """Exact thin-SVD top-k right singular vectors of centered block Xc [N, d] -> [d, k_eff]."""
    n, d = Xc.shape
    k_eff = min(k, n - 1, d)
    if k_eff >= d:
        return torch.eye(d, dtype=torch.float32, device=Xc.device)
    # Use Gram trick when n < d for huge speed & precision
    if n <= d:
        G = (Xc.double() @ Xc.double().T)
        ev, U = torch.linalg.eigh(G)
        order = torch.argsort(ev, descending=True)[:k_eff]
        ev = ev[order].clamp_min(1e-12)
        U = U[:, order]
        V = (Xc.double().T @ U) * ev.rsqrt()[None, :]
        # Re-orthonormalize numerically
        V, _ = torch.linalg.qr(V, mode="reduced")
        return V.float()
    else:
        C = (Xc.double().T @ Xc.double())
        ev, V = torch.linalg.eigh(C)
        order = torch.argsort(ev, descending=True)[:k_eff]
        return V[:, order].float()


def fit_pocket_feature_transform(
    Zpl: torch.Tensor,
    Sp: torch.Tensor,
    Sl: torch.Tensor,
    Cm: torch.Tensor,
    dim_mode: str = "full_raw",
    device: Optional[torch.device] = None,
) -> PocketFeatureTransform:
    """Fit block-equalized feature transform strictly on anchor subset (NO per-sample F.normalize)."""
    dev = device or Zpl.device
    A = Zpl.to(dev, torch.float32)
    B = Sp.to(dev, torch.float32)
    C = Sl.to(dev, torch.float32)
    M = Cm.to(dev, torch.float32).reshape(-1)

    mu_a = A.mean(0, keepdim=True)
    mu_b = B.mean(0, keepdim=True)
    mu_c = C.mean(0, keepdim=True)
    mu_m = float(M.mean().item())

    Ac, Bc, Cc = A - mu_a, B - mu_b, C - mu_c
    # Block-level scalar RMS normalization (preserves ALL per-molecule magnitude & direction!)
    s_a = max(float(Ac.pow(2).sum(1).mean().sqrt().item()), 1e-6)
    s_b = max(float(Bc.pow(2).sum(1).mean().sqrt().item()), 1e-6)
    s_c = max(float(Cc.pow(2).sum(1).mean().sqrt().item()), 1e-6)
    s_m = max(float(M.std().item()), 1e-4)

    V_a = V_b = V_c = None
    if dim_mode == "pca225":
        V_a = _block_pca_basis(Ac / s_a, 128)
        V_b = _block_pca_basis(Bc / s_b, 48)
        V_c = _block_pca_basis(Cc / s_c, 48)
        out_dim = V_a.shape[1] + V_b.shape[1] + V_c.shape[1] + 1
    elif dim_mode == "pca1024":
        V_a = _block_pca_basis(Ac / s_a, 512)
        V_b = _block_pca_basis(Bc / s_b, 256)
        V_c = _block_pca_basis(Cc / s_c, 256)
        out_dim = V_a.shape[1] + V_b.shape[1] + V_c.shape[1] + 1
    elif dim_mode == "full_raw":
        out_dim = A.shape[1] + B.shape[1] + C.shape[1] + 1
    else:
        raise ValueError(f"Unknown dim_mode: {dim_mode}")

    return PocketFeatureTransform(
        dim_mode=dim_mode,
        mu_zpl=mu_a,
        s_zpl=s_a,
        mu_sp=mu_b,
        s_sp=s_b,
        mu_sl=mu_c,
        s_sl=s_c,
        mu_c=mu_m,
        s_c=s_m,
        V_zpl=V_a,
        V_sp=V_b,
        V_sl=V_c,
        out_dim=out_dim,
    )


# ---------------------------------------------------------------------------
# Fast Exact Thin-SVD Representation of Centered Anchors (Works up to D=14k!)
# ---------------------------------------------------------------------------

@dataclass
class AnchorSVD:
    mu_x: torch.Tensor   # [1, d] float64
    U: torch.Tensor      # [n, r] float64 (left singular vectors)
    s: torch.Tensor      # [r]    float64 (singular values)
    V: torch.Tensor      # [d, r] float64 (right singular vectors)
    n: int
    d: int
    lam: torch.Tensor    # [r]    float64 (s^2 / n)
    lam_bar: float       # mean eigenvalue over FULL dimension d: sum(lam) / d


@torch.no_grad()
def compute_anchor_svd(X: torch.Tensor, max_rank: int = 0) -> AnchorSVD:
    """Exact thin SVD of centered X [n, d] in float64, fast for both n << d and n ~ d."""
    Xd = X.double()
    n, d = Xd.shape
    mu_x = Xd.mean(0, keepdim=True)
    Xc = Xd - mu_x
    if n <= d:
        # Gram eigendecomposition: n x n (for n=256..10000, much faster than 10000 x 13569 SVD!)
        G = Xc @ Xc.T
        G = 0.5 * (G + G.T)
        ev, U = torch.linalg.eigh(G)
        order = torch.argsort(ev, descending=True)
        ev = ev[order]
        U = U[:, order]
        tol = max(float(ev[0].item()) * 1e-10, 1e-12)
        r = int((ev > tol).sum().item())
        if max_rank > 0:
            r = min(r, max_rank)
        r = max(1, r)
        ev = ev[:r]
        s = ev.sqrt()
        U = U[:, :r]
        V = (Xc.T @ U) / s[None, :]
    else:
        C = Xc.T @ Xc
        C = 0.5 * (C + C.T)
        ev, V = torch.linalg.eigh(C)
        order = torch.argsort(ev, descending=True)
        ev = ev[order]
        V = V[:, order]
        tol = max(float(ev[0].item()) * 1e-10, 1e-12)
        r = int((ev > tol).sum().item())
        if max_rank > 0:
            r = min(r, max_rank)
        r = max(1, r)
        ev = ev[:r]
        s = ev.sqrt()
        V = V[:, :r]
        U = (Xc @ V) / s[None, :]
    lam = (s * s) / float(n)
    lam_bar = float(lam.sum().item()) / float(d)
    return AnchorSVD(mu_x=mu_x, U=U, s=s, V=V, n=n, d=d, lam=lam, lam_bar=lam_bar)


def participation_ratio(Z: torch.Tensor) -> float:
    """Effective number of directions (PR) of centered rows' covariance (t2i_unshrunk.py exact formula)."""
    Zd = Z.double()
    Zc = Zd - Zd.mean(0, keepdim=True)
    if Zc.shape[0] < 2:
        return 0.0
    if Zc.shape[0] >= Zc.shape[1]:
        C = (Zc.T @ Zc) / (Zc.shape[0] - 1)
    else:
        C = (Zc @ Zc.T) / (Zc.shape[0] - 1)
    ev = torch.linalg.eigvalsh(0.5 * (C + C.T)).clamp_min(0.0)
    denom = float((ev * ev).sum().item())
    if denom <= 1e-20:
        return 0.0
    return float((ev.sum().item() ** 2) / denom)


def _bw_transport_matrix(
    C_src: torch.Tensor,
    C_tgt: torch.Tensor,
    reg_src: float,
    reg_tgt: float = 1e-5,
) -> torch.Tensor:
    """Bures-Wasserstein optimal transport map T_BW: C_src -> C_tgt (symmetric PSD, zero rotation artifact)."""
    d = C_src.shape[0]
    eye = torch.eye(d, dtype=torch.float64, device=C_src.device)
    Cs = 0.5 * (C_src + C_src.T)
    Ct = 0.5 * (C_tgt + C_tgt.T)
    Cs = (1.0 - reg_src) * Cs + reg_src * (Cs.trace() / d) * eye
    Ct = (1.0 - reg_tgt) * Ct + reg_tgt * (Ct.trace() / d) * eye
    es, Vs = torch.linalg.eigh(Cs)
    es = es.clamp_min(1e-9)
    Cs_h = (Vs * es.sqrt()[None, :]) @ Vs.T
    Cs_mh = (Vs * es.rsqrt()[None, :]) @ Vs.T
    M = Cs_h @ Ct @ Cs_h
    M = 0.5 * (M + M.T)
    em, Vm = torch.linalg.eigh(M)
    em = em.clamp_min(1e-9)
    M_h = (Vm * em.sqrt()[None, :]) @ Vm.T
    T_bw = Cs_mh @ M_h @ Cs_mh
    return 0.5 * (T_bw + T_bw.T)


# ---------------------------------------------------------------------------
# Exact LOO Solvers for PlainRidge & wsrc (Whitened-Source Ridge)
# ---------------------------------------------------------------------------

ALPHA_GRID = [10.0 ** (-3.5 + 0.5 * i) for i in range(16)]  # 3e-4 .. 1e+4


@torch.no_grad()
def _solve_wsrc_loo_given_gamma(
    svd: AnchorSVD,
    Yc: torch.Tensor,
    gamma: float,
    alpha_grid: list[float] = ALPHA_GRID,
):
    """Exact analytical LOO Ridge in source-whitened coordinates at shrinkage gamma (gamma=1.0 == PlainRidge!)."""
    n, d = svd.n, svd.d
    # gamma=1.0 -> ell_i = lam_bar (constant) -> PlainRidge exactly!
    ell = ((1.0 - gamma) * svd.lam + gamma * svd.lam_bar).clamp_min(1e-12 * max(svd.lam_bar, 1e-12))
    s_tilde2 = (svd.s * svd.s) / ell
    tr_scale = float(s_tilde2.sum().item()) / float(n)
    UtY = svd.U.T @ Yc  # [r, d_y]
    U2 = svd.U * svd.U  # [n, r]
    # Exact orthogonal leverage residual: 1 - 1/n - sum_k U_ik^2 (== 0 when r = n-1, > 0 when n > d).
    # Computing 1 - h_total directly via (1 - filt) = a / (s_tilde2 + a) avoids both the missing 1/n intercept
    # leverage bug AND catastrophic cancellation as alpha -> 0 when n <= d!
    base_orth = (1.0 - (1.0 / float(n)) - U2.sum(1)).clamp_min(0.0)
    tot_var = float((Yc * Yc).sum().item())

    best = None
    for a_rel in alpha_grid:
        a = a_rel * tr_scale
        filt = s_tilde2 / (s_tilde2 + a)  # [r]
        one_minus_filt = a / (s_tilde2 + a)  # [r]
        Yhat = svd.U @ (filt[:, None] * UtY)
        one_minus_h = (base_orth + (U2 @ one_minus_filt)).clamp_min(1e-10)
        loo_err = (Yc - Yhat) / one_minus_h[:, None]
        mse = float((loo_err * loo_err).sum().item())
        if best is None or mse < best["mse"]:
            best = {
                "mse": mse,
                "loo_r2": 1.0 - mse / max(tot_var, 1e-12),
                "alpha_rel": float(a_rel),
                "gamma": float(gamma),
                "filt": filt,
                "ell": ell,
                "loo_pred_c": Yc - loo_err,
            }
    # Compute primal linear weight W_lin [d, d_y] = V @ diag(s / (s^2 + a*ell)) @ U^T Yc
    # Notice: (s_tilde2 / (s_tilde2 + a)) / s = filt / s!
    coef = (best["filt"] / svd.s)[:, None] * UtY  # [r, d_y]
    W_lin = svd.V @ coef  # [d, d_y]
    best["W_lin"] = W_lin
    return best


@torch.no_grad()
def _tune_wsrc_gamma_and_alpha(
    svd: AnchorSVD,
    Yc: torch.Tensor,
    gamma_grid: list[float],
    alpha_grid: list[float] = ALPHA_GRID,
):
    """Leak-free gamma selection via 20% held-out split (prevents Sigma_X leverage leakage when n <= d), then full refit."""
    n, d = svd.n, svd.d
    dev = Yc.device
    if n >= 3 * d:
        # When n >> d, Sigma_X is tightly estimated so exact analytical LOO across gamma has negligible leakage.
        return min((_solve_wsrc_loo_given_gamma(svd, Yc, gamma=g, alpha_grid=alpha_grid) for g in gamma_grid), key=lambda s: s["mse"])
    rng = np.random.default_rng(20261222)
    perm = rng.permutation(n)
    n_ho = min(max(4, min(500, n // 5)), max(1, n - 4))
    ho_idx = torch.from_numpy(perm[:n_ho]).to(dev)
    fi_idx = torch.from_numpy(perm[n_ho:]).to(dev)
    A_all = svd.U * svd.s[None, :]  # exact r-dim centered coordinates [n, r]
    A_fi = A_all[fi_idx]
    A_ho = A_all[ho_idx]
    A_ho_c = A_ho - A_fi.mean(0, keepdim=True)
    Y_fi_mu = Yc[fi_idx].mean(0, keepdim=True)
    Y_fi_c = Yc[fi_idx] - Y_fi_mu
    Y_ho_c = Yc[ho_idx] - Y_fi_mu
    svd_fi = compute_anchor_svd(A_fi)
    # Use full original ambient dimension d for consistent lam_bar scaling!
    svd_fi = AnchorSVD(
        mu_x=svd_fi.mu_x, U=svd_fi.U, s=svd_fi.s, V=svd_fi.V,
        n=svd_fi.n, d=d, lam=svd_fi.lam, lam_bar=float(svd_fi.lam.sum().item()) / float(d),
    )
    best_g = gamma_grid[0]
    best_ho_mse = float("inf")
    for g in gamma_grid:
        s_g = _solve_wsrc_loo_given_gamma(svd_fi, Y_fi_c, gamma=g, alpha_grid=alpha_grid)
        Yhat_ho = A_ho_c @ s_g["W_lin"]
        ho_mse = float(((Y_ho_c - Yhat_ho) ** 2).sum().item())
        if ho_mse < best_ho_mse:
            best_ho_mse = ho_mse
            best_g = g
    return _solve_wsrc_loo_given_gamma(svd, Yc, gamma=best_g, alpha_grid=alpha_grid)


# ---------------------------------------------------------------------------
# Unified Bridge Wrapper (Supports Direct Predict + Save/Load + CPU Inference)
# ---------------------------------------------------------------------------

class ClosedFormBridge:
    """Callable closed-form bridge T: U [B, d] -> Z [B, 256] (NO F.normalize inside!)."""

    def __init__(self, name: str, predict_fn: Callable[[torch.Tensor], torch.Tensor], meta: dict, state: dict):
        self.name = name
        self._predict_fn = predict_fn
        self.meta = meta
        self.state = state

    @torch.no_grad()
    def __call__(self, Uq: torch.Tensor) -> torch.Tensor:
        return self._predict_fn(Uq)


@torch.no_grad()
def fit_bridge(
    op_name: str,
    U_tr: torch.Tensor,
    Y_tr: torch.Tensor,
    svd: Optional[AnchorSVD] = None,
    mu_coati: Optional[torch.Tensor] = None,
    Sigma_coati: Optional[torch.Tensor] = None,
    Z_bank: Optional[torch.Tensor] = None,
    extra_sigma_fold: Optional[tuple[torch.Tensor, float]] = None,
) -> ClosedFormBridge:
    """Fit any converged irp_keyswap bridge operator on (U_tr, Y_tr) with its own held-out tuning.

    Args:
      op_name     : operator identifier
      U_tr        : [n, d] anchor pocket features (float32/64)
      Y_tr        : [n, 256] anchor COATI embeddings (float32/64)
      svd         : precomputed AnchorSVD(U_tr) to avoid redundant SVDs across operators
      mu_coati    : [256] unpaired COATI mean (50k bank); falls back to Y_tr.mean(0) if None
      Sigma_coati : [256, 256] unpaired COATI covariance (50k bank); falls back to Y_tr cov if None
      Z_bank      : [M, 256] unpaired COATI bank (required for GREL_*)
    """
    dev = U_tr.device
    if svd is None:
        svd = compute_anchor_svd(U_tr)
    n, d = svd.n, svd.d
    Yd = Y_tr.to(dev, torch.float64)
    mu_y = Yd.mean(0, keepdim=True)
    Yc = Yd - mu_y
    d_y = Yd.shape[1]

    # Target covariance: prefer 50k unpaired Sigma_coati when provided!
    if Sigma_coati is not None:
        C_tgt = Sigma_coati.to(dev, torch.float64)
        mu_tgt = mu_coati.to(dev, torch.float64).reshape(1, -1) if mu_coati is not None else mu_y
        tgt_cov_src = "unpaired_50k"
    else:
        C_tgt = (Yc.T @ Yc) / max(n - 1, 1)
        mu_tgt = mu_y
        tgt_cov_src = "anchors_only"
    C_tgt = 0.5 * (C_tgt + C_tgt.T)

    # 1) PlainRidge (gamma = 1.0 -> isotropic penalty)
    if op_name == "PlainRidge":
        sol = _solve_wsrc_loo_given_gamma(svd, Yc, gamma=1.0)
        W = sol["W_lin"].float()
        mx = svd.mu_x.float()
        my = mu_y.float()

        def pred(Uq: torch.Tensor) -> torch.Tensor:
            return my.to(Uq.device) + (Uq.float() - mx.to(Uq.device)) @ W.to(Uq.device)

        return ClosedFormBridge(
            op_name,
            pred,
            {"alpha_rel": sol["alpha_rel"], "loo_r2": round(sol["loo_r2"], 4), "d": d, "n": n},
            {"kind": "linear", "mx": mx.cpu(), "my": my.cpu(), "W": W.cpu()},
        )

    # 2) wsrc_rule (theory.md §2: gamma = d / (d + n))
    if op_name == "wsrc_rule":
        g_rule = float(d) / float(d + n)
        sol = _solve_wsrc_loo_given_gamma(svd, Yc, gamma=g_rule)
        W = sol["W_lin"].float()
        mx = svd.mu_x.float()
        my = mu_y.float()

        def pred(Uq: torch.Tensor) -> torch.Tensor:
            return my.to(Uq.device) + (Uq.float() - mx.to(Uq.device)) @ W.to(Uq.device)

        return ClosedFormBridge(
            op_name,
            pred,
            {
                "gamma": round(g_rule, 4),
                "alpha_rel": sol["alpha_rel"],
                "loo_r2": round(sol["loo_r2"], 4),
                "d": d,
                "n": n,
            },
            {"kind": "linear", "mx": mx.cpu(), "my": my.cpu(), "W": W.cpu()},
        )

    # 3) wsrc_tuned (held-out tuned whitening shrinkage gamma + exact LOO Ridge alpha)
    if op_name == "wsrc_tuned":
        g_rule = float(d) / float(d + n)
        gamma_grid = sorted(set([0.05, 0.15, 0.30, 0.50, 0.70, 0.85, 0.95, 1.0, round(g_rule, 4)]))
        best = _tune_wsrc_gamma_and_alpha(svd, Yc, gamma_grid)
        W = best["W_lin"].float()
        mx = svd.mu_x.float()
        my = mu_y.float()

        def pred(Uq: torch.Tensor) -> torch.Tensor:
            return my.to(Uq.device) + (Uq.float() - mx.to(Uq.device)) @ W.to(Uq.device)

        return ClosedFormBridge(
            op_name,
            pred,
            {
                "gamma": round(best["gamma"], 4),
                "gamma_rule": round(g_rule, 4),
                "alpha_rel": best["alpha_rel"],
                "loo_r2": round(best["loo_r2"], 4),
                "d": d,
                "n": n,
            },
            {"kind": "linear", "mx": mx.cpu(), "my": my.cpu(), "W": W.cpu()},
        )

    # 4) CovMatch_BW_Plain & CovMatch_BW_wsrc (LOO out-of-fold spread restoration with 50k unpaired Sigma_COATI)
    if op_name in ("CovMatch_BW_Plain", "CovMatch_BW_wsrc", "CovMatch_BW_wsrc_full"):
        if op_name == "CovMatch_BW_Plain":
            sol = _solve_wsrc_loo_given_gamma(svd, Yc, gamma=1.0)
            cm_blend = 0.85
        else:
            g_rule = float(d) / float(d + n)
            gamma_grid = sorted(set([0.05, 0.15, 0.30, 0.50, 0.75, 0.90, 1.0, round(g_rule, 4)]))
            sol = _tune_wsrc_gamma_and_alpha(svd, Yc, gamma_grid)
            cm_blend = 1.0 if op_name == "CovMatch_BW_wsrc_full" else 0.85

        # CRITICAL UPGRADE: measure predicted covariance from exact LOO out-of-fold predictions!
        Y_oof = sol["loo_pred_c"]
        Y_oof_c = Y_oof - Y_oof.mean(0, keepdim=True)
        C_oof = (Y_oof_c.T @ Y_oof_c) / max(n - 1, 1)
        reg_src = min(0.35, float(d_y) / float(d_y + n))
        T_bw = _bw_transport_matrix(C_oof, C_tgt, reg_src=reg_src, reg_tgt=1e-4)
        # Fold BW transport directly into ONE clean linear operator W_eff!
        T_eff = (1.0 - cm_blend) * torch.eye(d_y, dtype=torch.float64, device=dev) + cm_blend * T_bw
        W = (sol["W_lin"] @ T_eff).float()
        mx = svd.mu_x.float()
        my = mu_y.float()

        def pred(Uq: torch.Tensor) -> torch.Tensor:
            return my.to(Uq.device) + (Uq.float() - mx.to(Uq.device)) @ W.to(Uq.device)

        return ClosedFormBridge(
            op_name,
            pred,
            {
                "gamma": round(sol["gamma"], 4),
                "alpha_rel": sol["alpha_rel"],
                "loo_r2_base": round(sol["loo_r2"], 4),
                "reg_src": round(reg_src, 4),
                "cm_blend": cm_blend,
                "tgt_cov_src": tgt_cov_src,
            },
            {"kind": "linear", "mx": mx.cpu(), "my": my.cpu(), "W": W.cpu()},
        )

    # 5) CCA_Factor1 & CCA_Half (Un-shrunk regularized CCA, standing_t2i.md variant b/c)
    if op_name in ("CCA_Factor1", "CCA_Half"):
        power = 0.0 if op_name == "CCA_Factor1" else 0.5
        # Target whitener & exact colorer from unpaired 50k Sigma_COATI!
        ey, Vy = torch.linalg.eigh(C_tgt)
        ey = ey.clamp_min(1e-9)
        g_y = 0.005 if tgt_cov_src == "unpaired_50k" else float(d_y) / float(d_y + n)
        ey_s = (1.0 - g_y) * ey + g_y * ey.mean()
        Wy = (Vy * ey_s.rsqrt()[None, :]) @ Vy.T
        Cy = (Vy * ey.sqrt()[None, :]) @ Vy.T  # exact real COATI covariance square root!
        Yw = Yc @ Wy  # [n, d_y]

        # Hold out 20% of training anchors cleanly (deterministic) to tune (gamma_x, k) on top-1 retrieval
        # (exact standing_t2i.md / t2i_unshrunk.py rule; consensus/CCA needs stronger whitening than d/(d+n)!)
        rng = np.random.default_rng(20261222)
        perm = rng.permutation(n)
        n_ho = min(max(4, min(500, n // 5)), max(1, n - 4))
        ho_idx = torch.from_numpy(perm[:n_ho]).to(dev)
        fi_idx = torch.from_numpy(perm[n_ho:]).to(dev)

        # Work in the compact r-dim SVD coordinates A = U * s (exact, zero loss, O(r * d_y)!)
        A_all = svd.U * svd.s[None, :]  # [n, r]
        A_fi = A_all[fi_idx]
        A_ho = A_all[ho_idx]
        A_fi_c = A_fi - A_fi.mean(0, keepdim=True)
        A_ho_c = A_ho - A_fi.mean(0, keepdim=True)
        Y_fi = Yw[fi_idx] - Yw[fi_idx].mean(0, keepdim=True)
        Y_ho_raw = Yc[ho_idx]
        Y_ho_n = F.normalize(Y_ho_raw.float(), dim=1)

        # Eigen-decompose A_fi_c once for fast gamma_x sweep
        svd_fi = compute_anchor_svd(A_fi)
        # Scale-consistent Tikhonov CCA whitener: ell = lam + tau * lam_bar_r >= lam ALWAYS!
        # Guarantees 0 <= lam / ell <= 1 -> 0 <= rho_k <= 1 even when n << d (e.g. N=256, d=20609).
        lam_bar_fi = float(svd_fi.lam.sum().item()) / float(min(len(fi_idx), d))
        g_rule = float(d) / float(d + n)
        gamma_grid = sorted(set([0.05, 0.15, 0.30, 0.50, 0.70, 0.85, 0.92, min(0.95, round(g_rule, 4))]))
        k_grid = [k for k in (32, 64, 96, 128, 160, 192, 224, 256) if k <= min(svd_fi.U.shape[1], d_y)]
        if not k_grid:
            k_grid = [min(svd_fi.U.shape[1], d_y)]

        best = None
        for gx in gamma_grid:
            tau = gx / max(1.0 - gx, 1e-4)
            ell_f = (svd_fi.lam + tau * lam_bar_fi).clamp_min(1e-12 * max(lam_bar_fi, 1e-12))
            s_tf = svd_fi.s / ell_f.sqrt()
            Xw_f = svd_fi.U * s_tf[None, :]  # in svd_fi.V basis: (A_fi_c @ V_f) * ell_f^-1/2
            M = (Xw_f.T @ Y_fi) / float(len(fi_idx))  # [r_f, d_y]
            Uc, rc, Vch = torch.linalg.svd(M, full_matrices=False)
            # Project held-out A_ho_c into canonical coordinates
            Aw_ho = ((A_ho_c @ svd_fi.V) * ell_f.rsqrt()[None, :]) @ Uc  # [n_ho, r_c]
            for k in k_grid:
                if k > len(rc):
                    continue
                scale = (rc[:k].clamp_min(1e-6)) ** power
                Yhat_ho = ((Aw_ho[:, :k] * scale[None, :]) @ Vch[:k, :]) @ Cy
                S_ho = F.normalize(Yhat_ho.float(), dim=1) @ Y_ho_n.T
                top1 = float((S_ho.argmax(1) == torch.arange(len(ho_idx), device=dev)).float().mean().item())
                pr_ho = participation_ratio(Yhat_ho)
                # Break ties in favor of higher held-out top-1, then cleaner spread
                score_val = top1 + 1e-4 * min(pr_ho, 120.0)
                if best is None or score_val > best["score"]:
                    best = {
                        "score": score_val,
                        "held_top1": top1,
                        "held_pr": pr_ho,
                        "gamma_x": gx,
                        "k": k,
                        "top8_rho": [round(float(x), 4) for x in rc[:8]],
                    }

        # Refit final CCA on ALL n anchors at the chosen (gamma_x, k)
        gx_best, k_best = best["gamma_x"], best["k"]
        lam_bar_r = float(svd.lam.sum().item()) / float(min(n, d))
        tau_best = gx_best / max(1.0 - gx_best, 1e-4)
        ell = (svd.lam + tau_best * lam_bar_r).clamp_min(1e-12 * max(lam_bar_r, 1e-12))
        s_t = svd.s / ell.sqrt()
        Xw = svd.U * s_t[None, :]
        M_full = (Xw.T @ Yw) / float(n)
        Uc, rc, Vch = torch.linalg.svd(M_full, full_matrices=False)
        k_eff = min(k_best, len(rc))
        scale = (rc[:k_eff].clamp_min(1e-6)) ** power
        # Exact primal linear map W [d, d_y]:
        # (x - mu_x) @ V @ diag(ell^-1/2) @ Uc[:, :k] @ diag(scale) @ Vch[:k, :] @ Cy
        W_core = (Uc[:, :k_eff] * scale[None, :]) @ Vch[:k_eff, :] @ Cy  # [r, d_y]
        W = (svd.V @ (ell.rsqrt()[:, None] * W_core)).float()
        mx = svd.mu_x.float()
        my = mu_y.float()

        def pred(Uq: torch.Tensor) -> torch.Tensor:
            return my.to(Uq.device) + (Uq.float() - mx.to(Uq.device)) @ W.to(Uq.device)

        return ClosedFormBridge(
            op_name,
            pred,
            {
                "power": power,
                "gamma_x": round(gx_best, 4),
                "k": k_eff,
                "held_top1": round(best["held_top1"], 4),
                "held_pr": round(best["held_pr"], 1),
                "top8_rho": best["top8_rho"],
                "tgt_cov_src": tgt_cov_src,
            },
            {"kind": "linear", "mx": mx.cpu(), "my": my.cpu(), "W": W.cpu()},
        )

    # 6) Fine_Alone, Fine_Alone_BW & Fine_Blend (Pairwise-difference bridge on nearest anchor pairs, wide_gap_anchors.md §1)
    if op_name in ("Fine_Alone", "Fine_Alone_BW", "Fine_Blend"):
        # Global base (CovMatch_BW_wsrc) for Fine_Blend + source whitening coordinates for neighbor mining
        g_rule = float(d) / float(d + n)
        sol_base = _tune_wsrc_gamma_and_alpha(svd, Yc, sorted(set([0.05, 0.15, 0.35, 0.60, 0.85, 1.0, round(g_rule, 4)])))
        gx_nn = sol_base["gamma"]
        ell_nn = ((1.0 - gx_nn) * svd.lam + gx_nn * svd.lam_bar).clamp_min(1e-12 * max(svd.lam_bar, 1e-12))
        # Anchors in whitened r-dim coordinates (exact norm/angles of W_x X_c!)
        Aw = (svd.U * (svd.s / ell_nn.sqrt())[None, :]).float()  # [n, r]
        A_raw = (svd.U * svd.s[None, :]).double()  # [n, r]
        m_nn = min(10, max(3, n - 2))

        # Mine top-m nearest neighbor pairs in whitened U space (self excluded)
        Aw_n = F.normalize(Aw, dim=1)
        pairs_i, pairs_j = [], []
        for i0 in range(0, n, 2048):
            S = Aw_n[i0 : i0 + 2048] @ Aw_n.T
            r_idx = torch.arange(len(S), device=dev)
            S[r_idx, r_idx + i0] = -2.0
            _, nn_j = S.topk(m_nn, dim=1)
            src_i = torch.arange(i0, i0 + len(S), device=dev)[:, None].expand(-1, m_nn)
            pairs_i.append(src_i.reshape(-1))
            pairs_j.append(nn_j.reshape(-1))
        pi = torch.cat(pairs_i)
        pj = torch.cat(pairs_j)

        # Hold out 20% of anchors' pairs to tune alpha_fine and blend weight w_fine cleanly
        rng = np.random.default_rng(20261222)
        ho_mask = torch.zeros(n, dtype=torch.bool, device=dev)
        ho_mask[torch.from_numpy(rng.permutation(n)[: max(32, min(500, n // 5))]).to(dev)] = True
        fit_pair = (~ho_mask[pi]) & (~ho_mask[pj])
        ho_pair = ho_mask[pi]

        # Build exact difference second moments in r-dim SVD basis (O(r^2) even at d=13,569!)
        r = svd.V.shape[1]
        Sxx = torch.zeros((r, r), dtype=torch.float64, device=dev)
        Sxy = torch.zeros((r, d_y), dtype=torch.float64, device=dev)
        fi_pi, fi_pj = pi[fit_pair], pj[fit_pair]
        for s0 in range(0, len(fi_pi), 8192):
            dx = A_raw[fi_pi[s0 : s0 + 8192]] - A_raw[fi_pj[s0 : s0 + 8192]]
            dy = Yc[fi_pi[s0 : s0 + 8192]] - Yc[fi_pj[s0 : s0 + 8192]]
            Sxx += dx.T @ dx
            Sxy += dx.T @ dy
        n_fp = max(len(fi_pi), 1)
        Sxx /= float(n_fp)
        Sxy /= float(n_fp)
        Sxx = 0.5 * (Sxx + Sxx.T)
        # Eigendecompose Sxx ONCE for instant regularization sweep
        ex, Vx = torch.linalg.eigh(Sxx)
        ex = ex.clamp_min(0.0)
        tr_ex = float(ex.sum().item()) / float(r)
        VxTSxy = Vx.T @ Sxy

        ho_pi, ho_pj = pi[ho_pair][:4000], pj[ho_pair][:4000]
        dX_ho = A_raw[ho_pi] - A_raw[ho_pj]
        dY_ho = Yc[ho_pi] - Yc[ho_pj]

        best_fine = None
        for a_rel in (1e-3, 3e-3, 1e-2, 3e-2, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0):
            a = a_rel * max(tr_ex, 1e-12)
            W_r = Vx @ (VxTSxy / (ex + a)[:, None])
            pred_ho = dX_ho @ W_r
            mse = float(((pred_ho - dY_ho) ** 2).mean().item())
            if best_fine is None or mse < best_fine["mse"]:
                best_fine = {"mse": mse, "alpha_rel": a_rel, "W_r": W_r}

        # Refit W_fine on ALL pairs at tuned alpha_rel
        Sxx_all = torch.zeros((r, r), dtype=torch.float64, device=dev)
        Sxy_all = torch.zeros((r, d_y), dtype=torch.float64, device=dev)
        for s0 in range(0, len(pi), 8192):
            dx = A_raw[pi[s0 : s0 + 8192]] - A_raw[pj[s0 : s0 + 8192]]
            dy = Yc[pi[s0 : s0 + 8192]] - Yc[pj[s0 : s0 + 8192]]
            Sxx_all += dx.T @ dx
            Sxy_all += dx.T @ dy
        Sxx_all /= float(max(len(pi), 1))
        Sxy_all /= float(max(len(pi), 1))
        Sxx_all = 0.5 * (Sxx_all + Sxx_all.T)
        ex_a, Vx_a = torch.linalg.eigh(Sxx_all)
        ex_a = ex_a.clamp_min(0.0)
        a_final = best_fine["alpha_rel"] * max(float(ex_a.sum().item()) / float(r), 1e-12)
        W_fine_r = Vx_a @ ((Vx_a.T @ Sxy_all) / (ex_a + a_final)[:, None])
        W_fine_primal = svd.V @ W_fine_r  # [d, d_y]

        if op_name == "Fine_Alone":
            W_tot = W_fine_primal
            w_blend = 1.0
        elif op_name == "Fine_Alone_BW":
            # Out-of-fold Bures-Wasserstein spread matching of Fine_Alone onto 50k unpaired Sigma_COATI!
            Y_ho_f = A_raw[ho_mask] @ best_fine["W_r"]
            Y_ho_fc = Y_ho_f - Y_ho_f.mean(0, keepdim=True)
            C_hat = (Y_ho_fc.T @ Y_ho_fc) / max(len(Y_ho_fc) - 1, 1)
            reg_src = min(0.35, float(d_y) / float(d_y + len(Y_ho_fc)))
            T_bw = _bw_transport_matrix(C_hat, C_tgt, reg_src=reg_src, reg_tgt=1e-4)
            T_eff = 0.15 * torch.eye(d_y, dtype=torch.float64, device=dev) + 0.85 * T_bw
            W_tot = W_fine_primal @ T_eff
            w_blend = 1.0
        else:
            # Tune blend between global wsrc and W_fine on held-out local diffs, then OOF BW match!
            W_glob_r = svd.V.T @ sol_base["W_lin"]  # [r, d_y]
            pred_g = dX_ho @ W_glob_r
            pred_f = dX_ho @ best_fine["W_r"]
            best_w = min(
                (
                    (float((((1.0 - w) * pred_g + w * pred_f - dY_ho) ** 2).mean().item()), w)
                    for w in (0.0, 0.15, 0.30, 0.50, 0.70, 0.85, 1.0)
                ),
                key=lambda t: t[0],
            )[1]
            w_blend = float(best_w)
            W_comb = (1.0 - w_blend) * sol_base["W_lin"] + w_blend * W_fine_primal
            Y_ho_c = A_raw[ho_mask] @ ((1.0 - w_blend) * W_glob_r + w_blend * best_fine["W_r"])
            Y_ho_c = Y_ho_c - Y_ho_c.mean(0, keepdim=True)
            C_hat = (Y_ho_c.T @ Y_ho_c) / max(len(Y_ho_c) - 1, 1)
            reg_src = min(0.35, float(d_y) / float(d_y + len(Y_ho_c)))
            T_bw = _bw_transport_matrix(C_hat, C_tgt, reg_src=reg_src, reg_tgt=1e-4)
            T_eff = 0.15 * torch.eye(d_y, dtype=torch.float64, device=dev) + 0.85 * T_bw
            W_tot = W_comb @ T_eff

        W = W_tot.float()
        mx = svd.mu_x.float()
        my = mu_y.float()

        def pred(Uq: torch.Tensor) -> torch.Tensor:
            return my.to(Uq.device) + (Uq.float() - mx.to(Uq.device)) @ W.to(Uq.device)

        return ClosedFormBridge(
            op_name,
            pred,
            {
                "m_nn": m_nn,
                "alpha_fine": best_fine["alpha_rel"],
                "w_fine": w_blend,
                "n_pairs": int(len(pi)),
                "tgt_cov_src": tgt_cov_src,
            },
            {"kind": "linear", "mx": mx.cpu(), "my": my.cpu(), "W": W.cpu()},
        )

    # 7) LIRP_LocalResidual (Global wsrc/CovMatch + local K-NN inverse relative residual c' E_N)
    if op_name in ("LIRP_LocalResidual", "LIRP_CovMatch"):
        g_rule = float(d) / float(d + n)
        sol_base = _tune_wsrc_gamma_and_alpha(svd, Yc, sorted(set([0.05, 0.15, 0.35, 0.60, 0.85, 1.0, round(g_rule, 4)])))
        gx = sol_base["gamma"]
        ell = ((1.0 - gx) * svd.lam + gx * svd.lam_bar).clamp_min(1e-12 * max(svd.lam_bar, 1e-12))

        # Global map (optionally with BW covariance matching)
        if op_name == "LIRP_CovMatch":
            Y_oof = sol_base["loo_pred_c"]
            C_oof = ((Y_oof - Y_oof.mean(0)).T @ (Y_oof - Y_oof.mean(0))) / max(n - 1, 1)
            T_bw = _bw_transport_matrix(C_oof, C_tgt, reg_src=min(0.35, float(d_y) / float(d_y + n)), reg_tgt=1e-4)
            T_eff = 0.15 * torch.eye(d_y, dtype=torch.float64, device=dev) + 0.85 * T_bw
            W_glob = (sol_base["W_lin"] @ T_eff).float()
            E_all = (Yc - sol_base["loo_pred_c"] @ T_eff).float()
        else:
            W_glob = sol_base["W_lin"].float()
            E_all = (Yc - sol_base["loo_pred_c"]).float()

        # Whitened anchor coordinates in compact r-dim basis (exact inner products of W_x X_c!)
        # For any query Uq: a_q = ((Uq - mu_x) @ V) * ell^-1/2  -> [B, r]
        # Notice: A_anc @ a_q^T == (X_c W_x) @ (W_x (Uq - mu_x))^T EXACTLY (orthogonal tail vanishes on A_anc!)
        A_anc = (svd.U * (svd.s / ell.sqrt())[None, :]).float()  # [n, r]
        A_anc_n = F.normalize(A_anc, dim=1)
        P_proj = (svd.V * ell.rsqrt()[None, :]).float()  # [d, r]

        # Tune (K, lam, mu) on 20% held-out anchors (strictly self-excluded!)
        rng = np.random.default_rng(20261222)
        n_ho = max(32, min(400, n // 5))
        ho_idx = torch.from_numpy(rng.permutation(n)[:n_ho]).to(dev)
        A_ho = A_anc[ho_idx]
        A_ho_n = A_anc_n[ho_idx]
        E_ho_true = E_all[ho_idx]

        k_cands = [k for k in (16, 32, 64, 128, 256) if k < n - 2]
        if not k_cands:
            k_cands = [max(4, n - 2)]
        k_max = max(k_cands)

        S_ho = A_ho_n @ A_anc_n.T
        S_ho[torch.arange(n_ho, device=dev), ho_idx] = -2.0
        _, nn_idx = S_ho.topk(k_max, dim=1)

        best_lirp = {"mse": float((E_ho_true ** 2).mean().item()), "K": k_cands[0], "lam": 1.0, "mu": 0.0}
        for K in k_cands:
            jK = nn_idx[:, :K]  # [n_ho, K]
            AN = A_anc[jK]  # [n_ho, K, r]
            G = torch.bmm(AN, AN.transpose(1, 2))  # [n_ho, K, K]
            tr = G.diagonal(dim1=1, dim2=2).mean(1).clamp_min(1e-8)
            rhs = torch.bmm(AN, A_ho.unsqueeze(-1))  # [n_ho, K, 1]
            EN = E_all[jK]  # [n_ho, K, d_y]
            eyeK = torch.eye(K, device=dev, dtype=torch.float32).unsqueeze(0)
            for lam in (0.03, 0.1, 0.3, 1.0, 3.0, 10.0):
                G_reg = G + (lam * tr)[:, None, None] * eyeK
                c = torch.linalg.solve(G_reg, rhs).squeeze(-1)  # [n_ho, K]
                r_hat = torch.einsum("qk,qkd->qd", c, EN)
                for mu in (0.0, 0.25, 0.5, 0.75, 1.0):
                    mse = float(((E_ho_true - mu * r_hat) ** 2).mean().item())
                    if mse < best_lirp["mse"]:
                        best_lirp = {"mse": mse, "K": K, "lam": lam, "mu": mu}

        K_b, lam_b, mu_b = int(best_lirp["K"]), float(best_lirp["lam"]), float(best_lirp["mu"])
        mx = svd.mu_x.float()
        my = mu_y.float()

        def pred(Uq: torch.Tensor) -> torch.Tensor:
            qdev = Uq.device
            Uc = Uq.float() - mx.to(qdev)
            base_out = my.to(qdev) + Uc @ W_glob.to(qdev)
            if mu_b <= 0.0:
                return base_out
            a_q = Uc @ P_proj.to(qdev)  # [B, r]
            a_qn = F.normalize(a_q, dim=1)
            An = A_anc_n.to(qdev)
            A = A_anc.to(qdev)
            E = E_all.to(qdev)
            S = a_qn @ An.T
            # Exclude exact self matches (cos >= 1 - 1e-6)
            S[S >= 1.0 - 1e-6] = -2.0
            _, jK = S.topk(K_b, dim=1)
            AN = A[jK]  # [B, K, r]
            G = torch.bmm(AN, AN.transpose(1, 2))
            tr = G.diagonal(dim1=1, dim2=2).mean(1).clamp_min(1e-8)
            rhs = torch.bmm(AN, a_q.unsqueeze(-1))
            eyeK = torch.eye(K_b, device=qdev, dtype=torch.float32).unsqueeze(0)
            c = torch.linalg.solve(G + (lam_b * tr)[:, None, None] * eyeK, rhs).squeeze(-1)
            res = torch.einsum("qk,qkd->qd", c, E[jK])
            return base_out + mu_b * res

        return ClosedFormBridge(
            op_name,
            pred,
            {
                "gamma": round(gx, 4),
                "K": K_b,
                "lam": lam_b,
                "mu": mu_b,
                "loo_r2_base": round(sol_base["loo_r2"], 4),
                "ho_mse_gain": round(float((E_ho_true ** 2).mean().item()) - best_lirp["mse"], 5),
            },
            {
                "kind": "lirp",
                "mx": mx.cpu(),
                "my": my.cpu(),
                "W_glob": W_glob.cpu(),
                "P_proj": P_proj.cpu(),
                "A_anc": A_anc.cpu(),
                "E_all": E_all.cpu(),
                "K": K_b,
                "lam": lam_b,
                "mu": mu_b,
            },
        )

    # 8) GREL_UnpairedBank (50,000 unpaired COATI gallery + forward encoding ridge + decoded local residual)
    if op_name in ("GREL_Mean", "GREL_PerScaffold"):
        assert Z_bank is not None and len(Z_bank) > 0, "GREL requires Z_bank (50k unpaired COATI bank)"
        # A) Decoding bridge T_dec: U -> Z (CovMatch_BW_wsrc for spread-matched local residual!)
        dec_bridge = fit_bridge("CovMatch_BW_wsrc", U_tr, Y_tr, svd=svd, mu_coati=mu_coati, Sigma_coati=Sigma_coati)
        # B) Forward encoding Ridge F: Z -> A_w (256 -> r whitened pocket coords, exact LOO!)
        g_x = dec_bridge.meta["gamma"]
        ell = ((1.0 - g_x) * svd.lam + g_x * svd.lam_bar).clamp_min(1e-12 * max(svd.lam_bar, 1e-12))
        Aw_tr = svd.U * (svd.s / ell.sqrt())[None, :]  # [n, r]
        svd_y = compute_anchor_svd(Yd)
        sol_fwd = _solve_wsrc_loo_given_gamma(svd_y, Aw_tr, gamma=float(d_y) / float(d_y + n))
        W_fwd = sol_fwd["W_lin"].float()  # [256, r]
        P_proj = (svd.V * ell.rsqrt()[None, :]).float()  # [d, r]

        # Precompute predicted whitened pocket states for ALL 50,000 unpaired COATI molecules ONCE!
        Zb = Z_bank.to(dev, torch.float32)
        my_f = mu_y.float()
        mx_f = svd.mu_x.float()
        # Predict in chunks to keep memory tiny
        U_bank_hat_chunks = []
        for i0 in range(0, len(Zb), 8192):
            U_bank_hat_chunks.append((Zb[i0 : i0 + 8192] - my_f) @ W_fwd)
        Aw_bank = torch.cat(U_bank_hat_chunks, dim=0)  # [M, r]
        Aw_bank_n = F.normalize(Aw_bank, dim=1)

        # Tune (K_grel, eta_res) on held-out anchors (strictly self-excluded from bank!)
        rng = np.random.default_rng(20261222)
        n_ho = max(32, min(300, n // 5))
        ho_idx = torch.from_numpy(rng.permutation(n)[:n_ho]).to(dev)
        Aw_ho = Aw_tr[ho_idx].float()
        Aw_ho_n = F.normalize(Aw_ho, dim=1)
        Y_ho = Yd[ho_idx].float()
        W_dec_r = (svd.V.T @ dec_bridge.state["W"].to(dev, torch.float64)).float()  # [r, 256]
        # Note: (x - mu_x) @ W_dec == a_w @ (diag(ell^1/2) @ W_dec_r)
        W_dec_from_aw = (ell.sqrt().float()[:, None] * W_dec_r)  # [r, 256]

        # Exclude exact anchor matches from Z_bank during tuning
        S_ho = Aw_ho_n @ Aw_bank_n.T  # [n_ho, M]
        Y_ho_n = F.normalize(Y_ho - my_f, dim=1)
        Zb_n = F.normalize(Zb - my_f, dim=1)
        self_mask = (Y_ho_n @ Zb_n.T) >= (1.0 - 1e-4)
        S_ho[self_mask] = -2.0
        _, top_ho = S_ho.topk(16, dim=1)

        best_grel = None
        for K_g in (1, 4, 8, 16):
            Z_bar = Zb[top_ho[:, :K_g]].mean(dim=1)
            Aw_bar = Aw_bank[top_ho[:, :K_g]].mean(dim=1)
            res_z = (Aw_ho - Aw_bar) @ W_dec_from_aw
            for eta in (0.0, 0.25, 0.5, 0.75, 1.0):
                Z_hat = Z_bar + eta * res_z
                mse = float(((Z_hat - Y_ho) ** 2).mean().item())
                if best_grel is None or mse < best_grel["mse"]:
                    best_grel = {"mse": mse, "K": K_g, "eta": eta}

        K_best = 1 if op_name == "GREL_PerScaffold" else int(best_grel["K"])
        eta_best = float(best_grel["eta"])

        def pred(Uq: torch.Tensor, top_k_override: Optional[int] = None) -> torch.Tensor:
            qdev = Uq.device
            Uc = Uq.float() - mx_f.to(qdev)
            a_q = Uc @ P_proj.to(qdev)  # [B, r]
            a_qn = F.normalize(a_q, dim=1)
            Ab_n = Aw_bank_n.to(qdev)
            Ab = Aw_bank.to(qdev)
            Z_b = Zb.to(qdev)
            W_d = W_dec_from_aw.to(qdev)
            K_use = top_k_override if top_k_override is not None else K_best
            S = a_qn @ Ab_n.T
            _, topj = S.topk(K_use, dim=1)  # [B, K]
            if op_name == "GREL_PerScaffold" and top_k_override is not None and top_k_override > 1:
                # Return [B * K, 256]: each individual retrieved bank molecule moved by its local residual!
                Zj = Z_b[topj]  # [B, K, 256]
                Aj = Ab[topj]   # [B, K, r]
                dA = a_q[:, None, :] - Aj
                return (Zj + eta_best * (dA @ W_d)).reshape(-1, d_y)
            Z_bar = Z_b[topj].mean(dim=1)
            Aw_bar = Ab[topj].mean(dim=1)
            return Z_bar + eta_best * ((a_q - Aw_bar) @ W_d)

        return ClosedFormBridge(
            op_name,
            pred,
            {
                "K_tuned": best_grel["K"],
                "K_used": K_best,
                "eta_res": eta_best,
                "fwd_loo_r2": round(sol_fwd["loo_r2"], 4),
                "dec_loo_r2": dec_bridge.meta["loo_r2_base"],
                "bank_size": int(len(Zb)),
            },
            {
                "kind": "grel",
                "op_name": op_name,
                "mx": mx_f.cpu(),
                "my": my_f.cpu(),
                "P_proj": P_proj.cpu(),
                "W_fwd": W_fwd.cpu(),
                "W_dec_from_aw": W_dec_from_aw.cpu(),
                "Aw_bank": Aw_bank.half().cpu(),
                "Z_bank": Zb.half().cpu(),
                "K": K_best,
                "eta": eta_best,
            },
        )

    raise ValueError(f"Unknown bridge operator: {op_name}")


@torch.no_grad()
def evaluate_bridge_diagnostics(
    bridge: ClosedFormBridge,
    U_val: torch.Tensor,
    Z_val: torch.Tensor,
    mu_coati: torch.Tensor,
) -> dict:
    """Upstream alignment + spread telemetry strictly as DIAGNOSTICS (NEVER used as a drop gate!)."""
    dev = U_val.device
    Z_hat = bridge(U_val).float()
    Zv = Z_val.to(dev, torch.float32)
    mu = mu_coati.to(dev, torch.float32).reshape(1, -1)

    # FVE & R@1 / R@5
    mse = float(((Z_hat - Zv) ** 2).mean().item())
    var = float(((Zv - Zv.mean(0, keepdim=True)) ** 2).mean().item())
    fve = 1.0 - mse / max(var, 1e-12)
    S = F.normalize(Z_hat - mu, dim=1) @ F.normalize(Zv - mu, dim=1).T
    ar = torch.arange(len(Zv), device=dev)
    r1 = float((S.argmax(1) == ar).float().mean().item())
    r5 = float((S.topk(min(5, len(Zv)), dim=1).indices == ar[:, None]).any(1).float().mean().item())

    # Spread & length diagnostics (standing_t2i.md key observables!)
    pr_hat = participation_ratio(Z_hat)
    pr_real = participation_ratio(Zv)
    norm_hat = float((Z_hat - mu).norm(dim=1).mean().item())
    norm_real = float((Zv - mu).norm(dim=1).mean().item())
    rel_norm = norm_hat / max(norm_real, 1e-8)

    # Local-delta directional cosine AND relative L2 error on nearest U-neighbors!
    D = torch.cdist(U_val.float(), U_val.float(), p=2.0)
    D.fill_diagonal_(1e9)
    nn_j = D.topk(min(5, len(Zv) - 1), dim=1, largest=False).indices
    dZ_pred = (Z_hat[:, None, :] - Z_hat[nn_j]).reshape(-1, Zv.shape[1])
    dZ_true = (Zv[:, None, :] - Zv[nn_j]).reshape(-1, Zv.shape[1])
    ld_cos = float(F.cosine_similarity(dZ_pred, dZ_true, dim=1).mean().item())
    ld_rel_l2 = float(((dZ_pred - dZ_true).norm(dim=1) / dZ_true.norm(dim=1).clamp_min(1e-6)).mean().item())
    ld_norm_ratio = float((dZ_pred.norm(dim=1).mean() / dZ_true.norm(dim=1).mean().clamp_min(1e-6)).item())

    return {
        "val_fve": round(fve, 4),
        "val_r1": round(r1, 4),
        "val_r5": round(r5, 4),
        "val_pr": round(pr_hat, 1),
        "real_pr": round(pr_real, 1),
        "rel_norm": round(rel_norm, 3),
        "ld_cos": round(ld_cos, 4),
        "ld_rel_l2": round(ld_rel_l2, 3),
        "ld_norm_ratio": round(ld_norm_ratio, 3),
    }


def rebuild_bridge_from_state(state: dict, device: torch.device = torch.device("cpu")) -> ClosedFormBridge:
    """Reconstruct a fast callable ClosedFormBridge on CPU or GPU from saved bridge state."""
    kind = state["kind"]
    if kind == "linear":
        mx = state["mx"].to(device)
        my = state["my"].to(device)
        W = state["W"].to(device)

        def pred(Uq: torch.Tensor) -> torch.Tensor:
            return my + (Uq.to(device, torch.float32) - mx) @ W

        return ClosedFormBridge("linear", pred, {}, state)

    if kind == "lirp":
        mx = state["mx"].to(device)
        my = state["my"].to(device)
        W_glob = state["W_glob"].to(device)
        P_proj = state["P_proj"].to(device)
        A_anc = state["A_anc"].to(device)
        A_anc_n = F.normalize(A_anc, dim=1)
        E_all = state["E_all"].to(device)
        K_b, lam_b, mu_b = int(state["K"]), float(state["lam"]), float(state["mu"])

        def pred(Uq: torch.Tensor) -> torch.Tensor:
            Uc = Uq.to(device, torch.float32) - mx
            base_out = my + Uc @ W_glob
            if mu_b <= 0.0:
                return base_out
            a_q = Uc @ P_proj
            a_qn = F.normalize(a_q, dim=1)
            S = a_qn @ A_anc_n.T
            S[S >= 1.0 - 1e-6] = -2.0
            _, jK = S.topk(K_b, dim=1)
            AN = A_anc[jK]
            G = torch.bmm(AN, AN.transpose(1, 2))
            tr = G.diagonal(dim1=1, dim2=2).mean(1).clamp_min(1e-8)
            rhs = torch.bmm(AN, a_q.unsqueeze(-1))
            eyeK = torch.eye(K_b, device=device, dtype=torch.float32).unsqueeze(0)
            c = torch.linalg.solve(G + (lam_b * tr)[:, None, None] * eyeK, rhs).squeeze(-1)
            res = torch.einsum("qk,qkd->qd", c, E_all[jK])
            return base_out + mu_b * res

        return ClosedFormBridge("lirp", pred, {}, state)

    if kind == "grel":
        op_name = state["op_name"]
        mx = state["mx"].to(device)
        P_proj = state["P_proj"].to(device)
        W_dec = state["W_dec_from_aw"].to(device)
        Ab = state["Aw_bank"].to(device, torch.float32)
        Ab_n = F.normalize(Ab, dim=1)
        Zb = state["Z_bank"].to(device, torch.float32)
        K_b, eta_b = int(state["K"]), float(state["eta"])
        d_y = Zb.shape[1]

        def pred(Uq: torch.Tensor, top_k_override: Optional[int] = None) -> torch.Tensor:
            Uc = Uq.to(device, torch.float32) - mx
            a_q = Uc @ P_proj
            a_qn = F.normalize(a_q, dim=1)
            K_use = top_k_override if top_k_override is not None else K_b
            S = a_qn @ Ab_n.T
            _, topj = S.topk(K_use, dim=1)
            if op_name == "GREL_PerScaffold" and top_k_override is not None and top_k_override > 1:
                Zj = Zb[topj]
                Aj = Ab[topj]
                return (Zj + eta_b * ((a_q[:, None, :] - Aj) @ W_dec)).reshape(-1, d_y)
            return Zb[topj].mean(dim=1) + eta_b * ((a_q - Ab[topj].mean(dim=1)) @ W_dec)

        return ClosedFormBridge(op_name, pred, {}, state)

    raise ValueError(f"Unknown saved bridge kind: {kind}")

#!/usr/bin/env python3
"""Bug-fixed Zero-PCA Stitching Bridges for Gradient Stitching (Hop 1 & Hop 2).

Implements two clean, zero-manual-PCA-truncation stitching bridges without mutating
Claude's shared `v2_stitch_v3.py`:

1. `FixedMultiRidgeCCA`:
   Fixes all P0 bugs uncovered in the 2026-12-29 audit of `v2_stitch_v3.MultiRidgeCCA`:
   - Effective-rank ridge scaling `tr = (e^2).sum() / e.sum()` (100% invariant to
     appending small/noise PCs; fixes the 2x-5.85x ridge weakening when cap grows).
   - Smaller-side thin SVD (`min(rx, ry)`) so high-D targets (`ky > 256`) stay fast.
   - `weight_mode="raw_mse"` option weighting residuals by `sqrt(y_space.var)` so
     high-D targets without a 50k unpaired bank (`G_conf`, 4,992-D) never blow up
     on tail noise PCs when PCA truncation is removed (`cap = N - 1`).
   - Stores exact 5-fold OOF predictions `self.Y_oof` (deleting the fake FiveFoldCVRidge
     monitor that misreported `OOF rho` on `SplitMRCCA`).

2. `Links102LinearBridge`:
   Wraps the stitching agent's Gen 4 `links102.py` (`Space` with dual Gram float64,
   `told` cross-space LOO feature loudness, effective-DOF `keeping`, exact out-of-span
   `Space.places`, 5-fold OOF isotonic canonical strengths, convex Ratio InfoNCE) and
   extracts its exact closed-form zero-PCA linear map (`Use.expected @ Use.reading`)
   plus exact 5-fold OOF predictions (`Y_oof`) in raw units.

3. Covariance-safe Hop 1 adjoint helper (`raw_cotangent_to_space_cotangent`) for wiring
   full-rank `MultiRidgeCCA` / `Links102` cleanly into `bpL21`, `bpML3`, and `raw2h`.
"""
from __future__ import annotations

import math
import time
from typing import Optional, Sequence

import numpy as np
import torch

from v2_stitch_v3 import (
    DTYPE64,
    FOLDS,
    INF,
    GenerativeSpace,
    _exact_svd,
    _knee,
    _pool_decreasing,
)


def _eff_rank_scale(e: torch.Tensor) -> float:
    """Dimension-invariant eigenvalue scale (sum e^2 / sum e).

    Appending arbitrary numbers of near-zero noise PCs leaves this scale unchanged,
    fixing the linear-in-k ridge weakening of `e.sum() / k`.
    """
    s1 = float(e.sum().item())
    if s1 <= 1e-30:
        return 1.0
    s2 = float((e * e).sum().item())
    return max(s2 / s1, 1e-30)


@torch.no_grad()
def raw_cotangent_to_space_cotangent(g_v: torch.Tensor, x_space: GenerativeSpace) -> torch.Tensor:
    """Exact cotangent transform g_v (raw Boltz-2 activation units) -> g_a (whitened X_space coords).

    Because v = (a @ diag(sqrt(var)) @ V^T + mean) * S, dv/da = diag(sqrt(var)) @ V^T @ S,
    so g_a = (g_v * S) @ (V * sqrt(var)). NEVER divides by small eigenvalues or view scales!
    """
    scales = torch.cat([
        torch.full((int(d_i),), float(sc_i), dtype=DTYPE64)
        for d_i, sc_i in zip(x_space.view_dims, x_space.size)
    ], dim=0).to(g_v.device)
    V_s = x_space.V.double().to(g_v.device) * x_space.var.double().to(g_v.device).sqrt()[None, :]
    g_in = g_v.double()
    if g_in.ndim == 1:
        return ((g_in * scales) @ V_s).reshape(1, -1)
    return (g_in * scales[None, :]) @ V_s


class FixedMultiRidgeCCA:
    """Bug-fixed MultiRidgeCCA supporting full-rank (zero manual PCA truncation) on Hop 1 & Hop 2."""

    MIX_CX = (0.1, 1.0, 10.0, 100.0)
    MIX_CY = (0.1, 1.0, 10.0, 100.0)

    @torch.no_grad()
    def __init__(
        self,
        x_space: GenerativeSpace,
        y_space: GenerativeSpace,
        A_tr: torch.Tensor,
        B_tr: torch.Tensor,
        y_damping: str = "sample",
        allow_read_search: bool = True,
        seed: int = 3,
        l1_reg: float = 1e-4,
        cx_grid: Optional[Sequence[float]] = None,
        cy_grid: Optional[Sequence[float]] = None,
        weight_mode: str = "cond_nll",
        simplex_weights: bool = True,
        use_tx_knee: bool = True,
        adaptive_rcap: bool = True,
    ):
        dev = A_tr.device
        self.x_space = x_space
        self.y_space = y_space
        self.y_damping = str(y_damping)
        self.weight_mode = str(weight_mode)
        self.simplex_weights = bool(simplex_weights)

        A = A_tr.to(dev, DTYPE64)
        B = B_tr.to(dev, DTYPE64)
        n, kx = A.shape
        ky = B.shape[1]
        self.n_fit = int(n)
        self.r_cap = min(0.995, math.sqrt(max(1.0 - 1.0 / float(max(n, 2)), 0.0))) if adaptive_rcap else 0.98

        gen = torch.Generator().manual_seed(seed)
        perm = torch.randperm(n, generator=gen)
        probe = [perm[f::FOLDS].to(dev) for f in range(FOLDS)]
        keep_f = [torch.cat([probe[g] for g in range(FOLDS) if g != f]) for f in range(FOLDS)]
        self.mu_a = A.mean(0)
        self.mu_b = B.mean(0)

        def _covs(Ai: torch.Tensor, Bi: torch.Tensor):
            Ac = Ai - Ai.mean(0, keepdim=True)
            Bc = Bi - Bi.mean(0, keepdim=True)
            denom = float(max(len(Ai) - 1, 1))
            return (Ac.T @ Ac) / denom, (Bc.T @ Bc) / denom, (Ac.T @ Bc) / denom

        C_tr = [_covs(A[idx], B[idx]) for idx in keep_f] + [_covs(A, B)]
        C_va = [_covs(A[idx], B[idx]) for idx in probe]
        W_fold = [float(len(idx)) / float(n) for idx in probe]

        reads_to_try = [0, 1] if (allow_read_search and len(x_space.reads) > 1 and n < 10 * kx) else [0]
        cxs = tuple(float(c) for c in (cx_grid if cx_grid is not None else self.MIX_CX))
        cys = tuple(float(c) for c in (cy_grid if cy_grid is not None else self.MIX_CY))
        txs = (1.0, INF) if use_tx_knee else (INF,)

        span_cache: dict[tuple[int, int, float], tuple[torch.Tensor, torch.Tensor]] = {}
        for r_idx in reads_to_try:
            var_r, rot_r = x_space.reads[r_idx]
            var_r = var_r.to(dev, DTYPE64)
            rot_r = rot_r.to(dev, DTYPE64) if rot_r is not None else None
            for tx in txs:
                k_vec = _knee(var_r, tx, n)
                for f in range(FOLDS + 1):
                    Cxx_r = rot_r.T @ C_tr[f][0] @ rot_r if rot_r is not None else C_tr[f][0]
                    Mx = k_vec[:, None] * Cxx_r * k_vec[None, :]
                    Mx = 0.5 * (Mx + Mx.T)
                    ex, Vx = torch.linalg.eigh(Mx)
                    keep = ex > 1e-9 * ex[-1].clamp_min(1e-30)
                    G_out = (rot_r @ (k_vec[:, None] * Vx[:, keep])) if rot_r is not None else (k_vec[:, None] * Vx[:, keep])
                    span_cache[(f, r_idx, tx)] = (G_out, ex[keep])

        var_y = y_space.reads[0][0].to(dev, DTYPE64)
        ky_knee = _knee(var_y, INF, n)
        ey_knee = ky_knee * ky_knee
        # P0 FIX: dimension-invariant effective-rank scale on Y (replaces ey_knee.mean())
        ey_scale = _eff_rank_scale(ey_knee)
        gy_map: dict[float, torch.Tensor] = {}
        span_y_cache: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        if self.y_damping == "sample":
            for f in range(FOLDS + 1):
                Cyy = C_tr[f][1]
                My = ky_knee[:, None] * Cyy * ky_knee[None, :]
                My = 0.5 * (My + My.T)
                ey, Vy = torch.linalg.eigh(My)
                keep_y = ey > 1e-9 * ey[-1].clamp_min(1e-30)
                span_y_cache[f] = (ky_knee[:, None] * Vy[:, keep_y], ey[keep_y])
        else:
            for cy in cys:
                if self.y_damping == "exact":
                    gy_map[cy] = torch.ones(ky, dtype=DTYPE64, device=dev)
                else:
                    gy_map[cy] = ky_knee * (ey_knee + cy * ey_scale).clamp_min(1e-30).rsqrt()

        proj_xy_cache: dict[tuple[int, int, float], torch.Tensor] = {}
        for (f, r_idx, tx), (G_out, _) in span_cache.items():
            pxy = G_out.T @ C_tr[f][2]
            if self.y_damping == "sample":
                pxy = pxy @ span_y_cache[f][0]
            proj_xy_cache[(f, r_idx, tx)] = pxy

        def _dirs(f: int, r_idx: int, tx: float, cx: float, cy: float):
            G_out, e_x = span_cache[(f, r_idx, tx)]
            # P0 FIX: dimension-invariant effective-rank scale on X (replaces e_x.sum()/kx)
            tr_x = _eff_rank_scale(e_x)
            gx = (e_x + cx * tr_x).clamp_min(1e-30).rsqrt()
            if self.y_damping == "sample":
                Gy_out, e_y = span_y_cache[f]
                tr_y = _eff_rank_scale(e_y)
                gy = (e_y + cy * tr_y).clamp_min(1e-30).rsqrt()
            else:
                Gy_out = None
                gy = gy_map[cy]
            K = gx[:, None] * proj_xy_cache[(f, r_idx, tx)] * gy[None, :]
            # P0 FIX: smaller-side exact thin SVD (fast even when ky >> 256!)
            U, s, V = _exact_svd(K)
            keep = (s * s) > 1e-7 * (s[0] * s[0]).clamp_min(1e-30)
            U, V = U[:, keep], V[:, keep]
            P = G_out @ (gx[:, None] * U)
            Q = (Gy_out @ (gy[:, None] * V)) if Gy_out is not None else (gy[:, None] * V)
            P = P / P.norm(dim=0, keepdim=True).clamp_min(1e-12)
            Q = Q / Q.norm(dim=0, keepdim=True).clamp_min(1e-12)
            return P, Q

        specs = [(r_idx, tx, cx, cy) for r_idx in reads_to_try for tx in txs for cx in cxs for cy in cys]
        n_cand = len(specs)
        fold_B = [(B[probe[f]] - self.mu_b) for f in range(FOLDS)]
        fold_A = [(A[probe[f]] - self.mu_a) for f in range(FOLDS)]

        # Fast path for weight_mode == "raw_mse":
        # Instead of forming O(K * ky^2) dense Ny matrices and O(ky^3) Choleskies inside L-BFGS,
        # each candidate k has an exact OOF conditional mean Yhat_{f,k} = (fold_A[f] @ Pf) @ diag(rk) @ Qf^T!
        # Wait: for a precision mixture, combining individual candidate predictions linearly via NNLS
        # directly minimizes raw-variance-weighted MSE in O(K^2 * N) (< 5 ms even at ky = 1,496!)
        # AND when ky <= 384 (or weight_mode == "cond_nll"), we also support exact precision-mixture L-BFGS!
        y_w = y_space.var.to(dev, DTYPE64).sqrt()  # [ky], unwhitening root variance
        cand_tot_own = []
        fold_Yhat = [[] for _ in range(FOLDS)]
        fold_Ny = [[] for _ in range(FOLDS)] if (self.weight_mode == "cond_nll" or ky <= 384) else None
        fold_E = [[] for _ in range(FOLDS)] if fold_Ny is not None else None

        for r_idx, tx, cx, cy in specs:
            dirs_f = [_dirs(f, r_idx, tx, cx, cy) for f in range(FOLDS)]
            m_min = min(P.shape[1] for P, _ in dirs_f)
            dirs_f = [(P[:, :m_min], Q[:, :m_min]) for P, Q in dirs_f]
            own = []
            for f, ((P, Q), (Cxx, Cyy, Cxy)) in enumerate(zip(dirs_f, C_va)):
                own.append(
                    W_fold[f]
                    * torch.stack([
                        ((Cxx @ P) * P).sum(0),
                        ((Cyy @ Q) * Q).sum(0),
                        ((Cxy @ Q) * P).sum(0),
                    ])
                )
            tot = sum(own)
            cand_tot_own.append(tot)
            for f, (P, Q) in enumerate(dirs_f):
                v_f = (tot - own[f]) / (1.0 - W_fold[f])
                rf = _pool_decreasing(
                    v_f[2] / (v_f[0].clamp_min(0.0) * v_f[1].clamp_min(0.0)).clamp_min(1e-30).sqrt()
                ).clamp(0.0, self.r_cap)
                mk = max(1, int((rf > 1e-3).sum().item()))
                rk = rf[:mk]
                Pf, Qf = P[:, :mk], Q[:, :mk]
                pf_a = fold_A[f] @ Pf
                if fold_Ny is not None:
                    inv1mr2 = 1.0 / (1.0 - rk * rk).clamp_min(1e-6)
                    Ny_fk = (Qf * (rk * rk * inv1mr2)[None, :]) @ Qf.T
                    Ny_fk = 0.5 * (Ny_fk + Ny_fk.T)
                    E_fk = (pf_a * (rk * inv1mr2)[None, :]) @ Qf.T
                    fold_Ny[f].append(Ny_fk)
                    fold_E[f].append(E_fk)
                else:
                    # Exact candidate conditional mean in B-space: W_k = Pf @ diag(rk) @ Qf^T
                    # (since Qf columns are orthonormal under C_yy = I in canonical form,
                    # M_k (I + N_{y,k})^{-1} = Pf diag(rk/(1-rk^2)) (I + diag(rk^2/(1-rk^2)))^{-1} Qf^T = Pf diag(rk) Qf^T!)
                    fold_Yhat[f].append((pf_a * rk[None, :]) @ Qf.T)

        eye_y = torch.eye(ky, dtype=DTYPE64, device=dev) if fold_Ny is not None else None
        self._linear_stack_mode = (fold_Ny is None)

        if not self._linear_stack_mode:
            Ny_stack = [torch.stack(fold_Ny[f], dim=0) for f in range(FOLDS)]
            E_stack = [torch.stack(fold_E[f], dim=0) for f in range(FOLDS)]

            def _loss_fn(a_vec: torch.Tensor) -> torch.Tensor:
                tot_loss = torch.zeros((), dtype=DTYPE64, device=dev)
                for f in range(FOLDS):
                    Ny_f = torch.einsum("k,kij->ij", a_vec, Ny_stack[f])
                    P_f = eye_y + 0.5 * (Ny_f + Ny_f.T) + 1e-6 * eye_y
                    L_f = torch.linalg.cholesky(P_f)
                    E_f = torch.einsum("k,knd->nd", a_vec, E_stack[f])
                    Yhat_f = torch.cholesky_solve(E_f.T, L_f).T
                    res_f = fold_B[f] - Yhat_f
                    if self.weight_mode == "raw_mse":
                        tot_loss = tot_loss + (res_f * y_w[None, :]).pow(2).sum(dim=1).mean()
                    else:
                        logdet_f = 2.0 * L_f.diagonal().log().sum()
                        quad_f = (res_f @ L_f).pow(2).sum(dim=1).mean()
                        tot_loss = tot_loss + 0.5 * (quad_f - logdet_f)
                return tot_loss / float(FOLDS) + float(l1_reg) * a_vec.sum()

            v_param = torch.full((n_cand,), math.log(1.0 / float(n_cand)), dtype=DTYPE64, device=dev, requires_grad=True)
            opt = torch.optim.LBFGS([v_param], lr=1.0, max_iter=60, line_search_fn="strong_wolfe")

            def _closure():
                opt.zero_grad()
                a_vec = v_param.clamp(-20.0, 4.0).exp()
                loss = _loss_fn(a_vec)
                loss.backward()
                return loss.detach()

            with torch.enable_grad():
                opt.step(_closure)
            a_opt = v_param.detach().clamp(-20.0, 4.0).exp()
            self.raw_w_sum = float(a_opt.sum().item())
            if self.simplex_weights and self.raw_w_sum > 1.0:
                a_opt = a_opt / a_opt.sum().clamp_min(1e-12)
        else:
            # Fast exact raw-MSE nonnegative convex stack over all n_cand full-rank CCA bridges!
            # Compute K x K Gram matrix G_kk' = mean_n <(Yhat_k * y_w), (Yhat_k' * y_w)> and g_k = mean_n <(Yhat_k * y_w), (B * y_w)>
            G_mat = torch.zeros((n_cand, n_cand), dtype=DTYPE64, device=dev)
            g_vec = torch.zeros((n_cand,), dtype=DTYPE64, device=dev)
            y_var_raw = 0.0
            for f in range(FOLDS):
                Bf_w = fold_B[f] * y_w[None, :]
                y_var_raw += float(Bf_w.pow(2).sum().item())
                # Flatten [n_f, ky] -> [K, n_f*ky]
                Yf_w = torch.stack([fold_Yhat[f][k] * y_w[None, :] for k in range(n_cand)], dim=0).reshape(n_cand, -1)
                G_mat += Yf_w @ Yf_w.T
                g_vec += Yf_w @ Bf_w.reshape(-1)
            G_mat = G_mat / float(n)
            g_vec = g_vec / float(n)
            y_var_raw = max(y_var_raw / float(n), 1e-12)

            v_param = torch.full((n_cand,), math.log(1.0 / float(n_cand)), dtype=DTYPE64, device=dev, requires_grad=True)
            opt = torch.optim.LBFGS([v_param], lr=1.0, max_iter=100, line_search_fn="strong_wolfe")

            def _stack_closure():
                opt.zero_grad()
                a_vec = v_param.clamp(-20.0, 4.0).exp()
                if self.simplex_weights and float(a_vec.sum().detach().item()) > 1.0:
                    pass  # enforce cleanly via penalty + post-projection
                loss = (y_var_raw - 2.0 * (a_vec @ g_vec) + a_vec @ (G_mat @ a_vec)) / y_var_raw + float(l1_reg) * a_vec.sum()
                loss.backward()
                return loss.detach()

            with torch.enable_grad():
                opt.step(_stack_closure)
            a_opt = v_param.detach().clamp(-20.0, 4.0).exp()
            self.raw_w_sum = float(a_opt.sum().item())
            if self.simplex_weights and self.raw_w_sum > 1.0:
                a_opt = a_opt / a_opt.sum().clamp_min(1e-12)

        a_max = float(a_opt.max().item())
        keep_idx = [k for k in range(n_cand) if float(a_opt[k].item()) > 1e-3 * max(a_max, 1e-12)]
        if not keep_idx:
            keep_idx = [int(a_opt.argmax().item())]
        a_kept_full = torch.zeros_like(a_opt)
        for k in keep_idx:
            a_kept_full[k] = a_opt[k]

        # P0 FIX: Store exact 5-fold OOF predictions in B-space!
        Y_oof_b = torch.zeros_like(B)
        raw_sse, raw_tot = 0.0, 0.0
        for f in range(FOLDS):
            if not self._linear_stack_mode:
                Ny_f = torch.einsum("k,kij->ij", a_kept_full, Ny_stack[f])
                P_f = eye_y + 0.5 * (Ny_f + Ny_f.T) + 1e-6 * eye_y
                L_f = torch.linalg.cholesky(P_f)
                E_f = torch.einsum("k,knd->nd", a_kept_full, E_stack[f])
                Yhat_f = torch.cholesky_solve(E_f.T, L_f).T
            else:
                Yhat_f = sum(a_kept_full[k] * fold_Yhat[f][k] for k in keep_idx)
            Y_oof_b[probe[f]] = self.mu_b + Yhat_f
            raw_sse += float(((fold_B[f] - Yhat_f) * y_w[None, :]).pow(2).sum().item())
            raw_tot += float((fold_B[f] * y_w[None, :]).pow(2).sum().item())

        self.Y_oof = Y_oof_b.float()
        self.oof_raw_r2 = round(1.0 - raw_sse / max(raw_tot, 1e-12), 4)
        self.oof_cond_nll = float(_loss_fn(a_kept_full).item()) if (not self._linear_stack_mode and self.weight_mode == "cond_nll") else float(raw_sse / max(raw_tot, 1e-12))

        # Build final full-data operator(s)
        if not self._linear_stack_mode:
            M_tot = torch.zeros((kx, ky), dtype=DTYPE64, device=dev)
            Ny_tot = torch.zeros((ky, ky), dtype=DTYPE64, device=dev)
            for k in keep_idx:
                ak = float(a_kept_full[k].item())
                r_idx, tx, cx, cy = specs[k]
                P, Q = _dirs(FOLDS, r_idx, tx, cx, cy)
                tot = cand_tot_own[k]
                r_full = _pool_decreasing(
                    tot[2] / (tot[0].clamp_min(0.0) * tot[1].clamp_min(0.0)).clamp_min(1e-30).sqrt()
                ).clamp(0.0, self.r_cap)
                mk = min(P.shape[1], max(1, int((r_full > 1e-3).sum().item())))
                rk = r_full[:mk]
                Pk, Qk = P[:, :mk], Q[:, :mk]
                inv1mr2 = 1.0 / (1.0 - rk * rk).clamp_min(1e-6)
                M_tot += ak * ((Pk * (rk * inv1mr2)[None, :]) @ Qk.T)
                Ny_tot += ak * ((Qk * (rk * rk * inv1mr2)[None, :]) @ Qk.T)
            Ny_tot = 0.5 * (Ny_tot + Ny_tot.T)
            self.M = M_tot
            self.N_y = Ny_tot
            P_tot = eye_y + Ny_tot + 1e-6 * eye_y
            L_tot = torch.linalg.cholesky(P_tot)
            self.W_mean = torch.cholesky_solve(M_tot.T, L_tot).T
        else:
            W_tot = torch.zeros((kx, ky), dtype=DTYPE64, device=dev)
            for k in keep_idx:
                ak = float(a_kept_full[k].item())
                r_idx, tx, cx, cy = specs[k]
                P, Q = _dirs(FOLDS, r_idx, tx, cx, cy)
                tot = cand_tot_own[k]
                r_full = _pool_decreasing(
                    tot[2] / (tot[0].clamp_min(0.0) * tot[1].clamp_min(0.0)).clamp_min(1e-30).sqrt()
                ).clamp(0.0, self.r_cap)
                mk = min(P.shape[1], max(1, int((r_full > 1e-3).sum().item())))
                rk = r_full[:mk]
                Pk, Qk = P[:, :mk], Q[:, :mk]
                W_tot += ak * ((Pk * rk[None, :]) @ Qk.T)
            self.M = None
            self.N_y = None
            self.W_mean = W_tot

        self.active_weights = [(specs[k], round(float(a_kept_full[k].item()), 4)) for k in keep_idx]

    @torch.no_grad()
    def linear_map_in_space(self, mode: str = "mean") -> torch.Tensor:
        if mode == "mean" or self.M is None:
            return self.W_mean
        if mode == "gain2":
            ky = self.N_y.shape[0]
            eye = torch.eye(ky, dtype=DTYPE64, device=self.N_y.device)
            L = torch.linalg.cholesky(eye + 1.6 * self.N_y + 1e-6 * eye)
            return torch.cholesky_solve((1.6 * self.M).T, L).T
        raise ValueError(f"Unknown mode={mode}")

    @torch.no_grad()
    def diff_kalman_coati(self, da_opt: torch.Tensor, h: float = 0.60) -> torch.Tensor:
        """Bias-free differential Bayes-Kalman displacement in raw COATI space."""
        was_1d = (da_opt.ndim == 1)
        dA = da_opt.double().unsqueeze(0) if was_1d else da_opt.double()
        if self.M is None:
            dB = dA @ self.W_mean
        else:
            h2 = float(h) * float(h)
            ky = self.N_y.shape[0]
            eye = torch.eye(ky, dtype=DTYPE64, device=self.N_y.device)
            L = torch.linalg.cholesky(eye + h2 * self.N_y + 1e-6 * eye)
            dE = dA @ self.M
            dB = torch.cholesky_solve((h2 * dE).T, L).T
        V_s = self.y_space.V.double().to(dB.device) * self.y_space.var.double().to(dB.device).sqrt()[None, :]
        out = ((dB @ V_s.T) * float(self.y_space.size[0])).float()
        return out.squeeze(0) if was_1d else out


class Links102LinearBridge:
    """Gen 4 `links102.py` zero-PCA bridge -> exact closed-form raw-unit linear map + 5-fold OOF.

    Uses `links102.Space` + `links102.Link` (`told` cross-space LOO loudness, effective-DOF
    `keeping`, float64 dual Gram, `Space.places` out-of-span projection, OOF isotonic r_k,
    convex Ratio InfoNCE) and extracts the exact closed-form posterior mean linear map
    `Use.expected @ Use.reading` (zero target PCA cap, zero target whitening blowup).
    """

    @torch.no_grad()
    def __init__(
        self,
        X_tables: list[torch.Tensor],
        Y_tables: list[torch.Tensor],
        X_unpaired: Optional[list[torch.Tensor]] = None,
        Y_unpaired: Optional[list[torch.Tensor]] = None,
        ridge_read: float = 1e-3,
    ):
        import links102 as L102

        t0 = time.time()
        n = int(X_tables[0].shape[0])
        X_list = [t.float().cpu() for t in X_tables]
        Y_list = [t.float().cpu() for t in Y_tables]

        # Build X space on paired + optional 10k unpaired Pairformer trunks!
        if X_unpaired is not None:
            X_all = [torch.cat([x_p, x_u.float().cpu()], dim=0) for x_p, x_u in zip(X_list, X_unpaired)]
            self.X_sp = L102.Space(X_all)
        else:
            self.X_sp = L102.Space(X_list)
        # Build Y space on paired + optional 50k unpaired COATI bank!
        if Y_unpaired is not None:
            Y_all = [torch.cat([y_p, y_u.float().cpu()], dim=0) for y_p, y_u in zip(Y_list, Y_unpaired)]
            self.Y_sp = L102.Space(Y_all)
        else:
            self.Y_sp = L102.Space(Y_list)

        idx = torch.arange(n, dtype=torch.long)
        self.link = L102.Link(self.X_sp, self.Y_sp, idx, idx)

        Y_raw = torch.cat(Y_list, dim=1).double()  # [N, D_y_raw]
        self.mu_y_raw = Y_raw.mean(0)
        Y_raw_c = Y_raw - self.mu_y_raw

        # Precompute exact [ky, ky] population covariance of Y_sp.own once so we NEVER materialize [N_Y, m]!
        Y_own_full = self.Y_sp.own.double()  # [N_Y, ky]
        mu_y_own_cpu = Y_own_full.mean(0, keepdim=True)  # [1, ky]
        Y_own_c = Y_own_full - mu_y_own_cpu
        C_y_own_cpu = (Y_own_c.T @ Y_own_c) / float(len(Y_own_full))  # [ky, ky]
        C_y_own_cpu = 0.5 * (C_y_own_cpu + C_y_own_cpu.T)
        Y_own_paired_cpu = Y_own_full[:n].contiguous()  # [n, ky]
        del Y_own_c

        # For each fold f=0..FOLDS-1 compute exact OOF raw prediction, and for f=FOLDS compute final W_raw!
        def _form_to_raw_linear(form, use_new: bool):
            # Exact Use.expected @ Use.reading in double precision on CPU/DEV
            dev = form.A.device
            U_mat = (form.new[0] if (use_new and form.new is not None) else form.A).double()  # [D_x_norm or kx, m]
            V_mat = form.B.double()  # [ky, m]
            M_mat = form.C.double()  # [m, m]
            N_mat = form.Cy.double()  # [m, m]

            S_q = V_mat.T @ C_y_own_cpu.to(dev) @ V_mat  # [m, m], exact without [N_Y, m] allocation!
            S_q = 0.5 * (S_q + S_q.T)
            # expected(p): E_q = (p @ U @ M) @ S_q @ (I + N @ S_q)^{-1}
            # Solve (I + S_q @ N) X = S_q  => X^T = S_q @ (I + N @ S_q)^{-1}
            m = S_q.shape[0]
            eye_m = torch.eye(m, dtype=DTYPE64, device=dev)
            post_op = torch.linalg.solve(eye_m + S_q @ N_mat + 1e-6 * eye_m, S_q).T  # [m, m]

            # Reading: map q_paired -> Y_raw_c (exact ridge regression on paired items, zero PCA cap!)
            q_p = Y_own_paired_cpu.to(dev) @ V_mat  # [n, m]
            q_p_c = q_p - q_p.mean(0, keepdim=True)
            S_r = q_p_c.T @ q_p_c
            reg = float(ridge_read) * float(S_r.diagonal().mean().clamp_min(1e-12).item())
            W_q2y = torch.linalg.solve(S_r + reg * eye_m, q_p_c.T @ Y_raw_c.to(dev))  # [m, D_y_raw]

            # Combined map: [D_x_norm or kx, D_y_raw]
            W_comb = (U_mat @ M_mat @ post_op @ W_q2y).cpu()
            return W_comb

        # Exact 5-fold OOF predictions in raw Y units!
        Y_oof = torch.zeros_like(Y_raw)
        for f in range(L102.FOLDS):
            va = torch.nonzero(self.link.fold == f).squeeze(1)
            tr = torch.nonzero(self.link.fold != f).squeeze(1)
            form_f = self.link.forms[f]
            dev = form_f.A.device
            U_mat = form_f.A.double()
            V_mat = form_f.B.double()
            M_mat = form_f.C.double()
            N_mat = form_f.Cy.double()
            S_q = V_mat.T @ C_y_own_cpu.to(dev) @ V_mat
            S_q = 0.5 * (S_q + S_q.T)
            q_mean_all = mu_y_own_cpu.to(dev) @ V_mat
            m = S_q.shape[0]
            eye_m = torch.eye(m, dtype=DTYPE64, device=dev)
            post_op = torch.linalg.solve(eye_m + S_q @ N_mat + 1e-6 * eye_m, S_q).T
            # Fit reading strictly on training fold `tr`!
            q_tr = Y_own_paired_cpu[tr].to(dev) @ V_mat
            mu_q_tr = q_tr.mean(0, keepdim=True)
            q_tr_c = q_tr - mu_q_tr
            Y_tr = Y_raw[tr].to(dev)
            mu_y_tr = Y_tr.mean(0, keepdim=True)
            S_r = q_tr_c.T @ q_tr_c
            reg = float(ridge_read) * float(S_r.diagonal().mean().clamp_min(1e-12).item())
            W_q2y_f = torch.linalg.solve(S_r + reg * eye_m, q_tr_c.T @ (Y_tr - mu_y_tr))
            # Predict held-out fold `va`!
            p_va = self.X_sp.own[va].double().to(dev)
            e_q_va = (p_va @ U_mat @ M_mat) @ post_op
            Y_oof[va] = (mu_y_tr + (e_q_va + q_mean_all - mu_q_tr) @ W_q2y_f).cpu()

        self.Y_oof = Y_oof.float()
        self.oof_raw_r2 = round(1.0 - float((Y_raw - Y_oof).pow(2).sum().item()) / max(float(Y_raw_c.pow(2).sum().item()), 1e-12), 4)

        # Final linear maps:
        # 1. W_raw [D_x_raw, D_y_raw]: forward prediction from raw X -> raw Y (used on Hop 2!)
        # 2. W_own [kx, D_y_raw]: whitened X_sp.own -> raw Y (used for exact covariance-safe cotangent pullback on Hop 1!)
        W_xnorm2y = _form_to_raw_linear(self.link.forms[-1], use_new=True)  # [D_x_raw, D_y_raw]
        self.W_own = _form_to_raw_linear(self.link.forms[-1], use_new=False).double()  # [kx, D_y_raw]
        self.x_scales = torch.cat([
            torch.full((int(t.shape[1]),), float(s.item()), dtype=DTYPE64)
            for t, s in zip(X_list, self.X_sp.size)
        ], dim=0)
        self.X_numbers = self.X_sp.numbers.double().cpu()  # [D_x_raw, kx]
        self.W_raw = (W_xnorm2y / self.x_scales[:, None]).double()  # [D_x_raw, D_y_raw]
        x_mean_norm = self.X_sp.mean.double().cpu()
        self.b_raw = (self.mu_y_raw - x_mean_norm @ W_xnorm2y).double()  # [D_y_raw]
        self.fit_s = round(time.time() - t0, 2)
        self.knows = float(self.link.knows)
        self.best_forms = self.link.best
        # Release GPU intermediates cleanly so Boltz-2 / Pairformer backprop get 100% VRAM!
        del self.link, self.X_sp, self.Y_sp
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    @torch.no_grad()
    def pullback_raw_cotangent(self, g_v: torch.Tensor) -> torch.Tensor:
        """Exact covariance-safe cotangent pullback g_v (raw X units) -> natural dY (raw Y units).

        g_a = (g_v * x_scales) @ X_sp.numbers (NEVER divides by small eigenvalues!),
        dY = g_a @ W_own (= g_v @ Sigma_{XY_links102}).
        """
        g = g_v.double().cpu()
        if g.ndim == 1:
            g_a = (g * self.x_scales) @ self.X_numbers
            return (g_a @ self.W_own).float()
        g_a = (g * self.x_scales[None, :]) @ self.X_numbers
        return (g_a @ self.W_own).float()

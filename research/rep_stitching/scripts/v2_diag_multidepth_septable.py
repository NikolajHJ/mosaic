#!/usr/bin/env python3
"""Diagnostic: >3 Pairformer depths & separate per-layer / per-model feature tables
inside our exact StitchV5-Final MultiRidgeCCA (cond_nll, free positive weights, zero F.normalize).

Runs 100% on CPU (zero GPU interruption) across all 3 generator geometries:
  - COATI (256-d thin spherical shell)
  - CDDD  (512-d bounded 2D tanh)
  - LOL-BO (256-d Gaussian SELFIES VAE)

Tests two hypotheses cleanly without importing heavy external heuristics:
  1. Simplification: Does a single intermediate depth (e.g., Boltz-2 L42 or Protenix L31) match/beat glued 3L?
  2. Separate-table fusion: Does giving each depth (or model family) its own table inside the exact same
     convex 5-fold OOF cond_nll combiner beat gluing 3L / 5L / 8L or multi-model trunks into one PCA table?
  3. Active-GP check: Does L42 vs L63 differ for predicting binding score (ipSAE / J) vs chemical identity (Z)?
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Sequence

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from v2_stitch_v3 import (
    DTYPE64,
    FOLDS,
    INF,
    GenerativeSpace,
    MultiRidgeCCA,
    _knee,
    _pool_decreasing,
    eval_coati_diagnostics,
)


def extract_layer_views(tr: dict, pos: list[int], layer_ids: list[int], include_c_mean: bool = False) -> list[torch.Tensor]:
    views = []
    for li in layer_ids:
        ld = tr["layers"][li]
        views.extend([ld["z_pl"][pos].float(), ld["s_pkt"][pos].float(), ld["s_lig"][pos].float()])
    if include_c_mean and "c_mean" in tr:
        cm = tr["c_mean"][pos].float().reshape(-1, 1)
        if float((cm - cm.mean()).pow(2).mean().item()) > 1e-12:
            views.append(cm)
    return views


def extract_chai1_views(tr: dict, pos: list[int]) -> list[torch.Tensor]:
    views = []
    for k in ("z_pl", "z_lp", "s_lig", "z_ll", "z_mean"):
        if k in tr and tr[k] is not None:
            views.append(tr[k][pos].float())
    return views


class MultiTableMultiRidgeCCA:
    """Exact same convex OOF cond_nll MultiRidgeCCA as StitchV5-Final, generalized to T separate source tables.

    Instead of gluing layers/models into one shared GenerativeSpace before whitening/SVD, each table t gets
    its own GenerativeSpace and contributes its own variance-damped canonical candidates (r_idx, tx, cx, cy)
    to the exact same convex 5-fold OOF Conditional-Gaussian NLL L-BFGS combiner (free positive weights).
    """

    MIX_CX = (0.1, 1.0, 10.0, 100.0)
    MIX_CY = (0.1, 1.0, 10.0, 100.0)

    @torch.no_grad()
    def __init__(
        self,
        tables_tr: list[tuple[str, GenerativeSpace, torch.Tensor]],
        y_space: GenerativeSpace,
        B_tr: torch.Tensor,
        seed: int = 3,
        l1_reg: float = 1e-4,
        cx_grid: Sequence[float] = (0.1, 1.0, 10.0, 100.0),
        cy_grid: Sequence[float] = (0.1, 1.0, 10.0, 100.0),
        use_tx_knee: bool = True,
        adaptive_rcap: bool = True,
    ):
        dev = B_tr.device
        self.y_space = y_space
        self.table_names = [t[0] for t in tables_tr]
        self.x_spaces = [t[1] for t in tables_tr]
        B = B_tr.to(dev, DTYPE64)
        n, ky = B.shape
        self.n = n
        self.ky = ky
        self.r_cap = min(0.995, math.sqrt(max(1.0 - 1.0 / float(max(n, 2)), 0.0))) if adaptive_rcap else 0.98
        self.mu_b = B.mean(0, keepdim=True)

        fold = torch.from_numpy(np.random.default_rng(seed).permutation(n) % FOLDS).to(dev)
        W_fold = torch.tensor([float((fold == f).sum().item()) for f in range(FOLDS)], dtype=DTYPE64, device=dev)
        W_fold /= W_fold.sum()

        # Y-side sample-damped basis per fold (exact StitchV5-Final `y_damping="sample"`)
        b_sums = []
        for f in range(FOLDS):
            bf = B[fold == f]
            b_sums.append((float(bf.shape[0]), bf.sum(0), bf.T @ bf))

        def _cov_y(fids):
            nt = sum(b_sums[f][0] for f in fids)
            sb = sum(b_sums[f][1] for f in fids) / nt
            return sum(b_sums[f][2] for f in fids) / nt - sb[:, None] * sb[None, :]

        Cyy_tr = [_cov_y([h for h in range(FOLDS) if h != f]) for f in range(FOLDS)] + [_cov_y(range(FOLDS))]
        Cyy_va = [_cov_y([f]) for f in range(FOLDS)]

        var_y = y_space.reads[0][0].to(dev, DTYPE64)
        ky_knee = _knee(var_y, INF, n)
        span_y_cache = {}
        for f in range(FOLDS + 1):
            My = ky_knee[:, None] * Cyy_tr[f] * ky_knee[None, :]
            My = 0.5 * (My + My.T)
            ey, Vy = torch.linalg.eigh(My)
            keep_y = ey > 1e-9 * ey[-1].clamp_min(1e-30)
            span_y_cache[f] = (ky_knee[:, None] * Vy[:, keep_y], ey[keep_y])

        probe = [torch.nonzero(fold == f).squeeze(1) for f in range(FOLDS)]
        fold_B = [(B[probe[f]] - self.mu_b) for f in range(FOLDS)]

        txs = (1.0, INF) if use_tx_knee else (INF,)
        cxs = tuple(float(c) for c in cx_grid)
        cys = tuple(float(c) for c in cy_grid)

        self.mu_as = []
        fold_Ny = [[] for _ in range(FOLDS)]
        fold_E = [[] for _ in range(FOLDS)]
        specs = []
        cand_tot_own = []
        table_full_helpers = []

        for t_idx, (t_name, x_sp, A_tr_raw) in enumerate(tables_tr):
            A = A_tr_raw.to(dev, DTYPE64)
            kx = A.shape[1]
            mu_a = A.mean(0, keepdim=True)
            self.mu_as.append(mu_a)

            a_sums = []
            for f in range(FOLDS):
                m = fold == f
                af, bf = A[m], B[m]
                a_sums.append((float(af.shape[0]), af.sum(0), bf.sum(0), af.T @ af, af.T @ bf))

            def _cov_x(fids):
                nt = sum(a_sums[f][0] for f in fids)
                sa = sum(a_sums[f][1] for f in fids) / nt
                sb = sum(a_sums[f][2] for f in fids) / nt
                aa = sum(a_sums[f][3] for f in fids) / nt - sa[:, None] * sa[None, :]
                ab = sum(a_sums[f][4] for f in fids) / nt - sa[:, None] * sb[None, :]
                return aa, ab

            Cx_tr = [_cov_x([h for h in range(FOLDS) if h != f]) for f in range(FOLDS)] + [_cov_x(range(FOLDS))]
            Cx_va = [_cov_x([f]) for f in range(FOLDS)]
            fold_A = [(A[probe[f]] - mu_a) for f in range(FOLDS)]

            reads_to_try = list(range(len(x_sp.reads))) if (len(x_sp.reads) > 1 and n < 10 * kx) else [0]
            span_x = {}
            proj_xy = {}
            for r_idx in reads_to_try:
                var, R = x_sp.reads[r_idx]
                R_d = R.to(dev, DTYPE64) if R is not None else None
                for tx in txs:
                    k_vec = _knee(var.to(dev, DTYPE64), tx, n)
                    for f in range(FOLDS + 1):
                        Cxx = Cx_tr[f][0]
                        Ct = Cxx if R_d is None else (R_d.T @ Cxx @ R_d)
                        M_mat = k_vec[:, None] * Ct * k_vec[None, :]
                        M_mat = 0.5 * (M_mat + M_mat.T)
                        e, V = torch.linalg.eigh(M_mat)
                        keep = e > 1e-9 * e[-1].clamp_min(1e-30)
                        G = k_vec[:, None] * V[:, keep]
                        G_out = G if R_d is None else (R_d @ G)
                        span_x[(f, r_idx, tx)] = (G_out, e[keep])
                        proj_xy[(f, r_idx, tx)] = (G_out.T @ Cx_tr[f][1]) @ span_y_cache[f][0]

            def _dirs_t(f: int, r_idx: int, tx: float, cx: float, cy: float, _sx=span_x, _pxy=proj_xy, _kx=kx):
                G_out, e_x = _sx[(f, r_idx, tx)]
                tr_x = float(e_x.sum().item()) / float(_kx)
                gx = (e_x + cx * tr_x).clamp_min(1e-30).rsqrt()
                Gy_out, e_y = span_y_cache[f]
                tr_y = float(e_y.sum().item()) / float(ky)
                gy = (e_y + cy * tr_y).clamp_min(1e-30).rsqrt()
                K = gx[:, None] * _pxy[(f, r_idx, tx)] * gy[None, :]
                Gt = 0.5 * (K.T @ K + (K.T @ K).T)
                ev, V = torch.linalg.eigh(Gt)
                keep = ev > 1e-7 * ev[-1].clamp_min(1e-30)
                ev = ev[keep].flip(0)
                V = V[:, keep].flip(1)
                s = ev.clamp_min(1e-30).sqrt()
                U = (K @ V) / s[None, :]
                P = G_out @ (gx[:, None] * U)
                Q = Gy_out @ (gy[:, None] * V)
                P = P / P.norm(dim=0, keepdim=True).clamp_min(1e-12)
                Q = Q / Q.norm(dim=0, keepdim=True).clamp_min(1e-12)
                return P, Q

            table_full_helpers.append((kx, _dirs_t))
            for r_idx in reads_to_try:
                for tx in txs:
                    for cx in cxs:
                        for cy in cys:
                            specs.append((t_idx, t_name, r_idx, tx, cx, cy))
                            dirs_f = [_dirs_t(f, r_idx, tx, cx, cy) for f in range(FOLDS)]
                            m_min = min(P.shape[1] for P, _ in dirs_f)
                            dirs_f = [(P[:, :m_min], Q[:, :m_min]) for P, Q in dirs_f]
                            own = []
                            for f, (P, Q) in enumerate(dirs_f):
                                Cxx_v, Cxy_v = Cx_va[f]
                                Cyy_v = Cyy_va[f]
                                own.append(
                                    W_fold[f] * torch.stack([
                                        ((Cxx_v @ P) * P).sum(0),
                                        ((Cyy_v @ Q) * Q).sum(0),
                                        ((Cxy_v @ Q) * P).sum(0),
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
                                inv1mr2 = 1.0 / (1.0 - rk * rk).clamp_min(1e-6)
                                Ny_fk = (Qf * (rk * rk * inv1mr2)[None, :]) @ Qf.T
                                Ny_fk = 0.5 * (Ny_fk + Ny_fk.T)
                                E_fk = ((fold_A[f] @ Pf) * (rk * inv1mr2)[None, :]) @ Qf.T
                                fold_Ny[f].append(Ny_fk)
                                fold_E[f].append(E_fk)

        n_cand = len(specs)
        Ny_stack = [torch.stack(fold_Ny[f], dim=0) for f in range(FOLDS)]
        E_stack = [torch.stack(fold_E[f], dim=0) for f in range(FOLDS)]
        eye_y = torch.eye(ky, dtype=DTYPE64, device=dev)

        def _nll_loss(a_vec: torch.Tensor) -> torch.Tensor:
            tot_loss = torch.zeros((), dtype=DTYPE64, device=dev)
            for f in range(FOLDS):
                Ny_f = torch.einsum("k,kij->ij", a_vec, Ny_stack[f])
                P_f = eye_y + 0.5 * (Ny_f + Ny_f.T) + 1e-6 * eye_y
                L_f = torch.linalg.cholesky(P_f)
                logdet_f = 2.0 * L_f.diagonal().log().sum()
                E_f = torch.einsum("k,knd->nd", a_vec, E_stack[f])
                Yhat_f = torch.cholesky_solve(E_f.T, L_f).T
                res_f = fold_B[f] - Yhat_f
                quad_f = (res_f @ L_f).pow(2).sum(dim=1).mean()
                tot_loss = tot_loss + 0.5 * (quad_f - logdet_f)
            return tot_loss / float(FOLDS) + float(l1_reg) * a_vec.sum()

        v_param = torch.full((n_cand,), math.log(1.0 / float(n_cand)), dtype=DTYPE64, device=dev, requires_grad=True)
        opt = torch.optim.LBFGS([v_param], lr=1.0, max_iter=80, line_search_fn="strong_wolfe")

        def _closure():
            opt.zero_grad()
            a_vec = v_param.clamp(-20.0, 4.0).exp()
            loss = _nll_loss(a_vec)
            loss.backward()
            return loss.detach()

        with torch.enable_grad():
            opt.step(_closure)

        a_opt = v_param.detach().clamp(-20.0, 4.0).exp()
        a_max = float(a_opt.max().item())
        keep_idx = [k for k in range(n_cand) if float(a_opt[k].item()) > 1e-3 * max(a_max, 1e-12)]
        if not keep_idx:
            keep_idx = [int(a_opt.argmax().item())]

        a_kept = torch.zeros_like(a_opt)
        for k in keep_idx:
            a_kept[k] = a_opt[k]
        self.oof_cond_nll = float(_nll_loss(a_kept).item())

        # Aggregate per-table M_t [kx_t, ky] and shared Ny_tot [ky, ky]
        self.M_by_table = [torch.zeros((kx, ky), dtype=DTYPE64, device=dev) for kx, _ in table_full_helpers]
        Ny_tot = torch.zeros((ky, ky), dtype=DTYPE64, device=dev)
        self.table_weights = {nm: 0.0 for nm in self.table_names}
        for k in keep_idx:
            ak = float(a_opt[k].item())
            t_idx, t_name, r_idx, tx, cx, cy = specs[k]
            self.table_weights[t_name] += ak
            _, _dirs_t = table_full_helpers[t_idx]
            P_full, Q_full = _dirs_t(FOLDS, r_idx, tx, cx, cy)
            tot = cand_tot_own[k]
            r_full = _pool_decreasing(
                tot[2] / (tot[0].clamp_min(0.0) * tot[1].clamp_min(0.0)).clamp_min(1e-30).sqrt()
            ).clamp(0.0, self.r_cap)
            mk = min(P_full.shape[1], max(1, int((r_full > 1e-3).sum().item())))
            rk = r_full[:mk]
            Pf, Qf = P_full[:, :mk], Q_full[:, :mk]
            inv1mr2 = 1.0 / (1.0 - rk * rk).clamp_min(1e-6)
            self.M_by_table[t_idx] += ak * ((Pf * (rk * inv1mr2)[None, :]) @ Qf.T)
            Ny_tot += ak * ((Qf * (rk * rk * inv1mr2)[None, :]) @ Qf.T)

        Ny_tot = 0.5 * (Ny_tot + Ny_tot.T)
        self.Ny_tot = Ny_tot
        self.L_post = torch.linalg.cholesky(eye_y + Ny_tot + 1e-6 * eye_y)

    @torch.no_grad()
    def predict_sp(self, As_va: list[torch.Tensor]) -> torch.Tensor:
        E = torch.zeros((As_va[0].shape[0], self.ky), dtype=DTYPE64, device=self.mu_b.device)
        for t_idx, A_va in enumerate(As_va):
            if self.table_weights[self.table_names[t_idx]] <= 0.0:
                continue
            E = E + (A_va.to(self.mu_b.device, DTYPE64) - self.mu_as[t_idx]) @ self.M_by_table[t_idx]
        B_hat = self.mu_b + torch.cholesky_solve(E.T, self.L_post).T
        return B_hat

    @torch.no_grad()
    def val_cond_nll(self, As_va: list[torch.Tensor], B_va: torch.Tensor) -> float:
        B_hat = self.predict_sp(As_va)
        res = B_va.to(DTYPE64) - B_hat
        logdet = 2.0 * self.L_post.diagonal().log().sum()
        quad = (res @ self.L_post).pow(2).sum(dim=1).mean()
        return float((0.5 * (quad - logdet)).item())

    @torch.no_grad()
    def predict_raw(self, As_va: list[torch.Tensor]) -> torch.Tensor:
        return self.y_space.unmap_single_view(self.predict_sp(As_va))

    @torch.no_grad()
    def operator_spectral_norm(self) -> float:
        W_blocks = [torch.cholesky_solve(M.T, self.L_post).T for M in self.M_by_table]
        W_cat = torch.cat(W_blocks, dim=0)
        return float(torch.linalg.svdvals(W_cat)[0].item())


def eval_config(
    mode_name: str,
    tables_tr_views: list[tuple[str, list[torch.Tensor], list[torch.Tensor]]],
    Y_space: GenerativeSpace,
    B_tr: torch.Tensor,
    B_va: torch.Tensor,
    Z_val: torch.Tensor,
    mu_z: torch.Tensor,
    U_va_ref: torch.Tensor,
    n_a: int,
    separate: bool,
    dev: torch.device,
) -> dict:
    t0 = time.time()
    cap = min(2048, n_a - 1)
    if not separate:
        # Glued: concatenate all views from all tables into ONE GenerativeSpace (exact StitchV5-Final!)
        v_tr_all, v_va_all = [], []
        for _, v_tr, v_va in tables_tr_views:
            v_tr_all.extend(v_tr)
            v_va_all.extend(v_va)
        X_sp = GenerativeSpace(v_tr_all, cap=cap, view_scale_mode="per_block", compute_fresh=True, compute_even=True, device=dev)
        Atr = X_sp.transform(v_tr_all, apply_fresh=False)
        Ava = X_sp.transform(v_va_all, apply_fresh=True)
        model = MultiTableMultiRidgeCCA([("glued", X_sp, Atr)], Y_space, B_tr)
        As_va = [Ava]
    else:
        t_list = []
        As_va = []
        for t_name, v_tr, v_va in tables_tr_views:
            X_sp = GenerativeSpace(v_tr, cap=cap, view_scale_mode="per_block", compute_fresh=True, compute_even=True, device=dev)
            Atr = X_sp.transform(v_tr, apply_fresh=False)
            Ava = X_sp.transform(v_va, apply_fresh=True)
            t_list.append((t_name, X_sp, Atr))
            As_va.append(Ava)
        model = MultiTableMultiRidgeCCA(t_list, Y_space, B_tr)

    Zh = model.predict_raw(As_va)
    vnll = model.val_cond_nll(As_va, B_va)
    wnorm = model.operator_spectral_norm()
    d = eval_coati_diagnostics(Zh, Z_val, mu_z, U_va_ref)
    tw = {k: round(v, 3) for k, v in model.table_weights.items() if v > 1e-3}
    return {
        "config": mode_name,
        "separate": separate,
        "n_tables": len(tables_tr_views) if separate else 1,
        "oof_nll": round(model.oof_cond_nll, 3),
        "val_nll": round(vnll, 3),
        "w_norm2": round(wnorm, 2),
        "val_fve": round(d["val_fve"], 4),
        "val_r1": round(d["val_r1"], 4),
        "val_r5": round(d["val_r5"], 4),
        "ld_cos": round(d["ld_cos"], 4),
        "val_pr": round(d["val_pr"], 2),
        "table_weights": tw,
        "elapsed_s": round(time.time() - t0, 2),
    }


def gp_score_probe(tr_d8: dict, fold_cache_path: Path) -> list[dict]:
    """5-fold OOF Spearman/Pearson correlation of RBF-GP predicting real 21ER Boltz-2 MSA ipSAE from each depth."""
    if not fold_cache_path.exists():
        return []
    fc = json.loads(fold_cache_path.read_text())
    # Map smiles -> ipsae
    sm2y = {}
    for sm, v in fc.items():
        if isinstance(v, dict) and v.get("ipsae") is not None and np.isfinite(v["ipsae"]):
            sm2y[sm] = float(v["ipsae"])
    smiles = tr_d8["smiles"]
    ok = tr_d8["ok_mask"].numpy()
    pos = [i for i, sm in enumerate(smiles) if ok[i] and sm in sm2y]
    if len(pos) < 40:
        return []
    y = np.array([sm2y[smiles[i]] for i in pos], dtype=np.float64)
    y_norm = (y - y.mean()) / max(y.std(), 1e-8)

    from scipy.stats import spearmanr

    avail = sorted(tr_d8["layer_indices"])
    sets = [(f"Single_L{l:02d}", [l]) for l in avail] + [
        ("Glued_3L_21+42+63", [21, 42, 63]),
        ("Glued_5L_00+16+32+42+63", [0, 16, 32, 42, 63]),
        ("Glued_8L_ALL", avail),
    ]
    rng = np.random.default_rng(42)
    fids = rng.permutation(len(pos)) % 5
    out = []
    for name, l_ids in sets:
        views = extract_layer_views(tr_d8, pos, l_ids)
        u_parts = []
        for v in views:
            vc = v.double() - v.double().mean(0, keepdim=True)
            rms = float(vc.pow(2).sum(1).mean().sqrt().item())
            u_parts.append(vc / max(rms, 1e-6))
        U = torch.cat(u_parts, dim=1).numpy()
        # Median-heuristic RBF kernel ridge regression (exact GP mean!)
        d2 = np.sum((U[:, None, :] - U[None, :, :]) ** 2, axis=-1)
        med = np.median(d2[np.triu_indices(len(pos), 1)])
        K = np.exp(-0.5 * d2 / max(med, 1e-8))
        best_r, best_rho = -1.0, -1.0
        for lam in (1e-3, 1e-2, 5e-2, 2e-1, 1.0):
            pred = np.zeros_like(y_norm)
            for f in range(5):
                tr_m = fids != f
                va_m = fids == f
                alpha = np.linalg.solve(K[np.ix_(tr_m, tr_m)] + lam * np.eye(tr_m.sum()), y_norm[tr_m])
                pred[va_m] = K[np.ix_(va_m, tr_m)] @ alpha
            r = float(np.corrcoef(pred, y_norm)[0, 1])
            rho = float(spearmanr(pred, y_norm).statistic)
            if rho > best_rho:
                best_rho, best_r = rho, r
        out.append({"layers": name, "n_scored": len(pos), "oof_spearman": round(best_rho, 4), "oof_pearson": round(best_r, 4)})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default="/work3/s224177/stitching_mol_20261219/v2/data")
    ap.add_argument("--xgen-root", default="/work3/s224177/xgen_bench_20261224/stage_p1/banks")
    ap.add_argument("--out-json", required=True)
    args = ap.parse_args()

    t0 = time.time()
    torch.set_num_threads(min(12, torch.get_num_threads()))
    dev = torch.device("cpu")
    droot = Path(args.data_root)
    xroot = Path(args.xgen_root)

    banks = {
        "COATI": torch.load(droot / "coati_bank_50k/coati_unpaired_50k.pt", map_location="cpu", weights_only=False),
        "CDDD": torch.load(xroot / "cddd_unpaired_50k.pt", map_location="cpu", weights_only=False),
        "LOLBO": torch.load(xroot / "lolbo_unpaired_50k.pt", map_location="cpu", weights_only=False),
    }
    tr_d8 = torch.load(droot / "wide_trunks/depth8_21er/wide_trunks_21er_blind_ml3.pt", map_location="cpu", weights_only=False)
    avail = sorted(tr_d8["layer_indices"])
    print(f"=== EXP 1: 8-DEPTH BOLTZ-2 (21ER) x 3 GENERATORS | avail={avail} ===", flush=True)

    ok_d8 = tr_d8["ok_mask"].numpy()
    bidx_d8 = tr_d8["bank_indices"]
    val_pos_all = [p for p in tr_d8["val_500_union_pos"] if ok_d8[p]]
    rand_pos_all = [p for p in tr_d8["rand_10k_union_pos"] if ok_d8[p]]

    # Build reference U_va for local-delta cosine
    v_ref = extract_layer_views(tr_d8, val_pos_all, [21, 42, 63])
    U_va_ref_full = torch.cat([v / max(float((v - v.mean(0)).pow(2).sum(1).mean().sqrt()), 1e-6) for v in v_ref], dim=1)

    exp1_rows = []
    for gname, bank in banks.items():
        Z_50k = bank["Z_50k"].float()
        ok_b = bank["ok_mask"].bool() if "ok_mask" in bank else torch.ones(len(Z_50k), dtype=torch.bool)
        mu_z = bank["mu_coati"].double()
        # Filter to valid generator embeddings
        val_pos = [p for p in val_pos_all if bool(ok_b[bidx_d8[p]])]
        val_keep_idx = [i for i, p in enumerate(val_pos_all) if bool(ok_b[bidx_d8[p]])]
        rand_pos = [p for p in rand_pos_all if bool(ok_b[bidx_d8[p]])]
        val_bidx = [bidx_d8[p] for p in val_pos]
        Z_val = Z_50k[val_bidx].to(dev)
        U_va_ref = U_va_ref_full[val_keep_idx]

        Z_valid_pop = Z_50k[ok_b]
        Y_space = GenerativeSpace([Z_valid_pop], cap=Z_50k.shape[1], least=1e-12, view_scale_mode="per_coord", compute_fresh=False, compute_even=False, device=dev)
        B_va = Y_space.transform([Z_val], apply_fresh=False)

        for n_a in (64, 256, 1000):
            pos = rand_pos[:n_a]
            tr_bidx = [bidx_d8[p] for p in pos]
            B_tr = Y_space.transform([Z_50k[tr_bidx]], apply_fresh=False)

            # Pre-extract per-layer views once per (gname, n_a)
            per_layer = {l: (extract_layer_views(tr_d8, pos, [l]), extract_layer_views(tr_d8, val_pos, [l])) for l in avail}

            configs = []
            # Single-layer curve (at N=256 and N=1000; plus L21/L32/L42/L63 at N=64)
            single_ls = avail if n_a >= 256 else [21, 32, 42, 63]
            for l in single_ls:
                configs.append((f"Single_L{l:02d}", [l], False))
            # Glued vs Separate-Table for 3L, 5L_even, 5L_mid, 8L
            for cname, ls in [
                ("3L_21+42+63", [21, 42, 63]),
                ("5L_00+16+32+42+63", [0, 16, 32, 42, 63]),
                ("5L_08+21+32+42+63", [8, 21, 32, 42, 63]),
                ("8L_ALL", avail),
            ]:
                configs.append((f"Glued_{cname}", ls, False))
                configs.append((f"Sep_{cname}", ls, True))

            print(f"\n--- EXP1 {gname} (D={Z_50k.shape[1]}) N={n_a} (val={len(val_pos)}) ---", flush=True)
            for cname, ls, is_sep in configs:
                t_views = [(f"L{l:02d}", per_layer[l][0], per_layer[l][1]) for l in ls]
                res = eval_config(cname, t_views, Y_space, B_tr, B_va, Z_val, mu_z, U_va_ref, n_a, is_sep, dev)
                res.update({"exp": "depth8_21er", "generator": gname, "n": n_a, "layers": ls})
                exp1_rows.append(res)
                tw_str = " ".join(f"{k}:{v:.2f}" for k, v in sorted(res["table_weights"].items(), key=lambda x: -x[1])[:4])
                print(
                    f"  {cname:26s} | vNLL={res['val_nll']:7.2f} FVE={res['val_fve']:+.3f} R1={res['val_r1']:.3f} "
                    f"R5={res['val_r5']:.3f} ldC={res['ld_cos']:+.3f} PR={res['val_pr']:4.1f} ||W||={res['w_norm2']:5.1f} | {tw_str}",
                    flush=True,
                )

    # =========================================================================
    # EXP 2: Multi-Model (Boltz-2 MSA 3L + Protenix 3L + Chai-1) on 21ER & 9THT
    #        Glued_All vs Sep_ByModel vs Sep_ByLayer vs BestSingle(Bz42+Px31)
    # =========================================================================
    print("\n=== EXP 2: MULTI-MODEL (BZ3L + PX3L + CHAI1) GLUED vs SEPARATE TABLES ===", flush=True)
    exp2_rows = []
    targets_cfg = [
        ("21ER", "wide_trunks/wide_trunks_21er_blind_ml3_msa.pt", "wide_trunks/wide_trunks_21er_protenix_base_ml3.pt", "wide_trunks/wide_trunks_21er_chai1_1000.pt"),
        ("9THT", "wide_trunks/wide_trunks_9tht_pocket_ml3_msa.pt", "wide_trunks/wide_trunks_9tht_protenix_base_ml3.pt", "wide_trunks/wide_trunks_9tht_chai1_1000.pt"),
    ]
    for tgt, bz_rel, px_rel, ch_rel in targets_cfg:
        tr_bz = torch.load(droot / bz_rel, map_location="cpu", weights_only=False)
        tr_px = torch.load(droot / px_rel, map_location="cpu", weights_only=False)
        tr_ch = torch.load(droot / ch_rel, map_location="cpu", weights_only=False)

        # Align by bank_index across BZ, PX, CH
        def _bidx_map(tr):
            ok = tr["ok_mask"].numpy()
            return {int(tr["bank_indices"][i]): i for i in range(len(tr["bank_indices"])) if ok[i]}

        m_bz, m_px, m_ch = _bidx_map(tr_bz), _bidx_map(tr_px), _bidx_map(tr_ch)
        common_all = sorted(set(m_bz) & set(m_px))
        # Use val_500_idx from COATI bank for held-out val; common with CH for tri-model
        val_set = set(int(x) for x in banks["COATI"]["val_500_idx"].tolist())
        rand_list = [int(x) for x in banks["COATI"]["rand_10k_idx"].tolist()]

        val_bi_bp = [b for b in sorted(val_set) if b in m_bz and b in m_px]
        tr_bi_bp = [b for b in rand_list if b in m_bz and b in m_px]
        # For TriModel (with Chai-1, which has 1,000 rand anchors): hold out last 200 of common_ch as val, first 800 as train!
        common_tri = [b for b in rand_list if b in m_bz and b in m_px and b in m_ch]

        for gname, bank in banks.items():
            Z_50k = bank["Z_50k"].float()
            ok_b = bank["ok_mask"].bool() if "ok_mask" in bank else torch.ones(len(Z_50k), dtype=torch.bool)
            mu_z = bank["mu_coati"].double()
            Y_space = GenerativeSpace([Z_50k[ok_b]], cap=Z_50k.shape[1], least=1e-12, view_scale_mode="per_coord", compute_fresh=False, compute_even=False, device=dev)

            # Part A: DualML3 (Bz [21,42,63] + Px [15,31,47]) at N=256 and N=1000 on true val_500!
            v_bi = [b for b in val_bi_bp if bool(ok_b[b])]
            t_bi_all = [b for b in tr_bi_bp if bool(ok_b[b])]
            Z_val = Z_50k[v_bi].to(dev)
            B_va = Y_space.transform([Z_val], apply_fresh=False)
            vbz_ref = extract_layer_views(tr_bz, [m_bz[b] for b in v_bi], [21, 42, 63])
            U_va_ref = torch.cat([v / max(float((v - v.mean(0)).pow(2).sum(1).mean().sqrt()), 1e-6) for v in vbz_ref], dim=1)

            for n_a in (256, min(1000, len(t_bi_all))):
                t_bi = t_bi_all[:n_a]
                B_tr = Y_space.transform([Z_50k[t_bi]], apply_fresh=False)
                pbz_tr, pbz_va = [m_bz[b] for b in t_bi], [m_bz[b] for b in v_bi]
                ppx_tr, ppx_va = [m_px[b] for b in t_bi], [m_px[b] for b in v_bi]

                bz_l = {l: (extract_layer_views(tr_bz, pbz_tr, [l]), extract_layer_views(tr_bz, pbz_va, [l])) for l in [21, 42, 63]}
                px_l = {l: (extract_layer_views(tr_px, ppx_tr, [l]), extract_layer_views(tr_px, ppx_va, [l])) for l in [15, 31, 47]}
                bz_3 = (extract_layer_views(tr_bz, pbz_tr, [21, 42, 63]), extract_layer_views(tr_bz, pbz_va, [21, 42, 63]))
                px_3 = (extract_layer_views(tr_px, ppx_tr, [15, 31, 47]), extract_layer_views(tr_px, ppx_va, [15, 31, 47]))

                mconfigs = [
                    ("PX_Single_L15", [("Px15", *px_l[15])], False),
                    ("PX_Single_L31", [("Px31", *px_l[31])], False),
                    ("PX_Single_L47", [("Px47", *px_l[47])], False),
                    ("PX_Glued_3L", [("Px3L", *px_3)], False),
                    ("PX_Sep_3L", [("Px15", *px_l[15]), ("Px31", *px_l[31]), ("Px47", *px_l[47])], True),
                    ("BZ_Single_L42", [("Bz42", *bz_l[42])], False),
                    ("BZ_Glued_3L", [("Bz3L", *bz_3)], False),
                    ("BZ_Sep_3L", [("Bz21", *bz_l[21]), ("Bz42", *bz_l[42]), ("Bz63", *bz_l[63])], True),
                    ("Dual_Glued_6L", [("Bz3L", *bz_3), ("Px3L", *px_3)], False),
                    ("Dual_Sep_ByModel", [("Bz3L", *bz_3), ("Px3L", *px_3)], True),
                    ("Dual_Sep_6Layer", [("Bz21", *bz_l[21]), ("Bz42", *bz_l[42]), ("Bz63", *bz_l[63]), ("Px15", *px_l[15]), ("Px31", *px_l[31]), ("Px47", *px_l[47])], True),
                    ("Dual_Sep_Best2L_Bz42+Px31", [("Bz42", *bz_l[42]), ("Px31", *px_l[31])], True),
                    ("Dual_Glued_Best2L_Bz42+Px31", [("Bz42", *bz_l[42]), ("Px31", *px_l[31])], False),
                ]
                print(f"\n--- EXP2 {tgt} DualML3 {gname} N={n_a} (val={len(v_bi)}) ---", flush=True)
                for cname, tv, is_sep in mconfigs:
                    res = eval_config(cname, tv, Y_space, B_tr, B_va, Z_val, mu_z, U_va_ref, n_a, is_sep, dev)
                    res.update({"exp": "multimodel_dual", "target": tgt, "generator": gname, "n": n_a})
                    exp2_rows.append(res)
                    tw_str = " ".join(f"{k}:{v:.2f}" for k, v in sorted(res["table_weights"].items(), key=lambda x: -x[1])[:4])
                    print(
                        f"  {cname:28s} | vNLL={res['val_nll']:7.2f} FVE={res['val_fve']:+.3f} R1={res['val_r1']:.3f} "
                        f"ldC={res['ld_cos']:+.3f} PR={res['val_pr']:4.1f} ||W||={res['w_norm2']:5.1f} | {tw_str}",
                        flush=True,
                    )

            # Part B: Tri-Model (Bz + Px + Chai-1) on common_tri (N=750 train, 200 val) for COATI/CDDD/LOLBO
            ct = [b for b in common_tri if bool(ok_b[b])]
            if len(ct) >= 400:
                v_tri = ct[-200:]
                t_tri = ct[:-200][:750]
                Z_val_t = Z_50k[v_tri].to(dev)
                B_va_t = Y_space.transform([Z_val_t], apply_fresh=False)
                B_tr_t = Y_space.transform([Z_50k[t_tri]], apply_fresh=False)
                pbz_tr, pbz_va = [m_bz[b] for b in t_tri], [m_bz[b] for b in v_tri]
                ppx_tr, ppx_va = [m_px[b] for b in t_tri], [m_px[b] for b in v_tri]
                pch_tr, pch_va = [m_ch[b] for b in t_tri], [m_ch[b] for b in v_tri]
                vbz_ref_t = extract_layer_views(tr_bz, pbz_va, [21, 42, 63])
                U_va_ref_t = torch.cat([v / max(float((v - v.mean(0)).pow(2).sum(1).mean().sqrt()), 1e-6) for v in vbz_ref_t], dim=1)

                bz_3 = (extract_layer_views(tr_bz, pbz_tr, [21, 42, 63]), extract_layer_views(tr_bz, pbz_va, [21, 42, 63]))
                px_3 = (extract_layer_views(tr_px, ppx_tr, [15, 31, 47]), extract_layer_views(tr_px, ppx_va, [15, 31, 47]))
                ch_v = (extract_chai1_views(tr_ch, pch_tr), extract_chai1_views(tr_ch, pch_va))
                bz_l = {l: (extract_layer_views(tr_bz, pbz_tr, [l]), extract_layer_views(tr_bz, pbz_va, [l])) for l in [21, 42, 63]}
                px_l = {l: (extract_layer_views(tr_px, ppx_tr, [l]), extract_layer_views(tr_px, ppx_va, [l])) for l in [15, 31, 47]}

                tconfigs = [
                    ("Chai1_Only", [("Ch1", *ch_v)], False),
                    ("Tri_Glued_All", [("Bz3L", *bz_3), ("Px3L", *px_3), ("Ch1", *ch_v)], False),
                    ("Tri_Sep_ByModel", [("Bz3L", *bz_3), ("Px3L", *px_3), ("Ch1", *ch_v)], True),
                    ("Tri_Sep_7Table", [("Bz21", *bz_l[21]), ("Bz42", *bz_l[42]), ("Bz63", *bz_l[63]), ("Px15", *px_l[15]), ("Px31", *px_l[31]), ("Px47", *px_l[47]), ("Ch1", *ch_v)], True),
                    ("Tri_Sep_Best3_Bz42+Px31+Ch1", [("Bz42", *bz_l[42]), ("Px31", *px_l[31]), ("Ch1", *ch_v)], True),
                ]
                print(f"\n--- EXP2 {tgt} TriModel {gname} N={len(t_tri)} (val={len(v_tri)}) ---", flush=True)
                for cname, tv, is_sep in tconfigs:
                    res = eval_config(cname, tv, Y_space, B_tr_t, B_va_t, Z_val_t, mu_z, U_va_ref_t, len(t_tri), is_sep, dev)
                    res.update({"exp": "multimodel_tri", "target": tgt, "generator": gname, "n": len(t_tri)})
                    exp2_rows.append(res)
                    tw_str = " ".join(f"{k}:{v:.2f}" for k, v in sorted(res["table_weights"].items(), key=lambda x: -x[1])[:4])
                    print(
                        f"  {cname:28s} | vNLL={res['val_nll']:7.2f} FVE={res['val_fve']:+.3f} R1={res['val_r1']:.3f} "
                        f"ldC={res['ld_cos']:+.3f} PR={res['val_pr']:4.1f} ||W||={res['w_norm2']:5.1f} | {tw_str}",
                        flush=True,
                    )

    # =========================================================================
    # EXP 3: GP surrogate score accuracy (U -> real ipSAE) across depths
    # =========================================================================
    fc_candidates = [
        droot.parent / "results/v5final_21er_r8_s0/fold_cache_21er_msa.json",
        droot.parent / "results/v5final_21er_r17_s0/fold_cache_21er_msa.json",
    ]
    gp_rows = []
    for fcp in fc_candidates:
        if fcp.exists():
            gp_rows = gp_score_probe(tr_d8, fcp)
            if gp_rows:
                print(f"\n=== EXP 3: GP SURROGATE SCORE CORRELATION (21ER, n={gp_rows[0]['n_scored']}) ===", flush=True)
                for r in gp_rows:
                    print(f"  {r['layers']:26s} | OOF Spearman={r['oof_spearman']:+.4f} Pearson={r['oof_pearson']:+.4f}", flush=True)
                break

    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps({
        "elapsed_s": round(time.time() - t0, 1),
        "exp1_depth8_3gen": exp1_rows,
        "exp2_multimodel_3gen": exp2_rows,
        "exp3_gp_depth": gp_rows,
    }, indent=2) + "\n")
    print(f"\nSAVED {out_p} in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()

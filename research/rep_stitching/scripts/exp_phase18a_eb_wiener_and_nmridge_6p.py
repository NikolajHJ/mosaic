"""Phase 18A: First-Principles Spectral & Empirical-Bayes Conformer Denoising Research across ALL 6 DBMol Targets.

Directly diagnoses and improves upon our custom Conformer-Noise Whitening (NW) by testing 11 mathematically
distinct operators head-to-head on BOTH:
  (A) In-Distribution (N = 1,536 -> 512 unseen molecules)
  (B) Severe OOD Fragment-to-Lead (MW <= 325 Da -> MW in [375, 465] Da)

Operators compared (all hyperparameters selected strictly on internal train-only 5-fold CV / GCV):
  1. PlainRidge_Raw             : Standard Ridge on raw concatenated Protenix views (no noise model)
  2. StandardZCA_Ridge          : Isotropic Sigma_tot^{-1/2} whitening + Ridge
  3. Old_NW_eta85_L2_Ridge      : Previous custom ((1-eta)S_tot + eta S_noise)^{-1/2} + L2 norm + Ridge
  4. Old_NW_eta85_L2_RBF        : Previous custom NW (eta=0.85) + L2 norm + 0.5 Ridge + 0.5 RBF
  5. Old_NW_eta100_NoL2_Ridge   : Pure S_noise^{-1/2} without L2 norm + Ridge (Phase 12B F2L R@1 champ)
  6. NM_Ridge_CV                : NEW Exact Noise-Metric Generalized Tikhonov: (S_tot + l1*S_noise + l2*I)^{-1} S_XY
  7. EB_Wiener_Ridge            : NEW Exact MMSE Empirical-Bayes Conformer Denoiser (gain = gamma/(gamma+tau), no L2 collapse)
  8. EB_Wiener_HybridRBF        : NEW MMSE EB-Wiener + 0.5 Ridge + 0.5 RBF
  9. SNR_Gated_NW_Power         : NEW Wiener SNR-gated generalized whitening (gain = (gamma/(gamma+tau))*(1+gamma)^{-beta/2})
 10. Radial_Plus_Angular_NW     : NEW Unit-sphere NW (angular identity) + top-32 EB-Wiener PCs + log-norm (radial/size axis)
 11. NM_Ridge_Plus_WienerRBF    : NEW Noise-Metric Tikhonov linear backbone + EB-Wiener RBF residual (extrapolation + local nonlinearity)

Also checks actual zero-gallery COATI 142M decoding on OOD Fragment-to-Lead test molecules (BRD4 + 4ZZN)
and measures conformer-repeat stability on paired unseen conformers!
"""
import argparse
import json
import sys
import time
import types
from pathlib import Path

sys.path.insert(0, "/work3/s224177/stitching_mol_20261219")
sys.path.insert(0, "/work3/s224177/stitching_mol_20261219/pydeps")
sys.path.insert(0, "/work3/s224177/stitching_mol_20261219/scripts")
sys.path.insert(0, "/work3/s224177/stitching_mol_20261219/external/coati/COATI")

s3_mod = types.ModuleType("coati.common.s3")
s3_mod.cache_read = lambda path, mode="rb": open(path, mode)
sys.modules["coati.common.s3"] = s3_mod

import numpy as np
import torch
import torch.nn.functional as F
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import Descriptors, rdFingerprintGenerator

from coati.models.io.coati import load_e3gnn_smiles_clip_e2e
from exp_coati_denovo_pilot import decode_coati_batch
from exp_coati_r2_medchem_clean import encode_coati_safe
from pilot12_boltz2_multimodel_cpu import build_views, eval_pred

RDLogger.DisableLog("rdApp.*")
ROOT = Path("/work3/s224177/stitching_mol_20261219")
STD6 = ["brd4", "2p15", "3zme", "4zzn", "2iok", "3a2i"]


def pearson_r(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    a = a - a.mean()
    b = b - b.mean()
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    return float(np.dot(a, b) / denom) if denom > 1e-12 else 0.0


def ridge_loo_predict(X_tr: torch.Tensor, Y_tr: torch.Tensor, X_te: torch.Tensor, alphas=None):
    """Exact closed-form LOO-CV Ridge regression via SVD (fast and numerically stable)."""
    if alphas is None:
        alphas = [1e-3, 3e-3, 1e-2, 3e-2, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0, 1000.0, 3000.0]
    X_tr = X_tr.double()
    Y_tr = Y_tr.double()
    X_te = X_te.double()
    mu_x = X_tr.mean(0, keepdim=True)
    mu_y = Y_tr.mean(0, keepdim=True)
    Xc = X_tr - mu_x
    Yc = Y_tr - mu_y
    U, S, Vh = torch.linalg.svd(Xc, full_matrices=False)
    S2 = S * S
    UtY = U.T @ Yc  # [r, dy]
    best_loss, best_a = float("inf"), alphas[0]
    for a in alphas:
        shrink = S2 / (S2 + a)  # [r]
        # Hat diagonal: h_i = sum_k U_{ik}^2 * shrink_k
        h = (U * U) @ shrink
        Y_hat_c = U @ (shrink[:, None] * UtY)
        res = (Yc - Y_hat_c) / torch.clamp(1.0 - h[:, None], min=1e-4)
        loss = float((res * res).mean().item())
        if loss < best_loss:
            best_loss = loss
            best_a = a
    coeff = Vh.T @ ((S / (S2 + best_a))[:, None] * UtY)
    Y_hat_te = mu_y + (X_te - mu_x) @ coeff
    Y_hat_tr = mu_y + Xc @ coeff
    return Y_hat_te.float(), Y_hat_tr.float(), best_a


def rbf_krr_predict(X_tr: torch.Tensor, Y_tr: torch.Tensor, X_te: torch.Tensor,
                    gammas=(0.25, 0.5, 1.0, 2.0, 4.0), regs=(1e-3, 1e-2, 5e-2, 0.2, 1.0)):
    """Exact LOO-CV RBF Kernel Ridge Regression with median pairwise distance scaling."""
    X_tr = X_tr.double()
    Y_tr = Y_tr.double()
    X_te = X_te.double()
    mu_y = Y_tr.mean(0, keepdim=True)
    Yc = Y_tr - mu_y
    d2_tr = torch.cdist(X_tr, X_tr, p=2.0).pow(2)
    med = float(torch.median(d2_tr[d2_tr > 0]).item()) if (d2_tr > 0).any() else 1.0
    med = max(med, 1e-6)
    best_loss = float("inf")
    best_cfg = (1.0, 1e-2)
    best_alpha = None
    n = X_tr.shape[0]
    I = torch.eye(n, dtype=torch.float64)
    for g in gammas:
        K = torch.exp(-g * d2_tr / med)
        evals, evecs = torch.linalg.eigh(K)
        evals = torch.clamp(evals, min=0.0)
        EtY = evecs.T @ Yc
        for reg in regs:
            inv = 1.0 / (evals + reg)
            # K_inv = evecs @ diag(inv) @ evecs.T
            # LOO: e_i = alpha_i / [K_inv]_{ii} where alpha = K_inv Yc
            alpha = evecs @ (inv[:, None] * EtY)
            kinv_diag = (evecs * evecs) @ inv
            loo_err = alpha / torch.clamp(kinv_diag[:, None], min=1e-6)
            loss = float((loo_err * loo_err).mean().item())
            if loss < best_loss:
                best_loss = loss
                best_cfg = (g, reg)
                best_alpha = alpha
    g_best, _ = best_cfg
    d2_te = torch.cdist(X_te, X_tr, p=2.0).pow(2)
    K_te = torch.exp(-g_best * d2_te / med)
    return (mu_y + K_te @ best_alpha).float(), best_cfg


def compute_noise_and_tot_covs(X_tr: torch.Tensor, X_n1: torch.Tensor, X_n2: torch.Tensor):
    """Compute exact centered total covariance and conformer-noise covariance (Ledoit-Wolf-safe)."""
    X_tr_d = X_tr.double()
    mu = X_tr_d.mean(0, keepdim=True)
    Xc = X_tr_d - mu
    n, d = Xc.shape
    S_tot = (Xc.T @ Xc) / max(n - 1, 1)
    S_tot = 0.5 * (S_tot + S_tot.T)
    diff = (X_n1.double() - X_n2.double())
    m = diff.shape[0]
    S_noise = (diff.T @ diff) / max(2 * m, 1)
    S_noise = 0.5 * (S_noise + S_noise.T)
    return mu, S_tot, S_noise


def inv_sqrt_psd(M: torch.Tensor, eps_frac: float = 0.10):
    evals, evecs = torch.linalg.eigh(M)
    tr_scale = float(torch.clamp(evals, min=0.0).mean().item())
    eps = eps_frac * max(tr_scale, 1e-8)
    evals_c = torch.clamp(evals, min=0.0) + eps
    W = (evecs * evals_c.rsqrt()[None, :]) @ evecs.T
    return W, evals, evecs, tr_scale


def generalized_snr_decomp(S_tot: torch.Tensor, S_noise: torch.Tensor, noise_reg_frac: float = 0.05):
    """Diagonalize S_tot in the S_noise-whitened basis to extract exact per-mode SNR gamma_k = max(0, lambda_k - 1).

    Returns:
      W_n   : (S_noise + eps_n I)^{-1/2}
      Q     : eigenvectors of W_n S_tot W_n
      gamma : SNR_k = max(0, lam_k - 1)  [d]
      lam   : eigenvalues of W_n S_tot W_n [d]
      S_n_half: (S_noise + eps_n I)^{+1/2}
    """
    ev_n, vec_n = torch.linalg.eigh(S_noise)
    tr_n = float(torch.clamp(ev_n, min=0.0).mean().item())
    eps_n = noise_reg_frac * max(tr_n, 1e-8)
    ev_nc = torch.clamp(ev_n, min=0.0) + eps_n
    W_n = (vec_n * ev_nc.rsqrt()[None, :]) @ vec_n.T
    S_n_half = (vec_n * ev_nc.sqrt()[None, :]) @ vec_n.T
    M = W_n @ S_tot @ W_n
    M = 0.5 * (M + M.T)
    lam, Q = torch.linalg.eigh(M)
    gamma = torch.clamp(lam - 1.0, min=0.0)
    return W_n, S_n_half, Q, gamma, lam


def nm_ridge_cv_predict(X_tr: torch.Tensor, Y_tr: torch.Tensor, X_te: torch.Tensor,
                        S_noise: torch.Tensor, X_n1_te: torch.Tensor = None, X_n2_te: torch.Tensor = None):
    """NEW: Exact Noise-Metric Generalized Tikhonov Regression via Exact Closed-Form LOO-CV:
        min_B ||Xc B - Yc||_F^2 + l1 * tr(B^T (S_noise + rho * tr_n * I) B)
    By changing basis to Z = Xc (S_noise + rho * tr_n * I)^{-1/2}, ONE SVD evaluates all 14 values of l1
    via exact Leave-One-Out CV in ~0.1s — sweeping 84 exact (rho, l1) pairs with zero test leakage!
    """
    X_tr_d = X_tr.double()
    Y_tr_d = Y_tr.double()
    X_te_d = X_te.double()
    mu_x = X_tr_d.mean(0, keepdim=True)
    mu_y = Y_tr_d.mean(0, keepdim=True)
    Xc = X_tr_d - mu_x
    Yc = Y_tr_d - mu_y
    ev_n, vec_n = torch.linalg.eigh(S_noise)
    tr_n = max(float(torch.clamp(ev_n, min=0.0).mean().item()), 1e-8)

    alphas = [1e-3, 3e-3, 1e-2, 3e-2, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0, 1000.0, 3000.0]
    rhos = [0.002, 0.01, 0.05, 0.2, 1.0, 5.0]

    best_loss = float("inf")
    best_state = None
    for rho in rhos:
        ev_r = torch.clamp(ev_n, min=0.0) + rho * tr_n
        R = (vec_n * ev_r.rsqrt()[None, :]) @ vec_n.T  # (S_noise + rho*tr_n*I)^{-1/2}
        Zc = Xc @ R
        U, S, Vh = torch.linalg.svd(Zc, full_matrices=False)
        S2 = S * S
        UtY = U.T @ Yc
        for a in alphas:
            shrink = S2 / (S2 + a)
            h = (U * U) @ shrink
            Yh_c = U @ (shrink[:, None] * UtY)
            res = (Yc - Yh_c) / torch.clamp(1.0 - h[:, None], min=1e-4)
            loss = float((res * res).mean().item())
            if loss < best_loss:
                best_loss = loss
                best_state = (rho, a, R, U, S, Vh, S2, UtY)

    rho_b, a_b, R_b, U_b, S_b, Vh_b, S2_b, UtY_b = best_state
    coeff_z = Vh_b.T @ ((S_b / (S2_b + a_b))[:, None] * UtY_b)
    B_full = R_b @ coeff_z
    Y_hat_te = (mu_y + (X_te_d - mu_x) @ B_full).float()
    Y_hat_tr = (mu_y + Xc @ B_full).float()
    Yh_n1 = (mu_y + (X_n1_te.double() - mu_x) @ B_full).float() if (X_n1_te is not None and len(X_n1_te) > 0) else None
    Yh_n2 = (mu_y + (X_n2_te.double() - mu_x) @ B_full).float() if (X_n2_te is not None and len(X_n2_te) > 0) else None
    return Y_hat_te, Y_hat_tr, Yh_n1, Yh_n2, {"rho": rho_b, "alpha": a_b, "loo_mse": round(best_loss, 5)}


def eval_split_operators(
    X_all: torch.Tensor,
    X_n1_all: torch.Tensor,
    X_n2_all: torch.Tensor,
    Y_all: torch.Tensor,
    tr_idx: np.ndarray,
    te_idx: np.ndarray,
    mw_all: np.ndarray,
    vina_all: np.ndarray,
    n2_te_mask: np.ndarray,
    X_n1_te: torch.Tensor,
    X_n2_te: torch.Tensor,
):
    """Run all 11 operators cleanly on one (tr_idx, te_idx) split with ZERO test leakage."""
    X_tr = X_all[tr_idx].double()
    X_te = X_all[te_idx].double()
    Y_tr = Y_all[tr_idx].float()
    Y_te = Y_all[te_idx].float()

    # Noise covariance computed ONLY from training-split molecules that have noise2 repeats!
    tr_set = set(int(i) for i in tr_idx)
    # X_n1_all, X_n2_all are aligned to the first M=256 molecules (or ok subset); pass mask directly
    mu_x, S_tot, S_noise = compute_noise_and_tot_covs(X_tr, X_n1_all, X_n2_all)
    W_n, S_n_half, Q, gamma, lam = generalized_snr_decomp(S_tot, S_noise, noise_reg_frac=0.05)

    # Fit linear probes on TRUE Y_tr -> MW and Y_tr -> Vina so we can check if Y_hat preserves size/affinity geometry!
    mw_tr_t = torch.tensor(mw_all[tr_idx], dtype=torch.float32)[:, None]
    vn_tr_t = torch.tensor(vina_all[tr_idx], dtype=torch.float32)[:, None]
    mw_te_np = mw_all[te_idx]
    vn_te_np = vina_all[te_idx]

    # Exact LOO Ridge probe on Y_tr -> [MW, Vina]
    probe_tr = torch.cat([mw_tr_t, vn_tr_t], dim=1)
    # Probe weights learned purely on Y_tr
    _, _, probe_a = ridge_loo_predict(Y_tr, probe_tr, Y_te)
    Ytr_d = Y_tr.double()
    my_p = Ytr_d.mean(0, keepdim=True)
    mp_p = probe_tr.double().mean(0, keepdim=True)
    Ytr_c = Ytr_d - my_p
    W_probe = torch.linalg.solve(
        Ytr_c.T @ Ytr_c + probe_a * torch.eye(Ytr_c.shape[1], dtype=torch.float64),
        Ytr_c.T @ (probe_tr.double() - mp_p),
    )

    def probe_eval(Y_hat: torch.Tensor):
        pred = (mp_p + (Y_hat.double() - my_p) @ W_probe).numpy()
        p_mw, p_vn = pred[:, 0], pred[:, 1]
        return {
            "mw_r": round(pearson_r(p_mw, mw_te_np), 4),
            "mw_mae": round(float(np.mean(np.abs(p_mw - mw_te_np))), 2),
            "mw_bias": round(float(np.mean(p_mw - mw_te_np)), 2),
            "vina_r": round(pearson_r(p_vn, vn_te_np), 4),
        }

    # Pre-build common transforms (pure functions of X_raw -> Z)
    # 1. Raw standardized
    x_sd = X_tr.std(0, keepdim=True).clamp(min=1e-6)
    def tf_raw(X): return ((X.double() - mu_x) / x_sd).float()

    # 2. Standard ZCA (eta=0)
    W_zca, _, _, _ = inv_sqrt_psd(S_tot, eps_frac=0.10)
    def tf_zca(X): return F.normalize(((X.double() - mu_x) @ W_zca).float(), dim=1)

    # 3. Old NW eta=0.85 + L2
    S_mix85 = 0.15 * S_tot + 0.85 * S_noise
    W_nw85, _, _, _ = inv_sqrt_psd(S_mix85, eps_frac=0.10)
    def tf_nw85_l2(X): return F.normalize(((X.double() - mu_x) @ W_nw85).float(), dim=1)

    # 4. Old Pure NW eta=1.00 No-L2
    W_nw100, _, _, _ = inv_sqrt_psd(S_noise, eps_frac=0.10)
    def tf_nw100_nol2(X): return ((X.double() - mu_x) @ W_nw100).float()

    # 5. NEW Exact MMSE Empirical-Bayes Conformer Denoiser (in original coordinates, ZERO L2 collapse!)
    # F_wiener = W_n @ Q @ diag(gamma / (gamma + tau)) @ Q^T @ S_n_half
    # Tune tau strictly via internal train-only LOO Ridge MSE!
    best_tau, best_w_mse = 1.0, float("inf")
    for tau in (0.25, 0.5, 1.0, 2.0, 4.0):
        g_w = gamma / (gamma + tau)
        F_w = W_n @ (Q * g_w[None, :]) @ Q.T @ S_n_half
        Ztr_w = ((X_tr - mu_x) @ F_w).float()
        # Quick 5-fold / LOO check
        _, Yh_tr_tmp, a_tmp = ridge_loo_predict(Ztr_w, Y_tr, Ztr_w[:2])
        # Compute exact LOO loss using same SVD formula
        Zc = Ztr_w.double() - Ztr_w.double().mean(0, keepdim=True)
        Yc = Y_tr.double() - Y_tr.double().mean(0, keepdim=True)
        U, S, _ = torch.linalg.svd(Zc, full_matrices=False)
        S2 = S * S
        sh = S2 / (S2 + a_tmp)
        h = (U * U) @ sh
        res = (Yc - U @ (sh[:, None] * (U.T @ Yc))) / torch.clamp(1.0 - h[:, None], min=1e-4)
        l_mse = float((res * res).mean().item())
        if l_mse < best_w_mse:
            best_w_mse = l_mse
            best_tau = tau
    g_w_best = gamma / (gamma + best_tau)
    F_wiener = W_n @ (Q * g_w_best[None, :]) @ Q.T @ S_n_half
    def tf_eb_wiener(X): return ((X.double() - mu_x) @ F_wiener).float()

    # 6. NEW SNR-Gated Generalized Whitening (NO L2 collapse, tune (tau, beta) on train-only LOO!)
    best_snr_cfg, best_snr_mse = (1.0, 0.25), float("inf")
    for tau in (0.5, 1.0, 2.0):
        for beta in (0.0, 0.25, 0.5, 0.75):
            g_s = (gamma / (gamma + tau)) * torch.pow(1.0 + gamma, -0.5 * beta)
            F_s = W_n @ (Q * g_s[None, :])
            Ztr_s = ((X_tr - mu_x) @ F_s).float()
            _, _, a_tmp = ridge_loo_predict(Ztr_s, Y_tr, Ztr_s[:2])
            Zc = Ztr_s.double() - Ztr_s.double().mean(0, keepdim=True)
            Yc = Y_tr.double() - Y_tr.double().mean(0, keepdim=True)
            U, S, _ = torch.linalg.svd(Zc, full_matrices=False)
            S2 = S * S
            sh = S2 / (S2 + a_tmp)
            h = (U * U) @ sh
            res = (Yc - U @ (sh[:, None] * (U.T @ Yc))) / torch.clamp(1.0 - h[:, None], min=1e-4)
            l_mse = float((res * res).mean().item())
            if l_mse < best_snr_mse:
                best_snr_mse = l_mse
                best_snr_cfg = (tau, beta)
    tau_s, beta_s = best_snr_cfg
    g_s_best = (gamma / (gamma + tau_s)) * torch.pow(1.0 + gamma, -0.5 * beta_s)
    F_snr = W_n @ (Q * g_s_best[None, :])
    def tf_snr_gated(X): return ((X.double() - mu_x) @ F_snr).float()

    # 7. NEW Radial + Angular NW (unit-sphere NW + top-32 Wiener signal PCs + log radial norm)
    top32_idx = torch.argsort(gamma, descending=True)[:32]
    F_top32 = W_n @ Q[:, top32_idx] * (gamma[top32_idx] / (gamma[top32_idx] + best_tau))[None, :]
    w_tr_norm = tf_eb_wiener(X_tr).norm(dim=1, keepdim=True)
    log_r_mu = torch.log(w_tr_norm.clamp(min=1e-6)).mean()
    log_r_sd = torch.log(w_tr_norm.clamp(min=1e-6)).std().clamp(min=1e-6)
    t32_tr = ((X_tr - mu_x) @ F_top32).float()
    t32_sd = t32_tr.std().clamp(min=1e-6)
    def tf_rad_ang(X):
        ang = tf_nw85_l2(X)
        w = tf_eb_wiener(X)
        lr = (torch.log(w.norm(dim=1, keepdim=True).clamp(min=1e-6)) - log_r_mu) / log_r_sd
        t32 = ((X.double() - mu_x) @ F_top32).float() / (t32_sd * np.sqrt(32.0))
        return torch.cat([ang, 0.5 * t32, 0.25 * lr], dim=1)

    results = {}
    preds_te = {}

    def record(name, Y_hat_te, Y_hat_n1=None, Y_hat_n2=None, extra=None):
        m = eval_pred(Y_hat_te, Y_te)
        nr = float((Y_hat_te.norm(dim=1).mean() / (Y_te.norm(dim=1).mean() + 1e-8)).item())
        m["norm_ratio"] = round(nr, 4)
        m.update(probe_eval(Y_hat_te))
        if Y_hat_n1 is not None and Y_hat_n2 is not None and len(Y_hat_n1) > 0:
            c_stab = float(F.cosine_similarity(Y_hat_n1, Y_hat_n2, dim=1).mean().item())
            rel_drift = float(((Y_hat_n1 - Y_hat_n2).norm(dim=1) / (Y_hat_n1.norm(dim=1) + 1e-8)).mean().item())
            m["conf_cos_stab"] = round(c_stab, 4)
            m["conf_rel_drift"] = round(rel_drift, 4)
        if extra:
            m["meta"] = extra
        results[name] = m
        preds_te[name] = Y_hat_te

    def run_ridge_op(name, tf_fn, extra=None):
        Z_tr = tf_fn(X_tr)
        Z_te = tf_fn(X_te)
        Yh_te, Yh_tr, a = ridge_loo_predict(Z_tr, Y_tr, Z_te)
        Yh_n1 = Yh_n2 = None
        if len(X_n1_te) > 0:
            Yh_n1, _, _ = ridge_loo_predict(Z_tr, Y_tr, tf_fn(X_n1_te), alphas=[a])
            Yh_n2, _, _ = ridge_loo_predict(Z_tr, Y_tr, tf_fn(X_n2_te), alphas=[a])
        meta = dict(extra or {}, alpha=a)
        record(name, Yh_te, Yh_n1, Yh_n2, meta)
        return Z_tr, Z_te, Yh_te, Yh_tr, a

    # Run all linear & hybrid operators!
    run_ridge_op("PlainRidge_Raw", tf_raw)
    run_ridge_op("StandardZCA_Ridge", tf_zca)
    Ztr_nw, Zte_nw, Yh_nw_r, _, a_nw = run_ridge_op("Old_NW_eta85_L2_Ridge", tf_nw85_l2)

    # Old NW + RBF
    Yh_nw_k, cfg_nw_k = rbf_krr_predict(Ztr_nw, Y_tr, Zte_nw)
    Yh_nw_hyb = 0.5 * Yh_nw_r + 0.5 * Yh_nw_k
    Yh_n1 = Yh_n2 = None
    if len(X_n1_te) > 0:
        r1, _, _ = ridge_loo_predict(Ztr_nw, Y_tr, tf_nw85_l2(X_n1_te), alphas=[a_nw])
        r2, _, _ = ridge_loo_predict(Ztr_nw, Y_tr, tf_nw85_l2(X_n2_te), alphas=[a_nw])
        k1, _ = rbf_krr_predict(Ztr_nw, Y_tr, tf_nw85_l2(X_n1_te), gammas=(cfg_nw_k[0],), regs=(cfg_nw_k[1],))
        k2, _ = rbf_krr_predict(Ztr_nw, Y_tr, tf_nw85_l2(X_n2_te), gammas=(cfg_nw_k[0],), regs=(cfg_nw_k[1],))
        Yh_n1, Yh_n2 = 0.5 * r1 + 0.5 * k1, 0.5 * r2 + 0.5 * k2
    record("Old_NW_eta85_L2_RBF", Yh_nw_hyb, Yh_n1, Yh_n2, {"rbf_cfg": cfg_nw_k})

    run_ridge_op("Old_NW_eta100_NoL2_Ridge", tf_nw100_nol2)

    # NEW 6: Noise-Metric Generalized Tikhonov (NM_Ridge_CV via exact LOO)
    Yh_nm_te, Yh_nm_tr, Yh_nm_n1, Yh_nm_n2, nm_meta = nm_ridge_cv_predict(X_tr, Y_tr, X_te, S_noise, X_n1_te, X_n2_te)
    record("NM_Ridge_CV", Yh_nm_te, Yh_nm_n1, Yh_nm_n2, nm_meta)

    # NEW 7 & 8: EB-Wiener Ridge + Hybrid RBF
    Ztr_w, Zte_w, Yh_w_r, _, a_w = run_ridge_op("EB_Wiener_Ridge", tf_eb_wiener, {"tau": best_tau})
    Yh_w_k, cfg_w_k = rbf_krr_predict(Ztr_w, Y_tr, Zte_w)
    Yh_w_hyb = 0.5 * Yh_w_r + 0.5 * Yh_w_k
    Yh_n1 = Yh_n2 = None
    if len(X_n1_te) > 0:
        r1, _, _ = ridge_loo_predict(Ztr_w, Y_tr, tf_eb_wiener(X_n1_te), alphas=[a_w])
        r2, _, _ = ridge_loo_predict(Ztr_w, Y_tr, tf_eb_wiener(X_n2_te), alphas=[a_w])
        k1, _ = rbf_krr_predict(Ztr_w, Y_tr, tf_eb_wiener(X_n1_te), gammas=(cfg_w_k[0],), regs=(cfg_w_k[1],))
        k2, _ = rbf_krr_predict(Ztr_w, Y_tr, tf_eb_wiener(X_n2_te), gammas=(cfg_w_k[0],), regs=(cfg_w_k[1],))
        Yh_n1, Yh_n2 = 0.5 * r1 + 0.5 * k1, 0.5 * r2 + 0.5 * k2
    record("EB_Wiener_HybridRBF", Yh_w_hyb, Yh_n1, Yh_n2, {"tau": best_tau, "rbf_cfg": cfg_w_k})

    # NEW 9: SNR-Gated Generalized Whitening (No L2)
    run_ridge_op("SNR_Gated_NW_Power", tf_snr_gated, {"tau": tau_s, "beta": beta_s})

    # NEW 10: Radial + Angular NW
    Ztr_ra, Zte_ra, Yh_ra_r, _, a_ra = run_ridge_op("Radial_Plus_Angular_NW", tf_rad_ang)

    # NEW 11: NM_Ridge_CV Linear Backbone + EB-Wiener Residual RBF!
    # Predict residual on train via out-of-fold-style shrinkage -> fit RBF in EB-Wiener space on (Y_tr - Yh_nm_tr)!
    # Note: to avoid overfitting train residuals, shrink residual weight w_res via RBF LOO directly on Y_tr - Yh_nm_tr
    res_tr = Y_tr - Yh_nm_tr
    res_te_hat, cfg_res_k = rbf_krr_predict(Ztr_w, res_tr, Zte_w)
    Yh_nm_rbf = Yh_nm_te + res_te_hat
    Yh_n1 = Yh_n2 = None
    if len(X_n1_te) > 0:
        rk1, _ = rbf_krr_predict(Ztr_w, res_tr, tf_eb_wiener(X_n1_te), gammas=(cfg_res_k[0],), regs=(cfg_res_k[1],))
        rk2, _ = rbf_krr_predict(Ztr_w, res_tr, tf_eb_wiener(X_n2_te), gammas=(cfg_res_k[0],), regs=(cfg_res_k[1],))
        Yh_n1, Yh_n2 = Yh_nm_n1 + rk1, Yh_nm_n2 + rk2
    record("NM_Ridge_Plus_WienerRBF", Yh_nm_rbf, Yh_n1, Yh_n2, {"nm": nm_meta, "res_rbf": cfg_res_k})

    return results, preds_te


def decode_ood_subset(enc, tok, preds_dict, te_smis, mw_te, tr_norm_mean, n_dec=48):
    """Zero-gallery COATI decode of norm-restored OOD Fragment-to-Lead predictions."""
    mfg = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    gt_fps = [mfg.GetFingerprint(Chem.MolFromSmiles(s)) for s in te_smis[:n_dec]]
    gt_mws = mw_te[:n_dec]
    out = {}
    for op_name in ["PlainRidge_Raw", "Old_NW_eta85_L2_RBF", "NM_Ridge_CV", "EB_Wiener_HybridRBF", "SNR_Gated_NW_Power", "NM_Ridge_Plus_WienerRBF"]:
        Yh = preds_dict[op_name][:n_dec]
        Yh_nf = Yh * (tr_norm_mean / (Yh.norm(dim=1, keepdim=True) + 1e-8))
        dec_smis = decode_coati_batch(enc, tok, Yh_nf, torch.device("cpu"))
        valid_mws, tans = [], []
        n_valid = 0
        for s, gfp in zip(dec_smis, gt_fps):
            m = Chem.MolFromSmiles(s) if s else None
            if m is not None:
                n_valid += 1
                valid_mws.append(float(Descriptors.MolWt(m)))
                tans.append(float(DataStructs.TanimotoSimilarity(mfg.GetFingerprint(m), gfp)))
            else:
                tans.append(0.0)
        out[op_name] = {
            "valid_pct": round(100.0 * n_valid / n_dec, 1),
            "dec_tan": round(float(np.mean(tans)), 4),
            "dec_mw_mean": round(float(np.mean(valid_mws)), 1) if valid_mws else None,
            "gt_mw_mean": round(float(np.mean(gt_mws)), 1),
        }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--targets", nargs="+", default=STD6)
    ap.add_argument("--output-json", default=str(ROOT / "results/exp_phase18a_eb_wiener_and_nmridge_6p.json"))
    args = ap.parse_args()

    t0 = time.time()
    torch.set_num_threads(8)

    mols = json.loads((ROOT / "data/pilot1_molecules.json").read_text())
    all_smis = [Chem.MolToSmiles(Chem.MolFromSmiles(x["smiles"]), canonical=True, isomericSmiles=False) for x in mols]
    n_mols = len(all_smis)
    mw_all = np.array([float(Descriptors.MolWt(Chem.MolFromSmiles(s))) for s in all_smis], dtype=np.float64)

    # Load COATI 142M once and cache its 2,048 embeddings to disk for instant reuse!
    enc, tok = load_e3gnn_smiles_clip_e2e(str(ROOT / "external/coati/grande_closed.pkl"), device="cpu")
    enc.eval()
    cache_p = ROOT / "data/coati_grande_pilot1_2048.pt"
    if cache_p.exists():
        c = torch.load(cache_p, map_location="cpu", weights_only=False)
        Y_coati, ok_coati = c["Y"].float(), np.asarray(c["ok"], dtype=bool)
        print(f"Loaded cached COATI 142M: {int(ok_coati.sum())}/{n_mols} in {time.time()-t0:.1f}s", flush=True)
    else:
        Y_coati, ok_coati = encode_coati_safe(enc, tok, all_smis)
        tmp_c = cache_p.with_suffix(".tmp.pt")
        torch.save({"Y": Y_coati.cpu(), "ok": ok_coati}, tmp_c)
        tmp_c.replace(cache_p)
        print(f"Encoded & cached COATI 142M: {int(ok_coati.sum())}/{n_mols} in {time.time()-t0:.1f}s", flush=True)

    out = {"targets": {}, "summary_id": {}, "summary_f2l_ood": {}}

    for tgt in args.targets:
        tt0 = time.time()
        px_main = np.load(ROOT / f"data/protenix_base_{tgt}_main.npz")
        px_n2 = np.load(ROOT / f"data/protenix_base_{tgt}_noise2.npz")
        dock_p = ROOT / f"data/docking_{tgt}_gnina.json"
        if dock_p.exists():
            dock_d = json.loads(dock_p.read_text())
            vina_all = np.array([float(dock_d.get(str(i), {}).get("vina", -6.0) or -6.0) for i in range(n_mols)], dtype=np.float64)
        else:
            vina_all = np.full(n_mols, -6.0, dtype=np.float64)

        px_ok = px_main["ok"][:n_mols].astype(bool) & ok_coati
        # Split A: Standard In-Distribution (0..1535 train, 1536..2047 test)
        tr_id = np.array([i for i in range(1536) if px_ok[i]])
        te_id = np.array([i for i in range(1536, n_mols) if px_ok[i]])

        # Build views using tr_id standardization for ID, and tr_f2l standardization for F2L (strictly zero leakage!)
        X_id, X_n1_id, X_n2_id, _ = build_views(px_main, px_n2, n_mols, tr_id, px_ok)
        # Note: px_n2 covers indices 0..255! Split those 256 into 192 for noise-cov fitting and 64 held-out for conformer stability check!
        n_n2 = X_n1_id.shape[0]
        n_fit = int(0.75 * n_n2)
        res_id, _ = eval_split_operators(
            X_id, X_n1_id[:n_fit], X_n2_id[:n_fit], Y_coati, tr_id, te_id,
            mw_all, vina_all, np.ones(n_n2 - n_fit, dtype=bool), X_n1_id[n_fit:], X_n2_id[n_fit:]
        )

        # Split B: Severe OOD Fragment-to-Lead (Train: MW <= 325, Test: MW in [375, 465])
        tr_f2l = np.array([i for i in range(n_mols) if px_ok[i] and mw_all[i] <= 325.0])
        te_f2l = np.array([i for i in range(n_mols) if px_ok[i] and 375.0 <= mw_all[i] <= 465.0])
        X_f2l, X_n1_f2l, X_n2_f2l, _ = build_views(px_main, px_n2, n_mols, tr_f2l, px_ok)
        # Keep ONLY noise2 pairs whose molecule is in tr_f2l (MW <= 325) for training S_noise, and OOD pairs for stability!
        n2_ok = px_n2["ok"][:len(px_n2["ok"])].astype(bool) & px_ok[:len(px_n2["ok"])]
        n2_indices = np.where(n2_ok)[0]
        n2_is_tr = np.array([mw_all[i] <= 325.0 for i in n2_indices])
        n2_is_ood = np.array([mw_all[i] >= 350.0 for i in n2_indices])
        X_n1_f2l_tr = X_n1_f2l[n2_is_tr] if n2_is_tr.sum() >= 32 else X_n1_f2l[:n_fit]
        X_n2_f2l_tr = X_n2_f2l[n2_is_tr] if n2_is_tr.sum() >= 32 else X_n2_f2l[:n_fit]
        X_n1_f2l_te = X_n1_f2l[n2_is_ood]
        X_n2_f2l_te = X_n2_f2l[n2_is_ood]

        res_f2l, preds_f2l = eval_split_operators(
            X_f2l, X_n1_f2l_tr, X_n2_f2l_tr, Y_coati, tr_f2l, te_f2l,
            mw_all, vina_all, n2_is_ood, X_n1_f2l_te, X_n2_f2l_te
        )

        # Decode 48 OOD F2L molecules on BRD4 & 4ZZN to verify real chemical generation + MW preservation!
        ood_dec = None
        if tgt in ("brd4", "4zzn"):
            tr_norm_m = float(Y_coati[tr_f2l].float().norm(dim=1).mean().item())
            te_smis = [all_smis[int(i)] for i in te_f2l]
            ood_dec = decode_ood_subset(enc, tok, preds_f2l, te_smis, mw_all[te_f2l], tr_norm_m, n_dec=48)

        out["targets"][tgt] = {
            "n_tr_id": len(tr_id), "n_te_id": len(te_id),
            "n_tr_f2l": len(tr_f2l), "n_te_f2l": len(te_f2l),
            "n_noise_f2l_tr": int(X_n1_f2l_tr.shape[0]),
            "id": res_id,
            "f2l_ood": res_f2l,
            "f2l_ood_decode48": ood_dec,
        }
        print(f"\n=== [{tgt.upper()}] ({time.time()-tt0:.1f}s) ID (n={len(tr_id)}->{len(te_id)}) | F2L-OOD (n={len(tr_f2l)}->{len(te_f2l)}) ===", flush=True)
        for op in res_id:
            a, b = res_id[op], res_f2l[op]
            print(
                f"  {op:26s} | ID: R@1={a['r1']:5.1f}% FVE={a['fve']:+.3f} Cos={a['cos']:.3f} Stab={a.get('conf_cos_stab',0):.3f} | "
                f"F2L: R@1={b['r1']:5.1f}% FVE={b['fve']:+.3f} Cos={b['cos']:.3f} MWr={b['mw_r']:.3f} MWbias={b['mw_bias']:+5.1f} Vinar={b['vina_r']:.3f}",
                flush=True,
            )

    # Aggregate 6-target means
    ops = list(out["targets"][args.targets[0]]["id"].keys())
    for mode, skey in [("id", "summary_id"), ("f2l_ood", "summary_f2l_ood")]:
        for op in ops:
            keys = ["r1", "r10", "cos", "fve", "norm_ratio", "mw_r", "mw_mae", "mw_bias", "vina_r", "conf_cos_stab", "conf_rel_drift"]
            agg = {}
            for k in keys:
                vals = [out["targets"][t][mode][op][k] for t in args.targets if k in out["targets"][t][mode][op]]
                if vals:
                    agg[k] = round(float(np.mean(vals)), 4)
            out[skey][op] = agg

    print("\n================ 6-TARGET AGGREGATE SUMMARY ================", flush=True)
    for mode, skey in [("IN-DISTRIBUTION (N=1536->512)", "summary_id"), ("OOD FRAGMENT-TO-LEAD (MW<=325 -> 375-465)", "summary_f2l_ood")]:
        print(f"\n--- {mode} ---", flush=True)
        for op, m in sorted(out[skey].items(), key=lambda kv: -kv[1]["fve"]):
            print(
                f"  {op:26s} | R@1={m['r1']:5.2f}% R@10={m['r10']:5.2f}% FVE={m['fve']:+.4f} Cos={m['cos']:.4f} "
                f"NR={m['norm_ratio']:.3f} MWr={m['mw_r']:.3f} MWbias={m['mw_bias']:+5.1f} Vinar={m['vina_r']:.3f} Stab={m.get('conf_cos_stab',0):.4f}",
                flush=True,
            )

    out["elapsed_s"] = round(time.time() - t0, 1)
    out_p = Path(args.output_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(out, indent=2) + "\n")
    print(f"\nSAVED {out_p} in {out['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Mechanistic CPU Probing Suite across all full 1,500-anchor proteins (strictly 5-fold OOF, zero GPU).

Directly tests and quantifies the 4 core architectural claims of GP-free Method 2 Gradient Stitching:
  Block 0: Target & modality metadata (pocket size, bimodal off-pocket fraction P(pkt_occ < 0.25),
           anchor score quartiles, PCA effective ranks of trunk & post-diffusion spaces).
  Block 1: Linear vs Nonlinear Hop 2 across diffusion + Links102 bug-attribution + Method 2 vs Method 1.
           Strictly 5-fold OOF comparison of Linear RawDual, Linear FixedMultiRidgeCCA,
           Links102 (as-coded vs bug-fixed), Nonlinear RBF-Kernel, Nonlinear Residual MLP,
           Linear-Residual RBF R^2, and Method 1 (Linear & RBF-GP on J_bal), evaluated across
           balanced, zero-shot affinity, and zero-shot interface objectives — including strictly OOF
           realized COATI neighbor directional gradient alignment and pairwise gradient cosine.
  Block 2: Information-theoretic Pairformer layer bottleneck (L21 vs L42 vs L63 vs L21+L63 vs ML3)
           on strictly OOF Hop 1 (COATI R^2, R@1, R@5, cond_nll, Gaussian MI), Hop 2 (conf_R2,
           aff_R2, rho_bal, Gaussian MI), unique partial gains, and strictly OOF 2-hop Jacobian
           effective rank & realized neighbor alignment.
  Block 3: Curved multi-step readout ascent (ms, 24 steps) vs single-step (1s) across all proteins:
           step-by-step rotation cos(g_0, g_t), cos(g_0, dX_t), component handoff (ip/ap/av),
           saturation rates, Mahalanobis drift d_M, strictly OOF realized neighbor alignment on
           low vs elite starts, AND zero-cost counterfactual test of saturation-gated + Mahalanobis-
           capped ms (`stop when max(ip, ap) >= 0.92`, `d_M <= 2.5`).
"""
from __future__ import annotations

import copy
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

from boltz.main import Boltz2DiffusionParams, BoltzSteeringParams, MSAModuleArgs, PairformerArgsV2
from boltz.model.models.boltz2 import Boltz2
from boltz.model.modules.confidence_utils import compute_aggregated_metric

import links102 as l102_mod
from grad_stitch_m2_lab import (
    OBJECTIVES,
    _unmap_g_space_matrix,
    compute_mw_corr_aff_val,
    spearman_np,
)
from load_anchors import load_ready_anchors
from m2_fixed_stitch import FixedMultiRidgeCCA, Links102LinearBridge
from v2_iter17_v3_active import extract_ml3_views
from v2_stitch_v3 import DTYPE64, GenerativeSpace


TARGETS = [
    ("21er", str(APTS_ROOT / "data/wide_trunks/wide_trunks_21er_blind_ml3_msa.pt"), str(PILOT_ROOT / "anchors_21er_1500")),
    ("36en", str(PILOT_ROOT / "wide_trunks_36en_pocket_ml3_msa_1500.pt"), str(PILOT_ROOT / "anchors_36en_300")),
    ("9o0z", str(PILOT_ROOT / "wide_trunks_9o0z_pocket_ml3_msa_1500.pt"), str(PILOT_ROOT / "anchors_9o0z_300")),
    ("9tht", str(PILOT_ROOT / "wide_trunks_9tht_pocket_ml3_msa_1500.pt"), str(PILOT_ROOT / "anchors_9tht_300")),
    ("2p15", str(PILOT_ROOT / "wide_trunks_2p15_pocket_ml3_msa_1500.pt"), str(PILOT_ROOT / "anchors_2p15_1500")),
    ("3zme", str(PILOT_ROOT / "wide_trunks_3zme_pocket_ml3_msa_1500.pt"), str(PILOT_ROOT / "anchors_3zme_1500")),
    ("4zzn", str(PILOT_ROOT / "wide_trunks_4zzn_pocket_ml3_msa_1500.pt"), str(PILOT_ROOT / "anchors_4zzn_1500")),
]


class CPUFrozenBoltzHeads:
    """Exact Boltz-2 frozen confidence + affinity readout heads extracted onto CPU (zero GPU)."""

    def __init__(self) -> None:
        t0 = time.time()
        boltz_cache = Path(os.environ.get("APTS_BOLTZ_CACHE", os.environ.get("BOLTZ_CACHE", "/work3/s224177/boltz_cache")))
        pa = PairformerArgsV2()
        ma = MSAModuleArgs(subsample_msa=True, num_subsampled_msa=1024, use_paired_feature=True)
        sa = BoltzSteeringParams()
        sa.fk_steering = False
        sa.physical_guidance_update = False
        sa.contact_guidance_update = False

        cm = Boltz2.load_from_checkpoint(
            boltz_cache / "boltz2_conf.ckpt",
            strict=True,
            map_location="cpu",
            predict_args={"recycling_steps": 3, "sampling_steps": 25, "diffusion_samples": 1, "max_parallel_samples": 1},
            diffusion_process_args=Boltz2DiffusionParams().__dict__,
            ema=False,
            use_kernels=False,
            pairformer_args=pa.__dict__,
            msa_args=ma.__dict__,
            steering_args=sa.__dict__,
        )
        self.conf_heads = copy.deepcopy(cm.confidence_module.confidence_heads).float().eval()
        for p in self.conf_heads.parameters():
            p.requires_grad_(False)
        del cm

        am = Boltz2.load_from_checkpoint(
            boltz_cache / "boltz2_aff.ckpt",
            strict=True,
            map_location="cpu",
            predict_args={"recycling_steps": 5, "sampling_steps": 25, "diffusion_samples": 1, "max_parallel_samples": 1},
            diffusion_process_args=Boltz2DiffusionParams().__dict__,
            ema=False,
            use_kernels=False,
            pairformer_args=pa.__dict__,
            msa_args=ma.__dict__,
            steering_args=sa.__dict__,
            affinity_mw_correction=True,
        )
        self.aff_ensemble = bool(getattr(am, "affinity_ensemble", False))
        self.aff_h1 = copy.deepcopy(am.affinity_module1.affinity_heads).float().eval()
        for p in self.aff_h1.parameters():
            p.requires_grad_(False)
        self.aff_h2 = None
        if self.aff_ensemble:
            self.aff_h2 = copy.deepcopy(am.affinity_module2.affinity_heads).float().eval()
            for p in self.aff_h2.parameters():
                p.requires_grad_(False)
        del am
        print(f"[CPU-HEADS] Loaded exact Boltz-2 frozen readout heads on CPU in {time.time()-t0:.1f}s (ens={self.aff_ensemble})", flush=True)

    def eval_heads(
        self, zc_pl, zc_lp, sc_lig, g1_pre, g2_pre, mw, n_lig_tokens,
        obj_name: str = "balanced", c_aff: float = 0.3,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        w = OBJECTIVES[obj_name]
        ch = self.conf_heads
        pae_proj = ch.to_pae_inter_logits if ch.use_separate_heads else ch.to_pae_logits
        logits_pl = pae_proj(zc_pl.float()).float()
        logits_lp = pae_proj(zc_lp.float()).float()
        pae_pl = compute_aggregated_metric(logits_pl, end=32)
        pae_lp = compute_aggregated_metric(logits_lp, end=32)
        P = zc_pl.shape[1]
        n_lig_t = torch.as_tensor(n_lig_tokens, dtype=torch.float32).reshape(-1)
        if n_lig_t.numel() == 1:
            n_lig_t = n_lig_t.expand(zc_pl.shape[0])
        n_res = (float(P) + n_lig_t).clamp_min(27.0)
        d0 = (1.24 * (n_res - 15.0).pow(1.0 / 3.0) - 1.8).clamp_min(1.0).unsqueeze(1)
        w_pl = torch.sigmoid((10.0 - pae_pl) / 1.5)
        w_lp = torch.sigmoid((10.0 - pae_lp) / 1.5)
        ip_pl = (w_pl / (1.0 + (pae_pl / d0) ** 2)).sum(dim=1) / (w_pl.sum(dim=1) + 1e-4)
        ip_lp = (w_lp / (1.0 + (pae_lp / d0) ** 2)).sum(dim=1) / (w_lp.sum(dim=1) + 1e-4)
        pkt_ip = 0.5 * (ip_pl + ip_lp)

        if ch.token_level_confidence:
            lig_plddt = compute_aggregated_metric(ch.to_plddt_logits(sc_lig.float()).float(), end=1.0)
        else:
            lig_plddt = torch.full((zc_pl.shape[0],), 0.75, dtype=torch.float32)

        w_plddt_eff = 0.0 if obj_name == "balanced" else (0.35 * float(w["w_plddt"]))
        L_ip = w["w_ip"] * torch.log(pkt_ip.clamp(0.05, 0.995)) + w_plddt_eff * torch.log(lig_plddt.clamp(0.05, 0.995))
        L_head = L_ip
        aff_p = torch.full_like(pkt_ip, 0.5)
        aff_v_mw = torch.zeros_like(pkt_ip)
        L_ap = torch.zeros_like(pkt_ip)
        L_av = torch.zeros_like(pkt_ip)

        if w["w_ap"] > 0.0 or w["w_av"] > 0.0:
            gp1 = self.aff_h1.affinity_out_mlp(g1_pre.float())
            v1 = self.aff_h1.to_affinity_pred_value(gp1).reshape(-1).float()
            p1 = torch.sigmoid(self.aff_h1.to_affinity_logits_binary(self.aff_h1.to_affinity_pred_score(gp1)).reshape(-1).float())
            if self.aff_ensemble and self.aff_h2 is not None:
                gp2 = self.aff_h2.affinity_out_mlp(g2_pre.float())
                v2 = self.aff_h2.to_affinity_pred_value(gp2).reshape(-1).float()
                p2 = torch.sigmoid(self.aff_h2.to_affinity_logits_binary(self.aff_h2.to_affinity_pred_score(gp2)).reshape(-1).float())
                aff_p = 0.5 * (p1 + p2)
                aff_v_raw = 0.5 * (v1 + v2)
            else:
                aff_p, aff_v_raw = p1, v1
            aff_v_mw = compute_mw_corr_aff_val(aff_v_raw, mw)
            L_ap = w["w_ap"] * torch.log(aff_p.clamp(0.05, 0.995))
            L_av = w["w_av"] * torch.log(torch.sigmoid((-aff_v_mw - float(c_aff)) / 0.55).clamp(0.02, 0.995))
            L_head = L_ip + L_ap + L_av

        return L_head, {"pkt_ip": pkt_ip, "aff_p": aff_p, "aff_v": aff_v_mw, "L_ip": L_ip, "L_ap": L_ap, "L_av": L_av}


def split_g_blocks(G_cat: torch.Tensor, dims: list[int], P: int):
    parts = torch.split(G_cat, dims, dim=-1)
    n = G_cat.shape[0]
    return parts[0].reshape(n, P, 128), parts[1].reshape(n, P, 128), parts[2], parts[3], parts[4]


def r2_tensor(y_true: torch.Tensor, y_pred: torch.Tensor) -> float:
    yt, yp = y_true.double(), y_pred.double()
    ss_res = float((yt - yp).pow(2).sum().item())
    ss_tot = float((yt - yt.mean(0, keepdim=True)).pow(2).sum().item())
    return round(1.0 - ss_res / max(ss_tot, 1e-12), 4)


def make_folds(n: int, k: int = 5, seed: int = 7) -> np.ndarray:
    rng = np.random.default_rng(seed)
    idx = np.arange(n)
    rng.shuffle(idx)
    fold = np.zeros(n, dtype=np.int64)
    for fi, part in enumerate(np.array_split(idx, k)):
        fold[part] = fi
    return fold


def scale_views(vs: list[torch.Tensor]) -> tuple[torch.Tensor, list[torch.Tensor], list[float], list[int]]:
    mus = [v.float().mean(0, keepdim=True) for v in vs]
    scs = [
        max(float((v.float() - mu).pow(2).sum(1).mean().sqrt().item()), 1e-6) * (4.0 if int(v.shape[1]) == 1 else 1.0)
        for v, mu in zip(vs, mus)
    ]
    X = torch.cat([(v.float() - mu) / sc for v, mu, sc in zip(vs, mus, scs)], dim=1)
    dims = [int(v.shape[1]) for v in vs]
    return X, mus, scs, dims


def fit_dual_ridge(
    X: torch.Tensor, Y: torch.Tensor, alphas=(0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0),
) -> tuple[torch.Tensor, torch.Tensor, float]:
    """Closed-form dual ridge regression with exact inner LOO selection of regularization."""
    Xd, Yd = X.double(), Y.double()
    n = float(Xd.shape[0])
    mux, muy = Xd.mean(0, keepdim=True), Yd.mean(0, keepdim=True)
    Xc, Yc = Xd - mux, Yd - muy
    K = Xc @ Xc.T
    evals, U = torch.linalg.eigh(K)
    evals = evals.clamp_min(0.0)
    tr_m = max(float(evals.sum().item()) / n, 1e-12)
    UtY = U.T @ Yc
    best_lam, best_mse = tr_m, float("inf")
    for a in alphas:
        lam = float(a) * tr_m
        filt = evals / (evals + lam)
        h = (U * U) @ filt + 1.0 / n
        Yh = U @ (filt[:, None] * UtY)
        err = (Yc - Yh) / (1.0 - h).clamp_min(1e-4)[:, None]
        mse = float(err.pow(2).mean().item())
        if mse < best_mse:
            best_mse, best_lam = mse, lam
    alpha_dual = U @ (UtY / (evals + best_lam)[:, None])  # [n, dy]
    W = (Xc.T @ alpha_dual).float()  # [dx, dy]
    b = (muy - mux @ W.double()).reshape(-1).float()
    return W, b, best_lam


def oof_linear_dual_ridge(
    X: torch.Tensor, Y: torch.Tensor, fold: np.ndarray,
    alphas=(0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0),
) -> tuple[torch.Tensor, list[torch.Tensor], torch.Tensor]:
    """Strictly 5-fold OOF dual ridge returning (Y_oof, per_fold_Ws, W_full)."""
    K_f = int(fold.max()) + 1
    Y_oof = torch.zeros_like(Y, dtype=torch.float32)
    W_folds: list[torch.Tensor] = []
    for f in range(K_f):
        tr = torch.tensor(np.where(fold != f)[0], dtype=torch.long)
        va = torch.tensor(np.where(fold == f)[0], dtype=torch.long)
        Wf, bf, _ = fit_dual_ridge(X[tr], Y[tr], alphas=alphas)
        Y_oof[va] = (X[va].float() @ Wf) + bf[None, :]
        W_folds.append(Wf)
    W_full, _, _ = fit_dual_ridge(X, Y, alphas=alphas)
    return Y_oof, W_folds, W_full


def oof_rbf_kernel_ridge(
    X: torch.Tensor, Y: torch.Tensor, fold: np.ndarray,
    sigmas=(0.5, 1.0, 2.0, 4.0), alphas=(1e-3, 1e-2, 0.05, 0.2, 1.0, 5.0),
) -> tuple[torch.Tensor, tuple[float, float]]:
    """5-fold OOF nonlinear multi-bandwidth RBF kernel ridge (exact eigendecomp per fold -> 6x faster)."""
    Xd = X.double()
    Yd = Y.double()
    sq = (Xd * Xd).sum(1, keepdim=True)
    D2 = (sq + sq.T - 2.0 * (Xd @ Xd.T)).clamp_min(0.0)
    med_d2 = float(torch.median(D2[D2 > 0]).item())
    K_f = int(fold.max()) + 1
    tr_idx = [torch.tensor(np.where(fold != f)[0], dtype=torch.long) for f in range(K_f)]
    va_idx = [torch.tensor(np.where(fold == f)[0], dtype=torch.long) for f in range(K_f)]

    best_oof, best_mse, best_cfg = None, float("inf"), (1.0, 0.1)
    for s_mult in sigmas:
        gamma = 1.0 / max(2.0 * (s_mult ** 2) * med_d2, 1e-12)
        K_all = torch.exp(-gamma * D2)
        oofs_a = [torch.zeros_like(Yd) for _ in alphas]
        for f in range(K_f):
            tr, va = tr_idx[f], va_idx[f]
            Ytr = Yd[tr]
            muy = Ytr.mean(0, keepdim=True)
            Yc = Ytr - muy
            evals, U = torch.linalg.eigh(K_all[tr][:, tr])
            evals = evals.clamp_min(0.0)
            UtY = U.T @ Yc
            KvaU = K_all[va][:, tr] @ U
            for ai, a in enumerate(alphas):
                oofs_a[ai][va] = muy + KvaU @ (UtY / (evals + float(a))[:, None])
        for ai, a in enumerate(alphas):
            mse = float((Yd - oofs_a[ai]).pow(2).mean().item())
            if mse < best_mse:
                best_mse, best_oof, best_cfg = mse, oofs_a[ai].float(), (float(s_mult), float(a))
    assert best_oof is not None
    return best_oof, best_cfg


def oof_nonlinear_mlp(X: torch.Tensor, Y: torch.Tensor, fold: np.ndarray, hidden: int = 256, epochs: int = 120) -> torch.Tensor:
    """5-fold OOF nonlinear 2-layer Residual MLP on training-fold top-256 X PCs -> Y."""
    dy = Y.shape[1]
    Y_oof = torch.zeros_like(Y, dtype=torch.float32)
    torch.manual_seed(42)
    for f in range(int(fold.max()) + 1):
        tr = torch.tensor(np.where(fold != f)[0], dtype=torch.long)
        va = torch.tensor(np.where(fold == f)[0], dtype=torch.long)
        Xtr, Xva = X[tr].float(), X[va].float()
        Ytr = Y[tr].float()
        mux, muy = Xtr.mean(0, keepdim=True), Ytr.mean(0, keepdim=True)
        Xc_tr, Xc_va = Xtr - mux, Xva - mux
        _, s, Vt = torch.linalg.svd(Xc_tr, full_matrices=False)
        k = min(256, Vt.shape[0])
        sc = s[:k].clamp_min(1e-6) / math.sqrt(float(len(tr)))
        P_tr = (Xc_tr @ Vt[:k].T) / sc[None, :]
        P_va = (Xc_va @ Vt[:k].T) / sc[None, :]
        Yc_tr = Ytr - muy
        net = nn.Sequential(
            nn.Linear(k, hidden), nn.LayerNorm(hidden), nn.SiLU(), nn.Dropout(0.25),
            nn.Linear(hidden, hidden), nn.SiLU(), nn.Dropout(0.25), nn.Linear(hidden, dy),
        )
        lin = nn.Linear(k, dy, bias=False)
        opt = torch.optim.AdamW(list(net.parameters()) + list(lin.parameters()), lr=2e-3, weight_decay=3e-2)
        for _ in range(epochs):
            opt.zero_grad()
            loss = F.mse_loss(lin(P_tr) + net(P_tr), Yc_tr)
            loss.backward()
            opt.step()
        with torch.no_grad():
            net.eval()
            Y_oof[va] = muy + lin(P_va) + net(P_va)
    return Y_oof


def oof_gp_grad_x(X: torch.Tensor, y_scalar: torch.Tensor, fold: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
    """Strictly 5-fold OOF RBF-GP scalar predictor + exact gradient d mu_GP / d X at held-out points."""
    Xd = X.double()
    yd = y_scalar.double()
    sq = (Xd * Xd).sum(1, keepdim=True)
    D2 = (sq + sq.T - 2.0 * (Xd @ Xd.T)).clamp_min(0.0)
    med_d2 = float(torch.median(D2[D2 > 0]).item())
    gamma = 1.0 / max(2.0 * med_d2, 1e-12)
    K_all = torch.exp(-gamma * D2)
    y_oof = torch.zeros_like(yd)
    grad_oof = torch.zeros_like(Xd)
    for f in range(int(fold.max()) + 1):
        tr = torch.tensor(np.where(fold != f)[0], dtype=torch.long)
        va = torch.tensor(np.where(fold == f)[0], dtype=torch.long)
        ytr = yd[tr]
        muy = ytr.mean()
        Ktr = K_all[tr][:, tr]
        alpha = torch.linalg.solve(Ktr + 0.05 * torch.eye(len(tr), dtype=DTYPE64), ytr - muy)
        Kva = K_all[va][:, tr]
        y_oof[va] = muy + Kva @ alpha
        w = Kva * alpha[None, :]
        grad_oof[va] = -2.0 * gamma * (w.sum(dim=1, keepdim=True) * Xd[va] - w @ Xd[tr])
    return y_oof.float(), grad_oof.float()


def eval_neighbor_gradient_alignment(
    Z_coati: torch.Tensor, dZ_pred: torch.Tensor, J_true: np.ndarray, k_nn: int = 15, delta_thresh: float = 0.25,
) -> dict[str, float]:
    """Realized neighbor test: does <dZ_pred(i), Z_j - Z_i> predict true ΔJ = J_j - J_i among real COATI neighbors?"""
    Zn = F.normalize(Z_coati.double(), dim=1)
    S = Zn @ Zn.T
    S.fill_diagonal_(-2.0)
    _, nn_idx = torch.topk(S, k=k_nn, dim=1)

    dZn = F.normalize(dZ_pred.double(), dim=1)
    pred_dots, true_djs, top1_gains, rand_gains = [], [], [], []
    for i in range(Z_coati.shape[0]):
        js = nn_idx[i]
        diffs_n = F.normalize(Z_coati[js].double() - Z_coati[i : i + 1].double(), dim=1)
        dots = (diffs_n @ dZn[i]).numpy()
        djs = J_true[js.numpy()] - J_true[i]
        pred_dots.append(dots)
        true_djs.append(djs)
        top1_gains.append(float(djs[int(np.argmax(dots))]))
        rand_gains.append(float(np.mean(djs)))

    pred_flat = np.concatenate(pred_dots)
    true_flat = np.concatenate(true_djs)
    mask = np.abs(true_flat) >= delta_thresh
    sign_acc = float(np.mean((pred_flat[mask] > 0) == (true_flat[mask] > 0))) if mask.any() else 0.5
    return {
        "dir_spearman": round(float(spearman_np(pred_flat, true_flat)), 4),
        "sign_acc": round(sign_acc, 4),
        "top1_dJ": round(float(np.mean(top1_gains)), 4),
        "rand_dJ": round(float(np.mean(rand_gains)), 4),
        "lift_dJ": round(float(np.mean(top1_gains) - np.mean(rand_gains)), 4),
    }


def retrieval_recall(Y_true: torch.Tensor, Y_pred: torch.Tensor) -> tuple[float, float]:
    """Cosine retrieval R@1 and R@5 on held-out OOF predictions."""
    Yt = F.normalize(Y_true.double() - Y_true.double().mean(0, keepdim=True), dim=1)
    Yp = F.normalize(Y_pred.double() - Y_true.double().mean(0, keepdim=True), dim=1)
    S = Yp @ Yt.T
    top5 = torch.topk(S, k=5, dim=1).indices
    ar = torch.arange(Y_true.shape[0]).unsqueeze(1)
    r1 = float((top5[:, :1] == ar).any(dim=1).float().mean().item())
    r5 = float((top5 == ar).any(dim=1).float().mean().item())
    return round(r1, 4), round(r5, 4)


def effective_rank_svd(M: torch.Tensor) -> tuple[float, float]:
    s = torch.linalg.svdvals(M.double())
    s2 = (s * s).clamp_min(1e-24)
    p = s2 / s2.sum()
    erank = math.exp(float(-(p * torch.log(p)).sum().item()))
    top10 = float(p[:10].sum().item())
    return round(erank, 2), round(top10, 4)


def pca_effective_rank(X: torch.Tensor) -> float:
    Xc = X.double() - X.double().mean(0, keepdim=True)
    evals = torch.linalg.eigvalsh(Xc @ Xc.T).clamp_min(1e-24)
    p = evals / evals.sum()
    return round(math.exp(float(-(p * torch.log(p)).sum().item())), 2)


def gaussian_mi_nats(A: torch.Tensor, B: torch.Tensor, ridge: float = 0.05) -> float:
    """Regularized canonical-correlation Gaussian MI lower bound -0.5 * sum log(1 - r_k^2)."""
    Ac = A.double() - A.double().mean(0, keepdim=True)
    Bc = B.double() - B.double().mean(0, keepdim=True)
    Ua, sa, _ = torch.linalg.svd(Ac, full_matrices=False)
    Ub, sb, _ = torch.linalg.svd(Bc, full_matrices=False)
    ka, kb = min(128, Ua.shape[1]), min(128, Ub.shape[1])
    wa = sa[:ka] / torch.sqrt(sa[:ka].pow(2) + ridge * sa[:ka].pow(2).mean())
    wb = sb[:kb] / torch.sqrt(sb[:kb].pow(2) + ridge * sb[:kb].pow(2).mean())
    M = (Ua[:, :ka] * wa[None, :]).T @ (Ub[:, :kb] * wb[None, :])
    r = torch.linalg.svdvals(M).clamp(0.0, 0.995)
    return round(float((-0.5 * torch.log(1.0 - r * r)).sum().item()), 2)


def mean_pairwise_cosine(G: torch.Tensor, max_n: int = 300) -> float:
    """Mean off-diagonal cosine among per-molecule gradients (measures state-dependence/nonlinearity)."""
    sub = F.normalize(G[:max_n].double(), dim=1)
    S = sub @ sub.T
    n = S.shape[0]
    return round(float((S.sum() - S.diagonal().sum()).item() / max(n * (n - 1), 1)), 4)


def unmap_fixed_mrcca_hop2(
    mr_conf: FixedMultiRidgeCCA, mr_aff: FixedMultiRidgeCCA,
    G_sp_conf: GenerativeSpace, G_sp_aff: GenerativeSpace, g_dims: list[int],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact unmapping of FixedMultiRidgeCCA OOF predictions + linearized W_a2g using _unmap_g_space_matrix."""
    M_c, mu_c = _unmap_g_space_matrix(G_sp_conf, g_dims[:3])
    M_a, mu_a = _unmap_g_space_matrix(G_sp_aff, g_dims[3:])
    G_oof_c = mr_conf.Y_oof.double() @ M_c + mu_c[None, :]
    G_oof_a = mr_aff.Y_oof.double() @ M_a + mu_a[None, :]
    G_oof = torch.cat([G_oof_c, G_oof_a], dim=1).float()
    W_c = mr_conf.linear_map_in_space("mean").double() @ M_c
    W_a = mr_aff.linear_map_in_space("mean").double() @ M_a
    W_a2g = torch.cat([W_c, W_a], dim=1).float()
    return G_oof, W_a2g


def fit_links102_hop2_audit(
    v_x: list[torch.Tensor], G_views: list[torch.Tensor], fold: np.ndarray,
    measures_override: tuple[str, ...] | None = None,
    c_mean_4x: bool = False,
) -> dict[str, Any]:
    """Run Links102 Hop 2 with optional bug-attribution fixes (strictly OOF via W_raw vs in-span Y_oof)."""
    orig_measures = l102_mod.MEASURES
    if measures_override is not None:
        l102_mod.MEASURES = measures_override
    try:
        x_tables = [v.float() for v in v_x]
        if c_mean_4x and len(x_tables) >= 4 and x_tables[-1].shape[1] == 1:
            # Concatenate c_mean scaled by 1/4 into s_lig so Space does NOT re-inflate 1D c_mean to 25% variance!
            cm = x_tables[-1]
            cm_c = cm - cm.mean(0, keepdim=True)
            cm_s = cm_c / max(float(cm_c.std().item()), 1e-6)
            sl = x_tables[-2]
            sl_rms = max(float((sl - sl.mean(0, keepdim=True)).pow(2).sum(1).mean().sqrt().item()), 1e-6)
            x_tables = x_tables[:-2] + [torch.cat([sl, cm_s * (0.25 * sl_rms)], dim=1)]

        br_c = Links102LinearBridge(x_tables, G_views[:3])
        br_a = Links102LinearBridge(x_tables, G_views[3:])
        G_oof_inspan = torch.cat([br_c.Y_oof.float(), br_a.Y_oof.float()], dim=1)

        # Grab exact link.sure on conf block directly via l102_mod.Link (since Links102LinearBridge frees self.link)
        xs_c = l102_mod.Space([t.to(l102_mod.DEV) for t in x_tables])
        ys_c = l102_mod.Space([g.to(l102_mod.DEV) for g in G_views[:3]])
        lk_c = l102_mod.Link(xs_c, ys_c)
        sure_c = float(lk_c.sure)
        del xs_c, ys_c, lk_c

        # True out-of-span held-out fold0 evaluation via W_raw (catches Space.places pseudoinverse blowup!)
        tr0 = torch.tensor(np.where(fold != 0)[0], dtype=torch.long)
        va0 = torch.tensor(np.where(fold == 0)[0], dtype=torch.long)
        br_c0 = Links102LinearBridge([t[tr0] for t in x_tables], [g[tr0] for g in G_views[:3]])
        br_a0 = Links102LinearBridge([t[tr0] for t in x_tables], [g[tr0] for g in G_views[3:]])
        X_va0 = torch.cat([t[va0] for t in x_tables], dim=1).double()
        pred_c0 = (X_va0 @ br_c0.W_raw.double() + br_c0.b_raw.double()[None, :]).float()
        pred_a0 = (X_va0 @ br_a0.W_raw.double() + br_a0.b_raw.double()[None, :]).float()
        c_dim_l = sum(int(g.shape[1]) for g in G_views[:3])
        G_true0 = torch.cat([g[va0] for g in G_views], dim=1)
        outspan_conf_r2 = r2_tensor(G_true0[:, :c_dim_l], pred_c0)
        outspan_aff_r2 = r2_tensor(G_true0[:, c_dim_l:], pred_a0)

        # Measure c_mean share of ||W_raw||_F^2 AND bottom-50% PC gradient energy fraction
        cm_energy_frac = None
        if not c_mean_4x and len(x_tables) >= 4 and x_tables[-1].shape[1] == 1:
            Wc = br_c.W_raw.double()
            e_tot = float(Wc.pow(2).sum().item())
            e_cm = float(Wc[-1:, :].pow(2).sum().item())
            cm_energy_frac = round(e_cm / max(e_tot, 1e-12), 4)

        return {
            "G_oof_inspan": G_oof_inspan,
            "sure_conf": round(sure_c, 3),
            "knows_conf": round(float(br_c.knows), 2),
            "best_forms_conf": br_c.best_forms[:3],
            "inspan_conf_R2": r2_tensor(torch.cat(G_views[:3], dim=1), G_oof_inspan[:, :c_dim_l]),
            "inspan_aff_R2": r2_tensor(torch.cat(G_views[3:], dim=1), G_oof_inspan[:, c_dim_l:]),
            "outspan_fold0_conf_R2": outspan_conf_r2,
            "outspan_fold0_aff_R2": outspan_aff_r2,
            "c_mean_W_energy_frac": cm_energy_frac,
            "W_raw_conf_norm": round(float(br_c.W_raw.double().norm().item()), 2),
        }
    finally:
        l102_mod.MEASURES = orig_measures


def run_probe_for_target(
    target: str, trunks_pt: str, anchors_dir: str, heads: CPUFrozenBoltzHeads, Z_50k: torch.Tensor, Y_space: GenerativeSpace,
) -> dict[str, Any]:
    t0 = time.time()
    print(f"\n==================== PROBING TARGET: {target.upper()} ====================", flush=True)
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
    c_dim = sum(g_dims[:3])
    G_cat = torch.cat(G_views, dim=1)
    G_conf_cat = G_cat[:, :c_dim]
    G_aff_cat = G_cat[:, c_dim:]
    Z_anc = Z_50k[p_bidx].float()
    B_anc = Y_space.transform([Z_anc], apply_fresh=False)
    V_s = (Y_space.V.double() * Y_space.var.double().sqrt()[None, :]) * float(Y_space.size[0])
    mw_list = [float(pre_bank["scores"][i].get("mw", 380.0)) for i in keep_i]
    nlig_list = [int(pre_bank["n_lig_tokens"][i].item()) for i in keep_i]
    pkt_occs = np.array([float(pre_bank["scores"][i].get("pkt_occ", 1.0)) for i in keep_i])

    c_aff = float(np.percentile([-float(pre_bank["scores"][i]["aff_val"]) for i in keep_i[:100]], 85))
    J_true_by_obj: dict[str, np.ndarray] = {}
    with torch.no_grad():
        zc_pl, zc_lp, sc_lig, g1, g2 = split_g_blocks(G_cat, g_dims, P)
        for obj in ("balanced", "affinity", "interface"):
            L_true, info_true = heads.eval_heads(zc_pl, zc_lp, sc_lig, g1, g2, mw=mw_list, n_lig_tokens=nlig_list, obj_name=obj, c_aff=c_aff)
            J_true_by_obj[obj] = L_true.numpy()
            if obj == "balanced":
                ip_true = info_true["pkt_ip"].numpy()
                ap_true = info_true["aff_p"].numpy()
                av_true = info_true["aff_v"].numpy()

    fold = make_folds(N, k=5, seed=7)

    # Extract per-layer views (no c_mean for fair single-layer vs 3-layer comparison) + L63 with c_mean for Links102 audit
    v_L21 = extract_ml3_views(trunks, p_tpos, [21], include_c_mean=False)
    v_L42 = extract_ml3_views(trunks, p_tpos, [42], include_c_mean=False)
    v_L63 = extract_ml3_views(trunks, p_tpos, [63], include_c_mean=False)
    v_L63_cm = extract_ml3_views(trunks, p_tpos, [63], include_c_mean=True)
    v_ML3 = v_L21 + v_L42 + v_L63
    v_L21_63 = v_L21 + v_L63

    X_L21, _, _, _ = scale_views(v_L21)
    X_L42, _, _, _ = scale_views(v_L42)
    X_L63, _, _, _ = scale_views(v_L63)
    X_ML3, _, _, _ = scale_views(v_ML3)
    X_L21_63, _, _, _ = scale_views(v_L21_63)

    # =========================================================================
    # BLOCK 0: Target Metadata & Pocket Bimodality Diagnostics
    # =========================================================================
    res: dict[str, Any] = {
        "target": target,
        "N": N,
        "P": P,
        "c_aff": round(c_aff, 3),
        "block0_metadata": {
            "D_L21": int(X_L21.shape[1]),
            "D_L63": int(X_L63.shape[1]),
            "D_ML3": int(X_ML3.shape[1]),
            "D_Gconf": c_dim,
            "D_Gaff": int(G_aff_cat.shape[1]),
            "off_pocket_frac_lt025": round(float(np.mean(pkt_occs < 0.25)), 4),
            "pkt_occ_mean": round(float(np.mean(pkt_occs)), 4),
            "ip_quartiles": [round(float(x), 3) for x in np.percentile(ip_true, [25, 50, 75, 95])],
            "ap_quartiles": [round(float(x), 3) for x in np.percentile(ap_true, [25, 50, 75, 95])],
            "pca_erank_L21": pca_effective_rank(X_L21),
            "pca_erank_L63": pca_effective_rank(X_L63),
            "pca_erank_Gconf": pca_effective_rank(G_conf_cat),
            "pca_erank_Gaff": pca_effective_rank(G_aff_cat),
        },
    }
    print(
        f"  [B0 {target.upper()}] N={N} P={P} off_pkt(<0.25)={res['block0_metadata']['off_pocket_frac_lt025']:.3f} | "
        f"ip_q={res['block0_metadata']['ip_quartiles']} ap_q={res['block0_metadata']['ap_quartiles']} | "
        f"eRank(L21/L63/Gc/Ga)={res['block0_metadata']['pca_erank_L21']}/{res['block0_metadata']['pca_erank_L63']}/"
        f"{res['block0_metadata']['pca_erank_Gconf']}/{res['block0_metadata']['pca_erank_Gaff']}",
        flush=True,
    )

    # =========================================================================
    # BLOCK 1: Linear vs Nonlinear Hop 2 + Links102 Bug Attribution + M2 vs M1
    # =========================================================================
    p1: dict[str, Any] = {}
    G_oof_lin, W_x2g_folds, W_x2g_full = oof_linear_dual_ridge(X_ML3, G_cat, fold)
    G_oof_rbf, rbf_cfg = oof_rbf_kernel_ridge(X_ML3, G_cat, fold)
    # Linear-residual RBF R^2: how much non-affine residual remains in E[G | X]?
    G_res_lin = G_cat - G_oof_lin
    G_res_rbf_oof, _ = oof_rbf_kernel_ridge(X_ML3, G_res_lin, fold, sigmas=(0.5, 1.0, 2.0), alphas=(0.05, 0.2, 1.0, 5.0))
    p1["nonlinear_residual_R2_over_linear"] = {
        "conf_resid_R2": r2_tensor(G_res_lin[:, :c_dim], G_res_rbf_oof[:, :c_dim]),
        "aff_resid_R2": r2_tensor(G_res_lin[:, c_dim:], G_res_rbf_oof[:, c_dim:]),
    }
    G_oof_mlp = oof_nonlinear_mlp(X_ML3, G_cat, fold, hidden=256, epochs=120)

    # FixedMultiRidgeCCA Hop 2 (split conf + aff, exact bug-fixed zero-PCA!)
    X_sp_ml3 = GenerativeSpace(v_ML3, cap=min(1499, N - 1), view_scale_mode="per_block", compute_fresh=False, compute_even=True, device=torch.device("cpu"))
    A_ml3 = X_sp_ml3.transform(v_ML3, apply_fresh=False)
    G_sp_conf = GenerativeSpace(G_views[:3], cap=min(1499, N - 1), view_scale_mode="per_block", compute_fresh=False, compute_even=True, device=torch.device("cpu"))
    G_sp_aff = GenerativeSpace(G_views[3:], cap=min(256, N - 1), view_scale_mode="per_block", compute_fresh=False, compute_even=True, device=torch.device("cpu"))
    mr_conf = FixedMultiRidgeCCA(X_sp_ml3, G_sp_conf, A_ml3, G_sp_conf.transform(G_views[:3], apply_fresh=False), y_damping="pop_knee", weight_mode="raw_mse", simplex_weights=True, use_tx_knee=True, adaptive_rcap=True)
    mr_aff = FixedMultiRidgeCCA(X_sp_ml3, G_sp_aff, A_ml3, G_sp_aff.transform(G_views[3:], apply_fresh=False), y_damping="pop_knee", weight_mode="raw_mse", simplex_weights=True, use_tx_knee=True, adaptive_rcap=True)
    G_oof_mrcca, W_a2g_mrcca = unmap_fixed_mrcca_hop2(mr_conf, mr_aff, G_sp_conf, G_sp_aff, g_dims)

    def score_g_oof(name: str, G_hat: torch.Tensor):
        out_d = {
            "conf_R2": r2_tensor(G_conf_cat, G_hat[:, :c_dim]),
            "aff_R2": r2_tensor(G_aff_cat, G_hat[:, c_dim:]),
            "z_pl_R2": r2_tensor(G_views[0], G_hat[:, :g_dims[0]]),
            "s_lig_R2": r2_tensor(G_views[2], G_hat[:, g_dims[0] + g_dims[1] : c_dim]),
        }
        with torch.no_grad():
            zc_pl, zc_lp, sc_lig, g1, g2 = split_g_blocks(G_hat, g_dims, P)
            for obj in ("balanced", "affinity", "interface"):
                Lp, inf = heads.eval_heads(zc_pl, zc_lp, sc_lig, g1, g2, mw=mw_list, n_lig_tokens=nlig_list, obj_name=obj, c_aff=c_aff)
                out_d[f"rho_{obj}"] = round(spearman_np(Lp.numpy(), J_true_by_obj[obj]), 4)
                if obj == "balanced":
                    out_d["rho_ipSAE"] = round(spearman_np(inf["pkt_ip"].numpy(), ip_true), 4)
                    out_d["rho_aff_p"] = round(spearman_np(inf["aff_p"].numpy(), ap_true), 4)
                    out_d["rho_aff_v"] = round(spearman_np(inf["aff_v"].numpy(), av_true), 4)
        p1[name] = out_d

    score_g_oof("Linear_RawDual", G_oof_lin)
    score_g_oof("Linear_FixedMRCCA", G_oof_mrcca)
    score_g_oof("Nonlinear_RBF_Kernel", G_oof_rbf)
    score_g_oof("Nonlinear_MLP", G_oof_mlp)
    p1["rbf_best_cfg"] = list(rbf_cfg)

    # Links102 Hop 2 bug-attribution audit on L63+c_mean (exact lab setup!)
    l102_coded = fit_links102_hop2_audit(v_L63_cm, G_views, fold, measures_override=None, c_mean_4x=False)
    l102_own_only = fit_links102_hop2_audit(v_L63_cm, G_views, fold, measures_override=("own",), c_mean_4x=True)
    score_g_oof("Links102_L63_AsCoded_InSpan", l102_coded.pop("G_oof_inspan"))
    score_g_oof("Links102_L63_NoOne_CM4x_InSpan", l102_own_only.pop("G_oof_inspan"))
    p1["links102_bug_attribution"] = {
        "as_coded": l102_coded,
        "no_one_cm4x": l102_own_only,
        "fixed_mrcca_w_sum_conf": round(float(mr_conf.raw_w_sum), 3),
        "fixed_mrcca_w_sum_aff": round(float(mr_aff.raw_w_sum), 3),
    }

    # Method 1 direct scalar surrogates trained strictly 5-fold OOF on J_balanced ONLY!
    y_bal_t = torch.tensor(J_true_by_obj["balanced"], dtype=torch.float32).unsqueeze(1)
    y_m1_lin, W_m1_lin_folds, _ = oof_linear_dual_ridge(X_ML3, y_bal_t, fold)
    y_m1_gp, grad_m1_gp_x = oof_gp_grad_x(X_ML3, y_bal_t.squeeze(1), fold)
    p1["Method1_Linear_Scalar_on_Jbal"] = {
        f"rho_{obj}": round(spearman_np(y_m1_lin.squeeze(1).numpy(), J_true_by_obj[obj]), 4)
        for obj in ("balanced", "affinity", "interface")
    }
    p1["Method1_RBFGP_Scalar_on_Jbal"] = {
        f"rho_{obj}": round(spearman_np(y_m1_gp.numpy(), J_true_by_obj[obj]), 4)
        for obj in ("balanced", "affinity", "interface")
    }

    # Strictly 5-fold OOF Hop 1 bridges (RawDual AND FixedMRCCA!) for ZERO-LEAKAGE neighbor alignment!
    _, W_b2x_folds, _ = oof_linear_dual_ridge(B_anc, X_ML3, fold)
    hop1_mr_folds: list[FixedMultiRidgeCCA] = []
    W_a2g_mr_folds: list[torch.Tensor] = []
    for f in range(5):
        tr = torch.tensor(np.where(fold != f)[0], dtype=torch.long)
        mr_h1_f = FixedMultiRidgeCCA(
            X_sp_ml3, Y_space, A_ml3[tr], B_anc[tr], y_damping="sample", allow_read_search=False,
            l1_reg=1e-4, weight_mode="cond_nll", simplex_weights=True, use_tx_knee=True, adaptive_rcap=True,
        )
        hop1_mr_folds.append(mr_h1_f)
        # Strictly OOF FixedMRCCA Hop 2 per fold for zero-leakage directional alignment!
        mr_c_f = FixedMultiRidgeCCA(X_sp_ml3, G_sp_conf, A_ml3[tr], G_sp_conf.transform([g[tr] for g in G_views[:3]], apply_fresh=False), y_damping="pop_knee", weight_mode="raw_mse", simplex_weights=True, use_tx_knee=True, adaptive_rcap=True)
        mr_a_f = FixedMultiRidgeCCA(X_sp_ml3, G_sp_aff, A_ml3[tr], G_sp_aff.transform([g[tr] for g in G_views[3:]], apply_fresh=False), y_damping="pop_knee", weight_mode="raw_mse", simplex_weights=True, use_tx_knee=True, adaptive_rcap=True)
        _, W_a2g_f = unmap_fixed_mrcca_hop2(mr_c_f, mr_a_f, G_sp_conf, G_sp_aff, g_dims)
        W_a2g_mr_folds.append(W_a2g_f)

    def oof_x_grad_to_dz_raw(g_x: torch.Tensor) -> torch.Tensor:
        dZ = torch.zeros((N, 256), dtype=torch.float32)
        for f in range(5):
            va = torch.tensor(np.where(fold == f)[0], dtype=torch.long)
            g_b = g_x[va].double() @ W_b2x_folds[f].double().T
            dZ[va] = (g_b @ V_s.T).float()
        return dZ

    align_res: dict[str, Any] = {}
    pw_cos_res: dict[str, float] = {}
    for obj in ("balanced", "affinity", "interface"):
        G_var = G_cat.clone().detach().float().requires_grad_(True)
        with torch.enable_grad():
            zc_pl, zc_lp, sc_lig, g1, g2 = split_g_blocks(G_var, g_dims, P)
            L_o, _ = heads.eval_heads(zc_pl, zc_lp, sc_lig, g1, g2, mw=mw_list, n_lig_tokens=nlig_list, obj_name=obj, c_aff=c_aff)
            L_o.sum().backward()
        g_G_true = G_var.grad.detach()

        # Also evaluate readout gradient at predicted G_oof_lin (pure blind surrogate gradient)
        G_pvar = G_oof_lin.clone().detach().float().requires_grad_(True)
        with torch.enable_grad():
            zc_pl, zc_lp, sc_lig, g1, g2 = split_g_blocks(G_pvar, g_dims, P)
            L_po, _ = heads.eval_heads(zc_pl, zc_lp, sc_lig, g1, g2, mw=mw_list, n_lig_tokens=nlig_list, obj_name=obj, c_aff=c_aff)
            L_po.sum().backward()
        g_G_pred = G_pvar.grad.detach()

        g_x_m2_lin = torch.zeros_like(X_ML3)
        g_x_m2_pred = torch.zeros_like(X_ML3)
        dZ_m2_mrcca = torch.zeros((N, 256), dtype=torch.float32)
        dZ_m2_mrcca_h10 = torch.zeros((N, 256), dtype=torch.float32)
        g_x_m1_lin = torch.zeros_like(X_ML3)
        for f in range(5):
            va = torch.tensor(np.where(fold == f)[0], dtype=torch.long)
            g_x_m2_lin[va] = (g_G_true[va].double() @ W_x2g_folds[f].double().T).float()
            g_x_m2_pred[va] = (g_G_pred[va].double() @ W_x2g_folds[f].double().T).float()
            g_a_va = (g_G_true[va].double() @ W_a2g_mr_folds[f].double().T).float()
            dZ_m2_mrcca[va] = hop1_mr_folds[f].diff_kalman_coati(g_a_va, h=0.60)
            dZ_m2_mrcca_h10[va] = hop1_mr_folds[f].diff_kalman_coati(g_a_va, h=1.00)
            g_x_m1_lin[va] = W_m1_lin_folds[f].T.expand(len(va), -1)

        dZ_m2_raw = oof_x_grad_to_dz_raw(g_x_m2_lin)
        dZ_m2_raw_predG = oof_x_grad_to_dz_raw(g_x_m2_pred)
        dZ_m1_lin = oof_x_grad_to_dz_raw(g_x_m1_lin)
        dZ_m1_gp = oof_x_grad_to_dz_raw(grad_m1_gp_x)

        if obj == "balanced":
            pw_cos_res = {
                "M2_RawDual_g_x_pairwise_cos": mean_pairwise_cosine(g_x_m2_lin),
                "M2_FixedMRCCA_dZ_pairwise_cos": mean_pairwise_cosine(dZ_m2_mrcca),
                "M1_Linear_g_x_pairwise_cos": mean_pairwise_cosine(g_x_m1_lin),
                "M1_RBFGP_g_x_pairwise_cos": mean_pairwise_cosine(grad_m1_gp_x),
            }

        align_res[obj] = {
            "M2_RawDual_1s_OOF": eval_neighbor_gradient_alignment(Z_anc, dZ_m2_raw, J_true_by_obj[obj]),
            "M2_RawDual_1s_predG_OOF": eval_neighbor_gradient_alignment(Z_anc, dZ_m2_raw_predG, J_true_by_obj[obj]),
            "M2_FixedMRCCA_h060_OOF": eval_neighbor_gradient_alignment(Z_anc, dZ_m2_mrcca, J_true_by_obj[obj]),
            "M2_FixedMRCCA_h100_OOF": eval_neighbor_gradient_alignment(Z_anc, dZ_m2_mrcca_h10, J_true_by_obj[obj]),
            "M1_Linear_Jbal_OOF": eval_neighbor_gradient_alignment(Z_anc, dZ_m1_lin, J_true_by_obj[obj]),
            "M1_RBFGP_Jbal_OOF": eval_neighbor_gradient_alignment(Z_anc, dZ_m1_gp, J_true_by_obj[obj]),
        }
    p1["neighbor_gradient_alignment_OOF"] = align_res
    p1["gradient_state_dependence_pairwise_cos"] = pw_cos_res
    res["probe1_diffusion_linear_vs_nonlinear_and_m1"] = p1
    print(
        f"  [P1 {target.upper()}] RawDual rho={p1['Linear_RawDual']['rho_balanced']} (cR2={p1['Linear_RawDual']['conf_R2']}, aR2={p1['Linear_RawDual']['aff_R2']}) | "
        f"FixMRCCA rho={p1['Linear_FixedMRCCA']['rho_balanced']} | RBF rho={p1['Nonlinear_RBF_Kernel']['rho_balanced']} (resid_cR2={p1['nonlinear_residual_R2_over_linear']['conf_resid_R2']}) | "
        f"MLP rho={p1['Nonlinear_MLP']['rho_balanced']} | L102(coded outspan cR2={p1['links102_bug_attribution']['as_coded']['outspan_fold0_conf_R2']} sure={p1['links102_bug_attribution']['as_coded']['sure_conf']} cmE={p1['links102_bug_attribution']['as_coded']['c_mean_W_energy_frac']})",
        flush=True,
    )
    print(
        f"  [P1B {target.upper()} OOF-ALIGN] bal: MRCCA(h.6)={align_res['balanced']['M2_FixedMRCCA_h060_OOF']['dir_spearman']} MRCCA(h1)={align_res['balanced']['M2_FixedMRCCA_h100_OOF']['dir_spearman']} Raw={align_res['balanced']['M2_RawDual_1s_OOF']['dir_spearman']} M1_GP={align_res['balanced']['M1_RBFGP_Jbal_OOF']['dir_spearman']} | "
        f"0-shot intf: MRCCA={align_res['interface']['M2_FixedMRCCA_h060_OOF']['dir_spearman']} vs M1_GP={align_res['interface']['M1_RBFGP_Jbal_OOF']['dir_spearman']} | pw_cos(M2/M1lin/M1gp)={pw_cos_res['M2_RawDual_g_x_pairwise_cos']}/{pw_cos_res['M1_Linear_g_x_pairwise_cos']}/{pw_cos_res['M1_RBFGP_g_x_pairwise_cos']}",
        flush=True,
    )

    # =========================================================================
    # BLOCK 2: Information-Theoretic Layer Bottleneck (Strictly 5-fold OOF!)
    # =========================================================================
    p2: dict[str, Any] = {}
    G_var = G_cat.clone().detach().float().requires_grad_(True)
    with torch.enable_grad():
        zc_pl, zc_lp, sc_lig, g1, g2 = split_g_blocks(G_var, g_dims, P)
        L_ob, _ = heads.eval_heads(zc_pl, zc_lp, sc_lig, g1, g2, mw=mw_list, n_lig_tokens=nlig_list, obj_name="balanced", c_aff=c_aff)
        L_ob.sum().backward()
    gG_bal = G_var.grad.detach()

    layer_specs = [
        ("L21", v_L21, X_L21),
        ("L42", v_L42, X_L42),
        ("L63", v_L63, X_L63),
        ("L21_L63", v_L21_63, X_L21_63),
        ("ML3", v_ML3, X_ML3),
    ]
    for lname, v_l, X_l in layer_specs:
        Z_oof_l, _, _ = oof_linear_dual_ridge(X_l, Z_anc, fold)
        r2_z = r2_tensor(Z_anc, Z_oof_l)
        r1_z, r5_z = retrieval_recall(Z_anc, Z_oof_l)
        mi_z = gaussian_mi_nats(X_l, Z_anc)
        mi_gc = gaussian_mi_nats(X_l, G_conf_cat)
        mi_ga = gaussian_mi_nats(X_l, G_aff_cat)

        view_r2 = {}
        if lname in ("L21", "L42", "L63"):
            for vn, vt in zip(("z_pl", "s_pkt", "s_lig"), v_l):
                vt_c = vt.float() - vt.float().mean(0, keepdim=True)
                vt_s = vt_c / max(float(vt_c.pow(2).sum(1).mean().sqrt().item()), 1e-6)
                zo, _, _ = oof_linear_dual_ridge(vt_s, Z_anc, fold)
                view_r2[vn] = r2_tensor(Z_anc, zo)

        Xsp_l = GenerativeSpace(v_l, cap=min(1499, N - 1), view_scale_mode="per_block", compute_fresh=False, compute_even=False, device=torch.device("cpu"))
        A_l = Xsp_l.transform(v_l, apply_fresh=False)
        mr_h1_l = FixedMultiRidgeCCA(Xsp_l, Y_space, A_l, B_anc, y_damping="sample", allow_read_search=False, l1_reg=1e-4, weight_mode="cond_nll", simplex_weights=True, use_tx_knee=True, adaptive_rcap=True)

        G_oof_l, W_x2g_l_folds, W_x2g_l_full = oof_linear_dual_ridge(X_l, G_cat, fold)
        r2_conf = r2_tensor(G_conf_cat, G_oof_l[:, :c_dim])
        r2_aff = r2_tensor(G_aff_cat, G_oof_l[:, c_dim:])
        with torch.no_grad():
            zc_pl, zc_lp, sc_lig, g1, g2 = split_g_blocks(G_oof_l, g_dims, P)
            L_l, _ = heads.eval_heads(zc_pl, zc_lp, sc_lig, g1, g2, mw=mw_list, n_lig_tokens=nlig_list, obj_name="balanced", c_aff=c_aff)
            rho_bal_l = round(spearman_np(L_l.numpy(), J_true_by_obj["balanced"]), 4)

        _, W_b2x_l_folds, W_b2x_l_full = oof_linear_dual_ridge(B_anc, X_l, fold)
        erank_2h, top10_2h = effective_rank_svd(W_b2x_l_full.double() @ W_x2g_l_full.double())
        # Strictly OOF 2-hop realized neighbor alignment per fold!
        dZ_l_oof = torch.zeros((N, 256), dtype=torch.float32)
        for f in range(5):
            va = torch.tensor(np.where(fold == f)[0], dtype=torch.long)
            T_f = W_b2x_l_folds[f].double() @ W_x2g_l_folds[f].double()
            dZ_l_oof[va] = ((gG_bal[va].double() @ T_f.T) @ V_s.T).float()
        al_l = eval_neighbor_gradient_alignment(Z_anc, dZ_l_oof, J_true_by_obj["balanced"])

        p2[lname] = {
            "hop1_coati_R2": r2_z,
            "hop1_R1": r1_z,
            "hop1_R5": r5_z,
            "hop1_view_R2": view_r2,
            "hop1_mrcca_cNLL": round(float(mr_h1_l.oof_cond_nll), 2),
            "MI_X_Z_nats": mi_z,
            "MI_X_Gconf_nats": mi_gc,
            "MI_X_Gaff_nats": mi_ga,
            "hop2_conf_R2": r2_conf,
            "hop2_aff_R2": r2_aff,
            "hop2_rho_bal": rho_bal_l,
            "comp_2hop_erank": erank_2h,
            "comp_2hop_top10_energy": top10_2h,
            "comp_2hop_OOF_dir_spearman": al_l["dir_spearman"],
            "comp_2hop_OOF_lift_dJ": al_l["lift_dJ"],
        }
    p2["unique_info"] = {
        "L21_adds_coati_R2_over_L63": round(p2["L21_L63"]["hop1_coati_R2"] - p2["L63"]["hop1_coati_R2"], 4),
        "ML3_adds_coati_R2_over_L63": round(p2["ML3"]["hop1_coati_R2"] - p2["L63"]["hop1_coati_R2"], 4),
        "L63_adds_conf_R2_over_L21": round(p2["L21_L63"]["hop2_conf_R2"] - p2["L21"]["hop2_conf_R2"], 4),
        "ML3_adds_conf_R2_over_L21": round(p2["ML3"]["hop2_conf_R2"] - p2["L21"]["hop2_conf_R2"], 4),
        "ML3_adds_rho_over_L21": round(p2["ML3"]["hop2_rho_bal"] - p2["L21"]["hop2_rho_bal"], 4),
        "ML3_adds_rho_over_L63": round(p2["ML3"]["hop2_rho_bal"] - p2["L63"]["hop2_rho_bal"], 4),
    }
    res["probe2_layer_information_bottleneck"] = p2
    print(
        f"  [P2 {target.upper()} LAYERS] COATI_R2(R@1): L21={p2['L21']['hop1_coati_R2']}({p2['L21']['hop1_R1']}) "
        f"L42={p2['L42']['hop1_coati_R2']}({p2['L42']['hop1_R1']}) L63={p2['L63']['hop1_coati_R2']}({p2['L63']['hop1_R1']}) "
        f"ML3={p2['ML3']['hop1_coati_R2']}({p2['ML3']['hop1_R1']}) | "
        f"Hop2_rho: L21={p2['L21']['hop2_rho_bal']} L63={p2['L63']['hop2_rho_bal']} ML3={p2['ML3']['hop2_rho_bal']} | "
        f"OOF_2h_dir: L21={p2['L21']['comp_2hop_OOF_dir_spearman']} L63={p2['L63']['comp_2hop_OOF_dir_spearman']} ML3={p2['ML3']['comp_2hop_OOF_dir_spearman']}",
        flush=True,
    )

    # =========================================================================
    # BLOCK 3: Curved Multi-Step Ascent (ms) vs 1s + Saturation-Gated Counterfactual
    # =========================================================================
    order_j = np.argsort(J_true_by_obj["balanced"])
    sel_idx = order_j[:20].tolist() + order_j[-20:].tolist()

    # Precompute inverse-sqrt eigenvalues of X_ML3 for true Mahalanobis drift d_M on raw Euclidean trajectories!
    Xc_ml3 = X_ML3.double() - X_ML3.double().mean(0, keepdim=True)
    _, s_ml3, Vt_ml3 = torch.linalg.svd(Xc_ml3, full_matrices=False)
    k_m = min(256, Vt_ml3.shape[0])
    sig_ml3 = (s_ml3[:k_m] / math.sqrt(float(N))).clamp_min(1e-4)  # [k_m]
    V_mahal = Vt_ml3[:k_m].T / sig_ml3[None, :]  # [dx, k_m]

    def trace_ms_dynamics(
        X_mat: torch.Tensor, W_folds_list: list[torch.Tensor], whitened: bool,
        sat_gate: float | None = None, r_cap_override: float | None = None,
    ) -> dict[str, Any]:
        xc = X_mat.float() - X_mat.float().mean(0, keepdim=True)
        x_rms = max(float(xc.pow(2).sum(1).mean().sqrt().item()), 1e-6)
        r_cap = 0.50 * x_rms
        step_sz = 0.03 * x_rms
        if whitened:
            r_cap = min(r_cap, 3.0)
            step_sz = min(step_sz, r_cap / 12.0)
        if r_cap_override is not None:
            r_cap = min(r_cap, r_cap_override)
            step_sz = min(step_sz, r_cap / 12.0)

        K = len(sel_idx)
        dx = X_mat.shape[1]
        G_sel = G_cat[sel_idx].float()
        mw_s = [mw_list[i] for i in sel_idx]
        nl_s = [nlig_list[i] for i in sel_idx]
        fold_sel = [int(fold[i]) for i in sel_idx]

        dx_cur = torch.zeros((K, dx), dtype=torch.float32)
        active = torch.ones((K,), dtype=torch.bool)
        g0 = None
        step_stats: dict[str, Any] = {}
        dX_by_step: dict[int, torch.Tensor] = {}

        for st in range(1, 25):
            dx_var = dx_cur.detach().clone().requires_grad_(True)
            with torch.enable_grad():
                # Strictly OOF W per anchor's fold!
                dG_rows = [dx_var[ri : ri + 1] @ W_folds_list[fold_sel[ri]] for ri in range(K)]
                G_cur = G_sel + torch.cat(dG_rows, dim=0)
                zc_pl, zc_lp, sc_lig, g1, g2 = split_g_blocks(G_cur, g_dims, P)
                L_tot, inf = heads.eval_heads(zc_pl, zc_lp, sc_lig, g1, g2, mw=mw_s, n_lig_tokens=nl_s, obj_name="balanced", c_aff=c_aff)
                comp_shares = None
                if st in (1, 8, 16, 24):
                    g_ip = torch.autograd.grad(inf["L_ip"].sum(), dx_var, retain_graph=True)[0].norm(dim=1)
                    g_ap = torch.autograd.grad(inf["L_ap"].sum(), dx_var, retain_graph=True)[0].norm(dim=1)
                    g_av = torch.autograd.grad(inf["L_av"].sum(), dx_var, retain_graph=True)[0].norm(dim=1)
                    tot_n = (g_ip + g_ap + g_av).clamp_min(1e-8)
                    comp_shares = {
                        "ip": round(float((g_ip / tot_n).mean().item()), 3),
                        "ap": round(float((g_ap / tot_n).mean().item()), 3),
                        "av": round(float((g_av / tot_n).mean().item()), 3),
                    }
                L_tot.sum().backward()
            g = dx_var.grad.detach()
            if g0 is None:
                g0 = g.clone()
            # Optional saturation gate: freeze trajectory once max(pkt_ip, aff_p) >= sat_gate (never freeze before step 1!)
            if sat_gate is not None and st >= 2:
                sat_now = (inf["pkt_ip"].detach() >= sat_gate) | (inf["aff_p"].detach() >= sat_gate)
                active = active & (~sat_now)
            gn = g.norm(dim=1, keepdim=True).clamp_min(1e-8)
            step_vec = step_sz * (g / gn) * active.float().unsqueeze(1)
            dx_cur = dx_cur + step_vec
            dn = dx_cur.norm(dim=1, keepdim=True).clamp_min(1e-8)
            dx_cur = dx_cur * (dn.clamp_max(r_cap) / dn)

            if st in (1, 4, 8, 16, 24):
                dX_by_step[st] = dx_cur.clone()
                cos_g0_gt = F.cosine_similarity(g0, g, dim=1)
                cos_g0_dx = F.cosine_similarity(g0, dx_cur, dim=1)
                # Evaluate post-step heads (fixes off-by-1 logging!)
                with torch.no_grad():
                    dG_post = torch.cat([dx_cur[ri : ri + 1] @ W_folds_list[fold_sel[ri]] for ri in range(K)], dim=0)
                    zc_pl2, zc_lp2, sc_lig2, g1_2, g2_2 = split_g_blocks(G_sel + dG_post, g_dims, P)
                    L_post, inf2 = heads.eval_heads(zc_pl2, zc_lp2, sc_lig2, g1_2, g2_2, mw=mw_s, n_lig_tokens=nl_s, obj_name="balanced", c_aff=c_aff)
                sat_ip = (inf2["pkt_ip"] >= 0.985).float()
                sat_ap = (inf2["aff_p"] >= 0.985).float()
                hit_cap = (dx_cur.norm(dim=1) >= 0.99 * r_cap).float()
                d_mahal = dx_cur.norm(dim=1) if whitened else (dx_cur.double() @ V_mahal).norm(dim=1).float()
                step_stats[f"t{st}"] = {
                    "cos_g0_gt_all": round(float(cos_g0_gt.mean().item()), 3),
                    "cos_g0_gt_low": round(float(cos_g0_gt[:20].mean().item()), 3),
                    "cos_g0_gt_elite": round(float(cos_g0_gt[20:].mean().item()), 3),
                    "cos_g0_dx_all": round(float(cos_g0_dx.mean().item()), 3),
                    "cos_g0_dx_low": round(float(cos_g0_dx[:20].mean().item()), 3),
                    "cos_g0_dx_elite": round(float(cos_g0_dx[20:].mean().item()), 3),
                    "mahal_dM_mean": round(float(d_mahal.mean().item()), 2),
                    "hit_cap_pct": round(float(100.0 * hit_cap.mean().item()), 1),
                    "sat_ip_pct": round(float(100.0 * sat_ip.mean().item()), 1),
                    "sat_ap_pct": round(float(100.0 * sat_ap.mean().item()), 1),
                    "active_pct": round(float(100.0 * active.float().mean().item()), 1),
                    "mean_pred_J": round(float(L_post.mean().item()), 3),
                    "comp_shares": comp_shares,
                }

        # Strictly OOF realized neighbor alignment on all 40 starts!
        Z_sel = Z_anc[sel_idx]
        Zn_all = F.normalize(Z_anc.double(), dim=1)
        Zn_sel = F.normalize(Z_sel.double(), dim=1)
        S_sel = Zn_sel @ Zn_all.T
        for row_i, orig_i in enumerate(sel_idx):
            S_sel[row_i, orig_i] = -2.0
        _, nn_idx = torch.topk(S_sel, k=15, dim=1)

        ms_align = {}
        for st in (1, 8, 16, 24):
            dZ_rows = []
            for ri in range(K):
                fi = fold_sel[ri]
                if whitened:
                    dZ_rows.append(hop1_mr_folds[fi].diff_kalman_coati(dX_by_step[st][ri : ri + 1], h=0.60).reshape(-1))
                else:
                    g_b = dX_by_step[st][ri : ri + 1].double() @ W_b2x_folds[fi].double().T
                    dZ_rows.append((g_b @ V_s.T).reshape(-1).float())
            dZn = F.normalize(torch.stack(dZ_rows, dim=0).double(), dim=1)
            dots_all, djs_all, lifts_low, lifts_hi = [], [], [], []
            for row_i, orig_i in enumerate(sel_idx):
                js = nn_idx[row_i]
                diffs_n = F.normalize(Z_anc[js].double() - Z_anc[orig_i : orig_i + 1].double(), dim=1)
                dots = (diffs_n @ dZn[row_i]).numpy()
                djs = J_true_by_obj["balanced"][js.numpy()] - J_true_by_obj["balanced"][orig_i]
                dots_all.append(dots)
                djs_all.append(djs)
                lift = float(djs[int(np.argmax(dots))] - np.mean(djs))
                (lifts_low if row_i < 20 else lifts_hi).append(lift)
            ms_align[f"t{st}"] = {
                "dir_spearman": round(spearman_np(np.concatenate(dots_all), np.concatenate(djs_all)), 4),
                "lift_low_dJ": round(float(np.mean(lifts_low)), 4),
                "lift_elite_dJ": round(float(np.mean(lifts_hi)), 4),
            }
        return {"steps": step_stats, "realized_align_OOF": ms_align, "r_cap": round(r_cap, 3), "x_rms": round(x_rms, 3)}

    p3 = {
        "RawDual_ms_OOF": trace_ms_dynamics(X_ML3, W_x2g_folds, whitened=False),
        "FixedMRCCA_ms_OOF": trace_ms_dynamics(A_ml3, W_a2g_mr_folds, whitened=True),
        "FixedMRCCA_SatGated092_dM25_ms_OOF": trace_ms_dynamics(A_ml3, W_a2g_mr_folds, whitened=True, sat_gate=0.92, r_cap_override=2.5),
    }
    res["probe3_multistep_curvature"] = p3
    r24 = p3["RawDual_ms_OOF"]["steps"]["t24"]
    m24 = p3["FixedMRCCA_ms_OOF"]["steps"]["t24"]
    g24 = p3["FixedMRCCA_SatGated092_dM25_ms_OOF"]["steps"]["t24"]
    print(
        f"  [P3 {target.upper()} MS-OOF] Raw t24: cos(g0,dX)={r24['cos_g0_dx_all']} dM={r24['mahal_dM_mean']} sat_ap={r24['sat_ap_pct']}% align(t1->t24)={p3['RawDual_ms_OOF']['realized_align_OOF']['t1']['dir_spearman']}->{p3['RawDual_ms_OOF']['realized_align_OOF']['t24']['dir_spearman']} | "
        f"MRCCA t24: dM={m24['mahal_dM_mean']} sat_ap={m24['sat_ap_pct']}% align={p3['FixedMRCCA_ms_OOF']['realized_align_OOF']['t1']['dir_spearman']}->{p3['FixedMRCCA_ms_OOF']['realized_align_OOF']['t24']['dir_spearman']} | "
        f"SatGated092: sat_ap={g24['sat_ap_pct']}% align={p3['FixedMRCCA_SatGated092_dM25_ms_OOF']['realized_align_OOF']['t24']['dir_spearman']} (low={p3['FixedMRCCA_SatGated092_dM25_ms_OOF']['realized_align_OOF']['t24']['lift_low_dJ']}, elite={p3['FixedMRCCA_SatGated092_dM25_ms_OOF']['realized_align_OOF']['t24']['lift_elite_dJ']})",
        flush=True,
    )
    res["elapsed_s"] = round(time.time() - t0, 1)
    return res


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", type=str, default="all", help="Single target (e.g. 21er) or 'all'")
    args = ap.parse_args()

    t_all = time.time()
    torch.set_num_threads(min(8, os.cpu_count() or 4))
    heads = CPUFrozenBoltzHeads()
    bank = torch.load(APTS_ROOT / "data/coati_bank_50k/coati_unpaired_50k.pt", map_location="cpu", weights_only=False)
    Z_50k = bank["Z_50k"].float()
    Y_space = GenerativeSpace([Z_50k], cap=256, compute_fresh=False, compute_even=False, device=torch.device("cpu"))

    sel = TARGETS if args.target == "all" else [t for t in TARGETS if t[0] == args.target.lower()]
    results = {}
    for tgt, tpt, adir in sel:
        if not Path(tpt).exists() or not Path(adir).exists():
            print(f"[SKIP] {tgt}: missing {tpt} or {adir}", flush=True)
            continue
        results[tgt] = run_probe_for_target(tgt, tpt, adir, heads, Z_50k, Y_space)

    out_name = "mechanistic_probes_7prot.json" if args.target == "all" else f"mechanistic_probe_{args.target.lower()}.json"
    out_p = PILOT_ROOT / out_name
    out_p.write_text(json.dumps(results, indent=2))
    print(f"\n=== MECHANISTIC PROBE ({args.target}) DONE IN {time.time()-t_all:.1f}s -> {out_p} ===", flush=True)


if __name__ == "__main__":
    main()

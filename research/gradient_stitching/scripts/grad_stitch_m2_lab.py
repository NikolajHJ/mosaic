#!/usr/bin/env python3
"""GP-Free Method 2 Gradient-Stitching Lab (v6).

Supports iterative, bit-by-bit testing of Pure Method 2 (zero GP) across:
  - Hop 1 topologies : 2hRev (256-PC LOO-Ridge), 2hMR (1,499-PC MultiRidgeCCA),
                       1hMR (direct COATI->G_post), hybMR (2-hop + 1-hop residual)
  - Hop 2 bridges    : Ridge (5-fold CV), LOO (per-PC LOO shrinkage in G_space),
                       MRCCA (real MultiRidgeCCA stitching bridge on Hop 2!)
  - Ascent modes     : 1s (1-step exact pullback), ms (multi-step curved ascent directly
                       through Boltz-2 frozen nonlinear readout heads, anchored residual!)
  - Step-size presets: tiny, small, med, def
  - Streaming anchors: live loading of whatever chunks have landed in `--post-anchors-dir`
                       via `load_anchors.load_ready_anchors()` (online_plus_pre or preOnly)
  - Multi-objective  : balanced, affinity, interface (zero affinity head!)
  - Multi-protein    : 21er, 9o0z, 9tht, 36en, 2p15, 3zme (auto blind/pocket parity check)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Optional, Sequence

os.environ.setdefault("CUEQ_DEFAULT_CONFIG", "1")
os.environ.setdefault("CUEQ_DISABLE_AOT_TUNING", "1")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

if not hasattr(torch.jit, "script"):
    torch.jit.script = lambda fn, *a, **kw: fn  # type: ignore[attr-defined]

from pytorch_lightning import seed_everything
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import Descriptors, QED, rdFingerprintGenerator
from rdkit.Contrib.SA_Score import sascorer

Chem.SetDefaultPickleProperties(Chem.PropertyPickleOptions.AllProps)
RDLogger.DisableLog("rdApp.*")

APTS_ROOT = Path(os.environ.get("APTS_ROOT", "/work3/s224177/stitching_mol_20261219/v2"))
PILOT_ROOT = Path("/work3/s224177/grad_stitch_pilot_20261227")
sys.path.insert(0, str(APTS_ROOT / "scripts"))
sys.path.insert(0, str(APTS_ROOT / "coati_assets" / "COATI"))
sys.path.insert(0, str(PILOT_ROOT / "scripts"))

from boltz.data.module.inferencev2 import Boltz2InferenceDataModule
from boltz.data.types import Manifest
from boltz.data.write.writer import BoltzAffinityWriter, BoltzWriter
from boltz.model.modules.confidence_utils import compute_aggregated_metric

_saved_stdout_fd = os.dup(1)
_saved_stdout_py = sys.stdout
try:
    from v2_boltz_resident_worker import ResidentBoltzWorker, _pool_sz, _to_device
finally:
    os.dup2(_saved_stdout_fd, 1)
    os.close(_saved_stdout_fd)
    sys.stdout = _saved_stdout_py

from v2_extract_wide_anchor_trunks import load_target_meta
from v2_iter11_wide_anchor_active import (
    SimpleRBFGP,
    balanced_objective,
    build_cats,
    check_3d_pass,
    coati_decode_batch,
    coati_encode,
    compute_ipsae,
    compute_pkt_occ_pdb,
    is_clean_drug,
    load_coati,
    sig,
)
from v2_iter17_v3_active import (
    extract_ml3_single_views,
    extract_ml3_views,
    optimize_gp_starts,
    select_anchor_positions,
)
from v2_stitch_v3 import DTYPE64, GenerativeSpace, MultiRidgeCCA

try:
    from load_anchors import load_ready_anchors
except ImportError:
    load_ready_anchors = None

try:
    from pairformer_backprop import backprop_l63_to_layers
except ImportError:
    backprop_l63_to_layers = None

try:
    from m2_fixed_stitch import (
        FixedMultiRidgeCCA,
        Links102LinearBridge,
        raw_cotangent_to_space_cotangent,
    )
except ImportError:
    FixedMultiRidgeCCA = None
    Links102LinearBridge = None
    raw_cotangent_to_space_cotangent = None


# ---------------------------------------------------------------------------
# Multi-Objective Definitions (Head Loss + Matching Scalar Objective)
# ---------------------------------------------------------------------------

OBJECTIVES: dict[str, dict[str, float]] = {
    "balanced": {
        "w_ip": 1.45,
        "w_ap": 1.00,
        "w_av": 1.25,
        "w_plddt": 0.70,
        "w_qed": 0.50,
        "w_sa": 0.35,
    },
    "affinity": {
        "w_ip": 0.60,
        "w_ap": 1.60,
        "w_av": 2.20,
        "w_plddt": 0.30,
        "w_qed": 0.35,
        "w_sa": 0.25,
    },
    "interface": {
        "w_ip": 2.20,
        "w_ap": 0.00,
        "w_av": 0.00,
        "w_plddt": 1.00,
        "w_qed": 0.50,
        "w_sa": 0.35,
    },
}

LR_PRESETS: dict[str, tuple[float, float, float]] = {
    "tiny": (0.10, 0.25, 0.45),
    "small": (0.20, 0.45, 0.75),
    "med": (0.30, 0.65, 1.05),
    "def": (0.45, 0.85, 1.30),
}


def compute_mw_corr_aff_val(raw_val: torch.Tensor, mw: torch.Tensor | float) -> torch.Tensor:
    mw_t = torch.as_tensor(mw, dtype=raw_val.dtype, device=raw_val.device)
    return 1.03525938 * raw_val - 0.59992683 * (mw_t.clamp_min(1.0).pow(0.3)) + 2.83288489


def scalar_objective(
    obj_name: str,
    pkt_ipsae: float,
    aff_prob: float,
    aff_val: float,
    qed: float,
    sa: float,
    g3: bool,
    c_aff: float,
    pkt_occ: float = 1.0,
    lig_plddt: float = 0.75,
) -> float:
    if obj_name == "balanced":
        return float(
            balanced_objective(
                pkt_ipsae, aff_prob, aff_val, qed, sa, g3,
                c_aff=c_aff, pkt_occ=pkt_occ, w_qed=0.50,
            )
        )
    w = OBJECTIVES[obj_name]
    p_ip = max(0.05, min(0.995, float(pkt_ipsae)))
    p_ap = max(0.05, min(0.995, float(aff_prob)))
    p_av = max(0.02, min(0.995, sig((-float(aff_val) - float(c_aff)) / 0.55)))
    p_pl = max(0.05, min(0.995, float(lig_plddt)))
    p_q = max(0.15, min(0.995, float(qed)))
    p_sa = max(0.10, min(0.995, sig((3.65 - float(sa)) / 0.55)))
    p_occ = max(0.10, min(0.995, float(pkt_occ)))
    val = (
        w["w_ip"] * math.log(p_ip)
        + w["w_ap"] * math.log(p_ap)
        + w["w_av"] * math.log(p_av)
        + 0.35 * w["w_plddt"] * math.log(p_pl)
        + 0.40 * math.log(p_occ)
        + w["w_qed"] * math.log(p_q)
        + w["w_sa"] * math.log(p_sa)
        - (0.0 if g3 else 1.50)
    )
    return float(val)


def medchem_bonus_np(cands: list[dict], obj_name: str) -> np.ndarray:
    w = OBJECTIVES[obj_name]
    out = np.zeros(len(cands), dtype=np.float64)
    for i, c in enumerate(cands):
        p_q = max(0.15, min(0.995, float(c["qed"])))
        p_sa = max(0.10, min(0.995, sig((3.65 - float(c["sa"])) / 0.55)))
        out[i] = w["w_qed"] * math.log(p_q) + w["w_sa"] * math.log(p_sa)
    return out


def score_rows_to_3d_components(
    rows: Sequence[dict[str, Any]], obj_name: str, c_aff: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact 3D log-components + objective weights + medchem bonus matching scalar_objective()."""
    ip = np.array([float(r.get("pkt_ipsae", r.get("ipsae", 0.05))) for r in rows], dtype=np.float64)
    ap = np.array([float(r.get("aff_prob", 0.05)) for r in rows], dtype=np.float64)
    av = np.array([float(r.get("aff_val", 0.0)) for r in rows], dtype=np.float64)
    occ = np.array([float(r.get("pkt_occ", 1.0)) for r in rows], dtype=np.float64)
    plddt = np.array([float(r.get("lig_plddt", 0.75)) for r in rows], dtype=np.float64)

    log_ip = np.log(np.clip(ip, 0.05, 0.995))
    log_ap = np.log(np.clip(ap, 0.05, 0.995))
    log_av = np.log(np.clip(1.0 / (1.0 + np.exp(-((-av - float(c_aff)) / 0.55))), 0.02, 0.995))
    if obj_name == "balanced":
        log_occ = np.log(np.clip(occ / 0.50, 0.05, 1.0))
        Y = np.stack([log_ip, log_ap, log_av, log_occ], axis=1)
        weights = np.array([1.45, 1.00, 1.25, 0.90], dtype=np.float64)
    else:
        w = OBJECTIVES[obj_name]
        log_occ = np.log(np.clip(occ, 0.10, 0.995))
        log_pl = np.log(np.clip(plddt, 0.05, 0.995))
        Y = np.stack([log_ip, log_ap, log_av, log_occ, log_pl], axis=1)
        weights = np.array([w["w_ip"], w["w_ap"], w["w_av"], 0.40, 0.35 * w["w_plddt"]], dtype=np.float64)
    med = medchem_bonus_np(list(rows), obj_name)
    return Y, weights, med


def fit_predict_dual_component_screener(
    K_tr: np.ndarray,
    K_va: np.ndarray,
    Y_tr: np.ndarray,
    weights: np.ndarray,
    alphas: Sequence[float] = (1e-3, 3e-3, 1e-2, 3e-2, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0),
) -> tuple[np.ndarray, np.ndarray]:
    """Closed-form centered dual ridge with exact per-component LOO alpha selection (<20 ms CPU).

    Returns (pred_va_3d, oof_tr_3d) combined with exact objective weights.
    """
    n = int(K_tr.shape[0])
    k_row = K_tr.mean(axis=1, keepdims=True)
    k_col = K_tr.mean(axis=0, keepdims=True)
    k_all = float(K_tr.mean())
    Kc = K_tr - k_row - k_col + k_all
    Kc = 0.5 * (Kc + Kc.T)
    evals, evecs = np.linalg.eigh(Kc)
    evals = np.maximum(evals, 0.0)
    tr_m = max(float(evals.mean()), 1e-12)
    K_va_c = K_va - K_va.mean(axis=1, keepdims=True) - k_col + k_all
    K_va_U = K_va_c @ evecs
    U2 = evecs * evecs
    inv_n = 1.0 / float(max(n, 1))

    n_va = int(K_va.shape[0])
    n_c = int(Y_tr.shape[1])
    pred_va_cols = np.zeros((n_va, n_c), dtype=np.float64)
    oof_tr_cols = np.zeros((n, n_c), dtype=np.float64)

    for c in range(n_c):
        if abs(float(weights[c])) < 1e-12:
            continue
        yc_raw = Y_tr[:, c].astype(np.float64)
        my = float(yc_raw.mean())
        yc = yc_raw - my
        if float(np.var(yc)) < 1e-12:
            pred_va_cols[:, c] = my
            oof_tr_cols[:, c] = my
            continue
        uty = evecs.T @ yc
        best_mse = float("inf")
        best_lam = float(alphas[-1]) * tr_m
        best_oof = np.zeros(n, dtype=np.float64)
        for a in alphas:
            lam = float(a) * tr_m
            f = evals / (evals + lam)
            yh = evecs @ (f * uty)
            h = U2 @ f + inv_n
            loo_err = (yc - yh) / np.maximum(1.0 - h, 1e-4)
            mse = float(np.mean(loo_err * loo_err))
            if mse < best_mse:
                best_mse = mse
                best_lam = lam
                best_oof = yc - loo_err
        pred_va_cols[:, c] = my + K_va_U @ ((1.0 / (evals + best_lam)) * uty)
        oof_tr_cols[:, c] = my + best_oof

    return pred_va_cols @ weights, oof_tr_cols @ weights


def morgan_count_fp_matrix(smis: Sequence[str], mfg) -> np.ndarray:
    """2048-d float32 Morgan radius-2 count fingerprints for KRR_ZFPc trunk-free screener."""
    out = np.zeros((len(smis), 2048), dtype=np.float32)
    for i, s in enumerate(smis):
        m = Chem.MolFromSmiles(s)
        if m is not None:
            out[i] = mfg.GetCountFingerprintAsNumPy(m).astype(np.float32)
    return out


def tanimoto_count_kernel(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Ruzicka / Tanimoto count similarity kernel between rows of A [n,d] and B [m,d]."""
    A64 = A.astype(np.float64)
    B64 = B.astype(np.float64)
    num = np.zeros((A64.shape[0], B64.shape[0]), dtype=np.float64)
    den = np.zeros_like(num)
    # Chunked min/max over columns keeps memory tiny even for N=1700
    bs = 128
    for i0 in range(0, A64.shape[0], bs):
        a = A64[i0 : i0 + bs, None, :]
        num[i0 : i0 + bs] = np.minimum(a, B64[None, :, :]).sum(axis=2)
        den[i0 : i0 + bs] = np.maximum(a, B64[None, :, :]).sum(axis=2)
    return num / np.maximum(den, 1e-12)


# ---------------------------------------------------------------------------
# Linear & Stitching Hop 2 Bridges (Unified Exact Matrix Interface!)
# ---------------------------------------------------------------------------

class PerTargetLOORidge:
    @torch.no_grad()
    def __init__(
        self,
        X: torch.Tensor,
        Y: torch.Tensor,
        alphas: Sequence[float] = (1e-2, 3e-2, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0, 1000.0),
        min_r2: float = 0.015,
    ):
        Xd = X.double().cpu()
        Yd = Y.double().cpu()
        n, dx = Xd.shape
        dy = Yd.shape[1]
        self.mu_x = Xd.mean(dim=0, keepdim=True)
        self.mu_y = Yd.mean(dim=0, keepdim=True)
        Xc = Xd - self.mu_x
        Yc = Yd - self.mu_y
        U, s, Vt = torch.linalg.svd(Xc, full_matrices=False)
        s2 = s * s
        tr_mean = float(s2.sum().item()) / float(max(dx, 1))
        UtY = U.T @ Yc
        y_var_j = Yc.pow(2).mean(dim=0).clamp_min(1e-12)

        best_mse_j = torch.full((dy,), float("inf"), dtype=DTYPE64)
        best_lam_j = torch.full((dy,), float(alphas[-1]) * tr_mean, dtype=DTYPE64)
        best_loo_hat = torch.zeros_like(Yc)
        for a in alphas:
            lam = float(a) * max(tr_mean, 1e-12)
            filt = s2 / (s2 + lam)
            h = (U * U) @ filt + (1.0 / float(n))
            denom = (1.0 - h).clamp_min(1e-4)[:, None]
            Y_hat = U @ (filt[:, None] * UtY)
            loo_err = (Yc - Y_hat) / denom
            loo_mse_j = loo_err.pow(2).mean(dim=0)
            better = loo_mse_j < best_mse_j
            best_mse_j = torch.where(better, loo_mse_j, best_mse_j)
            best_lam_j = torch.where(better, torch.full_like(best_lam_j, lam), best_lam_j)
            loo_pred_j = Yc - loo_err
            best_loo_hat = torch.where(better[None, :], loo_pred_j, best_loo_hat)

        r2_j = 1.0 - best_mse_j / y_var_j
        active = r2_j > float(min_r2)
        self.r2_per_target = r2_j.float()
        self.n_active = int(active.sum().item())
        self.top20_r2 = float(r2_j[: min(20, dy)].mean().item())

        shrink = s[:, None] / (s2[:, None] + best_lam_j[None, :])
        W = Vt.T @ (shrink * UtY)
        W[:, ~active] = 0.0
        self.W = W.float()
        best_loo_hat[:, ~active] = 0.0
        self.Y_oof = (self.mu_y + best_loo_hat).float()

    @torch.no_grad()
    def predict(self, X_q: torch.Tensor) -> torch.Tensor:
        dev = X_q.device
        return self.mu_y.float().to(dev) + (X_q.float() - self.mu_x.float().to(dev)) @ self.W.to(dev)

    @torch.no_grad()
    def pullback(self, g_Y: torch.Tensor) -> torch.Tensor:
        dev = g_Y.device
        return (g_Y.double() @ self.W.double().to(dev).T).reshape(-1)


class FiveFoldCVRidge:
    @torch.no_grad()
    def __init__(
        self,
        X: torch.Tensor,
        Y: torch.Tensor,
        alphas: Sequence[float] = (0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0, 1000.0),
        n_folds: int = 5,
        seed: int = 7,
    ):
        Xd = X.double().cpu()
        Yd = Y.double().cpu()
        n, dx = Xd.shape
        k_f = min(n_folds, max(2, n // 4))
        rng = np.random.default_rng(seed)
        perm = rng.permutation(n)
        folds = [perm[i::k_f] for i in range(k_f)]

        fold_data = []
        for fi in range(k_f):
            va = folds[fi]
            tr = np.concatenate([folds[j] for j in range(k_f) if j != fi])
            X_tr, Y_tr = Xd[tr], Yd[tr]
            X_va = Xd[va]
            mx, my = X_tr.mean(0, keepdim=True), Y_tr.mean(0, keepdim=True)
            Xc, Yc = X_tr - mx, Y_tr - my
            U, s, Vt = torch.linalg.svd(Xc, full_matrices=False)
            s2 = s * s
            tr_m = float(s2.sum().item()) / float(max(dx, 1))
            UtY = U.T @ Yc
            Xva_V = (X_va - mx) @ Vt.T
            fold_data.append((va, my, s, s2, tr_m, UtY, Xva_V))

        Y_var = float((Yd - Yd.mean(0, keepdim=True)).pow(2).mean().item())
        best = None
        for a in alphas:
            Y_oof = torch.zeros_like(Yd)
            for va, my, s, s2, tr_m, UtY, Xva_V in fold_data:
                lam = float(a) * max(tr_m, 1e-12)
                coef = (s / (s2 + lam))[:, None] * UtY
                Y_oof[va] = my + Xva_V @ coef
            mse = float((Yd - Y_oof).pow(2).mean().item())
            if best is None or mse < best[0]:
                best = (mse, float(a), Y_oof)

        best_mse, best_a, best_oof = best
        self.alpha = best_a
        self.oof_r2 = float(1.0 - best_mse / max(Y_var, 1e-12))
        self.Y_oof = best_oof.float()

        self.mu_x = Xd.mean(0, keepdim=True)
        self.mu_y = Yd.mean(0, keepdim=True)
        Xc = Xd - self.mu_x
        Yc = Yd - self.mu_y
        U, s, Vt = torch.linalg.svd(Xc, full_matrices=False)
        s2 = s * s
        tr_m = float(s2.sum().item()) / float(max(dx, 1))
        lam = best_a * max(tr_m, 1e-12)
        self.W = (Vt.T @ ((s / (s2 + lam))[:, None] * (U.T @ Yc))).float()


class UnifiedHop2Map:
    """Exact differentiable map `X_in [B, dx] -> G_post_cat [B, D_tot]` across all 5 readout blocks.

    Supports:
      - `RawDual`    : Exact closed-form LOO dual ridge directly on raw features -> raw G_post
      - `NNLin`      : Plain learned PyTorch `nn.Linear` layer trained with AdamW + early stopping (baseline)
      - `NNMLP`      : Plain learned 2-layer PyTorch MLP (Linear + LayerNorm + GELU + Dropout) trained with AdamW (baseline)
      - `Links102`   : Gen 4 covariance-safe linear bridge
      - `FixedMRCCA` / `SplitMRCCA` / `MRCCA` / `Ridge` / `LOO`
    """

    def __init__(
        self,
        W_x2g: Optional[torch.Tensor],
        b_x2g: Optional[torch.Tensor],
        Y_oof_cat: torch.Tensor,
        block_dims: list[int],
        P: int,
        diag: dict[str, Any],
        nn_net: Optional[nn.Module] = None,
        nn_norm: Optional[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = None,
    ):
        self.W_x2g = W_x2g.float().cpu() if W_x2g is not None else None      # [dx, D_tot]
        self.b_x2g = b_x2g.float().cpu() if b_x2g is not None else None      # [D_tot]
        self.nn_net = nn_net.cpu().eval() if nn_net is not None else None
        self.nn_norm = tuple(t.float().cpu() for t in nn_norm) if nn_norm is not None else None
        self.Y_oof_cat = Y_oof_cat.float().cpu()
        self.block_dims = list(block_dims)
        self.P = int(P)
        self.diag = dict(diag)

    def split_blocks(self, G_cat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        B = G_cat.shape[0]
        parts = torch.split(G_cat, self.block_dims, dim=1)
        return (
            parts[0].reshape(B, self.P, 128),
            parts[1].reshape(B, self.P, 128),
            parts[2].reshape(B, 384),
            parts[3].reshape(B, 128),
            parts[4].reshape(B, 128),
        )

    def forward_cat(self, X: torch.Tensor) -> torch.Tensor:
        dev = X.device
        if self.nn_net is not None:
            assert self.nn_norm is not None
            mx, sx, my, sy = (t.to(dev) for t in self.nn_norm)
            self.nn_net.to(dev).eval()
            return self.nn_net((X.float() - mx) / sx) * sy + my
        assert self.W_x2g is not None and self.b_x2g is not None
        return X.float() @ self.W_x2g.to(dev) + self.b_x2g.to(dev)[None, :]

    def predict_blocks(self, X: torch.Tensor):
        return self.split_blocks(self.forward_cat(X))

    @torch.no_grad()
    def pullback_cat(self, g_G_cat: torch.Tensor) -> torch.Tensor:
        assert self.W_x2g is not None, "pullback_cat requires linear W_x2g; use pullback_at_x for nonlinear nn_net"
        dev = g_G_cat.device
        if self.W_x2g.numel() > 50_000_000:
            return (g_G_cat.float() @ self.W_x2g.float().to(dev).T).double().reshape(-1)
        return (g_G_cat.double() @ self.W_x2g.double().to(dev).T).reshape(-1)

    def pullback_at_x(self, x_row: torch.Tensor, g_G_cat: torch.Tensor) -> torch.Tensor:
        """Exact vector-Jacobian pullback `(d f(x_row) / dx)^T @ g_G_cat` for both linear and MLP bridges."""
        if self.nn_net is None:
            return self.pullback_cat(g_G_cat)
        xv = x_row.float().detach().cpu().reshape(1, -1).requires_grad_(True)
        with torch.enable_grad():
            g_out = self.forward_cat(xv)
            (gx,) = torch.autograd.grad(g_out, xv, grad_outputs=g_G_cat.float().detach().cpu().reshape(1, -1))
        return gx.detach().reshape(-1).double()


def _train_nn_bridge_split(
    X_tr: torch.Tensor,
    Y_tr: torch.Tensor,
    kind: str,
    seed: int = 7,
    steps: int = 600,
    bs: int = 128,
) -> tuple[nn.Module, tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor], dict[str, Any]]:
    """Train a plain PyTorch `nn.Linear` (`NNLin`) or 2-layer `GELU` MLP (`NNMLP`) with AdamW + 12%-val early stopping.

    Zero ridge, zero CCA, zero IRP, zero SVD — standard supervised deep-learning baseline (matching Claude's `pub_bench_bridges.py`).
    """
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(int(seed))
    n, dx = X_tr.shape
    dy = Y_tr.shape[1]
    perm = torch.randperm(n, generator=torch.Generator().manual_seed(int(seed)))
    n_val = max(int(0.12 * n), min(24, max(n // 5, 8)))
    val_ix, fit_ix = perm[:n_val], perm[n_val:]

    mx = X_tr[fit_ix].float().mean(0, keepdim=True)
    sx = X_tr[fit_ix].float().std(0, keepdim=True).clamp_min(1e-5)
    my = Y_tr[fit_ix].float().mean(0, keepdim=True)
    sy = Y_tr[fit_ix].float().std(0, keepdim=True).clamp_min(1e-5)

    Xf = ((X_tr[fit_ix].float() - mx) / sx).to(dev)
    Yf = ((Y_tr[fit_ix].float() - my) / sy).to(dev)
    Xv = ((X_tr[val_ix].float() - mx) / sx).to(dev)
    Yv = ((Y_tr[val_ix].float() - my) / sy).to(dev)

    if kind == "NNLin":
        if dx <= 4096:
            net: nn.Module = nn.Linear(dx, dy).to(dev)
            lr, wd = 3e-3, 1e-2
        else:
            # Factorized pure linear map (no activation) to avoid 375M-param OOM on raw 29k-71k trunk features
            net = nn.Sequential(nn.Linear(dx, 256, bias=False), nn.Linear(256, dy)).to(dev)
            lr, wd = 1e-3, 1e-2
    elif kind == "NNMLP":
        hid = 512 if dx <= 4096 else 384
        net = nn.Sequential(
            nn.Linear(dx, hid),
            nn.LayerNorm(hid),
            nn.GELU(),
            nn.Dropout(0.20),
            nn.Linear(hid, hid),
            nn.LayerNorm(hid),
            nn.GELU(),
            nn.Dropout(0.20),
            nn.Linear(hid, dy),
        ).to(dev)
        lr, wd = 1.5e-3, 2e-2
    else:
        raise ValueError(f"Unknown NN bridge kind: {kind}")

    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
    bs_use = min(int(bs), int(len(fit_ix)))
    best_val, best_step, best_state = 1e30, 0, None
    g_cpu = torch.Generator().manual_seed(int(seed) + 101)

    with torch.enable_grad():
        for st in range(1, steps + 1):
            net.train()
            ix = torch.randint(0, len(fit_ix), (bs_use,), generator=g_cpu)
            pred = net(Xf[ix])
            loss = F.mse_loss(pred, Yf[ix])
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
                    best_step = st
                    best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}

    if best_state is not None:
        net.load_state_dict(best_state)
    net = net.cpu().eval()
    del Xf, Yf, Xv, Yv, opt, sched
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    return net, (mx.cpu(), sx.cpu(), my.cpu(), sy.cpu()), {"val_std_mse": round(best_val, 4), "best_step": best_step}


def _unmap_g_space_matrix(G_space: GenerativeSpace, block_dims: list[int]) -> tuple[torch.Tensor, torch.Tensor]:
    """Return `(M_g [kg, D_tot], mu_g_raw [D_tot])` such that `G_raw = g_coords @ M_g + mu_g_raw` exactly."""
    V_s = G_space.V.double() * G_space.var.double().sqrt()[None, :]  # [D_tot, kg]
    scales = torch.cat([
        torch.full((d_i,), float(sc_i), dtype=DTYPE64)
        for d_i, sc_i in zip(block_dims, G_space.size)
    ], dim=0)  # [D_tot]
    M_g = (V_s * scales[:, None]).T  # [kg, D_tot]
    mu_g_raw = G_space.mean.double() * scales  # [D_tot]
    return M_g, mu_g_raw


@torch.no_grad()
def fit_unified_hop2(
    X_in: torch.Tensor,
    G_views: list[torch.Tensor],
    P: int,
    hop2_kind: str,
    x_space_for_mrcca: Optional[GenerativeSpace] = None,
    seed: int = 7,
    full_rank_g: bool = False,
    x_view_dims: Optional[list[int]] = None,
    x_unpaired_tables: Optional[list[torch.Tensor]] = None,
    xprot_prior: Optional[dict[str, Any]] = None,
    sample_weights: Optional[torch.Tensor] = None,
    legacy_rawdual_scale: bool = False,
) -> UnifiedHop2Map:
    """Fit Hop 2 bridge (`RawDual`, `Links102`, `FixedMRCCA`, `SplitMRCCA`, `MRCCA`, `Ridge`, `LOO`) and materialize exact `(W_x2g, b_x2g)` + honest OOF."""
    t0 = time.time()
    n, dx = X_in.shape
    block_dims = [int(v.shape[1]) for v in G_views]
    G_cat_true = torch.cat([v.float().cpu() for v in G_views], dim=1)

    if hop2_kind == "Links102":
        assert Links102LinearBridge is not None, "m2_fixed_stitch.py / links102.py not importable"
        # Split X_in back into per-view tables (already centered & block-scaled) for Gen 4 links102!
        if x_view_dims is not None and sum(x_view_dims) == dx:
            X_tabs, off = [], 0
            for d_i in x_view_dims:
                X_tabs.append(X_in[:, off : off + d_i].float().cpu())
                off += d_i
        else:
            X_tabs = [X_in.float().cpu()]
        conf_views = [v.float().cpu() for v in G_views[:3]]
        aff_views = [v.float().cpu() for v in G_views[3:]]
        l_conf = Links102LinearBridge(X_tabs, conf_views, X_unpaired=x_unpaired_tables)
        l_aff = Links102LinearBridge(X_tabs, aff_views, X_unpaired=x_unpaired_tables)
        W_x2g = torch.cat([l_conf.W_raw, l_aff.W_raw], dim=1)
        b_x2g = torch.cat([l_conf.b_raw, l_aff.b_raw], dim=0)
        Y_oof_cat = torch.cat([l_conf.Y_oof, l_aff.Y_oof], dim=1)
        return UnifiedHop2Map(W_x2g, b_x2g, Y_oof_cat, block_dims, P, {
            "hop2": "Links102", "n_fit": n, "fit_s": round(time.time() - t0, 2),
            "conf_r2": l_conf.oof_raw_r2, "aff_r2": l_aff.oof_raw_r2,
            "knows_conf": round(l_conf.knows, 1), "knows_aff": round(l_aff.knows, 1),
        })

    if hop2_kind == "FixedMRCCA":
        assert FixedMultiRidgeCCA is not None, "m2_fixed_stitch.py not importable"
        X_cpu = X_in.float().cpu()
        if x_space_for_mrcca is not None and int(x_space_for_mrcca.axes.shape[1]) == dx:
            X_sp_use = x_space_for_mrcca
            A_use = X_cpu
            M_x_in = None
            mu_x_in = None
        else:
            cap_x = max(8, n - 1)
            X_sp_use = GenerativeSpace(
                [X_cpu], cap=cap_x, view_scale_mode="per_coord",
                compute_fresh=False, compute_even=False, device=torch.device("cpu"),
            )
            A_use = X_sp_use.transform([X_cpu], apply_fresh=False)
            M_x_in = (X_sp_use.axes.double() / float(X_sp_use.size[0]))
            mu_x_in = X_sp_use.mean.double() * float(X_sp_use.size[0])
        conf_views = [v.float().cpu() for v in G_views[:3]]
        aff_views = [v.float().cpu() for v in G_views[3:]]
        conf_dims = block_dims[:3]
        aff_dims = block_dims[3:]
        # ZERO PCA truncation: full rank cap = n - 1 on G_conf, min(256, n - 1) on G_aff!
        G_conf_sp = GenerativeSpace(
            conf_views, cap=max(8, n - 1), view_scale_mode="per_block",
            compute_fresh=False, compute_even=False, device=torch.device("cpu"),
        )
        G_conf_tr = G_conf_sp.transform(conf_views, apply_fresh=False)
        M_conf, mu_conf_raw = _unmap_g_space_matrix(G_conf_sp, conf_dims)
        G_aff_sp = GenerativeSpace(
            aff_views, cap=min(256, max(8, n - 1)), view_scale_mode="per_block",
            compute_fresh=False, compute_even=False, device=torch.device("cpu"),
        )
        G_aff_tr = G_aff_sp.transform(aff_views, apply_fresh=False)
        M_aff, mu_aff_raw = _unmap_g_space_matrix(G_aff_sp, aff_dims)
        mr_conf = FixedMultiRidgeCCA(
            X_sp_use, G_conf_sp, A_use, G_conf_tr,
            y_damping="pop_knee", allow_read_search=False, l1_reg=1e-4,
            weight_mode="raw_mse", simplex_weights=True, use_tx_knee=True, adaptive_rcap=True,
        )
        mr_aff = FixedMultiRidgeCCA(
            X_sp_use, G_aff_sp, A_use, G_aff_tr,
            y_damping="pop_knee", allow_read_search=False, l1_reg=1e-4,
            weight_mode="raw_mse", simplex_weights=True, use_tx_knee=True, adaptive_rcap=True,
        )
        def _to_raw_lin(mr_sub, M_sub, mu_sub):
            W_m = mr_sub.linear_map_in_space("mean").double()
            b_m = (mr_sub.mu_b.double() - mr_sub.mu_a.double() @ W_m).reshape(-1)
            if M_x_in is not None:
                W_x = M_x_in @ W_m
                b_x = b_m - (mu_x_in @ M_x_in) @ W_m
            else:
                W_x, b_x = W_m, b_m
            return W_x @ M_sub, b_x @ M_sub + mu_sub
        W_c, b_c = _to_raw_lin(mr_conf, M_conf, mu_conf_raw)
        W_a, b_a = _to_raw_lin(mr_aff, M_aff, mu_aff_raw)
        W_x2g = torch.cat([W_c, W_a], dim=1)
        b_x2g = torch.cat([b_c, b_a], dim=0)
        Y_oof_cat = torch.cat([
            (mr_conf.Y_oof.double() @ M_conf + mu_conf_raw[None, :]).float(),
            (mr_aff.Y_oof.double() @ M_aff + mu_aff_raw[None, :]).float(),
        ], dim=1)
        return UnifiedHop2Map(W_x2g, b_x2g, Y_oof_cat, block_dims, P, {
            "hop2": "FixedMRCCA", "n_fit": n, "fit_s": round(time.time() - t0, 2),
            "kg_conf": int(G_conf_tr.shape[1]), "kg_aff": int(G_aff_tr.shape[1]),
            "conf_r2": mr_conf.oof_raw_r2, "aff_r2": mr_aff.oof_raw_r2,
        })

    if hop2_kind in ("NNLin", "NNMLP"):
        # Plain PyTorch learned linear layer (`NNLin`) or 2-layer GELU MLP (`NNMLP`), zero ridge/CCA/IRP!
        Xf_all = X_in.float().cpu()
        Yf_all = G_cat_true.float().cpu()
        # Honest 5-fold OOF predictions for logging `m2_oof_rho`
        perm_cv = torch.randperm(n, generator=torch.Generator().manual_seed(int(seed) + 17))
        Y_oof = torch.zeros_like(Yf_all)
        n_folds = 5
        for fi in range(n_folds):
            va = perm_cv[fi::n_folds]
            tr_mask = torch.ones(n, dtype=torch.bool)
            tr_mask[va] = False
            tr = torch.where(tr_mask)[0]
            f_net, (f_mx, f_sx, f_my, f_sy), _ = _train_nn_bridge_split(Xf_all[tr], Yf_all[tr], kind=hop2_kind, seed=int(seed) + 31 * fi, steps=450)
            Y_oof[va] = (f_net((Xf_all[va] - f_mx) / f_sx) * f_sy + f_my).detach().cpu()
        # Final deployment model on all anchors (with 12%-val early stopping)
        net, (mx, sx, my, sy), nn_diag = _train_nn_bridge_split(Xf_all, Yf_all, kind=hop2_kind, seed=int(seed), steps=600)
        tot_var = float((Yf_all - Yf_all.mean(0, keepdim=True)).pow(2).sum().item())
        oof_r2 = round(1.0 - float((Y_oof - Yf_all).pow(2).sum().item()) / max(tot_var, 1e-12), 4)
        if hop2_kind == "NNLin":
            # Exact algebraic folding of the learned affine layer(s) into (W_x2g, b_x2g)
            if isinstance(net, nn.Linear):
                W_std = net.weight.detach().double().T  # [dx, dy]
                b_std = net.bias.detach().double()      # [dy]
            else:
                W_std = net[0].weight.detach().double().T @ net[1].weight.detach().double().T
                b_std = net[1].bias.detach().double()
            sx_d, sy_d = sx.double().reshape(-1), sy.double().reshape(-1)
            mx_d, my_d = mx.double().reshape(-1), my.double().reshape(-1)
            W_eff = (W_std / sx_d[:, None]) * sy_d[None, :]
            b_eff = my_d + b_std * sy_d - (mx_d @ W_eff)
            return UnifiedHop2Map(W_eff.float(), b_eff.float(), Y_oof, block_dims, P, {
                "hop2": "NNLin", "n_fit": n, "fit_s": round(time.time() - t0, 2),
                "oof_r2": oof_r2, **nn_diag,
            })
        return UnifiedHop2Map(None, None, Y_oof, block_dims, P, {
            "hop2": "NNMLP", "n_fit": n, "fit_s": round(time.time() - t0, 2),
            "oof_r2": oof_r2, **nn_diag,
        }, nn_net=net, nn_norm=(mx, sx, my, sy))

    if hop2_kind in ("XProt", "XProtShared"):
        # Cross-protein post-diffusion anchor reuse:
        #   - Shared fixed-dim readout blocks (s_conf_lig, g1_pre, g2_pre): residual-prior LOO ridge W = gamma* W_prior + dW
        #   - Pocket-specific blocks (z_conf_pl, z_conf_lp): Empirical-Bayes COATI-subspace anisotropic LOO ridge (XProt)
        #     or pure target-only dual ridge (XProtShared).
        assert xprot_prior is not None, f"{hop2_kind} requires --xprot-anchor-dirs"
        Xd = X_in.double().cpu()
        mx = Xd.mean(0, keepdim=True)
        Xc = Xd - mx
        U_x, S_x, Vh_x = torch.linalg.svd(Xc, full_matrices=False)
        s2_x = S_x * S_x
        tr_x = max(float(s2_x.sum().item()) / max(n, 1), 1e-12)
        ev_max_x = float(s2_x.max().item()) if s2_x.numel() > 0 else tr_x
        lam_floor_x = 0.0 if (legacy_rawdual_scale or dx > 1024) else max(1.0 * tr_x, 0.01 * ev_max_x)
        lam_grid = tuple(m for m in (1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0) if float(m) * tr_x >= lam_floor_x * 0.999) or (1.0, 3.0, 10.0, 30.0, 100.0, 300.0)
        U32, s2_32 = U_x.float(), s2_x.float()
        filts_x = [s2_32 / (s2_32 + float(m) * tr_x) for m in lam_grid]
        inv_x = [1.0 / (1.0 - ((U32 * U32) @ flt + 1.0 / max(n, 1))).clamp_min(1e-3) for flt in filts_x]

        # Precompute anisotropic SVD transforms once for z_conf_pl/lp when hop2_kind == "XProt"
        aniso_caches = []
        if hop2_kind == "XProt":
            ev_s = xprot_prior["sigma_eigvals"].double()
            U_s = xprot_prior["sigma_eigvecs"].double()
            for a_eb in (0.0, 0.25, 0.5, 0.8):
                sc_h = ((1.0 - a_eb) + a_eb * ev_s).clamp_min(1e-6).sqrt()
                P_h = (U_s * sc_h[None, :]) @ U_s.T
                Xpc = (Xd @ P_h)
                Xpc = Xpc - Xpc.mean(0, keepdim=True)
                Ua, Sa, Vha = torch.linalg.svd(Xpc, full_matrices=False)
                s2a = Sa * Sa
                tra = max(float(s2a.sum().item()) / max(n, 1), 1e-12)
                ev_max_a = float(s2a.max().item()) if s2a.numel() > 0 else tra
                lam_floor_a = 0.0 if (legacy_rawdual_scale or dx > 1024) else max(1.0 * tra, 0.01 * ev_max_a)
                lam_grid_a = tuple(m for m in (1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0) if float(m) * tra >= lam_floor_a * 0.999) or (1.0, 3.0, 10.0, 30.0, 100.0, 300.0)
                Ua32, s2a32 = Ua.float(), s2a.float()
                flts = [s2a32 / (s2a32 + float(m) * tra) for m in lam_grid_a]
                invs = [1.0 / (1.0 - ((Ua32 * Ua32) @ flt + 1.0 / max(n, 1))).clamp_min(1e-3) for flt in flts]
                aniso_caches.append((float(a_eb), P_h, Ua, Sa, Vha, s2a, tra, lam_grid_a, Ua32, flts, invs))

        Ws, bs, oofs, r2s, gammas_sel, alphas_sel = [], [], [], [], [], []
        for bi, v in enumerate(G_views):
            Yd = v.double().cpu()
            my_raw = Yd.mean(0, keepdim=True)
            y_var = max(float((Yd - my_raw).pow(2).mean().item()), 1e-12)
            if bi in (2, 3, 4):
                Wp = xprot_prior["Wp"][bi].double()
                Xp = Xd @ Wp
                best = None
                for g_p in (0.0, 0.25, 0.5, 0.75, 1.0):
                    Y_res = Yd - float(g_p) * Xp
                    ym = Y_res.mean(0, keepdim=True)
                    Yc = Y_res - ym
                    UtY = U_x.T @ Yc
                    Yc32, UtY32 = Yc.float(), UtY.float()
                    for m_lam, flt, inv_d in zip(lam_grid, filts_x, inv_x):
                        Yh = U32 @ (flt[:, None] * UtY32)
                        loo_e = (Yc32 - Yh) * inv_d[:, None]
                        mse = float(loo_e.pow(2).mean().item())
                        if best is None or mse < best[0]:
                            best = (mse, float(g_p), float(m_lam) * tr_x, UtY, ym, (Yd - loo_e.double()).float())
                best_mse, best_g, best_lam, best_UtY, best_ym, best_oof = best
                dW = (Vh_x.T * (S_x / (s2_x + best_lam))[None, :]) @ best_UtY
                W_i = (best_g * Wp + dW).float()
                b_i = (best_ym - mx @ dW).reshape(-1).float()
                gammas_sel.append(best_g)
            elif hop2_kind == "XProt":
                Yc = Yd - my_raw
                Yc32 = Yc.float()
                best = None
                for a_eb, P_h, Ua, Sa, Vha, s2a, tra, lam_grid_a, Ua32, flts, invs in aniso_caches:
                    UtY = Ua.T @ Yc
                    UtY32 = UtY.float()
                    for m_lam, flt, inv_d in zip(lam_grid_a, flts, invs):
                        Yh = Ua32 @ (flt[:, None] * UtY32)
                        loo_e = (Yc32 - Yh) * inv_d[:, None]
                        mse = float(loo_e.pow(2).mean().item())
                        if best is None or mse < best[0]:
                            best = (mse, a_eb, P_h, Sa, Vha, s2a, float(m_lam) * tra, UtY, (Yd - loo_e.double()).float())
                best_mse, best_a, P_h, Sa, Vha, s2a, best_lam, best_UtY, best_oof = best
                W_p_an = (Vha.T * (Sa / (s2a + best_lam))[None, :]) @ best_UtY
                W_i = (P_h @ W_p_an).float()
                b_i = (my_raw - mx @ W_i.double()).reshape(-1).float()
                alphas_sel.append(best_a)
            else:
                Yc = Yd - my_raw
                UtY = U_x.T @ Yc
                Yc32, UtY32 = Yc.float(), UtY.float()
                best = None
                for m_lam, flt, inv_d in zip(lam_grid, filts_x, inv_x):
                    Yh = U32 @ (flt[:, None] * UtY32)
                    loo_e = (Yc32 - Yh) * inv_d[:, None]
                    mse = float(loo_e.pow(2).mean().item())
                    if best is None or mse < best[0]:
                        best = (mse, float(m_lam) * tr_x, UtY, (Yd - loo_e.double()).float())
                best_mse, best_lam, best_UtY, best_oof = best
                W_i = ((Vh_x.T * (S_x / (s2_x + best_lam))[None, :]) @ best_UtY).float()
                b_i = (my_raw - mx @ W_i.double()).reshape(-1).float()
            Ws.append(W_i)
            bs.append(b_i)
            oofs.append(best_oof)
            r2s.append(round(1.0 - best_mse / y_var, 4))
        W_x2g = torch.cat(Ws, dim=1)
        b_x2g = torch.cat(bs, dim=0)
        Y_oof_cat = torch.cat(oofs, dim=1)
        # Pre-flight bridge health check (COATI cliff null-space energy check)
        cliff_pcts = []
        n_act = int((s2_x > 1e-3 * max(ev_max_x, 1e-12)).sum().item())
        if dx <= 1024 and n_act < dx:
            V_act = Vh_x[:n_act].float()
            for W_i in Ws:
                w_tot = float(W_i.pow(2).sum().item()) + 1e-12
                w_in = float((V_act @ W_i).pow(2).sum().item())
                cliff_pcts.append(round(100.0 * max(0.0, 1.0 - w_in / w_tot), 1))
            print(f"[BRIDGE HEALTH {hop2_kind}] n={n} dx={dx} active={n_act}/{dx} r2={r2s} cliff_W_pct={cliff_pcts} gammas={gammas_sel} alphas={alphas_sel}", flush=True)
        return UnifiedHop2Map(W_x2g, b_x2g, Y_oof_cat, block_dims, P, {
            "hop2": hop2_kind, "n_fit": n, "fit_s": round(time.time() - t0, 2),
            "block_r2": r2s, "xprot_gammas": gammas_sel, "xprot_alphas": alphas_sel, "cliff_W_pct": cliff_pcts,
        })

    if hop2_kind == "RawDual":
        # ZERO PCA, ZERO whitening, ZERO truncation: exact closed-form LOO dual ridge directly on raw X_in -> raw G_views!
        # Supports optional positive sample_weights (e.g. w_off=0.10 downweighting off-pocket bimodal decoys while keeping 100% anchors).
        Xd = X_in.double().cpu()
        if sample_weights is not None:
            w = sample_weights.double().cpu().reshape(-1).clamp_min(1e-6)
            w = w * (float(n) / w.sum().clamp_min(1e-12))
            w_prob = w / w.sum()
            sw = w.sqrt()
            mx = (w_prob[:, None] * Xd).sum(0, keepdim=True)
            Xc = Xd - mx
            Xw = Xc * sw[:, None]
            K = Xw @ Xw.T
        else:
            w = None
            w_prob = None
            sw = None
            mx = Xd.mean(0, keepdim=True)
            Xc = Xd - mx
            Xw = Xc
            K = Xc @ Xc.T
        evals, evecs = torch.linalg.eigh(0.5 * (K + K.T))
        evals = evals.clamp_min(0.0)
        tr_m = max(float(evals.mean().item()), 1e-12)
        ev_max = float(evals.max().item()) if evals.numel() > 0 else tr_m
        # Spectral Tikhonov floor for low-D molecular latents (dx <= 1024): prevents forward LOO from picking a=0.01
        # on covariance cliffs (e.g. COATI's 194 near-zero tail dims), which explodes adjoint pullbacks W^T g by 1/sigma_k!
        lam_floor = 0.0 if (legacy_rawdual_scale or dx > 1024) else max(1.0 * tr_m, 0.01 * ev_max)
        a_grid = tuple(a for a in (0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0) if float(a) * tr_m >= lam_floor * 0.999) or (1.0, 3.0, 10.0, 30.0, 100.0, 300.0)
        Ws, bs, oofs, r2s, a_sels = [], [], [], [], []
        for v in G_views:
            Yd = v.double().cpu()
            if w is not None:
                my = (w_prob[:, None] * Yd).sum(0, keepdim=True)
                Yc = Yd - my
                Yw = Yc * sw[:, None]
                y_var = max(float((w_prob[:, None] * Yc.pow(2)).sum(0).mean().item()), 1e-12)
            else:
                my = Yd.mean(0, keepdim=True)
                Yc = Yd - my
                Yw = Yc
                y_var = max(float(Yc.pow(2).mean().item()), 1e-12)
            UtY = evecs.T @ Yw
            best = None
            for a in a_grid:
                lam = float(a) * tr_m
                f = evals / (evals + lam)
                Yw_hat = evecs @ (f[:, None] * UtY)
                h = (evecs * evecs) @ f + (w_prob if w is not None else (1.0 / float(n)))
                loo_err_w = (Yw - Yw_hat) / (1.0 - h).clamp_min(1e-4)[:, None]
                mse = float(loo_err_w.pow(2).mean().item())
                if best is None or mse < best[0]:
                    loo_err_raw = (loo_err_w / sw[:, None]) if w is not None else loo_err_w
                    best = (mse, lam, float(a), Yc - loo_err_raw)
            best_mse, best_lam, best_a, best_oof = best
            alpha_dual = evecs @ ((1.0 / (evals + best_lam))[:, None] * UtY)
            W_i = (Xw.T @ alpha_dual).float()
            b_i = (my - mx @ W_i.double()).reshape(-1).float()
            Ws.append(W_i)
            bs.append(b_i)
            oofs.append((my + best_oof).float())
            r2s.append(round(1.0 - best_mse / y_var, 4))
            a_sels.append(best_a)
        W_x2g = torch.cat(Ws, dim=1)
        b_x2g = torch.cat(bs, dim=0)
        Y_oof_cat = torch.cat(oofs, dim=1)
        cliff_pcts = []
        if dx <= 1024:
            # Measure fraction of ||W_i||_F^2 lying in dead latent cliff dims (ev <= 1e-3 * ev_max)
            act_idx = torch.where(evals > 1e-3 * max(ev_max, 1e-12))[0]
            n_act = int(act_idx.numel())
            if n_act > 0 and n_act < dx:
                V_act = ((Xw.T @ evecs[:, act_idx]) / evals[act_idx].sqrt()[None, :]).T.float()  # [n_act, dx]
                for W_i in Ws:
                    w_tot = float(W_i.pow(2).sum().item()) + 1e-12
                    w_in = float((V_act @ W_i).pow(2).sum().item())
                    cliff_pcts.append(round(100.0 * max(0.0, 1.0 - w_in / w_tot), 1))
            print(f"[BRIDGE HEALTH RawDual] n={n} dx={dx} active={n_act}/{dx} a={a_sels} r2={r2s} cliff_W_pct={cliff_pcts} lam_floor={lam_floor:.1f}", flush=True)
            if cliff_pcts and max(cliff_pcts) > 35.0:
                print(f"[WARNING: LATENT CLIFF EXPLOSION] max cliff_W_pct={max(cliff_pcts):.1f}% — check regularization!", flush=True)
        diag_rd: dict[str, Any] = {
            "hop2": "RawDual", "n_fit": n, "fit_s": round(time.time() - t0, 2), "block_r2": r2s,
            "chosen_a": a_sels, "cliff_W_pct": cliff_pcts,
        }
        if w is not None:
            diag_rd["weighted"] = True
        return UnifiedHop2Map(W_x2g, b_x2g, Y_oof_cat, block_dims, P, diag_rd)

    if hop2_kind == "Ridge":
        Ws, bs, oofs, r2s = [], [], [], []
        for v in G_views:
            br = FiveFoldCVRidge(X_in, v, seed=seed)
            Ws.append(br.W.double())
            b_i = (br.mu_y - br.mu_x @ br.W.double()).reshape(-1)
            bs.append(b_i)
            oofs.append(br.Y_oof.float())
            r2s.append(round(br.oof_r2, 4))
        W_x2g = torch.cat(Ws, dim=1)
        b_x2g = torch.cat(bs, dim=0)
        Y_oof_cat = torch.cat(oofs, dim=1)
        return UnifiedHop2Map(W_x2g, b_x2g, Y_oof_cat, block_dims, P, {
            "hop2": "Ridge", "n_fit": n, "fit_s": round(time.time() - t0, 2), "block_r2": r2s,
        })

    # Multi-view GenerativeSpace for G_post (shared by LOO and MRCCA!)
    cap_g = min(256, max(8, n - 2))
    G_space = GenerativeSpace(
        [v.float().cpu() for v in G_views],
        cap=cap_g,
        view_scale_mode="per_block",
        compute_fresh=False,
        compute_even=True,
        device=torch.device("cpu"),
    )
    G_tr = G_space.transform([v.float().cpu() for v in G_views], apply_fresh=False)  # [N, kg]
    M_g, mu_g_raw = _unmap_g_space_matrix(G_space, block_dims)  # [kg, D_tot], [D_tot]

    if hop2_kind == "LOO":
        br = PerTargetLOORidge(X_in, G_tr, min_r2=0.005)
        W_sp = br.W.double()
        b_sp = (br.mu_y - br.mu_x @ W_sp).reshape(-1)
        W_x2g = W_sp @ M_g
        b_x2g = b_sp @ M_g + mu_g_raw
        Y_oof_cat = (br.Y_oof.double() @ M_g + mu_g_raw[None, :]).float()
        return UnifiedHop2Map(W_x2g, b_x2g, Y_oof_cat, block_dims, P, {
            "hop2": "LOO", "n_fit": n, "fit_s": round(time.time() - t0, 2),
            "n_active_gpc": br.n_active, "kg": int(G_tr.shape[1]), "top20_r2": round(br.top20_r2, 4),
        })

    if hop2_kind in ("MRCCA", "SplitMRCCA"):
        # Build or use X_space matching X_in.
        # Notice: if x_space_for_mrcca is provided AND its dimension matches dx, reuse its unlabeled axes/var/reads!
        # Otherwise construct a fresh GenerativeSpace directly on X_in.
        X_cpu = X_in.float().cpu()
        if x_space_for_mrcca is not None and int(x_space_for_mrcca.axes.shape[1]) == dx:
            X_sp_use = x_space_for_mrcca
            A_use = X_cpu
            M_x_in = None
            mu_x_in = None
        else:
            cap_x = min(256, max(8, n - 2))
            X_sp_use = GenerativeSpace(
                [X_cpu], cap=cap_x, view_scale_mode="per_coord",
                compute_fresh=False, compute_even=True, device=torch.device("cpu"),
            )
            A_use = X_sp_use.transform([X_cpu], apply_fresh=False)
            # X_cpu -> A_use: (X_cpu / size[0] - mean) @ axes
            M_x_in = (X_sp_use.axes.double() / float(X_sp_use.size[0]))  # [dx, kx]
            mu_x_in = X_sp_use.mean.double() * float(X_sp_use.size[0])  # [dx]

        allow_rs = (int(A_use.shape[1]) <= 512)

        if hop2_kind == "SplitMRCCA":
            # Fix C2: Fit SEPARATE MultiRidgeCCA bridges for Confidence (3 blocks, 4,992 D) vs Affinity (2 blocks, 256 D)
            # so high-SNR affinity blocks cannot hijack whitened cond_nll regularization away from confidence blocks!
            conf_views = [v.float().cpu() for v in G_views[:3]]
            aff_views = [v.float().cpu() for v in G_views[3:]]
            conf_dims = block_dims[:3]
            aff_dims = block_dims[3:]

            # Always cap confidence G-space at 384 PCs (unbounded N-2 explodes cond_nll / OOF rho)
            cap_conf = min(384, max(8, n - 2))
            cap_aff = min(256, max(8, n - 2))  # 256 raw dims total -> zero PCA truncation!

            G_conf_sp = GenerativeSpace(
                conf_views, cap=cap_conf, view_scale_mode="per_block",
                compute_fresh=False, compute_even=True, device=torch.device("cpu"),
            )
            G_conf_tr = G_conf_sp.transform(conf_views, apply_fresh=False)
            M_conf, mu_conf_raw = _unmap_g_space_matrix(G_conf_sp, conf_dims)

            G_aff_sp = GenerativeSpace(
                aff_views, cap=cap_aff, view_scale_mode="per_block",
                compute_fresh=False, compute_even=True, device=torch.device("cpu"),
            )
            G_aff_tr = G_aff_sp.transform(aff_views, apply_fresh=False)
            M_aff, mu_aff_raw = _unmap_g_space_matrix(G_aff_sp, aff_dims)

            mr_conf = MultiRidgeCCA(
                X_sp_use, G_conf_sp, A_use, G_conf_tr,
                y_damping="sample", allow_read_search=allow_rs, l1_reg=1e-4,
                weight_mode="cond_nll", simplex_weights=False,
                use_tx_knee=True, adaptive_rcap=True, use_near=False,
            )
            mr_aff = MultiRidgeCCA(
                X_sp_use, G_aff_sp, A_use, G_aff_tr,
                y_damping="sample", allow_read_search=allow_rs, l1_reg=1e-4,
                weight_mode="cond_nll", simplex_weights=False,
                use_tx_knee=True, adaptive_rcap=True, use_near=False,
            )

            def _to_raw_linear(mr_sub, M_sub, mu_sub):
                W_m = mr_sub.linear_map_in_space("mean").double()
                b_m = (mr_sub.mu_b.double() - mr_sub.mu_a.double() @ W_m).reshape(-1)
                if M_x_in is not None:
                    W_x = M_x_in @ W_m
                    b_x = b_m - (mu_x_in @ M_x_in) @ W_m
                else:
                    W_x, b_x = W_m, b_m
                return W_x @ M_sub, b_x @ M_sub + mu_sub

            W_c, b_c = _to_raw_linear(mr_conf, M_conf, mu_conf_raw)
            W_a, b_a = _to_raw_linear(mr_aff, M_aff, mu_aff_raw)
            W_x2g = torch.cat([W_c, W_a], dim=1)
            b_x2g = torch.cat([b_c, b_a], dim=0)

            br_mon_c = FiveFoldCVRidge(A_use, G_conf_tr, seed=seed)
            br_mon_a = FiveFoldCVRidge(A_use, G_aff_tr, seed=seed)
            Y_oof_cat = torch.cat([
                (br_mon_c.Y_oof.double() @ M_conf + mu_conf_raw[None, :]).float(),
                (br_mon_a.Y_oof.double() @ M_aff + mu_aff_raw[None, :]).float(),
            ], dim=1)
            return UnifiedHop2Map(W_x2g, b_x2g, Y_oof_cat, block_dims, P, {
                "hop2": "SplitMRCCA", "n_fit": n, "fit_s": round(time.time() - t0, 2),
                "kg_conf": int(G_conf_tr.shape[1]), "kg_aff": int(G_aff_tr.shape[1]),
                "oof_cnll": round(float(mr_conf.oof_cond_nll + mr_aff.oof_cond_nll), 2),
                "cnll_conf": round(float(mr_conf.oof_cond_nll), 2),
                "cnll_aff": round(float(mr_aff.oof_cond_nll), 2),
            })

        mr = MultiRidgeCCA(
            X_sp_use, G_space, A_use, G_tr,
            y_damping="sample", allow_read_search=allow_rs, l1_reg=1e-4,
            weight_mode="cond_nll", simplex_weights=False,
            use_tx_knee=True, adaptive_rcap=True, use_near=False,
        )
        W_mr = mr.linear_map_in_space("mean").double()  # [kx, kg]
        b_mr = (mr.mu_b.double() - mr.mu_a.double() @ W_mr).reshape(-1)  # [kg]
        if M_x_in is not None:
            W_x2sp = M_x_in @ W_mr
            b_x2sp = b_mr - (mu_x_in @ M_x_in) @ W_mr
        else:
            W_x2sp = W_mr
            b_x2sp = b_mr

        W_x2g = W_x2sp @ M_g
        b_x2g = b_x2sp @ M_g + mu_g_raw

        # Honest 5-fold OOF prediction for MRCCA monitoring
        if n <= 220:
            k_f = min(5, max(2, n // 6))
            rng = np.random.default_rng(seed)
            perm = rng.permutation(n)
            folds = [perm[i::k_f] for i in range(k_f)]
            G_oof_sp = torch.zeros_like(G_tr)
            for fi in range(k_f):
                va = folds[fi]
                tr = np.concatenate([folds[j] for j in range(k_f) if j != fi])
                mr_f = MultiRidgeCCA(
                    X_sp_use, G_space, A_use[tr], G_tr[tr],
                    y_damping="sample", allow_read_search=False, l1_reg=1e-4,
                    weight_mode="cond_nll", simplex_weights=False,
                    use_tx_knee=True, adaptive_rcap=True, use_near=False,
                )
                G_oof_sp[va] = mr_f.predict_y_space(A_use[va], mode="mean")
            Y_oof_cat = (G_oof_sp.double() @ M_g + mu_g_raw[None, :]).float()
        else:
            br_mon = FiveFoldCVRidge(A_use, G_tr, seed=seed)
            Y_oof_cat = (br_mon.Y_oof.double() @ M_g + mu_g_raw[None, :]).float()

        return UnifiedHop2Map(W_x2g, b_x2g, Y_oof_cat, block_dims, P, {
            "hop2": "MRCCA", "n_fit": n, "fit_s": round(time.time() - t0, 2),
            "kg": int(G_tr.shape[1]), "oof_cnll": round(float(mr.oof_cond_nll), 2),
        })

    raise ValueError(f"Unknown hop2_kind: {hop2_kind}")


@torch.no_grad()
def fresh_grad_to_unfresh_grad(g_A_fresh: torch.Tensor, x_space: GenerativeSpace) -> torch.Tensor:
    g = g_A_fresh.double().reshape(-1)
    if x_space.new_var is not None:
        inv_s = x_space.new_var.double().to(g.device).clamp_min(0.05).rsqrt()
        g = g * inv_s
    return g


@torch.no_grad()
def mrcca_pullback_b(g_A_unfresh: torch.Tensor, mr: MultiRidgeCCA, x_space: GenerativeSpace, use_fresh_damp: bool = True) -> torch.Tensor:
    g = g_A_unfresh.double().reshape(1, -1)
    if use_fresh_damp and x_space.new_var is not None:
        g = g * x_space.new_var.double().to(g.device).clamp_min(0.05).rsqrt()[None, :]
    W = mr.linear_map_in_space("mean").double().to(g.device)
    return (g @ W).reshape(-1)


@torch.no_grad()
def b_grad_to_raw_dz(g_B: torch.Tensor, y_space: GenerativeSpace) -> torch.Tensor:
    dev = y_space.V.device
    b = g_B.to(dev, DTYPE64).reshape(1, -1)
    bn = b.norm().clamp_min(1e-12)
    b_hat = b / bn
    V_s = y_space.V.double() * y_space.var.double().sqrt()[None, :]
    return ((b_hat @ V_s.T) * float(y_space.size[0])).float().reshape(-1)


# ---------------------------------------------------------------------------
# Resident Boltz-2 Engine (Readout Heads + Folding + Trunks)
# ---------------------------------------------------------------------------

class M2BoltzEngine:
    def __init__(self, seq: str, ppos: list[int], msa_path: Optional[str], trunk_mode: str = "blind"):
        vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024.0 ** 3) if torch.cuda.is_available() else 0.0
        print(f"[ENGINE] Initializing ResidentBoltzWorker (VRAM={vram_gb:.1f} GB, trunk_mode={trunk_mode})...", flush=True)
        self.worker = ResidentBoltzWorker(force_no_kernels=False, offload_idle=None)
        torch.set_grad_enabled(True)
        self.device = self.worker.device
        self.amp_dtype = self.worker.amp_dtype
        self.seq = seq
        self.ppos = list(ppos)
        self.p0 = [p - 1 for p in self.ppos]
        self.msa_path = msa_path
        self.trunk_mode = str(trunk_mode)
        self.p_idx = torch.tensor(self.p0, dtype=torch.long, device=self.device)
        self.worker._activate("conf")
        self.worker._activate("aff")
        self.worker._activate("conf")
        for p in self.worker.conf_model.parameters():
            p.requires_grad_(False)
        for p in self.worker.aff_model.parameters():
            p.requires_grad_(False)
        # Note: readout heads stay on their model's resident device (accessed via .to(w_dev)/.to(a_dev)
        # without moving full checkpoints).
        self.post_cache: dict[str, dict[str, Any]] = {}
        self.fold_cache: dict[str, dict[str, Any]] = {}
        self.trunk_cache: dict[str, dict[str, Any]] = {}

    def _build_dm(self, smis: list[str], tmp_dir: Path, with_affinity: bool = True, with_pocket: bool = False, max_msa_seqs: int = 8192):
        yd = tmp_dir / "yamls"
        od = tmp_dir / "out"
        yd.mkdir(parents=True, exist_ok=True)
        msa_val = str(Path(self.msa_path).resolve()) if self.msa_path else "empty"
        cstr = ", ".join(f"[A, {p}]" for p in self.ppos)
        cid2s = {}
        yaml_paths = []
        for s in smis:
            cid = f"c_{hashlib.sha256(s.encode()).hexdigest()[:12]}"
            cid2s[cid] = s
            y = (
                "version: 1\nsequences:\n"
                f"  - protein:\n      id: A\n      sequence: {self.seq}\n      msa: {msa_val}\n"
                f"  - ligand:\n      id: B\n      smiles: '{s}'\n"
            )
            if with_pocket:
                y += (
                    "constraints:\n  - pocket:\n      binder: B\n"
                    f"      contacts: [{cstr}]\n      max_distance: 6.0\n      force: false\n"
                )
            if with_affinity:
                y += "properties:\n  - affinity:\n      binder: B\n"
            yp = yd / f"{cid}.yaml"
            yp.write_text(y)
            yaml_paths.append(yp)
        proc_dir = self.worker._preprocess_yamls(yaml_paths, od, msa_path=self.msa_path, max_msa_seqs=max_msa_seqs)
        manifest = Manifest.load(proc_dir / "manifest.json")
        return proc_dir, od, manifest, cid2s

    @torch.no_grad()
    def extract_trunks_batch(self, smis: list[str], layers: list[int] = [21, 42, 63]) -> None:
        todo = [
            s for s in smis
            if (s not in self.trunk_cache) or any(li not in self.trunk_cache[s]["layers"] for li in layers)
        ]
        if not todo:
            return
        tmp_dir = Path(tempfile.mkdtemp(prefix="m2_trk_"))
        hooks = []
        use_pkt = (self.trunk_mode == "pocket")
        try:
            proc_dir, od, manifest, cid2s = self._build_dm(todo, tmp_dir, with_affinity=False, with_pocket=use_pkt, max_msa_seqs=1024)
            if not manifest.records:
                return
            dm = Boltz2InferenceDataModule(
                manifest=manifest, target_dir=proc_dir / "structures", msa_dir=proc_dir / "msa",
                mol_dir=self.worker.mol_dir, num_workers=0,
                constraints_dir=proc_dir / "constraints" if (proc_dir / "constraints").exists() else None,
                template_dir=proc_dir / "templates" if (proc_dir / "templates").exists() else None,
                extra_mols_dir=proc_dir / "mols" if (proc_dir / "mols").exists() else None,
            )
            dm.setup("predict")
            self.worker._activate("conf")
            cm = self.worker.conf_model
            cm.skip_run_structure = True
            cm.confidence_prediction = False
            cm.affinity_prediction = False
            cm.msa_module.subsample_msa = False
            cb = torch.linspace(cm.min_dist, cm.max_dist, cm.num_bins, device=self.device) < 8.0
            pf_mod = cm.pairformer_module._orig_mod if getattr(cm, "is_pairformer_compiled", False) else cm.pairformer_module
            n_blocks = len(pf_mod.layers)
            valid_layers = sorted(set(min(max(0, l), n_blocks - 1) for l in layers))
            captured: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
            for l_idx in valid_layers:
                if l_idx == n_blocks - 1:
                    continue
                def _make_hook(li):
                    def _hook(_mod, _inp, out):
                        s_o, z_o = out
                        captured[li] = (s_o[0].detach().float(), z_o[0].detach().float())
                    return _hook
                hooks.append(pf_mod.layers[l_idx].register_forward_hook(_make_hook(l_idx)))

            for b in dm.predict_dataloader():
                rid = b["record"][0].id
                s = cid2s[rid]
                captured.clear()
                bd = _to_device(b, self.device)
                with torch.amp.autocast(self.device.type, dtype=self.amp_dtype, enabled=(self.device.type == "cuda")):
                    o = cm(bd, recycling_steps=0)
                s_fin, z_fin = o["s"][0].float(), o["z"][0].float()
                cp = torch.softmax(o["pdistogram"][0, :, :, 0, :].float(), dim=-1)[..., cb].sum(-1)
                pad = bd["token_pad_mask"][0].bool()
                prot_idx = torch.where((bd["mol_type"][0] == 0) & pad)[0]
                lig_idx = torch.where((bd["mol_type"][0] != 0) & pad)[0]
                pt = prot_idx[self.p_idx]
                c_mean = float(cp[pt][:, lig_idx].max(dim=0).values.mean().item())
                entry: dict[str, Any] = self.trunk_cache.get(s, {"layers": {}, "c_mean": c_mean})
                entry["c_mean"] = c_mean
                for l_idx in valid_layers:
                    sl, zl = (s_fin, z_fin) if l_idx == n_blocks - 1 else captured[l_idx]
                    z_pl, s_pkt, s_lig = _pool_sz(sl, zl, pt, lig_idx)
                    entry["layers"][l_idx] = {"z_pl": z_pl, "s_pkt": s_pkt, "s_lig": s_lig}
                self.trunk_cache[s] = entry
        finally:
            for h in hooks:
                h.remove()
            shutil.rmtree(tmp_dir, ignore_errors=True)

    @torch.no_grad()
    def fold_and_capture_batch(
        self, smis: list[str], seed: int, obj_name: str, c_aff: float = 0.3, rec: int = 3, steps: int = 25,
    ) -> list[dict[str, Any]]:
        todo = [s for s in smis if s not in self.fold_cache or s not in self.post_cache]
        if todo:
            seed_everything(int(seed), workers=False)
            tmp_dir = Path(tempfile.mkdtemp(prefix="m2_fld_"))
            hooks = []
            try:
                proc_dir, od, manifest, cid2s = self._build_dm(todo, tmp_dir, with_affinity=True, with_pocket=False, max_msa_seqs=8192)
                pred_root = od / "predictions"
                pred_root.mkdir(parents=True, exist_ok=True)
                lig_plddt_map: dict[str, float] = {}
                if manifest.records:
                    self.worker._activate("conf")
                    cm = self.worker.conf_model
                    cm.skip_run_structure = False
                    cm.confidence_prediction = True
                    cm.affinity_prediction = False
                    cm.msa_module.subsample_msa = True
                    cm.predict_args = {
                        "recycling_steps": rec, "sampling_steps": steps, "diffusion_samples": 1,
                        "max_parallel_samples": 1, "write_confidence_summary": True,
                        "write_full_pae": True, "write_full_pde": False,
                    }
                    dm = Boltz2InferenceDataModule(
                        manifest=manifest, target_dir=proc_dir / "structures", msa_dir=proc_dir / "msa",
                        mol_dir=self.worker.mol_dir, num_workers=0,
                        extra_mols_dir=proc_dir / "mols" if (proc_dir / "mols").exists() else None,
                    )
                    dm.setup("predict")
                    writer = BoltzWriter(
                        data_dir=proc_dir / "structures", output_dir=pred_root, output_format="pdb",
                        boltz2=True, write_embeddings=False,
                    )
                    cap_conf: dict[str, torch.Tensor] = {}
                    ch = cm.confidence_module.confidence_heads

                    def _hk_ch_pre(_mod, args, kwargs):
                        s_c = kwargs["s"] if "s" in kwargs else args[0]
                        z_c = kwargs["z"] if "z" in kwargs else args[1]
                        cap_conf["s_conf"] = s_c[0].detach().float()
                        cap_conf["z_conf"] = z_c[0].detach().float()

                    hooks.append(ch.register_forward_pre_hook(_hk_ch_pre, with_kwargs=True))
                    for bi, b in enumerate(dm.predict_dataloader()):
                        rid = b["record"][0].id
                        s = cid2s[rid]
                        cap_conf.clear()
                        bd = _to_device(b, self.device)
                        with torch.amp.autocast(self.device.type, dtype=self.amp_dtype, enabled=(self.device.type == "cuda")):
                            pred = cm.predict_step(bd, bi)
                        writer.write_on_batch_end(None, None, pred, [], bd, bi, 0)
                        if "z_conf" in cap_conf and "s_conf" in cap_conf:
                            pad = bd["token_pad_mask"][0].bool()
                            prot_idx = torch.where((bd["mol_type"][0] == 0) & pad)[0]
                            lig_idx = torch.where((bd["mol_type"][0] != 0) & pad)[0]
                            pt = prot_idx[self.p_idx]
                            self.post_cache[s] = {
                                "z_conf_pl": cap_conf["z_conf"][pt][:, lig_idx].mean(dim=1).cpu(),
                                "z_conf_lp": cap_conf["z_conf"][lig_idx][:, pt].mean(dim=0).cpu(),
                                "s_conf_lig": cap_conf["s_conf"][lig_idx].mean(dim=0).cpu(),
                                "n_lig_tokens": int(len(lig_idx)),
                            }
                            try:
                                if isinstance(pred, dict) and pred.get("plddt") is not None:
                                    pl = pred["plddt"].detach().float()
                                    if pl.ndim >= 2:
                                        pl = pl[0]
                                    if pl.shape[0] == pad.shape[0]:
                                        lig_plddt_map[s] = round(float(pl[lig_idx].mean().item()), 4)
                            except Exception:
                                pass
                    for h in hooks:
                        h.remove()
                    hooks.clear()

                    aff_records = [r for r in manifest.records if r.affinity and (pred_root / r.id / f"pre_affinity_{r.id}.npz").exists()]
                    if aff_records:
                        self.worker._activate("aff")
                        am = self.worker.aff_model
                        am.msa_module.subsample_msa = True
                        am.predict_args = {
                            "recycling_steps": 5, "sampling_steps": steps, "diffusion_samples": 1,
                            "max_parallel_samples": 1, "write_confidence_summary": False,
                            "write_full_pae": False, "write_full_pde": False,
                        }
                        dm_aff = Boltz2InferenceDataModule(
                            manifest=Manifest(aff_records), target_dir=pred_root, msa_dir=proc_dir / "msa",
                            mol_dir=self.worker.mol_dir, num_workers=0,
                            extra_mols_dir=proc_dir / "mols" if (proc_dir / "mols").exists() else None,
                            override_method="other", affinity=True,
                        )
                        dm_aff.setup("predict")
                        aff_writer = BoltzAffinityWriter(data_dir=proc_dir / "structures", output_dir=pred_root)
                        cap_aff: dict[str, torch.Tensor] = {}

                        def _mk_aff_pre(key):
                            def _hk(_mod, args):
                                cap_aff[key] = args[0][0].detach().float().cpu()
                            return _hk

                        hooks.append(am.affinity_module1.affinity_heads.affinity_out_mlp.register_forward_pre_hook(_mk_aff_pre("g1")))
                        if getattr(am, "affinity_ensemble", False):
                            hooks.append(am.affinity_module2.affinity_heads.affinity_out_mlp.register_forward_pre_hook(_mk_aff_pre("g2")))
                        for bi, b in enumerate(dm_aff.predict_dataloader()):
                            rid = b["record"][0].id
                            s = cid2s[rid]
                            cap_aff.clear()
                            bd = _to_device(b, self.device)
                            with torch.amp.autocast(self.device.type, dtype=self.amp_dtype, enabled=(self.device.type == "cuda")):
                                pred = am.predict_step(bd, bi)
                            aff_writer.write_on_batch_end(None, None, pred, [], bd, bi, 0)
                            if s in self.post_cache and "g1" in cap_aff:
                                self.post_cache[s]["g1_pre"] = cap_aff["g1"]
                                self.post_cache[s]["g2_pre"] = cap_aff.get("g2", cap_aff["g1"].clone())
                        for h in hooks:
                            h.remove()
                        hooks.clear()

                for cid, s in cid2s.items():
                    cdir = pred_root / cid
                    conf_p = cdir / f"confidence_{cid}_model_0.json"
                    aff_p = cdir / f"affinity_{cid}.json"
                    pae_p = cdir / f"pae_{cid}_model_0.npz"
                    pdb_p = cdir / f"{cid}_model_0.pdb"
                    if conf_p.exists() and aff_p.exists() and pae_p.exists() and pdb_p.exists() and s in self.post_cache and "g1_pre" in self.post_cache[s]:
                        cf, af = json.loads(conf_p.read_text()), json.loads(aff_p.read_text())
                        m = Chem.MolFromSmiles(s)
                        ipsae = compute_ipsae(pae_p, len(self.seq))
                        pkt_ipsae = compute_ipsae(pae_p, len(self.seq), pocket_idx=self.p0)
                        pkt_occ = compute_pkt_occ_pdb(pdb_p, self.p0)
                        g3_ok = bool(check_3d_pass(pdb_p, vdw_scale=0.75))
                        aff_prob = float(af.get("affinity_probability_binary", 0.0))
                        aff_val = float(af.get("affinity_pred_value", 2.0))
                        qed_v = round(float(QED.qed(m)), 3) if m else 0.0
                        sa_v = round(float(sascorer.calculateScore(m)), 2) if m else 5.0
                        mw_v = round(float(Descriptors.MolWt(m)), 1) if m else 380.0
                        ha_v = int(m.GetNumHeavyAtoms()) if m else 26
                        self.fold_cache[s] = {
                            "ok": True, "smiles": s,
                            "ipsae": round(ipsae, 4), "pkt_ipsae": round(pkt_ipsae, 4),
                            "pkt_occ": round(float(pkt_occ), 4),
                            "iptm": round(float(cf.get("iptm", 0.0)), 4),
                            "aff_prob": round(aff_prob, 4), "aff_val": round(aff_val, 4),
                            "lig_plddt": lig_plddt_map.get(s, 0.75),
                            "g3": g3_ok, "g3_75": g3_ok,
                            "qed": qed_v, "sa": sa_v, "mw": mw_v, "ha": ha_v,
                        }
                    else:
                        self.fold_cache[s] = {"ok": False, "smiles": s}
            finally:
                for h in hooks:
                    h.remove()
                shutil.rmtree(tmp_dir, ignore_errors=True)

        out = []
        for s in smis:
            r = dict(self.fold_cache.get(s, {"ok": False, "smiles": s}))
            if r.get("ok"):
                r["J"] = round(
                    scalar_objective(
                        obj_name, r["pkt_ipsae"], r["aff_prob"], r["aff_val"],
                        r["qed"], r["sa"], r["g3"], c_aff=c_aff,
                        pkt_occ=r["pkt_occ"], lig_plddt=r.get("lig_plddt", 0.75),
                    ),
                    4,
                )
                r["J_bal"] = round(
                    balanced_objective(
                        r["pkt_ipsae"], r["aff_prob"], r["aff_val"],
                        r["qed"], r["sa"], r["g3"], c_aff=c_aff, pkt_occ=r["pkt_occ"], w_qed=0.50,
                    ),
                    4,
                )
            out.append(r)
        return out

    def eval_frozen_readout_heads(
        self, zc_pl, zc_lp, sc_lig, g1_pre, g2_pre, mw, n_lig_tokens, obj_name: str = "balanced", c_aff: float = 0.3,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        w = OBJECTIVES[obj_name]
        ch = self.worker.conf_model.confidence_module.confidence_heads
        pae_proj = ch.to_pae_inter_logits if ch.use_separate_heads else ch.to_pae_logits
        w_dev = next(pae_proj.parameters()).device
        w_dt = next(pae_proj.parameters()).dtype
        logits_pl = pae_proj(zc_pl.to(w_dev, w_dt)).float()
        logits_lp = pae_proj(zc_lp.to(w_dev, w_dt)).float()
        pae_pl = compute_aggregated_metric(logits_pl, end=32)
        pae_lp = compute_aggregated_metric(logits_lp, end=32)
        P = zc_pl.shape[1]
        n_lig_t = torch.as_tensor(n_lig_tokens, dtype=torch.float32, device=pae_pl.device).reshape(-1)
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
            lig_plddt = compute_aggregated_metric(ch.to_plddt_logits(sc_lig.to(w_dev, w_dt)).float(), end=1.0)
        else:
            lig_plddt = torch.full((zc_pl.shape[0],), 0.75, device=w_dev, dtype=torch.float32)

        w_plddt_eff = 0.0 if obj_name == "balanced" else (0.35 * float(w["w_plddt"]))
        L_head = w["w_ip"] * torch.log(pkt_ip.clamp(0.05, 0.995)) + w_plddt_eff * torch.log(lig_plddt.clamp(0.05, 0.995))
        aff_p = torch.full_like(pkt_ip, 0.5)
        aff_v_mw = torch.zeros_like(pkt_ip)

        if w["w_ap"] > 0.0 or w["w_av"] > 0.0:
            am = self.worker.aff_model
            h1 = am.affinity_module1.affinity_heads
            a_dev = next(h1.parameters()).device
            a_dt = next(h1.parameters()).dtype
            gp1 = h1.affinity_out_mlp(g1_pre.to(a_dev, a_dt))
            v1 = h1.to_affinity_pred_value(gp1).reshape(-1).float()
            p1 = torch.sigmoid(h1.to_affinity_logits_binary(h1.to_affinity_pred_score(gp1)).reshape(-1).float())
            if getattr(am, "affinity_ensemble", False):
                h2 = am.affinity_module2.affinity_heads
                gp2 = h2.affinity_out_mlp(g2_pre.to(a_dev, a_dt))
                v2 = h2.to_affinity_pred_value(gp2).reshape(-1).float()
                p2 = torch.sigmoid(h2.to_affinity_logits_binary(h2.to_affinity_pred_score(gp2)).reshape(-1).float())
                aff_p = 0.5 * (p1 + p2)
                aff_v_raw = 0.5 * (v1 + v2)
            else:
                aff_p, aff_v_raw = p1, v1
            aff_v_mw = compute_mw_corr_aff_val(aff_v_raw, mw)
            L_head = (
                L_head.to(aff_p.device)
                + w["w_ap"] * torch.log(aff_p.clamp(0.05, 0.995))
                + w["w_av"] * torch.log(torch.sigmoid((-aff_v_mw - float(c_aff)) / 0.55).clamp(0.02, 0.995))
            )

        return L_head, {"pkt_ip": pkt_ip, "aff_p": aff_p, "aff_v": aff_v_mw, "lig_plddt": lig_plddt}

    def compute_m2_head_gradients_cat(self, anchor_smis: list[str], obj_name: str, c_aff: float) -> torch.Tensor:
        """Exact concatenated gradient `[K, D_tot]` of `L_head` w.r.t. true `G_post` at each anchor."""
        grads = []
        for smi in anchor_smis:
            post = self.post_cache[smi]
            mw = float(self.fold_cache[smi].get("mw", 380.0))
            n_lig = int(post.get("n_lig_tokens", 26))
            zc_pl = post["z_conf_pl"].unsqueeze(0).clone().detach().float().requires_grad_(True)
            zc_lp = post["z_conf_lp"].unsqueeze(0).clone().detach().float().requires_grad_(True)
            sc_lig = post["s_conf_lig"].unsqueeze(0).clone().detach().float().requires_grad_(True)
            g1 = post["g1_pre"].unsqueeze(0).clone().detach().float().requires_grad_(True)
            g2 = post["g2_pre"].unsqueeze(0).clone().detach().float().requires_grad_(True)
            with torch.enable_grad():
                L, _ = self.eval_frozen_readout_heads(zc_pl, zc_lp, sc_lig, g1, g2, mw=mw, n_lig_tokens=n_lig, obj_name=obj_name, c_aff=c_aff)
                L.sum().backward()
            parts = [
                t.grad.detach().reshape(-1).cpu() if t.grad is not None else torch.zeros_like(t).reshape(-1).cpu()
                for t in (zc_pl, zc_lp, sc_lig, g1, g2)
            ]
            grads.append(torch.cat(parts, dim=0))
        return torch.stack(grads, dim=0)

    def multistep_readout_ascent(
        self,
        X_anc: torch.Tensor,
        anchor_smis: list[str],
        hop2_map: UnifiedHop2Map,
        obj_name: str,
        c_aff: float,
        n_steps: int = 24,
        lr: float = 0.03,
        max_radius: float = 0.50,
        ckpt_steps: Sequence[int] = (8, 16, 24),
        x_ref_rms: Optional[float] = None,
        whitened_space: bool = False,
        sat_gate: Optional[float] = None,
        r_cap_override: Optional[float] = None,
        mahal_proj_v: Optional[torch.Tensor] = None,
        mahal_r_cap: float = 3.0,
        slerp_shell: bool = False,
        W_override: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Curved multi-step trust-region ascent directly through Boltz-2's frozen nonlinear readout heads (ZERO GP!).

        Uses exact anchored local bridge `G_local(x) = G_true(a) + (x - x_a) @ W` so at step 0
        `G_local(x_a) == G_true(a)` identically, then follows the curved nonlinear readout landscape
        inside a tight trust-region ball (or tangent-shell SLERP when `slerp_shell=True` in raw Z-space).
        """
        K, dx = X_anc.shape
        if x_ref_rms is not None and float(x_ref_rms) > 1e-6:
            x_rms = float(x_ref_rms)
        else:
            xc = X_anc.float() - X_anc.float().mean(dim=0, keepdim=True)
            x_rms = max(float(xc.pow(2).sum(dim=1).mean().sqrt().item()), 1e-6)
        r_cap = float(max_radius) * x_rms
        step_size = float(lr) * x_rms
        if whitened_space:
            # P0-6 fix: prevent 0.5*sqrt(k_x) = 11-19 sigma OOD overshoot in whitened space!
            r_cap = min(r_cap, 3.0)
            step_size = min(step_size, r_cap / 12.0)
        if r_cap_override is not None:
            r_cap = min(r_cap, float(r_cap_override))
            step_size = min(step_size, r_cap / 12.0)

        G_true_cat = torch.stack([
            torch.cat([
                self.post_cache[s]["z_conf_pl"].reshape(-1),
                self.post_cache[s]["z_conf_lp"].reshape(-1),
                self.post_cache[s]["s_conf_lig"].reshape(-1),
                self.post_cache[s]["g1_pre"].reshape(-1),
                self.post_cache[s]["g2_pre"].reshape(-1),
            ], dim=0)
            for s in anchor_smis
        ], dim=0).float()
        mw_list = [float(self.fold_cache[s].get("mw", 380.0)) for s in anchor_smis]
        nlig_list = [int(self.post_cache[s].get("n_lig_tokens", 26)) for s in anchor_smis]

        use_nn_map = (W_override is None and hop2_map.nn_net is not None)
        W = W_override.float().cpu() if W_override is not None else (hop2_map.W_x2g.float() if not use_nn_map else None)
        dx_cur = torch.zeros((K, dx), dtype=torch.float32)
        x0_cpu = X_anc.float().cpu()
        with torch.no_grad():
            G_pred_x0 = hop2_map.forward_cat(x0_cpu).detach().cpu() if use_nn_map else None
        x0_norm = x0_cpu.norm(dim=1, keepdim=True).clamp_min(1e-6)
        if mahal_proj_v is not None:
            mahal_proj_v = mahal_proj_v.float().cpu()
        active = torch.ones((K,), dtype=torch.bool)
        ckpts: list[torch.Tensor] = []
        ckpt_set = set(int(s) for s in ckpt_steps)
        sat_ip_last, sat_ap_last = 0.0, 0.0

        for st in range(1, int(n_steps) + 1):
            dx_var = dx_cur.detach().clone().requires_grad_(True)
            with torch.enable_grad():
                G_cur = (G_true_cat + (hop2_map.forward_cat(x0_cpu + dx_var) - G_pred_x0)) if use_nn_map else (G_true_cat + dx_var @ W)
                zc_pl, zc_lp, sc_lig, g1, g2 = hop2_map.split_blocks(G_cur)
                L, info = self.eval_frozen_readout_heads(
                    zc_pl, zc_lp, sc_lig, g1, g2,
                    mw=mw_list, n_lig_tokens=nlig_list, obj_name=obj_name, c_aff=c_aff,
                )
                L.sum().backward()
            if sat_gate is not None and st >= 2:
                sat_now = (info["pkt_ip"].detach().cpu() >= float(sat_gate)) | (info["aff_p"].detach().cpu() >= float(sat_gate))
                active = active & (~sat_now)
            g = dx_var.grad.detach().cpu()
            act_f = active.float().unsqueeze(1)
            if slerp_shell:
                x_cur = x0_cpu + dx_cur
                x_hat = F.normalize(x_cur, dim=1)
                g_tan = g - (g * x_hat).sum(dim=1, keepdim=True) * x_hat
                gt_hat = F.normalize(g_tan, dim=1)
                theta = (step_size / x0_norm) * act_f
                x_next = x0_norm * (torch.cos(theta) * x_hat + torch.sin(theta) * gt_hat)
                dx_try = x_next - x0_cpu
                dn = dx_try.norm(dim=1, keepdim=True).clamp_min(1e-8)
                dx_cur = dx_try * (dn.clamp_max(r_cap) / dn)
            else:
                gn = g.norm(dim=1, keepdim=True).clamp_min(1e-8)
                dx_cur = dx_cur + step_size * (g / gn) * act_f
                if mahal_proj_v is not None:
                    dm = (dx_cur @ mahal_proj_v).norm(dim=1, keepdim=True).clamp_min(1e-8)
                    dx_cur = dx_cur * (dm.clamp_max(float(mahal_r_cap)) / dm)
                else:
                    dn = dx_cur.norm(dim=1, keepdim=True).clamp_min(1e-8)
                    dx_cur = dx_cur * (dn.clamp_max(r_cap) / dn)
            if st in ckpt_set:
                ckpts.append((x0_cpu + dx_cur).clone())
                with torch.no_grad():
                    G_post_eval = (G_true_cat + (hop2_map.forward_cat(x0_cpu + dx_cur) - G_pred_x0)) if use_nn_map else (G_true_cat + dx_cur @ W)
                    zc_pl2, zc_lp2, sc_lig2, g1_2, g2_2 = hop2_map.split_blocks(G_post_eval)
                    _, info_post = self.eval_frozen_readout_heads(
                        zc_pl2, zc_lp2, sc_lig2, g1_2, g2_2,
                        mw=mw_list, n_lig_tokens=nlig_list, obj_name=obj_name, c_aff=c_aff,
                    )
                sat_ip_last = float((info_post["pkt_ip"].detach().cpu() >= 0.985).float().mean().item())
                sat_ap_last = float((info_post["aff_p"].detach().cpu() >= 0.985).float().mean().item())

        if not ckpts:
            ckpts.append((x0_cpu + dx_cur).clone())
        diag_out = {"ms_sat_ip": round(sat_ip_last, 2), "ms_sat_ap": round(sat_ap_last, 2)}
        if sat_gate is not None:
            diag_out["ms_active_end"] = round(float(active.float().mean().item()), 2)
        if mahal_proj_v is not None:
            diag_out["ms_dM_mean"] = round(float((dx_cur @ mahal_proj_v).norm(dim=1).mean().item()), 2)
        return torch.cat(ckpts, dim=0), diag_out

    def multistep_dual_mirror_ascent(
        self,
        X_fit_centered: torch.Tensor,
        anchor_smis: list[str],
        hop2_map: UnifiedHop2Map,
        obj_name: str,
        c_aff: float,
        n_steps: int = 24,
        r_m: float = 2.5,
        ckpt_steps: Sequence[int] = (8, 16, 24),
        sat_gate: Optional[float] = 0.92,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Clean Algorithm A: Exact full-rank Mahalanobis mirror descent in dual c-space (zero SVD!).
        Maintains c (||c||_2 = ||dX||_{C_XX^+} <= r_m) and exact dual cotangent theta = C_XX^+ dX
        simultaneously with zero inversion, matching 1s identically at step 1 when pulled back via W_b2x.T.
        """
        K = len(anchor_smis)
        Xcf = X_fit_centered.float().cpu()
        n_fit, dx = Xcf.shape
        inv_sqrt_n = 1.0 / math.sqrt(float(n_fit))
        W = hop2_map.W_x2g.float().cpu()
        M_cg = (Xcf @ W) * inv_sqrt_n  # [n_fit, D_tot]

        G_true_cat = torch.stack([
            torch.cat([
                self.post_cache[s]["z_conf_pl"].reshape(-1),
                self.post_cache[s]["z_conf_lp"].reshape(-1),
                self.post_cache[s]["s_conf_lig"].reshape(-1),
                self.post_cache[s]["g1_pre"].reshape(-1),
                self.post_cache[s]["g2_pre"].reshape(-1),
            ], dim=0)
            for s in anchor_smis
        ], dim=0).float()
        mw_list = [float(self.fold_cache[s].get("mw", 380.0)) for s in anchor_smis]
        nlig_list = [int(self.post_cache[s].get("n_lig_tokens", 26)) for s in anchor_smis]

        c_cur = torch.zeros((K, n_fit), dtype=torch.float32)
        th_cur = torch.zeros((K, dx), dtype=torch.float32)
        active = torch.ones((K,), dtype=torch.bool)
        step_m = float(r_m) / 12.0
        ckpts: list[torch.Tensor] = []
        ckpt_set = set(int(s) for s in ckpt_steps)
        sat_ip_last, sat_ap_last = 0.0, 0.0

        for st in range(1, int(n_steps) + 1):
            dG_var = (c_cur @ M_cg).detach().requires_grad_(True)
            with torch.enable_grad():
                zc_pl, zc_lp, sc_lig, g1, g2 = hop2_map.split_blocks(G_true_cat + dG_var)
                L, info = self.eval_frozen_readout_heads(
                    zc_pl, zc_lp, sc_lig, g1, g2,
                    mw=mw_list, n_lig_tokens=nlig_list, obj_name=obj_name, c_aff=c_aff,
                )
                g_G = torch.autograd.grad(L.sum(), dG_var)[0].detach().cpu()
            if sat_gate is not None and st >= 2:
                sat_now = (info["pkt_ip"].detach().cpu() >= float(sat_gate)) | (info["aff_p"].detach().cpu() >= float(sat_gate))
                active = active & (~sat_now)
            g_x = g_G @ W.T
            g_c = (g_x @ Xcf.T) * inv_sqrt_n
            inv_n = g_c.norm(dim=1, keepdim=True).clamp_min(1e-8).reciprocal()
            act_f = active.float().unsqueeze(1)
            c_cur = c_cur + step_m * (g_c * inv_n) * act_f
            th_cur = th_cur + step_m * (g_x * inv_n) * act_f
            cn = c_cur.norm(dim=1, keepdim=True).clamp_min(1e-8)
            sc = cn.clamp_max(float(r_m)) / cn
            c_cur = c_cur * sc
            th_cur = th_cur * sc
            if st in ckpt_set:
                ckpts.append(th_cur.clone())
                with torch.no_grad():
                    zc_pl2, zc_lp2, sc_lig2, g1_2, g2_2 = hop2_map.split_blocks(G_true_cat + c_cur @ M_cg)
                    _, info_post = self.eval_frozen_readout_heads(
                        zc_pl2, zc_lp2, sc_lig2, g1_2, g2_2,
                        mw=mw_list, n_lig_tokens=nlig_list, obj_name=obj_name, c_aff=c_aff,
                    )
                sat_ip_last = float((info_post["pkt_ip"].detach().cpu() >= 0.985).float().mean().item())
                sat_ap_last = float((info_post["aff_p"].detach().cpu() >= 0.985).float().mean().item())
        if not ckpts:
            ckpts.append(th_cur.clone())
        diag_out = {
            "ms_sat_ip": round(sat_ip_last, 2), "ms_sat_ap": round(sat_ap_last, 2),
            "ms_active_end": round(float(active.float().mean().item()), 2),
            "ms_dM_full": round(float(c_cur.norm(dim=1).mean().item()), 2),
        }
        return torch.cat(ckpts, dim=0), diag_out


# ---------------------------------------------------------------------------
# Helpers & Arm Parser
# ---------------------------------------------------------------------------

def resolve_trunks_path(target: str, explicit: Optional[str]) -> tuple[Path, str]:
    if explicit:
        p = Path(explicit)
        return p, ("pocket" if "pocket" in p.name else "blind")
    wt_dirs = [Path("/work3/s224177/grad_stitch_pilot_20261227"), APTS_ROOT / "data" / "wide_trunks", APTS_ROOT / "wide_trunks"]
    # Prefer 1500/10k ML3+MSA trunks over stale 1,000-row trunks so full 1,500 post-anchors are never silently dropped!
    for wt_dir in wt_dirs:
        for p, m in [
            (wt_dir / f"wide_trunks_{target}_pocket_ml3_msa_1500.pt", "pocket"),
            (wt_dir / f"wide_trunks_{target}_pocket_ml3_msa_10k.pt", "pocket"),
            (wt_dir / f"wide_trunks_{target}_pocket_ml3_msa.pt", "pocket"),
            (wt_dir / f"wide_trunks_{target}_blind_ml3_msa.pt", "blind"),
            (wt_dir / f"wide_trunks_{target}_blind_ml3_msa_rand1500.pt", "blind"),
            (wt_dir / f"wide_trunks_{target}_blind_ml3_msa_1500.pt", "blind"),
        ]:
            if p.exists():
                return p, m
    raise FileNotFoundError(f"No ML3+MSA wide trunks found for target={target} in {wt_dirs}")


def resolve_bank_path(generator: str = "coati") -> Path:
    g = str(generator).lower()
    if g == "cddd":
        for p in [
            Path(os.environ.get("CDDD_BANK_PT", "/work3/s224177/xgen_bench_20261224/cddd_unpaired_50k.pt")),
            APTS_ROOT / "data" / "cddd_unpaired_50k.pt",
        ]:
            if p.exists():
                return p
        raise FileNotFoundError("Could not find cddd_unpaired_50k.pt")
    if g == "lolbo":
        for p in [
            Path(os.environ.get("LOLBO_BANK_PT", "/work3/s224177/smited_check_20261224/lolbo_unpaired_50k.pt")),
            APTS_ROOT / "data" / "lolbo_unpaired_50k.pt",
        ]:
            if p.exists():
                return p
        raise FileNotFoundError("Could not find lolbo_unpaired_50k.pt")
    for p in [
        APTS_ROOT / "data" / "coati_bank_50k" / "coati_unpaired_50k.pt",
        APTS_ROOT / "scripts" / "coati_unpaired_50k.pt",
        APTS_ROOT / "coati_unpaired_50k.pt",
    ]:
        if p.exists():
            return p
    raise FileNotFoundError(f"Could not find coati_unpaired_50k.pt under {APTS_ROOT}")


def make_generator_adapter(generator: str, Z_50k: torch.Tensor):
    """Return (enc, tok, embed_fn, encode_fn, decode_fn) for COATI, CDDD (512-D GRU), or LOL-BO (256-D SELFIES VAE)."""
    g = str(generator).lower()
    if g == "coati":
        enc, tok, embed_fn = load_coati(device="cpu")
        return enc, tok, embed_fn, coati_encode, coati_decode_batch

    use_cuda = torch.cuda.is_available() and os.environ.get("XGEN_CUDA_DECODE", "1") == "1"

    def _enter(mod):
        if use_cuda:
            mod.to("cuda")
            if hasattr(mod, "dev"):
                mod.dev = torch.device("cuda")

    def _exit(mod):
        if use_cuda:
            mod.to("cpu")
            if hasattr(mod, "dev"):
                mod.dev = torch.device("cpu")
            torch.cuda.empty_cache()

    if g == "cddd":
        xscr = Path("/work3/s224177/xgen_bench_20261224/scripts")
        if xscr.exists() and str(xscr) not in sys.path:
            sys.path.insert(0, str(xscr))
        from cddd_pytorch import CDDDPyTorch  # type: ignore
        ckpt = os.environ.get("CDDD_CKPT", "/work3/s224177/xgen_bench_20261224/cddd/cddd_weights.pt")
        mod = CDDDPyTorch(weights_pt=ckpt, device="cpu")
        z_std_vec = Z_50k.float().std(dim=0).clamp_min(1e-3)
        print(f"[GEN CDDD] Loaded {ckpt} (dim=512, cuda_burst={use_cuda})", flush=True)

        @torch.no_grad()
        def _enc(enc_, tok_, emb_, smis, device="cpu"):
            _enter(enc_)
            try:
                Z, ok = enc_.encode_smiles(smis, batch_size=256)
            finally:
                _exit(enc_)
            ok_idx = [i for i, f in enumerate(ok.tolist()) if f]
            return Z[ok_idx].float(), ok_idx

        @torch.no_grad()
        def _dec(enc_, tok_, Z_batch: torch.Tensor, device="cpu", inv_temp: float = 1.8) -> list[str]:
            Zb = Z_batch.float()
            if inv_temp < 1.65:
                extra_sig = 0.85 if inv_temp >= 1.35 else 1.20
                Zb = Zb + extra_sig * z_std_vec.unsqueeze(0) * torch.randn_like(Zb)
            Zb = Zb.clamp(-0.999, 0.999)
            greedy = inv_temp >= 1.50
            temp = 0.70 if not greedy else 1.0
            _enter(enc_)
            try:
                raw = enc_.decode_latents(Zb, greedy=greedy, temperature=temp, max_len=110, batch_size=256)
            finally:
                _exit(enc_)
            return [s for s in raw if s]

        return mod, None, None, _enc, _dec

    if g == "lolbo":
        for p in (Path("/work3/s224177/smited_check_20261224/scripts"), Path("/work3/s224177/smited_check_20261224/pydeps")):
            if p.exists() and str(p) not in sys.path:
                sys.path.insert(0, str(p))
        from lolbo_vae_wrapper import LolboSelfiesVAE  # type: ignore
        ckpt = os.environ.get("LOLBO_CKPT", "/work3/s224177/smited_check_20261224/lolbo_vae/SELFIES-VAE-state-dict.pt")
        mod = LolboSelfiesVAE(ckpt_path=ckpt, device="cpu")
        print(f"[GEN LOL-BO] Loaded {ckpt} (dim=256, cuda_burst={use_cuda})", flush=True)

        @torch.no_grad()
        def _enc(enc_, tok_, emb_, smis, device="cpu"):
            _enter(enc_)
            try:
                Z, ok = enc_.encode_smiles(smis, batch_size=256)
            finally:
                _exit(enc_)
            ok_idx = [i for i, f in enumerate(ok.tolist()) if f]
            return Z[ok_idx].float(), ok_idx

        @torch.no_grad()
        def _dec(enc_, tok_, Z_batch: torch.Tensor, device="cpu", inv_temp: float = 1.8) -> list[str]:
            greedy = inv_temp >= 1.75
            temp = 1.0 / max(float(inv_temp), 0.5)
            _enter(enc_)
            try:
                raw = enc_.decode_latents(Z_batch.float(), greedy=greedy, temperature=temp, max_len=96, zero_start_embed=True, batch_size=128)
            finally:
                _exit(enc_)
            return [s for s in raw if s]

        return mod, None, None, _enc, _dec

    raise ValueError(f"Unknown generator: {generator}")


def views_for_smis(smis: list[str], trunk_cache: dict, layers: list[int] = [21, 42, 63], include_c_mean: bool = True) -> list[torch.Tensor]:
    rows = [extract_ml3_single_views(trunk_cache[s], layers) for s in smis]
    n_v = 3 * len(layers) + (1 if include_c_mean else 0)
    return [torch.cat([r[k].float() for r in rows], dim=0) for k in range(n_v)]


def views_to_scaled_u(views: list[torch.Tensor], x_space: GenerativeSpace) -> torch.Tensor:
    return torch.cat([v.float() / float(s) for v, s in zip(views, x_space.size)], dim=1)


def select_diverse_top_anchors(folded: list[dict], mfg, max_k: int = 8) -> list[int]:
    order = sorted(range(len(folded)), key=lambda i: -float(folded[i]["J"]))
    anc_idx, anc_fps = [], []
    for ii in order:
        m = Chem.MolFromSmiles(folded[ii]["smiles"])
        fp = mfg.GetFingerprint(m) if m is not None else None
        if fp is not None and any(DataStructs.TanimotoSimilarity(fp, pf) > 0.65 for pf in anc_fps):
            continue
        anc_idx.append(ii)
        if fp is not None:
            anc_fps.append(fp)
        if len(anc_idx) >= max_k:
            break
    for ii in order:
        if len(anc_idx) >= min(max_k, len(order)):
            break
        if ii not in anc_idx:
            anc_idx.append(ii)
    return anc_idx


def interleave_blocks(blocks: list[torch.Tensor]) -> torch.Tensor:
    n = min(b.shape[0] for b in blocks)
    return torch.stack([b[:n] for b in blocks], dim=1).reshape(-1, blocks[0].shape[1])


def make_interleaved_local_proposals(
    Z_a: torch.Tensor, dZ_raw: torch.Tensor, z_step_scale: float, step_mults: Sequence[float], n_ckpts: int = 1,
) -> torch.Tensor:
    rms = dZ_raw.norm(dim=1).mean().clamp_min(1e-6)
    dv = dZ_raw / rms
    vn = dv.norm(dim=1, keepdim=True).clamp_min(1e-6)
    d_step = dv * (vn.clamp(min=0.35, max=2.20) / vn)
    if n_ckpts > 1 and Z_a.shape[0] % n_ckpts == 0:
        # Interleave checkpoints (e.g. step 8, 16, 24) per anchor BEFORE step_mults so later checkpoints are never starved!
        k_anc = Z_a.shape[0] // n_ckpts
        Z_a = Z_a.reshape(n_ckpts, k_anc, -1).permute(1, 0, 2).reshape(-1, Z_a.shape[1])
        d_step = d_step.reshape(n_ckpts, k_anc, -1).permute(1, 0, 2).reshape(-1, d_step.shape[1])
    blks = [Z_a + (float(a) * z_step_scale) * d_step for a in step_mults]
    return interleave_blocks(blks)


def decode_candidates_coati(
    Z_props: torch.Tensor, excl_arm: set[str], enc, tok, pcat, bcat, mfg,
    cov_noise_L: torch.Tensor, n_lo: float, n_hi: float, seed_val: int, n_cands_screen: int = 40,
    decode_fn=None,
) -> list[dict]:
    _dec_fn = decode_fn if decode_fn is not None else coati_decode_batch
    rn = Z_props.norm(dim=1, keepdim=True).clamp_min(1e-6)
    Zb = Z_props * (rn.clamp(min=n_lo, max=n_hi) / rn)
    torch.manual_seed(seed_val)
    seen_d, cands, fps_d = set(), [], []
    dec_passes = [(1.8, [(0.0, 1), (0.08, 2), (0.18, 2), (0.30, 3)]), (1.4, [(0.22, 2), (0.38, 3)])]
    if n_cands_screen > 40:
        dec_passes.append((1.2, [(0.30, 3), (0.45, 4)]))
    for inv_t, sched in dec_passes:
        for sig_n, reps in sched:
            if len(cands) >= n_cands_screen:
                break
            for _ in range(reps):
                if len(cands) >= n_cands_screen:
                    break
                Zp = Zb if sig_n == 0.0 else (Zb + sig_n * (torch.randn_like(Zb) @ cov_noise_L))
                r = Zp.norm(dim=1, keepdim=True).clamp_min(1e-6)
                Zp = Zp * (r.clamp(min=n_lo, max=n_hi) / r)
                raw_smis = _dec_fn(enc, tok, Zp, device="cpu", inv_temp=inv_t)
                for s in raw_smis:
                    info = is_clean_drug(s, excl_arm, pcat, bcat, medchem_mode="clean")
                    if info is None or info["smiles"] in seen_d:
                        continue
                    m = Chem.MolFromSmiles(info["smiles"])
                    fp = mfg.GetFingerprint(m)
                    if any(DataStructs.TanimotoSimilarity(fp, pf) > 0.85 for pf in fps_d):
                        continue
                    info["ha"] = int(m.GetNumHeavyAtoms())
                    seen_d.add(info["smiles"])
                    fps_d.append(fp)
                    cands.append(info)
                    if len(cands) >= n_cands_screen:
                        break
        if len(cands) >= n_cands_screen:
            break
    return cands


def decode_candidates_simple(
    Z_props: torch.Tensor, excl_arm: set[str], enc, tok, pcat, bcat, mfg,
    cov_noise_L: torch.Tensor, n_lo: float, n_hi: float, seed_val: int, n_cands_screen: int = 40,
    decode_fn=None, sigma: float = 0.20, inv_temp: float = 1.8, tanimoto_max: float = 0.80,
) -> list[dict]:
    """Minimal 2-constant balanced round-robin Voronoi sampler (replaces 14-constant 6-pass ladder)."""
    _dec_fn = decode_fn if decode_fn is not None else coati_decode_batch
    rn = Z_props.norm(dim=1, keepdim=True).clamp_min(1e-6)
    Zb = Z_props * (rn.clamp(min=n_lo, max=n_hi) / rn)
    k_anc = int(Zb.shape[0])
    torch.manual_seed(seed_val)
    seen_d, cands, fps_d = set(), [], []
    # Balanced round-robin: draw 1 candidate per anchor per sweep so anchors 4..7 are never starved!
    for sig_use, max_sweeps in ((float(sigma), 25), (max(0.30, float(sigma) + 0.10), 25)):
        for sw in range(max_sweeps):
            if len(cands) >= n_cands_screen:
                break
            Zp = Zb + sig_use * (torch.randn_like(Zb) @ cov_noise_L)
            r = Zp.norm(dim=1, keepdim=True).clamp_min(1e-6)
            Zp = Zp * (r.clamp(min=n_lo, max=n_hi) / r)
            raw_smis = _dec_fn(enc, tok, Zp, device="cpu", inv_temp=inv_temp)
            # Rotate starting offset each sweep so early anchors never monopolize the last few slots
            n_ret = len(raw_smis)
            order = [(i + sw) % k_anc for i in range(k_anc)]
            for idx_a in order:
                if idx_a >= n_ret:
                    continue
                s = raw_smis[idx_a]
                info = is_clean_drug(s, excl_arm, pcat, bcat, medchem_mode="clean")
                if info is None or info["smiles"] in seen_d:
                    continue
                m = Chem.MolFromSmiles(info["smiles"])
                fp = mfg.GetFingerprint(m)
                if any(DataStructs.TanimotoSimilarity(fp, pf) > tanimoto_max for pf in fps_d):
                    continue
                info["ha"] = int(m.GetNumHeavyAtoms())
                seen_d.add(info["smiles"])
                fps_d.append(fp)
                cands.append(info)
                if len(cands) >= n_cands_screen:
                    break
        if len(cands) >= n_cands_screen:
            break
    return cands


def decode_direct_gradient_molecules(
    Z_a: torch.Tensor,
    dZ_raw: torch.Tensor,
    z_step_scale: float,
    excl_arm: set[str],
    enc, tok, pcat, bcat, mfg,
    cov_noise_L: torch.Tensor,
    n_lo: float, n_hi: float,
    seed_val: int,
    per_round: int = 10,
    decode_fn=None,
) -> tuple[list[str], dict[str, Any]]:
    """Direct gradient-step decoding (ZERO 40-candidate noise cloud, ZERO surrogate screening!).

    For each anchor i, steps deterministically along its gradient ray `z_i + alpha * z_step_scale * d_i`
    (zero noise, inv_temp=1.8) and takes the first new valid drug-like molecule decoded directly from that point.
    """
    _dec_fn = decode_fn if decode_fn is not None else coati_decode_batch
    rms = dZ_raw.norm(dim=1).mean().clamp_min(1e-6)
    dv = dZ_raw / rms
    vn = dv.norm(dim=1, keepdim=True).clamp_min(1e-6)
    d_step = dv * (vn.clamp(min=0.35, max=2.20) / vn)

    K = int(Z_a.shape[0])
    alphas = (0.45, 0.75, 0.20, 1.05, 1.35)
    # Batch-decode all K anchors at each deterministic ray step (fast single GPU/CPU batch call per alpha!)
    ray_smis: list[list[str]] = []
    for a in alphas:
        Zp = Z_a + (float(a) * float(z_step_scale)) * d_step
        rn = Zp.norm(dim=1, keepdim=True).clamp_min(1e-6)
        Zp = Zp * (rn.clamp(min=n_lo, max=n_hi) / rn)
        ray_smis.append(_dec_fn(enc, tok, Zp, device="cpu", inv_temp=1.8))

    chosen: list[str] = []
    ch_fps = []
    seen = set()
    used_anchor = [False] * K
    dir_a045_n = 0
    dir_exact_n = 0
    dir_jit_n = 0

    def _try_add(smi: str) -> bool:
        info = is_clean_drug(smi, excl_arm, pcat, bcat, medchem_mode="clean")
        if info is None or info["smiles"] in seen:
            return False
        m = Chem.MolFromSmiles(info["smiles"])
        fp = mfg.GetFingerprint(m)
        if any(DataStructs.TanimotoSimilarity(fp, pf) > 0.80 for pf in ch_fps):
            return False
        seen.add(info["smiles"])
        ch_fps.append(fp)
        chosen.append(info["smiles"])
        return True

    # Pass 1: exact 1 molecule per anchor (first valid new molecule along each anchor's deterministic ray)
    for i in range(K):
        if len(chosen) >= per_round:
            break
        for ai, smi_list in enumerate(ray_smis):
            if i < len(smi_list) and _try_add(smi_list[i]):
                used_anchor[i] = True
                dir_exact_n += 1
                if ai == 0:
                    dir_a045_n += 1
                break

    # Pass 2 (if < per_round): take additional deterministic ray steps from remaining points (still ZERO noise!)
    if len(chosen) < per_round:
        for ai, smi_list in enumerate(ray_smis):
            for i in range(min(K, len(smi_list))):
                if len(chosen) >= per_round:
                    break
                if _try_add(smi_list[i]):
                    dir_exact_n += 1
            if len(chosen) >= per_round:
                break

    # Minimal fallback ONLY if deterministic rays could not fill per_round (explicitly logged via dir_jit_n)
    if len(chosen) < per_round:
        torch.manual_seed(seed_val)
        Z_base = Z_a + (0.45 * float(z_step_scale)) * d_step
        for sig_n in (0.08, 0.18, 0.30):
            if len(chosen) >= per_round:
                break
            Zp = Z_base + sig_n * (torch.randn_like(Z_base) @ cov_noise_L)
            rn = Zp.norm(dim=1, keepdim=True).clamp_min(1e-6)
            Zp = Zp * (rn.clamp(min=n_lo, max=n_hi) / rn)
            for s in _dec_fn(enc, tok, Zp, device="cpu", inv_temp=1.8):
                if len(chosen) >= per_round:
                    break
                if _try_add(s):
                    dir_jit_n += 1

    return chosen, {"dir_exact": dir_exact_n, "dir_a045": dir_a045_n, "dir_jit": dir_jit_n}


def pick_diverse_top(c_ok: list[dict], scores: np.ndarray, mfg, per_round: int = 10) -> list[str]:
    ord_c = np.argsort(-scores)
    chosen, ch_fps = [], []
    for idx in ord_c:
        c = c_ok[int(idx)]
        fp = mfg.GetFingerprint(Chem.MolFromSmiles(c["smiles"]))
        if any(DataStructs.TanimotoSimilarity(fp, pf) > 0.80 for pf in ch_fps):
            continue
        chosen.append(c["smiles"])
        ch_fps.append(fp)
        if len(chosen) >= per_round:
            break
    return chosen


def select_top5_panel(folded: list[dict], mfg) -> list[dict]:
    order = sorted(folded, key=lambda r: -float(r["J"]))
    top5, fps = [], []
    for r in order:
        if not r.get("g3", True):
            continue
        fp = mfg.GetFingerprint(Chem.MolFromSmiles(r["smiles"]))
        if any(DataStructs.TanimotoSimilarity(fp, pf) > 0.65 for pf in fps):
            continue
        top5.append(r)
        fps.append(fp)
        if len(top5) >= 5:
            break
    if len(top5) < 5:
        seen = {r["smiles"] for r in top5}
        for r in order:
            if r["smiles"] not in seen:
                top5.append(r)
                seen.add(r["smiles"])
            if len(top5) >= 5:
                break
    return top5


def spearman_np(a: Sequence[float], b: Sequence[float]) -> float:
    a_r = np.argsort(np.argsort(np.asarray(a, dtype=np.float64))).astype(np.float64)
    b_r = np.argsort(np.argsort(np.asarray(b, dtype=np.float64))).astype(np.float64)
    a_r -= a_r.mean()
    b_r -= b_r.mean()
    denom = math.sqrt(float((a_r * a_r).sum() * (b_r * b_r).sum()))
    return round(float((a_r * b_r).sum() / denom), 4) if denom > 1e-12 else 0.0


def parse_arm_spec(name: str) -> dict[str, Any]:
    if name == "Base_GP_Full":
        return {"kind": "gp_full", "lr": "def"}
    if name == "Base_GP_Pre1500":
        return {"kind": "gp_pre", "lr": "small"}
    parts = name.split("_")
    if parts[0] != "M2" or len(parts) < 5:
        raise ValueError(f"Invalid arm spec '{name}'. Expected Base_GP_Full, Base_GP_Pre1500, or M2_<topo>_<hop2>_<ascent>_<lr>[_preOnly]")
    topo, hop2, ascent, lr = parts[1], parts[2], parts[3], parts[4]
    pre_only = ("preOnly" in parts[5:])
    assert topo in ("2hRev", "2hMR", "1hMR", "1hZ", "1hZScr", "1hZUL63", "1hZUL63Pre", "1hZKRR", "0gUL63", "s1UL63", "s4UL63", "cmUL63", "hybMR", "raw2h", "raw2hZ", "raw2hL", "raw2hM", "bpL63", "bpL63M", "bpL21", "bpL21L", "bpL21M", "bpML3", "bpML3L", "bpML3M"), f"Bad topo: {topo}"
    assert hop2 in ("Ridge", "LOO", "MRCCA", "SplitMRCCA", "FixedMRCCA", "Links102", "RawDual", "NNLin", "NNMLP", "XProt", "XProtShared"), f"Bad hop2: {hop2}"
    if topo == "bpL63M":
        assert hop2 == "FixedMRCCA", f"bpL63M requires hop2=FixedMRCCA (got {hop2})"
    assert ascent in ("1s", "ms", "msSat", "msMN", "msMP", "msZS", "msBS", "msDM"), f"Bad ascent: {ascent}"
    assert lr in LR_PRESETS, f"Bad lr: {lr}"
    return {"kind": "m2", "topo": topo, "hop2": hop2, "ascent": ascent, "lr": lr, "pre_only": pre_only}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", default="21er")
    ap.add_argument("--trunks-pt", default=None)
    ap.add_argument("--post-anchors-dir", default=None, help="Directory with incrementally saved post-diffusion anchor chunks")
    ap.add_argument("--max-pre-anchors", type=int, default=0, help="0 = online only; >0 = load up to N ready pre-anchors")
    ap.add_argument("--objective", default="balanced", choices=list(OBJECTIVES.keys()))
    ap.add_argument("--rounds", type=int, default=8)
    ap.add_argument("--per-round", type=int, default=10)
    ap.add_argument("--n-cold", type=int, default=30)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--gp-max-radius", type=float, default=2.0)
    ap.add_argument("--ms-radius", type=float, default=0.50)
    ap.add_argument("--hop2-cap", type=int, default=256, help="Trunk PC cap for Hop 2 & 2hRev Hop 1 (0 = full N-1, no truncation)")
    ap.add_argument("--hop1-max-anchors", type=int, default=1500, help="Number of Pairformer trunk anchors for Hop 1 (e.g. 1500 or 10500)")
    ap.add_argument("--generator", default="coati", choices=["coati", "cddd", "lolbo"], help="Molecular latent encoder/decoder")
    ap.add_argument("--anchor-filter", default="none", choices=["none", "in_pocket", "in_pocket_soft20", "top50_ipsae"], help="Generalizable pre-anchor filter")
    ap.add_argument("--anchor-weight-off", type=float, default=1.0, help="Importance weight for off-pocket (pkt_occ < 0.25) anchors in RawDual (1.0=unweighted, 0.10=soft downweight keeping 100%% anchors)")
    ap.add_argument("--anchor-subsample-n", type=int, default=0, help="Optional matched-N random subsample of pre-anchors after dropping cold seeds (0=all)")
    ap.add_argument("--xprot-anchor-dirs", default="", help="Comma-separated post-diffusion anchor dirs from OTHER proteins for XProt / XProtShared transfer")
    ap.add_argument("--propose-mode", default="screen", choices=["screen", "direct", "chain"], help="screen = K noisy decodes + K->10 screening; direct = batch direct gradient decode (no noise/screening); chain = pure 1-molecule-at-a-time sequential gradient ascent with ray backtracking")
    ap.add_argument("--n-cands-screen", type=int, default=40, help="Candidate pool size K decoded per round in screen mode (<=per_round disables surrogate ranking while keeping full novel batch)")
    ap.add_argument("--legacy-rawdual-scale", action="store_true", help="Disable low-D latent spectral floor (reproduces pre-fix a=0.01 COATI-cliff behavior)")
    ap.add_argument("--simple-decode", action="store_true", help="A4 SimpleSampler: single unit-normalized step (0.1125*E||z||), 1 temp (1.8), 1 noise (0.20), balanced round-robin, T<=0.80")
    ap.add_argument("--simple-ul63", action="store_true", help="A5 SimpleStage2: 1-scalar dual ridge L63->J_3D (incl g3) on pure 3-view L63 (drops c_mean & 4-comp loop)")
    ap.add_argument("--clean-l63", action="store_true", help="Clean 3-view L63 (drops dead c_mean & magic 4.0) while preserving 4-component nonlinear bottleneck Stage 2")
    ap.add_argument("--c-aff-from-pre", action="store_true", help="Estimate c_aff p85 from all N=1500 pre-anchors instead of n=30 cold seeds")
    ap.add_argument("--allow-anchor-drop", action="store_true", help="Allow trunks file to silently drop >10%% of loaded post-diffusion pre-anchors")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--arms", nargs="+", required=True)
    args = ap.parse_args()

    parsed_arms = {a: parse_arm_spec(a) for a in args.arms}
    t_start = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    seq, ppos = load_target_meta(args.target)
    P = len(ppos)
    msa_path = str(APTS_ROOT / "msas" / f"{args.target}.a3m")
    bank_pt = resolve_bank_path(args.generator)
    trunks_pt, inferred_mode = resolve_trunks_path(args.target, args.trunks_pt)

    bank = torch.load(bank_pt, map_location="cpu", weights_only=False)
    trunks = torch.load(trunks_pt, map_location="cpu", weights_only=False)
    trunk_mode = str(trunks.get("trunk_mode") or inferred_mode)

    # Optionally load live streaming post-diffusion pre-anchors (strictly disjoint from cold seeds!)
    pre_bank: Optional[dict[str, Any]] = None
    pre_smis_set: set[str] = set()
    if args.post_anchors_dir and args.max_pre_anchors > 0:
        assert load_ready_anchors is not None, "load_anchors.py not importable"
        if not Path(args.post_anchors_dir).is_dir():
            raise FileNotFoundError(f"FATAL: --post-anchors-dir does not exist: {args.post_anchors_dir}")
        loaded = load_ready_anchors(args.post_anchors_dir, ok_only=True, include_x_pred=False, max_anchors=args.max_pre_anchors)
        if loaded["n_ok"] <= 0:
            raise RuntimeError(f"FATAL: 0 ready anchor chunks in {args.post_anchors_dir} (refusing silent fallback to n_pre=0!)")
        pre_bank = loaded
        pre_smis_set = set(loaded["smiles"])
        print(
            f"[PRE-ANCHORS] Loaded {len(loaded['smiles'])} live post-diffusion anchors from {args.post_anchors_dir} "
            f"(chunks={loaded['n_chunks_done']}/{loaded['n_chunks_total']})",
            flush=True,
        )

    print(
        f"=== GP-FREE METHOD 2 LAB: target={args.target} (len={len(seq)}, P={P}) mode={trunk_mode} "
        f"obj={args.objective} R={args.rounds} seed={args.seed} n_pre={len(pre_smis_set)} arms={args.arms} ===",
        flush=True,
    )

    Z_50k = bank["Z_50k"].float()
    ok_bank_mask = bank.get("ok_mask")
    Z_50k_ok = Z_50k[ok_bank_mask.bool()] if ok_bank_mask is not None else Z_50k
    n_lo = float(bank["norm_stats"]["p05"])
    n_hi = float(bank["norm_stats"]["p95"])
    z_std = float(bank["norm_stats"]["z_std"])
    z_step_scale = 0.25 * float(bank["norm_stats"]["mean"])
    Sc_d = bank["Sigma_coati"].double()
    ec_n, Vc_n = torch.linalg.eigh(0.5 * (Sc_d + Sc_d.T))
    ec_n = ec_n.clamp_min(0.0)
    tr_sc = math.sqrt(float(Sc_d.shape[0])) * z_std / math.sqrt(max(float(ec_n.sum().item()), 1e-12))
    cov_noise_L = ((Vc_n * ec_n.sqrt()[None, :]) @ Vc_n.T * tr_sc).float()

    Y_space = GenerativeSpace(
        [Z_50k_ok], cap=int(Z_50k.shape[1]), least=(1e-12 if args.generator == "coati" else 1e-4), view_scale_mode="per_coord",
        compute_fresh=False, compute_even=False, device=torch.device("cpu"),
    )

    # Fit Hop 1 bridges from up to --hop1-max-anchors trunk anchors (1,500 default, or 10,500 on 10k trunks!)
    t_br = time.time()
    n_use_trk = min(int(args.hop1_max_anchors), len(trunks["bank_indices"]))
    pos_trk = select_anchor_positions(trunks, "rand", n_use_trk)
    if ok_bank_mask is not None:
        pos_trk = [p for p in pos_trk if bool(ok_bank_mask[int(trunks["bank_indices"][p])])]
    n_pos_trk = len(pos_trk)
    bidx_trk = [trunks["bank_indices"][p] for p in pos_trk]
    need_mr_ml3 = any(c.get("kind") in ("gp_full", "gp_pre") or c.get("topo") in ("2hMR", "hybMR") for c in parsed_arms.values())
    need_gp_pre = any(c.get("kind") == "gp_pre" for c in parsed_arms.values())
    need_rev = any(c.get("topo") == "2hRev" for c in parsed_arms.values())
    need_raw = any(c.get("topo") in ("raw2h", "raw2hZ", "1hZScr", "raw2hL", "raw2hM") for c in parsed_arms.values())
    need_ml3_setup = (need_mr_ml3 or need_rev or need_raw or need_gp_pre)
    v_trk = extract_ml3_views(trunks, pos_trk, [21, 42, 63]) if need_ml3_setup else []
    X_sp_ml3 = GenerativeSpace(
        v_trk, cap=min(1499, n_pos_trk - 1), view_scale_mode="per_block",
        compute_fresh=need_mr_ml3, compute_even=(need_mr_ml3 or need_rev), device=torch.device("cpu"),
    ) if (need_mr_ml3 or need_rev) else None
    A_trk_full = X_sp_ml3.transform(v_trk, apply_fresh=False) if X_sp_ml3 is not None else None
    B_trk = Y_space.transform([Z_50k[bidx_trk]], apply_fresh=False)
    mr_ml3 = MultiRidgeCCA(
        X_sp_ml3, Y_space, A_trk_full, B_trk,
        y_damping="sample", allow_read_search=True, l1_reg=1e-4,
        weight_mode="cond_nll", simplex_weights=False,
        use_tx_knee=True, adaptive_rcap=True, use_near=False,
    ) if need_mr_ml3 else None

    # Trunk space for Hop 2 & 2hRev Hop 1 (0 = full N-1 zero truncation, reusing X_sp_ml3 directly!)
    req_cap = (n_pos_trk - 1) if int(args.hop2_cap) <= 0 else min(int(args.hop2_cap), n_pos_trk - 1)
    if X_sp_ml3 is None:
        X_sp_256, k_256, A_trk_256 = None, req_cap, None
    elif req_cap >= int(X_sp_ml3.axes.shape[1]):
        X_sp_256 = X_sp_ml3
        k_256 = int(X_sp_256.axes.shape[1])
        A_trk_256 = A_trk_full
    else:
        X_sp_256 = GenerativeSpace(
            v_trk, cap=req_cap, view_scale_mode="per_block",
            compute_fresh=False, compute_even=True, device=torch.device("cpu"),
        )
        k_256 = int(X_sp_256.axes.shape[1])
        if X_sp_ml3.new_var is not None:
            X_sp_256.new_var = X_sp_ml3.new_var[:k_256].clone()
        A_trk_256 = X_sp_256.transform(v_trk, apply_fresh=False)
    rev_ml3_256 = PerTargetLOORidge(B_trk, A_trk_256) if need_rev else None

    # Optional ZERO-PCA centered block-scaled Hop 1 (`raw2h`, `raw2hZ`, `1hZScr`, `raw2hL`, `raw2hM`)
    need_raw_l102 = any(c.get("topo") == "raw2hL" for c in parsed_arms.values())
    need_raw_mrcca = any(c.get("topo") == "raw2hM" or c.get("kind") == "gp_pre" for c in parsed_arms.values())
    raw_u_means: Optional[list[torch.Tensor]] = None
    raw_u_scales: Optional[list[float]] = None
    raw_u_view_dims: list[int] = []
    W_b2u_raw: Optional[torch.Tensor] = None
    W_z2u_raw: Optional[torch.Tensor] = None
    hop1_ml3_links102 = None
    X_sp_raw_mrcca: Optional[GenerativeSpace] = None
    hop1_raw_mrcca = None

    def views_to_raw_u(vs: list[torch.Tensor]) -> torch.Tensor:
        assert raw_u_means is not None and raw_u_scales is not None
        return torch.cat([(v.float() - mu) / sc for v, mu, sc in zip(vs, raw_u_means, raw_u_scales)], dim=1)

    if need_raw:
        t_raw = time.time()
        raw_u_view_dims = [int(v.shape[1]) for v in v_trk]
        raw_u_means = [v.float().mean(0, keepdim=True) for v in v_trk]
        raw_u_scales = [
            max(float((v.float() - mu).pow(2).sum(1).mean().sqrt().item()), 1e-6) * (4.0 if int(v.shape[1]) == 1 else 1.0)
            for v, mu in zip(v_trk, raw_u_means)
        ]
        if any(c.get("topo") == "raw2h" for c in parsed_arms.values()):
            Bd = B_trk.double()
            Bc = Bd - Bd.mean(0, keepdim=True)
            Ub, sb, Vtb = torch.linalg.svd(Bc, full_matrices=False)
            s2b = sb * sb
            tr_mb = max(float(s2b.sum().item()) / float(Bd.shape[1]), 1e-12)
            n_b = float(Bd.shape[0])
            W_blocks = []
            v_lams = []
            n_kept_tot = 0
            d_raw_tot = 0
            for v_i, (v, mu, sc) in enumerate(zip(v_trk, raw_u_means, raw_u_scales)):
                Yc = ((v.float() - mu) / sc).double()
                Yc = Yc - Yc.mean(0, keepdim=True)
                UtY = Ub.T @ Yc
                best_v = None
                for a in (0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0):
                    lam = float(a) * tr_mb
                    f = s2b / (s2b + lam)
                    h = (Ub * Ub) @ f + (1.0 / n_b)
                    Y_hat = Ub @ (f[:, None] * UtY)
                    loo_err = (Yc - Y_hat) / (1.0 - h).clamp_min(1e-4)[:, None]
                    mse = float(loo_err.pow(2).mean().item())
                    if best_v is None or mse < best_v[0]:
                        best_v = (mse, lam, loo_err)
                _, lam_v, loo_err_v = best_v
                ss_tot = Yc.pow(2).sum(dim=0).clamp_min(1e-12)
                ss_res = loo_err_v.pow(2).sum(dim=0)
                r2_coord = 1.0 - (ss_res / ss_tot)
                keep_mask = (r2_coord > 0.005)
                W_v = Vtb.T @ ((sb / (s2b + lam_v))[:, None] * UtY)
                W_v[:, ~keep_mask] = 0.0
                W_blocks.append(W_v.float())
                v_lams.append(round(lam_v, 1))
                n_kept_tot += int(keep_mask.sum().item())
                d_raw_tot += int(Yc.shape[1])
            W_b2u_raw = torch.cat(W_blocks, dim=1)  # [256, D_raw]
            print(
                f"[RAW-NOPCA HOP1 {time.time()-t_raw:.2f}s] B_50k[256]->centered U_raw[{d_raw_tot}] "
                f"active={n_kept_tot}/{d_raw_tot} per-view lams={v_lams}",
                flush=True,
            )
        if any(c.get("topo") == "raw2hZ" for c in parsed_arms.values()):
            Zd = Z_50k[bidx_trk].double()
            Zc = Zd - Zd.mean(0, keepdim=True)
            Uz, sz, Vtz = torch.linalg.svd(Zc, full_matrices=False)
            s2z = sz * sz
            tr_mz = max(float(s2z.sum().item()) / float(Zd.shape[1]), 1e-12)
            n_z = float(Zd.shape[0])
            Wz_blocks = []
            for v, mu, sc in zip(v_trk, raw_u_means, raw_u_scales):
                Yc = ((v.float() - mu) / sc).double()
                Yc = Yc - Yc.mean(0, keepdim=True)
                UtY = Uz.T @ Yc
                best_v = None
                for a in (0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0):
                    lam = float(a) * tr_mz
                    f = s2z / (s2z + lam)
                    h = (Uz * Uz) @ f + (1.0 / n_z)
                    Y_hat = Uz @ (f[:, None] * UtY)
                    loo_err = (Yc - Y_hat) / (1.0 - h).clamp_min(1e-4)[:, None]
                    mse = float(loo_err.pow(2).mean().item())
                    if best_v is None or mse < best_v[0]:
                        best_v = (mse, lam, loo_err)
                _, lam_v, loo_err_v = best_v
                r2_coord = 1.0 - (loo_err_v.pow(2).sum(dim=0) / Yc.pow(2).sum(dim=0).clamp_min(1e-12))
                W_v = Vtz.T @ ((sz / (s2z + lam_v))[:, None] * UtY)
                W_v[:, ~(r2_coord > 0.005)] = 0.0
                Wz_blocks.append(W_v.float())
            W_z2u_raw = torch.cat(Wz_blocks, dim=1)
            print(f"[RAW-Z HOP1 {time.time()-t_raw:.2f}s] Z_raw[{Zd.shape[1]}]->U_raw[{W_z2u_raw.shape[1]}] (ZERO Y_space whitening!)", flush=True)
        if need_raw_l102:
            assert Links102LinearBridge is not None
            hop1_ml3_links102 = Links102LinearBridge(
                [v.float() for v in v_trk], [Z_50k[bidx_trk].float()], Y_unpaired=[Z_50k],
            )
            print(
                f"[LINKS102 HOP1 ML3 {hop1_ml3_links102.fit_s:.1f}s] N={n_pos_trk} OOF_R2_Z={hop1_ml3_links102.oof_raw_r2} "
                f"knows={hop1_ml3_links102.knows:.1f} best={hop1_ml3_links102.best_forms[:3]}",
                flush=True,
            )
        if need_raw_mrcca:
            assert FixedMultiRidgeCCA is not None
            X_sp_raw_mrcca = GenerativeSpace(
                [v.float() for v in v_trk], cap=min(2048, n_pos_trk - 1), view_scale_mode="per_block",
                compute_fresh=False, compute_even=True, device=torch.device("cpu"),
            )
            A_raw_m = X_sp_raw_mrcca.transform([v.float() for v in v_trk], apply_fresh=False)
            hop1_raw_mrcca = FixedMultiRidgeCCA(
                X_sp_raw_mrcca, Y_space, A_raw_m, B_trk,
                y_damping="sample", allow_read_search=False, l1_reg=1e-4,
                weight_mode="cond_nll", simplex_weights=True, use_tx_knee=True, adaptive_rcap=True,
            )
            print(
                f"[FIXED-MRCCA HOP1 ML3-DIRECT] N={n_pos_trk} cap={A_raw_m.shape[1]} cNLL={hop1_raw_mrcca.oof_cond_nll:.2f} "
                f"w_sum={hop1_raw_mrcca.raw_w_sum:.3f}",
                flush=True,
            )

    # Optional Exact-Pairformer-Backprop / L63-only setup (`bpL63`, `bpL63M`, `bpL21`, `bpL21L`, `bpL21M`, `bpML3`, `bpML3L`, `bpML3M`, plus unified `1hZUL63` / `1hZUL63Pre` screener)
    BP_TOPOS = ("bpL63", "bpL63M", "bpL21", "bpL21L", "bpL21M", "bpML3", "bpML3L", "bpML3M")
    UL63_SCR_TOPOS = ("1hZUL63", "1hZUL63Pre", "0gUL63", "s1UL63", "s4UL63", "cmUL63")
    TRUNK_FREE_TOPOS = ("1hZ", "1hMR", "1hZKRR")
    need_bp = any(c.get("topo") in BP_TOPOS for c in parsed_arms.values())
    need_ul63_scr = any(c.get("topo") in UL63_SCR_TOPOS for c in parsed_arms.values())
    need_bp_l63_mrcca = any(c.get("topo") == "bpL63M" for c in parsed_arms.values())
    need_bp_l102 = any(c.get("topo") == "bpL21L" for c in parsed_arms.values())
    need_bp_mrcca = any(c.get("topo") == "bpL21M" for c in parsed_arms.values())
    need_bp_ml3_l102 = any(c.get("topo") == "bpML3L" for c in parsed_arms.values())
    need_bp_ml3_mrcca = any(c.get("topo") == "bpML3M" for c in parsed_arms.values())
    X_sp_L63: Optional[GenerativeSpace] = None
    l63_view_dims: list[int] = []
    l63_raw_means: Optional[list[torch.Tensor]] = None
    l63_raw_scales: Optional[list[float]] = None
    W_b2v_layers: dict[int, torch.Tensor] = {}
    hop1_l63_mrcca = None
    hop1_l21_links102 = None
    hop1_l21_mrcca = None
    X_sp_L21_full: Optional[GenerativeSpace] = None
    hop1_bpml3_links102 = None
    hop1_bpml3_mrcca = None
    X_sp_bpML3_full: Optional[GenerativeSpace] = None

    def views_to_raw_l63(vs: list[torch.Tensor]) -> torch.Tensor:
        assert l63_raw_means is not None and l63_raw_scales is not None
        return torch.cat([(v.float() - mu) / sc for v, mu, sc in zip(vs, l63_raw_means, l63_raw_scales)], dim=1)

    if need_bp or need_ul63_scr:
        t_bp = time.time()
        v_trk_L63 = extract_ml3_views(trunks, pos_trk, [63])
        l63_view_dims = [int(v.shape[1]) for v in v_trk_L63]
        l63_raw_means = [v.float().mean(0, keepdim=True) for v in v_trk_L63]
        l63_raw_scales = [
            max(float((v.float() - mu).pow(2).sum(1).mean().sqrt().item()), 1e-6) * (4.0 if int(v.shape[1]) == 1 else 1.0)
            for v, mu in zip(v_trk_L63, l63_raw_means)
        ]
    if need_bp:
        # Full-rank L63 space (up to 2048 when 10.5k trunks are provided, or n_pos_trk-1 for 1.5k!)
        cap_l63 = min(2048, n_pos_trk - 1) if any(c.get("hop2") == "FixedMRCCA" for c in parsed_arms.values()) else min(req_cap, n_pos_trk - 1)
        X_sp_L63 = GenerativeSpace(
            v_trk_L63, cap=cap_l63, view_scale_mode="per_block",
            compute_fresh=False, compute_even=True, device=torch.device("cpu"),
        )
        if need_bp_l63_mrcca:
            assert FixedMultiRidgeCCA is not None
            A_l63_m = X_sp_L63.transform(v_trk_L63, apply_fresh=False)
            hop1_l63_mrcca = FixedMultiRidgeCCA(
                X_sp_L63, Y_space, A_l63_m, B_trk,
                y_damping="sample", allow_read_search=False, l1_reg=1e-4,
                weight_mode="cond_nll", simplex_weights=True, use_tx_knee=True, adaptive_rcap=True,
            )
            print(
                f"[FIXED-MRCCA HOP1 L63-ONLY] N={n_pos_trk} cap={A_l63_m.shape[1]} cNLL={hop1_l63_mrcca.oof_cond_nll:.2f} "
                f"w_sum={hop1_l63_mrcca.raw_w_sum:.3f}",
                flush=True,
            )
        if any(c.get("topo") in ("bpL63", "bpL21", "bpML3") for c in parsed_arms.values()):
            Bd = B_trk.double()
            Bc = Bd - Bd.mean(0, keepdim=True)
            Ub, sb, Vtb = torch.linalg.svd(Bc, full_matrices=False)
            s2b = sb * sb
            tr_mb = max(float(s2b.sum().item()) / float(Bd.shape[1]), 1e-12)
            n_b = float(Bd.shape[0])
            for li in (21, 42, 63):
                vs_li = extract_ml3_views(trunks, pos_trk, [li])[:3]
                W_li_parts = []
                li_r2s = []
                for v in vs_li:
                    Vf = v.float()
                    mu_v = Vf.mean(0, keepdim=True)
                    sc_v = max(float((Vf - mu_v).pow(2).sum(1).mean().sqrt().item()), 1e-6)
                    Yc = ((Vf - mu_v) / sc_v).double()
                    UtY = Ub.T @ Yc
                    best_v = None
                    for a in (0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0):
                        lam = float(a) * tr_mb
                        f = s2b / (s2b + lam)
                        h = (Ub * Ub) @ f + (1.0 / n_b)
                        Y_hat = Ub @ (f[:, None] * UtY)
                        loo_err = (Yc - Y_hat) / (1.0 - h).clamp_min(1e-4)[:, None]
                        mse = float(loo_err.pow(2).mean().item())
                        if best_v is None or mse < best_v[0]:
                            best_v = (mse, lam, loo_err)
                    _, lam_v, loo_err_v = best_v
                    ss_tot = Yc.pow(2).sum(dim=0).clamp_min(1e-12)
                    ss_res = loo_err_v.pow(2).sum(dim=0)
                    r2_coord = 1.0 - (ss_res / ss_tot)
                    keep_mask = (r2_coord > 0.005)
                    W_v = (Vtb.T @ ((sb / (s2b + lam_v))[:, None] * UtY)) * sc_v
                    W_v[:, ~keep_mask] = 0.0
                    W_li_parts.append(W_v.float())
                    li_r2s.append(round(float(1.0 - ss_res.sum().item() / ss_tot.sum().item()), 3))
                W_b2v_layers[li] = torch.cat(W_li_parts, dim=1)
                print(f"[BP HOP1 L{li}] raw-unit W shape={tuple(W_b2v_layers[li].shape)} view_R2={li_r2s}", flush=True)
        if need_bp_l102 or need_bp_mrcca:
            v_trk_L21 = [v.float() for v in extract_ml3_views(trunks, pos_trk, [21])[:3]]
            if need_bp_l102:
                assert Links102LinearBridge is not None
                hop1_l21_links102 = Links102LinearBridge(
                    v_trk_L21, [Z_50k[bidx_trk].float()], Y_unpaired=[Z_50k],
                )
                print(
                    f"[LINKS102 HOP1 L21 {hop1_l21_links102.fit_s:.1f}s] N={n_pos_trk} OOF_R2_Z={hop1_l21_links102.oof_raw_r2} "
                    f"knows={hop1_l21_links102.knows:.1f} best={hop1_l21_links102.best_forms[:3]}",
                    flush=True,
                )
            if need_bp_mrcca:
                assert FixedMultiRidgeCCA is not None
                X_sp_L21_full = GenerativeSpace(
                    v_trk_L21, cap=min(2048, n_pos_trk - 1), view_scale_mode="per_block",
                    compute_fresh=False, compute_even=False, device=torch.device("cpu"),
                )
                A_l21 = X_sp_L21_full.transform(v_trk_L21, apply_fresh=False)
                hop1_l21_mrcca = FixedMultiRidgeCCA(
                    X_sp_L21_full, Y_space, A_l21, B_trk,
                    y_damping="sample", allow_read_search=False, l1_reg=1e-4,
                    weight_mode="cond_nll", simplex_weights=True, use_tx_knee=True, adaptive_rcap=True,
                )
                print(
                    f"[FIXED-MRCCA HOP1 L21] N={n_pos_trk} cap={A_l21.shape[1]} cNLL={hop1_l21_mrcca.oof_cond_nll:.2f} "
                    f"w_sum={hop1_l21_mrcca.raw_w_sum:.3f}",
                    flush=True,
                )
        if need_bp_ml3_l102 or need_bp_ml3_mrcca:
            # 9-view joint Hop 1 over [L21, L42, L63] (no scalar c_mean) for exact 3-layer Pairformer-backprop pullback!
            v_trk_bpML3 = [v.float() for v in extract_ml3_views(trunks, pos_trk, [21, 42, 63])[:9]]
            if need_bp_ml3_l102:
                assert Links102LinearBridge is not None
                hop1_bpml3_links102 = Links102LinearBridge(
                    v_trk_bpML3, [Z_50k[bidx_trk].float()], Y_unpaired=[Z_50k],
                )
                print(
                    f"[LINKS102 HOP1 bpML3 {hop1_bpml3_links102.fit_s:.1f}s] N={n_pos_trk} OOF_R2_Z={hop1_bpml3_links102.oof_raw_r2} "
                    f"knows={hop1_bpml3_links102.knows:.1f} best={hop1_bpml3_links102.best_forms[:3]}",
                    flush=True,
                )
            if need_bp_ml3_mrcca:
                assert FixedMultiRidgeCCA is not None
                X_sp_bpML3_full = GenerativeSpace(
                    v_trk_bpML3, cap=min(2048, n_pos_trk - 1), view_scale_mode="per_block",
                    compute_fresh=False, compute_even=False, device=torch.device("cpu"),
                )
                A_bpml3 = X_sp_bpML3_full.transform(v_trk_bpML3, apply_fresh=False)
                hop1_bpml3_mrcca = FixedMultiRidgeCCA(
                    X_sp_bpML3_full, Y_space, A_bpml3, B_trk,
                    y_damping="sample", allow_read_search=False, l1_reg=1e-4,
                    weight_mode="cond_nll", simplex_weights=True, use_tx_knee=True, adaptive_rcap=True,
                )
                print(
                    f"[FIXED-MRCCA HOP1 bpML3] N={n_pos_trk} cap={A_bpml3.shape[1]} cNLL={hop1_bpml3_mrcca.oof_cond_nll:.2f} "
                    f"w_sum={hop1_bpml3_mrcca.raw_w_sum:.3f}",
                    flush=True,
                )
        print(f"[BP SETUP {time.time()-t_bp:.2f}s] X_sp_L63 cap={X_sp_L63.axes.shape[1]} dims={l63_view_dims}", flush=True)

    cnll_str = f"{mr_ml3.oof_cond_nll:.2f}" if mr_ml3 is not None else "skipped"
    print(f"[HOP1 BRIDGES {time.time()-t_br:.1f}s] ML3_MRCCA oof_cnll={cnll_str} | hop2_cap={k_256}", flush=True)

    enc, tok, embed_fn, gen_encode, gen_decode = make_generator_adapter(args.generator, Z_50k_ok)
    pcat, bcat = build_cats()
    mfg = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)

    # CRITICAL FIX (peer review): draw 30 diverse cold seeds FIRST (identical across max_pre=0 and max_pre>0!),
    # THEN drop any overlapping cold seeds from pre_bank so zero leakage AND zero cold-seed shift occur!
    rng = np.random.default_rng(42 + int(args.seed))
    strict_idx = [
        i for i, ok in enumerate(bank["strict_clean"].tolist())
        if ok and (ok_bank_mask is None or bool(ok_bank_mask[i]))
    ]
    rng.shuffle(strict_idx)
    cold_smis, cold_fps = [], []
    excl_base: set[str] = set()
    for idx in strict_idx:
        s = bank["smiles"][idx]
        info = is_clean_drug(s, excl_base, pcat, bcat, medchem_mode="clean")
        if info is None:
            continue
        fp = mfg.GetFingerprint(Chem.MolFromSmiles(info["smiles"]))
        if any(DataStructs.TanimotoSimilarity(fp, pf) > 0.65 for pf in cold_fps):
            continue
        cold_smis.append(info["smiles"])
        cold_fps.append(fp)
        excl_base.add(info["smiles"])
        if len(cold_smis) >= args.n_cold:
            break
    cold_smis_set = set(cold_smis)

    # Optional Cross-Protein Post-Diffusion Prior (strictly excludes cold_smis_set for zero leakage!)
    xprot_prior: Optional[dict[str, Any]] = None
    if args.xprot_anchor_dirs.strip() and any(c.get("hop2") in ("XProt", "XProtShared") for c in parsed_arms.values()):
        t_xp = time.time()
        src_dirs = [s.strip() for s in args.xprot_anchor_dirs.split(",") if s.strip()]
        assert load_ready_anchors is not None
        # Pool de-meaned source-protein anchors per bank_idx (identical to stacked ridge when SMILES overlap, handles disjoint too!)
        X_rows, Y_rows = [], {0: [], 1: [], 2: [], 3: [], 4: []}
        n_src_tot = 0
        for sd in src_dirs:
            sb = load_ready_anchors(sd, ok_only=True, include_x_pred=False, max_anchors=1500)
            keep_s = [
                i for i, (bi, smi_s) in enumerate(zip(sb["bank_idx"].tolist(), sb["smiles"]))
                if (smi_s not in cold_smis_set) and (ok_bank_mask is None or bool(ok_bank_mask[int(bi)]))
            ]
            if not keep_s:
                continue
            bidx_s = [int(sb["bank_idx"][i].item()) for i in keep_s]
            X_rows.append(Z_50k[bidx_s].float())
            zpl_m = sb["z_conf_pl"][keep_s].float().mean(dim=1)
            zlp_m = sb["z_conf_lp"][keep_s].float().mean(dim=1)
            slig_s = sb["s_conf_lig"][keep_s].float()
            g1_s = sb["g1_pre"][keep_s].float()
            g2_s = sb["g2_pre"][keep_s].float()
            for bi_k, tens in ((0, zpl_m), (1, zlp_m), (2, slig_s), (3, g1_s), (4, g2_s)):
                Y_rows[bi_k].append(tens - tens.mean(0, keepdim=True))
            n_src_tot += len(keep_s)
        X_xp = torch.cat(X_rows, dim=0).double()
        Xc_xp = X_xp - X_xp.mean(0, keepdim=True)
        U_xp, S_xp, Vh_xp = torch.linalg.svd(Xc_xp, full_matrices=False)
        s2_xp = S_xp * S_xp
        n_xp = int(X_xp.shape[0])
        tr_xp = max(float(s2_xp.sum().item()) / max(n_xp, 1), 1e-12)
        ev_max_xp = float(s2_xp.max().item()) if s2_xp.numel() > 0 else tr_xp
        lam_floor_xp = 0.0 if args.legacy_rawdual_scale else max(1.0 * tr_xp, 0.01 * ev_max_xp)
        U_xp32, s2_xp32 = U_xp.float(), s2_xp.float()
        Wp_xp = {}
        for bi_k in range(5):
            Y_xp = torch.cat(Y_rows[bi_k], dim=0).double()
            Yc_xp = Y_xp - Y_xp.mean(0, keepdim=True)
            UtY = U_xp.T @ Yc_xp
            Yc32, UtY32 = Yc_xp.float(), UtY.float()
            best_lam, best_err = max(tr_xp, lam_floor_xp), float("inf")
            m_grid_xp = tuple(m for m in (1e-2, 3e-2, 1e-1, 3e-1, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0) if float(m) * tr_xp >= lam_floor_xp * 0.999) or (1.0, 3.0, 10.0, 30.0, 100.0, 300.0)
            for m_l in m_grid_xp:
                lam = float(m_l) * tr_xp
                flt = s2_xp32 / (s2_xp32 + lam)
                h = (U_xp32 * U_xp32) @ flt + 1.0 / max(n_xp, 1)
                err = float(((Yc32 - U_xp32 @ (flt[:, None] * UtY32)) / (1.0 - h).clamp_min(1e-3)[:, None]).pow(2).mean().item())
                if err < best_err:
                    best_err, best_lam = err, lam
            Wp_xp[bi_k] = ((Vh_xp.T * (S_xp / (s2_xp + best_lam))[None, :]) @ UtY).float()
        W_stk = torch.cat([Wp_xp[k] / Wp_xp[k].norm().clamp_min(1e-6) for k in range(5)], dim=1).double()
        ev_s, U_s = torch.linalg.eigh(W_stk @ W_stk.T)
        ev_s = ev_s.clamp_min(0.0)
        ev_s = ev_s / ev_s.mean().clamp_min(1e-12)
        xprot_prior = {"Wp": Wp_xp, "sigma_eigvals": ev_s.float(), "sigma_eigvecs": U_s.float(), "n_src": n_src_tot, "n_prots": len(src_dirs)}
        print(f"[XPROT PRIOR {time.time()-t_xp:.2f}s] Built from {len(src_dirs)} other proteins ({n_src_tot} folds, cold_smis excluded!)", flush=True)

    # Precompute aligned tensors for loaded pre-anchors (excluding any cold seeds, asserting exact SMILES parity!)
    pre_A256, pre_Afull, pre_AL63, pre_UL63_raw, pre_B, pre_Uraw, pre_ArawM, pre_Gviews, pre_scores = None, None, None, None, None, None, None, None, None
    pre_U_ml3, pre_Z_raw, pre_v_L63_raw, pre_smis_used = None, None, None, []
    pre_chunk_ids: list[int] = []
    if pre_bank is not None:
        pre_chunk_ids = list(pre_bank.get("chunk_ids", []))
        bidx_to_pos = {int(bi): pi for pi, bi in enumerate(trunks["bank_indices"])}
        keep_i, p_tpos, p_bidx = [], [], []
        n_overlap_cold = 0
        for idx_p, (bi, smi_p) in enumerate(zip(pre_bank["bank_idx"].tolist(), pre_bank["smiles"])):
            if smi_p in cold_smis_set:
                n_overlap_cold += 1
                continue
            bi_int = int(bi)
            if ok_bank_mask is not None and not bool(ok_bank_mask[bi_int]):
                continue
            if bi_int in bidx_to_pos:
                pos_p = bidx_to_pos[bi_int]
                assert trunks["smiles"][pos_p] == smi_p, f"SMILES mismatch at bank_idx={bi_int}: {trunks['smiles'][pos_p]} vs {smi_p}"
                keep_i.append(idx_p)
                p_tpos.append(pos_p)
                p_bidx.append(bi_int)
        if n_overlap_cold > 0:
            print(f"[PRE-ANCHORS] Dropped {n_overlap_cold} pre-anchors overlapping cold_smis (keeping {len(keep_i)}, identical 30 cold seeds preserved!).", flush=True)
        n_expected_pre = len(pre_bank["smiles"]) - n_overlap_cold
        if len(keep_i) < int(0.90 * n_expected_pre):
            msg_drop = f"Trunks file {trunks_pt} only matched {len(keep_i)}/{n_expected_pre} loaded pre-anchors (dropped {n_expected_pre - len(keep_i)}!). Pass a 1500/10k trunks file or --allow-anchor-drop."
            if not args.allow_anchor_drop:
                raise RuntimeError(f"FATAL: {msg_drop}")
            print(f"[PRE-ANCHORS WARNING] {msg_drop}", flush=True)
        # Optional generalizable anchor filter OR matched-N random subsample control
        if args.anchor_filter != "none" or int(args.anchor_subsample_n) > 0:
            rng_af = np.random.default_rng(42 + int(args.seed))
            n_before = len(keep_i)
            pkt_occs_pre = np.array([float(pre_bank["scores"][i].get("pkt_occ", 1.0)) for i in keep_i])
            ipsaes_pre = np.array([float(pre_bank["scores"][i].get("pkt_ipsae", pre_bank["scores"][i].get("ipsae", 0.0))) for i in keep_i])
            if args.anchor_filter == "in_pocket":
                sel_pos = np.where(pkt_occs_pre >= 0.25)[0].tolist()
            elif args.anchor_filter == "in_pocket_soft20":
                in_p = np.where(pkt_occs_pre >= 0.25)[0]
                off_p = np.where(pkt_occs_pre < 0.25)[0]
                n_add = min(len(off_p), max(0, int(round(0.25 * len(in_p)))))
                sel_pos = (np.concatenate([in_p, rng_af.choice(off_p, size=n_add, replace=False)]) if n_add > 0 else in_p).tolist()
            elif args.anchor_filter == "top50_ipsae":
                k50 = max(30, n_before // 2)
                sel_pos = np.argsort(ipsaes_pre)[-k50:].tolist()
            else:
                sel_pos = list(range(n_before))
            if int(args.anchor_subsample_n) > 0 and int(args.anchor_subsample_n) < len(sel_pos):
                sel_pos = rng_af.choice(sel_pos, size=int(args.anchor_subsample_n), replace=False).tolist()
            sel_pos = sorted(sel_pos)
            keep_i = [keep_i[j] for j in sel_pos]
            p_tpos = [p_tpos[j] for j in sel_pos]
            p_bidx = [p_bidx[j] for j in sel_pos]
            print(f"[ANCHOR FILTER={args.anchor_filter} sub={args.anchor_subsample_n}] Kept {len(keep_i)}/{n_before} pre-anchors (in_pkt_frac={float((pkt_occs_pre[sel_pos]>=0.25).mean()):.3f}).", flush=True)
        v_pre = extract_ml3_views(trunks, p_tpos, [21, 42, 63]) if (need_ml3_setup or need_raw_mrcca) else []
        pre_A256 = X_sp_256.transform(v_pre, apply_fresh=False) if (X_sp_256 is not None and v_pre) else None
        pre_Afull = X_sp_ml3.transform(v_pre, apply_fresh=False) if (X_sp_ml3 is not None and v_pre) else None
        pre_B = Y_space.transform([Z_50k[p_bidx]], apply_fresh=False)
        pre_Z_raw = Z_50k[p_bidx].float()
        if need_gp_pre and X_sp_ml3 is not None and v_pre:
            pre_U_ml3 = views_to_scaled_u(v_pre, X_sp_ml3)
        if need_raw and raw_u_scales is not None and v_pre:
            pre_Uraw = views_to_raw_u(v_pre)
        if need_raw_mrcca and X_sp_raw_mrcca is not None and v_pre:
            pre_ArawM = X_sp_raw_mrcca.transform([v.float() for v in v_pre], apply_fresh=False)
        if need_bp or need_ul63_scr:
            v_pre_L63 = extract_ml3_views(trunks, p_tpos, [63])
            pre_v_L63_raw = [v.float() for v in v_pre_L63]
            if need_bp and X_sp_L63 is not None:
                pre_AL63 = X_sp_L63.transform(v_pre_L63, apply_fresh=False)
                pre_UL63_raw = views_to_raw_l63(v_pre_L63)
        pre_smis_used = [pre_bank["smiles"][i] for i in keep_i]
        idx_t = torch.tensor(keep_i, dtype=torch.long)
        pre_Gviews = [
            pre_bank["z_conf_pl"][idx_t].reshape(len(p_tpos), -1).float(),
            pre_bank["z_conf_lp"][idx_t].reshape(len(p_tpos), -1).float(),
            pre_bank["s_conf_lig"][idx_t].reshape(len(p_tpos), -1).float(),
            pre_bank["g1_pre"][idx_t].reshape(len(p_tpos), -1).float(),
            pre_bank["g2_pre"][idx_t].reshape(len(p_tpos), -1).float(),
        ]
        pre_scores = [pre_bank["scores"][i] for i in keep_i]
        pre_nlig = [int(pre_bank["n_lig_tokens"][i].item()) for i in keep_i]
        pre_pkt_occs = [float(pre_bank["scores"][i].get("pkt_occ", 1.0)) for i in keep_i]
        if float(args.anchor_weight_off) < 0.999:
            n_in_w = sum(1 for o in pre_pkt_occs if o >= 0.25)
            print(f"[ANCHOR WEIGHT w_off={args.anchor_weight_off:.2f}] Keeping 100% ({len(pre_pkt_occs)}) pre-anchors: {n_in_w} in-pocket (w=1.0), {len(pre_pkt_occs)-n_in_w} off-pocket (w={args.anchor_weight_off:.2f}).", flush=True)
        # Exclude used pre-anchors from future decoded search candidates so elites are strictly novel beyond pre-anchors
        excl_base.update(pre_bank["smiles"][i] for i in keep_i)
    else:
        pre_nlig = []
        pre_pkt_occs = []

    engine = M2BoltzEngine(seq=seq, ppos=ppos, msa_path=msa_path, trunk_mode=trunk_mode)

    # Trunk parity guard (only when at least one arm uses Pairformer trunks)
    need_trunks_parity = any(
        c.get("kind") in ("gp_full", "gp_pre") or c.get("topo") not in TRUNK_FREE_TOPOS
        for c in parsed_arms.values()
    )
    need_ml3_layers = any(
        c.get("kind") in ("gp_full", "gp_pre") or c.get("topo") not in (TRUNK_FREE_TOPOS + UL63_SCR_TOPOS + ("bpL63", "bpL63M"))
        for c in parsed_arms.values()
    )
    cold_trunk_layers = [21, 42, 63] if need_ml3_layers else ([63] if need_trunks_parity else [])
    if need_trunks_parity:
        parity_smi = trunks["smiles"][0]
        engine.extract_trunks_batch([parity_smi], layers=cold_trunk_layers)
        if parity_smi in engine.trunk_cache:
            live_z63 = engine.trunk_cache[parity_smi]["layers"][63]["z_pl"].float().reshape(-1)
            stored_z63 = trunks["layers"][63]["z_pl"][0].float().reshape(-1)
            parity_cos = float(F.cosine_similarity(live_z63.unsqueeze(0), stored_z63.unsqueeze(0)).item())
            print(f"[TRUNK PARITY mode={trunk_mode} layers={cold_trunk_layers}] L63 z_pl_cos={parity_cos:.5f}", flush=True)
            assert parity_cos > 0.98, f"TRUNK SHIFT: {parity_cos:.4f}"
    else:
        print(f"[TRUNK PARITY] Skipped (pure trunk-free arms only: {args.arms})", flush=True)

    t_c = time.time()
    raw_cold = [r for r in engine.fold_and_capture_batch(cold_smis, seed=17 + 100 * args.seed, obj_name=args.objective, c_aff=0.3) if r.get("ok")]
    if args.c_aff_from_pre and pre_scores:
        c_aff = float(np.percentile([-float(r["aff_val"]) for r in pre_scores], 85))
    else:
        c_aff = float(np.percentile([-r["aff_val"] for r in raw_cold], 85)) if raw_cold else 1.0
    cold_rows = []
    for r in raw_cold:
        rc = dict(r)
        rc["J"] = round(
            scalar_objective(
                args.objective, rc["pkt_ipsae"], rc["aff_prob"], rc["aff_val"],
                rc["qed"], rc["sa"], rc["g3"], c_aff=c_aff,
                pkt_occ=rc["pkt_occ"], lig_plddt=rc.get("lig_plddt", 0.75),
            ),
            4,
        )
        rc["J_bal"] = round(
            balanced_objective(
                rc["pkt_ipsae"], rc["aff_prob"], rc["aff_val"],
                rc["qed"], rc["sa"], rc["g3"], c_aff=c_aff, pkt_occ=rc["pkt_occ"], w_qed=0.50,
            ),
            4,
        )
        cold_rows.append(rc)
    if cold_trunk_layers:
        engine.extract_trunks_batch([r["smiles"] for r in cold_rows], layers=cold_trunk_layers)
        cold_rows = [r for r in cold_rows if r["smiles"] in engine.trunk_cache]
    print(
        f"[COLD SEEDS FOLDED {time.time()-t_c:.1f}s] {len(cold_rows)}/{len(cold_smis)} ok | c_aff={c_aff:.3f} | "
        f"best_J={max(r['J'] for r in cold_rows):.3f} | top5_ip={np.mean(sorted([r['pkt_ipsae'] for r in cold_rows], reverse=True)[:5]):.3f}",
        flush=True,
    )

    # Pre-score pre_anchors for OOF rho monitoring
    pre_J_vals: list[float] = []
    pre_mws: list[float] = []
    if pre_scores is not None:
        for sc in pre_scores:
            pre_J_vals.append(
                scalar_objective(
                    args.objective, sc["pkt_ipsae"], sc["aff_prob"], sc["aff_val"],
                    sc["qed"], sc["sa"], sc.get("g3", True), c_aff=c_aff,
                    pkt_occ=sc.get("pkt_occ", 1.0), lig_plddt=sc.get("lig_plddt", 0.75),
                )
            )
            pre_mws.append(float(sc.get("mw", 380.0)))

    # Precompute Morgan count FPs once for 1hZKRR trunk-free control if requested
    pre_fp_cnt_krr: Optional[np.ndarray] = None
    if any(c.get("topo") == "1hZKRR" for c in parsed_arms.values()) and pre_smis_used:
        pre_fp_cnt_krr = morgan_count_fp_matrix(pre_smis_used, mfg)
    krr_fp_cache: dict[str, np.ndarray] = {}

    def get_krr_fp_mat(smis: Sequence[str]) -> np.ndarray:
        missing = [s for s in smis if s not in krr_fp_cache]
        if missing:
            mat = morgan_count_fp_matrix(missing, mfg)
            for s, row in zip(missing, mat):
                krr_fp_cache[s] = row
        return np.stack([krr_fp_cache[s] for s in smis], axis=0) if smis else np.zeros((0, 2048), dtype=np.float32)

    def screen_candidates_ul63(
        cands_ok: list[dict], f_rows: list[dict], online: bool = True,
    ) -> tuple[np.ndarray, float, int]:
        """Unified single candidate evaluator: closed-form Dual Ridge on native Pairformer L63 (ZERO W_u2g, ZERO L21/L42 hooks!)."""
        simple_s2 = bool(args.simple_ul63)
        clean_s2 = bool(args.clean_l63) or simple_s2
        inc_cm = (not clean_s2)
        vs_parts: list[list[torch.Tensor]] = []
        rows_tr: list[dict[str, Any]] = []
        j_tr: list[float] = []
        if pre_v_L63_raw is not None and pre_scores is not None:
            vs_parts.append(pre_v_L63_raw[:3] if clean_s2 else pre_v_L63_raw)
            rows_tr.extend(pre_scores)
            j_tr.extend(pre_J_vals)
        if online or not rows_tr:
            f_use = [r for r in f_rows if r["smiles"] in engine.trunk_cache and 63 in engine.trunk_cache[r["smiles"]]["layers"]]
            if f_use:
                vs_on = views_for_smis([r["smiles"] for r in f_use], engine.trunk_cache, layers=[63], include_c_mean=inc_cm)
                vs_parts.append([v.float() for v in vs_on])
                rows_tr.extend(f_use)
                j_tr.extend([float(r["J"]) for r in f_use])
        n_v = len(vs_parts[0])
        vs_tr = [torch.cat([p[k] for p in vs_parts], dim=0).float() for k in range(n_v)]
        vs_va = views_for_smis([c["smiles"] for c in cands_ok], engine.trunk_cache, layers=[63], include_c_mean=inc_cm)
        ut, uv = [], []
        for vt, vv in zip(vs_tr, vs_va):
            mu = vt.mean(0, keepdim=True)
            sc = max(float((vt - mu).pow(2).sum(1).mean().sqrt().item()), 1e-6) * (4.0 if (not clean_s2 and int(vt.shape[1]) == 1) else 1.0)
            ut.append((vt - mu) / sc)
            uv.append((vv.float() - mu) / sc)
        U_tr = torch.cat(ut, dim=1).double().numpy()
        U_va = torch.cat(uv, dim=1).double().numpy()
        if simple_s2:
            med_tr = medchem_bonus_np(rows_tr, args.objective)
            Y_tr = (np.asarray(j_tr, dtype=np.float64) - med_tr)[:, None]
            w_obj = np.array([1.0], dtype=np.float64)
        else:
            Y_tr, w_obj, med_tr = score_rows_to_3d_components(rows_tr, args.objective, c_aff)
        pred_3d, oof_3d = fit_predict_dual_component_screener(U_tr @ U_tr.T, U_va @ U_tr.T, Y_tr, w_obj)
        scr_rho = spearman_np(oof_3d + med_tr, j_tr)
        acq = pred_3d + medchem_bonus_np(cands_ok, args.objective)
        return acq, scr_rho, int(U_tr.shape[0])

    # Lightweight scalar Z-space ridge cache for s1UL63 / s4UL63 & ConstMeanG cache for cmUL63
    scalar_s1_cache: dict[tuple[str, bool], tuple[torch.Tensor, float]] = {}
    cm_g_cache: dict[tuple[str, str], torch.Tensor] = {}

    def fit_scalar_z_ridge(f_rows: list[dict], mode: str, pre_only: bool) -> tuple[torch.Tensor, float, int]:
        """Closed-form spectral-floored ridge in raw Z-space (ZERO G_post, ZERO Boltz-2 readout hooks!).

        mode='s1': Z -> J_3D [d_z, 1]; mode='s4': Z -> [pkt_ipsae, aff_prob, aff_val, pkt_occ] [d_z, 4].
        """
        ck = (mode, pre_only)
        if pre_only and pre_Z_raw is not None and ck in scalar_s1_cache:
            W_c, rho_c = scalar_s1_cache[ck]
            return W_c, rho_c, int(pre_Z_raw.shape[0])
        z_parts, rows_all, j_all = [], [], []
        if pre_Z_raw is not None and pre_scores is not None:
            z_parts.append(pre_Z_raw.double())
            rows_all.extend(pre_scores)
            j_all.extend(pre_J_vals)
        if (not pre_only) or not z_parts:
            Z_on, ok_z = gen_encode(enc, tok, embed_fn, [r["smiles"] for r in f_rows], device="cpu")
            if ok_z:
                z_parts.append(Z_on.double())
                rows_all.extend([f_rows[i] for i in ok_z])
                j_all.extend([float(f_rows[i]["J"]) for i in ok_z])
        Xd = torch.cat(z_parts, dim=0)
        n = int(Xd.shape[0])
        Xc = Xd - Xd.mean(0, keepdim=True)
        K = Xc @ Xc.T
        evals, evecs = torch.linalg.eigh(0.5 * (K + K.T))
        evals = evals.clamp_min(0.0)
        tr_m = max(float(evals.mean().item()), 1e-12)
        ev_max = float(evals.max().item()) if evals.numel() > 0 else tr_m
        lam_floor = max(1.0 * tr_m, 0.01 * ev_max)
        a_grid = tuple(a for a in (0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0) if float(a) * tr_m >= lam_floor * 0.999) or (1.0, 3.0, 10.0, 30.0, 100.0, 300.0)
        med_all = medchem_bonus_np(rows_all, args.objective)
        if mode == "s1":
            Y_np = (np.asarray(j_all, dtype=np.float64) - med_all)[:, None]
        else:
            Y_np = np.stack([
                np.array([float(r.get("pkt_ipsae", r.get("ipsae", 0.05))) for r in rows_all], dtype=np.float64),
                np.array([float(r.get("aff_prob", 0.05)) for r in rows_all], dtype=np.float64),
                np.array([float(r.get("aff_val", 0.0)) for r in rows_all], dtype=np.float64),
                np.array([float(r.get("pkt_occ", 1.0)) for r in rows_all], dtype=np.float64),
            ], axis=1)
        Yd = torch.tensor(Y_np, dtype=torch.float64)
        W_cols, oof_cols = [], []
        for c in range(Yd.shape[1]):
            yc = Yd[:, c] - Yd[:, c].mean()
            uty = evecs.T @ yc
            best_mse, best_lam, best_oof = float("inf"), float(a_grid[-1]) * tr_m, torch.zeros(n, dtype=torch.float64)
            for a in a_grid:
                lam = float(a) * tr_m
                f = evals / (evals + lam)
                yh = evecs @ (f * uty)
                h = (evecs * evecs) @ f + 1.0 / float(n)
                loo_err = (yc - yh) / (1.0 - h).clamp_min(1e-4)
                mse = float(loo_err.pow(2).mean().item())
                if mse < best_mse:
                    best_mse, best_lam, best_oof = mse, lam, yc - loo_err
            alpha_c = evecs @ ((1.0 / (evals + best_lam)) * uty)
            W_cols.append((Xc.T @ alpha_c).float())
            oof_cols.append((Yd[:, c].mean() + best_oof).numpy())
        W_mat = torch.stack(W_cols, dim=1)  # [d_z, 1 or 4]
        if mode == "s1":
            rho_oof = spearman_np(oof_cols[0] + med_all, j_all)
        else:
            o_ip, o_ap, o_av, o_occ = oof_cols
            pred_j = np.array([
                scalar_objective(args.objective, o_ip[i], o_ap[i], o_av[i], rows_all[i]["qed"], rows_all[i]["sa"], True, c_aff=c_aff, pkt_occ=o_occ[i])
                for i in range(n)
            ])
            rho_oof = spearman_np(pred_j, j_all)
        print(f"[SCALAR-Z RIDGE {mode}] n={n} rho_oof={rho_oof:.4f} lam_floor={lam_floor:.1f}", flush=True)
        if pre_only and pre_Z_raw is not None:
            scalar_s1_cache[ck] = (W_mat, rho_oof)
        return W_mat, rho_oof, n

    def scalar4_anchor_grad(W_raw: torch.Tensor, a_rows: list[dict]) -> torch.Tensor:
        """Exact analytical bottleneck gradient dL/dy(y_true(c_a)) pulled back via W_raw [d_z, 4]."""
        w = OBJECTIVES[args.objective]
        grads = []
        for r in a_rows:
            ip = float(r.get("pkt_ipsae", r.get("ipsae", 0.05)))
            ap = float(r.get("aff_prob", 0.05))
            av = float(r.get("aff_val", 0.0))
            occ = float(r.get("pkt_occ", 1.0))
            g_ip = float(w["w_ip"]) / max(0.05, min(0.995, ip))
            g_ap = float(w["w_ap"]) / max(0.05, min(0.995, ap)) if w["w_ap"] > 0 else 0.0
            s_av = sig((-av - float(c_aff)) / 0.55)
            g_av = -(float(w["w_av"]) / 0.55) * (1.0 - s_av) if w["w_av"] > 0 else 0.0
            if args.objective == "balanced":
                g_occ = (0.90 / max(0.025, min(0.50, occ))) if occ < 0.50 else 0.0
            else:
                g_occ = (0.40 / max(0.10, min(0.995, occ))) if occ < 0.995 else 0.0
            gy = torch.tensor([g_ip, g_ap, g_av, g_occ], dtype=torch.float32)
            grads.append(W_raw @ gy)
        return torch.stack(grads, dim=0)

    def screen_candidates_krr_zfp(
        cands_ok: list[dict], Z_va_t: torch.Tensor, f_rows: list[dict],
    ) -> tuple[np.ndarray, float, int]:
        """Trunk-free nonlinear control: closed-form 4-comp Dual KRR on RBF(Z_coati) + TanimotoCount(MorganFP)."""
        z_parts, fp_parts, rows_tr, j_tr = [], [], [], []
        if pre_Z_raw is not None and pre_fp_cnt_krr is not None and pre_scores is not None:
            z_parts.append(pre_Z_raw.double().numpy())
            fp_parts.append(pre_fp_cnt_krr)
            rows_tr.extend(pre_scores)
            j_tr.extend(pre_J_vals)
        if f_rows:
            Z_on, ok_z = gen_encode(enc, tok, embed_fn, [r["smiles"] for r in f_rows], device="cpu")
            if ok_z:
                f_ok = [f_rows[i] for i in ok_z]
                z_parts.append(Z_on.double().numpy())
                fp_parts.append(get_krr_fp_mat([r["smiles"] for r in f_ok]))
                rows_tr.extend(f_ok)
                j_tr.extend([float(r["J"]) for r in f_ok])
        Z_tr = np.concatenate(z_parts, axis=0)
        Z_va = Z_va_t.double().numpy()
        FP_tr = np.concatenate(fp_parts, axis=0)
        FP_va = get_krr_fp_mat([c["smiles"] for c in cands_ok])
        zn_tr = np.sum(Z_tr * Z_tr, axis=1)
        zn_va = np.sum(Z_va * Z_va, axis=1)
        D2_tr = np.maximum(zn_tr[:, None] + zn_tr[None, :] - 2.0 * (Z_tr @ Z_tr.T), 0.0)
        D2_va = np.maximum(zn_va[:, None] + zn_tr[None, :] - 2.0 * (Z_va @ Z_tr.T), 0.0)
        iu = np.triu_indices(D2_tr.shape[0], k=1)
        med_d2 = max(float(np.median(D2_tr[iu])), 1e-6) if len(iu[0]) > 0 else 1.0
        K_tr = np.exp(-D2_tr / (2.0 * med_d2)) + tanimoto_count_kernel(FP_tr, FP_tr)
        K_va = np.exp(-D2_va / (2.0 * med_d2)) + tanimoto_count_kernel(FP_va, FP_tr)
        Y_tr, w_obj, med_tr = score_rows_to_3d_components(rows_tr, args.objective, c_aff)
        pred_3d, oof_3d = fit_predict_dual_component_screener(K_tr, K_va, Y_tr, w_obj)
        scr_rho = spearman_np(oof_3d + med_tr, j_tr)
        acq = pred_3d + medchem_bonus_np(cands_ok, args.objective)
        return acq, scr_rho, int(Z_tr.shape[0])

    # Cache frozen pre-only Hop 2 bridges if requested (zero refitting across rounds!)
    pre_only_cache: dict[tuple[str, str], tuple[UnifiedHop2Map, float, dict[str, Any]]] = {}

    def build_hop2_for_round(f_rows: list[dict], topo: str, hop2_kind: str, pre_only: bool):
        if pre_only and pre_bank is not None and (topo, hop2_kind) in pre_only_cache:
            return pre_only_cache[(topo, hop2_kind)]

        use_online = (not pre_only) or (pre_bank is None)
        X_parts, G_parts_list, J_all, mw_all, nlig_all, occ_all = [], [[] for _ in range(5)], [], [], [], []

        if pre_bank is not None:
            if topo == "1hMR":
                X_parts.append(pre_B)
            elif topo in ("1hZ", "1hZScr", "1hZUL63", "1hZUL63Pre", "1hZKRR", "cmUL63"):
                X_parts.append(pre_Z_raw)
            elif topo in ("raw2h", "raw2hZ", "raw2hL"):
                X_parts.append(pre_Uraw)
            elif topo == "raw2hM":
                X_parts.append(pre_ArawM)
            elif topo in BP_TOPOS:
                X_parts.append(pre_UL63_raw if hop2_kind in ("RawDual", "Links102", "NNLin", "NNMLP") else pre_AL63)
            elif topo == "hybMR":
                d_a, d_b = pre_A256.shape[1], pre_B.shape[1]
                X_parts.append(torch.cat([pre_A256 / math.sqrt(float(d_a)), (pre_B / math.sqrt(float(d_b))) * 0.65], dim=1))
            else:
                X_parts.append(pre_A256)
            for k in range(5):
                G_parts_list[k].append(pre_Gviews[k])
            J_all.extend(pre_J_vals)
            mw_all.extend(pre_mws)
            nlig_all.extend(pre_nlig)
            occ_all.extend(pre_pkt_occs)

        if use_online:
            f_s = [
                r["smiles"] for r in f_rows
                if r["smiles"] in engine.post_cache and "g1_pre" in engine.post_cache[r["smiles"]]
                and (topo in TRUNK_FREE_TOPOS or r["smiles"] in engine.trunk_cache)
            ]
            f_j_map = {r["smiles"]: float(r["J"]) for r in f_rows}
            if topo in ("1hMR", "1hZ", "1hZScr", "1hZUL63", "1hZUL63Pre", "1hZKRR", "cmUL63", "hybMR"):
                Z_on, ok_z = gen_encode(enc, tok, embed_fn, f_s, device="cpu")
                f_s = [f_s[i] for i in ok_z]
                if topo in ("1hZ", "1hZScr", "1hZUL63", "1hZUL63Pre", "1hZKRR", "cmUL63"):
                    X_parts.append(Z_on.float())
                else:
                    B_on = Y_space.transform([Z_on], apply_fresh=False)
                    if topo == "1hMR":
                        X_parts.append(B_on)
                    else:
                        A_on = X_sp_256.transform(views_for_smis(f_s, engine.trunk_cache), apply_fresh=False)
                        X_parts.append(torch.cat([A_on / math.sqrt(float(A_on.shape[1])), (B_on / math.sqrt(float(B_on.shape[1]))) * 0.65], dim=1))
            elif topo in ("raw2h", "raw2hZ", "raw2hL"):
                vs_on = views_for_smis(f_s, engine.trunk_cache)
                X_parts.append(views_to_raw_u(vs_on))
            elif topo == "raw2hM":
                vs_on = views_for_smis(f_s, engine.trunk_cache)
                X_parts.append(X_sp_raw_mrcca.transform([v.float() for v in vs_on], apply_fresh=False))
            elif topo in BP_TOPOS:
                vs_l63 = views_for_smis(f_s, engine.trunk_cache, layers=[63], include_c_mean=True)
                X_parts.append(views_to_raw_l63(vs_l63) if hop2_kind in ("RawDual", "Links102", "NNLin", "NNMLP") else X_sp_L63.transform(vs_l63, apply_fresh=False))
            else:
                A_on = X_sp_256.transform(views_for_smis(f_s, engine.trunk_cache), apply_fresh=False)
                X_parts.append(A_on)
            G_on = [
                torch.stack([engine.post_cache[s]["z_conf_pl"].reshape(-1) for s in f_s]),
                torch.stack([engine.post_cache[s]["z_conf_lp"].reshape(-1) for s in f_s]),
                torch.stack([engine.post_cache[s]["s_conf_lig"].reshape(-1) for s in f_s]),
                torch.stack([engine.post_cache[s]["g1_pre"].reshape(-1) for s in f_s]),
                torch.stack([engine.post_cache[s]["g2_pre"].reshape(-1) for s in f_s]),
            ]
            for k in range(5):
                G_parts_list[k].append(G_on[k])
            J_all.extend([f_j_map[s] for s in f_s])
            mw_all.extend([float(engine.fold_cache[s]["mw"]) for s in f_s])
            nlig_all.extend([int(engine.post_cache[s]["n_lig_tokens"]) for s in f_s])
            occ_all.extend([float(engine.fold_cache[s].get("pkt_occ", 1.0)) for s in f_s])

        X_fit = torch.cat(X_parts, dim=0)
        G_fit = [torch.cat(G_parts_list[k], dim=0) for k in range(5)]
        x_sp_hint = (
            Y_space if topo == "1hMR"
            else (X_sp_raw_mrcca if topo == "raw2hM"
                  else (X_sp_L63 if (topo in BP_TOPOS and hop2_kind not in ("RawDual", "Links102", "NNLin", "NNMLP"))
                        else (X_sp_256 if topo in ("2hRev", "2hMR") else None)))
        )
        x_vdims = (
            l63_view_dims if topo in BP_TOPOS
            else (raw_u_view_dims if topo in ("raw2h", "raw2hZ", "raw2hL") else None)
        )
        # If Links102 Hop 2 has extra unpaired Pairformer trunks (> 2,000 in trunks file), pass them for X_space!
        x_unp = None
        if hop2_kind == "Links102" and len(trunks["smiles"]) > 2000 and pre_bank is not None:
            used_pos = set(p_tpos)
            rem_pos = [i for i in range(len(trunks["smiles"])) if i not in used_pos]
            if rem_pos:
                if topo in BP_TOPOS:
                    v_rem = extract_ml3_views(trunks, rem_pos, [63])
                    x_unp = [(v.float() - mu) / sc for v, mu, sc in zip(v_rem, l63_raw_means, l63_raw_scales)]
                elif topo in ("raw2h", "raw2hL"):
                    v_rem = extract_ml3_views(trunks, rem_pos, [21, 42, 63])
                    x_unp = [(v.float() - mu) / sc for v, mu, sc in zip(v_rem, raw_u_means, raw_u_scales)]
        w_off = float(args.anchor_weight_off)
        sw_fit = (
            torch.tensor([1.0 if o >= 0.25 else w_off for o in occ_all], dtype=torch.float32)
            if (w_off < 0.999 and len(occ_all) == int(X_fit.shape[0]))
            else None
        )
        h2_map = fit_unified_hop2(
            X_fit, G_fit, P=P, hop2_kind=hop2_kind, x_space_for_mrcca=x_sp_hint,
            seed=7 + args.seed, full_rank_g=(int(args.hop2_cap) <= 0),
            x_view_dims=x_vdims, x_unpaired_tables=x_unp, xprot_prior=xprot_prior,
            sample_weights=sw_fit, legacy_rawdual_scale=bool(args.legacy_rawdual_scale),
        )
        X_fit_centered = X_fit.float() - X_fit.float().mean(0, keepdim=True)
        x_std_rms = max(float(X_fit_centered.pow(2).sum(dim=1).mean().sqrt().item()), 1e-6)
        v_mahal_fit = None
        if hop2_kind in ("RawDual", "Links102") and any(c.get("ascent") in ("msMN", "msMP") for c in parsed_arms.values()):
            # Exact empirical Mahalanobis metric on training anchor span (zero extra hyperparams, preserves Euclidean direction!)
            Xc_d = X_fit_centered.double()
            ev_m, U_m = torch.linalg.eigh(Xc_d @ Xc_d.T)
            k_m = min(256, int((ev_m > 1e-8).sum().item()))
            if k_m > 0:
                s_m = ev_m[-k_m:].flip(0).sqrt().clamp_min(1e-6)
                Vt_m = (U_m[:, -k_m:].flip(1).T @ Xc_d) / s_m[:, None]
                sig_m = (s_m / math.sqrt(float(Xc_d.shape[0]))).clamp_min(1e-4)
                v_mahal_fit = (Vt_m.T / sig_m[None, :]).float()

        with torch.no_grad():
            zc_pl_o, zc_lp_o, sc_lig_o, g1_o, g2_o = h2_map.split_blocks(h2_map.Y_oof_cat)
            L_oof, _ = engine.eval_frozen_readout_heads(
                zc_pl_o, zc_lp_o, sc_lig_o, g1_o, g2_o,
                mw=mw_all, n_lig_tokens=nlig_all, obj_name=args.objective, c_aff=c_aff,
            )
        rho_oof = spearman_np(L_oof.cpu().numpy(), J_all)
        meta = {
            "topo": topo, "hop2": hop2_kind,
            "d_a": int(X_sp_256.axes.shape[1]) if X_sp_256 is not None else 0,
            "d_b": int(Y_space.axes.shape[1]), "gamma_b": 0.65, "x_std_rms": x_std_rms,
            "V_mahal": v_mahal_fit, "X_fit_centered": (X_fit_centered if any(c.get("ascent") == "msDM" for c in parsed_arms.values()) else None),
            **h2_map.diag,
        }
        if pre_only and pre_bank is not None:
            pre_only_cache[(topo, hop2_kind)] = (h2_map, rho_oof, meta)
        return h2_map, rho_oof, meta

    def x_features_for_smis(smis: list[str], topo: str, hop2_kind: str = "") -> tuple[list[int], torch.Tensor]:
        if topo == "1hMR":
            Z_c, ok_z = gen_encode(enc, tok, embed_fn, smis, device="cpu")
            return ok_z, Y_space.transform([Z_c], apply_fresh=False)
        if topo in ("1hZ", "1hZScr", "1hZUL63", "1hZUL63Pre", "1hZKRR", "0gUL63", "s1UL63", "s4UL63", "cmUL63"):
            Z_c, ok_z = gen_encode(enc, tok, embed_fn, smis, device="cpu")
            return ok_z, Z_c.float()
        if topo in ("raw2h", "raw2hZ", "raw2hL"):
            vs_c = views_for_smis(smis, engine.trunk_cache)
            return list(range(len(smis))), views_to_raw_u(vs_c)
        if topo == "raw2hM":
            vs_c = views_for_smis(smis, engine.trunk_cache)
            return list(range(len(smis))), X_sp_raw_mrcca.transform([v.float() for v in vs_c], apply_fresh=False)
        if topo in BP_TOPOS:
            vs_l63 = views_for_smis(smis, engine.trunk_cache, layers=[63], include_c_mean=True)
            if hop2_kind in ("RawDual", "Links102", "NNLin", "NNMLP"):
                return list(range(len(smis))), views_to_raw_l63(vs_l63)
            return list(range(len(smis))), X_sp_L63.transform(vs_l63, apply_fresh=False)
        if topo == "hybMR":
            Z_c, ok_z = gen_encode(enc, tok, embed_fn, smis, device="cpu")
            s_ok = [smis[i] for i in ok_z]
            A_c = X_sp_256.transform(views_for_smis(s_ok, engine.trunk_cache), apply_fresh=False)
            B_c = Y_space.transform([Z_c], apply_fresh=False)
            return ok_z, torch.cat([A_c / math.sqrt(float(A_c.shape[1])), (B_c / math.sqrt(float(B_c.shape[1]))) * 0.65], dim=1)
        # Fix C1: consistent apply_fresh=False across Hop 2 fit, screening, and pullback
        A_c = X_sp_256.transform(views_for_smis(smis, engine.trunk_cache), apply_fresh=False)
        return list(range(len(smis))), A_c

    def a63_cotangent_to_raw_views(g_a63: torch.Tensor, raw_mode: bool = False) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        """Exact adjoint of L63 Hop 2 input transform (either zero-PCA raw block-scaled or X_sp_L63)."""
        if raw_mode:
            assert l63_raw_scales is not None
            g_u = g_a63.double().reshape(-1)
            parts = []
            off = 0
            for dim_k, sc_k in zip(l63_view_dims, l63_raw_scales):
                parts.append((g_u[off : off + dim_k] / float(sc_k)).float())
                off += dim_k
            g_cm = parts[3] if len(parts) > 3 else None
            return parts[0], parts[1], parts[2], g_cm
        assert X_sp_L63 is not None
        g_u = (g_a63.double().reshape(1, -1) @ X_sp_L63.axes.double().T).reshape(-1)
        parts = []
        off = 0
        for dim_k, sc_k in zip(l63_view_dims, X_sp_L63.size):
            parts.append((g_u[off : off + dim_k] / float(sc_k)).float())
            off += dim_k
        g_cm = parts[3] if len(parts) > 3 else None
        return parts[0], parts[1], parts[2], g_cm

    def bp_pullback_from_g63(
        g_a63_mat: torch.Tensor, anc_smis_local: list[str], topo: str, raw_mode: bool = False
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        """Pull L63 cotangent matrix [K, d63] into raw COATI dZ [K, 256] via bpL63 / bpL63M / bpL21 / bpML3."""
        if topo == "bpL63M":
            assert hop1_l63_mrcca is not None
            return hop1_l63_mrcca.diff_kalman_coati(g_a63_mat.float(), h=0.60), {}
        g_v63_list = [a63_cotangent_to_raw_views(g_a63_mat[i], raw_mode=raw_mode) for i in range(int(g_a63_mat.shape[0]))]
        diag_bp: dict[str, Any] = {}
        if topo == "bpL63":
            dZ_list = []
            W63 = W_b2v_layers[63].double()
            for gz, gs, gl, _ in g_v63_list:
                gv = torch.cat([gz, gs, gl], dim=0).double()
                g_b = (gv.reshape(1, -1) @ W63.T).reshape(-1)
                dZ_list.append(b_grad_to_raw_dz(g_b, Y_space))
            return torch.stack(dZ_list, dim=0), diag_bp

        assert backprop_l63_to_layers is not None, "pairformer_backprop.py not importable"
        t_layers = (21,) if topo in ("bpL21", "bpL21L", "bpL21M") else (21, 42)
        grads_by_smi, diag_bp = backprop_l63_to_layers(
            engine.worker, anc_smis_local, seq=seq, ppos=ppos, msa_path=msa_path,
            g_v63_list=g_v63_list, target_layers=t_layers, rec=3,
            with_pocket=(trunk_mode == "pocket"),
        )
        dZ_list = []
        cos_21_63, cos_42_63, cos_21_42 = [], [], []
        if topo == "bpL21L":
            assert hop1_l21_links102 is not None
            for i, smi in enumerate(anc_smis_local):
                gz21, gs21, gl21 = grads_by_smi[smi][21]
                gv21 = torch.cat([gz21, gs21, gl21], dim=0)
                dZ_list.append(hop1_l21_links102.pullback_raw_cotangent(gv21))
            return torch.stack(dZ_list, dim=0), diag_bp
        if topo == "bpL21M":
            assert hop1_l21_mrcca is not None and X_sp_L21_full is not None and raw_cotangent_to_space_cotangent is not None
            for i, smi in enumerate(anc_smis_local):
                gz21, gs21, gl21 = grads_by_smi[smi][21]
                gv21 = torch.cat([gz21, gs21, gl21], dim=0)
                g_a21 = raw_cotangent_to_space_cotangent(gv21, X_sp_L21_full)
                dZ_list.append(hop1_l21_mrcca.diff_kalman_coati(g_a21, h=0.60).reshape(-1))
            return torch.stack(dZ_list, dim=0), diag_bp
        if topo == "bpML3L":
            assert hop1_bpml3_links102 is not None
            for i, smi in enumerate(anc_smis_local):
                gz21, gs21, gl21 = grads_by_smi[smi][21]
                gz42, gs42, gl42 = grads_by_smi[smi][42]
                gz63, gs63, gl63, _ = g_v63_list[i]
                gv_all = torch.cat([gz21, gs21, gl21, gz42, gs42, gl42, gz63, gs63, gl63], dim=0)
                dZ_list.append(hop1_bpml3_links102.pullback_raw_cotangent(gv_all))
            return torch.stack(dZ_list, dim=0), diag_bp
        if topo == "bpML3M":
            assert hop1_bpml3_mrcca is not None and X_sp_bpML3_full is not None and raw_cotangent_to_space_cotangent is not None
            for i, smi in enumerate(anc_smis_local):
                gz21, gs21, gl21 = grads_by_smi[smi][21]
                gz42, gs42, gl42 = grads_by_smi[smi][42]
                gz63, gs63, gl63, _ = g_v63_list[i]
                gv_all = torch.cat([gz21, gs21, gl21, gz42, gs42, gl42, gz63, gs63, gl63], dim=0)
                g_a_all = raw_cotangent_to_space_cotangent(gv_all, X_sp_bpML3_full)
                dZ_list.append(hop1_bpml3_mrcca.diff_kalman_coati(g_a_all, h=0.60).reshape(-1))
            return torch.stack(dZ_list, dim=0), diag_bp
        W21 = W_b2v_layers[21].double()
        W42 = W_b2v_layers[42].double()
        W63 = W_b2v_layers[63].double()
        for i, smi in enumerate(anc_smis_local):
            gz21, gs21, gl21 = grads_by_smi[smi][21]
            g_b21 = (torch.cat([gz21, gs21, gl21], dim=0).double().reshape(1, -1) @ W21.T).reshape(-1)
            if topo == "bpL21":
                gz63, gs63, gl63, _ = g_v63_list[i]
                g_b63 = (torch.cat([gz63, gs63, gl63], dim=0).double().reshape(1, -1) @ W63.T).reshape(-1)
                cos_21_63.append(float(F.cosine_similarity(g_b21.unsqueeze(0), g_b63.unsqueeze(0)).item()))
                dZ_list.append(b_grad_to_raw_dz(g_b21, Y_space))
            else:
                gz42, gs42, gl42 = grads_by_smi[smi][42]
                g_b42 = (torch.cat([gz42, gs42, gl42], dim=0).double().reshape(1, -1) @ W42.T).reshape(-1)
                gz63, gs63, gl63, _ = g_v63_list[i]
                g_b63 = (torch.cat([gz63, gs63, gl63], dim=0).double().reshape(1, -1) @ W63.T).reshape(-1)
                u21 = g_b21 / g_b21.norm().clamp_min(1e-12)
                u42 = g_b42 / g_b42.norm().clamp_min(1e-12)
                u63 = g_b63 / g_b63.norm().clamp_min(1e-12)
                cos_21_63.append(float((u21 * u63).sum().item()))
                cos_42_63.append(float((u42 * u63).sum().item()))
                cos_21_42.append(float((u21 * u42).sum().item()))
                dZ_list.append(b_grad_to_raw_dz((u21 + u42 + u63) / 3.0, Y_space))
        if cos_21_63:
            diag_bp["cos_21_63"] = round(float(np.mean(cos_21_63)), 3)
        if cos_42_63:
            diag_bp["cos_42_63"] = round(float(np.mean(cos_42_63)), 3)
        if cos_21_42:
            diag_bp["cos_21_42"] = round(float(np.mean(cos_21_42)), 3)
        return torch.stack(dZ_list, dim=0), diag_bp

    def lift_a256_grad_to_mrcca_dz(g_a256_fresh: torch.Tensor) -> torch.Tensor:
        """Exact 1-step pullback of 256-PC A_fresh gradient through MultiRidgeCCA Hop 1 (exact limit of LocalDelta)."""
        k_sub = int(g_a256_fresh.numel())
        signs = (X_sp_256.V[:, :k_sub].double() * X_sp_ml3.V[:, :k_sub].double()).sum(dim=0).sign()
        W_sub = mr_ml3.linear_map_in_space("mean")[:k_sub, :].double()
        g_b = (g_a256_fresh.double().reshape(1, -1) * signs[None, :]) @ W_sub
        return b_grad_to_raw_dz(g_b.reshape(-1), Y_space)

    def lift_a256_delta_to_mrcca_dz(A_opt_256: torch.Tensor, A_anc_256: torch.Tensor) -> torch.Tensor:
        """Exact LocalDelta mapping of multi-step 256-PC trunk displacement through full 1,499-PC MultiRidgeCCA."""
        k_sub = int(A_opt_256.shape[1])
        signs = (X_sp_256.V[:, :k_sub].double() * X_sp_ml3.V[:, :k_sub].double()).sum(dim=0).sign().float()
        dA_sub = (A_opt_256.float() - A_anc_256.float()) * signs[None, :]
        # Exact linear differential: mr_ml3.predict_coati(A_anc + dA) - mr_ml3.predict_coati(A_anc) = dA_full @ W_mean -> unmap
        W_sub = mr_ml3.linear_map_in_space("mean")[:k_sub, :].double()
        dB = dA_sub.double() @ W_sub  # [M, 256]
        V_s = Y_space.V.double() * Y_space.var.double().sqrt()[None, :]
        return ((dB @ V_s.T) * float(Y_space.size[0])).float()

    # -----------------------------------------------------------------------
    # Run Requested Arms
    # -----------------------------------------------------------------------
    arm_summaries = {}
    panel_out: dict[str, list[dict]] = {}

    for arm_name in args.arms:
        cfg = parsed_arms[arm_name]
        step_mults = LR_PRESETS[cfg["lr"]]
        print(f"\n================ RUNNING {arm_name} (cfg={cfg}, step_mults={step_mults}) ================", flush=True)
        t_arm = time.time()
        folded = [dict(r, round=0) for r in cold_rows]
        # Fair exclusion: online-only Base_GP_Full never trains on pre-anchors, so only exclude cold seeds for it!
        excl_arm = set(cold_smis_set) if cfg["kind"] == "gp_full" else set(excl_base)
        round_logs = []
        # Sequential 1-molecule-at-a-time chain state (used only when --propose-mode chain)
        chain_cur_idx: Optional[int] = None
        chain_exhausted: set[str] = set()
        chain_exhausted_fps: list[Any] = []
        chain_fails = 0
        chain_accepts = 0
        chain_restarts = 0
        chain_streak = 0
        mid_rd = max(1, int(round(80.0 / max(1, int(args.per_round)))))

        for rd in range(1, args.rounds + 1):
            t_rd = time.time()
            if args.propose_mode == "chain" and cfg["kind"] == "m2":
                if chain_cur_idx is None or chain_fails >= 5:
                    if chain_cur_idx is not None:
                        ex_s = folded[chain_cur_idx]["smiles"]
                        chain_exhausted.add(ex_s)
                        m_ex = Chem.MolFromSmiles(ex_s)
                        if m_ex is not None:
                            chain_exhausted_fps.append(mfg.GetFingerprint(m_ex))
                        chain_restarts += 1
                    # Pick best diverse unvisited molecule to start/restart a 1-molecule chain
                    order_c = sorted(range(len(folded)), key=lambda i: -float(folded[i]["J"]))
                    picked = None
                    for ii in order_c:
                        s_ii = folded[ii]["smiles"]
                        if s_ii in chain_exhausted:
                            continue
                        m_ii = Chem.MolFromSmiles(s_ii)
                        fp_ii = mfg.GetFingerprint(m_ii) if m_ii is not None else None
                        if fp_ii is not None and any(DataStructs.TanimotoSimilarity(fp_ii, pf) > 0.65 for pf in chain_exhausted_fps):
                            continue
                        picked = ii
                        break
                    if picked is None:
                        for ii in order_c:
                            if folded[ii]["smiles"] not in chain_exhausted:
                                picked = ii
                                break
                    if picked is None:
                        chain_exhausted.clear()
                        chain_exhausted_fps.clear()
                        picked = order_c[0]
                    chain_cur_idx = picked
                    chain_fails = 0
                    chain_streak = 0
                anc_idx = [chain_cur_idx]
            else:
                anc_idx = select_diverse_top_anchors(folded, mfg, max_k=(max(10, int(args.per_round)) if args.propose_mode == "direct" else 8))
            f_smis = [r["smiles"] for r in folded]
            if cfg["kind"] in ("gp_full", "gp_pre"):
                Z_f, ok_z = gen_encode(enc, tok, embed_fn, f_smis, device="cpu")
                ok_pos = {orig_i: k for k, orig_i in enumerate(ok_z)}
                a_orig = [i for i in anc_idx if i in ok_pos]
                a_pos = [ok_pos[i] for i in a_orig]
                anc_rows = [folded[i] for i in a_orig]
                anc_smis = [r["smiles"] for r in anc_rows]
                Z_anc = Z_f[a_pos]
            else:
                anc_smis_raw = [folded[i]["smiles"] for i in anc_idx]
                Z_anc, ok_a = gen_encode(enc, tok, embed_fn, anc_smis_raw, device="cpu")
                a_orig = [anc_idx[i] for i in ok_a]
                anc_rows = [folded[i] for i in a_orig]
                anc_smis = [r["smiles"] for r in anc_rows]
                if not anc_smis:
                    if args.propose_mode == "chain" and chain_cur_idx is not None:
                        chain_fails = 5
                    continue
            shared_decode_seed = 1000 * rd + 100000 * int(args.seed)
            extra_rd: dict[str, Any] = {}

            if cfg["kind"] in ("gp_full", "gp_pre"):
                v_f = views_for_smis([f_smis[i] for i in ok_z], engine.trunk_cache)
                U_on = views_to_scaled_u(v_f, X_sp_ml3)
                y_on = torch.tensor([folded[i]["J"] for i in ok_z], dtype=torch.float32)
                if cfg["kind"] == "gp_pre" and pre_U_ml3 is not None and pre_Z_raw is not None:
                    U_f = torch.cat([pre_U_ml3, U_on], dim=0)
                    Z_fit = torch.cat([pre_Z_raw, Z_f], dim=0)
                    y_f = torch.cat([torch.tensor(pre_J_vals, dtype=torch.float32), y_on], dim=0)
                    a_pos_fit = [pre_U_ml3.shape[0] + idx_a for idx_a in a_pos]
                else:
                    U_f, Z_fit, y_f = U_on, Z_f, y_on
                    a_pos_fit = a_pos
                u_rms = max(float((U_f - U_f.mean(0)).pow(2).sum(1).mean().sqrt().item()), 1e-6)
                z_rms = max(float((Z_fit - Z_fit.mean(0)).pow(2).sum(1).mean().sqrt().item()), 1e-6)
                H_f = torch.cat([U_f / u_rms, (Z_fit / z_rms) * 0.65], dim=1)
                gp_model = SimpleRBFGP(H_f, y_f)
                extra_rd["gp_loo_r"] = round(float(gp_model.loo_r), 3)
                extra_rd["gp_n_fit"] = int(H_f.shape[0])

                H_anc = H_f[a_pos_fit]
                U_anc = U_f[a_pos_fit]
                with torch.enable_grad():
                    H_opt = optimize_gp_starts(
                        gp_model, H_anc, steps=80, lr=0.06, kappa=0.35,
                        max_radius=float(args.gp_max_radius), opt_mode="exact_span_multi", d_u=U_f.shape[1],
                    )
                n_rep = max(1, H_opt.shape[0] // H_anc.shape[0])
                U_anc_r = U_anc.repeat(n_rep, 1)
                Z_anc_r = Z_anc.repeat(n_rep, 1)
                U_opt = H_opt[:, :U_f.shape[1]] * u_rms
                dZ_chem = (H_opt[:, U_f.shape[1]:] - H_anc.repeat(n_rep, 1)[:, U_f.shape[1]:]) * (z_rms / 0.65)
                if cfg["kind"] == "gp_pre" and hop1_raw_mrcca is not None and X_sp_raw_mrcca is not None:
                    # Fair equal-bridge Hop 1 for Base_GP_Pre1500: same bug-fixed FixedMultiRidgeCCA Hop 1 as M2_raw2hM!
                    dA_fold = ((U_opt - U_anc_r) @ X_sp_raw_mrcca.axes).float()
                    dZ_fold = hop1_raw_mrcca.diff_kalman_coati(dA_fold, h=0.60)
                else:
                    X_opt = (U_opt - X_sp_ml3.mean[None, :]) @ X_sp_ml3.axes
                    X_anc_r = (U_anc_r - X_sp_ml3.mean[None, :]) @ X_sp_ml3.axes
                    if X_sp_ml3.new_var is not None:
                        sc_fr = X_sp_ml3.new_var.clamp_min(0.05).rsqrt().float()[None, :]
                        X_opt, X_anc_r = X_opt * sc_fr, X_anc_r * sc_fr
                    dZ_fold = (mr_ml3.predict_coati(X_opt, mode="mean") - mr_ml3.predict_coati(X_anc_r, mode="mean")).float()
                dZ_use = (dZ_fold / dZ_fold.norm(dim=1).mean().clamp_min(1e-6)) + 0.50 * (dZ_chem / dZ_chem.norm(dim=1).mean().clamp_min(1e-6))
                Z_props = make_interleaved_local_proposals(Z_anc_r, dZ_use, z_step_scale, step_mults=step_mults, n_ckpts=n_rep)

                cands_raw = decode_candidates_coati(Z_props, excl_arm, enc, tok, pcat, bcat, mfg, cov_noise_L, n_lo, n_hi, shared_decode_seed, decode_fn=gen_decode)
                engine.extract_trunks_batch([c["smiles"] for c in cands_raw], layers=[21, 42, 63])
                cands = [c for c in cands_raw if c["smiles"] in engine.trunk_cache]
                if not cands:
                    continue
                Z_c, ok_cz = gen_encode(enc, tok, embed_fn, [c["smiles"] for c in cands], device="cpu")
                c_ok = [cands[i] for i in ok_cz]
                U_c = views_to_scaled_u(views_for_smis([c["smiles"] for c in c_ok], engine.trunk_cache), X_sp_ml3)
                H_c = torch.cat([U_c / u_rms, (Z_c / z_rms) * 0.65], dim=1)
                mu_c, sd_c = gp_model.predict(H_c)
                acq = (mu_c + 0.25 * sd_c).numpy()
            else:
                # PURE GP-FREE METHOD 2!
                topo, hop2_kind, ascent, pre_only = cfg["topo"], cfg["hop2"], cfg["ascent"], cfg["pre_only"]
                if topo == "0gUL63":
                    # A1 ZeroGrad control: ZERO Stage 1 bridge/gradient, pure covariance-matched local exploration around top-8 elites!
                    extra_rd["m2_oof_rho"] = 0.0
                    extra_rd["n_h2"] = 0
                    anc_smis_u = list(anc_smis)
                    Z_anc_u = Z_anc
                    Z_props = Z_anc_u.clone()
                elif topo in ("s1UL63", "s4UL63"):
                    # A2/A3 Head-free scalar Z-space ridge (ZERO G_post, ZERO Boltz-2 readout hooks!)
                    W_sc, sc_rho, sc_n = fit_scalar_z_ridge(folded, mode=("s1" if topo == "s1UL63" else "s4"), pre_only=pre_only)
                    extra_rd["m2_oof_rho"] = round(float(sc_rho), 4)
                    extra_rd["n_h2"] = sc_n
                    anc_smis_u = list(anc_smis)
                    Z_anc_u = Z_anc
                    if topo == "s1UL63":
                        dZ_use = W_sc[:, 0].unsqueeze(0).expand(Z_anc_u.shape[0], -1).clone()
                    else:
                        dZ_use = scalar4_anchor_grad(W_sc, anc_rows)
                    if args.simple_decode:
                        Z_props = Z_anc_u + (0.45 * z_step_scale) * F.normalize(dZ_use, dim=1)
                    else:
                        Z_props = make_interleaved_local_proposals(Z_anc_u, dZ_use, z_step_scale, step_mults=step_mults)
                else:
                    h2_map, m2_rho, h2_meta = build_hop2_for_round(folded, topo=topo, hop2_kind=hop2_kind, pre_only=pre_only)
                    extra_rd["m2_oof_rho"] = m2_rho
                    extra_rd["n_h2"] = h2_meta["n_fit"]
                    if "oof_cnll" in h2_meta:
                        extra_rd["h2_cnll"] = h2_meta["oof_cnll"]

                    ok_anc_idx, X_anc = x_features_for_smis(anc_smis, topo=topo, hop2_kind=hop2_kind)
                    anc_smis_u = [anc_smis[i] for i in ok_anc_idx]
                    Z_anc_u = Z_anc[ok_anc_idx]

                    if topo == "cmUL63":
                        # A2b ConstMeanG: constant mean head cotangent across pre-anchors (zero per-anchor backprop!)
                        cm_key = (hop2_kind, args.objective)
                        if cm_key not in cm_g_cache:
                            assert pre_Gviews is not None and pre_mws and pre_nlig
                            g_sum = torch.zeros(sum(int(v.shape[1]) for v in pre_Gviews), dtype=torch.float64)
                            n_pre_cm = int(pre_Gviews[0].shape[0])
                            for i0 in range(0, n_pre_cm, 64):
                                i1 = min(n_pre_cm, i0 + 64)
                                zpl = pre_Gviews[0][i0:i1].reshape(i1 - i0, P, -1).clone().detach().float().requires_grad_(True)
                                zlp = pre_Gviews[1][i0:i1].reshape(i1 - i0, P, -1).clone().detach().float().requires_grad_(True)
                                scl = pre_Gviews[2][i0:i1].clone().detach().float().requires_grad_(True)
                                g1b = pre_Gviews[3][i0:i1].clone().detach().float().requires_grad_(True)
                                g2b = pre_Gviews[4][i0:i1].clone().detach().float().requires_grad_(True)
                                with torch.enable_grad():
                                    L_b, _ = engine.eval_frozen_readout_heads(
                                        zpl, zlp, scl, g1b, g2b,
                                        mw=pre_mws[i0:i1], n_lig_tokens=pre_nlig[i0:i1],
                                        obj_name=args.objective, c_aff=c_aff,
                                    )
                                    L_b.sum().backward()
                                g_cat = torch.cat([
                                    t.grad.detach().reshape(i1 - i0, -1).cpu() if t.grad is not None else torch.zeros(i1 - i0, t[0].numel())
                                    for t in (zpl, zlp, scl, g1b, g2b)
                                ], dim=1)
                                g_sum += g_cat.double().sum(dim=0)
                            g_mean = (g_sum / float(max(n_pre_cm, 1))).float()
                            cm_g_cache[cm_key] = h2_map.pullback_at_x(X_anc[0], g_mean).float().reshape(-1)
                            print(f"[CONST-MEAN-G] Computed mean head cotangent across {n_pre_cm} pre-anchors (||dZ||={cm_g_cache[cm_key].norm():.3f})", flush=True)
                        dZ_use = cm_g_cache[cm_key].unsqueeze(0).expand(Z_anc_u.shape[0], -1).clone()
                        if args.simple_decode:
                            Z_props = Z_anc_u + (0.45 * z_step_scale) * F.normalize(dZ_use, dim=1)
                        else:
                            Z_props = make_interleaved_local_proposals(Z_anc_u, dZ_use, z_step_scale, step_mults=step_mults)
                    elif ascent == "1s":
                        G_grads = engine.compute_m2_head_gradients_cat(anc_smis_u, obj_name=args.objective, c_aff=c_aff)
                        if topo in BP_TOPOS:
                            g_a63_mat = torch.stack([h2_map.pullback_at_x(X_anc[gi], G_grads[gi]) for gi in range(G_grads.shape[0])], dim=0)
                            dZ_use, diag_bp = bp_pullback_from_g63(g_a63_mat, anc_smis_u, topo=topo, raw_mode=(hop2_kind in ("RawDual", "Links102", "NNLin", "NNMLP")))
                            extra_rd.update(diag_bp)
                        else:
                            dZ_list = []
                            for gi in range(G_grads.shape[0]):
                                g_in = h2_map.pullback_at_x(X_anc[gi], G_grads[gi])
                                if topo == "2hRev":
                                    g_b = rev_ml3_256.pullback(g_in)
                                    dZ_list.append(b_grad_to_raw_dz(g_b, Y_space))
                                elif topo == "2hMR":
                                    dZ_list.append(lift_a256_grad_to_mrcca_dz(g_in))
                                elif topo == "raw2h":
                                    g_b = (g_in.double().reshape(1, -1) @ W_b2u_raw.double().T).reshape(-1)
                                    dZ_list.append(b_grad_to_raw_dz(g_b, Y_space))
                                elif topo == "raw2hZ":
                                    dZ_list.append((g_in.double().reshape(1, -1) @ W_z2u_raw.double().T).reshape(-1).float())
                                elif topo == "raw2hL":
                                    parts_v, off = [], 0
                                    for dim_k, sc_k in zip(raw_u_view_dims, raw_u_scales):
                                        parts_v.append(g_in[off : off + dim_k].double() / float(sc_k))
                                        off += dim_k
                                    dZ_list.append(hop1_ml3_links102.pullback_raw_cotangent(torch.cat(parts_v, dim=0)))
                                elif topo == "raw2hM":
                                    assert hop1_raw_mrcca is not None
                                    dZ_list.append(hop1_raw_mrcca.diff_kalman_coati(g_in, h=0.60).reshape(-1))
                                elif topo == "1hMR":
                                    dZ_list.append(b_grad_to_raw_dz(g_in, Y_space))
                                elif topo in ("1hZ", "1hZScr", "1hZUL63", "1hZUL63Pre", "1hZKRR"):
                                    dZ_list.append(g_in.float().reshape(-1))
                                elif topo == "hybMR":
                                    d_a, d_b, gb = h2_meta["d_a"], h2_meta["d_b"], float(h2_meta["gamma_b"])
                                    g_a_f = g_in[:d_a] / math.sqrt(float(d_a))
                                    g_b_dir = g_in[d_a:] * (gb / math.sqrt(float(d_b)))
                                    k_sub = int(g_a_f.numel())
                                    signs = (X_sp_256.V[:, :k_sub].double() * X_sp_ml3.V[:, :k_sub].double()).sum(dim=0).sign()
                                    W_sub = mr_ml3.linear_map_in_space("mean")[:k_sub, :].double()
                                    g_b_fold = ((g_a_f.double().reshape(1, -1) * signs[None, :]) @ W_sub).reshape(-1)
                                    dZ_list.append(b_grad_to_raw_dz(g_b_fold + g_b_dir.double(), Y_space))
                            dZ_use = torch.stack(dZ_list, dim=0)
                        if args.simple_decode:
                            Z_props = Z_anc_u + (0.45 * z_step_scale) * F.normalize(dZ_use, dim=1)
                        else:
                            Z_props = make_interleaved_local_proposals(Z_anc_u, dZ_use, z_step_scale, step_mults=step_mults)
                    else:
                        # Multi-step curved ascent directly through Boltz-2's frozen nonlinear readout heads!
                        ckpt_req = (24,) if topo in ("bpL21", "bpL21L", "bpL21M", "bpML3", "bpML3L", "bpML3M") else (8, 16, 24)
                        if ascent == "msDM" and topo in ("raw2h", "raw2hZ"):
                            # Clean Algorithm A: Fixed full-rank Dual-Mirror ascent returning exact dual cotangent theta = C_XX^+ dX
                            th_opt, ms_diag = engine.multistep_dual_mirror_ascent(
                                h2_meta["X_fit_centered"], anc_smis_u, h2_map, obj_name=args.objective, c_aff=c_aff,
                                n_steps=24, r_m=2.5, ckpt_steps=ckpt_req, sat_gate=0.92,
                            )
                            extra_rd.update(ms_diag)
                            n_rep = max(1, th_opt.shape[0] // X_anc.shape[0])
                            Z_anc_r = Z_anc_u.repeat(n_rep, 1)
                            if topo == "raw2hZ":
                                dZ_use = (th_opt.double() @ W_z2u_raw.double().T).float()
                            else:
                                dB = th_opt.double() @ W_b2u_raw.double().T
                                V_s = Y_space.V.double() * Y_space.var.double().sqrt()[None, :]
                                dZ_use = ((dB @ V_s.T) * float(Y_space.size[0])).float()
                            Z_props = make_interleaved_local_proposals(Z_anc_r, dZ_use, z_step_scale, step_mults=step_mults, n_ckpts=n_rep)
                        elif ascent == "msBS" and topo in ("raw2h", "raw2hZ"):
                            # Clean Algorithm B: Intrinsic latent-space ascent via composed 2-hop map W_comp!
                            if topo == "raw2hZ":
                                W_comp = (W_z2u_raw.double() @ h2_map.W_x2g.double()).float()
                                z_rms_ref = float((Z_50k_ok - Z_50k_ok.mean(0, keepdim=True)).pow(2).sum(1).mean().sqrt().item())
                                Z_opt, ms_diag = engine.multistep_readout_ascent(
                                    Z_anc_u, anc_smis_u, h2_map, obj_name=args.objective, c_aff=c_aff,
                                    n_steps=24, lr=0.03, max_radius=float(args.ms_radius), ckpt_steps=ckpt_req,
                                    x_ref_rms=z_rms_ref, whitened_space=False, sat_gate=0.92, W_override=W_comp,
                                )
                                extra_rd.update(ms_diag)
                                n_rep = max(1, Z_opt.shape[0] // Z_anc_u.shape[0])
                                Z_anc_r = Z_anc_u.repeat(n_rep, 1)
                                dZ_use = (Z_opt.float() - Z_anc_r.float())
                            else:
                                W_comp = (W_b2u_raw.double() @ h2_map.W_x2g.double()).float()
                                B_anc_u = Y_space.transform([Z_anc_u], apply_fresh=False)
                                B_opt, ms_diag = engine.multistep_readout_ascent(
                                    B_anc_u, anc_smis_u, h2_map, obj_name=args.objective, c_aff=c_aff,
                                    n_steps=24, lr=0.03, max_radius=float(args.ms_radius), ckpt_steps=ckpt_req,
                                    whitened_space=True, sat_gate=0.92, r_cap_override=2.5, W_override=W_comp,
                                )
                                extra_rd.update(ms_diag)
                                n_rep = max(1, B_opt.shape[0] // B_anc_u.shape[0])
                                Z_anc_r = Z_anc_u.repeat(n_rep, 1)
                                dZ_use = (Y_space.unmap_single_view(B_opt) - Y_space.unmap_single_view(B_anc_u.repeat(n_rep, 1))).float()
                            Z_props = make_interleaved_local_proposals(Z_anc_r, dZ_use, z_step_scale, step_mults=step_mults, n_ckpts=n_rep)
                        else:
                            is_whitened_x = (topo in ("2hRev", "2hMR", "1hMR", "raw2hM") or (topo in BP_TOPOS and hop2_kind not in ("RawDual", "Links102", "NNLin", "NNMLP")))
                            X_opt, ms_diag = engine.multistep_readout_ascent(
                                X_anc, anc_smis_u, h2_map, obj_name=args.objective, c_aff=c_aff,
                                n_steps=24, lr=0.03, max_radius=float(args.ms_radius), ckpt_steps=ckpt_req,
                                x_ref_rms=h2_meta.get("x_std_rms"),
                                whitened_space=is_whitened_x,
                                sat_gate=(0.92 if ascent in ("msSat", "msMN", "msMP", "msZS") else None),
                                r_cap_override=(2.5 if (ascent in ("msSat", "msMN", "msMP") and is_whitened_x) else None),
                                mahal_proj_v=(h2_meta.get("V_mahal") if (ascent in ("msMN", "msMP") and not is_whitened_x) else None),
                                mahal_r_cap=3.0,
                                slerp_shell=(ascent == "msZS"),
                            )
                            extra_rd.update(ms_diag)
                            n_rep = max(1, X_opt.shape[0] // X_anc.shape[0])
                            X_anc_r = X_anc.repeat(n_rep, 1)
                            Z_anc_r = Z_anc_u.repeat(n_rep, 1)
                            if topo in BP_TOPOS:
                                dA63 = X_opt.double() - X_anc_r.double()
                                dZ_use, diag_bp = bp_pullback_from_g63(dA63, anc_smis_u, topo=topo, raw_mode=(hop2_kind in ("RawDual", "Links102", "NNLin", "NNMLP")))
                                extra_rd.update(diag_bp)
                            elif topo == "2hMR":
                                dZ_use = lift_a256_delta_to_mrcca_dz(X_opt, X_anc_r)
                            elif topo == "2hRev":
                                dA_u = X_opt.double() - X_anc_r.double()
                                dB = dA_u @ rev_ml3_256.W.double().T
                                V_s = Y_space.V.double() * Y_space.var.double().sqrt()[None, :]
                                dZ_use = ((dB @ V_s.T) * float(Y_space.size[0])).float()
                            elif topo == "raw2h":
                                dU = X_opt.double() - X_anc_r.double()
                                dB = dU @ W_b2u_raw.double().T
                                V_s = Y_space.V.double() * Y_space.var.double().sqrt()[None, :]
                                dZ_use = ((dB @ V_s.T) * float(Y_space.size[0])).float()
                            elif topo == "raw2hZ":
                                dU = X_opt.double() - X_anc_r.double()
                                dZ_use = (dU @ W_z2u_raw.double().T).float()
                            elif topo == "raw2hL":
                                dU = X_opt.double() - X_anc_r.double()
                                dZ_rows = []
                                for ri in range(dU.shape[0]):
                                    parts_v, off = [], 0
                                    for dim_k, sc_k in zip(raw_u_view_dims, raw_u_scales):
                                        parts_v.append(dU[ri, off : off + dim_k] / float(sc_k))
                                        off += dim_k
                                    dZ_rows.append(hop1_ml3_links102.pullback_raw_cotangent(torch.cat(parts_v, dim=0)))
                                dZ_use = torch.stack(dZ_rows, dim=0)
                            elif topo == "raw2hM":
                                assert hop1_raw_mrcca is not None
                                dA = (X_opt.double() - X_anc_r.double()).float()
                                dZ_use = hop1_raw_mrcca.diff_kalman_coati(dA, h=0.60)
                            elif topo == "1hMR":
                                dZ_use = (Y_space.unmap_single_view(X_opt) - Y_space.unmap_single_view(X_anc_r)).float()
                            elif topo in ("1hZ", "1hZScr", "1hZUL63", "1hZUL63Pre", "1hZKRR"):
                                dZ_use = (X_opt.float() - X_anc_r.float())
                            elif topo == "hybMR":
                                d_a, d_b, gb = h2_meta["d_a"], h2_meta["d_b"], float(h2_meta["gamma_b"])
                                A_opt_s = X_opt[:, :d_a] * math.sqrt(float(d_a))
                                A_anc_s = X_anc_r[:, :d_a] * math.sqrt(float(d_a))
                                B_opt_s = X_opt[:, d_a:] * (math.sqrt(float(d_b)) / gb)
                                B_anc_s = X_anc_r[:, d_a:] * (math.sqrt(float(d_b)) / gb)
                                dZ_fold = lift_a256_delta_to_mrcca_dz(A_opt_s, A_anc_s)
                                dZ_chem = (Y_space.unmap_single_view(B_opt_s) - Y_space.unmap_single_view(B_anc_s)).float()
                                dZ_use = (dZ_fold / dZ_fold.norm(dim=1).mean().clamp_min(1e-6)) + 0.50 * (dZ_chem / dZ_chem.norm(dim=1).mean().clamp_min(1e-6))
                            Z_props = make_interleaved_local_proposals(Z_anc_r, dZ_use, z_step_scale, step_mults=step_mults, n_ckpts=n_rep)

                if args.propose_mode in ("direct", "chain"):
                    # Direct / 1-molecule chain decoding: ZERO 40-candidate noise pool, ZERO 40->10 surrogate screening!
                    k_dir = int(Z_anc_u.shape[0])
                    dZ_dir = dZ_use[-k_dir:] if dZ_use.shape[0] >= k_dir else dZ_use
                    chosen, dir_diag = decode_direct_gradient_molecules(
                        Z_anc_u, dZ_dir, z_step_scale, excl_arm, enc, tok, pcat, bcat, mfg,
                        cov_noise_L, n_lo, n_hi, shared_decode_seed,
                        per_round=(1 if args.propose_mode == "chain" else args.per_round),
                        decode_fn=gen_decode,
                    )
                    extra_rd.update(dir_diag)
                    if not chosen:
                        if args.propose_mode == "chain":
                            chain_fails = 5
                        continue
                else:
                    n_scr = int(args.n_cands_screen)
                    if args.simple_decode:
                        cands_raw = decode_candidates_simple(Z_props, excl_arm, enc, tok, pcat, bcat, mfg, cov_noise_L, n_lo, n_hi, shared_decode_seed, n_cands_screen=n_scr, decode_fn=gen_decode)
                    else:
                        cands_raw = decode_candidates_coati(Z_props, excl_arm, enc, tok, pcat, bcat, mfg, cov_noise_L, n_lo, n_hi, shared_decode_seed, n_cands_screen=n_scr, decode_fn=gen_decode)
                    extra_rd["n_cands_dec"] = len(cands_raw)
                    if topo in UL63_SCR_TOPOS:
                        engine.extract_trunks_batch([c["smiles"] for c in cands_raw], layers=[63])
                        cands = [c for c in cands_raw if c["smiles"] in engine.trunk_cache and 63 in engine.trunk_cache[c["smiles"]]["layers"]]
                    elif topo not in TRUNK_FREE_TOPOS:
                        engine.extract_trunks_batch([c["smiles"] for c in cands_raw], layers=[21, 42, 63])
                        cands = [c for c in cands_raw if c["smiles"] in engine.trunk_cache]
                    else:
                        cands = cands_raw
                    if not cands:
                        continue
                    if n_scr <= int(args.per_round):
                        # Pure unscreened pool (ZERO surrogate ranking, full novel batch!)
                        chosen = [c["smiles"] for c in cands[: int(args.per_round)]]
                    elif topo in UL63_SCR_TOPOS:
                        acq, scr_rho, scr_n = screen_candidates_ul63(cands, folded, online=(topo != "1hZUL63Pre"))
                        extra_rd["scr_oof_rho"] = scr_rho
                        extra_rd["scr_n_fit"] = scr_n
                        chosen = pick_diverse_top(cands, acq, mfg, per_round=args.per_round)
                    elif topo == "1hZKRR":
                        ok_c, Z_c = x_features_for_smis([c["smiles"] for c in cands], topo="1hZKRR", hop2_kind=hop2_kind)
                        c_ok = [cands[i] for i in ok_c]
                        if not c_ok:
                            continue
                        acq, scr_rho, scr_n = screen_candidates_krr_zfp(c_ok, Z_c, folded)
                        extra_rd["scr_oof_rho"] = scr_rho
                        extra_rd["scr_n_fit"] = scr_n
                        chosen = pick_diverse_top(c_ok, acq, mfg, per_round=args.per_round)
                    else:
                        if topo == "1hZScr":
                            # Deconfounded ablation: 1-hop raw Z pullback + Pairformer trunk screening!
                            scr_map, scr_rho, _ = build_hop2_for_round(folded, topo="raw2hZ", hop2_kind=hop2_kind, pre_only=pre_only)
                            extra_rd["scr_oof_rho"] = scr_rho
                            ok_c, X_c = x_features_for_smis([c["smiles"] for c in cands], topo="raw2hZ", hop2_kind=hop2_kind)
                            c_ok = [cands[i] for i in ok_c]
                            h2_screen_map = scr_map
                        else:
                            ok_c, X_c = x_features_for_smis([c["smiles"] for c in cands], topo=topo, hop2_kind=hop2_kind)
                            c_ok = [cands[i] for i in ok_c]
                            h2_screen_map = h2_map
                        with torch.no_grad():
                            zc_pl_c, zc_lp_c, sc_lig_c, g1_c, g2_c = h2_screen_map.predict_blocks(X_c)
                            L_hat_c, _ = engine.eval_frozen_readout_heads(
                                zc_pl_c, zc_lp_c, sc_lig_c, g1_c, g2_c,
                                mw=[float(c["mw"]) for c in c_ok],
                                n_lig_tokens=[int(c["ha"]) for c in c_ok],
                                obj_name=args.objective,
                                c_aff=c_aff,
                            )
                        acq = L_hat_c.detach().cpu().numpy() + medchem_bonus_np(c_ok, args.objective)
                        chosen = pick_diverse_top(c_ok, acq, mfg, per_round=args.per_round)
            if cfg["kind"] in ("gp_full", "gp_pre"):
                chosen = pick_diverse_top(c_ok, acq, mfg, per_round=args.per_round)
            new_rows = engine.fold_and_capture_batch(chosen, seed=17 + 100 * args.seed + rd, obj_name=args.objective, c_aff=c_aff)
            arm_trk_layers = [] if (cfg["kind"] == "m2" and cfg["topo"] in TRUNK_FREE_TOPOS) else ([63] if (cfg["kind"] == "m2" and cfg["topo"] in UL63_SCR_TOPOS) else [21, 42, 63])
            if arm_trk_layers:
                engine.extract_trunks_batch([r["smiles"] for r in new_rows if r.get("ok")], layers=arm_trk_layers)
            rd_ok = []
            for r in new_rows:
                excl_arm.add(r["smiles"])
                if r.get("ok") and ((not arm_trk_layers) or (r["smiles"] in engine.trunk_cache)):
                    rc = dict(r, round=rd)
                    folded.append(rc)
                    rd_ok.append(rc)
            if args.propose_mode == "chain" and cfg["kind"] == "m2" and chain_cur_idx is not None:
                if rd_ok and float(rd_ok[0]["J"]) > float(folded[chain_cur_idx]["J"]):
                    chain_cur_idx = len(folded) - 1
                    chain_fails = 0
                    chain_accepts += 1
                    chain_streak += 1
                else:
                    chain_fails += 1
                extra_rd["ch_acc"] = chain_accepts
                extra_rd["ch_rst"] = chain_restarts
                extra_rd["ch_str"] = chain_streak
                extra_rd["ch_curJ"] = round(float(folded[chain_cur_idx]["J"]), 3)
            top5_now = select_top5_panel(folded, mfg)
            rlog = {
                "round": rd, "n_ok": len(rd_ok),
                "rd_mean_J": round(float(np.mean([r["J"] for r in rd_ok])), 3) if rd_ok else -9.0,
                "rd_mean_pkt_ipsae": round(float(np.mean([r["pkt_ipsae"] for r in rd_ok])), 4) if rd_ok else 0.0,
                "rd_mean_affp": round(float(np.mean([r["aff_prob"] for r in rd_ok])), 4) if rd_ok else 0.0,
                "rd_mean_affv": round(float(np.mean([r["aff_val"] for r in rd_ok])), 4) if rd_ok else 0.0,
                "rd_3d_pass": round(float(np.mean([float(r["g3"]) for r in rd_ok])), 3) if rd_ok else 0.0,
                "cum_top5_J": round(float(np.mean([r["J"] for r in top5_now])), 3),
                "cum_top5_J_bal": round(float(np.mean([r["J_bal"] for r in top5_now])), 3),
                "cum_top5_pkt_ipsae": round(float(np.mean([r["pkt_ipsae"] for r in top5_now])), 4),
                "cum_top5_affp": round(float(np.mean([r["aff_prob"] for r in top5_now])), 4),
                "cum_top5_affv": round(float(np.mean([r["aff_val"] for r in top5_now])), 4),
                "cum_top5_qed": round(float(np.mean([r["qed"] for r in top5_now])), 3),
                "cum_top5_sa": round(float(np.mean([r["sa"] for r in top5_now])), 2),
                "elapsed_s": round(time.time() - t_rd, 1),
                **extra_rd,
            }
            round_logs.append(rlog)
            if (args.rounds * max(1, args.per_round)) >= 140 and rd == mid_rd:
                panel_out[f"{arm_name}_atR8"] = [dict(r) for r in top5_now]
                rows_mid = []
                for k_m, v_m in panel_out.items():
                    for rank_i, r_m in enumerate(v_m, 1):
                        row_p = dict(r_m)
                        row_p["target"] = args.target
                        row_p["arm"] = k_m
                        row_p["role"] = k_m
                        row_p["name"] = f"{args.target}_{k_m}_top{rank_i}"
                        rows_mid.append(row_p)
                (out_dir / f"m2lab_panel_{args.tag}.json").write_text(json.dumps(rows_mid, indent=2))
            if args.rounds <= 30 or rd == 1 or rd == args.rounds or rd % 10 == 0 or (args.propose_mode == "chain" and chain_fails == 0 and rd_ok):
                print(
                    f"  [{arm_name} R{rd}] rd_ip={rlog['rd_mean_pkt_ipsae']:.3f} rd_ap={rlog['rd_mean_affp']:.3f} "
                    f"rd_av={rlog['rd_mean_affv']:.2f} 3D={rlog['rd_3d_pass']:.0%} | "
                    f"Top5 ip={rlog['cum_top5_pkt_ipsae']:.3f} ap={rlog['cum_top5_affp']:.3f} av={rlog['cum_top5_affv']:.2f} "
                    f"J={rlog['cum_top5_J']:.3f} (bal={rlog['cum_top5_J_bal']:.3f}) ({rlog['elapsed_s']}s) {extra_rd}",
                    flush=True,
                )

        top5_final = select_top5_panel(folded, mfg)
        panel_out[arm_name] = top5_final
        arm_summaries[arm_name] = {
            "cfg": cfg,
            "round_logs": round_logs,
            "top5": top5_final,
            "elapsed_s": round(time.time() - t_arm, 1),
        }

        rows_p = []
        for k, v in panel_out.items():
            for rank_i, r in enumerate(v, 1):
                row_p = dict(r)
                row_p["target"] = args.target
                row_p["arm"] = k
                row_p["role"] = k
                row_p["name"] = f"{args.target}_{k}_top{rank_i}"
                rows_p.append(row_p)
        (out_dir / f"m2lab_panel_{args.tag}.json").write_text(json.dumps(rows_p, indent=2))
        (out_dir / f"m2lab_summary_{args.tag}.json").write_text(json.dumps({
            "target": args.target, "trunk_mode": trunk_mode, "objective": args.objective,
            "seed": args.seed, "rounds": args.rounds, "per_round": args.per_round,
            "n_pre_anchors": len(pre_scores) if pre_scores is not None else 0,
            "hop2_cap": k_256,
            "pre_chunk_ids": pre_chunk_ids,
            "post_anchors_dir": args.post_anchors_dir,
            "arms": arm_summaries, "total_elapsed_s": round(time.time() - t_start, 1),
        }, indent=2))

    print(f"\n=== ALL {len(args.arms)} ARMS FINISHED IN {(time.time()-t_start)/60.0:.1f} min ===", flush=True)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""StitchV3: Principled Closed-Form Generative Stitching adapted from stitch_general (stitch14.py / decoder.md / hour11.py).

Core design invariants:
  1. ZERO per-sample F.normalize inside bridge inputs or outputs.
  2. Multi-view GenerativeSpace with per-view RMS scaling (handles single-model, dual-model Boltz-2+Protenix,
     and multi-layer Pairformer stacks cleanly with one unified interface), reading 0 (raw) vs reading 1
     (per-feature equal-variance _even), and exact 5-fold out-of-sample variance rescaling (_fresh) for n < 10*k.
  3. Exact 50k unpaired COATI target space (Y_space) with population covariance I_256, making target canonical
     directions Q strictly orthonormal (Q^T Q = I_m) so generative decoding, gain curves, and Kalman updates
     are exact with provably bounded operator norms ||W||_2 even at N = 10,000+.
  4. Bridge-level conditioning:
       - KneeCCA (smooth variance-damped whitening _knee + 5-fold OOF ridge + 5-fold OOF monotone-pooled r_k)
         with generative gain modes:
           * KneeCCA_Mean  : g(r) = r                   (MMSE conditional mean)
           * KneeCCA_Gain2 : g(r) = r * (2 - r^2)       (decoder_check.md §5 optimal un-shrunk gain; 0 at r=0!)
           * KneeCCA_BW    : KneeCCA_Mean + 50k OOF Bures-Wasserstein spread matching
       - KneeRidge_BW      : smooth knee-damped Ridge + 50k OOF BW (clean drop-in upgrade to CovMatch_BW_wsrc)
  5. Upgraded generative decoders (decoder.md / decoder_check.md):
       - BankKalman_Top16 / BankKalman_Match : s0 + T(x) - E[T(a0) | s0] anchored on 50k real unpaired COATI
         states (zero extra folding!), keeping real COATI chemistry in unpredictable directions while following
         pocket optimization exactly along high-r_k directions.
       - MultiAnc_K16 / MultiAnc_W32         : local residual correction averaged over K=16 nearest or K=32
         rebuilding-weighted paired anchors (step alpha = 1.0 or 1.25).
  6. Multi-protein cross-pocket transfer (METHOD.md §3 & hour11.py):
       - AddedPriorFusion : K_fused = K_target + b * K_prior on shared s_lig with 5-fold OOF strength
         re-estimation (pseudo-count WORD=20) + optional full-pocket residual Delta_T(U_full).
       - SeenByOtherProteins : hour11.py helper-protein COATI view weighting target space by what other
         proteins' full pockets resolve.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np
import torch
import torch.nn.functional as F

DTYPE64 = torch.float64
FOLDS = 5
INF = math.inf
KNEE_GRID = (0.0, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0, INF)
RIDGE_GRID = (0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0)
TEMP_GRID = (0.02, 0.03, 0.05, 0.07, 0.1, 0.15, 0.2, 0.3, 0.5, 0.7, 1.0, 1.4)
ADDED_B_GRID = (0.0, 0.03, 0.1, 0.2, 0.35, 0.5, 0.7, 1.0, 1.4, 2.0, 3.0, 5.0, 10.0, 30.0, 100.0)
WORD_PRIOR = 20.0


# ---------------------------------------------------------------------------
# Core Linear Algebra & Statistics Helpers (exact stitch14.py semantics)
# ---------------------------------------------------------------------------

def _as_views(views) -> list[torch.Tensor]:
    vs = views if isinstance(views, (list, tuple)) else [views]
    out = []
    for v in vs:
        t = v.float() if torch.is_tensor(v) else torch.as_tensor(np.asarray(v), dtype=torch.float32)
        if t.ndim == 1:
            t = t[:, None]
        out.append(t)
    return out


def _exact_svd(C: torch.Tensor):
    """Exact thin SVD of C [a, b] via smaller Gram matrix in float64, dropping numerical null space."""
    if C.shape[0] > C.shape[1]:
        U, s, V = _exact_svd(C.T)
        return V, s, U
    G = C @ C.T
    G = 0.5 * (G + G.T)
    e, U = torch.linalg.eigh(G)
    s = e.flip(0).clamp_min(0.0).sqrt()
    k = max(1, int((s > 1e-6 * s[0].clamp_min(1e-30)).sum().item()))
    s = s[:k]
    U = U.flip(1)[:, :k]
    V = (C.T @ U) / s.clamp_min(1e-30)[None, :]
    return U, s, V


def _knee(var: torch.Tensor, t: float, n: int) -> torch.Tensor:
    """Smooth variance-damped whitening factor k_i (stitch14.py exact formula, normalized to RMS 1)."""
    if t == 0.0:
        return torch.ones_like(var)
    f = var if math.isinf(t) else var / (var + t * var.sum() / float(n))
    return (f / f.mean().clamp_min(1e-30)).sqrt()


def _pool_decreasing(v: torch.Tensor) -> torch.Tensor:
    """Pool-adjacent-violators monotone non-increasing projection (stitch14.py _pool)."""
    st = []
    for a in v.tolist():
        st.append([a, 1])
        while len(st) > 1 and st[-2][0] < st[-1][0]:
            (a2, k2), (a1, k1) = st.pop(), st.pop()
            st.append([(a1 * k1 + a2 * k2) / (k1 + k2), k1 + k2])
    return torch.tensor([a for a, k in st for _ in range(k)], dtype=v.dtype, device=v.device)


def _contrastive_prob_and_loss(S: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Symmetric InfoNCE loss and partner probability along diagonal of score matrix S [m, m]."""
    if float(S.detach().abs().max().item()) > 1e4:
        S = S.double()
    d = S.diagonal()
    r = torch.logsumexp(S, dim=1)
    c = torch.logsumexp(S, dim=0)
    loss = 0.5 * (r + c) - d
    prob = 0.5 * ((d - r).exp() + (d - c).exp())
    return loss, prob


def _softmax_with_min_keff(S: torch.Tensor, v_use: float, min_keff: float = 0.0) -> torch.Tensor:
    """Row-wise softmax(v_use * S) with optional per-query effective-count floor min_keff (prevents nearest-1 collapse on extrapolated GP targets)."""
    w = torch.softmax(float(v_use) * S, dim=1)
    if min_keff <= 1.0:
        return w
    keff = 1.0 / (w * w).sum(dim=1).clamp_min(1e-12)
    need = keff < float(min_keff)
    if not bool(need.any().item()):
        return w
    out = w.clone()
    idxs = torch.nonzero(need).squeeze(1)
    for i in idxs.tolist():
        row = S[i]
        lo, hi = 0.0, float(v_use)
        for _ in range(14):
            mid = 0.5 * (lo + hi)
            wm = torch.softmax(mid * row, dim=0)
            km = float(1.0 / (wm * wm).sum().clamp_min(1e-12).item())
            if km < float(min_keff):
                hi = mid
            else:
                lo = mid
        out[i] = torch.softmax(lo * row, dim=0)
    return out


def _better_se(new_each: torch.Tensor, old_each: torch.Tensor, z: float = 1.0) -> bool:
    """Paired standard-error improvement test (lower `each` is better, e.g. -prob)."""
    diff = old_each - new_each
    se = max(float(diff.std().item()) / max(math.sqrt(len(diff)), 1.0), 1e-12)
    return float(diff.mean().item()) / se > z


def _bw_transport_matrix(C_src: torch.Tensor, C_tgt: torch.Tensor, reg_src: float, reg_tgt: float = 1e-4) -> torch.Tensor:
    """Bures-Wasserstein optimal transport map T_BW: C_src -> C_tgt (symmetric PSD)."""
    d = C_src.shape[0]
    eye = torch.eye(d, dtype=DTYPE64, device=C_src.device)
    Cs = 0.5 * (C_src + C_src.T)
    Ct = 0.5 * (C_tgt + C_tgt.T)
    Cs = (1.0 - reg_src) * Cs + reg_src * (Cs.trace() / float(d)) * eye
    Ct = (1.0 - reg_tgt) * Ct + reg_tgt * (Ct.trace() / float(d)) * eye
    es, Vs = torch.linalg.eigh(Cs)
    es = es.clamp_min(1e-9)
    Cs_h = (Vs * es.sqrt()[None, :]) @ Vs.T
    Cs_mh = (Vs * es.rsqrt()[None, :]) @ Vs.T
    M = 0.5 * (Cs_h @ Ct @ Cs_h + (Cs_h @ Ct @ Cs_h).T)
    em, Vm = torch.linalg.eigh(M)
    em = em.clamp_min(1e-9)
    M_h = (Vm * em.sqrt()[None, :]) @ Vm.T
    T_bw = Cs_mh @ M_h @ Cs_mh
    return 0.5 * (T_bw + T_bw.T)


def participation_ratio(Z: torch.Tensor) -> float:
    Zd = Z.double()
    Zc = Zd - Zd.mean(0, keepdim=True)
    if Zc.shape[0] < 2:
        return 0.0
    C = (Zc.T @ Zc) / (Zc.shape[0] - 1) if Zc.shape[0] >= Zc.shape[1] else (Zc @ Zc.T) / (Zc.shape[0] - 1)
    ev = torch.linalg.eigvalsh(0.5 * (C + C.T)).clamp_min(0.0)
    denom = float((ev * ev).sum().item())
    return float((ev.sum().item() ** 2) / denom) if denom > 1e-20 else 0.0


def extract_trunk_views(
    trunks: dict,
    pos: Sequence[int],
    include_c_mean: bool = True,
    extra_trunks: Optional[Sequence[dict]] = None,
) -> list[torch.Tensor]:
    """Build multi-view list [z_pl, s_pkt, s_lig, (c_mean), ...] for GenerativeSpace (separate RMS per view!)."""
    views = [
        trunks["z_pl"][pos].float(),
        trunks["s_pkt"][pos].float(),
        trunks["s_lig"][pos].float(),
    ]
    if include_c_mean and "c_mean" in trunks:
        cm = trunks["c_mean"][pos].float().reshape(-1, 1)
        if float((cm - cm.mean()).pow(2).mean().item()) > 1e-12:
            views.append(cm)
    if extra_trunks:
        for tr2 in extra_trunks:
            views.append(tr2["z_pl"][pos].float())
            views.append(tr2["s_pkt"][pos].float())
            views.append(tr2["s_lig"][pos].float())
            if include_c_mean and "c_mean" in tr2:
                cm2 = tr2["c_mean"][pos].float().reshape(-1, 1)
                if float((cm2 - cm2.mean()).pow(2).mean().item()) > 1e-12:
                    views.append(cm2)
    return views


def extract_single_dict_views(
    d: dict,
    include_c_mean: bool = True,
    extra_dicts: Optional[Sequence[dict]] = None,
) -> list[torch.Tensor]:
    """Convert single-molecule trunk dict(s) into matching view list [1, d_v]."""
    views = [
        torch.as_tensor(d["z_pl"], dtype=torch.float32).reshape(1, -1),
        torch.as_tensor(d["s_pkt"], dtype=torch.float32).reshape(1, -1),
        torch.as_tensor(d["s_lig"], dtype=torch.float32).reshape(1, -1),
    ]
    if include_c_mean and "c_mean" in d:
        views.append(torch.tensor([[float(d["c_mean"])]], dtype=torch.float32))
    if extra_dicts:
        for d2 in extra_dicts:
            views.append(torch.as_tensor(d2["z_pl"], dtype=torch.float32).reshape(1, -1))
            views.append(torch.as_tensor(d2["s_pkt"], dtype=torch.float32).reshape(1, -1))
            views.append(torch.as_tensor(d2["s_lig"], dtype=torch.float32).reshape(1, -1))
            if include_c_mean and "c_mean" in d2:
                views.append(torch.tensor([[float(d2["c_mean"])]], dtype=torch.float32))
    return views


# ---------------------------------------------------------------------------
# 1. GenerativeSpace (stitch14.py Space + exact inverse unmap for target COATI)
# ---------------------------------------------------------------------------

class GenerativeSpace:
    """Principal-axis unit-variance coordinate system for one or more views (NO per-sample F.normalize).

    Supports:
      - Separate per-view RMS scaling (view_weights optional, default equal per-view total RMS or per-coord RMS).
      - Reading 0 (raw model geometry) and Reading 1 (per-feature equal-variance `_even` rotation).
      - Exact 5-fold out-of-sample variance rescaling (`_fresh`) when unique rows < 10 * k.
      - Exact inverse `unmap` when built on a single target view (e.g. 50,000 unpaired 256-d COATI molecules).
    """

    @torch.no_grad()
    def __init__(
        self,
        items,
        cap: int = 2048,
        least: float = 1e-6,
        var_keep: Optional[float] = None,
        view_scale_mode: str = "per_block",
        compute_fresh: bool = True,
        compute_even: bool = True,
        device: Optional[torch.device] = None,
    ):
        """
        Args:
          view_scale_mode:
            - 'per_coord' : stitch14.py default: divide view v by sqrt(mean((v - mu)^2)) (equal per-coordinate RMS).
            - 'per_block' : divide view v by sqrt(mean(sum_j (v_ij - mu_j)^2)) (equal total variance per view block,
                            matching PocketFeatureTransform so 768-d s_lig is not drowned by 16,000-d z_pl!).
        """
        views = _as_views(items)
        dev = device or views[0].device
        n = len(views[0])
        self.device = dev
        self.view_dims = [int(v.shape[1]) for v in views]
        self.view_scale_mode = view_scale_mode
        self.n_fit = n

        sizes = []
        for v in views:
            vd = v.to(dev, DTYPE64)
            vc = vd - vd.mean(0, keepdim=True)
            if view_scale_mode == "per_coord":
                sc = float(vc.pow(2).mean().sqrt().item())
            elif view_scale_mode == "per_block":
                # Keep 1-d scalar blocks (e.g. c_mean) gently down-weighted (* 4 -> 0.25x norm) matching v2_wide_bridges
                sc = float(vc.pow(2).sum(1).mean().sqrt().item())
                if v.shape[1] == 1:
                    sc = sc * 4.0
            else:
                raise ValueError(f"Unknown view_scale_mode: {view_scale_mode}")
            sizes.append(max(sc, 1e-6))
        self.size = sizes

        # Build concatenated scaled matrix in float64 chunks
        d_tot = sum(self.view_dims)
        mean_acc = torch.zeros(d_tot, dtype=DTYPE64, device=dev)
        for i0 in range(0, n, 8192):
            mean_acc += self._rows(views, i0, dev).double().sum(0)
        self.mean = (mean_acc / float(n)).float()  # [d_tot]

        if n > d_tot:
            C = torch.zeros((d_tot, d_tot), dtype=DTYPE64, device=dev)
            for i0 in range(0, n, 8192):
                zc = self._rows(views, i0, dev).double() - self.mean.double()
                C += zc.T @ zc
            C /= float(max(n - 1, 1))
            C = 0.5 * (C + C.T)
            loud = C.diagonal().clone().clamp_min(1e-24)
            e, V = torch.linalg.eigh(C)
            e, V = e.flip(0), V.flip(1)
            k = min(cap, max(1, int((e > least * e[0].clamp_min(1e-30)).sum().item())))
            if var_keep is not None and 0.0 < float(var_keep) < 1.0:
                e_pos = e.clamp_min(0.0)
                cum = e_pos.cumsum(0) / e_pos.sum().clamp_min(1e-30)
                k_v = min(len(e), int((cum < float(var_keep)).sum().item()) + 1)
                k = min(k, max(1, k_v))
            V = V[:, :k]
            e = e[:k].clamp_min(1e-18)
        else:
            Z_all = torch.cat([self._rows(views, i0, dev).double() - self.mean.double() for i0 in range(0, n, 8192)], dim=0)
            loud = (Z_all.pow(2).sum(0) / float(max(n - 1, 1))).clamp_min(1e-24)
            G = (Z_all @ Z_all.T) / float(max(n - 1, 1))
            G = 0.5 * (G + G.T)
            e, U = torch.linalg.eigh(G)
            e, U = e.flip(0), U.flip(1)
            k = min(cap, max(1, int((e > least * e[0].clamp_min(1e-30)).sum().item())))
            if var_keep is not None and 0.0 < float(var_keep) < 1.0:
                e_pos = e.clamp_min(0.0)
                cum = e_pos.cumsum(0) / e_pos.sum().clamp_min(1e-30)
                k_v = min(len(e), int((cum < float(var_keep)).sum().item()) + 1)
                k = min(k, max(1, k_v))
            e = e[:k].clamp_min(1e-18)
            U = U[:, :k]
            V = Z_all.T @ (U / (float(max(n - 1, 1)) * e).sqrt()[None, :])

        # Deterministic sign canonicalization
        signs = V.gather(0, V.abs().argmax(0)[None]).sign()
        signs[signs == 0] = 1.0
        V = V * signs

        self.var = e  # [k] float64
        self.V = V.float()  # [d_tot, k] orthonormal right eigenvectors (stored for exact unmap!)
        self.axes = (V / e.sqrt()[None, :]).float()  # [d_tot, k] -> training coords have cov I_k
        self.reads: list[tuple[torch.Tensor, Optional[torch.Tensor]]] = [(self.var, None)]
        if compute_even:
            self.reads.append(self._even(V, loud.sqrt()))

        # 5-fold out-of-sample variance ratio `_fresh` when n < 10 * k (stitch14.py exact formula!)
        self.new_var: Optional[torch.Tensor] = None
        if compute_fresh and n < 10 * k and n >= 20:
            Z_tr = self.transform(views, apply_fresh=False)
            self.new_var = self._fresh(Z_tr)

    def _even(self, V: torch.Tensor, sd: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Exact stitch14.py reading 1: rotation to equal-variance features (zero distance distortion)."""
        floor = max(1e-4 * float(sd.median().item()), 1e-12 * float(sd.max().item()))
        W = (V * self.var.sqrt()[None, :]) / sd.clamp_min(floor)[:, None]
        M = W.T @ W
        M = 0.5 * (M + M.T)
        e, R = torch.linalg.eigh(M)
        e = e.flip(0).clamp_min(1e-12 * float(e[-1].item()))
        R = R.flip(1)
        signs = R.gather(0, R.abs().argmax(0)[None]).sign()
        signs[signs == 0] = 1.0
        return e, R * signs

    def _fresh(self, Z_tr: torch.Tensor) -> torch.Tensor:
        """5-fold out-of-sample variance of unseen rows along training principal axes (stitch14.py exact formula!)."""
        n, k = Z_tr.shape
        dev = Z_tr.device
        root = self.var.sqrt().to(dev)
        fold = torch.from_numpy(np.random.default_rng(4).permutation(n) % FOLDS).to(dev)
        out = []
        for f in range(FOLDS):
            R = Z_tr[fold == f].double()
            nf = len(R)
            m = -R.sum(0) / float(n - nf)
            C = -(R.T @ R)
            C.diagonal().add_(float(n - 1))
            Cf = root[:, None] * (C / float(n - nf) - m[:, None] * m[None, :]) * root[None, :]
            Cf = 0.5 * (Cf + Cf.T)
            e, V = torch.linalg.eigh(Cf)
            e, V = e.flip(0), V.flip(1)
            kf_rank = max(1, int((e > 1e-9 * e[0].clamp_min(1e-30)).sum().item()))
            kf = min(k, n - nf - 1, kf_rank)
            ef = e[:kf].clamp_min(1e-12 * float(e[0].item()))
            proj = (R - m[None, :]) @ (root[:, None] * V[:, :kf] / ef.sqrt()[None, :])
            out.append(proj.pow(2).mean(0))
        km = min(len(o) for o in out)
        v = torch.stack([o[:km] for o in out]).mean(0).clamp_min(1e-4)
        if km < k:
            v = torch.cat([v, v[-1:].expand(k - km)])
        return v  # float64 [k]

    def _rows(self, views: list[torch.Tensor], i0: int, dev: torch.device) -> torch.Tensor:
        return torch.cat([v[i0 : i0 + 8192].to(dev, torch.float32) / s for v, s in zip(views, self.size)], dim=1)

    @torch.no_grad()
    def transform(self, items, apply_fresh: bool = True, fresh_floor: float = 0.05) -> torch.Tensor:
        """Map raw view(s) into unit-variance principal coordinates [N, k].

        Args:
          apply_fresh: divide unseen/test/GP rows by sqrt(new_var) (clamped at fresh_floor to stay safe).
                       Pass apply_fresh=False for the exact training rows that built this Space!
        """
        views = _as_views(items)
        dev = self.axes.device
        n = len(views[0])
        chunks = []
        for i0 in range(0, n, 8192):
            chunks.append((self._rows(views, i0, dev) - self.mean) @ self.axes)
        z = torch.cat(chunks, dim=0)
        if apply_fresh and self.new_var is not None:
            scale = self.new_var.clamp_min(fresh_floor).rsqrt().float().to(dev)
            z = z * scale[None, :]
        return z

    @torch.no_grad()
    def unmap_single_view(self, z_coords: torch.Tensor) -> torch.Tensor:
        """Exact inverse map from unit-variance Space coords [B, k] back to raw single-view space (e.g. COATI 256-d)."""
        assert len(self.size) == 1, "unmap_single_view is defined for single-view target spaces (e.g. COATI)"
        dev = z_coords.device
        V_s = (self.V.double() * self.var.sqrt()[None, :]).float().to(dev)  # [d, k]
        raw_scaled = z_coords.float() @ V_s.T + self.mean.to(dev)[None, :]
        return raw_scaled * float(self.size[0])

    def to(self, device: torch.device) -> "GenerativeSpace":
        self.device = device
        self.mean = self.mean.to(device)
        self.var = self.var.to(device)
        self.V = self.V.to(device)
        self.axes = self.axes.to(device)
        self.reads = [(v.to(device), None if R is None else R.to(device)) for v, R in self.reads]
        if self.new_var is not None:
            self.new_var = self.new_var.to(device)
        return self


# ---------------------------------------------------------------------------
# 2. KneeCCA (Smooth Variance-Damped Whitening + 5-Fold OOF Strengths + Exact Generative Map)
# ---------------------------------------------------------------------------

class KneeCCA:
    """Smooth knee-damped regularized CCA (stitch14.py Closed) adapted for exact generative COATI decoding.

    Because the target COATI Space (Y_space) is built from 50,000 unpaired drug-like molecules (256-d,
    n_unpaired = 195 * d_y), its population covariance is EXACTLY I_256. Setting y_exact_pop=True keeps
    target canonical vectors Q strictly orthonormal (Q^T Q = I_m), guaranteeing:
      - Exact MMSE map       : y_hat = (x @ P * r) @ Q^T
      - Exact Gain2 map      : y_hat = (x @ P * r*(2 - r^2)) @ Q^T  (decoder_check.md §5)
      - Exact Kalman update  : y_out = s0 + ((x @ P * r) - (s0 @ Q * r^2)) @ Q^T
      - Provably bounded operator norm ||W||_2 across N = 256 -> 10,000+!
    """

    @torch.no_grad()
    def __init__(
        self,
        x_space: GenerativeSpace,
        y_space: GenerativeSpace,
        A_tr: torch.Tensor,
        B_tr: torch.Tensor,
        y_exact_pop: bool = True,
        y_damping: str = "exact",  # 'exact' | 'pop_knee' (smooth knee on exact pop C_yy=I) | 'sample'
        allow_read_search: bool = True,
        cv_metric: str = "prob",  # 'prob' (stitch14.py) or 'mse'
        seed: int = 3,
        old_cov: Optional[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None,
        old_weight_grid: Sequence[float] = (0.03, 0.1, 0.3, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0),
    ):
        dev = A_tr.device
        self.x_space = x_space
        self.y_space = y_space
        if y_damping == "exact" and not y_exact_pop:
            y_damping = "sample"
        if y_damping not in ("exact", "pop_knee", "sample"):
            raise ValueError(f"Unknown y_damping: {y_damping}")
        self.y_damping = y_damping
        self.y_exact_pop = (y_damping == "exact")
        self.cv_metric = cv_metric

        A = A_tr.to(dev, DTYPE64)
        B = B_tr.to(dev, DTYPE64)
        n, kx = A.shape
        ky = B.shape[1]
        self.n = n
        self.kx = kx
        self.ky = ky

        fold = torch.from_numpy(np.random.default_rng(seed).permutation(n) % FOLDS).to(dev)
        self.fold = fold
        # Precompute per-fold moments cleanly
        sums = []
        for f in range(FOLDS):
            m = fold == f
            af, bf = A[m], B[m]
            nf = float(af.shape[0])
            sums.append((nf, af.sum(0), bf.sum(0), af.T @ af, bf.T @ bf, af.T @ bf))

        def _cov(fids):
            nt = sum(sums[f][0] for f in fids)
            sa = sum(sums[f][1] for f in fids) / nt
            sb = sum(sums[f][2] for f in fids) / nt
            aa = sum(sums[f][3] for f in fids) / nt - sa[:, None] * sa[None, :]
            bb = sum(sums[f][4] for f in fids) / nt - sb[:, None] * sb[None, :]
            ab = sum(sums[f][5] for f in fids) / nt - sa[:, None] * sb[None, :]
            return aa, bb, ab

        self.W_fold = torch.tensor([sums[f][0] for f in range(FOLDS)], dtype=DTYPE64, device=dev)
        self.W_fold /= self.W_fold.sum()
        C_tr_raw = [_cov([h for h in range(FOLDS) if h != f]) for f in range(FOLDS)] + [_cov(range(FOLDS))]
        self.C_tr = C_tr_raw
        self.C_va = [_cov([f]) for f in range(FOLDS)]
        self.w_old = 0.0
        self.A = A
        self.B = B
        self.mu_a = A.mean(0, keepdim=True)
        self.mu_b = B.mean(0, keepdim=True)

        gen = torch.Generator().manual_seed(7)
        self.probe = []
        for f in range(FOLDS):
            idx = torch.nonzero(fold == f).squeeze(1)
            if len(idx) > 1024:
                idx = idx[torch.randperm(len(idx), generator=gen)[:1024].to(dev)]
            self.probe.append(idx)

        self.reads_x = x_space.reads
        self.reads_y = y_space.reads
        self.read_x = 0
        self.read_y = 0
        self._half_cache: dict = {}
        self._memo: dict = {}

        # Coordinate search over (tx, cx) [and (ty, cy) if y_damping in ('pop_knee', 'sample')]
        if self.y_exact_pop:
            start_s = (INF, 30.0, 0.0, 0.0)
            coarse = [(1.0, 0.3, 0.0, 0.0)] + [(t, c, 0.0, 0.0) for t in KNEE_GRID[1::2] for c in RIDGE_GRID[1::2]]
            walk_dims = (0, 1)
        elif self.y_damping == "pop_knee":
            start_s = (INF, 30.0, INF, 30.0)
            coarse = (
                [(1.0, 0.3, 0.0, 0.001), (1.0, 0.3, 1.0, 0.3), (10.0, 3.0, 10.0, 3.0)]
                + [(t, c, t, c) for t in KNEE_GRID[1::2] for c in RIDGE_GRID[1::2]]
            )
            walk_dims = (0, 1, 2, 3)
        else:
            start_s = (INF, 30.0, INF, 30.0)
            coarse = [(1.0, 0.3, 1.0, 0.3)] + [(t, c, t, c) for t in KNEE_GRID[1::2] for c in RIDGE_GRID[1::2]]
            walk_dims = (0, 1, 2, 3)

        best_s = self._search_walk(start_s, coarse, walk_dims)
        if allow_read_search and len(self.reads_x) > 1 and n < 10 * kx:
            old_val = self._value(best_s)[0]
            old_state = (self.read_x, best_s, dict(self._memo))
            self.read_x = 1
            self._memo = {}
            cand_s = self._search_walk(start_s, coarse, walk_dims)
            if self._value(cand_s)[0] >= old_val:
                self.read_x, best_s, self._memo = old_state
            else:
                best_s = cand_s

        if old_cov is not None:
            Cxx_o, Cyy_o, Cxy_o = (c.to(dev, DTYPE64) for c in old_cov)
            best_w = 0.0
            best_read = self.read_x
            best_v, best_e = self._value(best_s)
            for w_o in old_weight_grid:
                w_f = float(w_o)
                if w_f <= 0.0:
                    continue
                self.w_old = w_f
                self.C_tr = [
                    ((a + w_f * Cxx_o) / (1.0 + w_f), (b + w_f * Cyy_o) / (1.0 + w_f), (c + w_f * Cxy_o) / (1.0 + w_f))
                    for a, b, c in C_tr_raw
                ]
                self._half_cache.clear()
                self._memo.clear()
                cand_s = self._search_walk(best_s, coarse, walk_dims)
                cv, ce = self._value(cand_s)
                if cv < best_v and _better_se(ce, best_e, z=0.5):
                    best_w, best_s, best_read, best_v, best_e = w_f, cand_s, self.read_x, cv, ce
            self.w_old = best_w
            self.read_x = best_read
            if best_w > 0.0:
                self.C_tr = [
                    ((a + best_w * Cxx_o) / (1.0 + best_w), (b + best_w * Cyy_o) / (1.0 + best_w), (c + best_w * Cxy_o) / (1.0 + best_w))
                    for a, b, c in C_tr_raw
                ]
            else:
                self.C_tr = C_tr_raw
            self._half_cache.clear()
            self._memo.clear()

        self.best_set = best_s
        res = self._eval_setting(best_s)
        self.r = res["r"].float()  # [m] 5-fold OOF monotone-pooled correlations!
        self.temp = float(res["temp"])
        self.oof_prob = float(res["prob"])
        self.oof_loss = float(res["loss"])
        self.oof_cond_nll = float(res["cond_nll"])
        self.oof_mse = float(res["mse"])
        self.left_folds = res["left"]  # list of (P_f, Q_f, r_f) for OOF diagnostics / AddedPriorFusion!
        self.own_moments = res["own"]

        # Fit final full-data canonical directions P [kx, m], Q [ky, m]
        P_full, Q_full = self._directions(FOLDS, best_s)
        P_u, Q_u = self._unit_dirs(P_full, Q_full, res["sa"], res["sb"])
        m = max(1, int((self.r > 1e-3).sum().item()))
        self.P = P_u[:, :m].float()
        self.Q = Q_u[:, :m].float()
        self.r = self.r[:m]
        # Exact synthesis matrix S_y [m, ky]: equals Q.T identically when y_exact_pop=True!
        if self.y_exact_pop:
            self.S_y = self.Q.T.clone()
        else:
            QtQ = (self.Q.double().T @ self.Q.double())
            QtQ = 0.5 * (QtQ + QtQ.T) + 1e-3 * torch.eye(m, dtype=DTYPE64, device=dev)
            self.S_y = torch.linalg.solve(QtQ, self.Q.double().T).float()

        # Precompute OOF Bures-Wasserstein transport matrix on Y_space for KneeCCA_BW
        Y_oof = torch.zeros_like(B)
        for f, (Pf, Qf, rf) in enumerate(self.left_folds):
            idx = torch.nonzero(fold == f).squeeze(1)
            mf = len(rf)
            Sy_f = Qf.T if self.y_exact_pop else torch.linalg.solve(
                0.5 * (Qf.T @ Qf + (Qf.T @ Qf).T) + 1e-3 * torch.eye(mf, dtype=DTYPE64, device=dev), Qf.T
            )
            Y_oof[idx] = ((A[idx] - self.mu_a) @ Pf * rf[None, :]) @ Sy_f
        Y_oof_c = Y_oof - Y_oof.mean(0, keepdim=True)
        C_oof = (Y_oof_c.T @ Y_oof_c) / float(max(n - 1, 1))
        eye_y = torch.eye(ky, dtype=DTYPE64, device=dev)
        reg_s = min(0.35, float(ky) / float(ky + n))
        T_bw_y = _bw_transport_matrix(C_oof, eye_y, reg_src=reg_s, reg_tgt=1e-4)
        self.T_bw_y = (0.15 * eye_y + 0.85 * T_bw_y).float()

        # Precompute exact 5-fold OOF conditional residual covariance factor L_res_y [ky, ky]
        # for bank-free analytical Conditional-Gaussian posterior sampling: E[Y|X] + beta * eps @ L_res_y
        E_oof = (B - self.mu_b) - Y_oof
        E_oof_c = E_oof - E_oof.mean(0, keepdim=True)
        C_res = (E_oof_c.T @ E_oof_c) / float(max(n - 1, 1))
        C_res = 0.5 * (C_res + C_res.T)
        reg_r = min(0.25, float(ky) / float(ky + n))
        C_res_s = (1.0 - reg_r) * C_res + reg_r * torch.diag(C_res.diagonal().clamp_min(1e-6))
        er, Vr = torch.linalg.eigh(0.5 * (C_res_s + C_res_s.T))
        er = er.clamp_min(0.0)
        self.L_res_y = ((Vr * er.sqrt()[None, :]) @ Vr.T).float()

        # Free heavy caches
        self._half_cache.clear()
        self._memo.clear()

    def _span_x(self, f: int, t: float, C_xx: torch.Tensor):
        var, R = self.reads_x[self.read_x]
        k = _knee(var, t, self.n)
        if f < FOLDS:
            idx = torch.nonzero(self.fold != f).squeeze(1)
            n_sub = len(idx)
        else:
            idx = None
            n_sub = self.n
        if getattr(self, "w_old", 0.0) > 0.0 or n_sub >= 0.7 * len(k):
            Ct = C_xx if R is None else (R.T @ C_xx @ R)
            M = k[:, None] * Ct * k[None, :]
            M = 0.5 * (M + M.T)
            e, V = torch.linalg.eigh(M)
            keep = e > 1e-9 * e[-1].clamp_min(1e-30)
            G = k[:, None] * V[:, keep]
        else:
            X = self.A if idx is None else self.A[idx]
            Z = (X - X.mean(0, keepdim=True)) / math.sqrt(float(len(X)))
            Z = (Z if R is None else Z @ R) * k[None, :]
            G_row = Z @ Z.T
            G_row = 0.5 * (G_row + G_row.T)
            e, U = torch.linalg.eigh(G_row)
            keep = e > 1e-9 * e[-1].clamp_min(1e-30)
            G = k[:, None] * (Z.T @ (U[:, keep] / e[keep].sqrt()[None, :]))
        return (G if R is None else R @ G), e[keep]

    def _white_x(self, f: int, t: float, c: float, C_xx: torch.Tensor) -> torch.Tensor:
        key = (f, self.read_x, t)
        if key not in self._half_cache:
            self._half_cache[key] = self._span_x(f, t, C_xx)
        G, e = self._half_cache[key]
        tr_scale = float(e.sum().item()) / float(self.kx)
        return G * (e + c * tr_scale).clamp_min(1e-30).rsqrt()[None, :]

    def _white_y(self, t: float, c: float, C_yy: torch.Tensor) -> torch.Tensor:
        if self.y_exact_pop:
            return torch.eye(self.ky, dtype=DTYPE64, device=C_yy.device)
        if getattr(self, "y_damping", "sample") == "pop_knee":
            var, _ = self.reads_y[0]
            k = _knee(var.to(C_yy.device, DTYPE64), t, self.n)
            e = k * k
            w = k * (e + float(c) * e.mean()).clamp_min(1e-30).rsqrt()
            return torch.diag(w)
        var, R = self.reads_y[self.read_y]
        k = _knee(var, t, self.n)
        Ct = C_yy if R is None else (R.T @ C_yy @ R)
        M = k[:, None] * Ct * k[None, :]
        M = 0.5 * (M + M.T)
        e, V = torch.linalg.eigh(M)
        keep = e > 1e-9 * e[-1].clamp_min(1e-30)
        tr_scale = float(e[keep].sum().item()) / float(self.ky)
        G = k[:, None] * V[:, keep] * (e[keep] + c * tr_scale).clamp_min(1e-30).rsqrt()[None, :]
        return G if R is None else R @ G

    def _directions(self, f: int, s: tuple[float, float, float, float]):
        tx, cx, ty, cy = s
        Cxx, Cyy, Cxy = self.C_tr[f]
        Gx = self._white_x(f, tx, cx, Cxx)
        Gy = self._white_y(ty, cy, Cyy)
        U, _, V = _exact_svd(Gx.T @ Cxy @ Gy)
        m = min(U.shape[1], V.shape[1])
        return Gx @ U[:, :m], Gy @ V[:, :m]

    def _unit_dirs(self, P: torch.Tensor, Q: torch.Tensor, sa: torch.Tensor, sb: torch.Tensor):
        # Population unit-variance normalization in Space coords (stitch14.py spread='own')
        sn_p = P.norm(dim=0).clamp_min(1e-12)
        sn_q = Q.norm(dim=0).clamp_min(1e-12)
        m = min(P.shape[1], len(sa))
        return P[:, :m] / sn_p[:m][None, :], Q[:, :m] / sn_q[:m][None, :]

    @staticmethod
    def _strengths(v: torch.Tensor):
        a = v[0].clamp_min(0.0).sqrt()
        b = v[1].clamp_min(0.0).sqrt()
        r = _pool_decreasing(v[2] / (a * b).clamp_min(1e-30)).clamp(0.0, 0.98)
        return r, a, b

    def _gauss_table(self, a: torch.Tensor, b: torch.Tensor, P: torch.Tensor, Q: torch.Tensor, r: torch.Tensor) -> torch.Tensor:
        m = max(1, int((r > 1e-3).sum().item()))
        rk = r[:m]
        p = a @ P[:, :m]
        q = b @ Q[:, :m]
        wt = rk / (1.0 - rk * rk)
        wu = (rk * rk) / (1.0 - rk * rk)
        c = -0.5 * float(torch.log1p(-rk * rk).sum().item())
        return (p * wt[None, :]) @ q.T - 0.5 * (p * p @ wu)[:, None] - 0.5 * (q * q @ wu)[None, :] + c

    def _eval_setting(self, s: tuple[float, float, float, float]) -> dict:
        dirs = [self._directions(f, s) for f in range(FOLDS)]
        m = min(P.shape[1] for P, _ in dirs)
        dirs = [(P[:, :m], Q[:, :m]) for P, Q in dirs]
        own = []
        for f, ((P, Q), (Cxx, Cyy, Cxy)) in enumerate(zip(dirs, self.C_va)):
            own.append(
                self.W_fold[f]
                * torch.stack([
                    ((Cxx @ P) * P).sum(0),
                    ((Cyy @ Q) * Q).sum(0),
                    ((Cxy @ Q) * P).sum(0),
                ])
            )
        tot = sum(own)
        left = []
        prob_by_t = [[] for _ in TEMP_GRID]
        loss_by_t = [[] for _ in TEMP_GRID]
        mse_chunks = []
        vy_w = None
        if self.cv_metric == "raw_mse":
            vy = self.y_space.var.double().to(self.A.device)
            vy_w = vy / vy.sum().clamp_min(1e-30)
        for f, (P, Q) in enumerate(dirs):
            rf, saf, sbf = self._strengths((tot - own[f]) / (1.0 - self.W_fold[f]))
            Pf, Qf = self._unit_dirs(P, Q, saf, sbf)
            left.append((Pf, Qf, rf))
            idx = self.probe[f]
            af, bf = self.A[idx], self.B[idx]
            T = self._gauss_table(af, bf, Pf, Qf, rf)
            for ti, temp in enumerate(TEMP_GRID):
                ls, pr = _contrastive_prob_and_loss(temp * T)
                loss_by_t[ti].append(ls)
                prob_by_t[ti].append(pr)
            # Also track OOF prediction MSE (raw-generator variance-weighted for 'raw_mse', or Y_space mean for 'mse')
            if self.y_exact_pop:
                bhat = ((af - self.mu_a) @ Pf * rf[None, :]) @ Qf.T
            else:
                QtQ = 0.5 * (Qf.T @ Qf + (Qf.T @ Qf).T) + 1e-3 * torch.eye(Pf.shape[1], dtype=DTYPE64, device=af.device)
                Sy_f = torch.linalg.solve(QtQ, Qf.T)
                bhat = ((af - self.mu_a) @ Pf * rf[None, :]) @ Sy_f
            diff2 = (bf - self.mu_b - bhat) ** 2
            if vy_w is not None:
                mse_chunks.append((diff2 * vy_w[None, :]).sum(dim=1))
            else:
                mse_chunks.append(diff2.mean(dim=1))

        each_probs = [torch.cat(v) for v in prob_by_t]
        each_losses = [torch.cat(v) for v in loss_by_t]
        best_j = int(np.argmax([float(v.mean().item()) for v in each_probs]))
        best_i = int(np.argmin([float(v.mean().item()) for v in each_losses]))
        mse_all = torch.cat(mse_chunks)
        # Exact continuous 5-fold OOF Conditional-Gaussian NLL (never saturates at N=10,000+, zero discrete temp!)
        eye_y = torch.eye(self.ky, dtype=DTYPE64, device=self.A.device)
        nll_chunks = []
        for f, (Pf, Qf, rf) in enumerate(left):
            idx = self.probe[f]
            af, bf = self.A[idx], self.B[idx]
            mf = max(1, int((rf > 1e-3).sum().item()))
            rk = rf[:mf]
            Pf_m, Qf_m = Pf[:, :mf], Qf[:, :mf]
            inv1mr2 = 1.0 / (1.0 - rk * rk).clamp_min(1e-6)
            Ny_f = (Qf_m * (rk * rk * inv1mr2)[None, :]) @ Qf_m.T
            Ny_f = 0.5 * (Ny_f + Ny_f.T)
            P_f = eye_y + Ny_f + 1e-6 * eye_y
            Lf = torch.linalg.cholesky(P_f)
            logdet_f = 2.0 * Lf.diagonal().log().sum()
            Ef = (((af - self.mu_a) @ Pf_m) * (rk * inv1mr2)[None, :]) @ Qf_m.T
            bhat_f = torch.cholesky_solve(Ef.T, Lf).T
            res_f = (bf - self.mu_b) - bhat_f
            quad_f = (res_f @ Lf).pow(2).sum(dim=1)
            nll_chunks.append(0.5 * (quad_f - logdet_f))
        nll_all = torch.cat(nll_chunks)
        r_full, sa_full, sb_full = self._strengths(tot)
        return {
            "left": left,
            "own": own,
            "r": r_full,
            "sa": sa_full,
            "sb": sb_full,
            "temp": TEMP_GRID[best_i],
            "prob": float(each_probs[best_j].mean().item()),
            "each_neg_prob": -each_probs[best_j],
            "loss": float(each_losses[best_i].mean().item()),
            "each_loss": each_losses[best_i],
            "cond_nll": float(nll_all.mean().item()),
            "each_cond_nll": nll_all,
            "mse": float(mse_all.mean().item()),
            "each_mse": mse_all,
        }

    def _value(self, s):
        if s not in self._memo:
            r = self._eval_setting(s)
            if self.cv_metric in ("mse", "raw_mse"):
                self._memo[s] = (r["mse"], r["each_mse"])
            elif self.cv_metric == "loss":
                self._memo[s] = (r["loss"], r["each_loss"])
            elif self.cv_metric == "cond_nll":
                self._memo[s] = (r["cond_nll"], r["each_cond_nll"])
            else:
                self._memo[s] = (-r["prob"], r["each_neg_prob"])
        return self._memo[s]

    def _wins(self, new, old) -> bool:
        if new == old:
            return False
        nv, ne = self._value(new)
        ov, oe = self._value(old)
        return nv < ov and _better_se(ne, oe, z=1.0)

    def _search_walk(self, now, ways, walk_dims):
        for w in ways:
            if self._wins(w, now):
                now = w
        grids = (KNEE_GRID, RIDGE_GRID, KNEE_GRID, RIDGE_GRID)
        for _ in range(3):
            old = now
            for i in walk_dims:
                g = grids[i]
                base_idx = g.index(now[i]) if now[i] in g else 0
                for step in (1, -1):
                    idx = base_idx + step
                    far = now
                    while 0 <= idx < len(g):
                        cand = now[:i] + (g[idx],) + now[i + 1 :]
                        if self._value(cand)[0] >= self._value(far)[0]:
                            break
                        far = cand
                        idx += step
                    if self._wins(far, now):
                        now = far
            if len(walk_dims) >= 2:
                pairs = ((0, 1),) + (((2, 3),) if len(walk_dims) >= 4 else ())
                for p0, p1 in pairs:
                    g0, g1 = grids[p0], grids[p1]
                    for s0, s1 in ((1, 1), (-1, -1), (1, -1), (-1, 1)):
                        b0 = g0.index(now[p0]) if now[p0] in g0 else 0
                        b1 = g1.index(now[p1]) if now[p1] in g1 else 0
                        i0, i1 = b0 + s0, b1 + s1
                        far = now
                        while 0 <= i0 < len(g0) and 0 <= i1 < len(g1):
                            cl = list(now)
                            cl[p0], cl[p1] = g0[i0], g1[i1]
                            cand = tuple(cl)
                            if self._value(cand)[0] >= self._value(far)[0]:
                                break
                            far = cand
                            i0 += s0
                            i1 += s1
                        if self._wins(far, now):
                            now = far
            if old == now:
                break
        return now

    # ---- Generative Mapping & Match Scoring Methods ----

    def gain_vector(self, mode: str = "gain2") -> torch.Tensor:
        if mode == "mean":
            return self.r
        if mode == "gain2":
            # decoder_check.md §5 optimal un-shrunk gain: r * (2 - r^2) -> 0 at r=0, ~1 at r>=0.6!
            return self.r * (2.0 - self.r * self.r)
        if mode == "half":
            return self.r.sqrt()
        if mode == "factor1":
            return torch.ones_like(self.r)
        raise ValueError(f"Unknown gain mode: {mode}")

    @torch.no_grad()
    def linear_map_in_space(self, mode: str = "gain2") -> torch.Tensor:
        """Exact linear operator W_xy [kx, ky] from X_space coords -> Y_space coords."""
        if mode == "bw":
            W_m = (self.P * self.r[None, :]) @ self.S_y
            return W_m @ self.T_bw_y
        g = self.gain_vector(mode)
        return (self.P * g[None, :]) @ self.S_y

    @torch.no_grad()
    def predict_y_space(self, X_sp: torch.Tensor, mode: str = "gain2") -> torch.Tensor:
        dev = X_sp.device
        mu_a = self.mu_a.float().to(dev)
        mu_b = self.mu_b.float().to(dev)
        W = self.linear_map_in_space(mode).to(dev)
        return mu_b + (X_sp.float() - mu_a) @ W

    @torch.no_grad()
    def predict_coati(self, X_sp: torch.Tensor, mode: str = "gain2") -> torch.Tensor:
        return self.y_space.unmap_single_view(self.predict_y_space(X_sp, mode=mode))

    @torch.no_grad()
    def cond_gauss_coati(self, X_sp: torch.Tensor, beta: float = 0.85) -> torch.Tensor:
        """Exact closed-form OOF Conditional-Gaussian posterior sample: E[Y|X] + beta * eps @ L_res_y (zero bank!)."""
        dev = X_sp.device
        y_mean = self.predict_y_space(X_sp, mode="mean")
        L = self.L_res_y.to(dev)
        y_samp = y_mean + float(beta) * (torch.randn_like(y_mean) @ L)
        return self.y_space.unmap_single_view(y_samp)

    @torch.no_grad()
    def lead_kalman_coati(self, X_sp: torch.Tensor, Z_anc_raw: torch.Tensor, h: float = 0.45) -> torch.Tensor:
        """Exact closed-form Bayes-Kalman update anchored on folded lead Z_anc_raw (zero external bank!)."""
        dev = X_sp.device
        mu_a = self.mu_a.float().to(dev)
        mu_b = self.mu_b.float().to(dev)
        P = self.P.to(dev)
        Q = self.Q.to(dev)
        r = self.r.to(dev)
        s0 = self.y_space.transform([Z_anc_raw.to(self.y_space.axes.device)], apply_fresh=False).to(dev, torch.float32)
        u_x = (X_sp.float() - mu_a) @ P
        v_s0 = (s0 - mu_b) @ Q
        K_h = self._kalman_step_matrix(Q, r, float(h), tau=1.0).to(dev)
        y_out = s0 + (u_x - r[None, :] * v_s0) @ K_h
        return self.y_space.unmap_single_view(y_out)

    @torch.no_grad()
    def diff_kalman_coati(self, X_opt_sp: torch.Tensor, X_anc_sp: torch.Tensor, h: float = 0.60) -> torch.Tensor:
        """Exact closed-form bias-free Bayes-Kalman DIFFERENTIAL step dZ = ((X_opt - X_anc) @ P) @ K_h (zero bank!)."""
        dev = X_opt_sp.device
        du_x = (X_opt_sp.float() - X_anc_sp.float()) @ self.P.to(dev)
        K_h = self._kalman_step_matrix(self.Q.to(dev), self.r.to(dev), float(h), tau=1.0).to(dev)
        dy_sp = du_x @ K_h
        V_s = (self.y_space.V.double() * self.y_space.var.sqrt()[None, :]).float().to(dev)
        return (dy_sp @ V_s.T) * float(self.y_space.size[0])

    @torch.no_grad()
    def operator_spectral_norm(self, mode: str = "gain2") -> float:
        """Spectral norm ||W_full||_2 from scaled input features -> raw 256-d COATI."""
        W_xy = self.linear_map_in_space(mode).double()
        # Full primal map in raw scaled coordinates: axes_x @ W_xy @ (V_y * sqrt(var_y)).T * size_y
        # Wait: let's compute exact singular value via thin product!
        Ax = self.x_space.axes.double().to(W_xy.device)  # [d_x, kx]
        Vy_s = (self.y_space.V.double() * self.y_space.var.sqrt()[None, :]).to(W_xy.device) * float(self.y_space.size[0])
        W_primal = Ax @ W_xy @ Vy_s.T  # [d_x, 256]
        s = torch.linalg.svdvals(W_primal)
        return float(s[0].item())

    @torch.no_grad()
    def match_scores(self, X_sp: torch.Tensor, B_bank_sp: torch.Tensor) -> torch.Tensor:
        """Exact Gaussian log-likelihood ratio table [n_q, n_bank] (stitch14.py Gauss.table)."""
        dev = X_sp.device
        P = self.P.to(dev)
        Q = self.Q.to(dev)
        r = self.r.to(dev)
        p = X_sp.float() @ P
        q = B_bank_sp.to(dev, torch.float32) @ Q
        wt = r / (1.0 - r * r)
        wu = (r * r) / (1.0 - r * r)
        c = -0.5 * float(torch.log1p(-r.double() ** 2).sum().item())
        return (p * wt[None, :]) @ q.T - 0.5 * (p * p @ wu)[:, None] - 0.5 * (q * q @ wu)[None, :] + c

    @staticmethod
    def _kalman_step_matrix(Q: torch.Tensor, r: torch.Tensor, h: float, tau: float = 1.0) -> torch.Tensor:
        """Exact conditional-Gaussian Kalman gain [m, ky] for prior variance h^2 around base s0 (carry.py step)."""
        Qd = Q.double()
        rd = r.double()
        H = (h * h) * (rd[:, None] * (Qd.T @ Qd) * rd[None, :])
        H.diagonal().add_((1.0 - rd * rd) / float(tau))
        return ((h * h) * torch.linalg.solve(H, rd[:, None] * Qd.T)).float()

    @torch.no_grad()
    def fit_bank_softmax_temp(
        self,
        B_bank_sp: torch.Tensor,
        grid: Sequence[float] = (0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.5, 0.7, 1.0, 1.5, 2.0),
        max_probe: int = 300,
    ) -> dict:
        """Calibrate full-bank softmax temperature v via 5-fold OOF raw-COATI MSE (zero test leakage)."""
        if not getattr(self, "left_folds", None) or self.A is None or self.B is None:
            self.bank_temp = min(float(self.temp), 0.2)
            self.bank_keff = float("nan")
            self.bank_oof_fve = float("nan")
            return {"bank_temp": self.bank_temp, "bank_keff": self.bank_keff, "bank_oof_fve": self.bank_oof_fve}
        dev = self.P.device
        B_sp = B_bank_sp.to(dev, torch.float32)
        # Whitened Y_space MSE (unit variance per axis) naturally regularizes bank_temp to smooth Keff ~ 20-40!
        err = np.zeros(len(grid), dtype=np.float64)
        keff_lists = [[] for _ in grid]
        den = 0.0
        for f, (Pf, Qf, rf) in enumerate(self.left_folds):
            idx = self.probe[f][:max_probe]
            af = self.A[idx].to(dev, torch.float32)
            bf = self.B[idx].to(dev, torch.float32)
            den += float(((bf - self.mu_b.float().to(dev)) ** 2).sum().item())
            m = max(1, int((rf > 1e-3).sum().item()))
            Pf_f = Pf[:, :m].to(dev, torch.float32)
            Qf_f = Qf[:, :m].to(dev, torch.float32)
            rf_d = rf[:m].double().to(dev)
            wt = (rf_d / (1.0 - rf_d * rf_d)).float()
            wu = (rf_d * rf_d / (1.0 - rf_d * rf_d)).float()
            p = af @ Pf_f
            q = B_sp @ Qf_f
            S = (p * wt[None, :]) @ q.T - 0.5 * (q * q @ wu)[None, :]
            for bi in range(0, len(af), 64):
                Sb = S[bi : bi + 64]
                bfb = bf[bi : bi + 64]
                d2 = torch.cdist(bfb, B_sp, p=2.0)
                Sb = Sb.masked_fill(d2 < 1e-3, -1e9)
                for gi, v in enumerate(grid):
                    w = torch.softmax(float(v) * Sb, dim=1)
                    s0 = w @ B_sp
                    err[gi] += float(((s0 - bfb) ** 2).sum().item())
                    keff_lists[gi].append((1.0 / (w * w).sum(dim=1).clamp_min(1e-12)).cpu())
        best_i = int(np.argmin(err))
        self.bank_temp = float(grid[best_i])
        self.bank_keff = float(torch.cat(keff_lists[best_i]).median().item())
        self.bank_oof_fve = float(1.0 - err[best_i] / max(den, 1e-12))
        return {
            "bank_temp": round(self.bank_temp, 4),
            "bank_keff": round(self.bank_keff, 1),
            "bank_oof_fve": round(self.bank_oof_fve, 4),
        }

    @torch.no_grad()
    def bank_kalman_coati(
        self,
        X_sp: torch.Tensor,
        B_bank_sp: torch.Tensor,
        base_mode: str = "match_top64",
        top_k: int = 16,
        temp_scale: float = 1.0,
        exclude_mask: Optional[torch.Tensor] = None,
        member_ranks: Optional[Sequence[int]] = None,
        kalman_alpha: float = 1.0,
        kalman_mode: str = "linear",
        softmax_temp: Optional[float] = None,
        min_keff: float = 0.0,
    ) -> torch.Tensor:
        """Exact Stored-State Kalman Update (decoder.md §4, decoder_check.md §5, & carry.py).

        Supports:
          - base_mode:
              * 'top16'        : unweighted mean of top-16 highest match-score real COATI bank states.
              * 'div16'        : mean of top-16 PLUS individual Kalman updates anchored on distinct top-K bank states.
              * 'fullsoft'     : full-bank softmax over ALL 50k unpaired COATI bank states (carry.py `all v` / st_exec `posterior`).
              * 'fullsoft_own' : exact KDE-blurred full-bank posterior with zero double-counting (carry.py `own h`).
              * 'match_all'    : alias for full-bank softmax using self.temp * temp_scale.
              * 'match_top64'  : softmax(temp * score) over top-64 highest-scoring bank states.
          - kalman_alpha / kalman_mode:
              * kalman_alpha == 0.0 -> pure bank average s0 (zero Kalman step).
              * kalman_mode == 'linear' : s0 + alpha * ((u_x * r) - (v_s0 * r^2)) @ Sy
              * kalman_mode == 'bayes'  : s0 + (u_x - r * v_s0) @ step(Q, r, h=alpha)  (carry.py exact Bayes gain)
        """
        dev = X_sp.device
        B_sp = B_bank_sp.to(dev, torch.float32)
        mu_a = self.mu_a.float().to(dev)
        mu_b = self.mu_b.float().to(dev)
        P = self.P.to(dev)
        Q = self.Q.to(dev)
        r = self.r.to(dev)
        Sy = self.S_y.to(dev)
        u_x = (X_sp.float() - mu_a) @ P

        if base_mode == "fullsoft_own":
            # Exact carry.py `own h` KDE posterior (zero double-counting of x, uses link's own tau!)
            h = float(np.clip(kalman_alpha, 0.0, 1.0))
            tau = float(softmax_temp) if softmax_temp is not None else float(self.temp)
            rd = r.double()
            k_sh = math.sqrt(max(0.0, 1.0 - h * h))
            denom = (1.0 - rd * rd) / max(tau, 1e-6) + (h * rd) ** 2
            q_bank = (B_sp - mu_b) @ Q
            if h < 1.0:
                T = (u_x * (rd * k_sh / denom).float()[None, :]) @ q_bank.T - 0.5 * (q_bank * q_bank @ ((rd * k_sh) ** 2 / denom).float())[None, :]
                if exclude_mask is not None:
                    em = exclude_mask.to(dev, torch.bool)
                    if em.shape[0] == T.shape[1] and int((~em).sum().item()) >= 16:
                        T = T.masked_fill(em[None, :], -1e9)
                w = torch.softmax(T, dim=1)
                self.last_keff = float((1.0 / (w * w).sum(dim=1).clamp_min(1e-12)).median().item())
                s0_c = k_sh * (w @ (B_sp - mu_b))
                v_s0 = k_sh * (w @ q_bank)
            else:
                self.last_keff = float(len(B_sp))
                s0_c = torch.zeros((len(u_x), B_sp.shape[1]), dtype=torch.float32, device=dev)
                v_s0 = torch.zeros_like(u_x)
            if h > 0.0:
                K_h = self._kalman_step_matrix(Q, r, h, tau=tau).to(dev)
                y_out = mu_b + s0_c + (u_x - r[None, :] * v_s0) @ K_h
            else:
                y_out = mu_b + s0_c
            return self.y_space.unmap_single_view(y_out)

        S = self.match_scores(X_sp, B_sp)  # [B, M]
        if exclude_mask is not None:
            em = exclude_mask.to(dev, torch.bool)
            if em.shape[0] == S.shape[1] and int((~em).sum().item()) >= max(top_k, 16):
                S = S.masked_fill(em[None, :], -1e9)

        K_bayes = self._kalman_step_matrix(Q, r, float(kalman_alpha), tau=1.0).to(dev) if (kalman_mode == "bayes" and kalman_alpha > 0.0) else None

        def _kalman_from_s0(s0_t: torch.Tensor, ux_t: torch.Tensor) -> torch.Tensor:
            if kalman_alpha <= 0.0:
                return self.y_space.unmap_single_view(s0_t)
            v_s0 = (s0_t - mu_b) @ Q
            if K_bayes is not None:
                y_out = s0_t + (ux_t - r[None, :] * v_s0) @ K_bayes
            else:
                y_out = s0_t + float(kalman_alpha) * ((ux_t * r[None, :]) - (v_s0 * (r * r)[None, :])) @ Sy
            return self.y_space.unmap_single_view(y_out)

        if base_mode == "top16":
            idx = S.topk(min(top_k, len(B_sp)), dim=1).indices
            self.last_keff = float(min(top_k, len(B_sp)))
            s0 = B_sp[idx].mean(dim=1)
            return _kalman_from_s0(s0, u_x)
        if base_mode == "div16":
            k_use = min(max(top_k, 16), len(B_sp))
            idx = S.topk(k_use, dim=1).indices  # [B, k_use]
            self.last_keff = float(k_use)
            ranks = [j for j in (member_ranks if member_ranks is not None else (0, 2, 5, 10)) if j < k_use]
            outs = [_kalman_from_s0(B_sp[idx].mean(dim=1), u_x)]
            for j in ranks:
                outs.append(_kalman_from_s0(B_sp[idx[:, j]], u_x))
            return torch.cat(outs, dim=0)
        if base_mode == "fullsoft":
            if softmax_temp is not None:
                v_use = float(softmax_temp)
            elif getattr(self, "bank_temp", None) is not None:
                v_use = float(self.bank_temp) * float(temp_scale)
            else:
                v_use = float(self.temp) * float(temp_scale)
            w = _softmax_with_min_keff(S, v_use, min_keff=min_keff)
            self.last_keff = float((1.0 / (w * w).sum(dim=1).clamp_min(1e-12)).median().item())
            s0 = w @ B_sp
            return _kalman_from_s0(s0, u_x)
        if base_mode == "fullsoft_div":
            if softmax_temp is not None:
                v_use = float(softmax_temp)
            elif getattr(self, "bank_temp", None) is not None:
                v_use = float(self.bank_temp) * float(temp_scale)
            else:
                v_use = float(self.temp) * float(temp_scale)
            w = _softmax_with_min_keff(S, v_use, min_keff=min_keff)
            self.last_keff = float((1.0 / (w * w).sum(dim=1).clamp_min(1e-12)).median().item())
            s0 = w @ B_sp
            k_use = min(max(top_k, 16), len(B_sp))
            idx = S.topk(k_use, dim=1).indices
            ranks = [j for j in (member_ranks if member_ranks is not None else (0, 2, 5, 10)) if j < k_use]
            outs = [_kalman_from_s0(s0, u_x)]
            for j in ranks:
                outs.append(_kalman_from_s0(B_sp[idx[:, j]], u_x))
            return torch.cat(outs, dim=0)
        if base_mode == "match_all":
            v_use = float(softmax_temp) if softmax_temp is not None else (float(self.temp) * float(temp_scale))
            w = torch.softmax(v_use * S, dim=1)
            self.last_keff = float((1.0 / (w * w).sum(dim=1).clamp_min(1e-12)).median().item())
            s0 = w @ B_sp
            return _kalman_from_s0(s0, u_x)
        if base_mode == "match_top64":
            vals, idx = S.topk(min(64, len(B_sp)), dim=1)
            v_use = float(softmax_temp) if softmax_temp is not None else (float(self.temp) * float(temp_scale))
            w = torch.softmax(v_use * vals, dim=1)
            self.last_keff = float((1.0 / (w * w).sum(dim=1).clamp_min(1e-12)).median().item())
            s0 = torch.einsum("bk,bkd->bd", w, B_sp[idx])
            return _kalman_from_s0(s0, u_x)
        raise ValueError(f"Unknown bank_kalman base_mode: {base_mode}")

    @torch.no_grad()
    def multi_anchor_disp_coati(
        self,
        X_sp: torch.Tensor,
        A_anc_sp: torch.Tensor,
        Y_anc_raw: torch.Tensor,
        base_gain: str = "gain2",
        k_nn: int = 32,
        rebuilding: bool = True,
        alpha: float = 1.0,
        reg: float = 0.01,
    ) -> torch.Tensor:
        """Multi-Anchor Paired Displacement Decoding (decoder_check.md §4: K=16 mean or K=32 rebuilding weights)."""
        dev = X_sp.device
        Xq = X_sp.float().to(dev)
        Aa = A_anc_sp.float().to(dev)
        Ya = Y_anc_raw.float().to(dev)
        # Shared canonical coordinates weighted by OOF correlation r for high-SNR neighbor search
        P = self.P.to(dev)
        r = self.r.to(dev)
        Uq = (Xq - self.mu_a.float().to(dev)) @ P * r[None, :]
        Ua = (Aa - self.mu_a.float().to(dev)) @ P * r[None, :]
        # Exclude exact self matches on validation/training
        D = torch.cdist(Uq, Ua, p=2.0)
        D[D < 1e-5] = 1e9
        K = min(k_nn, len(Aa) - 1)
        idx = D.topk(K, dim=1, largest=False).indices  # [B, K]

        # Base predictions and paired anchor residuals E_a = Y_a - T(A_a)
        T_q = self.predict_coati(Xq, mode=base_gain)
        T_a = self.predict_coati(Aa, mode=base_gain)
        E_a = Ya - T_a  # [N_anc, 256]

        if not rebuilding:
            res = E_a[idx].mean(dim=1)
        else:
            # Exact local ridge-rebuilding weights in shared canonical coordinates (decoder_check.md §4)
            Un = Ua[idx]  # [B, K, m]
            G = torch.bmm(Un, Un.transpose(1, 2))  # [B, K, K]
            tr = G.diagonal(dim1=1, dim2=2).mean(1).clamp_min(1e-8)
            rhs = torch.bmm(Un, Uq.unsqueeze(-1))  # [B, K, 1]
            eyeK = torch.eye(K, dtype=torch.float32, device=dev).unsqueeze(0)
            w = torch.linalg.solve(G + (reg * tr)[:, None, None] * eyeK, rhs).squeeze(-1)  # [B, K]
            res = torch.einsum("bk,bkd->bd", w, E_a[idx])
        return T_q + alpha * res


# ---------------------------------------------------------------------------
# 3. KneeRidge_BW (Smooth Knee-Damped Ridge + 50k OOF BW + Exact Reverse-Ridge Kalman)
# ---------------------------------------------------------------------------

class KneeRidgeBW:
    """Smooth variance-damped knee Ridge in GenerativeSpace + 50k OOF Bures-Wasserstein."""

    @torch.no_grad()
    def __init__(
        self,
        x_space: GenerativeSpace,
        A_tr: torch.Tensor,
        Y_tr: torch.Tensor,
        Sigma_coati: torch.Tensor,
        with_bw: bool = True,
        allow_read_search: bool = True,
        seed: int = 3,
    ):
        dev = A_tr.device
        self.x_space = x_space
        A = A_tr.to(dev, DTYPE64)
        Y = Y_tr.to(dev, DTYPE64)
        n, kx = A.shape
        d_y = Y.shape[1]
        self.n = n
        self.mu_a = A.mean(0, keepdim=True)
        self.mu_y = Y.mean(0, keepdim=True)
        Ac = A - self.mu_a
        Yc = Y - self.mu_y

        fold = torch.from_numpy(np.random.default_rng(seed).permutation(n) % FOLDS).to(dev)
        best = None
        reads_to_try = range(len(x_space.reads)) if (allow_read_search and n < 10 * kx) else (0,)
        for r_idx in reads_to_try:
            var, R = x_space.reads[r_idx]
            Ar = Ac if R is None else (Ac @ R)
            for t in (0.0, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0, INF):
                k = _knee(var, t, n)
                # Precompute per-fold SVD of scaled Z_f = Ar_f * k
                fold_svds = []
                for f in range(FOLDS):
                    tr_m = fold != f
                    va_m = fold == f
                    Zf = Ar[tr_m] * k[None, :]
                    Zva = Ar[va_m] * k[None, :]
                    Yf = Yc[tr_m]
                    Yva = Yc[va_m]
                    if Zf.shape[0] <= Zf.shape[1]:
                        G = 0.5 * (Zf @ Zf.T + (Zf @ Zf.T).T)
                        e, U = torch.linalg.eigh(G)
                        keep = e > 1e-10 * e[-1].clamp_min(1e-30)
                        e = e[keep]
                        U = U[:, keep]
                        s = e.sqrt()
                        V = (Zf.T @ U) / s[None, :]
                    else:
                        C = 0.5 * (Zf.T @ Zf + (Zf.T @ Zf).T)
                        e, V = torch.linalg.eigh(C)
                        keep = e > 1e-10 * e[-1].clamp_min(1e-30)
                        e = e[keep]
                        V = V[:, keep]
                        s = e.sqrt()
                        U = (Zf @ V) / s[None, :]
                    fold_svds.append((Zva @ V, s, U.T @ Yf, Yva, float(e.sum().item()) / float(kx)))

                for c in RIDGE_GRID:
                    se_tot = 0.0
                    for ZvaV, s, UtY, Yva, tr_s in fold_svds:
                        lam = c * tr_s
                        filt = s / (s * s + lam)
                        pred = ZvaV @ (filt[:, None] * UtY)
                        se_tot += float(((Yva - pred) ** 2).sum().item())
                    mse = se_tot / float(n * d_y)
                    if best is None or mse < best["mse"]:
                        best = {"mse": mse, "read": r_idx, "t": t, "c": c}

        self.read_x = best["read"]
        self.t_best = best["t"]
        self.c_best = best["c"]
        self.oof_mse = best["mse"]
        var, R = x_space.reads[self.read_x]
        k = _knee(var, self.t_best, n)
        Ar = Ac if R is None else (Ac @ R)

        # Compute exact 5-fold OOF predictions for leak-free BW spread matching
        Y_oof = torch.zeros_like(Yc)
        for f in range(FOLDS):
            tr_m = fold != f
            va_m = fold == f
            Zf = Ar[tr_m] * k[None, :]
            Zva = Ar[va_m] * k[None, :]
            if Zf.shape[0] <= Zf.shape[1]:
                G = 0.5 * (Zf @ Zf.T + (Zf @ Zf.T).T)
                e, U = torch.linalg.eigh(G)
                keep = e > 1e-10 * e[-1].clamp_min(1e-30)
                e, U = e[keep], U[:, keep]
                s = e.sqrt()
                V = (Zf.T @ U) / s[None, :]
            else:
                C = 0.5 * (Zf.T @ Zf + (Zf.T @ Zf).T)
                e, V = torch.linalg.eigh(C)
                keep = e > 1e-10 * e[-1].clamp_min(1e-30)
                e, V = e[keep], V[:, keep]
                s = e.sqrt()
                U = (Zf @ V) / s[None, :]
            lam = self.c_best * (float(e.sum().item()) / float(kx))
            Y_oof[va_m] = (Zva @ V) @ ((s / (s * s + lam))[:, None] * (U.T @ Yc[tr_m]))

        # Final fit on all n anchors
        Z_all = Ar * k[None, :]
        if n <= kx:
            G = 0.5 * (Z_all @ Z_all.T + (Z_all @ Z_all.T).T)
            e, U = torch.linalg.eigh(G)
            keep = e > 1e-10 * e[-1].clamp_min(1e-30)
            e, U = e[keep], U[:, keep]
            s = e.sqrt()
            V = (Z_all.T @ U) / s[None, :]
        else:
            C = 0.5 * (Z_all.T @ Z_all + (Z_all.T @ Z_all).T)
            e, V = torch.linalg.eigh(C)
            keep = e > 1e-10 * e[-1].clamp_min(1e-30)
            e, V = e[keep], V[:, keep]
            s = e.sqrt()
            U = (Z_all @ V) / s[None, :]
        lam = self.c_best * (float(e.sum().item()) / float(kx))
        W_z = V @ ((s / (s * s + lam))[:, None] * (U.T @ Yc))
        W_base = k[:, None] * W_z
        if R is not None:
            W_base = R @ W_base

        self.W_base = W_base.float()  # [kx, 256]
        if with_bw:
            Y_oof_c = Y_oof - Y_oof.mean(0, keepdim=True)
            C_oof = (Y_oof_c.T @ Y_oof_c) / float(max(n - 1, 1))
            C_tgt = 0.5 * (Sigma_coati.to(dev, DTYPE64) + Sigma_coati.to(dev, DTYPE64).T)
            T_bw = _bw_transport_matrix(C_oof, C_tgt, reg_src=min(0.35, float(d_y) / float(d_y + n)), reg_tgt=1e-4)
            T_eff = 0.15 * torch.eye(d_y, dtype=DTYPE64, device=dev) + 0.85 * T_bw
            self.W = (W_base @ T_eff).float()
        else:
            self.W = self.W_base.clone()

        # Fit compact reverse map T_rev: Y_c -> (X_c @ W_base) for Ridge BankKalman round-trip E[T(a0)|s0]!
        # Notice: we only need M_rt = E[T_base(a0) | s0] = (s0 - mu_y) @ W_rt directly (256x256 exact LOO ridge from Yc -> T_base(Ac))!
        T_tr_c = Ac @ W_base
        Cy_tr = 0.5 * (Yc.T @ Yc + (Yc.T @ Yc).T)
        ey, Vy = torch.linalg.eigh(Cy_tr)
        ey = ey.clamp_min(0.0)
        Uy = Yc @ Vy
        # Exact analytical LOO for 256x256 round-trip operator W_rt
        best_rt = None
        tr_y = float(ey.sum().item()) / float(d_y)
        for a_rel in (1e-3, 1e-2, 0.05, 0.2, 1.0, 5.0):
            lam_y = a_rel * tr_y
            W_rt = Vy @ ((Vy.T @ (Yc.T @ T_tr_c)) / (ey + lam_y)[:, None])
            # Approx leverage via hat diagonal
            h = (Uy * Uy) @ (1.0 / (ey + lam_y))
            err = (T_tr_c - Yc @ W_rt) / (1.0 - 1.0 / float(n) - h).clamp_min(1e-4)[:, None]
            mse = float((err * err).mean().item())
            if best_rt is None or mse < best_rt[0]:
                best_rt = (mse, W_rt)
        self.W_rt = best_rt[1].float()  # [256, 256]: maps (s0 - mu_y) -> E[T_base(a0) | s0]

    @torch.no_grad()
    def predict(self, X_sp: torch.Tensor, use_bw: bool = True) -> torch.Tensor:
        dev = X_sp.device
        W = self.W.to(dev) if use_bw else self.W_base.to(dev)
        return self.mu_y.float().to(dev) + (X_sp.float() - self.mu_a.float().to(dev)) @ W

    @torch.no_grad()
    def operator_spectral_norm(self, use_bw: bool = True) -> float:
        W = (self.W if use_bw else self.W_base).double()
        W_primal = self.x_space.axes.double().to(W.device) @ W
        return float(torch.linalg.svdvals(W_primal)[0].item())

    @torch.no_grad()
    def bank_kalman(
        self,
        X_sp: torch.Tensor,
        Z_bank_raw: torch.Tensor,
        top_k: int = 16,
        div_mode: bool = False,
        exclude_mask: Optional[torch.Tensor] = None,
        member_ranks: Optional[Sequence[int]] = None,
    ) -> torch.Tensor:
        """Ridge stored-state Kalman update (decoder.md §4): s0 + T_base(x) - E[T_base(a0) | s0]."""
        dev = X_sp.device
        Zb = Z_bank_raw.to(dev, torch.float32)
        mu_y = self.mu_y.float().to(dev)
        W_rt = self.W_rt.to(dev)
        T_x = self.predict(X_sp, use_bw=False)  # [B, 256]
        D = torch.cdist(T_x, Zb, p=2.0)
        if exclude_mask is not None:
            em = exclude_mask.to(dev, torch.bool)
            if em.shape[0] == D.shape[1] and int((~em).sum().item()) >= max(top_k, 16):
                D = D.masked_fill(em[None, :], 1e9)
        k_use = min(max(top_k, 16), len(Zb))
        idx = D.topk(k_use, dim=1, largest=False).indices

        def _upd(s0_t: torch.Tensor) -> torch.Tensor:
            return s0_t + T_x - (mu_y + (s0_t - mu_y) @ W_rt)

        s0_mean = Zb[idx[:, : min(top_k, k_use)]].mean(dim=1)
        if not div_mode:
            return _upd(s0_mean)
        ranks = [j for j in (member_ranks if member_ranks is not None else (0, 2, 5, 10)) if j < k_use]
        outs = [_upd(s0_mean)]
        for j in ranks:
            outs.append(_upd(Zb[idx[:, j]]))
        return torch.cat(outs, dim=0)


# ---------------------------------------------------------------------------
# 4. Multi-Protein Prior Fusion: Matrix Addition (METHOD.md §3) & hour11.py SeenByOtherProteins
# ---------------------------------------------------------------------------

class AddedPriorFusion:
    """METHOD.md §3 & stitch14.py Added: K_fused = K_target + b * K_prior on shared s_lig space,
    with 5-fold OOF directional strength re-estimation (pseudo-count WORD=20) + optional full-pocket residual!
    """

    @torch.no_grad()
    def __init__(
        self,
        tgt_cca: KneeCCA,
        prior_cca: KneeCCA,
        word_prior: float = WORD_PRIOR,
    ):
        assert tgt_cca.kx == prior_cca.kx and tgt_cca.ky == prior_cca.ky, "Prior and target must share space dims!"
        dev = tgt_cca.A.device
        self.tgt = tgt_cca
        self.prior = prior_cca
        self.y_space = tgt_cca.y_space
        self.x_space = tgt_cca.x_space
        self.word_prior = word_prior

        def _score_mat(P, Q, r):
            rk = r.double()
            return (P.double() * (rk / (1.0 - rk * rk))[None, :]) @ Q.double().T

        def _corr_mat(P, Q, r):
            return (P.double() * r.double()[None, :]) @ Q.double().T

        K_prior = _score_mat(prior_cca.P, prior_cca.Q, prior_cca.r)
        R_prior = _corr_mat(prior_cca.P, prior_cca.Q, prior_cca.r)
        K_tgt_folds = [_score_mat(Pf, Qf, rf) for Pf, Qf, rf in tgt_cca.left_folds]
        K_tgt_full = _score_mat(tgt_cca.P, tgt_cca.Q, tgt_cca.r)

        def _eval_b(b: float):
            dirs = []
            for f in range(FOLDS):
                U, _, V = _exact_svd(K_tgt_folds[f] + b * K_prior)
                dirs.append((U, V))
            m = min(min(U.shape[1], V.shape[1]) for U, V in dirs)
            dirs = [(U[:, :m], V[:, :m]) for U, V in dirs]
            own = []
            for f, ((P, Q), (Cxx, Cyy, Cxy)) in enumerate(zip(dirs, tgt_cca.C_va)):
                own.append(
                    tgt_cca.W_fold[f]
                    * torch.stack([
                        ((Cxx @ P) * P).sum(0),
                        ((Cyy @ Q) * Q).sum(0),
                        ((Cxy @ Q) * P).sum(0),
                    ])
                )
            tot = sum(own)
            prob_by_t = [[] for _ in TEMP_GRID]
            loss_by_t = [[] for _ in TEMP_GRID]
            for f, (P, Q) in enumerate(dirs):
                v = (tot - own[f]) / (1.0 - tgt_cca.W_fold[f])
                r_emp = v[2] / (v[0].clamp_min(0.0) * v[1].clamp_min(0.0)).clamp_min(1e-30).sqrt()
                n_eff = float(1.0 - tgt_cca.W_fold[f]) * float(tgt_cca.n)
                if b > 0.0:
                    said = ((R_prior @ Q) * P).sum(0)
                    r_f = (n_eff * r_emp + word_prior * said) / (n_eff + word_prior)
                else:
                    r_f = r_emp
                r_f = _pool_decreasing(r_f).clamp(0.0, 0.98)
                idx = tgt_cca.probe[f]
                T = tgt_cca._gauss_table(tgt_cca.A[idx], tgt_cca.B[idx], P, Q, r_f)
                for ti, temp in enumerate(TEMP_GRID):
                    ls, pr = _contrastive_prob_and_loss(temp * T)
                    loss_by_t[ti].append(ls)
                    prob_by_t[ti].append(pr)
            each_probs = [torch.cat(v) for v in prob_by_t]
            each_losses = [torch.cat(v) for v in loss_by_t]
            best_j = int(np.argmax([float(v.mean().item()) for v in each_probs]))
            best_i = int(np.argmin([float(v.mean().item()) for v in each_losses]))
            return {
                "prob": float(each_probs[best_j].mean().item()),
                "temp": TEMP_GRID[best_i],
                "tot": tot,
            }

        best_b = 0.0
        best_res = _eval_b(0.0)
        for b in ADDED_B_GRID[1:]:
            rb = _eval_b(b)
            if rb["prob"] > best_res["prob"]:
                best_b = b
                best_res = rb

        self.b = best_b
        self.oof_prob = best_res["prob"]
        self.temp = best_res["temp"]

        # Final SVD of K_tgt_full + b * K_prior
        U, _, V = _exact_svd(K_tgt_full + best_b * K_prior)
        m = min(U.shape[1], V.shape[1], best_res["tot"].shape[1])
        # Re-estimate OOF strengths cleanly on target held-out folds along final directions (or tot)
        P_f, Q_f = U[:, :m], V[:, :m]
        v_tot = best_res["tot"][:, :m]
        r_emp = v_tot[2] / (v_tot[0].clamp_min(0.0) * v_tot[1].clamp_min(0.0)).clamp_min(1e-30).sqrt()
        if best_b > 0.0:
            said = ((R_prior @ Q_f) * P_f).sum(0)
            r_final = (float(tgt_cca.n) * r_emp + word_prior * said) / (float(tgt_cca.n) + word_prior)
        else:
            r_final = r_emp
        r_final = _pool_decreasing(r_final).clamp(0.0, 0.98)
        k_keep = max(1, int((r_final > 1e-3).sum().item()))
        self.P = P_f[:, :k_keep].float()
        self.Q = Q_f[:, :k_keep].float()
        self.r = r_final[:k_keep].float()
        # Q comes from SVD of K_sum, so Q^T Q = I_k EXACTLY!
        self.S_y = self.Q.T.clone()
        self.mu_a = tgt_cca.mu_a.float()
        self.mu_b = tgt_cca.mu_b.float()

    @torch.no_grad()
    def predict_y_space(self, X_sp: torch.Tensor, mode: str = "gain2") -> torch.Tensor:
        dev = X_sp.device
        g = self.r if mode == "mean" else (self.r * (2.0 - self.r * self.r))
        return self.mu_b.to(dev) + ((X_sp.float() - self.mu_a.to(dev)) @ self.P.to(dev) * g[None, :].to(dev)) @ self.S_y.to(dev)

    @torch.no_grad()
    def predict_coati(self, X_sp: torch.Tensor, mode: str = "gain2") -> torch.Tensor:
        return self.y_space.unmap_single_view(self.predict_y_space(X_sp, mode=mode))

    @torch.no_grad()
    def cond_gauss_coati(self, X_sp: torch.Tensor, beta: float = 0.85) -> torch.Tensor:
        """Exact closed-form OOF Conditional-Gaussian posterior sample: E[Y|X] + beta * eps @ L_res_y (zero bank!)."""
        dev = X_sp.device
        y_mean = self.predict_y_space(X_sp, mode="mean")
        L = self.L_res_y.to(dev)
        y_samp = y_mean + float(beta) * (torch.randn_like(y_mean) @ L)
        return self.y_space.unmap_single_view(y_samp)

    @torch.no_grad()
    def lead_kalman_coati(self, X_sp: torch.Tensor, Z_anc_raw: torch.Tensor, h: float = 0.45) -> torch.Tensor:
        """Exact closed-form Bayes-Kalman update anchored on folded lead Z_anc_raw (zero external bank!)."""
        dev = X_sp.device
        mu_a = self.mu_a.float().to(dev)
        mu_b = self.mu_b.float().to(dev)
        P = self.P.to(dev)
        Q = self.Q.to(dev)
        r = self.r.to(dev)
        s0 = self.y_space.transform([Z_anc_raw.to(self.y_space.axes.device)], apply_fresh=False).to(dev, torch.float32)
        u_x = (X_sp.float() - mu_a) @ P
        v_s0 = (s0 - mu_b) @ Q
        K_h = self._kalman_step_matrix(Q, r, float(h), tau=1.0).to(dev)
        y_out = s0 + (u_x - r[None, :] * v_s0) @ K_h
        return self.y_space.unmap_single_view(y_out)

    @torch.no_grad()
    def diff_kalman_coati(self, X_opt_sp: torch.Tensor, X_anc_sp: torch.Tensor, h: float = 0.60) -> torch.Tensor:
        """Exact closed-form bias-free Bayes-Kalman DIFFERENTIAL step dZ = ((X_opt - X_anc) @ P) @ K_h (zero bank!)."""
        dev = X_opt_sp.device
        du_x = (X_opt_sp.float() - X_anc_sp.float()) @ self.P.to(dev)
        K_h = self._kalman_step_matrix(self.Q.to(dev), self.r.to(dev), float(h), tau=1.0).to(dev)
        dy_sp = du_x @ K_h
        V_s = (self.y_space.V.double() * self.y_space.var.sqrt()[None, :]).float().to(dev)
        return (dy_sp @ V_s.T) * float(self.y_space.size[0])

    @torch.no_grad()
    def bank_kalman_coati(
        self,
        X_sp: torch.Tensor,
        B_bank_sp: torch.Tensor,
        base_mode: str = "match_top64",
        exclude_mask: Optional[torch.Tensor] = None,
        member_ranks: Optional[Sequence[int]] = None,
        kalman_alpha: float = 1.0,
        kalman_mode: str = "linear",
        softmax_temp: Optional[float] = None,
        min_keff: float = 0.0,
    ) -> torch.Tensor:
        dev = X_sp.device
        B_sp = B_bank_sp.to(dev, torch.float32)
        P, Q, r = self.P.to(dev), self.Q.to(dev), self.r.to(dev)
        p = X_sp.float() @ P
        q = B_sp @ Q
        wt = r / (1.0 - r * r)
        wu = (r * r) / (1.0 - r * r)
        S = (p * wt[None, :]) @ q.T - 0.5 * (p * p @ wu)[:, None] - 0.5 * (q * q @ wu)[None, :]
        if exclude_mask is not None:
            em = exclude_mask.to(dev, torch.bool)
            if em.shape[0] == S.shape[1] and int((~em).sum().item()) >= 16:
                S = S.masked_fill(em[None, :], -1e9)
        u_x = (X_sp.float() - self.mu_a.to(dev)) @ P
        Sy = self.S_y.to(dev)
        mu_b = self.mu_b.to(dev)
        K_bayes = KneeCCA._kalman_step_matrix(Q, r, float(kalman_alpha), tau=1.0).to(dev) if (kalman_mode == "bayes" and kalman_alpha > 0.0) else None

        def _upd(s0_t: torch.Tensor) -> torch.Tensor:
            if kalman_alpha <= 0.0:
                return self.y_space.unmap_single_view(s0_t)
            v_s0 = (s0_t - mu_b) @ Q
            if K_bayes is not None:
                y_out = s0_t + (u_x - r[None, :] * v_s0) @ K_bayes
            else:
                y_out = s0_t + float(kalman_alpha) * ((u_x * r[None, :]) - (v_s0 * (r * r)[None, :])) @ Sy
            return self.y_space.unmap_single_view(y_out)

        if base_mode == "top16":
            idx = S.topk(min(16, len(B_sp)), dim=1).indices
            self.last_keff = float(min(16, len(B_sp)))
            return _upd(B_sp[idx].mean(dim=1))
        if base_mode == "div16":
            k_use = min(16, len(B_sp))
            idx = S.topk(k_use, dim=1).indices
            self.last_keff = float(k_use)
            ranks = [j for j in (member_ranks if member_ranks is not None else (0, 2, 5, 10)) if j < k_use]
            outs = [_upd(B_sp[idx].mean(dim=1))]
            for j in ranks:
                outs.append(_upd(B_sp[idx[:, j]]))
            return torch.cat(outs, dim=0)
        if base_mode == "fullsoft_div":
            v_use = float(softmax_temp) if softmax_temp is not None else min(float(self.temp), 0.2)
            w = torch.softmax(v_use * S, dim=1)
            self.last_keff = float((1.0 / (w * w).sum(dim=1).clamp_min(1e-12)).median().item())
            s0 = w @ B_sp
            k_use = min(16, len(B_sp))
            idx = S.topk(k_use, dim=1).indices
            ranks = [j for j in (member_ranks if member_ranks is not None else (0, 2, 5, 10)) if j < k_use]
            outs = [_upd(s0)]
            for j in ranks:
                outs.append(_upd(B_sp[idx[:, j]]))
            return torch.cat(outs, dim=0)
        if base_mode in ("fullsoft", "match_all"):
            v_use = float(softmax_temp) if softmax_temp is not None else min(float(self.temp), 0.2)
            w = torch.softmax(v_use * S, dim=1)
            self.last_keff = float((1.0 / (w * w).sum(dim=1).clamp_min(1e-12)).median().item())
            return _upd(w @ B_sp)
        vals, idx = S.topk(min(64, len(B_sp)), dim=1)
        v_use = float(softmax_temp) if softmax_temp is not None else float(self.temp)
        w = torch.softmax(v_use * vals, dim=1)
        self.last_keff = float((1.0 / (w * w).sum(dim=1).clamp_min(1e-12)).median().item())
        return _upd(torch.einsum("bk,bkd->bd", w, B_sp[idx]))


@torch.no_grad()
def build_seen_by_other_proteins_view(
    helper_ccas: Sequence[KneeCCA],
    B_sp: torch.Tensor,
) -> list[torch.Tensor]:
    """hour11.py: Represent molecules by how helper proteins' full pockets see them: [(B_sp @ Q_h) * r_h]."""
    dev = B_sp.device
    return [(B_sp.float() @ h.Q.to(dev)) * h.r.to(dev)[None, :] for h in helper_ccas]


# ---------------------------------------------------------------------------
# 5. StackedKneeCCA: Convex OOF Log-Odds Stacking + Exact Precision-Summed Kalman (stack.py / reads.py)
# ---------------------------------------------------------------------------

def _fit_stack_weights_lbfgs(
    fold_tables: list[torch.Tensor],
    fold_strangers: Optional[list[torch.Tensor]] = None,
    reg: float = 1e-4,
) -> tuple[torch.Tensor, float, float]:
    """Learn convex OOF log-odds stacking weights w in (0, 1)^M via L-BFGS on 5-fold InfoNCE (+ bank strangers, stack.py)."""
    M = int(fold_tables[0].shape[0])
    dev = fold_tables[0].device

    def _fold_loss_prob(S_sq: torch.Tensor, S_far: Optional[torch.Tensor]):
        if S_far is None:
            return _contrastive_prob_and_loss(S_sq)
        d = S_sq.diagonal()
        r = torch.logsumexp(torch.cat([S_sq, S_far], dim=1), dim=1)
        c = torch.logsumexp(S_sq, dim=0)
        return 0.5 * (r + c) - d, 0.5 * ((d - r).exp() + (d - c).exp())

    if M == 1:
        f_far = fold_strangers if fold_strangers is not None else [None] * len(fold_tables)
        ls, pr = zip(*(_fold_loss_prob(T[0].double(), None if Ff is None else Ff[0].double()) for T, Ff in zip(fold_tables, f_far)))
        return torch.ones(1, dtype=torch.float64, device=dev), float(torch.cat(ls).mean().item()), float(torch.cat(pr).mean().item())

    v = torch.zeros(M, dtype=DTYPE64, device=dev, requires_grad=True)
    opt = torch.optim.LBFGS([v], lr=1.0, max_iter=60, line_search_fn="strong_wolfe")
    total_rows = float(sum(T.shape[1] for T in fold_tables))
    T_d = [T.double() for T in fold_tables]
    F_d = [None if Ff is None else Ff.double() for Ff in (fold_strangers if fold_strangers is not None else [None] * len(fold_tables))]

    def _closure():
        opt.zero_grad()
        w = torch.sigmoid(v)
        loss = torch.zeros((), dtype=DTYPE64, device=dev)
        for Tf, Ff in zip(T_d, F_d):
            S_sq = torch.einsum("m,mab->ab", w, Tf)
            S_far = None if Ff is None else torch.einsum("m,mab->ab", w, Ff)
            ls, _ = _fold_loss_prob(S_sq, S_far)
            loss = loss + ls.sum()
        loss = loss / total_rows + float(reg) * w.sum()
        loss.backward()
        return loss.detach()

    with torch.enable_grad():
        opt.step(_closure)

    w = torch.sigmoid(v.detach())
    with torch.no_grad():
        ls_all, pr_all = [], []
        for Tf, Ff in zip(T_d, F_d):
            S_sq = torch.einsum("m,mab->ab", w, Tf)
            S_far = None if Ff is None else torch.einsum("m,mab->ab", w, Ff)
            ls, pr = _fold_loss_prob(S_sq, S_far)
            ls_all.append(ls)
            pr_all.append(pr)
        mean_loss = float(torch.cat(ls_all).mean().item())
        mean_prob = float(torch.cat(pr_all).mean().item())
    return w, mean_loss, mean_prob


def _fit_kalman_alphas_lbfgs(
    ccas: Sequence[KneeCCA],
    B_tr: torch.Tensor,
    mu_b: torch.Tensor,
    reg: float = 1e-4,
) -> tuple[torch.Tensor, float]:
    """Learn multi-channel Gaussian precision weights alpha in [0, 1.5]^M minimizing 5-fold OOF Y_space MSE.

    Guarantees exact Bayes calibration:
      - Independent complementary encoders -> alpha_m ~ 1.0 (full precision on both!)
      - Identical duplicate encoders       -> sum(alpha_m) ~ 1.0 (zero double-counting!)
      - Pure-noise encoder                 -> alpha_m ~ 0.0 (zero variance inflation!)
    """
    M = len(ccas)
    dev = B_tr.device
    ky = int(B_tr.shape[1])
    if M == 1:
        return torch.ones(1, dtype=DTYPE64, device=dev), float(ccas[0].oof_mse)

    eye_y = torch.eye(ky, dtype=DTYPE64, device=dev)
    fold = ccas[0].fold
    # Precompute per-fold, per-channel precision matrices P_{f,m} [ky, ky] and natural obs E_{f,m} [n_f, ky]
    fold_data = []
    tot_n = 0
    for f in range(FOLDS):
        idx = torch.nonzero(fold == f).squeeze(1)
        bf_c = (B_tr[idx] - mu_b).to(dev, DTYPE64)
        tot_n += int(len(idx))
        Ps, Es = [], []
        for cca in ccas:
            Pf, Qf, rf = cca.left_folds[f]
            k_m = max(1, int((rf > 1e-3).sum().item()))
            Pf_d = Pf[:, :k_m].to(dev, DTYPE64)
            Qf_d = Qf[:, :k_m].to(dev, DTYPE64)
            rf_d = rf[:k_m].to(dev, DTYPE64)
            inv1mr2 = 1.0 / (1.0 - rf_d * rf_d).clamp_min(1e-6)
            Pm = (Qf_d * (rf_d * rf_d * inv1mr2)[None, :]) @ Qf_d.T
            Pm = 0.5 * (Pm + Pm.T)
            uf = (cca.A[idx].to(dev, DTYPE64) - cca.mu_a.to(dev, DTYPE64)) @ Pf_d
            Em = (uf * (rf_d * inv1mr2)[None, :]) @ Qf_d.T
            Ps.append(Pm)
            Es.append(Em)
        fold_data.append((bf_c, torch.stack(Ps, dim=0), torch.stack(Es, dim=0)))

    # Parameterize alpha_m = sigmoid(v_m) in (0, 1): no witness counts more than once (prevents OOD GP norm overshoot!)
    v = torch.zeros(M, dtype=DTYPE64, device=dev, requires_grad=True)
    opt = torch.optim.LBFGS([v], lr=1.0, max_iter=50, line_search_fn="strong_wolfe")

    def _closure():
        opt.zero_grad()
        a = torch.sigmoid(v)
        sse = torch.zeros((), dtype=DTYPE64, device=dev)
        for bf_c, Ps, Es in fold_data:
            P_tot = eye_y + torch.einsum("m,mij->ij", a, Ps)
            E_tot = torch.einsum("m,mnd->nd", a, Es)
            # y_hat_c = E_tot @ P_tot^{-1} = solve(P_tot, E_tot.T).T
            y_hat_c = torch.linalg.solve(P_tot, E_tot.T).T
            sse = sse + ((bf_c - y_hat_c) ** 2).sum()
        loss = sse / float(tot_n * ky) + float(reg) * (a * a).sum()
        loss.backward()
        return loss.detach()

    with torch.enable_grad():
        opt.step(_closure)

    a = torch.sigmoid(v.detach())
    with torch.no_grad():
        sse = 0.0
        for bf_c, Ps, Es in fold_data:
            P_tot = eye_y + torch.einsum("m,mij->ij", a, Ps)
            E_tot = torch.einsum("m,mnd->nd", a, Es)
            y_hat_c = torch.linalg.solve(P_tot, E_tot.T).T
            sse += float(((bf_c - y_hat_c) ** 2).sum().item())
        oof_mse = sse / float(tot_n * ky)
    return a, oof_mse


class StackedKneeCCA:
    """Multi-encoder / multi-view log-odds stacking + exact precision-summed Kalman update (stack.py + reads.py).

    Instead of gluing heterogeneous encoders (e.g. Boltz-2 + Protenix, or separate Pairformer layers/blocks)
    into one joint space with a single knee/ridge (where noisier views raise the noise floor and drown weaker
    directions of the strongest view), this fits one KneeCCA per view group into the shared 50k COATI Y_space:
      1. Learns convex OOF log-odds weights w_m in (0, 1] on 5-fold symmetric InfoNCE.
      2. Sums weighted log-odds tables S_bank = sum_m (w_m * temp_m) * match_scores_m for FullSoftDiv retrieval.
      3. Performs the exact multi-channel Gaussian precision-summed Kalman update around any bank state s0:
           P_post = h^{-2} I + sum_m w_m Q_m diag(r_m^2 / (1 - r_m^2)) Q_m^T
           y_post = s0 + sum_m (u_{x,m} - r_m * v_{s0,m}) @ K_m(h)
         which reduces identically to KneeCCA's exact Bayes Kalman step at M=1, w_1=1!
    """

    @torch.no_grad()
    def __init__(
        self,
        group_names: Sequence[str],
        x_spaces: Sequence[GenerativeSpace],
        y_space: GenerativeSpace,
        A_tr_list: Sequence[torch.Tensor],
        B_tr: torch.Tensor,
        allow_read_search: bool = True,
        cv_metric: str = "prob",
        seed: int = 3,
        pre_ccas: Optional[Sequence[KneeCCA]] = None,
        B_strangers_sp: Optional[torch.Tensor] = None,
        n_strangers: int = 2048,
    ):
        assert len(group_names) == len(x_spaces) == len(A_tr_list) >= 1
        dev = B_tr.device
        self.group_names = list(group_names)
        self.x_spaces = list(x_spaces)
        self.y_space = y_space
        self.n = int(B_tr.shape[0])
        self.ky = int(B_tr.shape[1])
        self.mu_b = B_tr.to(dev, DTYPE64).mean(0, keepdim=True)
        self.B = B_tr.to(dev, DTYPE64)

        if pre_ccas is not None:
            self.ccas = list(pre_ccas)
        else:
            self.ccas = [
                KneeCCA(
                    xs, y_space, A_m, B_tr,
                    y_exact_pop=True, allow_read_search=allow_read_search,
                    cv_metric=cv_metric, seed=seed,
                )
                for xs, A_m in zip(self.x_spaces, A_tr_list)
            ]

        # Sample real unpaired bank strangers (stack.py `far`) so InfoNCE does not saturate on small folds!
        B_far = None
        if B_strangers_sp is not None and len(B_strangers_sp) > 0:
            gen_s = torch.Generator().manual_seed(11)
            k_s = min(int(n_strangers), len(B_strangers_sp))
            s_idx = torch.randperm(len(B_strangers_sp), generator=gen_s)[:k_s]
            B_far = B_strangers_sp[s_idx].to(dev, DTYPE64)

        # Build aligned 5-fold OOF score tables [M, n_f, n_f] (+ [M, n_f, k_s] against bank strangers)
        self.probe = self.ccas[0].probe
        fold_tables = []
        fold_strangers = [] if B_far is not None else None
        self.alone_probs = {}
        for f in range(FOLDS):
            idx = self.probe[f]
            bf = self.B[idx]
            per_m = []
            per_far = []
            if B_far is not None:
                d2_far = torch.cdist(bf.float(), B_far.float(), p=2.0)
                far_self_mask = d2_far < 1e-3
            for cca in self.ccas:
                Pf, Qf, rf = cca.left_folds[f]
                Tf = float(cca.temp) * cca._gauss_table(cca.A[idx], bf, Pf, Qf, rf)
                per_m.append(Tf.float())
                if B_far is not None:
                    Sf = float(cca.temp) * cca._gauss_table(cca.A[idx], B_far, Pf, Qf, rf)
                    Sf = Sf.masked_fill(far_self_mask, -1e9)
                    per_far.append(Sf.float())
            fold_tables.append(torch.stack(per_m, dim=0))
            if B_far is not None:
                fold_strangers.append(torch.stack(per_far, dim=0))

        for m, name in enumerate(self.group_names):
            pr_m = []
            for f_i, T in enumerate(fold_tables):
                if fold_strangers is not None:
                    d = T[m].double().diagonal()
                    r = torch.logsumexp(torch.cat([T[m].double(), fold_strangers[f_i][m].double()], dim=1), dim=1)
                    c = torch.logsumexp(T[m].double(), dim=0)
                    pr_m.append(0.5 * ((d - r).exp() + (d - c).exp()))
                else:
                    pr_m.append(_contrastive_prob_and_loss(T[m])[1])
            self.alone_probs[name] = round(float(torch.cat(pr_m).mean().item()), 4)

        w, mean_loss, mean_prob = _fit_stack_weights_lbfgs(fold_tables, fold_strangers=fold_strangers)
        self.weights = w.float()  # [M] OOF InfoNCE bank log-odds weights
        self.oof_loss = mean_loss
        self.oof_prob = mean_prob

        # Learn exact precision weights alpha_m for multi-channel Kalman / posterior mean via 5-fold OOF Y_space MSE!
        a_kalman, oof_mse = _fit_kalman_alphas_lbfgs(self.ccas, self.B, self.mu_b)
        self.kalman_alphas = a_kalman.float()  # [M]
        self.oof_mse = oof_mse

        self.temp = 1.0
        self.bank_temp = 0.5
        self.bank_keff = float("nan")
        self.bank_oof_fve = float("nan")
        self._kalman_cache: dict[float, list[torch.Tensor]] = {}

        # Precompute global Bayes mean operators (h=1.0) for direct/linear predictions!
        self._K_mean = self._kalman_gains(1.0)

    @torch.no_grad()
    def _kalman_gains(self, h: float) -> list[torch.Tensor]:
        """Exact multi-channel precision-summed Kalman gain matrices K_m [k_m, ky] for local prior scale h."""
        h_key = round(float(h), 6)
        if h_key in self._kalman_cache:
            return self._kalman_cache[h_key]
        dev = self.kalman_alphas.device
        ky = self.ky
        P_post = (1.0 / (float(h) * float(h))) * torch.eye(ky, dtype=DTYPE64, device=dev)
        terms = []
        for m, cca in enumerate(self.ccas):
            am = float(self.kalman_alphas[m].item())
            Qd = cca.Q.to(dev, DTYPE64)
            rd = cca.r.to(dev, DTYPE64)
            inv1mr2 = 1.0 / (1.0 - rd * rd).clamp_min(1e-6)
            if am > 1e-6:
                P_post = P_post + am * ((Qd * (rd * rd * inv1mr2)[None, :]) @ Qd.T)
            terms.append((am, Qd, rd, inv1mr2))
        P_post = 0.5 * (P_post + P_post.T)
        gains = []
        for am, Qd, rd, inv1mr2 in terms:
            if am <= 1e-6:
                gains.append(torch.zeros((len(rd), ky), dtype=torch.float32, device=dev))
            else:
                rhs = am * (Qd * (rd * inv1mr2)[None, :])
                Km_T = torch.linalg.solve(P_post, rhs)
                gains.append(Km_T.T.float())
        self._kalman_cache[h_key] = gains
        return gains

    @torch.no_grad()
    def predict_y_space(self, X_sp_list: Sequence[torch.Tensor], mode: str = "mean") -> torch.Tensor:
        """Exact multi-channel Gaussian posterior mean E[y | x_1, ..., x_M] in Y_space (reads.py belief)."""
        dev = X_sp_list[0].device
        h_eff = 1.0 if mode == "mean" else 1.5
        gains = self._kalman_gains(h_eff)
        y_out = self.mu_b.float().to(dev).expand(len(X_sp_list[0]), -1).clone()
        for X_m, cca, Km in zip(X_sp_list, self.ccas, gains):
            u_m = (X_m.float() - cca.mu_a.float().to(dev)) @ cca.P.to(dev)
            y_out = y_out + u_m @ Km.to(dev)
        return y_out

    @torch.no_grad()
    def predict_coati(self, X_sp_list: Sequence[torch.Tensor], mode: str = "mean") -> torch.Tensor:
        return self.y_space.unmap_single_view(self.predict_y_space(X_sp_list, mode=mode))

    @torch.no_grad()
    def match_scores(self, X_sp_list: Sequence[torch.Tensor], B_bank_sp: torch.Tensor) -> torch.Tensor:
        """Weighted sum of log-odds tables S_bank = sum_m (w_m * temp_m) * match_scores_m."""
        S_tot = None
        for m, (X_m, cca) in enumerate(zip(X_sp_list, self.ccas)):
            wm = float(self.weights[m].item()) * float(cca.temp)
            if wm <= 1e-6:
                continue
            Sm = wm * cca.match_scores(X_m, B_bank_sp)
            S_tot = Sm if S_tot is None else (S_tot + Sm)
        return S_tot

    @torch.no_grad()
    def fit_bank_softmax_temp(
        self,
        B_bank_sp: torch.Tensor,
        grid: Sequence[float] = (0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.5, 0.7, 1.0, 1.5, 2.0),
        max_probe: int = 300,
    ) -> dict:
        """Calibrate stacked full-bank softmax temperature v via 5-fold OOF Y_space MSE."""
        if not getattr(self.ccas[0], "left_folds", None) or self.B is None:
            self.bank_temp = 0.3
            self.bank_keff = float("nan")
            self.bank_oof_fve = float("nan")
            return {"bank_temp": self.bank_temp, "bank_keff": self.bank_keff, "bank_oof_fve": self.bank_oof_fve}
        dev = self.weights.device
        B_sp = B_bank_sp.to(dev, torch.float32)
        err = np.zeros(len(grid), dtype=np.float64)
        keff_lists = [[] for _ in grid]
        den = 0.0
        for f in range(FOLDS):
            idx = self.probe[f][:max_probe]
            bf = self.B[idx].to(dev, torch.float32)
            den += float(((bf - self.mu_b.float().to(dev)) ** 2).sum().item())
            S_f = None
            for m, cca in enumerate(self.ccas):
                wm = float(self.weights[m].item()) * float(cca.temp)
                if wm <= 1e-6:
                    continue
                Pf, Qf, rf = cca.left_folds[f]
                k_m = max(1, int((rf > 1e-3).sum().item()))
                Pf_f = Pf[:, :k_m].to(dev, torch.float32)
                Qf_f = Qf[:, :k_m].to(dev, torch.float32)
                rf_d = rf[:k_m].double().to(dev)
                wt = (rf_d / (1.0 - rf_d * rf_d)).float()
                wu = (rf_d * rf_d / (1.0 - rf_d * rf_d)).float()
                af = cca.A[idx].to(dev, torch.float32)
                p = af @ Pf_f
                q = B_sp @ Qf_f
                Sm = wm * ((p * wt[None, :]) @ q.T - 0.5 * (q * q @ wu)[None, :])
                S_f = Sm if S_f is None else (S_f + Sm)
            for bi in range(0, len(bf), 64):
                Sb = S_f[bi : bi + 64]
                bfb = bf[bi : bi + 64]
                d2 = torch.cdist(bfb, B_sp, p=2.0)
                Sb = Sb.masked_fill(d2 < 1e-3, -1e9)
                for gi, v in enumerate(grid):
                    w = torch.softmax(float(v) * Sb, dim=1)
                    s0 = w @ B_sp
                    err[gi] += float(((s0 - bfb) ** 2).sum().item())
                    keff_lists[gi].append((1.0 / (w * w).sum(dim=1).clamp_min(1e-12)).cpu())
        best_i = int(np.argmin(err))
        self.bank_temp = float(grid[best_i])
        self.bank_keff = float(torch.cat(keff_lists[best_i]).median().item())
        self.bank_oof_fve = float(1.0 - err[best_i] / max(den, 1e-12))
        return {
            "bank_temp": round(self.bank_temp, 4),
            "bank_keff": round(self.bank_keff, 1),
            "bank_oof_fve": round(self.bank_oof_fve, 4),
        }

    @torch.no_grad()
    def bank_kalman_coati(
        self,
        X_sp_list: Sequence[torch.Tensor],
        B_bank_sp: torch.Tensor,
        base_mode: str = "fullsoft_div",
        top_k: int = 16,
        temp_scale: float = 1.0,
        exclude_mask: Optional[torch.Tensor] = None,
        member_ranks: Optional[Sequence[int]] = None,
        kalman_alpha: float = 0.3,
        kalman_mode: str = "bayes",
        softmax_temp: Optional[float] = None,
        min_keff: float = 0.0,
    ) -> torch.Tensor:
        """Stacked FullSoftDiv / BankKalman decoding with exact precision-summed multi-channel Bayes step."""
        dev = X_sp_list[0].device
        B_sp = B_bank_sp.to(dev, torch.float32)
        S = self.match_scores(X_sp_list, B_sp)
        if exclude_mask is not None:
            em = exclude_mask.to(dev, torch.bool)
            if em.shape[0] == S.shape[1] and int((~em).sum().item()) >= max(top_k, 16):
                S = S.masked_fill(em[None, :], -1e9)

        mu_b = self.mu_b.float().to(dev)
        u_list = [(X_m.float() - cca.mu_a.float().to(dev)) @ cca.P.to(dev) for X_m, cca in zip(X_sp_list, self.ccas)]
        gains = self._kalman_gains(float(kalman_alpha)) if (kalman_alpha > 0.0 and kalman_mode == "bayes") else None
        gains_lin = self._kalman_gains(1.0) if (kalman_alpha > 0.0 and kalman_mode != "bayes") else None

        def _kalman_from_s0(s0_t: torch.Tensor) -> torch.Tensor:
            if kalman_alpha <= 0.0:
                return self.y_space.unmap_single_view(s0_t)
            y_out = s0_t.clone()
            g_use = gains if gains is not None else gains_lin
            scale = 1.0 if gains is not None else float(kalman_alpha)
            for u_m, cca, Km in zip(u_list, self.ccas, g_use):
                v_s0 = (s0_t - mu_b) @ cca.Q.to(dev)
                r_m = cca.r.to(dev)
                y_out = y_out + scale * ((u_m - r_m[None, :] * v_s0) @ Km.to(dev))
            return self.y_space.unmap_single_view(y_out)

        v_use = float(softmax_temp) if softmax_temp is not None else (float(self.bank_temp) * float(temp_scale))
        if base_mode == "fullsoft_div":
            w = _softmax_with_min_keff(S, v_use, min_keff=min_keff)
            self.last_keff = float((1.0 / (w * w).sum(dim=1).clamp_min(1e-12)).median().item())
            s0 = w @ B_sp
            k_use = min(max(top_k, 16), len(B_sp))
            idx = S.topk(k_use, dim=1).indices
            ranks = [j for j in (member_ranks if member_ranks is not None else (0, 2, 5, 10)) if j < k_use]
            outs = [_kalman_from_s0(s0)]
            for j in ranks:
                outs.append(_kalman_from_s0(B_sp[idx[:, j]]))
            return torch.cat(outs, dim=0)
        if base_mode in ("fullsoft", "match_all"):
            w = _softmax_with_min_keff(S, v_use, min_keff=min_keff)
            self.last_keff = float((1.0 / (w * w).sum(dim=1).clamp_min(1e-12)).median().item())
            return _kalman_from_s0(w @ B_sp)
        if base_mode == "div16":
            k_use = min(max(top_k, 16), len(B_sp))
            idx = S.topk(k_use, dim=1).indices
            self.last_keff = float(k_use)
            ranks = [j for j in (member_ranks if member_ranks is not None else (0, 2, 5, 10)) if j < k_use]
            outs = [_kalman_from_s0(B_sp[idx].mean(dim=1))]
            for j in ranks:
                outs.append(_kalman_from_s0(B_sp[idx[:, j]]))
            return torch.cat(outs, dim=0)
        raise ValueError(f"Unknown StackedKneeCCA base_mode: {base_mode}")


# ---------------------------------------------------------------------------
# 6. PlaceAdapter (fin_one.py Point 96: One-Sided James-Stein Domain Alignment)
# ---------------------------------------------------------------------------

class PlaceAdapter:
    """One-sided James-Stein mean and spread alignment along a prior link's active directions.

    Adapted from stitch_general/code/fin_one.py `Place`: given pooled helper embeddings `X_old`
    and new target-pocket embeddings `X_new` in the shared space (e.g., `Slig_space`), shifts
    the mean and rescales the per-direction spread along orthonormal basis `W` using exact
    James-Stein shrinkage toward identity (`e=1` for mean, `e=2` for log-variance).
    """

    @torch.no_grad()
    def __init__(self, W_dirs: torch.Tensor, X_old: torch.Tensor, X_new: torch.Tensor):
        dev = X_new.device
        # Orthonormalize W_dirs via thin QR so W^T W = I_m cleanly
        Q_w, _ = torch.linalg.qr(W_dirs.to(dev, DTYPE64), mode="reduced")
        old_p = X_old.to(dev, DTYPE64) @ Q_w
        new_p = X_new.to(dev, DTYPE64) @ Q_w
        n = float(max(len(new_p), 2))
        old_mu = old_p.mean(0)
        old_sd = old_p.std(0).clamp_min(1e-6)
        old_var = old_p.var(0).clamp_min(1e-12)
        new_var = new_p.var(0).clamp_min(1e-12)
        m = (new_p.mean(0) - old_mu) / old_sd
        v = (new_var / old_var).log()
        m_js = m * max(0.0, 1.0 - 1.0 / max(n * float(m.square().mean().item()), 1e-12))
        v_js = v * max(0.0, 1.0 - 2.0 / max(n * float(v.square().mean().item()), 1e-12))
        self.W = Q_w.float()
        self.shift = (m_js * old_sd).float()
        self.gain_delta = ((-0.5 * v_js).exp() - 1.0).float()
        self.meta = {
            "place_dirs": int(Q_w.shape[1]),
            "place_m_rms": round(float(m_js.square().mean().sqrt().item()), 4),
            "place_v_rms": round(float(v_js.square().mean().sqrt().item()), 4),
        }

    @torch.no_grad()
    def __call__(self, X: torch.Tensor) -> torch.Tensor:
        dev = X.device
        W = self.W.to(dev)
        sh = self.shift.to(dev)[None, :]
        gd = self.gain_delta.to(dev)[None, :]
        p = X.float() @ W - sh
        return X.float() + (p * gd - sh) @ W.T

    def to(self, device: torch.device) -> "PlaceAdapter":
        self.W = self.W.to(device)
        self.shift = self.shift.to(device)
        self.gain_delta = self.gain_delta.to(device)
        return self


# ---------------------------------------------------------------------------
# 7. MultiRidgeCCA (fin_one.py Point 105 -> Exact Continuous Conditional-NLL Mixture)
# ---------------------------------------------------------------------------

class MultiRidgeCCA:
    """Zero-search convex multi-ridge Gaussian link mixture (fin_one.py Point 105) for generative decoding.

    Replaces greedy coordinate walk over a single (tx, cx, ty, cy) tuple (which can stall on saddles
    and saturates under discrete oof_prob at N >= 3,000) with ONE convex L-BFGS precision mixture:
      1. Computes closed-form variance-damped canonical links across a fixed grid of (cx, cy) ridges
         and both source metrics (raw covariance read=0 + equal-variance correlation read=1 when n < 10*kx),
         with exact 5-fold OOF monotone-shrunk correlations r_k.
      2. Optimizes nonnegative weights a_k >= 0 minimizing exact 5-fold OOF continuous Conditional-Gaussian NLL:
           L(a) = (1/2) * mean_f [ -logdet(I + sum_k a_k N_{y,k}^{(f)}) + (1/n_f) ||(B_f - Yhat_f(a)) L_f(a)||_F^2 ]
         which is 100% bank-free, zero-temperature, never saturates at N = 10,000+, and directly calibrates
         posterior precision (M, N_y) for exact Bayes-Kalman generative decoding:
           y_out = s0 + (I + h^2 N_y)^{-1} h^2 ( (x - mu_a) M - (s0 - mu_b) N_y ).
    """

    MIX_CX = (0.1, 1.0, 10.0, 100.0)
    MIX_CY = (0.1, 1.0, 10.0, 100.0)

    @torch.no_grad()
    def __init__(
        self,
        x_space: GenerativeSpace,
        y_space: GenerativeSpace,
        A_tr: torch.Tensor,
        B_tr: torch.Tensor,
        y_damping: str = "pop_knee",
        allow_read_search: bool = True,
        seed: int = 3,
        l1_reg: float = 1e-4,
        cx_grid: Optional[Sequence[float]] = None,
        cy_grid: Optional[Sequence[float]] = None,
        weight_mode: str = "joint_nll",
        B_strangers_sp: Optional[torch.Tensor] = None,
        n_strangers: int = 2048,
        simplex_weights: bool = True,
        use_tx_knee: bool = True,
        adaptive_rcap: bool = False,
        use_near: bool = False,
        near_k: int = 256,
        near_asked: int = 600,
        old_cov: Optional[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None,
        old_cov_betas: Sequence[float] = (0.0, 0.40, 0.80, 0.96, 1.0),
        return_oof_cache: bool = False,
    ):
        dev = A_tr.device
        self.x_space = x_space
        self.y_space = y_space
        self.y_damping = y_damping
        self.weight_mode = str(weight_mode)
        self.simplex_weights = bool(simplex_weights)
        self.use_tx_knee = bool(use_tx_knee)
        self.adaptive_rcap = bool(adaptive_rcap)
        self.use_near = bool(use_near)
        self.near_k = int(near_k)
        self.near_asked = int(near_asked)
        A = A_tr.to(dev, DTYPE64)
        B = B_tr.to(dev, DTYPE64)
        n, kx = A.shape
        ky = B.shape[1]
        self.n = n
        self.kx = kx
        self.ky = ky
        self.r_cap = min(0.995, math.sqrt(max(1.0 - 1.0 / float(max(n, 2)), 0.0))) if self.adaptive_rcap else 0.98
        self.mu_a = A.mean(0, keepdim=True)
        self.mu_b = B.mean(0, keepdim=True)

        fold = torch.from_numpy(np.random.default_rng(seed).permutation(n) % FOLDS).to(dev)
        sums = []
        for f in range(FOLDS):
            m = fold == f
            af, bf = A[m], B[m]
            nf = float(af.shape[0])
            sums.append((nf, af.sum(0), bf.sum(0), af.T @ af, bf.T @ bf, af.T @ bf))

        def _cov(fids):
            nt = sum(sums[f][0] for f in fids)
            sa = sum(sums[f][1] for f in fids) / nt
            sb = sum(sums[f][2] for f in fids) / nt
            aa = sum(sums[f][3] for f in fids) / nt - sa[:, None] * sa[None, :]
            bb = sum(sums[f][4] for f in fids) / nt - sb[:, None] * sb[None, :]
            ab = sum(sums[f][5] for f in fids) / nt - sa[:, None] * sb[None, :]
            return aa, bb, ab

        W_fold = torch.tensor([sums[f][0] for f in range(FOLDS)], dtype=DTYPE64, device=dev)
        W_fold /= W_fold.sum()
        C_tr = [_cov([h for h in range(FOLDS) if h != f]) for f in range(FOLDS)] + [_cov(range(FOLDS))]
        C_va = [_cov([f]) for f in range(FOLDS)]

        if old_cov is not None:
            Cxx_o, Cyy_o, Cxy_o = (c.to(dev, DTYPE64) for c in old_cov)
            betas = tuple(float(b) for b in old_cov_betas)
        else:
            Cxx_o = Cyy_o = Cxy_o = None
            betas = (0.0,)

        gen = torch.Generator().manual_seed(7)
        probe = []
        for f in range(FOLDS):
            idx = torch.nonzero(fold == f).squeeze(1)
            if len(idx) > 1024:
                idx = idx[torch.randperm(len(idx), generator=gen)[:1024].to(dev)]
            probe.append(idx)

        reads_to_try = list(range(len(x_space.reads))) if (allow_read_search and len(x_space.reads) > 1 and n < 10 * kx) else [0]
        txs = (1.0, INF) if self.use_tx_knee else (INF,)
        cxs = tuple(float(c) for c in (cx_grid if cx_grid is not None else self.MIX_CX))
        cys = tuple(float(c) for c in (cy_grid if cy_grid is not None else (self.MIX_CY if y_damping in ("pop_knee", "sample") else (0.0,))))

        # Precompute per-(fold, read_x, tx, b_old) principal span of variance-damped X once (fast!)
        span_cache: dict[tuple[int, int, float, float], tuple[torch.Tensor, torch.Tensor]] = {}
        for r_idx in reads_to_try:
            var, R = x_space.reads[r_idx]
            R_d = R.to(dev, DTYPE64) if R is not None else None
            for tx in txs:
                k_vec = _knee(var.to(dev, DTYPE64), tx, n)
                for b_old in betas:
                    if b_old >= 1.0 - 1e-12:
                        # Pure prior directions (independent of fold f -> compute ONCE and share across all folds!)
                        Ct = Cxx_o if R_d is None else (R_d.T @ Cxx_o @ R_d)
                        M_mat = k_vec[:, None] * Ct * k_vec[None, :]
                        M_mat = 0.5 * (M_mat + M_mat.T)
                        e, V = torch.linalg.eigh(M_mat)
                        keep = e > 1e-9 * e[-1].clamp_min(1e-30)
                        G = k_vec[:, None] * V[:, keep]
                        G_out = G if R_d is None else (R_d @ G)
                        for f in range(FOLDS + 1):
                            span_cache[(f, r_idx, tx, b_old)] = (G_out, e[keep])
                        continue
                    for f in range(FOLDS + 1):
                        Cxx_base = C_tr[f][0]
                        Cxx = ((1.0 - b_old) * Cxx_base + b_old * Cxx_o) if b_old > 0.0 else Cxx_base
                        idx_tr = torch.nonzero(fold != f).squeeze(1) if f < FOLDS else None
                        n_sub = len(idx_tr) if idx_tr is not None else n
                        if b_old > 0.0 or n_sub >= 0.7 * len(k_vec):
                            Ct = Cxx if R_d is None else (R_d.T @ Cxx @ R_d)
                            M_mat = k_vec[:, None] * Ct * k_vec[None, :]
                            M_mat = 0.5 * (M_mat + M_mat.T)
                            e, V = torch.linalg.eigh(M_mat)
                            keep = e > 1e-9 * e[-1].clamp_min(1e-30)
                            G = k_vec[:, None] * V[:, keep]
                        else:
                            X_sub = A if idx_tr is None else A[idx_tr]
                            Z = (X_sub - X_sub.mean(0, keepdim=True)) / math.sqrt(float(len(X_sub)))
                            Z = (Z if R_d is None else Z @ R_d) * k_vec[None, :]
                            G_row = 0.5 * (Z @ Z.T + (Z @ Z.T).T)
                            e, U = torch.linalg.eigh(G_row)
                            keep = e > 1e-9 * e[-1].clamp_min(1e-30)
                            G = k_vec[:, None] * (Z.T @ (U[:, keep] / e[keep].sqrt()[None, :]))
                        G_out = G if R_d is None else (R_d @ G)
                        span_cache[(f, r_idx, tx, b_old)] = (G_out, e[keep])

        # Precompute Y-side whitening basis:
        # - 'exact'    : identity (un-damped population C_yy = I)
        # - 'pop_knee' : diagonal smooth knee on 50k population variances (zero hard dim cutoff)
        # - 'sample'   : smooth knee on paired C_yy (zero hard dim cutoff + finite-sample C_yy/C_xy error cancellation, Point 135)
        var_y = y_space.reads[0][0].to(dev, DTYPE64)
        ky_knee = _knee(var_y, INF, n)
        ey_knee = ky_knee * ky_knee
        ey_mean = float(ey_knee.mean().item())
        gy_map: dict[float, torch.Tensor] = {}
        span_y_cache: dict[tuple[int, float], tuple[torch.Tensor, torch.Tensor]] = {}
        if y_damping == "sample":
            for b_old in betas:
                for f in range(FOLDS + 1):
                    Cyy = ((1.0 - b_old) * C_tr[f][1] + b_old * Cyy_o) if b_old > 0.0 else C_tr[f][1]
                    My = ky_knee[:, None] * Cyy * ky_knee[None, :]
                    My = 0.5 * (My + My.T)
                    ey, Vy = torch.linalg.eigh(My)
                    keep_y = ey > 1e-9 * ey[-1].clamp_min(1e-30)
                    span_y_cache[(f, b_old)] = (ky_knee[:, None] * Vy[:, keep_y], ey[keep_y])
        else:
            for cy in cys:
                if y_damping == "exact":
                    gy_map[cy] = torch.ones(ky, dtype=DTYPE64, device=dev)
                else:
                    gy_map[cy] = ky_knee * (ey_knee + cy * ey_mean).clamp_min(1e-30).rsqrt()

        # Precompute G_span^T @ Cxy (and @ Gy_span if y_damping=='sample') once per (f, r_idx, tx, b_old)
        proj_xy_cache: dict[tuple[int, int, float, float], torch.Tensor] = {}
        for (f, r_idx, tx, b_old), (G_out, _) in span_cache.items():
            Cxy_m = ((1.0 - b_old) * C_tr[f][2] + b_old * Cxy_o) if b_old > 0.0 else C_tr[f][2]
            pxy = G_out.T @ Cxy_m  # [rx, ky]
            if y_damping == "sample":
                pxy = pxy @ span_y_cache[(f, b_old)][0]  # [rx, ry]
            proj_xy_cache[(f, r_idx, tx, b_old)] = pxy

        def _dirs(f: int, r_idx: int, tx: float, b_old: float, cx: float, cy: float):
            G_out, e_x = span_cache[(f, r_idx, tx, b_old)]
            tr_x = float(e_x.sum().item()) / float(kx)
            gx = (e_x + cx * tr_x).clamp_min(1e-30).rsqrt()
            if y_damping == "sample":
                Gy_out, e_y = span_y_cache[(f, b_old)]
                tr_y = float(e_y.sum().item()) / float(ky)
                gy = (e_y + cy * tr_y).clamp_min(1e-30).rsqrt()
            else:
                Gy_out = None
                gy = gy_map[cy]
            K = gx[:, None] * proj_xy_cache[(f, r_idx, tx, b_old)] * gy[None, :]  # [rx, ry]
            Gt = 0.5 * (K.T @ K + (K.T @ K).T)  # [ry, ry] (<= 256 x 256!)
            ev, V = torch.linalg.eigh(Gt)
            keep = ev > 1e-7 * ev[-1].clamp_min(1e-30)
            ev = ev[keep].flip(0)
            V = V[:, keep].flip(1)
            s = ev.clamp_min(1e-30).sqrt()
            U = (K @ V) / s[None, :]
            P = G_out @ (gx[:, None] * U)
            Q = (Gy_out @ (gy[:, None] * V)) if Gy_out is not None else (gy[:, None] * V)
            P = P / P.norm(dim=0, keepdim=True).clamp_min(1e-12)
            Q = Q / Q.norm(dim=0, keepdim=True).clamp_min(1e-12)
            return P, Q

        # Optional unpaired target strangers for unsaturating joint symmetric InfoNCE NLL (fin_one.py `lost`)
        B_far = None
        if self.weight_mode == "joint_nll" and B_strangers_sp is not None and len(B_strangers_sp) > 0:
            gen_s = torch.Generator().manual_seed(11)
            k_s = min(int(n_strangers), len(B_strangers_sp))
            s_idx = torch.randperm(len(B_strangers_sp), generator=gen_s)[:k_s]
            B_far = (B_strangers_sp[s_idx].to(dev, DTYPE64) - self.mu_b)

        # Build all candidate (r_idx, tx, b_old, cx, cy) links with exact 5-fold OOF params
        specs = [(r_idx, tx, b_old, cx, cy) for r_idx in reads_to_try for tx in txs for b_old in betas for cx in cxs for cy in cys]
        n_cand = len(specs)
        fold_B = [(B[probe[f]] - self.mu_b) for f in range(FOLDS)]
        fold_A = [(A[probe[f]] - self.mu_a) for f in range(FOLDS)]
        fold_far_mask = []
        if B_far is not None:
            for f in range(FOLDS):
                d2_f = torch.cdist(fold_B[f].float(), B_far.float(), p=2.0)
                fold_far_mask.append(d2_f < 1e-3)
        fold_Ny = [[] for _ in range(FOLDS)]
        fold_E = [[] for _ in range(FOLDS)]
        fold_T_sq = [[] for _ in range(FOLDS)] if self.weight_mode == "joint_nll" else None
        fold_T_far = [[] for _ in range(FOLDS)] if (self.weight_mode == "joint_nll" and B_far is not None) else None
        cand_tot_own = []

        for r_idx, tx, b_old, cx, cy in specs:
            if b_old >= 1.0 - 1e-12:
                P0, Q0 = _dirs(0, r_idx, tx, b_old, cx, cy)
                dirs_f = [(P0, Q0) for _ in range(FOLDS)]
            else:
                dirs_f = [_dirs(f, r_idx, tx, b_old, cx, cy) for f in range(FOLDS)]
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
                rf = _pool_decreasing(v_f[2] / (v_f[0].clamp_min(0.0) * v_f[1].clamp_min(0.0)).clamp_min(1e-30).sqrt()).clamp(0.0, self.r_cap)
                mk = max(1, int((rf > 1e-3).sum().item()))
                rk = rf[:mk]
                Pf, Qf = P[:, :mk], Q[:, :mk]
                inv1mr2 = 1.0 / (1.0 - rk * rk).clamp_min(1e-6)
                Ny_fk = (Qf * (rk * rk * inv1mr2)[None, :]) @ Qf.T
                Ny_fk = 0.5 * (Ny_fk + Ny_fk.T)
                pf_a = fold_A[f] @ Pf
                E_fk = (pf_a * (rk * inv1mr2)[None, :]) @ Qf.T
                fold_Ny[f].append(Ny_fk)
                fold_E[f].append(E_fk)
                if self.weight_mode == "joint_nll":
                    wt = rk * inv1mr2
                    wu = rk * rk * inv1mr2
                    qf_b = fold_B[f] @ Qf
                    p_quad = 0.5 * ((pf_a * pf_a) @ wu)
                    q_quad = 0.5 * ((qf_b * qf_b) @ wu)
                    T_sq = (pf_a * wt[None, :]) @ qf_b.T - p_quad[:, None] - q_quad[None, :]
                    fold_T_sq[f].append(T_sq.float())
                    if B_far is not None:
                        qf_far = B_far @ Qf
                        q_far_quad = 0.5 * ((qf_far * qf_far) @ wu)
                        T_far = (pf_a * wt[None, :]) @ qf_far.T - p_quad[:, None] - q_far_quad[None, :]
                        fold_T_far[f].append(T_far.float())

        Ny_stack = [torch.stack(fold_Ny[f], dim=0) for f in range(FOLDS)]  # [K, ky, ky]
        E_stack = [torch.stack(fold_E[f], dim=0) for f in range(FOLDS)]    # [K, n_f, ky]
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

        # Solve ONE convex L-BFGS problem for nonnegative mixture weights!
        if self.weight_mode == "joint_nll":
            T_sq_stack = [torch.stack(fold_T_sq[f], dim=0) for f in range(FOLDS)]  # float32 (low VRAM at N=10k!)
            T_far_stack = [torch.stack(fold_T_far[f], dim=0) for f in range(FOLDS)] if B_far is not None else None
            v_param = torch.full((n_cand,), math.log(0.5 / float(n_cand)), dtype=DTYPE64, device=dev, requires_grad=True)
            opt = torch.optim.LBFGS([v_param], lr=1.0, max_iter=80, line_search_fn="strong_wolfe")

            def _joint_loss(w_vec: torch.Tensor) -> torch.Tensor:
                wf = w_vec.float()
                tot_l = torch.zeros((), dtype=DTYPE64, device=dev)
                for f in range(FOLDS):
                    S_sq = torch.einsum("k,kab->ab", wf, T_sq_stack[f]).double()
                    d_diag = S_sq.diagonal()
                    if T_far_stack is not None:
                        S_far = torch.einsum("k,kab->ab", wf, T_far_stack[f]).double().masked_fill(fold_far_mask[f], -1e9)
                        r_lse = torch.logsumexp(torch.cat([S_sq, S_far], dim=1), dim=1)
                    else:
                        r_lse = torch.logsumexp(S_sq, dim=1)
                    c_lse = torch.logsumexp(S_sq, dim=0)
                    tot_l = tot_l + (0.5 * (r_lse + c_lse) - d_diag).mean()
                return tot_l / float(FOLDS) + float(l1_reg) * w_vec.sum()

            def _closure():
                opt.zero_grad()
                w_vec = v_param.clamp(-20.0, 5.0).exp()
                loss = _joint_loss(w_vec)
                loss.backward()
                return loss.detach()

            with torch.enable_grad():
                opt.step(_closure)

            w_raw = v_param.detach().clamp(-20.0, 5.0).exp()
            self.oof_joint_loss = float(_joint_loss(w_raw).item())
            self.raw_w_sum = float(w_raw.sum().item())
            # Upper-only clamp (<= 1.0): prevents precision over-counting while preserving natural joint-NLL
            # temperature damping (raw_w_sum ~ 0.63-0.67) at N = 10,000+ instead of amplifying it upward!
            if self.simplex_weights and self.raw_w_sum > 1.0:
                a_opt = w_raw / max(self.raw_w_sum, 1e-12)
            else:
                a_opt = w_raw
        else:
            v_param = torch.full((n_cand,), math.log(1.0 / float(n_cand)), dtype=DTYPE64, device=dev, requires_grad=True)
            opt = torch.optim.LBFGS([v_param], lr=1.0, max_iter=60, line_search_fn="strong_wolfe")

            def _closure():
                opt.zero_grad()
                a_vec = v_param.clamp(-20.0, 4.0).exp()
                loss = _nll_loss(a_vec)
                loss.backward()
                return loss.detach()

            with torch.enable_grad():
                opt.step(_closure)

            a_opt = v_param.detach().clamp(-20.0, 4.0).exp()
            self.oof_joint_loss = float("nan")
            self.raw_w_sum = float(a_opt.sum().item())
            if self.simplex_weights and float(a_opt.sum().item()) > 1.0:
                a_opt = a_opt / a_opt.sum().clamp_min(1e-12)
        a_max = float(a_opt.max().item())
        keep_idx = [k for k in range(n_cand) if float(a_opt[k].item()) > 1e-3 * max(a_max, 1e-12)]
        if not keep_idx:
            keep_idx = [int(a_opt.argmax().item())]

        # Compute exact OOF NLL & OOF MSE under kept weights, and build final full-data (M, N_y)
        a_kept_full = torch.zeros_like(a_opt)
        for k in keep_idx:
            a_kept_full[k] = a_opt[k]
        oof_nll_val = float(_nll_loss(a_kept_full).item())
        sse_oof, n_oof = 0.0, 0
        E_res_list = []
        oof_Ny_out = []
        oof_E_out = []
        oof_Tsq_out = []
        oof_Tfar_out = []
        for f in range(FOLDS):
            Ny_f = torch.einsum("k,kij->ij", a_kept_full, Ny_stack[f])
            P_f = eye_y + 0.5 * (Ny_f + Ny_f.T) + 1e-6 * eye_y
            L_f = torch.linalg.cholesky(P_f)
            E_f = torch.einsum("k,knd->nd", a_kept_full, E_stack[f])
            Yhat_f = torch.cholesky_solve(E_f.T, L_f).T
            res_f = fold_B[f] - Yhat_f
            sse_oof += float(res_f.pow(2).sum().item())
            n_oof += int(res_f.shape[0])
            E_res_list.append(res_f)
            if return_oof_cache:
                oof_Ny_out.append(Ny_f.detach())
                oof_E_out.append(E_f.detach())
                if self.weight_mode == "joint_nll":
                    wf_k = a_kept_full.float()
                    oof_Tsq_out.append(torch.einsum("k,kab->ab", wf_k, T_sq_stack[f]).detach())
                    if T_far_stack is not None:
                        oof_Tfar_out.append(torch.einsum("k,kab->ab", wf_k, T_far_stack[f]).detach())
        if return_oof_cache:
            self._oof_cache = {
                "Ny": oof_Ny_out,
                "E": oof_E_out,
                "B": [fb.detach() for fb in fold_B],
                "T_sq": oof_Tsq_out,
                "T_far": oof_Tfar_out if oof_Tfar_out else None,
                "far_mask": fold_far_mask if fold_far_mask else None,
            }
        self.oof_cond_nll = oof_nll_val
        self.oof_mse = sse_oof / float(max(n_oof * ky, 1))
        self.oof_prob = float("nan")
        self.temp = 1.0

        # OOF residual covariance factor L_res_y for CenteredCondGauss compatibility
        E_all = torch.cat(E_res_list, dim=0)
        E_all_c = E_all - E_all.mean(0, keepdim=True)
        C_res = 0.5 * ((E_all_c.T @ E_all_c) / float(max(len(E_all_c) - 1, 1)))
        C_res = C_res + C_res.T
        reg_r = min(0.25, float(ky) / float(ky + n))
        C_res_s = (1.0 - reg_r) * C_res + reg_r * torch.diag(C_res.diagonal().clamp_min(1e-6))
        er, Vr = torch.linalg.eigh(0.5 * (C_res_s + C_res_s.T))
        self.L_res_y = ((Vr * er.clamp_min(0.0).sqrt()[None, :]) @ Vr.T).float()

        # Combine surviving full-data closed forms into ONE exact Gaussian link (M [kx, ky], N_y [ky, ky], F_x root of N_x)
        M_tot = torch.zeros((kx, ky), dtype=DTYPE64, device=dev)
        Ny_tot = torch.zeros((ky, ky), dtype=DTYPE64, device=dev)
        Fx_cols = []
        active_weights = []
        for k in keep_idx:
            ak = float(a_opt[k].item())
            r_idx, tx, b_old, cx, cy = specs[k]
            P_full, Q_full = _dirs(FOLDS, r_idx, tx, b_old, cx, cy)
            tot = cand_tot_own[k]
            r_full = _pool_decreasing(tot[2] / (tot[0].clamp_min(0.0) * tot[1].clamp_min(0.0)).clamp_min(1e-30).sqrt()).clamp(0.0, self.r_cap)
            mk = min(P_full.shape[1], max(1, int((r_full > 1e-3).sum().item())))
            rk = r_full[:mk]
            Pf, Qf = P_full[:, :mk], Q_full[:, :mk]
            inv1mr2 = 1.0 / (1.0 - rk * rk).clamp_min(1e-6)
            M_tot += ak * ((Pf * (rk * inv1mr2)[None, :]) @ Qf.T)
            Ny_tot += ak * ((Qf * (rk * rk * inv1mr2)[None, :]) @ Qf.T)
            if self.use_near:
                Fx_cols.append(Pf * (math.sqrt(ak) * rk * inv1mr2.sqrt())[None, :])
            w_rec = {"r": int(r_idx), "tx": ("inf" if tx == INF else tx), "cx": cx, "cy": cy, "a": round(ak, 4), "r1": round(float(rk[0].item()), 3)}
            if old_cov is not None:
                w_rec["b"] = b_old
            active_weights.append(w_rec)

        Ny_tot = 0.5 * (Ny_tot + Ny_tot.T)
        self.M = M_tot.float()        # [kx, ky]
        self.N_y = Ny_tot.float()     # [ky, ky] symmetric PSD
        self.active_weights = sorted(active_weights, key=lambda x: -x["a"])
        self.a_sum = float(sum(x["a"] for x in active_weights))
        # Precompute exact posterior linear map W_mean = M @ (I + N_y)^{-1}
        P_post = eye_y + Ny_tot + 1e-6 * eye_y
        self.W_mean = torch.linalg.solve(P_post, M_tot.T).T.float()  # [kx, ky]

        # Optional closed-form cross-fold local GP residual (`Near`, fin_v39.py Point 136):
        # 100% bank-free, softmax-free, training-free local nonlinear bending in the bridge's exact N_x Fisher metric!
        # Guard: requires n > 1.25 * kx (avoids simplex saturation when X_sp has rank n-1) AND uses strictly
        # fold-held-out Fisher metrics F_f (fitted ONLY on fold != f) during (v, noise) calibration -> zero leakage!
        self.near_enabled = False
        self.near_told = 0.0
        self.near_at = None
        self.near_root = None
        self.near_P = None
        self.near_E = None
        if self.use_near and Fx_cols and n > int(1.25 * kx):
            def _compact_root(cols: list[torch.Tensor]) -> torch.Tensor:
                F_cat = torch.cat(cols, dim=1)  # [kx, m_tot]
                # Exact thin SVD via tiny m_tot x m_tot Gram (or F_cat directly if compact)
                if F_cat.shape[1] <= 192:
                    return F_cat.float()
                U_f, s_f, _ = torch.linalg.svd(F_cat, full_matrices=False)
                keep_f = s_f > 1e-4 * s_f[0].clamp_min(1e-30)
                return (U_f[:, keep_f] * s_f[keep_f][None, :]).float()

            # 1) Exact 5-fold OOF linear residuals E_oof_all [n, ky] AND fold-held-out Fisher roots root_f
            A_c = A - self.mu_a
            B_c = B - self.mu_b
            E_oof_all = torch.zeros_like(B_c)
            Ny_f_all = [torch.zeros((ky, ky), dtype=DTYPE64, device=dev) for _ in range(FOLDS)]
            M_f_all = [torch.zeros((kx, ky), dtype=DTYPE64, device=dev) for _ in range(FOLDS)]
            Fx_f_cols = [[] for _ in range(FOLDS)]
            for k in keep_idx:
                ak = float(a_opt[k].item())
                r_idx, tx, b_old, cx, cy = specs[k]
                if b_old >= 1.0 - 1e-12:
                    P0, Q0 = _dirs(0, r_idx, tx, b_old, cx, cy)
                    dirs_f = [(P0, Q0) for _ in range(FOLDS)]
                else:
                    dirs_f = [_dirs(f, r_idx, tx, b_old, cx, cy) for f in range(FOLDS)]
                m_min = min(P.shape[1] for P, _ in dirs_f)
                dirs_f = [(P[:, :m_min], Q[:, :m_min]) for P, Q in dirs_f]
                tot = cand_tot_own[k]
                for f, ((P, Q), (Cxx, Cyy, Cxy)) in enumerate(zip(dirs_f, C_va)):
                    own_f = W_fold[f] * torch.stack([((Cxx @ P) * P).sum(0), ((Cyy @ Q) * Q).sum(0), ((Cxy @ Q) * P).sum(0)])
                    v_f = (tot - own_f) / (1.0 - W_fold[f])
                    rf = _pool_decreasing(v_f[2] / (v_f[0].clamp_min(0.0) * v_f[1].clamp_min(0.0)).clamp_min(1e-30).sqrt()).clamp(0.0, self.r_cap)
                    mk = max(1, int((rf > 1e-3).sum().item()))
                    rk = rf[:mk]
                    Pf, Qf = P[:, :mk], Q[:, :mk]
                    inv1mr2 = 1.0 / (1.0 - rk * rk).clamp_min(1e-6)
                    M_f_all[f] += ak * ((Pf * (rk * inv1mr2)[None, :]) @ Qf.T)
                    Ny_f_all[f] += ak * ((Qf * (rk * rk * inv1mr2)[None, :]) @ Qf.T)
                    Fx_f_cols[f].append(Pf * (math.sqrt(ak) * rk * inv1mr2.sqrt())[None, :])
            for f in range(FOLDS):
                idx_f = torch.nonzero(fold == f).squeeze(1)
                P_f = eye_y + 0.5 * (Ny_f_all[f] + Ny_f_all[f].T) + 1e-6 * eye_y
                L_f = torch.linalg.cholesky(P_f)
                W_f = torch.cholesky_solve(M_f_all[f].T, L_f).T
                E_oof_all[idx_f] = B_c[idx_f] - A_c[idx_f] @ W_f

            E_near = E_oof_all.float()  # [n, ky]
            A_cf = A_c.float()
            # 2) Strict cross-fold calibration using fold-held-out Fisher metric P_f = A_c @ root_f (ZERO metric leakage!)
            Vy_s = (y_space.V.double() * y_space.var.sqrt()[None, :]).float().to(dev)
            gen_q = torch.Generator().manual_seed(seed)
            n_ask = min(self.near_asked, n)
            q_idx = torch.randperm(n, generator=gen_q)[:n_ask].to(dev)
            many = min(self.near_k, int(min((fold != f).sum().item() for f in range(FOLDS))))
            far_list = []
            for f in range(FOLDS):
                qf = q_idx[fold[q_idx] == f]
                if len(qf) == 0:
                    continue
                root_f = _compact_root(Fx_f_cols[f])
                Pf_all = A_cf @ root_f  # [n, d_nx_f] computed strictly with fold-f-excluded metric!
                Pf_sq = Pf_all.square().sum(1)
                mask_same = (fold == f)
                for r in qf.split(32):
                    pr = Pf_all[r]
                    D = (pr.square().sum(1)[:, None] + Pf_sq[None, :] - 2.0 * pr @ Pf_all.T).clamp_min(0.0)
                    D = D.masked_fill(mask_same[None, :], float("inf"))
                    d_top, k_top = D.topk(many, dim=1, largest=False)
                    p_nb = Pf_all[k_top]
                    D_nb = torch.cdist(p_nb, p_nb, p=2.0).square()
                    far_list.append((r, d_top, k_top, D_nb))
            unit = float(torch.cat([d[:, 0] for _, d, _, _ in far_list]).median().item())
            unit = max(unit, 1e-6)
            v_grid = [unit * (4.0 ** p) for p in range(6)]
            noise_grid = [0.03, 0.3, 3.0, 30.0, 300.0]
            eye_k = torch.eye(many, dtype=torch.float32, device=dev)
            told_err: dict[tuple[float, float], float] = {}
            for r, d_top, k_top, D_nb in far_list:
                E_nb = E_near[k_top]  # [b, many, ky]
                E_true = E_near[r]
                for v_val in v_grid:
                    K_base = (-D_nb / (2.0 * v_val)).exp()
                    k_vec = (-d_top / (2.0 * v_val)).exp()[:, :, None]
                    for ns_val in noise_grid:
                        L_k = torch.linalg.cholesky(K_base + float(ns_val) * eye_k[None, :, :])
                        w_k = torch.cholesky_solve(k_vec, L_k)[:, :, 0]
                        pred_e = torch.einsum("nk,nkd->nd", w_k, E_nb)
                        miss = (E_true - pred_e) @ Vy_s.T
                        told_err[(v_val, ns_val)] = told_err.get((v_val, ns_val), 0.0) + float(miss.square().sum().item())
            zero_err = float(((E_near[q_idx] @ Vy_s.T).square().sum()).item())
            best_at = min(told_err, key=told_err.get)
            told_frac = 1.0 - told_err[best_at] / max(zero_err, 1e-12)
            self.near_told = float(told_frac)
            self.near_at = (float(best_at[0]), float(best_at[1]))
            if told_frac > 1e-4:
                root_x = _compact_root(Fx_cols)
                self.near_enabled = True
                self.near_root = root_x
                self.near_P = (A_cf @ root_x)
                self.near_E = E_near
                # Tighten L_res_y to post-Near strictly out-of-fold residuals!
                E_post_list = []
                v_b, ns_b = self.near_at
                for r, d_top, k_top, D_nb in far_list:
                    K_mat = (-D_nb / (2.0 * v_b)).exp() + float(ns_b) * eye_k[None, :, :]
                    w_k = torch.cholesky_solve((-d_top / (2.0 * v_b)).exp()[:, :, None], torch.linalg.cholesky(K_mat))[:, :, 0]
                    E_post_list.append((E_near[r] - torch.einsum("nk,nkd->nd", w_k, E_near[k_top])).double())
                Ep = torch.cat(E_post_list, dim=0)
                Ep_c = Ep - Ep.mean(0, keepdim=True)
                C_rp = 0.5 * ((Ep_c.T @ Ep_c) / float(max(len(Ep_c) - 1, 1)))
                C_rp = C_rp + C_rp.T
                C_rp_s = (1.0 - reg_r) * C_rp + reg_r * torch.diag(C_rp.diagonal().clamp_min(1e-6))
                erp, Vrp = torch.linalg.eigh(0.5 * (C_rp_s + C_rp_s.T))
                self.L_res_y = ((Vrp * erp.clamp_min(0.0).sqrt()[None, :]) @ Vrp.T).float()

    @torch.no_grad()
    def near_residual_y(self, X_sp: torch.Tensor) -> torch.Tensor:
        """Exact closed-form local GP residual correction in Y_space (returns 0 if Near auto-disabled)."""
        if not getattr(self, "near_enabled", False) or self.near_P is None:
            return torch.zeros((X_sp.shape[0], self.ky), dtype=torch.float32, device=X_sp.device)
        dev = X_sp.device
        mu_a = self.mu_a.float().to(dev)
        root_x = self.near_root.to(dev)
        P_nb_all = self.near_P.to(dev)
        E_nb_all = self.near_E.to(dev)
        v_val, ns_val = self.near_at
        many = min(self.near_k, len(P_nb_all))
        eye_k = torch.eye(many, dtype=torch.float32, device=dev)
        P_sq = P_nb_all.square().sum(1)
        outs = []
        Q_all = (X_sp.float() - mu_a) @ root_x
        for q in Q_all.split(32):
            D = (q.square().sum(1)[:, None] + P_sq[None, :] - 2.0 * q @ P_nb_all.T).clamp_min(0.0)
            d_top, k_top = D.topk(many, dim=1, largest=False)
            p_nb = P_nb_all[k_top]
            K_mat = (-torch.cdist(p_nb, p_nb, p=2.0).square() / (2.0 * v_val)).exp() + float(ns_val) * eye_k[None, :, :]
            w_k = torch.cholesky_solve((-d_top / (2.0 * v_val)).exp()[:, :, None], torch.linalg.cholesky(K_mat))[:, :, 0]
            outs.append(torch.einsum("nk,nkd->nd", w_k, E_nb_all[k_top]))
        return torch.cat(outs, dim=0)

    @torch.no_grad()
    def linear_map_in_space(self, mode: str = "mean") -> torch.Tensor:
        if mode == "mean":
            return self.W_mean
        # Un-shrunk gain2 equivalent: boost precision scale by 1.6x (smoothly lifts high-SNR directions toward 1)
        dev = self.N_y.device
        eye_y = torch.eye(self.ky, dtype=DTYPE64, device=dev)
        scale = 1.6 if mode == "gain2" else 1.0
        P_s = eye_y + scale * self.N_y.double() + 1e-6 * eye_y
        return torch.linalg.solve(P_s, (scale * self.M.double()).T).T.float()

    @torch.no_grad()
    def predict_y_space(self, X_sp: torch.Tensor, mode: str = "mean") -> torch.Tensor:
        dev = X_sp.device
        W = self.linear_map_in_space(mode).to(dev)
        y_lin = self.mu_b.float().to(dev) + (X_sp.float() - self.mu_a.float().to(dev)) @ W
        if getattr(self, "near_enabled", False):
            y_lin = y_lin + self.near_residual_y(X_sp)
        return y_lin

    @torch.no_grad()
    def predict_coati(self, X_sp: torch.Tensor, mode: str = "mean") -> torch.Tensor:
        return self.y_space.unmap_single_view(self.predict_y_space(X_sp, mode=mode))

    @torch.no_grad()
    def cond_gauss_coati(self, X_sp: torch.Tensor, beta: float = 0.85) -> torch.Tensor:
        dev = X_sp.device
        y_mean = self.predict_y_space(X_sp, mode="mean")
        L = self.L_res_y.to(dev)
        return self.y_space.unmap_single_view(y_mean + float(beta) * (torch.randn_like(y_mean) @ L))

    @torch.no_grad()
    def lead_kalman_coati(self, X_sp: torch.Tensor, Z_anc_raw: torch.Tensor, h: float = 0.60) -> torch.Tensor:
        """Exact closed-form multi-ridge Bayes-Kalman update anchored on folded lead Z_anc_raw (zero bank!)."""
        dev = X_sp.device
        mu_a = self.mu_a.float().to(dev)
        mu_b = self.mu_b.float().to(dev)
        M = self.M.double().to(dev)
        Ny = self.N_y.double().to(dev)
        s0 = self.y_space.transform([Z_anc_raw.to(self.y_space.axes.device)], apply_fresh=False).to(dev, DTYPE64)
        h2 = float(h) * float(h)
        eye_y = torch.eye(self.ky, dtype=DTYPE64, device=dev)
        P_h = eye_y + h2 * Ny + 1e-6 * eye_y
        rhs = h2 * (((X_sp.double() - mu_a.double()) @ M) - ((s0 - mu_b.double()) @ Ny))
        dy = torch.linalg.solve(P_h, rhs.T).T
        if getattr(self, "near_enabled", False):
            # Add local nonlinear residual smoothly weighted by local prior trust h^2 / (1 + h^2)
            dy = dy + (h2 / (1.0 + h2)) * self.near_residual_y(X_sp).double()
        return self.y_space.unmap_single_view((s0 + dy).float())

    @torch.no_grad()
    def diff_kalman_coati(self, X_opt_sp: torch.Tensor, X_anc_sp: torch.Tensor, h: float = 0.60) -> torch.Tensor:
        dev = X_opt_sp.device
        M = self.M.double().to(dev)
        Ny = self.N_y.double().to(dev)
        h2 = float(h) * float(h)
        eye_y = torch.eye(self.ky, dtype=DTYPE64, device=dev)
        P_h = eye_y + h2 * Ny + 1e-6 * eye_y
        rhs = h2 * ((X_opt_sp.double() - X_anc_sp.double()) @ M)
        dy_sp = torch.linalg.solve(P_h, rhs.T).T.float()
        V_s = (self.y_space.V.double() * self.y_space.var.sqrt()[None, :]).float().to(dev)
        return (dy_sp @ V_s.T) * float(self.y_space.size[0])

    @torch.no_grad()
    def operator_spectral_norm(self, mode: str = "mean") -> float:
        W_xy = self.linear_map_in_space(mode).double()
        Ax = self.x_space.axes.double().to(W_xy.device)
        Vy_s = (self.y_space.V.double() * self.y_space.var.sqrt()[None, :]).to(W_xy.device) * float(self.y_space.size[0])
        return float(torch.linalg.svdvals(Ax @ W_xy @ Vy_s.T)[0].item())


# ---------------------------------------------------------------------------
# 8. MultiRidgeStackedPrior (Exact Additive Precision: Multi-Protein Prior + Target Pocket)
# ---------------------------------------------------------------------------

class MultiRidgeStackedPrior:
    """Exact convex precision-addition fusion of a multi-protein foundation prior (`mr_prior` on universal
    3-layer `s_lig` with `old_cov` + `PlaceAdapter`) and a target-specific full-pocket `MultiRidgeCCA`
    (`mr_tgt`), implementing METHOD.md §2 ('Links add') for bank-free Bayesian generative decoding.
    """

    @torch.no_grad()
    def __init__(
        self,
        mr_prior: MultiRidgeCCA,
        mr_tgt: MultiRidgeCCA,
        l1_reg: float = 1e-4,
        simplex_weights: bool = True,
    ):
        assert hasattr(mr_prior, "_oof_cache") and hasattr(mr_tgt, "_oof_cache"), "Both children need return_oof_cache=True"
        self.mr_prior = mr_prior
        self.mr_tgt = mr_tgt
        self.y_space = mr_tgt.y_space
        self.ky = mr_tgt.ky
        self.mu_b = mr_tgt.mu_b.float()
        c_pr = mr_prior._oof_cache
        c_tg = mr_tgt._oof_cache
        dev = mr_tgt.N_y.device
        eye_y = torch.eye(self.ky, dtype=DTYPE64, device=dev)

        # Solve ONE 2-parameter convex joint_nll problem on strictly aligned 5-fold OOF log-odds tables!
        T_sq_pair = [torch.stack([c_pr["T_sq"][f].to(dev), c_tg["T_sq"][f].to(dev)], dim=0) for f in range(FOLDS)]
        has_far = (c_pr["T_far"] is not None) and (c_tg["T_far"] is not None)
        T_far_pair = [torch.stack([c_pr["T_far"][f].to(dev), c_tg["T_far"][f].to(dev)], dim=0) for f in range(FOLDS)] if has_far else None
        far_mask = [m.to(dev) for m in c_tg["far_mask"]] if has_far else None

        v_w = torch.tensor([math.log(0.5), math.log(0.5)], dtype=DTYPE64, device=dev, requires_grad=True)
        opt = torch.optim.LBFGS([v_w], lr=1.0, max_iter=60, line_search_fn="strong_wolfe")

        def _jloss(wv: torch.Tensor) -> torch.Tensor:
            wf = wv.float()
            tot_l = torch.zeros((), dtype=DTYPE64, device=dev)
            for f in range(FOLDS):
                S_sq = torch.einsum("k,kab->ab", wf, T_sq_pair[f]).double()
                d_diag = S_sq.diagonal()
                if T_far_pair is not None:
                    S_far = torch.einsum("k,kab->ab", wf, T_far_pair[f]).double().masked_fill(far_mask[f], -1e9)
                    r_lse = torch.logsumexp(torch.cat([S_sq, S_far], dim=1), dim=1)
                else:
                    r_lse = torch.logsumexp(S_sq, dim=1)
                c_lse = torch.logsumexp(S_sq, dim=0)
                tot_l = tot_l + (0.5 * (r_lse + c_lse) - d_diag).mean()
            return tot_l / float(FOLDS) + float(l1_reg) * wv.sum()

        def _cl():
            opt.zero_grad()
            loss = _jloss(v_w.clamp(-20.0, 4.0).exp())
            loss.backward()
            return loss.detach()

        with torch.enable_grad():
            opt.step(_cl)

        w_raw = v_w.detach().clamp(-20.0, 4.0).exp()
        self.oof_joint_loss = float(_jloss(w_raw).item())
        self.raw_w_sum = float(w_raw.sum().item())
        if simplex_weights and self.raw_w_sum > 1.0:
            w_opt = w_raw / self.raw_w_sum
        else:
            w_opt = w_raw
        self.w_prior = float(w_opt[0].item())
        self.w_tgt = float(w_opt[1].item())

        # Combined exact precision N_y and OOF residual covariance L_res_y
        Ny_comb = self.w_prior * mr_prior.N_y.double().to(dev) + self.w_tgt * mr_tgt.N_y.double().to(dev)
        self.N_y = (0.5 * (Ny_comb + Ny_comb.T)).float()

        sse_oof, n_oof = 0.0, 0
        E_res_list = []
        tot_nll = 0.0
        for f in range(FOLDS):
            Ny_f = self.w_prior * c_pr["Ny"][f].to(dev) + self.w_tgt * c_tg["Ny"][f].to(dev)
            P_f = eye_y + 0.5 * (Ny_f + Ny_f.T) + 1e-6 * eye_y
            L_f = torch.linalg.cholesky(P_f)
            E_f = self.w_prior * c_pr["E"][f].to(dev) + self.w_tgt * c_tg["E"][f].to(dev)
            Yhat_f = torch.cholesky_solve(E_f.T, L_f).T
            res_f = c_tg["B"][f].to(dev) - Yhat_f
            quad_f = (res_f @ L_f).pow(2).sum(dim=1).mean()
            logdet_f = 2.0 * L_f.diagonal().log().sum()
            tot_nll += float(0.5 * (quad_f - logdet_f).item())
            sse_oof += float(res_f.pow(2).sum().item())
            n_oof += int(res_f.shape[0])
            E_res_list.append(res_f)
        self.oof_cond_nll = tot_nll / float(FOLDS)
        self.oof_mse = sse_oof / float(max(n_oof * self.ky, 1))
        E_all = torch.cat(E_res_list, dim=0)
        E_all_c = E_all - E_all.mean(0, keepdim=True)
        C_res = 0.5 * ((E_all_c.T @ E_all_c) / float(max(len(E_all_c) - 1, 1)))
        C_res = C_res + C_res.T
        reg_r = min(0.25, float(self.ky) / float(self.ky + mr_tgt.n))
        C_res_s = (1.0 - reg_r) * C_res + reg_r * torch.diag(C_res.diagonal().clamp_min(1e-6))
        er, Vr = torch.linalg.eigh(0.5 * (C_res_s + C_res_s.T))
        self.L_res_y = ((Vr * er.clamp_min(0.0).sqrt()[None, :]) @ Vr.T).float()

        # Drop temporary OOF tables before saving
        mr_prior._oof_cache = None
        mr_tgt._oof_cache = None

    def _evidence(self, X_full: torch.Tensor, X_slig: torch.Tensor) -> torch.Tensor:
        dev = X_full.device
        E_tg = (X_full.double() - self.mr_tgt.mu_a.double().to(dev)) @ self.mr_tgt.M.double().to(dev)
        E_pr = (X_slig.double() - self.mr_prior.mu_a.double().to(dev)) @ self.mr_prior.M.double().to(dev)
        return self.w_tgt * E_tg + self.w_prior * E_pr

    @torch.no_grad()
    def predict_y_space(self, X_full: torch.Tensor, X_slig: torch.Tensor, mode: str = "mean") -> torch.Tensor:
        dev = X_full.device
        eye_y = torch.eye(self.ky, dtype=DTYPE64, device=dev)
        scale = 1.6 if mode == "gain2" else 1.0
        P_s = eye_y + scale * self.N_y.double().to(dev) + 1e-6 * eye_y
        E_tot = scale * self._evidence(X_full, X_slig)
        y_sp = self.mu_b.double().to(dev) + torch.linalg.solve(P_s, E_tot.T).T
        return y_sp.float()

    @torch.no_grad()
    def predict_coati(self, X_full: torch.Tensor, X_slig: torch.Tensor, mode: str = "mean") -> torch.Tensor:
        return self.y_space.unmap_single_view(self.predict_y_space(X_full, X_slig, mode=mode))

    @torch.no_grad()
    def cond_gauss_coati(self, X_full: torch.Tensor, X_slig: torch.Tensor, beta: float = 0.85) -> torch.Tensor:
        dev = X_full.device
        y_mean = self.predict_y_space(X_full, X_slig, mode="mean")
        L = self.L_res_y.to(dev)
        return self.y_space.unmap_single_view(y_mean + float(beta) * (torch.randn_like(y_mean) @ L))

    @torch.no_grad()
    def lead_kalman_coati(self, X_full: torch.Tensor, X_slig: torch.Tensor, Z_anc_raw: torch.Tensor, h: float = 0.60) -> torch.Tensor:
        dev = X_full.device
        Ny = self.N_y.double().to(dev)
        s0 = self.y_space.transform([Z_anc_raw.to(self.y_space.axes.device)], apply_fresh=False).to(dev, DTYPE64)
        h2 = float(h) * float(h)
        eye_y = torch.eye(self.ky, dtype=DTYPE64, device=dev)
        P_h = eye_y + h2 * Ny + 1e-6 * eye_y
        rhs = h2 * (self._evidence(X_full, X_slig) - ((s0 - self.mu_b.double().to(dev)) @ Ny))
        dy = torch.linalg.solve(P_h, rhs.T).T
        return self.y_space.unmap_single_view((s0 + dy).float())

    @torch.no_grad()
    def diff_kalman_coati(self, X_full_opt: torch.Tensor, X_slig_opt: torch.Tensor, X_full_anc: torch.Tensor, X_slig_anc: torch.Tensor, h: float = 0.60) -> torch.Tensor:
        dev = X_full_opt.device
        Ny = self.N_y.double().to(dev)
        h2 = float(h) * float(h)
        eye_y = torch.eye(self.ky, dtype=DTYPE64, device=dev)
        P_h = eye_y + h2 * Ny + 1e-6 * eye_y
        dE = self._evidence(X_full_opt, X_slig_opt) - self._evidence(X_full_anc, X_slig_anc)
        dy_sp = torch.linalg.solve(P_h, (h2 * dE).T).T.float()
        V_s = (self.y_space.V.double() * self.y_space.var.sqrt()[None, :]).float().to(dev)
        return (dy_sp @ V_s.T) * float(self.y_space.size[0])


class MultiTableMultiRidgeCCA:
    """Convex OOF cond_nll MultiRidgeCCA generalized to T separate source feature tables.

    Instead of gluing heterogeneous Pairformer depths or folding-model families into one shared
    PCA/CCA space (which forces one uniform scale and dilutes peak intermediate layers such as
    Boltz-2 L42 and Protenix L31 with noisier final layers L63/L47), each table t gets its own
    GenerativeSpace and contributes its variance-damped canonical candidates (r_idx, tx, cx, cy)
    to the exact same convex 5-fold OOF Conditional-Gaussian NLL L-BFGS precision mixture:
      N_y = sum_{t,k} a_{t,k} N_{y,t,k},   E(x) = sum_{t,k} a_{t,k} (x_t - mu_t) M_{t,k}.
    100% closed-form, bank-free, training-free, geometry-free, zero new hyperparameters.
    """

    MIX_CX = (0.1, 1.0, 10.0, 100.0)
    MIX_CY = (0.1, 1.0, 10.0, 100.0)

    @torch.no_grad()
    def __init__(
        self,
        table_names: Sequence[str],
        x_spaces: Sequence[GenerativeSpace],
        y_space: GenerativeSpace,
        As_tr: Sequence[torch.Tensor],
        B_tr: torch.Tensor,
        y_damping: str = "sample",
        allow_read_search: bool = True,
        seed: int = 3,
        l1_reg: float = 1e-4,
        cx_grid: Optional[Sequence[float]] = None,
        cy_grid: Optional[Sequence[float]] = None,
        simplex_weights: bool = False,
        use_tx_knee: bool = True,
        adaptive_rcap: bool = True,
    ):
        dev = B_tr.device
        self.table_names = [str(nm) for nm in table_names]
        self.x_spaces = list(x_spaces)
        self.y_space = y_space
        self.y_damping = str(y_damping)
        self.simplex_weights = bool(simplex_weights)
        self.use_tx_knee = bool(use_tx_knee)
        self.adaptive_rcap = bool(adaptive_rcap)
        B = B_tr.to(dev, DTYPE64)
        n, ky = B.shape
        self.n = n
        self.ky = ky
        self.r_cap = min(0.995, math.sqrt(max(1.0 - 1.0 / float(max(n, 2)), 0.0))) if self.adaptive_rcap else 0.98
        self.mu_b = B.mean(0, keepdim=True)

        fold = torch.from_numpy(np.random.default_rng(seed).permutation(n) % FOLDS).to(dev)
        W_fold = torch.tensor([float((fold == f).sum().item()) for f in range(FOLDS)], dtype=DTYPE64, device=dev)
        W_fold /= W_fold.sum()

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
        ey_knee = ky_knee * ky_knee
        ey_mean = float(ey_knee.mean().item())
        cxs = tuple(float(c) for c in (cx_grid if cx_grid is not None else self.MIX_CX))
        cys = tuple(float(c) for c in (cy_grid if cy_grid is not None else (self.MIX_CY if self.y_damping in ("pop_knee", "sample") else (0.0,))))
        gy_map: dict[float, torch.Tensor] = {}
        span_y_cache: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        if self.y_damping == "sample":
            for f in range(FOLDS + 1):
                My = ky_knee[:, None] * Cyy_tr[f] * ky_knee[None, :]
                My = 0.5 * (My + My.T)
                ey, Vy = torch.linalg.eigh(My)
                keep_y = ey > 1e-9 * ey[-1].clamp_min(1e-30)
                span_y_cache[f] = (ky_knee[:, None] * Vy[:, keep_y], ey[keep_y])
        else:
            for cy in cys:
                gy_map[cy] = torch.ones(ky, dtype=DTYPE64, device=dev) if self.y_damping == "exact" else ky_knee * (ey_knee + cy * ey_mean).clamp_min(1e-30).rsqrt()

        gen = torch.Generator().manual_seed(7)
        probe = []
        for f in range(FOLDS):
            idx = torch.nonzero(fold == f).squeeze(1)
            if len(idx) > 1024:
                idx = idx[torch.randperm(len(idx), generator=gen)[:1024].to(dev)]
            probe.append(idx)
        fold_B = [(B[probe[f]] - self.mu_b) for f in range(FOLDS)]
        txs = (1.0, INF) if self.use_tx_knee else (INF,)

        self.mu_as: list[torch.Tensor] = []
        fold_Ny = [[] for _ in range(FOLDS)]
        fold_E = [[] for _ in range(FOLDS)]
        specs = []
        cand_tot_own = []
        table_helpers = []

        for t_idx, (t_name, x_sp, A_tr_raw) in enumerate(zip(self.table_names, self.x_spaces, As_tr)):
            A = A_tr_raw.to(dev, DTYPE64)
            kx = A.shape[1]
            mu_a = A.mean(0, keepdim=True)
            self.mu_as.append(mu_a.float())

            a_sums = []
            for f in range(FOLDS):
                m = fold == f
                af, bf = A[m], B[m]
                a_sums.append((float(af.shape[0]), af.sum(0), bf.sum(0), af.T @ af, af.T @ bf))

            def _cov_x(fids, _as=a_sums):
                nt = sum(_as[f][0] for f in fids)
                sa = sum(_as[f][1] for f in fids) / nt
                sb = sum(_as[f][2] for f in fids) / nt
                aa = sum(_as[f][3] for f in fids) / nt - sa[:, None] * sa[None, :]
                ab = sum(_as[f][4] for f in fids) / nt - sa[:, None] * sb[None, :]
                return aa, ab

            Cx_tr = [_cov_x([h for h in range(FOLDS) if h != f]) for f in range(FOLDS)] + [_cov_x(range(FOLDS))]
            Cx_va = [_cov_x([f]) for f in range(FOLDS)]
            fold_A = [(A[probe[f]] - mu_a) for f in range(FOLDS)]
            reads_to_try = list(range(len(x_sp.reads))) if (allow_read_search and len(x_sp.reads) > 1 and n < 10 * kx) else [0]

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
                        pxy = G_out.T @ Cx_tr[f][1]
                        if self.y_damping == "sample":
                            pxy = pxy @ span_y_cache[f][0]
                        proj_xy[(f, r_idx, tx)] = pxy

            def _dirs_t(f: int, r_idx: int, tx: float, cx: float, cy: float, _sx=span_x, _pxy=proj_xy, _kx=kx):
                G_out, e_x = _sx[(f, r_idx, tx)]
                tr_x = float(e_x.sum().item()) / float(_kx)
                gx = (e_x + cx * tr_x).clamp_min(1e-30).rsqrt()
                if self.y_damping == "sample":
                    Gy_out, e_y = span_y_cache[f]
                    tr_y = float(e_y.sum().item()) / float(ky)
                    gy = (e_y + cy * tr_y).clamp_min(1e-30).rsqrt()
                else:
                    Gy_out = None
                    gy = gy_map[cy]
                K = gx[:, None] * _pxy[(f, r_idx, tx)] * gy[None, :]
                Gt = 0.5 * (K.T @ K + (K.T @ K).T)
                ev, V = torch.linalg.eigh(Gt)
                keep = ev > 1e-7 * ev[-1].clamp_min(1e-30)
                ev = ev[keep].flip(0)
                V = V[:, keep].flip(1)
                s = ev.clamp_min(1e-30).sqrt()
                U = (K @ V) / s[None, :]
                P = G_out @ (gx[:, None] * U)
                Q = (Gy_out @ (gy[:, None] * V)) if Gy_out is not None else (gy[:, None] * V)
                P = P / P.norm(dim=0, keepdim=True).clamp_min(1e-12)
                Q = Q / Q.norm(dim=0, keepdim=True).clamp_min(1e-12)
                return P, Q

            table_helpers.append((kx, _dirs_t))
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
        self.raw_w_sum = float(a_opt.sum().item())
        if self.simplex_weights and self.raw_w_sum > 1.0:
            a_opt = a_opt / a_opt.sum().clamp_min(1e-12)
        a_max = float(a_opt.max().item())
        keep_idx = [k for k in range(n_cand) if float(a_opt[k].item()) > 1e-3 * max(a_max, 1e-12)]
        if not keep_idx:
            keep_idx = [int(a_opt.argmax().item())]

        a_kept = torch.zeros_like(a_opt)
        for k in keep_idx:
            a_kept[k] = a_opt[k]
        self.oof_cond_nll = float(_nll_loss(a_kept).item())

        sse_oof, n_oof = 0.0, 0
        E_res_list = []
        for f in range(FOLDS):
            Ny_f = torch.einsum("k,kij->ij", a_kept, Ny_stack[f])
            L_f = torch.linalg.cholesky(eye_y + 0.5 * (Ny_f + Ny_f.T) + 1e-6 * eye_y)
            E_f = torch.einsum("k,knd->nd", a_kept, E_stack[f])
            res_f = fold_B[f] - torch.cholesky_solve(E_f.T, L_f).T
            sse_oof += float(res_f.pow(2).sum().item())
            n_oof += int(res_f.shape[0])
            E_res_list.append(res_f)
        self.oof_mse = sse_oof / float(max(n_oof * ky, 1))

        E_all = torch.cat(E_res_list, dim=0)
        E_all_c = E_all - E_all.mean(0, keepdim=True)
        C_res = 0.5 * ((E_all_c.T @ E_all_c) / float(max(len(E_all_c) - 1, 1)))
        C_res = C_res + C_res.T
        reg_r = min(0.25, float(ky) / float(ky + n))
        C_res_s = (1.0 - reg_r) * C_res + reg_r * torch.diag(C_res.diagonal().clamp_min(1e-6))
        er, Vr = torch.linalg.eigh(0.5 * (C_res_s + C_res_s.T))
        self.L_res_y = ((Vr * er.clamp_min(0.0).sqrt()[None, :]) @ Vr.T).float()

        M_list = [torch.zeros((kx, ky), dtype=DTYPE64, device=dev) for kx, _ in table_helpers]
        Ny_tot = torch.zeros((ky, ky), dtype=DTYPE64, device=dev)
        self.table_weights = {nm: 0.0 for nm in self.table_names}
        active_weights = []
        for k in keep_idx:
            ak = float(a_opt[k].item())
            t_idx, t_name, r_idx, tx, cx, cy = specs[k]
            self.table_weights[t_name] += ak
            _, _dirs_t = table_helpers[t_idx]
            P_full, Q_full = _dirs_t(FOLDS, r_idx, tx, cx, cy)
            tot = cand_tot_own[k]
            r_full = _pool_decreasing(
                tot[2] / (tot[0].clamp_min(0.0) * tot[1].clamp_min(0.0)).clamp_min(1e-30).sqrt()
            ).clamp(0.0, self.r_cap)
            mk = min(P_full.shape[1], max(1, int((r_full > 1e-3).sum().item())))
            rk = r_full[:mk]
            Pf, Qf = P_full[:, :mk], Q_full[:, :mk]
            inv1mr2 = 1.0 / (1.0 - rk * rk).clamp_min(1e-6)
            M_list[t_idx] += ak * ((Pf * (rk * inv1mr2)[None, :]) @ Qf.T)
            Ny_tot += ak * ((Qf * (rk * rk * inv1mr2)[None, :]) @ Qf.T)
            active_weights.append({
                "t": t_name, "r": int(r_idx), "tx": ("inf" if tx == INF else tx),
                "cx": cx, "cy": cy, "a": round(ak, 4), "r1": round(float(rk[0].item()), 3),
            })

        Ny_tot = 0.5 * (Ny_tot + Ny_tot.T)
        self.N_y = Ny_tot.float()
        self.M_list = [M.float() for M in M_list]
        P_post = eye_y + Ny_tot + 1e-6 * eye_y
        self.W_mean_list = [torch.linalg.solve(P_post, M.T).T.float() for M in M_list]
        self.active_weights = sorted(active_weights, key=lambda x: -x["a"])
        self.a_sum = float(sum(x["a"] for x in active_weights))
        self.table_weights = {k: round(v, 4) for k, v in self.table_weights.items()}

    @torch.no_grad()
    def predict_y_space(self, As_q: Sequence[torch.Tensor], mode: str = "mean") -> torch.Tensor:
        dev = As_q[0].device
        if mode == "mean":
            y_sp = self.mu_b.float().to(dev).expand(As_q[0].shape[0], -1).clone()
            for t_idx, Aq in enumerate(As_q):
                if self.table_weights[self.table_names[t_idx]] <= 0.0:
                    continue
                y_sp = y_sp + (Aq.float() - self.mu_as[t_idx].to(dev)) @ self.W_mean_list[t_idx].to(dev)
            return y_sp
        eye_y = torch.eye(self.ky, dtype=DTYPE64, device=dev)
        scale = 1.6 if mode == "gain2" else 1.0
        P_s = eye_y + scale * self.N_y.double().to(dev) + 1e-6 * eye_y
        E = torch.zeros((As_q[0].shape[0], self.ky), dtype=DTYPE64, device=dev)
        for t_idx, Aq in enumerate(As_q):
            if self.table_weights[self.table_names[t_idx]] <= 0.0:
                continue
            E = E + (Aq.double() - self.mu_as[t_idx].double().to(dev)) @ self.M_list[t_idx].double().to(dev)
        return (self.mu_b.double().to(dev) + torch.linalg.solve(P_s, (scale * E).T).T).float()

    @torch.no_grad()
    def predict_coati(self, As_q: Sequence[torch.Tensor], mode: str = "mean") -> torch.Tensor:
        return self.y_space.unmap_single_view(self.predict_y_space(As_q, mode=mode))

    @torch.no_grad()
    def operator_spectral_norm(self, mode: str = "mean") -> float:
        """Exact primal raw-to-raw spectral norm ||block_diag(Ax_t) @ W_xy @ Vy_s^T||_2, matching MultiRidgeCCA."""
        dev = self.N_y.device
        Vy_s = (self.y_space.V.double() * self.y_space.var.sqrt()[None, :]).to(dev) * float(self.y_space.size[0])
        if mode == "mean":
            W_list = [W.double().to(dev) for W in self.W_mean_list]
        else:
            eye_y = torch.eye(self.ky, dtype=DTYPE64, device=dev)
            scale = 1.6 if mode == "gain2" else 1.0
            P_s = eye_y + scale * self.N_y.double() + 1e-6 * eye_y
            W_list = [torch.linalg.solve(P_s, (scale * M.double()).T).T for M in self.M_list]
        blocks = [xs.axes.double().to(dev) @ W_t @ Vy_s.T for xs, W_t in zip(self.x_spaces, W_list)]
        W_primal = torch.cat(blocks, dim=0)
        return float(torch.linalg.svdvals(W_primal)[0].item())


# ---------------------------------------------------------------------------
# Diagnostic Telemetry Helper (NEVER used as a hard drop gate!)
# ---------------------------------------------------------------------------

@torch.no_grad()
def eval_coati_diagnostics(Z_hat: torch.Tensor, Z_val: torch.Tensor, mu_coati: torch.Tensor, U_val_ref: torch.Tensor) -> dict:
    dev = Z_val.device
    Zh = Z_hat.to(dev, torch.float32)
    Zv = Z_val.to(dev, torch.float32)
    mu = mu_coati.to(dev, torch.float32).reshape(1, -1)

    mse = float(((Zh - Zv) ** 2).mean().item())
    var = float(((Zv - Zv.mean(0, keepdim=True)) ** 2).mean().item())
    fve = 1.0 - mse / max(var, 1e-12)
    S = F.normalize(Zh - mu, dim=1) @ F.normalize(Zv - mu, dim=1).T
    ar = torch.arange(len(Zv), device=dev)
    r1 = float((S.argmax(1) == ar).float().mean().item())
    r5 = float((S.topk(min(5, len(Zv)), dim=1).indices == ar[:, None]).any(1).float().mean().item())
    pr_hat = participation_ratio(Zh)
    pr_real = participation_ratio(Zv)
    rel_norm = float((Zh - mu).norm(dim=1).mean().item() / max((Zv - mu).norm(dim=1).mean().item(), 1e-8))

    D = torch.cdist(U_val_ref.to(dev, torch.float32), U_val_ref.to(dev, torch.float32), p=2.0)
    D.fill_diagonal_(1e9)
    nn_j = D.topk(min(5, len(Zv) - 1), dim=1, largest=False).indices
    dZ_p = (Zh[:, None, :] - Zh[nn_j]).reshape(-1, Zv.shape[1])
    dZ_t = (Zv[:, None, :] - Zv[nn_j]).reshape(-1, Zv.shape[1])
    ld_cos = float(F.cosine_similarity(dZ_p, dZ_t, dim=1).mean().item())
    ld_l2 = float(((dZ_p - dZ_t).norm(dim=1) / dZ_t.norm(dim=1).clamp_min(1e-6)).mean().item())
    return {
        "val_fve": round(fve, 4),
        "val_r1": round(r1, 4),
        "val_r5": round(r5, 4),
        "val_pr": round(pr_hat, 1),
        "real_pr": round(pr_real, 1),
        "rel_norm": round(rel_norm, 3),
        "ld_cos": round(ld_cos, 4),
        "ld_rel_l2": round(ld_l2, 3),
    }

"""Oracle-Agnostic Folding-First Graph Optimizers & Published Baselines (v4.1).

Clean, parsimonious, head-to-head molecular optimizers under an identical black-box
folding-oracle budget (ZERO Vina dependency, ZERO neural retraining, 100% plug-and-play
across Boltz-2, Protenix-Tiny, Protenix-Base, and future folding models):

  1. `MolPAL-GP` (Graff et al., 2021): Active virtual screening over a zero-leakage drug-like
     library using our upgraded Count-Tanimoto + PhysRBF GP and Kriging Believer UCB batching.
  2. `GraphGA` (Jensen, 2019 — #1 PMO evolutionary baseline): Direct graph crossover + clean
     legal-graph mutation optimizing the folding oracle without a surrogate.
  3. `GPBO-GraphGA` (Tripp et al., 2021/2024 + Gray-Box Composite BO): Exact Gaussian Process
     with MinMax Count-Tanimoto kernel (via exact 3-level unary thermometer BLAS SGEMM) +
     physicochemical RBF cross-scaffold kernel + exact GLS constant prior mean (fixing rising-
     archive prior inflation). Multiplies predicted folding physics analytically by exact
     deterministic `medchem_multiplier(x)` and optimizes batch UCB via fast in-silico Graph GA
     + Kriging Believer diversity selection.
  4. `GPBO-Union` (v4.1 flagship): Scores BOTH ~1,000 de novo Graph GA offspring AND top-UCB
     unseen molecules from the clean library under the SAME GP + Kriging Believer, combining
     global scaffold hopping (MolPAL) with unconstrained de novo local/crossover optimization.
"""
from __future__ import annotations

import math
import random
import sys
from pathlib import Path

import numpy as np
from rdkit import Chem, DataStructs, rdBase
from rdkit.Chem import AllChem, Descriptors, rdMolDescriptors

rdBase.DisableLog("rdApp.*")

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
import chem_v4 as cv4


# ---------------------------------------------------------------------------
# Fast Exact Count-Tanimoto (MinMax) + PhysRBF Kernel & GLS-Mean GP
# ---------------------------------------------------------------------------

COUNT_CAP = 3  # Unary thermometer levels >=1, >=2, >=3 -> EXACT MinMax Tanimoto via BLAS SGEMM
N_BITS_R2 = 1024
N_BITS_R3 = 512
N_PHYS = 8

# Cached sparse thermometer on-bit indices + 8 normalized physicochemical descriptors
_FEAT_CACHE: dict[str, tuple[tuple[int, ...], tuple[int, ...], tuple[float, ...]]] = {}


def _get_mol_feats(smi: str) -> tuple[tuple[int, ...], tuple[int, ...], tuple[float, ...]]:
    cached = _FEAT_CACHE.get(smi)
    if cached is not None:
        return cached
    m = Chem.MolFromSmiles(smi)
    if m is None:
        feats = ((), (), (0.0,) * N_PHYS)
    else:
        c2 = AllChem.GetHashedMorganFingerprint(m, 2, nBits=N_BITS_R2).GetNonzeroElements()
        b2 = tuple(b * COUNT_CAP + k for b, cnt in c2.items() for k in range(min(cnt, COUNT_CAP)))
        c3 = AllChem.GetHashedMorganFingerprint(m, 3, nBits=N_BITS_R3).GetNonzeroElements()
        b3 = tuple(b * COUNT_CAP + k for b, cnt in c3.items() for k in range(min(cnt, COUNT_CAP)))
        phys = (
            float(Descriptors.MolWt(m)) / 500.0,
            float(Descriptors.MolLogP(m)) / 5.0,
            float(rdMolDescriptors.CalcTPSA(m)) / 140.0,
            float(rdMolDescriptors.CalcNumHBD(m)) / 5.0,
            float(rdMolDescriptors.CalcNumHBA(m)) / 10.0,
            float(rdMolDescriptors.CalcNumRotatableBonds(m)) / 10.0,
            float(rdMolDescriptors.CalcNumAromaticRings(m)) / 4.0,
            float(rdMolDescriptors.CalcFractionCSP3(m)),
        )
        feats = (b2, b3, phys)
    if len(_FEAT_CACHE) < 100000:
        _FEAT_CACHE[smi] = feats
    return feats


def featurize_smiles_batch(smiles_list: list[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (x2_thermo, x3_thermo, x_phys) for exact MinMax Count-Tanimoto + PhysRBF."""
    n = len(smiles_list)
    x2 = np.zeros((n, N_BITS_R2 * COUNT_CAP), dtype=np.float32)
    x3 = np.zeros((n, N_BITS_R3 * COUNT_CAP), dtype=np.float32)
    xp = np.zeros((n, N_PHYS), dtype=np.float64)
    for i, smi in enumerate(smiles_list):
        b2, b3, phys = _get_mol_feats(smi)
        if b2:
            x2[i, b2] = 1.0
        if b3:
            x3[i, b3] = 1.0
        xp[i] = phys
    return x2, x3, xp


def tanimoto_kernel_matrix(
    a2: np.ndarray,
    a3: np.ndarray,
    ap: np.ndarray,
    b2: np.ndarray,
    b3: np.ndarray,
    bp: np.ndarray,
    *,
    w2: float = 0.65,
    w_phys: float = 0.25,
    phys_ls: float = 1.2,
) -> np.ndarray:
    """Positive-definite exact MinMax Count-Tanimoto + physicochemical RBF kernel matrix."""
    dot2 = (a2 @ b2.T).astype(np.float64)
    sa2 = a2.sum(axis=1, dtype=np.float64)[:, None]
    sb2 = b2.sum(axis=1, dtype=np.float64)[None, :]
    k2 = dot2 / np.maximum(sa2 + sb2 - dot2, 1e-8)

    dot3 = (a3 @ b3.T).astype(np.float64)
    sa3 = a3.sum(axis=1, dtype=np.float64)[:, None]
    sb3 = b3.sum(axis=1, dtype=np.float64)[None, :]
    k3 = dot3 / np.maximum(sa3 + sb3 - dot3, 1e-8)

    k_tan = w2 * k2 + (1.0 - w2) * k3
    if w_phys <= 0.0:
        return k_tan
    # Vectorized squared Euclidean distance in normalized 8D descriptor space
    pa_sq = np.sum(ap * ap, axis=1, keepdims=True)
    pb_sq = np.sum(bp * bp, axis=1, keepdims=True).T
    sq_dist = np.maximum(pa_sq + pb_sq - 2.0 * (ap @ bp.T), 0.0)
    k_phys = np.exp(-0.5 * sq_dist / (phys_ls * phys_ls))
    return (1.0 - w_phys) * k_tan + w_phys * k_phys


class TanimotoGP:
    """Exact GP with MinMax Count-Tanimoto + PhysRBF kernel & exact GLS constant prior mean."""

    def __init__(self, w2: float = 0.65, w_phys: float = 0.25, phys_ls: float = 1.2):
        self.w2 = w2
        self.w_phys = w_phys
        self.phys_ls = phys_ls
        self.x2_tr: np.ndarray | None = None
        self.x3_tr: np.ndarray | None = None
        self.xp_tr: np.ndarray | None = None
        self.y_mean: float = 0.0
        self.y_std: float = 1.0
        self.m_hat: float = 0.0
        self.L: np.ndarray | None = None
        self.alpha: np.ndarray | None = None
        self.signal_var: float = 1.0
        self.noise_var: float = 0.08
        self.loo_r2: float = 0.0

    def fit(self, smiles: list[str], y: np.ndarray) -> "TanimotoGP":
        x2, x3, xp = featurize_smiles_batch(smiles)
        return self.fit_features(x2, x3, xp, y)

    def fit_features(
        self, x2: np.ndarray, x3: np.ndarray, xp: np.ndarray, y: np.ndarray
    ) -> "TanimotoGP":
        self.x2_tr = x2
        self.x3_tr = x3
        self.xp_tr = xp
        y = np.asarray(y, dtype=np.float64)
        self.y_mean = float(y.mean())
        self.y_std = float(y.std())
        if self.y_std < 1e-6:
            self.y_std = 1.0
        yn = (y - self.y_mean) / self.y_std
        n = len(yn)
        K_base = tanimoto_kernel_matrix(
            x2, x3, xp, x2, x3, xp, w2=self.w2, w_phys=self.w_phys, phys_ls=self.phys_ls
        )

        # Tune signal_var, noise_var, and exact GLS constant prior mean via profile LML
        best_lml = -1e18
        best_state = None
        eye = np.eye(n, dtype=np.float64)
        ones = np.ones(n, dtype=np.float64)
        for sig in (0.6, 1.0, 1.4):
            for n_ratio in (0.02, 0.05, 0.12, 0.25, 0.50):
                nv = sig * n_ratio
                try:
                    K = sig * K_base + (nv + 1e-6) * eye
                    L = np.linalg.cholesky(K)
                    k_inv_1 = np.linalg.solve(L.T, np.linalg.solve(L, ones))
                    k_inv_y = np.linalg.solve(L.T, np.linalg.solve(L, yn))
                    m_hat = float((ones @ k_inv_y) / max(float(ones @ k_inv_1), 1e-9))
                    yr = yn - m_hat
                    alpha = np.linalg.solve(L.T, np.linalg.solve(L, yr))
                    lml = (
                        -0.5 * float(yr @ alpha)
                        - float(np.sum(np.log(np.diag(L))))
                        - 0.5 * n * math.log(2.0 * math.pi)
                    )
                    if lml > best_lml:
                        best_lml = lml
                        best_state = (sig, nv, L, alpha, m_hat)
                except np.linalg.LinAlgError:
                    continue

        if best_state is None:
            K = K_base + 0.10 * eye
            L = np.linalg.cholesky(K)
            alpha = np.linalg.solve(L.T, np.linalg.solve(L, yn))
            self.signal_var, self.noise_var, self.L, self.alpha, self.m_hat = 1.0, 0.10, L, alpha, 0.0
        else:
            self.signal_var, self.noise_var, self.L, self.alpha, self.m_hat = best_state

        # Exact closed-form LOO-R^2 diagnostic
        try:
            Linv = np.linalg.solve(self.L, eye)
            Kinv_diag = np.sum(Linv * Linv, axis=0)
            loo_err = self.alpha / np.maximum(Kinv_diag, 1e-9)
            ss_res = float(np.sum(loo_err ** 2))
            ss_tot = float(np.sum((yn - yn.mean()) ** 2)) + 1e-9
            self.loo_r2 = round(1.0 - ss_res / ss_tot, 4)
        except Exception:
            self.loo_r2 = 0.0
        return self

    def predict_features(
        self, x2: np.ndarray, x3: np.ndarray, xp: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        assert self.x2_tr is not None and self.x3_tr is not None and self.xp_tr is not None
        assert self.L is not None and self.alpha is not None
        K_s = self.signal_var * tanimoto_kernel_matrix(
            x2, x3, xp, self.x2_tr, self.x3_tr, self.xp_tr,
            w2=self.w2, w_phys=self.w_phys, phys_ls=self.phys_ls,
        )
        mu_n = self.m_hat + (K_s @ self.alpha)
        v = np.linalg.solve(self.L, K_s.T)
        var_n = np.maximum(self.signal_var - np.sum(v * v, axis=0), 1e-8)
        mu = self.y_mean + self.y_std * mu_n
        std = self.y_std * np.sqrt(var_n)
        return mu, std

    def predict(self, smiles: list[str]) -> tuple[np.ndarray, np.ndarray]:
        x2, x3, xp = featurize_smiles_batch(smiles)
        return self.predict_features(x2, x3, xp)


class DualTanimotoGP:
    """v4.9 Gray-Box Composite Dual-Oracle GP (Astudillo & Frazier, ICML 2019).

    Fits two exact independent `TanimotoGP` surrogates over the Boltz-2 (`gp_bz`) and
    Protenix-Base (`gp_px`) structural physics surfaces sharing identical kernel features,
    then propagates posterior mean and variance analytically through the known consensus gate
    `f_bz * (gate_floor + (1 - gate_floor) * clip(f_px / px_scale, 0, 1))`.
    """

    def __init__(
        self,
        w2: float = 0.65,
        w_phys: float = 0.25,
        phys_ls: float = 1.2,
        gate_floor: float = 0.35,
        px_scale: float = 0.65,
    ):
        self.w2 = w2
        self.w_phys = w_phys
        self.phys_ls = phys_ls
        self.gate_floor = gate_floor
        self.px_scale = px_scale
        self.gp_bz = TanimotoGP(w2=w2, w_phys=w_phys, phys_ls=phys_ls)
        self.gp_px = TanimotoGP(w2=w2, w_phys=w_phys, phys_ls=phys_ls)
        self.x2_tr: np.ndarray | None = None
        self.x3_tr: np.ndarray | None = None
        self.xp_tr: np.ndarray | None = None
        self.y_std: float = 1.0
        self.signal_var: float = 1.0
        self.noise_var: float = 0.08
        self.loo_r2: float = 0.0

    def fit(self, smiles: list[str], y_bz: np.ndarray, y_px: np.ndarray, y_fused: np.ndarray | None = None) -> "DualTanimotoGP":
        x2, x3, xp = featurize_smiles_batch(smiles)
        self.x2_tr, self.x3_tr, self.xp_tr = x2, x3, xp
        y_bz = np.asarray(y_bz, dtype=np.float64)
        y_px = np.asarray(y_px, dtype=np.float64)
        self.gp_bz.fit_features(x2, x3, xp, y_bz)
        self.gp_px.fit_features(x2, x3, xp, y_px)
        self.signal_var = 0.5 * (self.gp_bz.signal_var + self.gp_px.signal_var)
        self.noise_var = 0.5 * (self.gp_bz.noise_var + self.gp_px.noise_var)
        y_ref = (
            np.asarray(y_fused, dtype=np.float64)
            if y_fused is not None else
            np.maximum(y_bz, 0.0) * (self.gate_floor + (1.0 - self.gate_floor) * np.clip(y_px / self.px_scale, 0.0, 1.0))
        )
        self.y_std = max(float(y_ref.std()), 1e-6)
        # Exact composite LOO-R^2 diagnostic
        try:
            n = len(smiles)
            eye = np.eye(n, dtype=np.float64)
            lbz = np.linalg.solve(self.gp_bz.L, eye)
            lpx = np.linalg.solve(self.gp_px.L, eye)
            loo_bz = self.gp_bz.y_mean + self.gp_bz.y_std * (
                (y_bz - self.gp_bz.y_mean) / self.gp_bz.y_std - self.gp_bz.alpha / np.maximum(np.sum(lbz * lbz, axis=0), 1e-9)
            )
            loo_px = self.gp_px.y_mean + self.gp_px.y_std * (
                (y_px - self.gp_px.y_mean) / self.gp_px.y_std - self.gp_px.alpha / np.maximum(np.sum(lpx * lpx, axis=0), 1e-9)
            )
            loo_comp = np.maximum(loo_bz, 0.0) * (self.gate_floor + (1.0 - self.gate_floor) * np.clip(loo_px / self.px_scale, 0.0, 1.0))
            ss_res = float(np.sum((y_ref - loo_comp) ** 2))
            ss_tot = float(np.sum((y_ref - y_ref.mean()) ** 2)) + 1e-9
            self.loo_r2 = round(1.0 - ss_res / ss_tot, 4)
        except Exception:
            self.loo_r2 = round(0.5 * (self.gp_bz.loo_r2 + self.gp_px.loo_r2), 4)
        return self

    def predict_features(
        self, x2: np.ndarray, x3: np.ndarray, xp: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Exact deterministic Monte Carlo composite posterior mean & std (Astudillo & Frazier, ICML 2019).

        Eliminates first-order Taylor / delta-method bias near `mu_bz ~ 0` and clipping boundaries by
        evaluating `max(B, 0) * (gate_floor + (1 - gate_floor) * clip(P / px_scale, 0, 1))` over a
        fixed antithetic normal sample grid `(Z1, Z2)` (`K = 128`, ~0.5 ms vectorized).
        """
        mu_bz, std_bz = self.gp_bz.predict_features(x2, x3, xp)
        mu_px, std_px = self.gp_px.predict_features(x2, x3, xp)
        if not hasattr(self, "_mc_z1"):
            rng_mc = np.random.default_rng(20261224)
            z1_h = rng_mc.standard_normal(64)
            z2_h = rng_mc.standard_normal(64)
            self._mc_z1 = np.concatenate([z1_h, -z1_h])[None, :]
            self._mc_z2 = np.concatenate([z2_h, -z2_h])[None, :]
        b_samp = np.maximum(mu_bz[:, None] + std_bz[:, None] * self._mc_z1, 0.0)
        p_samp = np.clip((mu_px[:, None] + std_px[:, None] * self._mc_z2) / self.px_scale, 0.0, 1.0)
        f_samp = b_samp * (self.gate_floor + (1.0 - self.gate_floor) * p_samp)
        mu_comp = f_samp.mean(axis=1)
        std_comp = np.maximum(f_samp.std(axis=1), 1e-6)
        return mu_comp, std_comp


def select_batch_kriging_believer(
    cand_smiles: list[str],
    cand_x2: np.ndarray,
    cand_x3: np.ndarray,
    cand_xp: np.ndarray,
    cand_mchem: np.ndarray,
    gp: TanimotoGP | DualTanimotoGP,
    batch_size: int,
    *,
    max_tanimoto: float = 0.72,
    beta_schedule: tuple[float, ...] = (0.25, 0.75, 1.25, 1.75, 2.50),
    preselected_feats: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
) -> list[str]:
    """Select diverse high-UCB batch using exact Kriging Believer variance fantasy updates.

    v4.10 fix: accepts `preselected_feats = (px2, px3, pxp)` (e.g., portfolio `global_picks`)
    so subsequent `local_picks` condition BOTH the Kriging Believer covariance matrix `K_aug`
    AND the Tanimoto diversity filter on already-picked batch members (preventing near-duplicates).
    """
    if not cand_smiles:
        return []
    n_c = len(cand_smiles)
    mu, std = gp.predict_features(cand_x2, cand_x3, cand_xp)

    chosen_idxs: list[int] = []
    chosen_x2: list[tuple[np.ndarray, float]] = []
    init_std = np.maximum(std, 1e-8)

    assert gp.x2_tr is not None and gp.x3_tr is not None and gp.xp_tr is not None
    aug_x2 = gp.x2_tr
    aug_x3 = gp.x3_tr
    aug_xp = gp.xp_tr
    # Precompute initial candidate-to-training variance BEFORE preselected conditioning
    K_base_tr = gp.signal_var * tanimoto_kernel_matrix(
        aug_x2, aug_x3, aug_xp, aug_x2, aug_x3, aug_xp,
        w2=gp.w2, w_phys=gp.w_phys, phys_ls=gp.phys_ls,
    )
    K_base_tr[np.diag_indices_from(K_base_tr)] += gp.noise_var + 1e-6
    K_sc_base = gp.signal_var * tanimoto_kernel_matrix(
        cand_x2, cand_x3, cand_xp, aug_x2, aug_x3, aug_xp,
        w2=gp.w2, w_phys=gp.w_phys, phys_ls=gp.phys_ls,
    )
    try:
        L_init = np.linalg.cholesky(K_base_tr)
        v0 = np.linalg.solve(L_init, K_sc_base.T)
        norm_var0 = np.maximum(gp.signal_var - np.sum(v0 * v0, axis=0), 1e-8)
    except np.linalg.LinAlgError:
        norm_var0 = np.full(n_c, max(gp.signal_var, 1e-6), dtype=np.float64)

    # Condition on any preselected batch members (e.g., global portfolio hops!)
    if preselected_feats is not None and len(preselected_feats[0]) > 0:
        px2, px3, pxp = preselected_feats
        aug_x2 = np.vstack([aug_x2, px2])
        aug_x3 = np.vstack([aug_x3, px3])
        aug_xp = np.vstack([aug_xp, pxp])
        for row_v in px2:
            chosen_x2.append((row_v, float(row_v.sum(dtype=np.float64))))
        K_aug = gp.signal_var * tanimoto_kernel_matrix(
            aug_x2, aug_x3, aug_xp, aug_x2, aug_x3, aug_xp,
            w2=gp.w2, w_phys=gp.w_phys, phys_ls=gp.phys_ls,
        )
        K_aug[np.diag_indices_from(K_aug)] += gp.noise_var + 1e-6
        K_sc = gp.signal_var * tanimoto_kernel_matrix(
            cand_x2, cand_x3, cand_xp, aug_x2, aug_x3, aug_xp,
            w2=gp.w2, w_phys=gp.w_phys, phys_ls=gp.phys_ls,
        )
        try:
            L_pre = np.linalg.cholesky(K_aug)
            v_pre = np.linalg.solve(L_pre, K_sc.T)
            norm_var_pre = np.maximum(gp.signal_var - np.sum(v_pre * v_pre, axis=0), 1e-8)
            cur_std = init_std * np.sqrt(np.clip(norm_var_pre / norm_var0, 0.0, 1.0))
        except np.linalg.LinAlgError:
            cur_std = init_std.copy()
    else:
        K_aug = K_base_tr
        K_sc = K_sc_base
        cur_std = init_std.copy()
    # Precompute row sums of cand_x2 once for fast diversity check
    cand_s2 = cand_x2.sum(axis=1, dtype=np.float64)

    for b_i in range(min(batch_size, n_c)):
        beta = beta_schedule[b_i % len(beta_schedule)]
        acq = np.maximum(mu + beta * cur_std, 0.0) * cand_mchem

        order = np.argsort(-acq)
        picked = -1
        for idx in order:
            idx_int = int(idx)
            if idx_int in chosen_idxs:
                continue
            if chosen_x2:
                c_vec = cand_x2[idx_int]
                c_sum = float(cand_s2[idx_int])
                too_close = False
                for px, ps in chosen_x2:
                    inter = float(np.dot(c_vec, px))
                    tan = inter / max(c_sum + ps - inter, 1e-8)
                    if tan >= max_tanimoto:
                        too_close = True
                        break
                if too_close:
                    continue
            picked = idx_int
            break

        if picked == -1:
            for idx in order:
                if int(idx) not in chosen_idxs:
                    picked = int(idx)
                    break
        if picked == -1:
            break

        chosen_idxs.append(picked)
        chosen_x2.append((cand_x2[picked], float(cand_s2[picked])))

        # Exact Kriging Believer variance update conditioned on observing `picked` (incremental!)
        if b_i + 1 < batch_size:
            p2 = cand_x2[picked:picked + 1]
            p3 = cand_x3[picked:picked + 1]
            pp = cand_xp[picked:picked + 1]
            k_new_old = K_sc[picked]  # ALREADY computed!
            k_cand_new = gp.signal_var * tanimoto_kernel_matrix(
                cand_x2, cand_x3, cand_xp, p2, p3, pp,
                w2=gp.w2, w_phys=gp.w_phys, phys_ls=gp.phys_ls,
            )
            n_old = K_aug.shape[0]
            K_next = np.empty((n_old + 1, n_old + 1), dtype=np.float64)
            K_next[:n_old, :n_old] = K_aug
            K_next[n_old, :n_old] = k_new_old
            K_next[:n_old, n_old] = k_new_old
            K_next[n_old, n_old] = gp.signal_var + gp.noise_var + 1e-6
            K_aug = K_next
            K_sc = np.hstack([K_sc, k_cand_new])
            try:
                L_aug = np.linalg.cholesky(K_aug)
                v = np.linalg.solve(L_aug, K_sc.T)
                norm_var = np.maximum(gp.signal_var - np.sum(v * v, axis=0), 1e-8)
                cur_std = init_std * np.sqrt(np.clip(norm_var / norm_var0, 0.0, 1.0))
            except np.linalg.LinAlgError:
                pass

    return [cand_smiles[i] for i in chosen_idxs]


# ---------------------------------------------------------------------------
# Optimizer 1: Published MolPAL-GP (Active Virtual Screening)
# ---------------------------------------------------------------------------

def propose_molpal_batch(
    evaluated: list[dict],
    library_smiles: list[str],
    lib_x2: np.ndarray,
    lib_x3: np.ndarray,
    lib_xp: np.ndarray,
    lib_mchem: np.ndarray,
    seen: set[str],
    batch_size: int,
    rng: random.Random,
) -> tuple[list[str], float]:
    """Select next batch from fixed clean drug-like library via GP + Kriging Believer."""
    tr_smis = [e["smi"] for e in evaluated]
    tr_y = np.array([e["fold_score"] for e in evaluated], dtype=np.float64)
    gp = TanimotoGP().fit(tr_smis, tr_y)

    avail = [i for i, s in enumerate(library_smiles) if s not in seen]
    if not avail:
        return [], gp.loo_r2
    a_idx = np.asarray(avail, dtype=np.int64)
    mu, std = gp.predict_features(lib_x2[a_idx], lib_x3[a_idx], lib_xp[a_idx])
    top_k = min(400, len(avail))
    opt_acq = np.maximum(mu + 2.5 * std, 0.0) * lib_mchem[a_idx]
    top_local = np.argpartition(-opt_acq, top_k - 1)[:top_k]
    sub_idx = a_idx[top_local]

    sub_smis = [library_smiles[int(i)] for i in sub_idx]
    chosen = select_batch_kriging_believer(
        sub_smis, lib_x2[sub_idx], lib_x3[sub_idx], lib_xp[sub_idx], lib_mchem[sub_idx],
        gp, batch_size, max_tanimoto=0.65,
    )
    return chosen, gp.loo_r2


# ---------------------------------------------------------------------------
# Optimizer 2: Published Jensen (2019) Graph GA (Directly on Folding Oracle)
# ---------------------------------------------------------------------------

def propose_graph_ga_batch(
    evaluated: list[dict],
    seen: set[str],
    batch_size: int,
    rng: random.Random,
    *,
    mating_pool_size: int = 16,
    crossover_prob: float = 0.55,
    mutation_after_crossover_prob: float = 0.50,
    max_atoms: int = 36,
) -> list[str]:
    """Textbook Jensen (2019) Graph GA directly proposing novel clean offspring."""
    ranked = sorted(evaluated, key=lambda e: e["total_score"], reverse=True)
    pool = ranked[: min(mating_pool_size, len(ranked))]
    scores = np.array([max(1e-4, e["total_score"]) for e in pool], dtype=np.float64)
    weights = scores / scores.sum()
    pool_smis = [e["smi"] for e in pool]

    chosen: list[str] = []
    chosen_fps = []
    local_seen = set(seen)
    attempts = 0
    max_attempts = batch_size * 40

    while len(chosen) < batch_size and attempts < max_attempts:
        attempts += 1
        cand = ""
        if len(pool_smis) >= 2 and rng.random() < crossover_prob:
            p1, p2 = rng.choices(pool_smis, weights=weights, k=2)
            if p1 != p2:
                cand = cv4.crossover_mols(p1, p2, rng, max_atoms=max_atoms, require_clean=True, max_sa=4.2)
                if cand and rng.random() < mutation_after_crossover_prob:
                    m_cand = cv4.mutate_mol(cand, rng, max_atoms=max_atoms, require_clean=True, n_steps=1, max_sa=4.2)
                    if m_cand:
                        cand = m_cand
        if not cand:
            p1 = rng.choices(pool_smis, weights=weights, k=1)[0]
            n_st = 1 if rng.random() < 0.70 else 2
            cand = cv4.mutate_mol(p1, rng, max_atoms=max_atoms, require_clean=True, n_steps=n_st, max_sa=4.2)

        if not cand or cand in local_seen:
            continue
        m = Chem.MolFromSmiles(cand)
        if m is None:
            continue
        fp = AllChem.GetMorganFingerprintAsBitVect(m, 2, nBits=2048)
        if chosen_fps and any(DataStructs.TanimotoSimilarity(fp, f) >= 0.80 for f in chosen_fps):
            continue
        local_seen.add(cand)
        chosen.append(cand)
        chosen_fps.append(fp)

    return chosen


# ---------------------------------------------------------------------------
# Optimizer 3 & 4: Gray-Box GP-BO + GraphGA (Pure De Novo & Union-Library)
# ---------------------------------------------------------------------------

def _pareto_parent_sets(evaluated: list[dict], k_each: int = 5) -> tuple[list[str], list[str], list[str]]:
    """Return `(top_fused, top_primary, top_aux_union)` parent lists across 2 or M active oracles.

    Prevents single-oracle parent-pool starvation: when entries carry `oracle_scores: dict[str, float]`
    (v4.15 multi-oracle search with Boltz-2 / Protenix / OpenFold3 / Chai-1 / Co-Folded GNINA), collects
    top elites per oracle cleanly while staying 100% backward compatible with `(bz_fold_score, pxt_fold_score)`.
    """
    top_fused = [e["smi"] for e in sorted(evaluated, key=lambda e: e["total_score"], reverse=True)[:k_each]]
    # Generalized M-oracle path (v4.15+): select Pareto parents from independent co-folding oracles only
    # (never let auxiliary docking/CNN scorers hijack co-folding Pareto parents!)
    if evaluated and isinstance(evaluated[0].get("oracle_scores"), dict):
        names = [nm for nm in evaluated[0]["oracle_scores"].keys() if nm != "cofold_gnina"]
        if len(names) >= 2:
            per_orc: list[list[str]] = []
            for nm in names:
                top_nm = [
                    e["smi"] for e in sorted(
                        evaluated,
                        key=lambda e: float((e.get("oracle_scores") or {}).get(nm, 0.0)) * float(e.get("m_chem", 1.0)),
                        reverse=True,
                    )[:k_each]
                ]
                per_orc.append(top_nm)
            top_a = per_orc[0]
            top_b = list(dict.fromkeys(s for lst in per_orc[1:] for s in lst))[: max(k_each, 2 * k_each)]
            return top_fused, top_a, top_b
    has_dual = all(e.get("bz_fold_score") is not None and e.get("pxt_fold_score") is not None for e in evaluated)
    if not has_dual:
        return top_fused, [], []
    top_bz = [
        e["smi"] for e in sorted(
            evaluated, key=lambda e: float(e["bz_fold_score"]) * float(e.get("m_chem", 1.0)), reverse=True
        )[:k_each]
    ]
    top_px = [
        e["smi"] for e in sorted(
            evaluated, key=lambda e: float(e["pxt_fold_score"]) * float(e.get("m_chem", 1.0)), reverse=True
        )[:k_each]
    ]
    return top_fused, top_bz, top_px


def _fit_gp_surrogate(
    evaluated: list[dict],
    *,
    composite_dual: bool = False,
    adaptive_dual: bool = False,
    gate_floor: float = 0.35,
) -> TanimotoGP | DualTanimotoGP:
    """Fit `TanimotoGP` or exact MC `DualTanimotoGP`, with optional LOO-based adaptive cold-start fallback (v4.11)."""
    tr_smis = [e["smi"] for e in evaluated]
    tr_y = np.array([e["fold_score"] for e in evaluated], dtype=np.float64)
    has_dual = all(e.get("bz_fold_score") is not None and e.get("pxt_fold_score") is not None for e in evaluated)
    if not (composite_dual and has_dual):
        return TanimotoGP().fit(tr_smis, tr_y)
    tr_bz = np.array([float(e["bz_fold_score"]) for e in evaluated], dtype=np.float64)
    tr_px = np.array([float(e["pxt_fold_score"]) for e in evaluated], dtype=np.float64)
    gp_dual = DualTanimotoGP(gate_floor=gate_floor).fit(tr_smis, tr_bz, tr_px, tr_y)
    if not adaptive_dual:
        return gp_dual
    gp_single = TanimotoGP().fit(tr_smis, tr_y)
    # Only activate factorized DualGP once Protenix has >=3 real pocket hits AND DualGP matches/beats 1-GP LOO-R^2
    if int(np.sum(tr_px >= 0.15)) >= 3 and gp_dual.loo_r2 >= gp_single.loo_r2 - 0.02:
        return gp_dual
    return gp_single


def _generate_ga_candidates(
    evaluated: list[dict],
    seen: set[str],
    gp: TanimotoGP | DualTanimotoGP,
    rng: random.Random,
    *,
    n_generations: int = 8,
    pop_size: int = 40,
    offspring_per_gen: int = 90,
    max_atoms: int = 36,
    beta_in_ga: float = 1.25,
    pareto_parents: bool = False,
) -> dict[str, float]:
    ranked = sorted(evaluated, key=lambda e: e["total_score"], reverse=True)
    if pareto_parents:
        top_f, top_bz, top_px = _pareto_parent_sets(evaluated, k_each=6)
        pop_smis = list(dict.fromkeys(top_f + top_px + top_bz + [e["smi"] for e in ranked[: min(pop_size // 2, len(ranked))]]))[:pop_size]
    else:
        top_f, top_bz, top_px = [e["smi"] for e in ranked[:6]], [], []
        pop_smis = [e["smi"] for e in ranked[: min(pop_size // 2, len(ranked))]]
    pop_set = set(pop_smis)
    rest = [e["smi"] for e in ranked if e["smi"] not in pop_set]
    if rest:
        rng.shuffle(rest)
        pop_smis.extend(rest[: max(0, pop_size - len(pop_smis))])

    cand_pool: dict[str, float] = {}
    local_seen = set(seen)

    def _register(smi: str) -> None:
        if smi and smi not in local_seen and smi not in cand_pool:
            mc = cv4.medchem_multiplier(smi)
            if mc >= 0.30:
                cand_pool[smi] = mc

    # 1) Dense local neighborhood around top real hits (v4.11: Pareto union of fused + Protenix + Boltz-2 champions!)
    if pareto_parents and top_bz and top_px:
        top_elites = list(dict.fromkeys(top_f[:4] + top_px[:3] + top_bz[:3]))[:8]
    else:
        top_elites = [e["smi"] for e in ranked[: min(6, len(ranked))]]
    for parent in top_elites:
        for _ in range(30):
            _register(cv4.mutate_mol(parent, rng, max_atoms=max_atoms, require_clean=True, n_steps=1, max_sa=4.1))
        for _ in range(18):
            _register(cv4.mutate_mol(parent, rng, max_atoms=max_atoms, require_clean=True, n_steps=2, max_sa=4.1))
    # v4.11: Explicit cross-oracle breeding (crossover top Boltz-2 pocket fits with top Protenix pocket fits!)
    if pareto_parents and top_bz and top_px:
        for _ in range(36):
            p1, p2 = rng.choice(top_bz[:4]), rng.choice(top_px[:4])
            if p1 != p2:
                xc = cv4.crossover_mols(p1, p2, rng, max_atoms=max_atoms, require_clean=True, max_sa=4.1)
                if xc:
                    _register(xc)
                    if rng.random() < 0.40:
                        _register(cv4.mutate_mol(xc, rng, max_atoms=max_atoms, require_clean=True, n_steps=1, max_sa=4.1))

    # 2) Multi-generation in-silico Graph GA maximizing Gray-Box GP-UCB
    cur_pop = list(dict.fromkeys(pop_smis))
    for _ in range(n_generations):
        gen_offspring = []
        for _ in range(offspring_per_gen):
            cand = ""
            if len(cur_pop) >= 2 and rng.random() < 0.55:
                p1, p2 = rng.sample(cur_pop, 2)
                cand = cv4.crossover_mols(p1, p2, rng, max_atoms=max_atoms, require_clean=True, max_sa=4.1)
                if cand and rng.random() < 0.45:
                    mc = cv4.mutate_mol(cand, rng, max_atoms=max_atoms, require_clean=True, n_steps=1, max_sa=4.1)
                    if mc:
                        cand = mc
            if not cand and cur_pop:
                p1 = rng.choice(cur_pop)
                cand = cv4.mutate_mol(
                    p1, rng, max_atoms=max_atoms, require_clean=True,
                    n_steps=(1 if rng.random() < 0.72 else 2), max_sa=4.1,
                )
            if cand and cand not in local_seen and cand not in cand_pool:
                mc_val = cv4.medchem_multiplier(cand)
                if mc_val >= 0.30:
                    cand_pool[cand] = mc_val
                    gen_offspring.append(cand)

        if not gen_offspring:
            continue
        eval_list = list(dict.fromkeys(cur_pop + gen_offspring))
        ex2, ex3, exp = featurize_smiles_batch(eval_list)
        mu, std = gp.predict_features(ex2, ex3, exp)
        mchems = np.array([cand_pool.get(s, cv4.medchem_multiplier(s)) for s in eval_list], dtype=np.float64)
        ucb = np.maximum(mu + beta_in_ga * std, 0.0) * mchems
        top_idx = np.argsort(-ucb)[:pop_size]
        cur_pop = [eval_list[int(i)] for i in top_idx]

    return cand_pool


def propose_gpbo_graphga_batch(
    evaluated: list[dict],
    seen: set[str],
    batch_size: int,
    rng: random.Random,
    *,
    n_generations: int = 8,
    pop_size: int = 40,
    offspring_per_gen: int = 90,
    max_atoms: int = 36,
    beta_in_ga: float = 1.25,
) -> tuple[list[str], float, int]:
    """Pure de novo GP-BO + GraphGA (zero external library proposals during active waves)."""
    tr_smis = [e["smi"] for e in evaluated]
    tr_y = np.array([e["fold_score"] for e in evaluated], dtype=np.float64)
    gp = TanimotoGP().fit(tr_smis, tr_y)

    cand_pool = _generate_ga_candidates(
        evaluated, seen, gp, rng,
        n_generations=n_generations, pop_size=pop_size,
        offspring_per_gen=offspring_per_gen, max_atoms=max_atoms, beta_in_ga=beta_in_ga,
    )
    if not cand_pool:
        return propose_graph_ga_batch(evaluated, seen, batch_size, rng, max_atoms=max_atoms), gp.loo_r2, 0

    all_cands = list(cand_pool.keys())
    all_mchem = np.array([cand_pool[s] for s in all_cands], dtype=np.float64)
    cx2, cx3, cxp = featurize_smiles_batch(all_cands)

    mu, std = gp.predict_features(cx2, cx3, cxp)
    opt_acq = np.maximum(mu + 2.5 * std, 0.0) * all_mchem
    top_k = min(400, len(all_cands))
    top_idx = np.argpartition(-opt_acq, top_k - 1)[:top_k]

    sub_smis = [all_cands[int(i)] for i in top_idx]
    chosen = select_batch_kriging_believer(
        sub_smis, cx2[top_idx], cx3[top_idx], cxp[top_idx], all_mchem[top_idx],
        gp, batch_size, max_tanimoto=0.72,
    )
    return chosen, gp.loo_r2, len(all_cands)


def propose_gpbo_union_batch(
    evaluated: list[dict],
    library_smiles: list[str],
    lib_x2: np.ndarray,
    lib_x3: np.ndarray,
    lib_xp: np.ndarray,
    lib_mchem: np.ndarray,
    seen: set[str],
    batch_size: int,
    rng: random.Random,
    *,
    n_generations: int = 8,
    pop_size: int = 40,
    offspring_per_gen: int = 90,
    max_atoms: int = 36,
    beta_in_ga: float = 1.25,
    lib_top_k: int = 220,
    use_brics: bool = False,
    brics_target: int = 260,
    n_global_min: int = 0,
    composite_dual: bool = False,
    adaptive_dual: bool = False,
    pareto_parents: bool = False,
    gate_floor: float = 0.35,
    rgroup_refine: bool = False,
) -> tuple[list[str], float, int]:
    """v4.1/v4.6/v4.9/v4.10/v4.11 Flagship: Unified GP-BO over de novo Graph GA (+ optional BRICS synthons) AND global library jumps.

    In every wave, the exact same Count-Tanimoto + PhysRBF GP compares novel Graph GA descendants,
    optional reaction-valid BRICS recombinations, and top-UCB unseen library scaffolds head-to-head
    via Kriging Believer. Setting `n_global_min > 0` (v4.6) reserves guaranteed global scaffold-hop
    slots conditioned directly into the local Kriging Believer step (v4.10 fix); setting
    `composite_dual=True` uses exact MC `DualTanimotoGP`, with optional LOO-based cold-start
    fallback (`adaptive_dual=True`) and multi-oracle Pareto parent breeding (`pareto_parents=True`) in v4.11.
    """
    gp = _fit_gp_surrogate(evaluated, composite_dual=composite_dual, adaptive_dual=adaptive_dual, gate_floor=gate_floor)

    # 1) De novo Graph GA candidates
    cand_pool = _generate_ga_candidates(
        evaluated, seen, gp, rng,
        n_generations=n_generations, pop_size=pop_size,
        offspring_per_gen=offspring_per_gen, max_atoms=max_atoms, beta_in_ga=beta_in_ga,
        pareto_parents=pareto_parents,
    )
    # Optional v4.6/v4.11 reaction-valid BRICS recombinations of Pareto elites + top library scaffolds
    if use_brics:
        if pareto_parents:
            tf, tb, tp = _pareto_parent_sets(evaluated, k_each=6)
            elite_smis = list(dict.fromkeys(tf + tp + tb))[:16]
        else:
            ranked = sorted(evaluated, key=lambda e: e["total_score"], reverse=True)
            elite_smis = [e["smi"] for e in ranked[: min(14, len(ranked))]]
        brics_cands = cv4.brics_recombine_pool(
            elite_smis, library_smiles, rng,
            n_target=brics_target, max_atoms=max_atoms, max_sa=3.4,
            require_clean=True, seen=seen,
        )
        for bsmi in brics_cands:
            if bsmi not in cand_pool and bsmi not in seen:
                mc_val = cv4.medchem_multiplier(bsmi)
                if mc_val >= 0.35:
                    cand_pool[bsmi] = mc_val
    ga_smis = list(cand_pool.keys())
    ga_mchem = np.array([cand_pool[s] for s in ga_smis], dtype=np.float64) if ga_smis else np.zeros(0)
    if ga_smis:
        gx2, gx3, gxp = featurize_smiles_batch(ga_smis)
        g_mu, g_std = gp.predict_features(gx2, gx3, gxp)
        g_opt = np.maximum(g_mu + 2.5 * g_std, 0.0) * ga_mchem
        gk = min(280, len(ga_smis))
        gi = np.argpartition(-g_opt, gk - 1)[:gk]
        ga_smis = [ga_smis[int(i)] for i in gi]
        gx2, gx3, gxp, ga_mchem = gx2[gi], gx3[gi], gxp[gi], ga_mchem[gi]
    else:
        gx2 = np.zeros((0, N_BITS_R2 * COUNT_CAP), dtype=np.float32)
        gx3 = np.zeros((0, N_BITS_R3 * COUNT_CAP), dtype=np.float32)
        gxp = np.zeros((0, N_PHYS), dtype=np.float64)

    # 2) Global library UCB candidates (excluding seen and already-present GA candidates)
    ga_set = set(ga_smis)
    avail = [i for i, s in enumerate(library_smiles) if s not in seen and s not in ga_set]
    if avail:
        a_idx = np.asarray(avail, dtype=np.int64)
        l_mu, l_std = gp.predict_features(lib_x2[a_idx], lib_x3[a_idx], lib_xp[a_idx])
        l_opt = np.maximum(l_mu + 2.5 * l_std, 0.0) * lib_mchem[a_idx]
        lk = min(lib_top_k, len(avail))
        li = a_idx[np.argpartition(-l_opt, lk - 1)[:lk]]
        lib_sub_smis = [library_smiles[int(i)] for i in li]
        union_smis = ga_smis + lib_sub_smis
        ux2 = np.vstack([gx2, lib_x2[li]])
        ux3 = np.vstack([gx3, lib_x3[li]])
        uxp = np.vstack([gxp, lib_xp[li]])
        umc = np.concatenate([ga_mchem, lib_mchem[li]])
    else:
        union_smis, ux2, ux3, uxp, umc = ga_smis, gx2, gx3, gxp, ga_mchem

    if not union_smis:
        return propose_graph_ga_batch(evaluated, seen, batch_size, rng, max_atoms=max_atoms), gp.loo_r2, 0

    global_picks: list[str] = []
    if n_global_min > 0 and avail:
        n_g = min(int(n_global_min), batch_size // 2, len(lib_sub_smis))
        if n_g > 0:
            global_picks = select_batch_kriging_believer(
                lib_sub_smis, lib_x2[li], lib_x3[li], lib_xp[li], lib_mchem[li],
                gp, n_g, max_tanimoto=0.60, beta_schedule=(1.25, 1.75, 2.25, 2.75),
            )

    rem_n = batch_size - len(global_picks)
    if rem_n <= 0:
        return global_picks[:batch_size], gp.loo_r2, len(cand_pool) + len(avail)

    if global_picks:
        gset = set(global_picks)
        g_idx = [i for i, s in enumerate(union_smis) if s in gset]
        pre_feats = (ux2[g_idx], ux3[g_idx], uxp[g_idx]) if g_idx else None
        keep = [i for i, s in enumerate(union_smis) if s not in gset]
        if keep:
            k_arr = np.asarray(keep, dtype=np.int64)
            u_smis = [union_smis[i] for i in keep]
            local_picks = select_batch_kriging_believer(
                u_smis, ux2[k_arr], ux3[k_arr], uxp[k_arr], umc[k_arr],
                gp, rem_n, max_tanimoto=0.70, preselected_feats=pre_feats,
            )
        else:
            local_picks = []
        chosen = local_picks + global_picks
    else:
        chosen = select_batch_kriging_believer(
            union_smis, ux2, ux3, uxp, umc, gp, batch_size, max_tanimoto=0.70,
        )
    return chosen, gp.loo_r2, len(cand_pool) + len(avail)


# ---------------------------------------------------------------------------
# Optimizer 5: Reaction-Constrained Synthesizable BRICS-GPBO (SynFlowNet/f-RAG paradigm)
# ---------------------------------------------------------------------------

def propose_brics_gpbo_batch(
    evaluated: list[dict],
    library_smiles: list[str],
    lib_x2: np.ndarray,
    lib_x3: np.ndarray,
    lib_xp: np.ndarray,
    lib_mchem: np.ndarray,
    seen: set[str],
    batch_size: int,
    rng: random.Random,
    *,
    n_generations: int = 3,
    n_per_gen: int = 280,
    max_atoms: int = 36,
    max_sa: float = 3.3,
    beta_in_gen: float = 1.25,
    n_global_min: int = 0,
    composite_dual: bool = False,
    adaptive_dual: bool = False,
    pareto_parents: bool = False,
    gate_floor: float = 0.35,
    rgroup_refine: bool = False,
) -> tuple[list[str], float, int]:
    """Pure reaction-constrained BRICS fragment-assembly GP-BO (ZERO arbitrary atom mutations).

    Analogous to reaction-space synthesizable generators (SynFlowNet, SynFormer, f-RAG): every
    proposed candidate is either a whole commercially-available ZINC building block (`n_global_min`
    portfolio scaffold-hop slots conditioned into Kriging Believer in v4.10) or assembled strictly
    via Degen et al. BRICS synthetic rules from elite and ZINC synthons, ranked by exact
    Count-Tanimoto + PhysRBF GP or LOO-adaptive exact MC `DualTanimotoGP` (v4.11).
    """
    gp = _fit_gp_surrogate(evaluated, composite_dual=composite_dual, adaptive_dual=adaptive_dual, gate_floor=gate_floor)

    if pareto_parents:
        tf, tb, tp = _pareto_parent_sets(evaluated, k_each=6)
        cur_elites = list(dict.fromkeys(tf + tp + tb))[:18]
    else:
        ranked = sorted(evaluated, key=lambda e: e["total_score"], reverse=True)
        cur_elites = [e["smi"] for e in ranked[: min(16, len(ranked))]]
    # Also draw top-UCB unseen library scaffolds as diverse synthon donors & optional portfolio hops
    avail = [i for i, s in enumerate(library_smiles) if s not in seen]
    partner_pool = list(library_smiles)
    top_p = np.asarray([], dtype=np.int64)
    if avail:
        a_idx = np.asarray(avail, dtype=np.int64)
        l_mu, l_std = gp.predict_features(lib_x2[a_idx], lib_x3[a_idx], lib_xp[a_idx])
        l_opt = np.maximum(l_mu + 2.0 * l_std, 0.0) * lib_mchem[a_idx]
        top_p = a_idx[np.argpartition(-l_opt, min(180, len(avail)) - 1)[: min(180, len(avail))]]
        partner_pool = [library_smiles[int(i)] for i in top_p]

    cand_pool: dict[str, float] = {}
    local_seen = set(seen)
    for _ in range(n_generations):
        gen_smis = cv4.brics_recombine_pool(
            cur_elites, partner_pool, rng,
            n_target=n_per_gen, max_atoms=max_atoms, max_sa=max_sa,
            require_clean=True, seen=local_seen,
        )
        # v4.13 optional safe MedChem R-group / bioisostere decoration (ZERO ring-topology or bond-order edits)
        if rgroup_refine:
            for parent in cur_elites[:10]:
                for _ in range(14):
                    rc = cv4.mutate_mol(
                        parent, rng, max_atoms=max_atoms, require_clean=True,
                        n_steps=1, max_sa=max_sa, allowed_ops=cv4.MEDCHEM_RGROUP_OPS,
                    )
                    if rc and rc not in local_seen:
                        gen_smis.append(rc)
        new_added = []
        for s in gen_smis:
            if s not in local_seen and s not in cand_pool:
                mc_val = cv4.medchem_multiplier(s)
                if mc_val >= 0.35:
                    cand_pool[s] = mc_val
                    local_seen.add(s)
                    new_added.append(s)
        if not new_added:
            continue
        eval_list = list(dict.fromkeys(cur_elites + new_added))
        ex2, ex3, exp = featurize_smiles_batch(eval_list)
        mu, std = gp.predict_features(ex2, ex3, exp)
        mchems = np.array([cand_pool.get(s, cv4.medchem_multiplier(s)) for s in eval_list], dtype=np.float64)
        ucb = np.maximum(mu + beta_in_gen * std, 0.0) * mchems
        top_idx = np.argsort(-ucb)[:20]
        cur_elites = [eval_list[int(i)] for i in top_idx]

    all_cands = list(cand_pool.keys())
    if not all_cands:
        return propose_molpal_batch(evaluated, library_smiles, lib_x2, lib_x3, lib_xp, lib_mchem, seen, batch_size, rng)[0], gp.loo_r2, 0

    global_picks: list[str] = []
    if n_global_min > 0 and top_p.size > 0:
        n_g = min(int(n_global_min), batch_size // 2, int(top_p.size))
        if n_g > 0:
            global_picks = select_batch_kriging_believer(
                partner_pool, lib_x2[top_p], lib_x3[top_p], lib_xp[top_p], lib_mchem[top_p],
                gp, n_g, max_tanimoto=0.60, beta_schedule=(1.25, 1.75, 2.25, 2.75),
            )

    rem_n = batch_size - len(global_picks)
    if rem_n <= 0:
        return global_picks[:batch_size], gp.loo_r2, len(all_cands)

    gset = set(global_picks)
    filt_cands = [s for s in all_cands if s not in gset]
    if not filt_cands:
        return global_picks[:batch_size], gp.loo_r2, len(all_cands)

    all_mchem = np.array([cand_pool[s] for s in filt_cands], dtype=np.float64)
    cx2, cx3, cxp = featurize_smiles_batch(filt_cands)
    mu, std = gp.predict_features(cx2, cx3, cxp)
    opt_acq = np.maximum(mu + 2.5 * std, 0.0) * all_mchem
    top_k = min(360, len(filt_cands))
    top_idx = np.argpartition(-opt_acq, top_k - 1)[:top_k]

    sub_smis = [filt_cands[int(i)] for i in top_idx]
    pre_feats = None
    if global_picks and top_p.size > 0:
        gp_map = {s: idx for s, idx in zip(partner_pool, top_p)}
        g_li = [int(gp_map[s]) for s in global_picks if s in gp_map]
        if g_li:
            pre_feats = (lib_x2[g_li], lib_x3[g_li], lib_xp[g_li])
    local_picks = select_batch_kriging_believer(
        sub_smis, cx2[top_idx], cx3[top_idx], cxp[top_idx], all_mchem[top_idx],
        gp, rem_n, max_tanimoto=0.70, preselected_feats=pre_feats,
    )
    return local_picks + global_picks, gp.loo_r2, len(all_cands)

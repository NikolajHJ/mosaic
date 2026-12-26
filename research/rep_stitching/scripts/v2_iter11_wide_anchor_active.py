#!/usr/bin/env python3
"""Iteration 11 — Wide-Anchor (256..10,000) x Dimensionality (PCA-225, PCA-1024, Full-Raw ~13.6k)
x Converged irp_keyswap Bridge Operators x Direction-C Global-Jump & Step-Size Ablations.

Two clean modes (100% safe on DTU HPC `mode=exclusive_process` GPUs, RunPod, and mypc!):
  1. `--mode diag-grid`:
       Single-process GPU sweep over the full (N, dim_mode, selector, operator, cov_src) matrix on cached
       11k trunks. Logs upstream diagnostics + output participation ratio (effective rank) purely as telemetry
       (NEVER used as hard drop gates!) and writes `diag_grid_<target>.json`.
  2. `--mode active`:
       Matched-budget active closed-loop binder design (30 cold-start seeds + 3 rounds x 10 blind Boltz-2 folds = 60).
       Parent process runs COATI, GP, and closed-form bridge inference strictly on CPU (~0.3s/round) and invokes
       `v2_single_trunk_helper.py` + `boltz predict` sequentially as single-GPU subprocesses — ZERO overlapping
       CUDA contexts, ZERO exclusive_process crashes!
       Outputs `iter11_panel_<tag>.json` ready for 3-seed Blind HF Boltz-2 + MSA Full-3D Protenix + 2-seed GNINA.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time
import types
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn.functional as F
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import Descriptors, FilterCatalog, QED, rdFingerprintGenerator
from rdkit.Contrib.SA_Score import sascorer

RDLogger.DisableLog("rdApp.*")

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from v2_wide_bridges import (
    ClosedFormBridge,
    PocketFeatureTransform,
    compute_anchor_svd,
    evaluate_bridge_diagnostics,
    fit_bridge,
    fit_pocket_feature_transform,
    participation_ratio,
    rebuild_bridge_from_state,
)
from v2_extract_wide_anchor_trunks import boltz_use_kernels, get_fixture_dir, load_target_meta

COATI_DIR = Path(os.environ.get("APTS_COATI_DIR", "/work3/s224177/stitching_mol_20261219/v2/coati_assets"))
BOLTZ_BIN = Path(os.environ.get("APTS_BOLTZ_BIN", "/work3/s224177/overnight_20261217/scoring/envs/boltz/bin/boltz"))
BOLTZ_PY = Path(os.environ.get("APTS_BOLTZ_PY", sys.executable))
BOLTZ_CACHE = Path(os.environ.get("APTS_BOLTZ_CACHE", "/work3/s224177/overnight_20261217/scoring/cache/boltz"))

HYPERVALENT_S = Chem.MolFromSmarts("[#16;X3,X4;H1,H2]")
STRAINED_SMARTS = [
    Chem.MolFromSmarts(s)
    for s in [
        "[*;r3,r4]=[*;r3,r4]",
        "[*;R2;r3,r4]",
        "C12CCC1C2",
        "[#6]=[#6]=[#6]",
        "[N]=[N]=[N]",
        "[O]-[O]",
        "[S]-[S]",
        "[#6;r3,r4]#[#6]",
        "[*;r8,r9,r10,r11,r12]",
    ]
]
VDW_RADII = {
    "H": 1.20, "C": 1.70, "N": 1.55, "O": 1.52, "F": 1.47,
    "P": 1.80, "S": 1.80, "Cl": 1.75, "Br": 1.85, "I": 1.98, "B": 1.92,
}


def build_cats():
    p1 = FilterCatalog.FilterCatalogParams()
    p1.AddCatalog(FilterCatalog.FilterCatalogParams.FilterCatalogs.PAINS)
    p2 = FilterCatalog.FilterCatalogParams()
    p2.AddCatalog(FilterCatalog.FilterCatalogParams.FilterCatalogs.BRENK)
    return FilterCatalog.FilterCatalog(p1), FilterCatalog.FilterCatalog(p2)


def is_clean_drug(smi: str, excl: set, pcat, bcat, medchem_mode: str = "standard"):
    if not smi or "." in smi:
        return None
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return None
    can = Chem.MolToSmiles(m, canonical=True, isomericSmiles=False)
    if can in excl:
        return None
    mw = float(Descriptors.MolWt(m))
    ha = m.GetNumHeavyAtoms()
    if medchem_mode == "lead_like":
        if not (250.0 <= mw <= 415.0) or ha < 16 or ha > 32:
            return None
    elif medchem_mode == "clean":
        if not (270.0 <= mw <= 465.0) or ha < 18 or ha > 35:
            return None
        if float(Descriptors.MolLogP(m)) > 5.0:
            return None
        if int(Descriptors.NumRotatableBonds(m)) > 8:
            return None
        if len(Chem.FindMolChiralCenters(m, includeUnassigned=True)) > 2:
            return None
    else:
        if not (310.0 <= mw <= 490.0) or ha < 20 or ha > 38:
            return None
    if not any(a.GetIsAromatic() for a in m.GetAtoms()):
        return None
    if pcat.HasMatch(m) or bcat.HasMatch(m):
        return None
    if HYPERVALENT_S is not None and m.HasSubstructMatch(HYPERVALENT_S):
        return None
    for pat in STRAINED_SMARTS:
        if pat is not None and m.HasSubstructMatch(pat):
            return None
    sa = float(sascorer.calculateScore(m))
    qed = float(QED.qed(m))
    min_qed = 0.55 if medchem_mode == "lead_like" else (0.50 if medchem_mode == "clean" else 0.42)
    max_sa = 3.55 if medchem_mode == "clean" else 3.70
    if sa > max_sa or qed < min_qed:
        return None
    return {"smiles": can, "mw": round(mw, 1), "qed": round(qed, 3), "sa": round(sa, 2)}


def sig(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, float(x)))))


def balanced_objective(
    ipsae: float,
    affp: float,
    affv: float,
    qed: float,
    sa: float,
    g3: bool,
    c_aff: float = 0.3,
    pkt_occ: Optional[float] = None,
    w_qed: float = 0.35,
) -> float:
    p_ip = max(0.05, min(0.995, float(ipsae)))
    p_ap = max(0.05, min(0.995, float(affp)))
    p_av = max(0.02, min(0.995, sig((-float(affv) - c_aff) / 0.55)))
    p_q = max(0.15, min(0.995, float(qed)))
    p_sa = max(0.10, min(0.995, sig((3.65 - float(sa)) / 0.55)))
    val = 1.45 * math.log(p_ip) + 1.00 * math.log(p_ap) + 1.25 * math.log(p_av) + float(w_qed) * math.log(p_q) + 0.35 * math.log(p_sa)
    if pkt_occ is not None:
        val += 0.90 * math.log(max(0.05, min(1.0, float(pkt_occ) / 0.50)))
    if not g3:
        val -= 1.8
    return float(val)


def compute_pkt_occ_pdb(pdb_path: Path, pocket_idx: Sequence[int], cutoff: float = 4.5) -> float:
    """Fraction of 3D heavy-atom ligand-protein contacts (<= cutoff A) landing inside pocket.json residues (zero crystal leakage)."""
    pkt_set = set(int(i) for i in pocket_idx)
    if not pkt_set:
        return 1.0
    res_order: dict[tuple[str, str, str], int] = {}
    prot_pts, prot_res, lig_pts = [], [], []
    for line in pdb_path.read_text().splitlines():
        if line.startswith("ATOM"):
            el = (line[76:78].strip() or line[12:16].strip()[0]).upper()
            if el == "H":
                continue
            rkey = (line[21:22], line[22:26], line[26:27])
            if rkey not in res_order:
                res_order[rkey] = len(res_order)
            prot_pts.append((float(line[30:38]), float(line[38:46]), float(line[46:54])))
            prot_res.append(res_order[rkey])
        elif line.startswith("HETATM"):
            el = (line[76:78].strip() or line[12:16].strip()[0]).upper()
            if el == "H":
                continue
            lig_pts.append((float(line[30:38]), float(line[38:46]), float(line[46:54])))
    if not prot_pts or not lig_pts:
        return 0.0
    P = np.asarray(prot_pts, dtype=np.float32)
    L = np.asarray(lig_pts, dtype=np.float32)
    d2 = ((P[:, None, :] - L[None, :, :]) ** 2).sum(axis=-1)
    hit_mask = d2.min(axis=1) <= (cutoff * cutoff)
    hit_res = {prot_res[i] for i in np.nonzero(hit_mask)[0].tolist()}
    if not hit_res:
        return 0.0
    return round(float(len(hit_res & pkt_set)) / float(len(hit_res)), 4)


def check_3d_pass(pdb_path: Path, vdw_scale: float = 0.65) -> bool:
    prot, lig = [], []
    for line in pdb_path.read_text().splitlines():
        if line.startswith("ATOM"):
            el = (line[76:78].strip() or line[12:16].strip()[0]).upper()
            if el != "H":
                prot.append((el, float(line[30:38]), float(line[38:46]), float(line[46:54])))
        elif line.startswith("HETATM"):
            el = (line[76:78].strip() or line[12:16].strip()[0]).upper()
            if el != "H":
                lig.append((el, float(line[30:38]), float(line[38:46]), float(line[46:54])))
    if not lig:
        return False
    sc2 = float(vdw_scale) ** 2
    for el1, x1, y1, z1 in lig:
        r1 = VDW_RADII.get(el1, 1.7)
        for el2, x2, y2, z2 in prot:
            r2 = VDW_RADII.get(el2, 1.7)
            if (x1 - x2) ** 2 + (y1 - y2) ** 2 + (z1 - z2) ** 2 < sc2 * ((r1 + r2) ** 2):
                return False
    return True


def compute_ipsae(pae_npz: Path, n_prot: int, pae_cut: float = 10.0, pocket_idx: Optional[Sequence[int]] = None) -> float:
    data = np.load(pae_npz)
    pae = data["pae"] if "pae" in data else data[list(data.keys())[0]]
    if pae.ndim == 3:
        pae = pae[0]
    if pae.shape[0] <= n_prot:
        return 0.0
    p_sel = (
        np.asarray([int(i) for i in pocket_idx if 0 <= int(i) < n_prot], dtype=np.int64)
        if pocket_idx is not None
        else np.arange(n_prot, dtype=np.int64)
    )
    if len(p_sel) == 0:
        return 0.0

    def dir_score(mat):
        best = 0.0
        for row in mat:
            valid = row[row < pae_cut]
            n0 = len(valid)
            if n0 == 0:
                continue
            d0 = max(1.0, 1.24 * (max(n0, 16) - 15) ** (1.0 / 3.0) - 1.8)
            val = float(np.mean(1.0 / (1.0 + (valid / d0) ** 2)))
            if val > best:
                best = val
        return best

    return round(max(dir_score(pae[p_sel, n_prot:]), dir_score(pae[n_prot:, p_sel])), 4)


# ---------------------------------------------------------------------------
# SimpleRBFGP + Joint Optimization (works cleanly up to full 13.6k dims!)
# ---------------------------------------------------------------------------

class SimpleRBFGP:
    def __init__(self, X: torch.Tensor, y: torch.Tensor):
        self.X = X.float().detach()
        self.y_mean = float(y.float().mean().item())
        self.y_std = max(float(y.float().std().item()), 1e-6)
        yn = ((y.float() - self.y_mean) / self.y_std).double()
        Xd = self.X.double()
        d2 = torch.cdist(Xd, Xd, p=2.0).pow(2)
        med = max(float(torch.median(d2[d2 > 0]).item()) if (d2 > 0).any() else 1.0, 1e-6)
        best_loss, best_cfg = float("inf"), (1.0, 0.05)
        for ls in (0.35, 0.7, 1.2, 2.0, 3.5):
            K = torch.exp(-d2 / (2.0 * (ls ** 2) * med))
            evals, evecs = torch.linalg.eigh(K)
            evals = torch.clamp(evals, min=0.0)
            Ety = evecs.T @ yn
            for reg in (5e-3, 2e-2, 8e-2, 0.25, 0.8):
                inv = 1.0 / (evals + reg)
                alpha = evecs @ (inv * Ety)
                kinv_d = (evecs * evecs) @ inv
                err = alpha / torch.clamp(kinv_d, min=1e-6)
                loss = float((err * err).mean().item())
                if loss < best_loss:
                    best_loss = loss
                    best_cfg = (ls, reg)
        ls, reg = best_cfg
        self.denom = 2.0 * (ls ** 2) * med
        K = torch.exp(-d2 / self.denom) + reg * torch.eye(len(Xd), dtype=torch.float64, device=Xd.device)
        L = torch.linalg.cholesky(K)
        self.L = L.float()
        self.alpha = torch.cholesky_solve(yn[:, None], L).squeeze(1).float()
        K_inv = torch.cholesky_solve(torch.eye(len(Xd), dtype=torch.float64, device=Xd.device), L)
        loo_err = self.alpha.double() / torch.clamp(K_inv.diagonal(), min=1e-6)
        y_loo = (yn - loo_err).cpu().numpy()
        y_np = yn.cpu().numpy()
        self.loo_r = float(np.corrcoef(y_np, y_loo)[0, 1]) if np.std(y_loo) > 1e-8 and np.std(y_np) > 1e-8 else 0.0

    def predict(self, Xq: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        d2 = torch.cdist(Xq.float(), self.X, p=2.0).pow(2)
        k = torch.exp(-d2 / self.denom)
        mu = k @ self.alpha
        v = torch.linalg.solve_triangular(self.L, k.T, upper=False)
        var = torch.clamp(1.0 - (v * v).sum(0), min=1e-6)
        return self.y_mean + self.y_std * mu, self.y_std * var.sqrt()


def optimize_gp_starts(
    gp: SimpleRBFGP,
    X_starts: torch.Tensor,
    steps: int = 80,
    lr: float = 0.05,
    kappa: float = 0.35,
    max_radius: float = 2.5,
    opt_mode: str = "adam",
    d_u: Optional[int] = None,
    ellipsoid_ctx: Optional[dict] = None,
):
    """Gradient ascent on GP UCB (mu + kappa*std) starting from top folded leads.

    - opt_mode='adam'            : original coordinate-wise Adam.
    - opt_mode='exact_span'      : exact normalized gradient ascent (Representer-Theorem span-preserving).
    - opt_mode='exact_span_multi': exact_span returning multi-radius checkpoints (25%, 55%, 100%).
    - opt_mode='ellipsoid_multi' : COATI-ellipsoid + bridge-step barrier GP ascent (blocks high-N ||W||_2
                                   off-manifold blow-up by backpropagating 50k Sigma_COATI Mahalanobis norm
                                   through linear bridge W^T into U_opt!).
    """
    X0 = X_starts.float().detach().clone()
    d2 = torch.cdist(gp.X, gp.X, p=2.0)
    med_step = float(torch.median(d2[d2 > 0]).item()) if (d2 > 0).any() else 1.0
    max_move = max_radius * med_step
    X = X0.clone().requires_grad_(True)
    if opt_mode == "ellipsoid_multi" and ellipsoid_ctx is not None:
        W_b = ellipsoid_ctx["W"]
        mx_b = ellipsoid_ctx["mx"]
        my_b = ellipsoid_ctx["my"]
        u_rms = float(ellipsoid_ctx["u_rms"])
        W_mah = ellipsoid_ctx["W_mah"]
        mu_cf = ellipsoid_ctx["mu_cf"]
        R_mah = float(ellipsoid_ctx["R_mah"])
        r_z = float(ellipsoid_ctx.get("r_z", 3.5))
        du = int(d_u if d_u is not None else W_b.shape[0])
        Z0_b = (my_b + (X0[:, :du] * u_rms - mx_b) @ W_b).detach()
        step_size = (max_move / max(steps, 1)) * 1.4
        snaps = []
        snap_steps = {max(1, int(steps * 0.30)), max(2, int(steps * 0.62)), steps}
        for st in range(1, steps + 1):
            mu, sd = gp.predict(X)
            Z_cur = my_b + (X[:, :du] * u_rms - mx_b) @ W_b
            mah = ((Z_cur - mu_cf) @ W_mah).norm(dim=1)
            dz_step = (Z_cur - Z0_b).norm(dim=1)
            pen = 0.5 * torch.relu(mah - R_mah).pow(2) + 0.5 * torch.relu(dz_step - r_z).pow(2)
            obj = (mu + kappa * sd - pen).sum()
            grad = torch.autograd.grad(obj, X)[0]
            with torch.no_grad():
                gn = grad.norm(dim=1, keepdim=True).clamp_min(1e-8)
                X.add_(step_size * (grad / gn))
                delta = X - X0
                dn = delta.norm(dim=1, keepdim=True).clamp_min(1e-8)
                X.copy_(X0 + delta * (dn.clamp(max=max_move) / dn))
                if st in snap_steps:
                    snaps.append(X.detach().clone())
        return torch.cat(snaps, dim=0)

    if opt_mode in ("exact_span", "exact_span_multi", "ellipsoid_multi"):
        step_size = (max_move / max(steps, 1)) * 1.8
        snaps = []
        snap_steps = {max(1, int(steps * 0.25)), max(2, int(steps * 0.55)), steps} if opt_mode == "exact_span_multi" else set()
        for st in range(1, steps + 1):
            mu, sd = gp.predict(X)
            obj = (mu + kappa * sd).sum()
            grad = torch.autograd.grad(obj, X)[0]
            with torch.no_grad():
                gn = grad.norm(dim=1, keepdim=True).clamp_min(1e-8)
                X.add_(step_size * (grad / gn))
                delta = X - X0
                dn = delta.norm(dim=1, keepdim=True).clamp_min(1e-8)
                X.copy_(X0 + delta * (dn.clamp(max=max_move) / dn))
                if st in snap_steps:
                    snaps.append(X.detach().clone())
        return torch.cat(snaps, dim=0) if snaps else X.detach()

    opt = torch.optim.Adam([X], lr=lr * max(med_step / max(math.sqrt(X.shape[1]), 1.0), 1e-3))
    for _ in range(steps):
        opt.zero_grad()
        mu, sd = gp.predict(X)
        loss = -(mu + kappa * sd).sum()
        loss.backward()
        opt.step()
        with torch.no_grad():
            delta = X - X0
            dn = delta.norm(dim=1, keepdim=True).clamp_min(1e-8)
            X.copy_(X0 + delta * (dn.clamp(max=max_move) / dn))
    return X.detach()


# ---------------------------------------------------------------------------
# COATI CPU/GPU Loading + Clean Decoding
# ---------------------------------------------------------------------------

def load_coati(device: str = "cpu"):
    sys.path.insert(0, str(COATI_DIR / "COATI"))
    s3_mod = types.ModuleType("coati.common.s3")
    s3_mod.cache_read = lambda path, mode="rb": open(path, mode)
    sys.modules["coati.common.s3"] = s3_mod
    from coati.generative.coati_purifications import embed_smiles_batch
    from coati.models.io.coati import load_e3gnn_smiles_clip_e2e

    enc, tok = load_e3gnn_smiles_clip_e2e(str(COATI_DIR / "grande_closed.pkl"), device=device)
    enc.eval()
    return enc, tok, embed_smiles_batch


@torch.no_grad()
def coati_encode(enc, tok, embed_fn, smis: list[str], device: str = "cpu") -> tuple[torch.Tensor, list[int]]:
    zs, ok = [], []
    for i in range(0, len(smis), 64):
        ch = smis[i : i + 64]
        try:
            z = embed_fn(ch, enc, tok).detach().float().cpu()
            if z.shape[0] == len(ch) and torch.isfinite(z).all():
                zs.append(z)
                ok.extend(range(i, i + len(ch)))
                continue
        except Exception:
            pass
        for j, s in enumerate(ch):
            try:
                zj = embed_fn([s], enc, tok).detach().float().cpu()
                if zj.shape[0] == 1 and torch.isfinite(zj).all():
                    zs.append(zj)
                    ok.append(i + j)
            except Exception:
                pass
    return (torch.cat(zs, dim=0) if zs else torch.zeros((0, 256))), ok


@torch.no_grad()
def coati_decode_batch(enc, tok, Z: torch.Tensor, device: str = "cpu", inv_temp: float = 1.8) -> list[str]:
    out = []
    bs = 64
    for i in range(0, len(Z), bs):
        zb = Z[i : i + bs].to(device, torch.float32)
        try:
            toks = enc.hclip_to_2d_batch(zb, tok, inv_temp=inv_temp, k=128)
            out.extend(toks)
        except TypeError:
            for row in zb:
                try:
                    out.append(enc.hclip_to_2d(row, tok, inv_temp=inv_temp))
                except Exception:
                    out.append("")
    return out


def decode_clean_pool(
    enc,
    tok,
    Z_hat: torch.Tensor,
    n_lo: float,
    n_hi: float,
    z_std: float,
    excl: set,
    pcat,
    bcat,
    mfg,
    device: str = "cpu",
    target_n: int = 36,
    seed: int = 0,
    clamp_norms: bool = True,
) -> list[dict]:
    if clamp_norms == "soft":
        rn = Z_hat.norm(dim=1, keepdim=True).clamp_min(1e-6)
        Zb = Z_hat * (rn.clamp(min=0.90 * n_lo, max=1.08 * n_hi) / rn)
    elif clamp_norms:
        rn = Z_hat.norm(dim=1, keepdim=True).clamp_min(1e-6)
        Zb = Z_hat * (rn.clamp(min=n_lo, max=n_hi) / rn)
    else:
        rn = Z_hat.norm(dim=1, keepdim=True).clamp_min(1e-6)
        Zb = Z_hat * (rn.clamp(min=0.65 * n_lo, max=1.35 * n_hi) / rn)

    torch.manual_seed(seed)
    seen, clean, fps = set(), [], []
    for inv_t, sched in [(1.8, [(0.0, 1), (0.08, 3), (0.18, 4), (0.30, 5)]), (1.4, [(0.22, 5), (0.38, 5)])]:
        batches = []
        for sig_n, reps in sched:
            for _ in range(reps):
                Zp = Zb if sig_n == 0.0 else Zb + sig_n * z_std * torch.randn_like(Zb)
                if clamp_norms:
                    r = Zp.norm(dim=1, keepdim=True).clamp_min(1e-6)
                    Zp = Zp * (r.clamp(min=n_lo, max=n_hi) / r)
                batches.append(Zp)
        Z_all = torch.cat(batches, dim=0)
        if len(Z_all) > 256:
            Z_all = Z_all[:256]
        raw = coati_decode_batch(enc, tok, Z_all, device=device, inv_temp=inv_t)
        for s in raw:
            info = is_clean_drug(s, excl, pcat, bcat)
            if info is None or info["smiles"] in seen:
                continue
            fp = mfg.GetFingerprint(Chem.MolFromSmiles(info["smiles"]))
            if any(DataStructs.TanimotoSimilarity(fp, pf) > 0.85 for pf in fps):
                continue
            seen.add(info["smiles"])
            fps.append(fp)
            clean.append(info)
            if len(clean) >= target_n:
                return clean
    return clean


# ---------------------------------------------------------------------------
# Single-GPU Subprocess Wrappers (Zero Concurrent CUDA Contexts!)
# ---------------------------------------------------------------------------

def extract_trunks_subprocess(target: str, trunk_mode: str, smis: list[str], cache_pt: Path, work_dir: Path, boltz_worker=None, msa_path: Optional[str] = None) -> dict:
    cache = torch.load(cache_pt, map_location="cpu", weights_only=False) if cache_pt.exists() else {}
    todo = [s for s in smis if s not in cache]
    if todo:
        if boltz_worker is not None:
            boltz_worker.call({
                "cmd": "single_trunks",
                "target": target,
                "trunk_mode": trunk_mode,
                "smiles": todo,
                "msa_path": msa_path,
                "cache_pt": str(cache_pt),
                "rec": 0,
            }, timeout=1200.0)
            cache = torch.load(cache_pt, map_location="cpu", weights_only=False)
            return cache
        req_p = work_dir / f"req_{hashlib.md5((''.join(todo)).encode()).hexdigest()[:10]}.json"
        req_p.write_text(json.dumps(todo))
        cmd = [
            str(BOLTZ_PY), "-u", str(HERE / "v2_single_trunk_helper.py"),
            "--target", target, "--trunk-mode", trunk_mode,
            "--smiles-in", str(req_p), "--cache-pt", str(cache_pt),
        ]
        proc = subprocess.run(cmd, check=False, capture_output=True, text=True, timeout=900)
        if proc.returncode != 0:
            raise RuntimeError(f"v2_single_trunk_helper failed (rc={proc.returncode}):\n{proc.stderr[-600:]}")
        req_p.unlink(missing_ok=True)
        cache = torch.load(cache_pt, map_location="cpu", weights_only=False)
    return cache


def _resolve_gnina_bin() -> Optional[str]:
    for cand in [
        os.environ.get("APTS_GNINA_BIN", ""),
        os.environ.get("V4_GNINA", ""),
        "/opt/bachelor-research-20261022/bin/gnina",
        "/work3/s224177/overnight_20261217/scoring/dock_binary.sh",
        "/work3/s224177/overnight_20261217/scoring/cache/gnina",
        shutil.which("gnina") or "",
    ]:
        if cand and Path(cand).exists():
            return str(cand)
    return None


def score_cofold_gnina_pdb(pdb_path: Path, smiles: str) -> dict:
    """100% template-free co-folded GNINA --score_only on Boltz-2's own folded complex PDB."""
    gbin = _resolve_gnina_bin()
    if gbin is None:
        return {}
    try:
        from v2_cofolded_gnina_audit import _split_complex_and_build_sdf
        with tempfile.TemporaryDirectory(prefix="inloop_gnina_") as td:
            wd = Path(td)
            rec_pdb, lig_in, _ = _split_complex_and_build_sdf(pdb_path, smiles, wd)
            so_sdf = wd / "score_only.sdf"
            env = dict(os.environ)
            env["OMP_NUM_THREADS"] = "2"
            env["OPENBLAS_NUM_THREADS"] = "2"
            subprocess.run(
                [gbin, "-r", str(rec_pdb), "-l", str(lig_in), "--score_only", "--cnn_scoring", "rescore", "--no_gpu", "--cpu", "2", "-o", str(so_sdf)],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True, timeout=90, env=env,
            )
            mols = [m for m in Chem.SDMolSupplier(str(so_sdf), sanitize=False) if m is not None]
            if not mols:
                return {}
            sm = mols[0]
            return {
                "cofold_cnn": round(float(sm.GetProp("CNNscore")), 4),
                "cofold_cnnaff": round(float(sm.GetProp("CNNaffinity")), 3),
                "cofold_vina": round(float(sm.GetProp("minimizedAffinity")), 3),
            }
    except Exception:
        return {}


def fold_batch_boltz2_blind(
    seq: str,
    smis: list[str],
    work_root: Path,
    fold_cache: dict,
    seed: int = 17,
    rec: int = 3,
    steps: int = 25,
    msa_path: Optional[str] = None,
    pocket_idx: Optional[Sequence[int]] = None,
    require_pkt_ipsae: bool = False,
    require_pkt_occ: bool = False,
    require_g3_75: bool = False,
    require_cofold_gnina: bool = False,
    boltz_worker=None,
) -> list[dict]:
    todo = [
        s for s in smis
        if s not in fold_cache
        or (require_pkt_ipsae and pocket_idx is not None and fold_cache[s].get("ok") and "pkt_ipsae" not in fold_cache[s])
        or (require_pkt_occ and pocket_idx is not None and fold_cache[s].get("ok") and "pkt_occ" not in fold_cache[s])
        or (require_g3_75 and fold_cache[s].get("ok") and "g3_75" not in fold_cache[s])
        or (require_cofold_gnina and fold_cache[s].get("ok") and "cofold_cnn" not in fold_cache[s])
    ]
    if todo:
        if boltz_worker is not None:
            resp = boltz_worker.call({
                "cmd": "fold",
                "seq": seq,
                "smiles": todo,
                "seed": int(seed),
                "rec": int(rec),
                "steps": int(steps),
                "affinity_steps": int(steps),
                "msa_path": msa_path,
                "pocket_idx": [int(i) for i in pocket_idx] if pocket_idx is not None else None,
                "require_cofold_gnina": bool(require_cofold_gnina),
            }, timeout=1800.0)
            for s, row in resp.get("rows", {}).items():
                fold_cache[s] = row
            return [fold_cache[s] for s in smis]
        bdir = Path(tempfile.mkdtemp(prefix="i11_fold_", dir=str(work_root)))
        yd, od = bdir / "yamls", bdir / "out"
        yd.mkdir()
        msa_val = str(Path(msa_path).resolve()) if msa_path else "empty"
        cid2s = {}
        for s in todo:
            cid = f"c_{hashlib.sha256(s.encode()).hexdigest()[:12]}"
            cid2s[cid] = s
            y = (
                "version: 1\nsequences:\n"
                f"  - protein:\n      id: A\n      sequence: {seq}\n      msa: {msa_val}\n"
                f"  - ligand:\n      id: B\n      smiles: '{s}'\n"
                "properties:\n  - affinity:\n      binder: B\n"
            )
            (yd / f"{cid}.yaml").write_text(y)
        cmd = [
            str(BOLTZ_BIN), "predict", str(yd),
            "--out_dir", str(od), "--cache", str(BOLTZ_CACHE),
            "--accelerator", "gpu", "--model", "boltz2",
            "--recycling_steps", str(rec), "--sampling_steps", str(steps),
            "--diffusion_samples", "1", "--sampling_steps_affinity", str(steps),
            "--diffusion_samples_affinity", "1", "--affinity_mw_correction",
            "--seed", str(seed), "--output_format", "pdb",
            "--preprocessing-threads", "8", "--num_workers", "2", "--write_full_pae",
        ]
        if not boltz_use_kernels():
            cmd.append("--no_kernels")
        proc = subprocess.run(cmd, check=False, capture_output=True, text=True, timeout=1800)
        if proc.returncode != 0:
            print(f"[boltz predict rc={proc.returncode}] {proc.stderr[-400:]}", flush=True)
        pred_root = od / f"boltz_results_{yd.name}" / "predictions"
        for cid, s in cid2s.items():
            cdir = pred_root / cid
            conf_p = cdir / f"confidence_{cid}_model_0.json"
            aff_p = cdir / f"affinity_{cid}.json"
            pae_p = cdir / f"pae_{cid}_model_0.npz"
            pdb_p = cdir / f"{cid}_model_0.pdb"
            if conf_p.exists() and aff_p.exists() and pae_p.exists() and pdb_p.exists():
                cf, af = json.loads(conf_p.read_text()), json.loads(aff_p.read_text())
                m = Chem.MolFromSmiles(s)
                fold_cache[s] = {
                    "ok": True, "smiles": s,
                    "ipsae": compute_ipsae(pae_p, len(seq)),
                    **({"pkt_ipsae": compute_ipsae(pae_p, len(seq), pocket_idx=pocket_idx), "pkt_occ": compute_pkt_occ_pdb(pdb_p, pocket_idx)} if pocket_idx is not None else {}),
                    "iptm": round(float(cf.get("iptm", 0.0)), 4),
                    "aff_prob": round(float(af.get("affinity_probability_binary", 0.0)), 4),
                    "aff_val": round(float(af.get("affinity_pred_value", 0.0)), 4),
                    "g3": check_3d_pass(pdb_p, vdw_scale=0.65),
                    "g3_75": check_3d_pass(pdb_p, vdw_scale=0.75),
                    **(score_cofold_gnina_pdb(pdb_p, s) if require_cofold_gnina else {}),
                    "qed": round(float(QED.qed(m)), 3),
                    "sa": round(float(sascorer.calculateScore(m)), 2),
                    "mw": round(float(Descriptors.MolWt(m)), 1),
                }
            else:
                fold_cache[s] = {"ok": False, "smiles": s}
        shutil.rmtree(bdir, ignore_errors=True)
    return [fold_cache[s] for s in smis]


# ---------------------------------------------------------------------------
# Subset Loader for Cached 11k Trunks + 50k COATI Bank
# ---------------------------------------------------------------------------

def select_anchor_positions(trunks: dict, selector: str, n_anchors: int) -> list[int]:
    ok = trunks["ok_mask"].numpy()
    if selector == "rand":
        pool = [p for p in trunks["rand_10k_union_pos"] if ok[p]]
    elif selector == "abscos":
        pool = [p for p in trunks["abscos_1k_union_pos"] if ok[p]]
    elif selector == "kmeans256":
        pool = [p for p in trunks["kmeans_256_union_pos"] if ok[p]]
    else:
        raise ValueError(f"Unknown selector: {selector}")
    assert len(pool) >= min(n_anchors, len(pool)), f"Pool {selector} has only {len(pool)} ok anchors"
    return pool[:n_anchors]


def load_wide_bundle(bank_pt: Path, trunks_pt: Path):
    bank = torch.load(bank_pt, map_location="cpu", weights_only=False)
    trunks = torch.load(trunks_pt, map_location="cpu", weights_only=False)
    return bank, trunks


# ---------------------------------------------------------------------------
# Mode 1: Full Diagnostic Grid (N x dim x selector x operator) on 1 GPU
# ---------------------------------------------------------------------------

def run_diag_grid(args):
    t0 = time.time()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    bank, trunks = load_wide_bundle(Path(args.bank_pt), Path(args.trunks_pt))
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    Z_50k = bank["Z_50k"].float()
    strict_mask = bank["strict_clean"].bool().clone()
    bank_idx = trunks["bank_indices"]
    ok = trunks["ok_mask"].numpy()
    val_pos = [p for p in trunks["val_500_union_pos"] if ok[p]]
    val_bank_idx = [bank_idx[p] for p in val_pos]
    # Strictly exclude held-out val_500 molecules from GREL gallery during diagnostics (zero leakage!)
    strict_mask[val_bank_idx] = False
    Z_grel_bank = Z_50k[strict_mask]
    mu_coati = bank["mu_coati"].double()
    Sigma_coati = bank["Sigma_coati"].double()
    Z_val = Z_50k[val_bank_idx].to(dev)

    ns = [int(x) for x in args.grid_ns]
    dims = list(args.grid_dims)
    ops = list(args.grid_ops)
    rows = []

    print(
        f"=== ITER 11 DIAG GRID target={args.target} | dev={dev} | val={len(val_pos)} | "
        f"GREL strict bank={len(Z_grel_bank)} | N={ns} | dims={dims} ===",
        flush=True,
    )

    configs = []
    for dim_mode in dims:
        for n_a in ns:
            configs.append(("rand", n_a, dim_mode, True))
        # Also test unpaired-50k vs anchor-only Sigma_COATI at N=256 and N=1000!
        if 256 in ns:
            configs.append(("rand", 256, dim_mode, False))
    # Direction D lightweight anchor selection checks at N=256 and N=1000 (on full_raw!)
    if "full_raw" in dims:
        configs.append(("abscos", 256, "full_raw", True))
        configs.append(("abscos", 1000, "full_raw", True))
        configs.append(("kmeans256", 256, "full_raw", True))

    for selector, n_a, dim_mode, use_unpaired_sigma in configs:
        pos = select_anchor_positions(trunks, selector, n_a)
        bidx = [bank_idx[p] for p in pos]
        tc = time.time()
        tfm = fit_pocket_feature_transform(
            trunks["z_pl"][pos], trunks["s_pkt"][pos], trunks["s_lig"][pos], trunks["c_mean"][pos],
            dim_mode=dim_mode, device=dev,
        )
        U_tr = tfm.transform_blocks(trunks["z_pl"][pos], trunks["s_pkt"][pos], trunks["s_lig"][pos], trunks["c_mean"][pos])
        U_val = tfm.transform_blocks(trunks["z_pl"][val_pos], trunks["s_pkt"][val_pos], trunks["s_lig"][val_pos], trunks["c_mean"][val_pos])
        Y_tr = Z_50k[bidx].to(dev)
        svd = compute_anchor_svd(U_tr)
        dt_svd = time.time() - tc
        print(f"\n--- sel={selector:9s} N={len(pos):5d} dim={dim_mode:8s} (D={tfm.out_dim:5d}, r={svd.U.shape[1]:4d}) unpSig={use_unpaired_sigma} | SVD {dt_svd:.1f}s ---", flush=True)

        for op in ops:
            if not use_unpaired_sigma and op not in ("CovMatch_BW_Plain", "CovMatch_BW_wsrc", "CCA_Factor1"):
                continue
            top_t = time.time()
            try:
                br = fit_bridge(
                    op, U_tr, Y_tr, svd=svd,
                    mu_coati=mu_coati if use_unpaired_sigma else None,
                    Sigma_coati=Sigma_coati if use_unpaired_sigma else None,
                    Z_bank=Z_grel_bank if op.startswith("GREL_") else None,
                )
                diag = evaluate_bridge_diagnostics(br, U_val, Z_val, mu_coati)
                rec = {
                    "target": args.target, "selector": selector, "n_anchors": len(pos),
                    "dim_mode": dim_mode, "out_dim": tfm.out_dim, "rank": int(svd.U.shape[1]),
                    "use_unpaired_sigma": use_unpaired_sigma, "operator": op,
                    "fit_s": round(time.time() - top_t, 2),
                    "meta": br.meta, **diag,
                }
                rows.append(rec)
                bdir = Path(args.save_bridges_dir) if args.save_bridges_dir else (out_dir / "bridges")
                bdir.mkdir(parents=True, exist_ok=True)
                bp = bdir / f"bridge_{args.target}_{selector}_N{len(pos)}_{dim_mode}_{op}_u{int(use_unpaired_sigma)}.pt"
                torch.save({"tfm": tfm.to(torch.device("cpu")), "bridge_state": br.state, "bridge_meta": br.meta}, bp)
                print(
                    f"  {op:20s} | FVE={diag['val_fve']:+.3f} R@1={diag['val_r1']:.3f} R@5={diag['val_r5']:.3f} "
                    f"PR={diag['val_pr']:5.1f}/{diag['real_pr']:.1f} relN={diag['rel_norm']:.2f} "
                    f"ldCos={diag['ld_cos']:+.3f} ldL2={diag['ld_rel_l2']:.2f} ({rec['fit_s']:.1f}s)",
                    flush=True,
                )
            except Exception as exc:
                print(f"  {op:20s} | ERROR: {exc}", flush=True)
        del U_tr, U_val, Y_tr, svd
        torch.cuda.empty_cache()

    out_json = out_dir / f"iter11_diag_grid_{args.target}.json"
    out_json.write_text(json.dumps({"target": args.target, "elapsed_s": round(time.time() - t0, 1), "rows": rows}, indent=2) + "\n")
    print(f"\nSAVED {out_json} ({len(rows)} rows) in {time.time()-t0:.1f}s", flush=True)


# ---------------------------------------------------------------------------
# Mode 2: Active Closed-Loop Pocket-Space Binder Design (Exclusive-Process Safe!)
# ---------------------------------------------------------------------------

def load_cold_seeds(
    target: str,
    seq: str,
    work_dir: Path,
    fold_cache: dict,
    n_cold: int = 30,
    extra_seed_json: Optional[str] = None,
    msa_path: Optional[str] = None,
    pocket_idx: Optional[Sequence[int]] = None,
    require_pkt_ipsae: bool = False,
    require_pkt_occ: bool = False,
    run_seed: int = 0,
    bank_smiles: Optional[Sequence[str]] = None,
    require_g3_75: bool = False,
    require_cofold_gnina: bool = False,
    boltz_worker=None,
) -> tuple[list[dict], set[str]]:
    fdir = get_fixture_dir(target)
    excl = set()
    pj = json.loads((fdir / "pocket.json").read_text())
    for k in ("crystal_smiles", "ligand_smiles", "smiles"):
        if pj.get(k):
            m = Chem.MolFromSmiles(pj[k])
            if m is not None:
                excl.add(Chem.MolToSmiles(m, canonical=True, isomericSmiles=False))

    # Reuse exact existing cold seeds if provided (only for run_seed == 0 unless explicitly intended)
    if int(run_seed) == 0 and extra_seed_json and Path(extra_seed_json).exists():
        rows = json.loads(Path(extra_seed_json).read_text())
        for r in rows:
            fold_cache[r["smiles"]] = r
        ok_rows = [r for r in rows if r.get("ok")]
        need_refold = (require_g3_75 and any("g3_75" not in r for r in ok_rows)) or (require_cofold_gnina and any("cofold_cnn" not in r for r in ok_rows))
        if need_refold:
            res = fold_batch_boltz2_blind(
                seq, [r["smiles"] for r in ok_rows], work_dir, fold_cache, seed=17, rec=3, steps=25,
                msa_path=msa_path, pocket_idx=pocket_idx, require_pkt_ipsae=require_pkt_ipsae,
                require_pkt_occ=require_pkt_occ, require_g3_75=require_g3_75,
                require_cofold_gnina=require_cofold_gnina, boltz_worker=boltz_worker,
            )
            return [r for r in res if r.get("ok")], excl
        return ok_rows, excl

    p1 = fdir / "pilot1_molecules.json"
    if not p1.exists():
        p1 = COATI_DIR / "pilot1_molecules.json"
    pilot_smis: list[str] = []
    if p1.exists():
        raw = json.loads(p1.read_text())
        for r in raw:
            s = r.get("smiles") if isinstance(r, dict) else r
            if s:
                m = Chem.MolFromSmiles(s)
                if m is not None:
                    can = Chem.MolToSmiles(m, canonical=True, isomericSmiles=False)
                    if can not in excl and can not in pilot_smis:
                        pilot_smis.append(can)

    if int(run_seed) == 0:
        if not pilot_smis:
            raise FileNotFoundError(f"No pilot1_molecules.json at {p1} and no --cold-seeds-json given")
        smis = pilot_smis[:n_cold]
    else:
        assert bank_smiles is not None and len(bank_smiles) >= n_cold * 5, "run_seed > 0 requires bank_smiles to draw independent Wave-0 seeds"
        pcat, bcat = build_cats()
        used = set(excl) | set(pilot_smis[:n_cold])
        # Disjoint deterministic random draw per run_seed (1, 2, ...) from the unpaired ZINC bank
        rng = np.random.RandomState(202600 + 7919 * int(run_seed))
        # Partition bank indices deterministically by seed bucket so seeds 1 and 2 never collide
        n_b = len(bank_smiles)
        perm = rng.permutation(n_b)
        smis = []
        for idx in perm:
            if (int(idx) % 5) != (int(run_seed) % 5):
                continue
            info = is_clean_drug(str(bank_smiles[int(idx)]), used, pcat, bcat, medchem_mode="standard")
            if info is not None:
                smis.append(info["smiles"])
                used.add(info["smiles"])
                if len(smis) >= n_cold:
                    break

    res = fold_batch_boltz2_blind(
        seq, smis, work_dir, fold_cache, seed=17 + 100 * int(run_seed), rec=3, steps=25,
        msa_path=msa_path, pocket_idx=pocket_idx, require_pkt_ipsae=require_pkt_ipsae,
        require_pkt_occ=require_pkt_occ, require_g3_75=require_g3_75,
        require_cofold_gnina=require_cofold_gnina, boltz_worker=boltz_worker,
    )
    return [r for r in res if r.get("ok")], excl


def run_active_arm(
    arm_cfg: dict,
    target: str,
    trunk_mode: str,
    seq: str,
    bank: dict,
    trunks: dict,
    cold_rows: list[dict],
    excl_base: set[str],
    enc,
    tok,
    embed_fn,
    pcat,
    bcat,
    mfg,
    work_dir: Path,
    trunk_cache_pt: Path,
    fold_cache: dict,
    rounds: int = 3,
    per_round: int = 10,
) -> tuple[list[dict], dict]:
    t0 = time.time()
    n_a = int(arm_cfg["n_anchors"])
    dim_mode = str(arm_cfg["dim_mode"])
    selector = str(arm_cfg["selector"])
    op_name = str(arm_cfg["operator"])
    anchor_mode = str(arm_cfg.get("anchor_mode", "local_delta"))
    step_mode = str(arm_cfg.get("step_mode", "unit_clipped"))
    gp_opt = str(arm_cfg.get("gp_opt", "adam"))
    gp_space = str(arm_cfg.get("gp_space", "full"))  # 'full' or 'bridge_subspace' (low-dim GP lifted to full 20k!)
    diverse_starts = bool(arm_cfg.get("diverse_starts", False))
    max_radius = float(arm_cfg.get("max_radius", 2.2))
    use_unpaired = bool(arm_cfg.get("use_unpaired_sigma", True))
    arm_label = arm_cfg["arm_name"]

    Z_50k = bank["Z_50k"].float()
    strict_mask = bank["strict_clean"].bool()
    Z_grel_bank = Z_50k[strict_mask]
    mu_coati = bank["mu_coati"].double()
    Sigma_coati = bank["Sigma_coati"].double()
    n_lo = float(bank["norm_stats"]["p05"])
    n_hi = float(bank["norm_stats"]["p95"])
    z_std = float(bank["norm_stats"]["z_std"])
    bank_idx = trunks["bank_indices"]

    # Fit feature transform + bridge on CPU (fast! OR load pre-fitted .pt if cached in bridges_dir / work_dir!)
    bname = f"bridge_{target}_{selector}_N{n_a}_{dim_mode}_{op_name}_u{int(use_unpaired)}.pt"
    bdir_alt = work_dir.parent / "bridges"
    bridge_cache_p = (bdir_alt / bname) if (bdir_alt / bname).exists() else (work_dir / bname)
    if bridge_cache_p.exists() and not arm_cfg.get("transfer_src_pt"):
        saved = torch.load(bridge_cache_p, map_location="cpu", weights_only=False)
        tfm = saved["tfm"]
        bridge = rebuild_bridge_from_state(saved["bridge_state"], device=torch.device("cpu"))
        bridge_meta = saved["bridge_meta"]
    elif arm_cfg.get("transfer_src_pt"):
        # Direction D: Cross-Pocket Transfer-Residual Bridge T_0(s_lig; src 8k disjoint) + Delta_T(U_full; tgt N)!
        # Folds EXACTLY into one linear operator W_total [D_full, 256] compatible with DirectGlobal & exact_span_multi!
        from v2_wide_bridges import _bw_transport_matrix, _solve_wsrc_loo_given_gamma, ClosedFormBridge
        trunks_src = torch.load(Path(arm_cfg["transfer_src_pt"]), map_location="cpu", weights_only=False)
        ok_s = trunks_src["ok_mask"].numpy()
        ok_t = trunks["ok_mask"].numpy()
        # Strictly molecule-disjoint: target uses first n_a valid target anchors, source uses disjoint src anchors!
        tgt_valid = [p for p in trunks["rand_10k_union_pos"] if ok_t[p]]
        pos = tgt_valid[:n_a]
        tgt_smis_set = {trunks["smiles"][p] for p in pos}
        src_pos = [p for p in trunks_src["rand_10k_union_pos"] if ok_s[p] and trunks_src["smiles"][p] not in tgt_smis_set][:8000]
        bidx_s = [trunks_src["bank_indices"][p] for p in src_pos]
        bidx = [bank_idx[p] for p in pos]
        # Fit source s_lig (768-d) prior T_0
        Sl_s = trunks_src["s_lig"][src_pos].float()
        mu_s0 = Sl_s.mean(0, keepdim=True)
        s_s0 = max(float((Sl_s - mu_s0).pow(2).sum(1).mean().sqrt().item()), 1e-6)
        U_s0 = (Sl_s - mu_s0) / s_s0
        Y_s0 = Z_50k[bidx_s]
        br_s0 = fit_bridge("wsrc_tuned", U_s0, Y_s0, mu_coati=mu_coati, Sigma_coati=Sigma_coati)
        W_0 = br_s0.state["W"].double()  # [768, 256]
        # Fit target full_raw transform & residual Delta_T on target N anchors
        tfm = fit_pocket_feature_transform(
            trunks["z_pl"][pos], trunks["s_pkt"][pos], trunks["s_lig"][pos], trunks["c_mean"][pos],
            dim_mode="full_raw", device=torch.device("cpu"),
        )
        U_tr = tfm.transform_blocks(trunks["z_pl"][pos], trunks["s_pkt"][pos], trunks["s_lig"][pos], trunks["c_mean"][pos])
        Y_tr = Z_50k[bidx]
        svd = compute_anchor_svd(U_tr)
        Yc = Y_tr.double() - Y_tr.double().mean(0, keepdim=True)
        my_t = Y_tr.double().mean(0, keepdim=True)
        # Centered prior prediction on target anchors (exact linear action on U_tr[:, -769:-1]!)
        W_0_in_u = (tfm.s_sl / s_s0) * W_0  # [768, 256]
        Pc_t = (U_tr[:, -769:-1].double() - svd.mu_x[:, -769:-1]) @ W_0_in_u
        best_wp = None
        for wp in (0.25, 0.50, 0.75, 0.90, 1.0):
            sol_r = _solve_wsrc_loo_given_gamma(svd, Yc - wp * Pc_t, gamma=1.0)
            mse = float(((Yc - (wp * Pc_t + sol_r["loo_pred_c"])) ** 2).sum().item())
            if best_wp is None or mse < best_wp["mse"]:
                best_wp = {"mse": mse, "wp": wp, "sol": sol_r}
        wp, sol_r = best_wp["wp"], best_wp["sol"]
        W_tot = sol_r["W_lin"].clone()
        W_tot[-769:-1, :] += wp * W_0_in_u
        if op_name.endswith("_BW"):
            Y_oof = wp * Pc_t + sol_r["loo_pred_c"]
            C_oof = ((Y_oof - Y_oof.mean(0)).T @ (Y_oof - Y_oof.mean(0))) / max(n_a - 1, 1)
            C_tgt = Sigma_coati.double() if use_unpaired else ((Yc.T @ Yc) / max(n_a - 1, 1))
            T_bw = _bw_transport_matrix(C_oof, C_tgt, reg_src=min(0.35, 256.0 / (256.0 + n_a)), reg_tgt=1e-4)
            cm_blend = 0.65 if n_a <= 64 else 0.85
            T_eff = (1.0 - cm_blend) * torch.eye(256, dtype=torch.float64) + cm_blend * T_bw
            W_tot = W_tot @ T_eff
        W_f = W_tot.float()
        mx_f = svd.mu_x.float()
        my_f = my_t.float()
        bridge = ClosedFormBridge(
            op_name,
            lambda Uq, _W=W_f, _mx=mx_f, _my=my_f: _my.to(Uq.device) + (Uq.float() - _mx.to(Uq.device)) @ _W.to(Uq.device),
            {"transfer_src": str(arm_cfg["transfer_src_pt"]), "wp": wp, "n_src": len(src_pos), "n_tgt": n_a},
            {"kind": "linear", "mx": mx_f.cpu(), "my": my_f.cpu(), "W": W_f.cpu()},
        )
        bridge_meta = bridge.meta
    else:
        pos = select_anchor_positions(trunks, selector, n_a)
        bidx = [bank_idx[p] for p in pos]
        tfm = fit_pocket_feature_transform(
            trunks["z_pl"][pos], trunks["s_pkt"][pos], trunks["s_lig"][pos], trunks["c_mean"][pos],
            dim_mode=dim_mode, device=torch.device("cpu"),
        )
        U_tr = tfm.transform_blocks(trunks["z_pl"][pos], trunks["s_pkt"][pos], trunks["s_lig"][pos], trunks["c_mean"][pos])
        Y_tr = Z_50k[bidx]
        svd = compute_anchor_svd(U_tr)
        bridge = fit_bridge(
            op_name, U_tr, Y_tr, svd=svd,
            mu_coati=mu_coati if use_unpaired else None,
            Sigma_coati=Sigma_coati if use_unpaired else None,
            Z_bank=Z_grel_bank if op_name.startswith("GREL_") else None,
        )
        bridge_meta = bridge.meta
        torch.save({"tfm": tfm, "bridge_state": bridge.state, "bridge_meta": bridge_meta}, bridge_cache_p)

    # Precompute 50k COATI Mahalanobis whitener once if ellipsoid_multi GP ascent is requested!
    ellipsoid_base = None
    if gp_opt == "ellipsoid_multi" and bridge.state.get("kind") == "linear" and gp_space == "full":
        ec_m, Vc_m = torch.linalg.eigh(0.5 * (Sigma_coati + Sigma_coati.T))
        ec_m = ec_m.clamp_min(1e-6)
        W_mah = ((Vc_m * (ec_m + 1e-2 * ec_m.mean()).rsqrt()[None, :]) @ Vc_m.T).float()
        mu_cf = mu_coati.float().reshape(1, -1)
        R_mah = float(torch.quantile(((Z_50k[:5000] - mu_cf) @ W_mah).norm(dim=1), 0.90))
        ellipsoid_base = {
            "W": bridge.state["W"].float(),
            "mx": bridge.state["mx"].float(),
            "my": bridge.state["my"].float(),
            "W_mah": W_mah,
            "mu_cf": mu_cf,
            "R_mah": R_mah,
            "r_z": float(arm_cfg.get("r_z", 3.5)),
        }

    # Objective calibration strictly from the shared 30 cold-start seeds
    c_aff = float(np.percentile([-r["aff_val"] for r in cold_rows], 85))
    folded = []
    for r in cold_rows:
        rc = dict(r)
        rc["J"] = balanced_objective(rc["ipsae"], rc["aff_prob"], rc["aff_val"], rc["qed"], rc["sa"], rc["g3"], c_aff=c_aff)
        rc["round"] = 0
        folded.append(rc)

    # Ensure cold seeds have raw trunks in cache (single-GPU helper subprocess)
    tcache = extract_trunks_subprocess(target, trunk_mode, [r["smiles"] for r in folded], trunk_cache_pt, work_dir)
    z_step_scale = 0.25 * float(bank["norm_stats"]["mean"])  # ~1.0x native median COATI step scale
    excl_arm = set(excl_base) | {r["smiles"] for r in folded}
    round_logs = []

    for rd in range(1, rounds + 1):
        # Gather folded molecules with valid trunks + COATI embeddings
        valid_f = [r for r in folded if r["smiles"] in tcache]
        f_smis = [r["smiles"] for r in valid_f]
        Z_f, ok_z = coati_encode(enc, tok, embed_fn, f_smis, device="cpu")
        valid_f = [valid_f[i] for i in ok_z]
        U_f = torch.cat([tfm.transform_raw_dict(tcache[r["smiles"]]) for r in valid_f], dim=0)
        y_f = torch.tensor([r["J"] for r in valid_f], dtype=torch.float32)

        # Normalize U_f and Z_f to equal RMS scale inside joint GP H = [U_scaled, gamma_z * Z_scaled]
        # When gp_space == 'bridge_subspace', fit RBF GP in compact bridge-predicted pocket-to-COATI space
        # (256-d, zero 20k isotropic curse!) and lift the exact Representer weights back to full 20.6k U_opt!
        gamma_z = 0.65
        z_rms = max(float((Z_f - Z_f.mean(0)).pow(2).sum(1).mean().sqrt().item()), 1e-6)
        if gp_space == "bridge_subspace":
            # Compact 256-d pocket view via the 10k bridge itself: U_gp = T(U_f) (high-SNR, pocket-conditioned!)
            U_gp_f = bridge(U_f).float()
            u_rms = max(float((U_gp_f - U_gp_f.mean(0)).pow(2).sum(1).mean().sqrt().item()), 1e-6)
            H_f = torch.cat([U_gp_f / u_rms, (Z_f / z_rms) * gamma_z], dim=1)
        else:
            u_rms = max(float((U_f - U_f.mean(0)).pow(2).sum(1).mean().sqrt().item()), 1e-6)
            H_f = torch.cat([U_f / u_rms, (Z_f / z_rms) * gamma_z], dim=1)
        gp_H = SimpleRBFGP(H_f, y_f)

        # Select top-8 folded anchors by J (optionally scaffold-diverse Tanimoto <= 0.65 to prevent single-scaffold lock-in!)
        order = torch.argsort(y_f, descending=True).tolist()
        if diverse_starts:
            anc_idx, anc_fps = [], []
            for ii in order:
                m_i = Chem.MolFromSmiles(valid_f[ii]["smiles"])
                fp_i = mfg.GetFingerprint(m_i) if m_i is not None else None
                if fp_i is not None and any(DataStructs.TanimotoSimilarity(fp_i, pf) > 0.65 for pf in anc_fps):
                    continue
                anc_idx.append(ii)
                if fp_i is not None:
                    anc_fps.append(fp_i)
                if len(anc_idx) >= 8:
                    break
            for ii in order:
                if len(anc_idx) >= min(8, len(order)):
                    break
                if ii not in anc_idx:
                    anc_idx.append(ii)
        else:
            anc_idx = order[: min(8, len(order))]
        H_anc = H_f[anc_idx]
        U_anc = U_f[anc_idx]
        Z_anc = Z_f[anc_idx]
        d_u_gp = H_f.shape[1] - Z_f.shape[1]
        ectx = ({**ellipsoid_base, "u_rms": u_rms} if ellipsoid_base is not None else None)
        H_opt = optimize_gp_starts(
            gp_H, H_anc, steps=80, lr=0.06, kappa=0.35, max_radius=max_radius,
            opt_mode=gp_opt, d_u=d_u_gp, ellipsoid_ctx=ectx,
        )
        n_rep = max(1, H_opt.shape[0] // H_anc.shape[0])
        H_anc_r = H_anc.repeat(n_rep, 1)
        U_anc_r = U_anc.repeat(n_rep, 1)
        Z_anc_r = Z_anc.repeat(n_rep, 1)
        anc_idx_r = anc_idx * n_rep
        if gp_space == "bridge_subspace":
            # Lift optimal displacement in centered bridge-subspace back to full 20.6k U_opt cleanly!
            U_gp_opt = H_opt[:, :d_u_gp] * u_rms
            U_gp_ctr = U_gp_f - U_gp_f.mean(0, keepdim=True)
            U_f_ctr = U_f - U_f.mean(0, keepdim=True)
            G_gp = U_gp_ctr @ U_gp_ctr.T
            tr_gp = max(float(G_gp.diagonal().mean().item()), 1e-6)
            w_d = torch.linalg.solve(
                G_gp + 1e-2 * tr_gp * torch.eye(len(U_gp_f), dtype=torch.float32),
                U_gp_ctr @ (U_gp_opt - U_gp_f[anc_idx_r]).T,
            ).T
            U_opt = U_anc_r + w_d @ U_f_ctr
        else:
            U_opt = H_opt[:, :d_u_gp] * u_rms
        dZ_chem_raw = (H_opt[:, d_u_gp:] - H_anc_r[:, d_u_gp:]) * (z_rms / gamma_z)

        # Generate proposals according to anchor_mode x step_mode!
        if anchor_mode == "direct_global":
            # Direction C: NO Z_anc local-delta anchoring — jump straight to T(U_opt)!
            Z_glob = bridge(U_opt).float()
            if step_mode in ("native_unclipped", "soft_native"):
                # Decode direct global predictions plus slight chem-tangent nudges
                Z_props = torch.cat([Z_glob, Z_glob + 0.25 * dZ_chem_raw, Z_glob + 0.50 * dZ_chem_raw], dim=0)
            else:
                Z_props = torch.cat([Z_glob, Z_glob + 0.15 * z_step_scale * F.normalize(dZ_chem_raw, dim=1)], dim=0)
            step_diag = {"rel_norm_glob": round(float(Z_glob.norm(dim=1).mean().item() / max(bank["norm_stats"]["mean"], 1e-6)), 3)}

        elif anchor_mode == "grel_bank":
            # Direction C + B: Bank-anchored global jumps from 50,000 unpaired COATI molecules!
            if op_name == "GREL_PerScaffold":
                Z_props = bridge._predict_fn(U_opt, top_k_override=4).float()
            else:
                Z_g = bridge(U_opt).float()
                Z_props = torch.cat([Z_g, Z_g + 0.20 * z_step_scale * F.normalize(dZ_chem_raw, dim=1)], dim=0)
            step_diag = {"rel_norm_grel": round(float(Z_props.norm(dim=1).mean().item() / max(bank["norm_stats"]["mean"], 1e-6)), 3)}

        else:  # local_delta
            dZ_fold_raw = (bridge(U_opt) - bridge(U_anc_r)).float()
            beta_chem = 0.50
            if step_mode == "unit_clipped":
                dZ_step = F.normalize(F.normalize(dZ_fold_raw, dim=1) + beta_chem * F.normalize(dZ_chem_raw, dim=1), dim=1)
                Z_props = torch.cat([Z_anc_r + (a * z_step_scale) * dZ_step for a in (0.45, 0.85, 1.30)], dim=0)
            elif step_mode == "mag_pres":
                rms_f = dZ_fold_raw.norm(dim=1).mean().clamp_min(1e-6)
                rms_c = dZ_chem_raw.norm(dim=1).mean().clamp_min(1e-6)
                dZ_comb = (dZ_fold_raw / rms_f) + beta_chem * (dZ_chem_raw / rms_c)
                dZ_vec = dZ_comb / dZ_comb.norm(dim=1).mean().clamp_min(1e-6)
                vn = dZ_vec.norm(dim=1, keepdim=True).clamp_min(1e-6)
                dZ_step = dZ_vec * (vn.clamp(min=0.35, max=2.20) / vn)
                Z_props = torch.cat([Z_anc_r + (a * z_step_scale) * dZ_step for a in (0.45, 0.85, 1.30)], dim=0)
            elif step_mode in ("native_unclipped", "soft_native"):
                # True native displacement magnitude directly from the bridge!
                dZ_comb = dZ_fold_raw + 0.35 * dZ_chem_raw
                Z_props = torch.cat([Z_anc_r + a * dZ_comb for a in (0.50, 1.00, 1.50)], dim=0)
            else:
                raise ValueError(f"Unknown step_mode: {step_mode}")
            step_diag = {
                "raw_dZ_norm": round(float(dZ_fold_raw.norm(dim=1).mean().item()), 3),
                "step_scale": round(z_step_scale, 3),
            }

        # Decode clean novel medchem pool on CPU + also allow native chem exploration (like JointTangentAPTS)
        clamp_dec = "soft" if step_mode == "soft_native" else (step_mode != "native_unclipped")
        cands = decode_clean_pool(
            enc, tok, Z_props, n_lo, n_hi, z_std, excl_arm, pcat, bcat, mfg,
            device="cpu", target_n=40, seed=1000 * rd + abs(hash(arm_label)) % 997,
            clamp_norms=clamp_dec,
        )
        if not cands:
            print(f"[{target.upper()} {arm_label} R{rd}] WARNING: 0 clean decodes!", flush=True)
            continue

        # Extract rec=0 trunks for decoded candidates via single-GPU subprocess & rank by Joint GP UCB!
        cand_smis = [c["smiles"] for c in cands]
        tcache = extract_trunks_subprocess(target, trunk_mode, cand_smis, trunk_cache_pt, work_dir)
        c_ok = [c for c in cands if c["smiles"] in tcache]
        Z_c, ok_zc = coati_encode(enc, tok, embed_fn, [c["smiles"] for c in c_ok], device="cpu")
        c_ok = [c_ok[i] for i in ok_zc]
        U_c = torch.cat([tfm.transform_raw_dict(tcache[c["smiles"]]) for c in c_ok], dim=0)
        U_gp_c = bridge(U_c).float() if gp_space == "bridge_subspace" else U_c
        H_c = torch.cat([U_gp_c / u_rms, (Z_c / z_rms) * gamma_z], dim=1)
        mu_c, sd_c = gp_H.predict(H_c)
        acq = (mu_c + 0.25 * sd_c).numpy()

        # Select top `per_round` diverse candidates (Tanimoto <= 0.80)
        ord_c = np.argsort(-acq)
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

        # Blind Boltz-2 folding via single-GPU subprocess
        new_rows = fold_batch_boltz2_blind(seq, chosen, work_dir, fold_cache, seed=17 + rd, rec=3, steps=25)
        n_ok_rd = 0
        rd_ips, rd_ap, rd_av, rd_g3, rd_J = [], [], [], [], []
        for r in new_rows:
            excl_arm.add(r["smiles"])
            if not r.get("ok"):
                continue
            rc = dict(r)
            rc["J"] = balanced_objective(rc["ipsae"], rc["aff_prob"], rc["aff_val"], rc["qed"], rc["sa"], rc["g3"], c_aff=c_aff)
            rc["round"] = rd
            folded.append(rc)
            n_ok_rd += 1
            rd_ips.append(rc["ipsae"])
            rd_ap.append(rc["aff_prob"])
            rd_av.append(rc["aff_val"])
            rd_g3.append(float(rc["g3"]))
            rd_J.append(rc["J"])

        rlog = {
            "round": rd, "gpH_loo_r": round(gp_H.loo_r, 3), "n_dec": len(c_ok), "n_ok": n_ok_rd,
            "mean_J": round(float(np.mean(rd_J)), 3) if rd_J else -9.0,
            "best_J": round(float(np.max(rd_J)), 3) if rd_J else -9.0,
            "mean_ipsae": round(float(np.mean(rd_ips)), 3) if rd_ips else 0.0,
            "mean_affp": round(float(np.mean(rd_ap)), 3) if rd_ap else 0.0,
            "mean_affv": round(float(np.mean(rd_av)), 3) if rd_av else 0.0,
            "pass3d": round(100.0 * float(np.mean(rd_g3)), 1) if rd_g3 else 0.0,
            **step_diag,
        }
        round_logs.append(rlog)
        print(
            f"[{target.upper()} {arm_label:34s} R{rd}] gpH={rlog['gpH_loo_r']:+.2f} dec={rlog['n_dec']:2d} | "
            f"J={rlog['mean_J']:.3f} (best {rlog['best_J']:.3f}) ipSAE={rlog['mean_ipsae']:.3f} "
            f"AffP={rlog['mean_affp']:.3f} AffV={rlog['mean_affv']:.3f} 3D={rlog['pass3d']:.0f}%",
            flush=True,
        )

    # Top-5 generated leads (round >= 1, sorted by J)
    gen_rows = sorted([r for r in folded if r["round"] >= 1], key=lambda x: -x["J"])
    top5 = gen_rows[:5]
    panel_entries = []
    for i, r in enumerate(top5):
        e = dict(r)
        e["target"] = target
        e["arm"] = arm_label
        e["role"] = arm_label
        e["name"] = f"{target}_{arm_label}_top{i+1}"
        panel_entries.append(e)

    summary = {
        "arm": arm_label,
        "config": arm_cfg,
        "bridge_meta": bridge_meta,
        "elapsed_s": round(time.time() - t0, 1),
        "n_gen_ok": len(gen_rows),
        "top5": {
            "mean_J": round(float(np.mean([r["J"] for r in top5])), 3) if top5 else -9.0,
            "mean_ipsae": round(float(np.mean([r["ipsae"] for r in top5])), 3) if top5 else 0.0,
            "mean_affp": round(float(np.mean([r["aff_prob"] for r in top5])), 3) if top5 else 0.0,
            "mean_affv": round(float(np.mean([r["aff_val"] for r in top5])), 3) if top5 else 0.0,
            "mean_qed": round(float(np.mean([r["qed"] for r in top5])), 3) if top5 else 0.0,
            "mean_sa": round(float(np.mean([r["sa"] for r in top5])), 2) if top5 else 0.0,
            "pass3d": round(100.0 * float(np.mean([float(r["g3"]) for r in top5])), 1) if top5 else 0.0,
        },
        "rounds": round_logs,
    }
    print(f"=== {target.upper()} {arm_label} DONE in {summary['elapsed_s']:.1f}s | top5={summary['top5']} ===", flush=True)
    return panel_entries, summary


def run_active(args):
    t0 = time.time()
    torch.set_num_threads(4)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    work_dir = out_dir / "work"
    work_dir.mkdir(parents=True, exist_ok=True)

    seq, _ = load_target_meta(args.target)
    bank, trunks = load_wide_bundle(Path(args.bank_pt), Path(args.trunks_pt))
    arm_specs = json.loads(Path(args.arms_json).read_text())

    fold_cache_p = out_dir / f"fold_cache_{args.target}.json"
    fold_cache = json.loads(fold_cache_p.read_text()) if fold_cache_p.exists() else {}
    trunk_cache_pt = out_dir / f"active_trunks_{args.target}_{args.trunk_mode}.pt"

    cold_rows, excl_base = load_cold_seeds(
        args.target, seq, work_dir, fold_cache, n_cold=args.n_cold_seeds, extra_seed_json=args.cold_seeds_json
    )
    fold_cache_p.write_text(json.dumps(fold_cache, indent=2) + "\n")
    print(f"[ACTIVE] Loaded {len(cold_rows)} cold seeds for {args.target} | running {len(arm_specs)} arms", flush=True)

    # Load COATI strictly on CPU so parent NEVER opens a CUDA context!
    enc, tok, embed_fn = load_coati(device="cpu")
    pcat, bcat = build_cats()
    mfg = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)

    panel_p = out_dir / f"iter11_panel_{args.tag}.json"
    sum_p = out_dir / f"iter11_summary_{args.tag}.json"
    all_panel = json.loads(panel_p.read_text()) if panel_p.exists() else []
    all_summaries = json.loads(sum_p.read_text()) if sum_p.exists() else []
    done_arms = {s["arm"] for s in all_summaries}

    for cfg in arm_specs:
        if cfg["arm_name"] in done_arms:
            print(f"[SKIP] {cfg['arm_name']} already completed", flush=True)
            continue
        p_entries, summ = run_active_arm(
            cfg, args.target, args.trunk_mode, seq, bank, trunks, cold_rows, excl_base,
            enc, tok, embed_fn, pcat, bcat, mfg, work_dir, trunk_cache_pt, fold_cache,
            rounds=args.rounds, per_round=args.per_round,
        )
        all_panel.extend(p_entries)
        all_summaries.append(summ)
        # Incremental checkpoint after EVERY arm so zero progress is ever lost!
        panel_p.write_text(json.dumps(all_panel, indent=2) + "\n")
        sum_p.write_text(json.dumps(all_summaries, indent=2) + "\n")
        fold_cache_p.write_text(json.dumps(fold_cache, indent=2) + "\n")

    print(f"\nALL_ARMS_DONE tag={args.tag} ({len(all_summaries)} arms, {len(all_panel)} leads) in {time.time()-t0:.1f}s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["diag-grid", "active"])
    ap.add_argument("--target", required=True)
    ap.add_argument("--trunk-mode", default="pocket", choices=["pocket", "blind"])
    ap.add_argument("--bank-pt", required=True)
    ap.add_argument("--trunks-pt", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--tag", default="run1")
    # Diag-grid options
    ap.add_argument("--save-bridges-dir", default=None, help="Cache GPU-fitted bridge .pt files for instant CPU active loops")
    ap.add_argument("--grid-ns", nargs="+", type=int, default=[256, 1000, 3000, 10000])
    ap.add_argument("--grid-dims", nargs="+", default=["pca225", "pca1024", "full_raw"])
    ap.add_argument(
        "--grid-ops",
        nargs="+",
        default=[
            "PlainRidge", "wsrc_rule", "wsrc_tuned",
            "CovMatch_BW_Plain", "CovMatch_BW_wsrc", "CCA_Factor1", "CCA_Half",
            "Fine_Alone", "Fine_Blend", "LIRP_LocalResidual", "LIRP_CovMatch", "GREL_Mean",
        ],
    )
    # Active options
    ap.add_argument("--arms-json", default=None)
    ap.add_argument("--cold-seeds-json", default=None)
    ap.add_argument("--n-cold-seeds", type=int, default=30)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--per-round", type=int, default=10)
    args = ap.parse_args()

    if args.mode == "diag-grid":
        run_diag_grid(args)
    else:
        assert args.arms_json, "--arms-json required for --mode active"
        run_active(args)


if __name__ == "__main__":
    main()

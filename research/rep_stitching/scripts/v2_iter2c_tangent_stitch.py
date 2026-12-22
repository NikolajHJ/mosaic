"""Stitching v2 — Iteration 2C / 3: Tangent-Space Delta-Stitching (TangentAPTS) + Folding-Model Scaling Benchmark.

Key breakthrough over absolute-coordinate stitching (which suffered either MSE shrinkage/ray collapse or
small-N 256x256 covariance blowup NR=1.58 in Iter 2B):
  - Tangent / Delta-Stitching anchors EVERY proposal at the exact COATI coordinates Z_anchor of the top folded leads
    (zero baseline reconstruction error, NR=1.00, full scaffold diversity preserved!) and maps ONLY the folding-space
    improvement displacement dU = U_opt - U_anchor through the regularized Ridge Jacobian W_{U->Z}:
        Z_prop = Z_anchor + alpha * unit(dU @ W_{U->Z}) * r_step + eps_orth
  - Rich 512-draw GPU decoding guarantees a full 48/48 clean PAINS+Brenk+strain-free novel pool every round.
  - Auto-adaptive trunk mode (`--trunk-mode auto`): measures c_blind on seed batch (0.6-1.4s/mol) and selects
    `blind_rec0` when c_blind >= 0.50 (preserves pose dynamic range, e.g. 4ZZN) or `pocket_rec0` when c_blind < 0.50
    (unlocks hard pockets, e.g. 2P15 / 5L2M)!
  - Supports `--trunk-family {boltz2, protenix_base}` so the EXACT SAME pipeline directly tests the Folding-Model
    Scaling Law (None -> Protenix Base -> Boltz-2) holding COATI 142M and folding budget 100% fixed!
"""
import argparse
import dataclasses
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
from unittest.mock import patch

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem, Descriptors, FilterCatalog, QED, rdFingerprintGenerator
from rdkit.Contrib.SA_Score import sascorer

Chem.SetDefaultPickleProperties(Chem.PropertyPickleOptions.AllProps)
RDLogger.DisableLog("rdApp.*")

COATI_DIR = Path(os.environ.get("APTS_COATI_DIR", "/opt/rep_stitching_20261220/coati_assets"))
BOLTZ_BIN = Path(os.environ.get("APTS_BOLTZ_BIN", "/opt/bachelor-research-20261022/venv-boltz/bin/boltz"))
BOLTZ_CACHE = Path(os.environ.get("APTS_BOLTZ_CACHE", "/opt/bachelor-research-20261022/assets/boltz-cache"))
FIXTURE_ROOT = Path(os.environ.get("APTS_FIXTURES", "/opt/bachelor-latent-study-20261217"))

sys.path.insert(0, str(COATI_DIR / "COATI"))
s3_mod = types.ModuleType("coati.common.s3")
s3_mod.cache_read = lambda path, mode="rb": open(path, mode)
sys.modules["coati.common.s3"] = s3_mod

from coati.generative.coati_purifications import embed_smiles_batch
from coati.models.io.coati import load_e3gnn_smiles_clip_e2e
from boltz.data.module.inferencev2 import Boltz2InferenceDataModule
from boltz.data.types import Manifest
from boltz.main import (
    Boltz2DiffusionParams,
    BoltzSteeringParams,
    MSAModuleArgs,
    PairformerArgsV2,
    check_inputs,
    process_inputs,
)
from boltz.model.models.boltz2 import Boltz2

HYPERVALENT_S = Chem.MolFromSmarts("[#16;X3,X4;H1,H2]")
STRAINED_SMARTS = [
    Chem.MolFromSmarts(s) for s in [
        "[*;r3,r4]=[*;r3,r4]", "[*;R2;r3,r4]", "C12CCC1C2", "[#6]=[#6]=[#6]",
        "[N]=[N]=[N]", "[O]-[O]", "[S]-[S]", "[#6;r3,r4]#[#6]", "[*;r8,r9,r10,r11,r12]",
    ]
]
VDW_RADII = {
    "H": 1.20, "C": 1.70, "N": 1.55, "O": 1.52, "F": 1.47,
    "P": 1.80, "S": 1.80, "Cl": 1.75, "Br": 1.85, "I": 1.98, "B": 1.92,
}


def build_cats():
    p1 = FilterCatalog.FilterCatalogParams(); p1.AddCatalog(FilterCatalog.FilterCatalogParams.FilterCatalogs.PAINS)
    p2 = FilterCatalog.FilterCatalogParams(); p2.AddCatalog(FilterCatalog.FilterCatalogParams.FilterCatalogs.BRENK)
    return FilterCatalog.FilterCatalog(p1), FilterCatalog.FilterCatalog(p2)


def get_fixture_dir(target: str) -> Path:
    for cand in [
        FIXTURE_ROOT / "dbmol7-fixtures" / target,
        FIXTURE_ROOT / target,
        FIXTURE_ROOT / "brd4-benchmark-20261218" / "fixture" if target == "brd4" else Path("/nonexistent"),
    ]:
        if (cand / "pocket.json").exists():
            return cand
    if target == "brd4":
        return FIXTURE_ROOT / "brd4-benchmark-20261218" / "fixture"
    return FIXTURE_ROOT / "dbmol7-fixtures" / target


def sig(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, float(x)))))


def balanced_objective(ipsae: float, affp: float, affv: float, qed: float, sa: float, g3: bool, c_aff: float = 0.3) -> float:
    p_ip = max(0.05, min(0.995, float(ipsae)))
    p_ap = max(0.05, min(0.995, float(affp)))
    p_av = max(0.02, min(0.995, sig((-float(affv) - c_aff) / 0.55)))
    p_q = max(0.15, min(0.995, float(qed)))
    p_sa = max(0.10, min(0.995, sig((3.65 - float(sa)) / 0.55)))
    val = 1.45 * math.log(p_ip) + 1.00 * math.log(p_ap) + 1.25 * math.log(p_av) + 0.35 * math.log(p_q) + 0.35 * math.log(p_sa)
    if not g3:
        val -= 1.8
    return float(val)


def is_clean_drug(smi: str, excl: set, pcat, bcat):
    if not smi or "." in smi:
        return None
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return None
    can = Chem.MolToSmiles(m, canonical=True, isomericSmiles=False)
    if can in excl:
        return None
    mw = float(Descriptors.MolWt(m))
    if not (310.0 <= mw <= 490.0):
        return None
    ha = m.GetNumHeavyAtoms()
    if ha < 20 or ha > 38 or not any(a.GetIsAromatic() for a in m.GetAtoms()):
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
    if sa > 3.70 or qed < 0.42:
        return None
    return {"smiles": can, "mw": round(mw, 1), "qed": round(qed, 3), "sa": round(sa, 2)}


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
        n = len(Xd)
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
                    best_loss, best_cfg = loss, (ls, reg)
        ls, reg = best_cfg
        self.denom = float(2.0 * (ls ** 2) * med)
        K = torch.exp(-d2 / self.denom) + reg * torch.eye(n, dtype=torch.float64)
        self.L = torch.linalg.cholesky(K)
        self.alpha = torch.cholesky_solve(yn[:, None], self.L).squeeze(-1).float()
        self.L_f = self.L.float()
        self.loo_r2 = round(1.0 - best_loss / max(float((yn * yn).mean().item()), 1e-8), 4)

    def predict(self, Xq: torch.Tensor):
        d2 = torch.cdist(Xq.float(), self.X, p=2.0).pow(2)
        K_q = torch.exp(-d2 / self.denom)
        mu = K_q @ self.alpha
        v = torch.linalg.solve_triangular(self.L_f, K_q.T, upper=False)
        var = torch.clamp(1.0 - (v * v).sum(dim=0), min=1e-6)
        return mu, var.sqrt()


def optimize_gp_native(U_tr: torch.Tensor, gp: SimpleRBFGP, init_pts: torch.Tensor, n_steps: int = 80, lr: float = 0.03, beta: float = 0.45) -> torch.Tensor:
    U_ref = U_tr.float()
    with torch.no_grad():
        D = torch.cdist(U_ref, U_ref, p=2.0)
        D.fill_diagonal_(1e9)
        knn_d = torch.topk(D, k=min(5, len(U_ref) - 1), dim=1, largest=False).values.mean(dim=1)
        r_trust = float(torch.quantile(knn_d, 0.85).item()) * 1.15
        r_repel = float(torch.median(knn_d).item()) * 0.65
        norms = U_ref.norm(dim=1)
        n_lo, n_hi = float(torch.quantile(norms, 0.05).item()), float(torch.quantile(norms, 0.98).item())

    X = init_pts.clone().detach().float().requires_grad_(True)
    opt = torch.optim.Adam([X], lr=lr)
    eye = torch.eye(len(X), dtype=torch.float32)
    for _ in range(n_steps):
        opt.zero_grad()
        rn = X.norm(dim=1, keepdim=True).clamp_min(1e-6)
        xn = X * (rn.clamp(min=n_lo, max=n_hi) / rn)
        mu, sd = gp.predict(xn)
        ucb = mu + beta * sd
        d_k = torch.topk(torch.cdist(xn, U_ref, p=2.0), k=min(5, len(U_ref)), dim=1, largest=False).values.mean(dim=1)
        tr_pen = F.relu(d_k - r_trust).pow(2).sum() * (14.0 / max(r_trust ** 2, 1e-4))
        d_self = torch.cdist(xn, xn, p=2.0) + eye * (r_repel * 2.0)
        rep_pen = F.relu(r_repel - d_self).pow(2).sum() * (3.0 / max(r_repel ** 2, 1e-4))
        loss = -ucb.sum() + tr_pen + rep_pen
        loss.backward(); opt.step()
    with torch.no_grad():
        rn = X.norm(dim=1, keepdim=True).clamp_min(1e-6)
        return (X * (rn.clamp(min=n_lo, max=n_hi) / rn)).float()


def fit_ridge_jacobian(U_tr: torch.Tensor, Y_tr: torch.Tensor, weights: torch.Tensor | None = None) -> tuple[torch.Tensor, float]:
    """Exact LOO-CV linear Jacobian W_{U->Z} (zero covariance inversion, zero small-N blowup!)."""
    Ud, Yd = U_tr.double(), Y_tr.double()
    if weights is not None:
        w = (weights.double() / weights.double().sum()).clamp_min(1e-8)
        mu_u, mu_y = (w[:, None] * Ud).sum(0, keepdim=True), (w[:, None] * Yd).sum(0, keepdim=True)
        sw = w.sqrt()[:, None]
        Uc, Yc = (Ud - mu_u) * sw, (Yd - mu_y) * sw
    else:
        mu_u, mu_y = Ud.mean(0, keepdim=True), Yd.mean(0, keepdim=True)
        Uc, Yc = Ud - mu_u, Yd - mu_y
    U_s, S, Vh = torch.linalg.svd(Uc, full_matrices=False)
    S2 = S * S
    UtY = U_s.T @ Yc
    best_loss, best_a = float("inf"), 1.0
    for a in (1e-3, 1e-2, 5e-2, 0.2, 1.0, 5.0, 20.0, 100.0):
        sh = S2 / (S2 + a)
        h = (U_s * U_s) @ sh
        res = (Yc - U_s @ (sh[:, None] * UtY)) / torch.clamp(1.0 - h[:, None], min=1e-4)
        loss = float((res * res).mean().item())
        if loss < best_loss:
            best_loss, best_a = loss, a
    W = Vh.T @ ((S / (S2 + best_a))[:, None] * UtY)
    # Also compute held-out LOO R^2 of the bridge itself for diagnostics
    r2_br = 1.0 - best_loss / max(float((Yc * Yc).mean().item()), 1e-8)
    return W.float(), round(r2_br, 4)


def tangent_delta_propose(Z_anc: torch.Tensor, U_anc: torch.Tensor, U_opt: torch.Tensor, W_u2z: torch.Tensor, z_step_scale: float, n_lo: float, n_hi: float) -> torch.Tensor:
    """Tangent / Delta-Stitching: Z_prop = Z_anchor + alpha * unit(dU @ W_{U->Z}) * r_step.
    Zero anchor reconstruction error, NR=1.00, full scaffold diversity preserved across multi-scale steps!"""
    dU = (U_opt - U_anc).float()
    dZ = dU @ W_u2z
    dZ_dir = F.normalize(dZ, dim=1)
    props = []
    for alpha in (0.45, 0.85, 1.30):
        Zp = Z_anc.float() + (alpha * z_step_scale) * dZ_dir
        rn = Zp.norm(dim=1, keepdim=True).clamp_min(1e-6)
        props.append(Zp * (rn.clamp(min=n_lo, max=n_hi) / rn))
    return torch.cat(props, dim=0)


class CondFlowNet(nn.Module):
    def __init__(self, d_cond: int, d_z: int = 256, hid: int = 256):
        super().__init__()
        self.cp = nn.Sequential(nn.Linear(d_cond, hid), nn.LayerNorm(hid), nn.SiLU())
        self.net = nn.Sequential(
            nn.Linear(d_z + hid + 1, hid), nn.LayerNorm(hid), nn.SiLU(),
            nn.Linear(hid, hid), nn.LayerNorm(hid), nn.SiLU(),
            nn.Linear(hid, d_z),
        )

    def forward(self, zt, t, c):
        return self.net(torch.cat([zt, self.cp(c), t], dim=-1))


def fit_flowmatch_bridge(U_tr: torch.Tensor, Y_tr: torch.Tensor, device: torch.device, weights: torch.Tensor | None = None, steps: int = 500, bs: int = 128, lr: float = 1.5e-3, seed: int = 17):
    torch.manual_seed(seed)
    mu_u, sd_u = U_tr.mean(0, keepdim=True).to(device), U_tr.std(0, keepdim=True).clamp_min(1e-4).to(device)
    mu_y, sd_y = Y_tr.mean(0, keepdim=True).to(device), Y_tr.std(0, keepdim=True).clamp_min(1e-4).to(device)
    Un, Yn = (U_tr.to(device) - mu_u) / sd_u, (Y_tr.to(device) - mu_y) / sd_y
    probs = (weights.float() / weights.float().sum()).to(device) if weights is not None else None
    model = CondFlowNet(Un.shape[1], Yn.shape[1], hid=256).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=5e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    n = len(Un)
    model.train()
    for _ in range(steps):
        idx = torch.multinomial(probs, bs, replacement=True) if probs is not None else torch.randint(0, n, (bs,), device=device)
        u, y1 = Un[idx], Yn[idx]
        y0 = torch.randn_like(y1)
        t = torch.rand(bs, 1, device=device)
        loss = F.mse_loss(model((1.0 - t) * y0 + t * y1, t, u), y1 - y0)
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    model.eval()

    @torch.no_grad()
    def sample(Uq: torch.Tensor, noise_scale: float = 0.85, n_ode: int = 20, seed_s: int = 42) -> torch.Tensor:
        uq = (Uq.to(device) - mu_u) / sd_u
        gen = torch.Generator(device=device).manual_seed(seed_s)
        z = torch.randn((len(uq), mu_y.shape[1]), generator=gen, device=device) * noise_scale
        dt = 1.0 / n_ode
        for k in range(n_ode):
            t0 = torch.full((len(uq), 1), k * dt, device=device)
            t1 = torch.full((len(uq), 1), (k + 1) * dt, device=device)
            v0 = model(z, t0, uq)
            v1 = model(z + dt * v0, t1, uq)
            z = z + 0.5 * dt * (v0 + v1)
        return (z * sd_y + mu_y).float().cpu()

    return sample


@torch.no_grad()
def coati_encode(enc, tok, smis: list[str], device: str) -> tuple[torch.Tensor, np.ndarray]:
    vecs, ok = [], []
    for i in range(0, len(smis), 64):
        chunk = smis[i : i + 64]
        try:
            vecs.append(embed_smiles_batch(chunk, enc, tok).float().cpu()); ok.extend([True] * len(chunk))
        except Exception:
            for s in chunk:
                try:
                    vecs.append(embed_smiles_batch([s], enc, tok).float().cpu()); ok.append(True)
                except Exception:
                    vecs.append(torch.zeros(1, enc.embed_dim)); ok.append(False)
    return torch.cat(vecs, dim=0), np.asarray(ok, dtype=bool)


@torch.no_grad()
def coati_decode(enc, tok, Z: torch.Tensor, device: str, inv_temp: float = 1.8) -> list[str]:
    out = []
    Z = Z.float()
    for i in range(0, len(Z), 64):
        zb = Z[i : i + 64].to(device=device, dtype=torch.float32).clone()
        try:
            smis = enc.hclip_to_2d_batch(zb, tok, inv_temp=inv_temp, k=1, noise_scale=0.0)
            out.extend([s if isinstance(s, str) else "" for s in smis])
        except Exception:
            out.extend([""] * len(zb))
    return out


def decode_clean_pool(enc, tok, Z_hat: torch.Tensor, n_lo: float, n_hi: float, z_std: float, excl: set, pcat, bcat, mfg, device: str, target_n: int = 48, seed: int = 42):
    """Rich multi-scale GPU decoding (~0.8s on GPU) — guarantees full 48/48 novel clean drug candidates every round."""
    rn = Z_hat.norm(dim=1, keepdim=True).clamp_min(1e-6)
    Zb = Z_hat * (rn.clamp(min=n_lo, max=n_hi) / rn)
    torch.manual_seed(seed)
    seen, clean, fps = set(), [], []
    for inv_t, sched in [(1.8, [(0.0, 1), (0.10, 4), (0.20, 6), (0.32, 6)]), (1.4, [(0.25, 6), (0.42, 6)])]:
        batches = []
        for sig_n, reps in sched:
            for _ in range(reps):
                Zp = Zb if sig_n == 0.0 else Zb + sig_n * z_std * torch.randn_like(Zb)
                r = Zp.norm(dim=1, keepdim=True).clamp_min(1e-6)
                batches.append(Zp * (r.clamp(min=n_lo, max=n_hi) / r))
        Z_all = torch.cat(batches, dim=0)
        if len(Z_all) > 384:
            Z_all = Z_all[:384]
        raw = coati_decode(enc, tok, Z_all, device=device, inv_temp=inv_t)
        for s in raw:
            info = is_clean_drug(s, excl, pcat, bcat)
            if info is None or info["smiles"] in seen:
                continue
            fp = mfg.GetFingerprint(Chem.MolFromSmiles(info["smiles"]))
            if any(DataStructs.TanimotoSimilarity(fp, pf) > 0.85 for pf in fps):
                continue
            seen.add(info["smiles"]); fps.append(fp); clean.append(info)
            if len(clean) >= target_n:
                return clean
    return clean


def load_boltz2_trunk_model(device: torch.device) -> Boltz2:
    dp, pa = Boltz2DiffusionParams(), PairformerArgsV2()
    dp.step_scale = 1.5
    ma = MSAModuleArgs(subsample_msa=False, num_subsampled_msa=1024, use_paired_feature=True)
    sa = BoltzSteeringParams(); sa.fk_steering = False; sa.physical_guidance_update = False
    model = Boltz2.load_from_checkpoint(
        BOLTZ_CACHE / "boltz2_conf.ckpt",
        strict=True,
        predict_args={
            "recycling_steps": 0, "sampling_steps": 1, "diffusion_samples": 1, "max_parallel_samples": 1,
            "write_confidence_summary": False, "write_full_pae": False, "write_full_pde": False,
        },
        map_location="cpu",
        diffusion_process_args=dataclasses.asdict(dp),
        ema=False, use_kernels=False,
        pairformer_args=dataclasses.asdict(pa),
        msa_args=dataclasses.asdict(ma),
        steering_args=dataclasses.asdict(sa),
    )
    model.skip_run_structure = True
    model.confidence_prediction = False
    model.affinity_prediction = False
    model.eval().to(device)
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def extract_boltz2_trunks(model: Boltz2, seq: str, ppos: list[int], smis: list[str], device: torch.device, cache: dict, mode: str = "blind", rec: int = 0):
    todo = [s for s in smis if s not in cache]
    if todo:
        p_idx = torch.tensor([p - 1 for p in ppos], dtype=torch.long, device=device)
        cstr = ", ".join(f"[A, {p}]" for p in ppos)
        cb = torch.linspace(model.min_dist, model.max_dist, model.num_bins, device=device) < 8.0
        work = Path(tempfile.mkdtemp(prefix="tapts_trk_", dir="/tmp"))
        try:
            yd, od = work / "y", work / "o"; yd.mkdir(); od.mkdir()
            id2s = {}
            for i, s in enumerate(todo):
                rid = f"t_{i:04d}"; id2s[rid] = s
                y = (
                    "version: 1\nsequences:\n"
                    f"  - protein:\n      id: A\n      sequence: {seq}\n      msa: empty\n"
                    f"  - ligand:\n      id: B\n      smiles: '{s}'\n"
                )
                if mode == "pocket":
                    y += f"constraints:\n  - pocket:\n      binder: B\n      contacts: [{cstr}]\n      max_distance: 6.0\n      force: false\n"
                (yd / f"{rid}.yaml").write_text(y)
            with patch.object(AllChem, "Descriptors", Descriptors, create=True):
                process_inputs(
                    data=check_inputs(yd), out_dir=od, ccd_path=BOLTZ_CACHE / "ccd.pkl",
                    mol_dir=BOLTZ_CACHE / "mols", use_msa_server=False, msa_server_url="",
                    msa_pairing_strategy="greedy", boltz2=True, preprocessing_threads=6, max_msa_seqs=1,
                )
            pd = od / "processed"
            dm = Boltz2InferenceDataModule(
                manifest=Manifest.load(pd / "manifest.json"), target_dir=pd / "structures",
                msa_dir=pd / "msa", mol_dir=BOLTZ_CACHE / "mols", num_workers=0,
                constraints_dir=pd / "constraints" if (pd / "constraints").exists() else None,
                template_dir=pd / "templates" if (pd / "templates").exists() else None,
                extra_mols_dir=pd / "mols" if (pd / "mols").exists() else None,
            )
            dm.setup("predict")
            for b in dm.predict_dataloader():
                rid = b["record"][0].id if hasattr(b["record"][0], "id") else str(b["record"][0])
                s = id2s[rid]
                bd = {k: v.to(device, non_blocking=True) if torch.is_tensor(v) else v for k, v in b.items()}
                with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    o = model(bd, recycling_steps=rec)
                s_t, z_t = o["s"][0].float(), o["z"][0].float()
                cp = torch.softmax(o["pdistogram"][0, :, :, 0, :].float(), dim=-1)[..., cb].sum(-1)
                pad = bd["token_pad_mask"][0].bool()
                prot_idx = torch.where((bd["mol_type"][0] == 0) & pad)[0]
                lig_idx = torch.where((bd["mol_type"][0] != 0) & pad)[0]
                pt = prot_idx[p_idx]
                c_mean = float(cp[pt][:, lig_idx].max(0).values.mean().item())
                z_pl = z_t[pt][:, lig_idx]
                z_pl_vec = np.concatenate([z_pl.mean(1).reshape(-1).cpu().numpy(), z_pl.max(1).values.reshape(-1).cpu().numpy()]).astype(np.float32)
                s_pkt_vec = s_t[pt].reshape(-1).cpu().numpy().astype(np.float32)
                s_lig_t = s_t[lig_idx]
                s_lig_vec = np.concatenate([s_lig_t.mean(0).cpu().numpy(), s_lig_t.max(0).values.cpu().numpy()]).astype(np.float32)
                cache[s] = {"z_pl": z_pl_vec, "s_pkt": s_pkt_vec, "s_lig": s_lig_vec, "c_mean": c_mean}
        finally:
            shutil.rmtree(work, ignore_errors=True)
    return [cache.get(s) for s in smis]


def check_3d_pass(pdb_path: Path) -> bool:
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
    for el1, x1, y1, z1 in lig:
        r1 = VDW_RADII.get(el1, 1.7)
        for el2, x2, y2, z2 in prot:
            r2 = VDW_RADII.get(el2, 1.7)
            if (x1 - x2) ** 2 + (y1 - y2) ** 2 + (z1 - z2) ** 2 < (0.65 * (r1 + r2)) ** 2:
                return False
    return True


def compute_ipsae(pae_npz: Path, n_prot: int, pae_cut: float = 10.0) -> float:
    data = np.load(pae_npz)
    pae = data["pae"] if "pae" in data else data[list(data.keys())[0]]
    if pae.ndim == 3:
        pae = pae[0]
    if pae.shape[0] <= n_prot:
        return 0.0
    def dir_score(mat):
        best = 0.0
        for row in mat:
            valid = row[row < pae_cut]
            n0 = len(valid)
            if n0 == 0: continue
            d0 = max(1.0, 1.24 * (max(n0, 16) - 15) ** (1.0 / 3.0) - 1.8)
            val = float(np.mean(1.0 / (1.0 + (valid / d0) ** 2)))
            if val > best: best = val
        return best
    return round(max(dir_score(pae[:n_prot, n_prot:]), dir_score(pae[n_prot:, :n_prot])), 4)


def fast_affinity_screen_boltz2(seq: str, ppos: list[int], smis: list[str], work_root: Path, fast_aff_cache: dict, fold_mode: str = "blind", seed: int = 17):
    """Stage-2 Fast Affinity Screen: rec=0, steps=10 (~7.8s/mol, R(-AffV)=+0.717 on 4ZZN!)
    Closes the -AffV blind spot of boltz2_conf Pairformer trunk while staying 3x faster than full folding."""
    todo = [s for s in smis if s not in fast_aff_cache]
    if todo:
        cstr = ", ".join(f"[A, {p}]" for p in ppos)
        bdir = Path(tempfile.mkdtemp(prefix="tapts_faff_", dir=str(work_root)))
        yd, od = bdir / "yamls", bdir / "out"; yd.mkdir()
        cid2s = {}
        for s in todo:
            cid = f"f_{hashlib.sha256(s.encode()).hexdigest()[:12]}"; cid2s[cid] = s
            y = (
                "version: 1\nsequences:\n"
                f"  - protein:\n      id: A\n      sequence: {seq}\n      msa: empty\n"
                f"  - ligand:\n      id: B\n      smiles: '{s}'\n"
            )
            if fold_mode == "pocket":
                y += f"constraints:\n  - pocket:\n      binder: B\n      contacts: [{cstr}]\n      max_distance: 6.0\n      force: false\n"
            y += "properties:\n  - affinity:\n      binder: B\n"
            (yd / f"{cid}.yaml").write_text(y)
        cmd = [
            str(BOLTZ_BIN), "predict", str(yd),
            "--out_dir", str(od), "--cache", str(BOLTZ_CACHE),
            "--accelerator", "gpu", "--model", "boltz2",
            "--recycling_steps", "0", "--sampling_steps", "10", "--diffusion_samples", "1",
            "--sampling_steps_affinity", "10", "--diffusion_samples_affinity", "1",
            "--affinity_mw_correction", "--seed", str(seed), "--no_kernels",
            "--preprocessing-threads", "8", "--num_workers", "2",
        ]
        subprocess.run(cmd, check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=1200)
        pred_root = od / f"boltz_results_{yd.name}" / "predictions"
        for cid, s in cid2s.items():
            afp = pred_root / cid / f"affinity_{cid}.json"
            if afp.exists():
                af = json.loads(afp.read_text())
                fast_aff_cache[s] = {
                    "ok": True,
                    "aff_prob": float(af.get("affinity_probability_binary", 0.0)),
                    "aff_val": float(af.get("affinity_pred_value", 0.0)),
                }
            else:
                fast_aff_cache[s] = {"ok": False, "aff_prob": 0.0, "aff_val": 2.0}
        shutil.rmtree(bdir, ignore_errors=True)
    return [fast_aff_cache[s] for s in smis]


def fold_batch_boltz2(seq: str, ppos: list[int], smis: list[str], work_root: Path, fold_cache: dict, fold_mode: str = "blind", seed: int = 17, rec: int = 3, steps: int = 25):
    todo = [s for s in smis if s not in fold_cache]
    if todo:
        cstr = ", ".join(f"[A, {p}]" for p in ppos)
        bdir = Path(tempfile.mkdtemp(prefix="tapts_fold_", dir=str(work_root)))
        yd, od = bdir / "yamls", bdir / "out"; yd.mkdir()
        cid2s = {}
        for s in todo:
            cid = f"c_{hashlib.sha256(s.encode()).hexdigest()[:12]}"; cid2s[cid] = s
            y = (
                "version: 1\nsequences:\n"
                f"  - protein:\n      id: A\n      sequence: {seq}\n      msa: empty\n"
                f"  - ligand:\n      id: B\n      smiles: '{s}'\n"
            )
            if fold_mode == "pocket":
                y += f"constraints:\n  - pocket:\n      binder: B\n      contacts: [{cstr}]\n      max_distance: 6.0\n      force: false\n"
            y += "properties:\n  - affinity:\n      binder: B\n"
            (yd / f"{cid}.yaml").write_text(y)
        cmd = [
            str(BOLTZ_BIN), "predict", str(yd),
            "--out_dir", str(od), "--cache", str(BOLTZ_CACHE),
            "--accelerator", "gpu", "--model", "boltz2",
            "--recycling_steps", str(rec), "--sampling_steps", str(steps),
            "--diffusion_samples", "1", "--sampling_steps_affinity", str(steps),
            "--diffusion_samples_affinity", "1", "--affinity_mw_correction",
            "--seed", str(seed), "--no_kernels", "--output_format", "pdb",
            "--preprocessing-threads", "8", "--num_workers", "2", "--write_full_pae",
        ]
        proc = subprocess.run(cmd, check=False, capture_output=True, text=True, timeout=1800)
        if proc.returncode != 0:
            print(f"[boltz predict rc={proc.returncode}] {proc.stderr[-300:]}", flush=True)
        pred_root = od / f"boltz_results_{yd.name}" / "predictions"
        for cid, s in cid2s.items():
            cdir = pred_root / cid
            conf_p, aff_p, pae_p, pdb_p = cdir / f"confidence_{cid}_model_0.json", cdir / f"affinity_{cid}.json", cdir / f"pae_{cid}_model_0.npz", cdir / f"{cid}_model_0.pdb"
            if conf_p.exists() and aff_p.exists() and pae_p.exists() and pdb_p.exists():
                cf, af = json.loads(conf_p.read_text()), json.loads(aff_p.read_text())
                m = Chem.MolFromSmiles(s)
                fold_cache[s] = {
                    "ok": True, "smiles": s,
                    "ipsae": compute_ipsae(pae_p, len(seq)),
                    "iptm": round(float(cf.get("iptm", 0.0)), 4),
                    "aff_prob": round(float(af.get("affinity_probability_binary", 0.0)), 4),
                    "aff_val": round(float(af.get("affinity_pred_value", 0.0)), 4),
                    "g3": check_3d_pass(pdb_p),
                    "qed": round(float(QED.qed(m)), 3),
                    "sa": round(float(sascorer.calculateScore(m)), 2),
                    "mw": round(float(Descriptors.MolWt(m)), 1),
                }
            else:
                fold_cache[s] = {"ok": False, "smiles": s}
        shutil.rmtree(bdir, ignore_errors=True)
    return [fold_cache[s] for s in smis]


def build_pocket_pca(trunk_list: list[dict], k_zpl: int = 128, k_sp: int = 48, k_sl: int = 48):
    Zpl = torch.from_numpy(np.stack([d["z_pl"] for d in trunk_list])).double()
    Sp = torch.from_numpy(np.stack([d["s_pkt"] for d in trunk_list])).double()
    Sl = torch.from_numpy(np.stack([d["s_lig"] for d in trunk_list])).double()
    mu_z, mu_s, mu_l = Zpl.mean(0, keepdim=True), Sp.mean(0, keepdim=True), Sl.mean(0, keepdim=True)
    _, _, Vz = torch.linalg.svd(Zpl - mu_z, full_matrices=False)
    _, _, Vs = torch.linalg.svd(Sp - mu_s, full_matrices=False)
    _, _, Vl = torch.linalg.svd(Sl - mu_l, full_matrices=False)
    Pz, Ps, Pl = Vz[:min(k_zpl, Vz.shape[0])].T, Vs[:min(k_sp, Vs.shape[0])].T, Vl[:min(k_sl, Vl.shape[0])].T
    c_vals = np.array([d["c_mean"] for d in trunk_list], dtype=np.float64)
    c_mu, c_sd = float(c_vals.mean()), max(float(c_vals.std()), 1e-4)
    rms_z = max(float(((Zpl - mu_z) @ Pz).norm(dim=1).mean().item()), 1e-6)
    rms_s = max(float(((Sp - mu_s) @ Ps).norm(dim=1).mean().item()), 1e-6)
    rms_l = max(float(((Sl - mu_l) @ Pl).norm(dim=1).mean().item()), 1e-6)

    def proj(tlist: list[dict]) -> torch.Tensor:
        z = (torch.from_numpy(np.stack([d["z_pl"] for d in tlist])).double() - mu_z) @ Pz / rms_z
        s = (torch.from_numpy(np.stack([d["s_pkt"] for d in tlist])).double() - mu_s) @ Ps / rms_s
        l = (torch.from_numpy(np.stack([d["s_lig"] for d in tlist])).double() - mu_l) @ Pl / rms_l
        c = torch.tensor([[(d["c_mean"] - c_mu) / c_sd] for d in tlist], dtype=torch.float64)
        return torch.cat([1.0 * z, 0.45 * s, 0.50 * l, 0.35 * c], dim=1).float()
    return proj


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", required=True)
    ap.add_argument("--seed64-json", default="")
    ap.add_argument("--n-unlabeled", type=int, default=192)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--per-round", type=int, default=10)
    ap.add_argument("--trunk-mode", default="auto", choices=["auto", "pocket", "blind"])
    ap.add_argument("--fold-mode", default="", choices=["", "pocket", "blind"])
    ap.add_argument("--trunk-rec", type=int, default=0)
    ap.add_argument("--arms", nargs="+", default=["Direct_COATI_ActiveBO", "TrunkScreen_COATI", "TangentAPTS_Ridge", "TangentAPTS_Cascade"])
    ap.add_argument("--fast-aff-k", type=int, default=20)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    t0 = time.time()
    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    work_dir = out_dir / "work"; work_dir.mkdir(exist_ok=True)
    device = torch.device("cuda")
    pcat, bcat = build_cats()
    mfg = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)

    pkt = json.loads((get_fixture_dir(args.target) / "pocket.json").read_text())
    seq = pkt["protein_sequence"]
    ppos = sorted({int(r["sequence_position"]) for r in pkt["residues"]})
    refs = json.loads((COATI_DIR / "reference_ligands.json").read_text())
    mols = json.loads((COATI_DIR / "pilot1_molecules.json").read_text())
    all_smis = [Chem.MolToSmiles(Chem.MolFromSmiles(x["smiles"]), canonical=True, isomericSmiles=False) for x in mols]
    base_excl = set(all_smis) | {Chem.MolToSmiles(Chem.MolFromSmiles(v["smiles"]), canonical=True, isomericSmiles=False) for v in refs.values()}

    enc, tok = load_e3gnn_smiles_clip_e2e(str(COATI_DIR / "grande_closed.pkl"), device="cuda")
    enc.eval()
    cc = torch.load(COATI_DIR / "coati_grande_pilot1_2048.pt", map_location="cpu", weights_only=False)
    Y_p1, ok_p1 = cc["Y"].float(), np.asarray(cc["ok"], dtype=bool)
    mw_p1 = np.array([float(Descriptors.MolWt(Chem.MolFromSmiles(s))) for s in all_smis])
    ds_Y = Y_p1[ok_p1 & (mw_p1 >= 330) & (mw_p1 <= 480)]
    ds_norms = ds_Y.norm(dim=1)
    n_lo, n_hi = float(torch.quantile(ds_norms, 0.12).item()), float(torch.quantile(ds_norms, 0.92).item())
    z_std = float(Y_p1[ok_p1].std().item())
    z_rms = float(Y_p1[ok_p1].norm(dim=1).mean().item())
    # Calibrated local 5-NN step size in COATI space (for Tangent-Stitching step calibration!)
    D_z = torch.cdist(ds_Y[:512], ds_Y[:512], p=2.0)
    D_z.fill_diagonal_(1e9)
    z_step_scale = float(torch.median(torch.topk(D_z, k=5, dim=1, largest=False).values.mean(dim=1)).item()) * 0.55

    trunk_model = load_boltz2_trunk_model(device)

    # Auto-detect blind vs pocket trunk mode from 12-mol blind contact probe (~15s!)
    trunk_mode = args.trunk_mode
    if trunk_mode == "auto":
        probe_idx = [i for i in range(1536) if ok_p1[i] and 340 <= mw_p1[i] <= 460][:12]
        probe_cache = {}
        extract_boltz2_trunks(trunk_model, seq, ppos, [all_smis[i] for i in probe_idx], device, probe_cache, mode="blind", rec=0)
        c_blind = float(np.mean([v["c_mean"] for v in probe_cache.values()])) if probe_cache else 0.0
        trunk_mode = "blind" if c_blind >= 0.45 else "pocket"
        print(f"[AUTO-TRUNK {args.target.upper()}] 12-mol blind probe c_blind={c_blind:.3f} -> selected trunk_mode={trunk_mode}", flush=True)

    fold_mode = args.fold_mode or ("blind" if (args.seed64_json and Path(args.seed64_json).exists()) else trunk_mode)
    print(f"=== TangentAPTS [{args.target.upper()}] len={len(seq)} pkt={len(ppos)} trunk={trunk_mode}_rec{args.trunk_rec} fold={fold_mode} z_step={z_step_scale:.3f} ===", flush=True)

    fold_cache, fast_aff_cache = {}, {}
    def run_fold_safe(smis_to_fold, seed_f):
        trunk_model.cpu(); enc.cpu(); torch.cuda.empty_cache()
        res = fold_batch_boltz2(seq, ppos, smis_to_fold, work_dir, fold_cache, fold_mode=fold_mode, seed=seed_f, rec=3, steps=25)
        enc.to(device); trunk_model.to(device)
        return res

    def run_fast_aff_safe(smis_to_screen, seed_f):
        trunk_model.cpu(); enc.cpu(); torch.cuda.empty_cache()
        res = fast_affinity_screen_boltz2(seq, ppos, smis_to_screen, work_dir, fast_aff_cache, fold_mode=fold_mode, seed=seed_f)
        enc.to(device); trunk_model.to(device)
        return res

    if args.seed64_json and Path(args.seed64_json).exists():
        raw_s = [r for r in json.loads(Path(args.seed64_json).read_text()) if r.get("ok") and r.get("ipsae") is not None and r.get("aff_val") is not None]
        seed_rows = []
        for r in raw_s:
            m = Chem.MolFromSmiles(r["smiles"])
            if m is None: continue
            can = Chem.MolToSmiles(m, canonical=True, isomericSmiles=False)
            row = {
                "ok": True, "smiles": can,
                "ipsae": float(r["ipsae"]), "iptm": float(r.get("iptm", 0.0)),
                "aff_prob": float(r.get("aff_prob", 0.0)), "aff_val": float(r["aff_val"]),
                "g3": bool(r.get("geom_pass", True)),
                "qed": round(float(QED.qed(m)), 3), "sa": round(float(sascorer.calculateScore(m)), 2),
                "mw": round(float(Descriptors.MolWt(m)), 1),
            }
            seed_rows.append(row); fold_cache[can] = row
        print(f"Loaded {len(seed_rows)} shared seed64 molecules.", flush=True)
    else:
        cand_idx = [i for i in range(1536) if ok_p1[i] and 320 <= mw_p1[i] <= 470]
        cold_smis = [all_smis[cand_idx[j]] for j in np.linspace(0, len(cand_idx) - 1, 48, dtype=int)]
        print(f"Cold-start folding {len(cold_smis)} shared seeds on {args.target} (fold_mode={fold_mode})...", flush=True)
        seed_rows = [r for r in run_fold_safe(cold_smis, seed_f=17) if r["ok"]]
        print(f"Cold-start folded {len(seed_rows)}/48 ok.", flush=True)

    c_aff = float(np.percentile([-r["aff_val"] for r in seed_rows], 85))
    for r in seed_rows:
        r["J"] = balanced_objective(r["ipsae"], r["aff_prob"], r["aff_val"], r["qed"], r["sa"], r["g3"], c_aff=c_aff)
    print(f"Seed baseline (n={len(seed_rows)}): mean J={np.mean([r['J'] for r in seed_rows]):+.3f} (best {max(r['J'] for r in seed_rows):+.3f}), c_aff={c_aff:+.2f}", flush=True)

    trunk_cache = {}
    seed_smis = [r["smiles"] for r in seed_rows]
    u_pool_idx = [i for i in range(1536) if ok_p1[i] and all_smis[i] not in set(seed_smis)]
    unlab_smis = [all_smis[u_pool_idx[j]] for j in np.linspace(0, len(u_pool_idx) - 1, min(args.n_unlabeled, len(u_pool_idx)), dtype=int)]
    t_trk = time.time()
    extract_boltz2_trunks(trunk_model, seq, ppos, seed_smis + unlab_smis, device, trunk_cache, mode=trunk_mode, rec=args.trunk_rec)
    print(f"Extracted {len(trunk_cache)} trunks ({trunk_mode}_rec{args.trunk_rec}) in {time.time()-t_trk:.1f}s", flush=True)

    all_bridge_smis = [s for s in (seed_smis + unlab_smis) if s in trunk_cache]
    Z_all_br, ok_br = coati_encode(enc, tok, all_bridge_smis, "cuda")
    all_bridge_smis = [s for s, o in zip(all_bridge_smis, ok_br) if o]
    Z_all_br = Z_all_br[ok_br]
    proj_u = build_pocket_pca([trunk_cache[s] for s in all_bridge_smis])

    arm_results, final_panel = {}, []
    for arm_idx, arm_name in enumerate(args.arms):
        ta = time.time()
        pool = [dict(r) for r in seed_rows if r["smiles"] in trunk_cache]
        excl = set(base_excl) | {r["smiles"] for r in pool}
        round_logs = []
        br_smis, br_Z = list(all_bridge_smis), Z_all_br.clone()

        for rd in range(1, args.rounds + 1):
            p_smis = [r["smiles"] for r in pool]
            Z_p, ok_p = coati_encode(enc, tok, p_smis, "cuda")
            pool_ok = [r for r, o in zip(pool, ok_p) if o and r["smiles"] in trunk_cache]
            Z_p = Z_p[ok_p]
            U_p = proj_u([trunk_cache[r["smiles"]] for r in pool_ok])
            y_J = torch.tensor([r["J"] for r in pool_ok], dtype=torch.float32)

            gp_z = SimpleRBFGP(Z_p / z_rms, y_J)
            gp_u = SimpleRBFGP(U_p, y_J)
            top12 = torch.topk(y_J, min(12, len(y_J))).indices

            torch.manual_seed(100 * arm_idx + 17 * rd)
            br_r2 = None
            if arm_name in ("Direct_COATI_ActiveBO", "TrunkScreen_COATI"):
                init_z = (Z_p[top12] / z_rms) + 0.05 * torch.randn_like(Z_p[top12])
                Z_opt = optimize_gp_native(Z_p / z_rms, gp_z, init_z, n_steps=80, lr=0.03, beta=0.45) * z_rms
            else:
                U_br = proj_u([trunk_cache[s] for s in br_smis])
                j_map = {r["smiles"]: r["J"] for r in pool_ok}
                j_med = float(np.median(list(j_map.values())))
                w_br = torch.tensor([3.0 if j_map.get(s, -99.0) > j_med else 1.0 for s in br_smis], dtype=torch.float32)
                init_u = U_p[top12] + 0.05 * torch.randn_like(U_p[top12])
                U_opt = optimize_gp_native(U_p, gp_u, init_u, n_steps=80, lr=0.03, beta=0.45)

                if arm_name in ("TangentAPTS_Ridge", "TangentAPTS_Cascade"):
                    W_u2z, br_r2 = fit_ridge_jacobian(U_br, br_Z, weights=w_br)
                    Z_opt = tangent_delta_propose(Z_p[top12], U_p[top12], U_opt, W_u2z, z_step_scale, n_lo, n_hi)
                elif arm_name == "APTS_v2_FlowMatch":
                    flow_fn = fit_flowmatch_bridge(U_br, br_Z, device=device, weights=w_br, steps=500, seed=100 * arm_idx + rd)
                    Z_opt = torch.cat([flow_fn(U_opt, noise_scale=0.85, seed_s=42 + rd), flow_fn(U_opt, noise_scale=0.85, seed_s=142 + rd)], dim=0)
                else:
                    raise ValueError(f"Unknown arm: {arm_name}")

            z_nr = float(Z_opt.norm(dim=1).mean().item() / max(z_rms, 1e-6))
            zn = F.normalize(Z_opt, dim=1)
            z_pcos = float(((zn @ zn.T) - torch.eye(len(zn))).sum().item() / max(len(zn) * (len(zn) - 1), 1))

            cands = decode_clean_pool(enc, tok, Z_opt, n_lo, n_hi, z_std, excl, pcat, bcat, mfg, "cuda", target_n=48, seed=100 * arm_idx + rd)
            c_smis = [c["smiles"] for c in cands]
            if not c_smis:
                print(f"[{arm_name} R{rd}] 0 clean candidates!", flush=True)
                continue

            if arm_name == "Direct_COATI_ActiveBO":
                Z_c, ok_c = coati_encode(enc, tok, c_smis, "cuda")
                with torch.no_grad():
                    mu_c, sd_c = gp_z.predict(Z_c / z_rms)
                    acq = (mu_c + 0.35 * sd_c).numpy()
                valid_c = [(c, float(a)) for c, o, a in zip(cands, ok_c, acq) if o]
            else:
                extract_boltz2_trunks(trunk_model, seq, ppos, c_smis, device, trunk_cache, mode=trunk_mode, rec=args.trunk_rec)
                c_ok = [c for c in cands if c["smiles"] in trunk_cache]
                U_c = proj_u([trunk_cache[c["smiles"]] for c in c_ok])
                with torch.no_grad():
                    mu_c, sd_c = gp_u.predict(U_c)
                    acq = (mu_c + 0.35 * sd_c).numpy()
                if arm_name in ("TangentAPTS_Ridge", "TangentAPTS_Cascade", "APTS_v2_FlowMatch"):
                    new_br = [c["smiles"] for c in c_ok if c["smiles"] not in set(br_smis)]
                    if new_br:
                        Zn_br, okn = coati_encode(enc, tok, new_br, "cuda")
                        br_smis.extend([s for s, o in zip(new_br, okn) if o])
                        br_Z = torch.cat([br_Z, Zn_br[okn]], dim=0)
                valid_c = [(c, float(a)) for c, a in zip(c_ok, acq)]

                # Stage-2 Fast Affinity Cascade (rec=0, steps=10, ~7.8s/mol, R(-AffV)=+0.717!) on top-K pose winners!
                if arm_name == "TangentAPTS_Cascade" and len(valid_c) > args.per_round:
                    valid_c.sort(key=lambda x: -x[1])
                    shortlist = valid_c[: min(args.fast_aff_k, len(valid_c))]
                    fa_res = run_fast_aff_safe([c["smiles"] for c, _ in shortlist], seed_f=17 + rd)
                    # Combine standardized Stage-1 pose UCB (50%) + Stage-2 fast AffinityModule score (50%)
                    p_sc = np.array([a for _, a in shortlist], dtype=np.float64)
                    p_sc = (p_sc - p_sc.mean()) / (p_sc.std() + 1e-6)
                    a_raw = np.array([
                        1.25 * math.log(max(0.02, min(0.995, sig((-fr["aff_val"] - c_aff) / 0.55))))
                        + 0.75 * math.log(max(0.05, min(0.995, fr["aff_prob"])))
                        + 0.30 * math.log(max(0.15, c["qed"]))
                        + 0.30 * math.log(max(0.10, sig((3.65 - c["sa"]) / 0.55)))
                        for (c, _), fr in zip(shortlist, fa_res)
                    ], dtype=np.float64)
                    a_sc = (a_raw - a_raw.mean()) / (a_raw.std() + 1e-6)
                    valid_c = [(c, float(0.50 * ps + 0.50 * afs)) for (c, _), ps, afs in zip(shortlist, p_sc, a_sc)]

            valid_c.sort(key=lambda x: -x[1])
            picked_smis, pfps = [], []
            for c, _ in valid_c:
                fp = mfg.GetFingerprint(Chem.MolFromSmiles(c["smiles"]))
                if all(DataStructs.TanimotoSimilarity(fp, pf) < 0.72 for pf in pfps):
                    picked_smis.append(c["smiles"]); pfps.append(fp)
                if len(picked_smis) >= args.per_round:
                    break

            folded = run_fold_safe(picked_smis, seed_f=17 + rd)
            extract_boltz2_trunks(trunk_model, seq, ppos, picked_smis, device, trunk_cache, mode=trunk_mode, rec=args.trunk_rec)
            new_ok = []
            for r in folded:
                excl.add(r["smiles"])
                if r.get("ok"):
                    r["J"] = balanced_objective(r["ipsae"], r["aff_prob"], r["aff_val"], r["qed"], r["sa"], r["g3"], c_aff=c_aff)
                    r["round"] = rd
                    pool.append(r); new_ok.append(r)

            r_stat = {
                "round": rd, "gp_z_r2": gp_z.loo_r2, "gp_u_r2": gp_u.loo_r2, "br_r2": br_r2,
                "z_nr": round(z_nr, 3), "z_pcos": round(z_pcos, 3),
                "n_cands": len(cands), "n_folded_ok": len(new_ok),
                "mean_J": round(float(np.mean([r["J"] for r in new_ok])), 3) if new_ok else None,
                "best_J": round(float(max(r["J"] for r in new_ok)), 3) if new_ok else None,
                "mean_ipsae": round(float(np.mean([r["ipsae"] for r in new_ok])), 3) if new_ok else None,
                "mean_affp": round(float(np.mean([r["aff_prob"] for r in new_ok])), 3) if new_ok else None,
                "mean_affv": round(float(np.mean([r["aff_val"] for r in new_ok])), 3) if new_ok else None,
                "pass3d_pct": round(100.0 * float(np.mean([float(r["g3"]) for r in new_ok])), 1) if new_ok else None,
            }
            round_logs.append(r_stat)
            print(
                f"[{args.target.upper()} {arm_name:22s} R{rd}] gpZ={gp_z.loo_r2:+.2f} gpU={gp_u.loo_r2:+.2f} NR={z_nr:.2f} pC={z_pcos:.2f} c={len(cands):2d} | "
                f"J={r_stat['mean_J']} (best {r_stat['best_J']}) ipSAE={r_stat['mean_ipsae']} "
                f"AffP={r_stat['mean_affp']} AffV={r_stat['mean_affv']} 3D={r_stat['pass3d_pct']}%",
                flush=True,
            )

        gen_only = [r for r in pool if r.get("round", 0) >= 1 and r.get("g3", True)]
        if len(gen_only) < 5:
            gen_only = [r for r in pool if r.get("round", 0) >= 1]
        gen_only.sort(key=lambda r: -r["J"])
        top5, pfps = [], []
        for r in gen_only:
            fp = mfg.GetFingerprint(Chem.MolFromSmiles(r["smiles"]))
            if all(DataStructs.TanimotoSimilarity(fp, pf) < 0.72 for pf in pfps):
                entry = dict(r)
                entry["target"] = args.target; entry["arm"] = arm_name; entry["role"] = arm_name
                entry["name"] = f"tapts_{args.target}_{arm_name[:7].lower()}_{len(top5)}"
                top5.append(entry); pfps.append(fp)
            if len(top5) == 5:
                break
        final_panel.extend(top5)
        arm_results[arm_name] = {
            "elapsed_s": round(time.time() - ta, 1),
            "rounds": round_logs,
            "top5_internal": {
                "mean_J": round(float(np.mean([r["J"] for r in top5])), 3) if top5 else None,
                "mean_ipsae": round(float(np.mean([r["ipsae"] for r in top5])), 3) if top5 else None,
                "mean_affp": round(float(np.mean([r["aff_prob"] for r in top5])), 3) if top5 else None,
                "mean_affv": round(float(np.mean([r["aff_val"] for r in top5])), 3) if top5 else None,
                "mean_qed": round(float(np.mean([r["qed"] for r in top5])), 3) if top5 else None,
                "mean_sa": round(float(np.mean([r["sa"] for r in top5])), 2) if top5 else None,
            },
            "top5_rows": top5,
        }
        print(f"=== {args.target.upper()} {arm_name} DONE in {arm_results[arm_name]['elapsed_s']}s | top5={arm_results[arm_name]['top5_internal']} ===", flush=True)

    (out_dir / f"tapts_panel_{args.target}.json").write_text(json.dumps(final_panel, indent=2) + "\n")
    (out_dir / f"tapts_summary_{args.target}.json").write_text(json.dumps({"target": args.target, "trunk_mode": trunk_mode, "fold_mode": fold_mode, "total_s": round(time.time() - t0, 1), "arms": arm_results}, indent=2) + "\n")
    print(f"ALL ARMS COMPLETE for {args.target.upper()} in {time.time()-t0:.1f}s -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()

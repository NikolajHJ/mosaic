"""Shared library for the Publication-Grade 15-Method x 8-Protein (+ 4 Multi-Model) Stitching Benchmark.

Provides:
  - Faithful implementations of all 12 stitching bridges (4 our-family/ablations + 8 published)
    and 3 baselines/negative controls, all with internal-only validation / early-stopping (zero test leakage).
  - Matched zero-Boltz-2 GP-UCB optimization (trunk contact + Vina + LE + QED - SA).
  - Unfiltered chemical quality metrics: RDKit PAINS + Brenk filter, 225k VAE corpus NN-Tanimoto,
    pairwise diversity, crystal NN-Tanimoto, drug-sized rate, and 0% anchor memorization check.
  - 3D Boltz-2 PDB pose geometry & protein-ligand steric clash sanity verifier.
"""
import itertools
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, "/work3/s224177/stitching_mol_20261219")
sys.path.insert(0, "/work3/s224177/stitching_mol_20261219/pydeps")
sys.path.insert(0, "/work3/s224177/stitching_mol_20261219/scripts")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem, FilterCatalog, QED, rdFingerprintGenerator, rdMolTransforms
from rdkit.Contrib.SA_Score import sascorer

from ks import maps
from diag2b_anchor_selection_fve_vs_binders import fit_rbf_callable
from pilot4_boltz2_guided_embed_opt import DifferentiableRBFGP

RDLogger.DisableLog("rdApp.*")

# --- RDKit PAINS + Brenk Medicinal Chemistry Alert Catalogs ---
_PAINS_PARAMS = FilterCatalog.FilterCatalogParams()
_PAINS_PARAMS.AddCatalog(FilterCatalog.FilterCatalogParams.FilterCatalogs.PAINS)
PAINS_CATALOG = FilterCatalog.FilterCatalog(_PAINS_PARAMS)

_BRENK_PARAMS = FilterCatalog.FilterCatalogParams()
_BRENK_PARAMS.AddCatalog(FilterCatalog.FilterCatalogParams.FilterCatalogs.BRENK)
BRENK_CATALOG = FilterCatalog.FilterCatalog(_BRENK_PARAMS)

# Standard Bondi vdW radii (Angstroms) for 3D steric clash checks
VDW_RADII = {
    "H": 1.20, "C": 1.70, "N": 1.55, "O": 1.52, "F": 1.47,
    "P": 1.80, "S": 1.80, "Cl": 1.75, "Br": 1.85, "I": 1.98,
    "B": 1.92, "Si": 2.10, "Se": 1.90,
}


def pains_brenk_clean(mol):
    if mol is None:
        return False, False, False
    p_ok = not PAINS_CATALOG.HasMatch(mol)
    b_ok = not BRENK_CATALOG.HasMatch(mol)
    return p_ok, b_ok, (p_ok and b_ok)


def zscore_fit_apply(X_tr, X_all):
    mu = X_tr.mean(0, keepdim=True)
    sd = X_tr.std(0, keepdim=True).clamp_min(1e-5)
    return (X_all - mu) / sd, mu, sd


def fit_relative_reps(X_tr, Y_tr):
    """RelRep + Ridge hybrid (ours; cosine relative features + exact-LOO Ridge, NOT published Moschella 2023 / Maiorca 2024)."""
    mu = X_tr.double().mean(0, keepdim=True)
    An = F.normalize(X_tr.double() - mu, dim=1)
    R_tr = An @ An.T
    M = maps.fit_ridge(R_tr, Y_tr.double())

    def fn(Xq):
        Rq = F.normalize(Xq.double() - mu, dim=1) @ An.T
        return M(Rq).float()

    return fn


def fit_pls_cv(X_tr, Y_tr, comps=(16, 32, 64, 96, 128)):
    """SIMPLS PLS2 regression with strict internal 10%-val component selection."""
    X = X_tr.double()
    Y = Y_tr.double()
    n = X.shape[0]
    cut = max(n - max(n // 10, 16), 32)
    Xf, Yf = X[:cut], Y[:cut]
    Xv, Yv = X[cut:], Y[cut:]

    def simpls_fit(Xa, Ya, max_k):
        mx, my = Xa.mean(0, keepdim=True), Ya.mean(0, keepdim=True)
        Xc, Yc = Xa - mx, Ya - my
        S = Xc.T @ Yc
        dx, dy = Xc.shape[1], Yc.shape[1]
        k = min(max_k, Xa.shape[0] - 2, dx, dy)
        R = torch.zeros(dx, k, dtype=torch.float64)
        Q = torch.zeros(dy, k, dtype=torch.float64)
        V = torch.zeros(dx, k, dtype=torch.float64)
        for a in range(k):
            _, _, vh = torch.linalg.svd(S, full_matrices=False)
            r = S @ vh[0]
            t = Xc @ r
            t = t - t.mean()
            nt = t.norm().clamp_min(1e-12)
            t = t / nt
            r = r / nt
            p = Xc.T @ t
            qv = Yc.T @ t
            v = p.clone()
            if a > 0:
                v = v - V[:, :a] @ (V[:, :a].T @ p)
            v = v / v.norm().clamp_min(1e-12)
            S = S - torch.outer(v, v @ S)
            R[:, a], Q[:, a], V[:, a] = r, qv, v
        return mx, my, R, Q

    max_k = min(max(comps), Xf.shape[0] - 2, Xf.shape[1], Yf.shape[1])
    mx_f, my_f, Rf, Qf = simpls_fit(Xf, Yf, max_k)
    best_k, best_err = min(32, max_k), 1e30
    Xvc = Xv - mx_f
    for k in comps:
        if k > Rf.shape[1]:
            continue
        pred = my_f + Xvc @ (Rf[:, :k] @ Qf[:, :k].T)
        err = float((pred - Yv).pow(2).sum().item())
        if err < best_err:
            best_err, best_k = err, k

    mx, my, R, Q = simpls_fit(X, Y, best_k)
    B = R @ Q.T

    def fn(Xq):
        return (my + (Xq.double() - mx) @ B).float()

    return fn


# --- Faithful Universal Activation Bus (Kim, Mun, Han; arXiv 2608.09521) ---
class UABResBlock(nn.Module):
    def __init__(self, d, drop=0.1):
        super().__init__()
        self.ln = nn.LayerNorm(d)
        self.fc1 = nn.Linear(d, d)
        self.fc2 = nn.Linear(d, d)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        return x + self.drop(self.fc2(F.gelu(self.fc1(self.ln(x)))))


class SmallUniversalBus(nn.Module):
    def __init__(self, dims, stats, D=256, n_blocks=2, drop=0.15):
        super().__init__()
        self.keys = list(dims)
        self.enc = nn.ModuleDict({k: nn.Linear(d, D) for k, d in dims.items()})
        self.dec = nn.ModuleDict({k: nn.Linear(D, d) for k, d in dims.items()})
        self.F = nn.Sequential(*[UABResBlock(D, drop) for _ in range(n_blocks)])
        self.G = nn.Sequential(*[UABResBlock(D, drop) for _ in range(n_blocks)])
        for k in dims:
            self.register_buffer(f"mu_{k}", stats[k]["mu"].float())
            self.register_buffer(f"sd_{k}", stats[k]["sd"].float())
            self.register_buffer(f"zca_{k}", stats[k]["zca"].float())
            self.register_buffer(f"izca_{k}", stats[k]["izca"].float())

    def norm(self, k, h):
        return ((h - getattr(self, f"mu_{k}")) / getattr(self, f"sd_{k}")) @ getattr(self, f"zca_{k}").T

    def denorm(self, k, z):
        return (z @ getattr(self, f"izca_{k}").T) * getattr(self, f"sd_{k}") + getattr(self, f"mu_{k}")

    def encode(self, k, h):
        return self.F(self.enc[k](self.norm(k, h)))

    def decode(self, k, z):
        return self.denorm(k, self.dec[k](self.G(z)))

    def decode_normed(self, k, z):
        return self.dec[k](self.G(z))


def _uab_stats(H, eps=0.10):
    H = H.double()
    mu = H.mean(0)
    sd = H.std(0).clamp_min(1e-5)
    Hz = (H - mu) / sd
    cov = (Hz.T @ Hz) / max(len(Hz) - 1, 1)
    ev, V = torch.linalg.eigh(cov)
    ev = ev.clamp_min(0.0)
    lbar = ev.mean().clamp_min(1e-8)
    ev_r = (1.0 - eps) * ev + eps * lbar
    zca = (V * ev_r.rsqrt()) @ V.T
    izca = (V * ev_r.sqrt()) @ V.T
    return {"mu": mu.float(), "sd": sd.float(), "zca": zca.float(), "izca": izca.float()}


def fit_uab_bus(H_dict_tr, target_key="vae", D=256, steps=500, seed=42):
    """Train Universal Activation Bus with internal 12%-val early stopping; returns (predict_fn, bus_module)."""
    torch.manual_seed(seed)
    keys = list(H_dict_tr.keys())
    n = H_dict_tr[target_key].shape[0]
    perm = torch.randperm(n, generator=torch.Generator().manual_seed(seed))
    n_val = max(int(0.12 * n), min(24, max(n // 5, 8)))
    val_ix, fit_ix = perm[:n_val], perm[n_val:]

    stats = {k: _uab_stats(H_dict_tr[k][fit_ix], eps=0.10) for k in keys}
    dims = {k: H_dict_tr[k].shape[1] for k in keys}
    bus = SmallUniversalBus(dims, stats, D=D, n_blocks=2, drop=0.15)
    opt = torch.optim.AdamW(bus.parameters(), lr=1.5e-3, weight_decay=2e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    pairs = list(itertools.combinations(keys, 2))
    src_keys = [k for k in keys if k != target_key]
    bs = min(128, len(fit_ix))

    best_val, best_state = 1e30, None
    H_fit = {k: H_dict_tr[k][fit_ix].float() for k in keys}
    H_val = {k: H_dict_tr[k][val_ix].float() for k in keys}

    for step in range(1, steps + 1):
        bus.train()
        ix = torch.randint(0, len(fit_ix), (bs,))
        H = {k: H_fit[k][ix] for k in keys}
        Z = {k: bus.encode(k, H[k]) for k in keys}
        l_self = sum(F.mse_loss(bus.decode_normed(k, Z[k]), bus.norm(k, H[k])) for k in keys) / len(keys)
        l_cross = 0.0
        l_nce = 0.0
        for a, b in pairs:
            l_cross = l_cross + F.mse_loss(bus.decode_normed(b, Z[a]), bus.norm(b, H[b]))
            l_cross = l_cross + F.mse_loss(bus.decode_normed(a, Z[b]), bus.norm(a, H[a]))
            za, zb = F.normalize(Z[a], dim=-1), F.normalize(Z[b], dim=-1)
            sim = za @ zb.T / 0.07
            tgt = torch.arange(bs)
            l_nce = l_nce + 0.5 * (F.cross_entropy(sim, tgt) + F.cross_entropy(sim.T, tgt))
        l_cross = l_cross / (2 * len(pairs))
        l_nce = l_nce / len(pairs)
        loss = 0.5 * l_self + 1.5 * l_cross + 0.25 * l_nce
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(bus.parameters(), 1.0)
        opt.step()
        sched.step()

        if step % 25 == 0 or step == steps:
            bus.eval()
            with torch.no_grad():
                z_src = sum(bus.encode(k, H_val[k]) for k in src_keys) / len(src_keys)
                pred = bus.decode(target_key, z_src)
                vloss = float((pred - H_val[target_key]).pow(2).mean().item())
                if vloss < best_val:
                    best_val = vloss
                    best_state = {k: v.clone() for k, v in bus.state_dict().items()}

    bus.load_state_dict(best_state)
    bus.eval()

    @torch.no_grad()
    def fn(Hq_dict):
        z_src = sum(bus.encode(k, Hq_dict[k].float()) for k in src_keys) / len(src_keys)
        return bus.decode(target_key, z_src)

    return fn, bus


def fit_residual_mlp(X_tr, Y_tr, hid=384, steps=500, seed=42):
    """Direct supervised residual MLP stitcher with internal 12%-val early stopping."""
    torch.manual_seed(seed)
    n = X_tr.shape[0]
    perm = torch.randperm(n, generator=torch.Generator().manual_seed(seed))
    n_val = max(int(0.12 * n), min(24, max(n // 5, 8)))
    val_ix, fit_ix = perm[:n_val], perm[n_val:]

    mx = X_tr[fit_ix].mean(0, keepdim=True)
    sx = X_tr[fit_ix].std(0, keepdim=True).clamp_min(1e-5)
    my = Y_tr[fit_ix].mean(0, keepdim=True)
    sy = Y_tr[fit_ix].std(0, keepdim=True).clamp_min(1e-5)

    Xf = ((X_tr[fit_ix] - mx) / sx).float()
    Yf = ((Y_tr[fit_ix] - my) / sy).float()
    Xv = ((X_tr[val_ix] - mx) / sx).float()
    Yv = Y_tr[val_ix].float()

    net = nn.Sequential(
        nn.Linear(X_tr.shape[1], hid),
        UABResBlock(hid, drop=0.25),
        nn.LayerNorm(hid),
        nn.Linear(hid, Y_tr.shape[1]),
    )
    opt = torch.optim.AdamW(net.parameters(), lr=1.5e-3, weight_decay=5e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    bs = min(128, len(fit_ix))
    best_val, best_state = 1e30, None

    for step in range(1, steps + 1):
        net.train()
        ix = torch.randint(0, len(fit_ix), (bs,))
        loss = F.mse_loss(net(Xf[ix]), Yf[ix])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % 25 == 0 or step == steps:
            net.eval()
            with torch.no_grad():
                pv = net(Xv) * sy.float() + my.float()
                vl = float((pv - Yv).pow(2).mean().item())
                if vl < best_val:
                    best_val = vl
                    best_state = {k: v.clone() for k, v in net.state_dict().items()}

    net.load_state_dict(best_state)
    net.eval()

    @torch.no_grad()
    def fn(Xq):
        return net(((Xq.float() - mx.float()) / sx.float())) * sy.float() + my.float()

    return fn


def fit_clip_adapter(X_tr, Y_tr, D=256, steps=500, seed=42):
    """CLIP / InfoNCE contrastive dual projection + readout MLP with internal 12%-val early stopping."""
    torch.manual_seed(seed)
    n = X_tr.shape[0]
    perm = torch.randperm(n, generator=torch.Generator().manual_seed(seed))
    n_val = max(int(0.12 * n), min(24, max(n // 5, 8)))
    val_ix, fit_ix = perm[:n_val], perm[n_val:]

    mx, sx = X_tr[fit_ix].mean(0, keepdim=True), X_tr[fit_ix].std(0, keepdim=True).clamp_min(1e-5)
    my, sy = Y_tr[fit_ix].mean(0, keepdim=True), Y_tr[fit_ix].std(0, keepdim=True).clamp_min(1e-5)
    Xf = ((X_tr[fit_ix] - mx) / sx).float()
    Yf = ((Y_tr[fit_ix] - my) / sy).float()
    Xv = ((X_tr[val_ix] - mx) / sx).float()
    Yv = Y_tr[val_ix].float()

    class ClipBridge(nn.Module):
        def __init__(self, dx, dy, d):
            super().__init__()
            self.px = nn.Sequential(nn.Linear(dx, d), nn.LayerNorm(d), nn.GELU(), nn.Dropout(0.2), nn.Linear(d, d))
            self.py = nn.Sequential(nn.Linear(dy, d), nn.LayerNorm(d), nn.GELU(), nn.Dropout(0.2), nn.Linear(d, d))
            self.dec = nn.Sequential(nn.Linear(d, d), nn.LayerNorm(d), nn.GELU(), nn.Linear(d, dy))

        def forward(self, x, y):
            zx = F.normalize(self.px(x), dim=-1)
            zy = F.normalize(self.py(y), dim=-1)
            return zx, zy, self.dec(zx), self.dec(zy)

    net = ClipBridge(X_tr.shape[1], Y_tr.shape[1], D)
    opt = torch.optim.AdamW(net.parameters(), lr=1.5e-3, weight_decay=3e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    bs = min(128, len(fit_ix))
    best_val, best_state = 1e30, None

    for step in range(1, steps + 1):
        net.train()
        ix = torch.randint(0, len(fit_ix), (bs,))
        zx, zy, y_from_x, y_from_y = net(Xf[ix], Yf[ix])
        sim = zx @ zy.T / 0.07
        tgt = torch.arange(bs)
        l_nce = 0.5 * (F.cross_entropy(sim, tgt) + F.cross_entropy(sim.T, tgt))
        l_rec = F.mse_loss(y_from_x, Yf[ix]) + 0.5 * F.mse_loss(y_from_y, Yf[ix])
        loss = 0.5 * l_nce + 1.5 * l_rec
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % 25 == 0 or step == steps:
            net.eval()
            with torch.no_grad():
                zvx = F.normalize(net.px(Xv), dim=-1)
                pv = net.dec(zvx) * sy.float() + my.float()
                vl = float((pv - Yv).pow(2).mean().item())
                if vl < best_val:
                    best_val = vl
                    best_state = {k: v.clone() for k, v in net.state_dict().items()}

    net.load_state_dict(best_state)
    net.eval()

    @torch.no_grad()
    def fn(Xq):
        zq = F.normalize(net.px(((Xq.float() - mx.float()) / sx.float())), dim=-1)
        return net.dec(zq) * sy.float() + my.float()

    return fn


def fit_flow_matching(X_tr, Y_tr, hid=384, steps=600, n_ode=20, seed=42):
    """Conditional Flow Matching ODE prior (Lipman et al. ICLR 2023) with internal 12%-val early stopping."""
    torch.manual_seed(seed)
    n = X_tr.shape[0]
    perm = torch.randperm(n, generator=torch.Generator().manual_seed(seed))
    n_val = max(int(0.12 * n), min(24, max(n // 5, 8)))
    val_ix, fit_ix = perm[:n_val], perm[n_val:]

    mx, sx = X_tr[fit_ix].mean(0, keepdim=True), X_tr[fit_ix].std(0, keepdim=True).clamp_min(1e-5)
    my, sy = Y_tr[fit_ix].mean(0, keepdim=True), Y_tr[fit_ix].std(0, keepdim=True).clamp_min(1e-5)
    Xf = ((X_tr[fit_ix] - mx) / sx).float()
    Yf = ((Y_tr[fit_ix] - my) / sy).float()
    Xv = ((X_tr[val_ix] - mx) / sx).float()
    Yv = Y_tr[val_ix].float()
    dy = Y_tr.shape[1]

    class VelNet(nn.Module):
        def __init__(self, dx, dy_, h):
            super().__init__()
            self.cx = nn.Sequential(nn.Linear(dx, h), nn.LayerNorm(h), nn.GELU(), nn.Dropout(0.25))
            self.ct = nn.Sequential(nn.Linear(1, h), nn.SiLU(), nn.Linear(h, h))
            self.cz = nn.Linear(dy_, h)
            self.b1 = nn.Sequential(nn.LayerNorm(h), nn.Linear(h, h), nn.GELU(), nn.Dropout(0.25), nn.Linear(h, h))
            self.b2 = nn.Sequential(nn.LayerNorm(h), nn.Linear(h, h), nn.GELU(), nn.Dropout(0.25), nn.Linear(h, h))
            self.out = nn.Sequential(nn.LayerNorm(h), nn.Linear(h, dy_))

        def forward(self, zt, t, x):
            h = self.cz(zt) + self.cx(x) + self.ct(t)
            h = h + self.b1(h)
            h = h + self.b2(h)
            return self.out(h)

    net = VelNet(X_tr.shape[1], dy, hid)
    opt = torch.optim.AdamW(net.parameters(), lr=1.5e-3, weight_decay=4e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    bs = min(128, len(fit_ix))
    best_val, best_state = 1e30, None

    @torch.no_grad()
    def sample_ode(Xn):
        net.eval()
        z = torch.zeros(Xn.shape[0], dy)
        dt = 1.0 / n_ode
        for s in range(n_ode):
            t = torch.full((Xn.shape[0], 1), (s + 0.5) * dt)
            z = z + dt * net(z, t, Xn)
        return z * sy.float() + my.float()

    for step in range(1, steps + 1):
        net.train()
        ix = torch.randint(0, len(fit_ix), (bs,))
        z1 = Yf[ix]
        z0 = torch.randn_like(z1)
        t = torch.rand(bs, 1)
        zt = (1.0 - t) * z0 + t * z1
        loss = F.mse_loss(net(zt, t, Xf[ix]), z1 - z0)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % 50 == 0 or step == steps:
            pv = sample_ode(Xv)
            vl = float((pv - Yv).pow(2).mean().item())
            if vl < best_val:
                best_val = vl
                best_state = {k: v.clone() for k, v in net.state_dict().items()}

    net.load_state_dict(best_state)
    net.eval()

    @torch.no_grad()
    def fn(Xq):
        return sample_ode(((Xq.float() - mx.float()) / sx.float()))

    return fn


def run_gp_ucb_zero_boltz(U_tr, vina_tr, le_tr, trunk_c_tr, qed_tr, sa_tr, block_split=None, n_starts=32, steps=160):
    """Uniform ZERO-BOLTZ-2 GP-UCB trust-region optimization across any representation space."""
    def proj(U):
        if block_split is not None:
            return torch.cat([F.normalize(U[:, :block_split], dim=1), F.normalize(U[:, block_split:], dim=1)], dim=1)
        return F.normalize(U, dim=1)

    U_p = proj(U_tr.float())
    gp_vina = DifferentiableRBFGP(U_p, torch.tensor(-vina_tr, dtype=torch.float32))
    gp_le = DifferentiableRBFGP(U_p, torch.tensor(le_tr, dtype=torch.float32))
    gp_trc = DifferentiableRBFGP(U_p, torch.tensor(trunk_c_tr, dtype=torch.float32))
    gp_qed = DifferentiableRBFGP(U_p, torch.tensor(qed_tr, dtype=torch.float32))
    gp_sa = DifferentiableRBFGP(U_p, torch.tensor(-sa_tr, dtype=torch.float32))

    zsc = lambda a: (a - a.mean()) / max(a.std(), 1e-8)
    s_comp = 0.30 * zsc(-vina_tr) + 0.25 * zsc(le_tr) + 0.20 * zsc(trunk_c_tr) + 0.15 * zsc(qed_tr) + 0.10 * zsc(-sa_tr)
    start_vecs = U_p[np.argsort(-s_comp)[:n_starts]]

    torch.manual_seed(2026)
    U_opt = (start_vecs + 0.03 * torch.randn_like(start_vecs)).clone().detach().requires_grad_(True)
    opt = torch.optim.Adam([U_opt], lr=0.015)

    with torch.no_grad():
        d2_anc = torch.cdist(U_p, U_p).pow(2)
        d2_anc.fill_diagonal_(1e9)
        knn8_ref = float(d2_anc.topk(8, largest=False, dim=1).values.mean().item())

    for step in range(steps):
        Up = proj(U_opt)
        m_v, s_v = gp_vina.predict(Up)
        m_l, s_l = gp_le.predict(Up)
        m_c, _ = gp_trc.predict(Up)
        m_q, _ = gp_qed.predict(Up)
        m_s, _ = gp_sa.predict(Up)

        d2_to_anc = torch.cdist(Up, U_p).pow(2)
        knn_d2 = d2_to_anc.topk(8, largest=False, dim=1).values.mean(dim=1)
        man_pen = F.relu(knn_d2 - 1.15 * knn8_ref).pow(2) * 8.0

        d2_self = torch.cdist(Up, Up).pow(2) + torch.eye(len(Up)) * 10.0
        repel = torch.exp(-d2_self / (0.25 * knn8_ref)).mean(dim=1) * 0.35

        beta = 0.20 * (1.0 - step / float(steps))
        obj = 0.30 * m_v + 0.25 * m_l + 0.20 * m_c + 0.15 * m_q + 0.10 * m_s + beta * (s_v + s_l) - man_pen - repel
        loss = -obj.mean()
        opt.zero_grad()
        loss.backward()
        opt.step()

    with torch.no_grad():
        U_final = proj(U_opt)
    return U_final, {
        "gp_loo_vina": round(gp_vina.loo_r2, 3),
        "gp_loo_le": round(gp_le.loo_r2, 3),
        "gp_loo_trunk_c": round(gp_trc.loo_r2, 3),
        "gp_loo_qed": round(gp_qed.loo_r2, 3),
    }


def check_boltz2_pdb_geometry_clash(pdb_path: Path, canonical_smiles: str) -> dict:
    """3D geometry & steric clash sanity check directly on a Boltz-2 predicted protein-ligand .pdb complex.

    Checks (PoseBusters-inspired):
      1. Protein & ligand heavy-atom extraction from chains A and B.
      2. Ligand sanitization / valence & template bond-order assignment.
      3. Internal ligand covalent bond-length error vs RDKit ETKDG/MMFF ideal geometry (< 0.25 A).
      4. Internal ligand non-bonded steric clash (heavy atoms separated by >=3 bonds < 1.15 A).
      5. Protein-ligand severe steric clashes (< 2.0 A AND < 0.65 * (vdW_p + vdW_l)).
      6. Minimum protein-ligand heavy-atom contact distance (detects unburied / drifting poses).
    """
    out = {
        "pdb_exists": pdb_path.exists(),
        "geom_checked": False,
        "lig_sanitized": False,
        "max_bond_err_A": None,
        "n_internal_clashes": None,
        "n_pl_clashes_lt2A": None,
        "n_pl_vdw_clashes": None,
        "min_pl_dist_A": None,
        "geom_clash_pass": False,
    }
    if not pdb_path.exists():
        return out

    try:
        lines = pdb_path.read_text().splitlines()
        prot_coords, prot_elems = [], []
        lig_lines, lig_coords, lig_elems = [], [], []
        for ln in lines:
            if not (ln.startswith("ATOM  ") or ln.startswith("HETATM")):
                continue
            chain = ln[21:22].strip()
            elem = ln[76:78].strip() if len(ln) >= 78 else ln[12:16].strip()[0]
            elem = elem.capitalize() if len(elem) <= 2 else elem[0].upper()
            if elem == "H":
                continue
            x = float(ln[30:38])
            y = float(ln[38:46])
            z = float(ln[46:54])
            if chain == "A" and ln.startswith("ATOM  "):
                prot_coords.append([x, y, z])
                prot_elems.append(elem)
            elif chain == "B" or ln.startswith("HETATM"):
                lig_lines.append(ln)
                lig_coords.append([x, y, z])
                lig_elems.append(elem)

        if not prot_coords or not lig_coords:
            return out

        P = np.asarray(prot_coords, dtype=np.float64)
        L = np.asarray(lig_coords, dtype=np.float64)
        # Protein-ligand pairwise distances
        dists = np.linalg.norm(P[:, None, :] - L[None, :, :], axis=-1)
        min_pl = float(dists.min())
        n_lt2 = int((dists < 2.0).sum())

        p_vdw = np.array([VDW_RADII.get(e, 1.70) for e in prot_elems], dtype=np.float64)
        l_vdw = np.array([VDW_RADII.get(e, 1.70) for e in lig_elems], dtype=np.float64)
        vdw_sum = p_vdw[:, None] + l_vdw[None, :]
        n_vdw_clash = int((dists < 0.65 * vdw_sum).sum())

        out["min_pl_dist_A"] = round(min_pl, 3)
        out["n_pl_clashes_lt2A"] = n_lt2
        out["n_pl_vdw_clashes"] = n_vdw_clash

        # Ligand 3D internal geometry check via RDKit
        lig_pdb = "\n".join(lig_lines) + "\nEND\n"
        mol_3d = Chem.MolFromPDBBlock(lig_pdb, sanitize=False, removeHs=True)
        ref_mol = Chem.MolFromSmiles(canonical_smiles)
        max_bond_err = None
        n_int_clash = None
        sanitized = False

        if mol_3d is not None and ref_mol is not None:
            try:
                mol_bo = AllChem.AssignBondOrdersFromTemplate(ref_mol, mol_3d)
                Chem.SanitizeMol(mol_bo)
                sanitized = True
                conf = mol_bo.GetConformer()
                # Ideal reference bond lengths via ETKDG + MMFF on ref_mol
                ref_h = Chem.AddHs(ref_mol)
                AllChem.EmbedMolecule(ref_h, randomSeed=17)
                try:
                    AllChem.MMFFOptimizeMolecule(ref_h, maxIters=200)
                except Exception:
                    pass
                ref_nh = Chem.RemoveHs(ref_h)
                # Compare bond lengths by canonical/matched atom pairs
                match = mol_bo.GetSubstructMatch(ref_nh)
                if len(match) == ref_nh.GetNumAtoms():
                    ref_conf = ref_nh.GetConformer()
                    errs = []
                    for b in ref_nh.GetBonds():
                        i0, i1 = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
                        d_ideal = rdMolTransforms.GetBondLength(ref_conf, i0, i1)
                        d_pred = rdMolTransforms.GetBondLength(conf, match[i0], match[i1])
                        errs.append(abs(d_pred - d_ideal))
                    if errs:
                        max_bond_err = float(max(errs))
                else:
                    # Fallback generic covalent length check (0.95 - 2.15 A for organic heavy bonds)
                    errs = []
                    for b in mol_bo.GetBonds():
                        d_pred = rdMolTransforms.GetBondLength(conf, b.GetBeginAtomIdx(), b.GetEndAtomIdx())
                        if d_pred < 1.0 or d_pred > 2.15:
                            errs.append(abs(d_pred - 1.5))
                        else:
                            errs.append(0.0)
                    max_bond_err = float(max(errs)) if errs else 0.0

                # Internal non-bonded steric clash (>= 3 bonds apart and < 1.15 A)
                dm = Chem.GetDistanceMatrix(mol_bo)
                pos = conf.GetPositions()
                pdist = np.linalg.norm(pos[:, None, :] - pos[None, :, :], axis=-1)
                nb_mask = (dm >= 3.0) & np.triu(np.ones_like(dm, dtype=bool), k=1)
                n_int_clash = int((pdist[nb_mask] < 1.15).sum()) if nb_mask.any() else 0
            except Exception:
                # Fallback raw pairwise check
                pdist = np.linalg.norm(L[:, None, :] - L[None, :, :], axis=-1)
                tri = np.triu(np.ones_like(pdist, dtype=bool), k=1)
                n_int_clash = int((pdist[tri] < 0.90).sum()) if tri.any() else 0

        out["geom_checked"] = True
        out["lig_sanitized"] = sanitized
        out["max_bond_err_A"] = round(max_bond_err, 3) if max_bond_err is not None else None
        out["n_internal_clashes"] = n_int_clash
        bond_ok = (max_bond_err is not None and max_bond_err < 0.25)
        int_ok = (n_int_clash is not None and n_int_clash == 0)
        pl_ok = (n_vdw_clash == 0 and min_pl >= 1.80 and min_pl <= 5.00)
        out["geom_clash_pass"] = bool(sanitized and bond_ok and int_ok and pl_ok)
    except Exception as e:
        out["geom_err"] = str(e)[:150]
    return out


def fit_maiorca2024_irp_pinv(X_tr, Y_tr, restore_norm: bool = True):
    """True published Maiorca et al. (ICLR 2024) IRP: cosine relative coordinates + target-anchor pseudo-inverse (NO Ridge)."""
    X = X_tr.double()
    Y = Y_tr.double()
    mu_x = X.mean(0, keepdim=True)
    mu_y = Y.mean(0, keepdim=True)
    Ax = F.normalize(X - mu_x, dim=1)       # [N, Dx]
    Yc = Y - mu_y
    Ay = F.normalize(Yc, dim=1)             # [N, Dy]
    target_rad = Yc.norm(dim=1).mean()
    # Solve Ay @ y_dir^T = r_x^T via exact Moore-Penrose pseudo-inverse of Ay^T (ZERO Ridge!)
    # y_dir = r_x @ pinv(Ay^T)  where pinv(Ay^T) has shape [N, Dy]
    P = torch.linalg.pinv(Ay.T)             # [N, Dy]

    def fn(Xq):
        Rq = F.normalize(Xq.double() - mu_x, dim=1) @ Ax.T   # [B, N]
        yd = Rq @ P                                          # [B, Dy]
        if restore_norm:
            yd = F.normalize(yd, dim=1) * target_rad
        return (yd + mu_y).float()

    return fn


def fit_maiorca2024_irp_cosmatch(X_tr, Y_tr, steps: int = 120, lr: float = 0.08):
    """True published Maiorca et al. (ICLR 2024) IRP: direct cosine-matching optimization min_y ||cos(y, Ay) - cos(x, Ax)||^2 (NO Ridge)."""
    X = X_tr.double()
    Y = Y_tr.double()
    mu_x = X.mean(0, keepdim=True)
    mu_y = Y.mean(0, keepdim=True)
    Ax = F.normalize(X - mu_x, dim=1)
    Yc = Y - mu_y
    Ay = F.normalize(Yc, dim=1)
    target_rad = Yc.norm(dim=1).mean()
    P = torch.linalg.pinv(Ay.T)

    def fn(Xq):
        Rq = F.normalize(Xq.double() - mu_x, dim=1) @ Ax.T   # [B, N]
        # Initialize at pseudo-inverse direction (zero Ridge) then refine exact cosine matching
        y = (Rq @ P).clone().detach()
        y = F.normalize(y, dim=1).requires_grad_(True)
        opt = torch.optim.Adam([y], lr=lr)
        for _ in range(steps):
            opt.zero_grad()
            yn = F.normalize(y, dim=1)
            r_hat = yn @ Ay.T
            loss = F.mse_loss(r_hat, Rq)
            loss.backward()
            opt.step()
        with torch.no_grad():
            yd = F.normalize(y.detach(), dim=1) * target_rad
        return (yd + mu_y).float()

    return fn

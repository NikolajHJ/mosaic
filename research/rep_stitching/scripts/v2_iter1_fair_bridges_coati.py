"""Stitching v2 — Iteration 1: Bug-Free, Fair Published-Bridge & Conformer-Denoiser Downstream Showdown on COATI 142M.

Fixes every concrete bug identified in the Phase 16B / Phase 18B audit:
  1. Native-geometry optimization with data-calibrated kNN trust region (NO forced F.normalize
     destroying radial scale in EB-Wiener/Raw/LinearOT, and NO orthogonal-sphere blowup to MW=700 Da
     in Old_NW / StandardZCA).
  2. Proper radial norm handling: shrinkage-free methods (EB-Wiener, LinearOT, Procrustes, FlowMatching)
     preserve relative radial magnitude within the physiological drug shell [p15, p90], while shrinking
     methods receive matched NormMatched restoration (plus raw-unfixed collapse logged transparently).
  3. Clean 9-arm apples-to-apples downstream comparison (strictly ZERO Boltz-2 during design):
       1. Direct_COATI_NoStitch     : GP-UCB directly in COATI Z-space (Vina+QED+SA, ZERO folding model)
       2. PlainRidge_Raw_NF         : Published Ridge on raw Protenix views + NormMatched
       3. StandardZCA_FixedTR_NF    : Published ZCA (eta=0) + fixed spherical kNN TR + NormMatched
       4. PlatosKey_Procrustes      : Published Orthogonal Procrustes (naturally norm-preserving)
       5. Maiorca2024_IRP_Pinv_NF   : Published Maiorca-2024 cosine pseudo-inverse + NormMatched
       6. LinearOT_BuresWass        : Published Linear Optimal Transport (Bures-Wasserstein map, zero shrinkage!)
       7. FlowMatching_Bridge       : Published Conditional Flow Matching velocity bridge (zero MSE shrinkage!)
       8. Old_NW_FixedTR_NF         : Previous custom NW (eta=0.85) with fixed spherical kNN TR + NormMatched
       9. EB_Wiener_TrueRadial      : 1-equation MMSE EB-Wiener denoiser with TRUE radial preservation
      10. EB_Wiener_PocketOnly      : 1-equation MMSE EB-Wiener on POCKET-INTERACTION views ONLY (z_pocket_lig + s_pocket, dropping redundant s_lig!)

Measures BOTH held-out retrieval (ID + OOD Fragment-to-Lead) AND generates 4 strictly blind-ranked
diverse drug-sized molecules per arm per target for full-accuracy Boltz-2 + Protenix Base downstream grading.
"""
import argparse
import json
import math
import sys
import time
import types
from concurrent.futures import ProcessPoolExecutor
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
import torch.nn as nn
import torch.nn.functional as F
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import Descriptors, QED, rdFingerprintGenerator
from rdkit.Contrib.SA_Score import sascorer

from coati.models.io.coati import load_e3gnn_smiles_clip_e2e
from dock_pilot1_vina import dock_one
from exp_coati_denovo_pilot import decode_coati_batch
from exp_coati_r2_medchem_clean import build_cats
from exp_coati_r5v2_strainfree_4zzn import STRAINED_SMARTS
from exp_phase18a_eb_wiener_and_nmridge_6p import (
    compute_noise_and_tot_covs,
    generalized_snr_decomp,
    inv_sqrt_psd,
    rbf_krr_predict,
    ridge_loo_predict,
)
from pilot1_stitch_eval import pca_project
from pilot12_boltz2_multimodel_cpu import build_views, eval_pred
from pilot4_boltz2_guided_embed_opt import DifferentiableRBFGP

RDLogger.DisableLog("rdApp.*")
ROOT = Path("/work3/s224177/stitching_mol_20261219")
HYPERVALENT_S = Chem.MolFromSmarts("[#16;X3,X4;H1,H2]")


def sig_np(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -20.0, 20.0)))


def znorm(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    return (x - x.mean()) / (x.std() + 1e-8)


def _dock_full(args):
    tgt, smi = args
    try:
        r = dock_one((0, smi, tgt, "rescore"))
        if r and r.get("ok") and r.get("vina") is not None:
            v = float(r["vina"])
            cs = float(r["cnn_score"]) if r.get("cnn_score") is not None else 0.5
            ca = float(r["cnn_aff"]) if r.get("cnn_aff") is not None else 6.0
            return smi, v, cs, ca
    except Exception:
        pass
    return smi, None, None, None


def is_clean_drugsized(smi: str, excl: set, pcat, bcat, mw_lo: float = 340.0, mw_hi: float = 480.0):
    if not smi or "." in smi:
        return None
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return None
    can = Chem.MolToSmiles(m, canonical=True, isomericSmiles=False)
    if can in excl:
        return None
    mw = float(Descriptors.MolWt(m))
    if not (mw_lo <= mw <= mw_hi):
        return None
    ha = m.GetNumHeavyAtoms()
    if ha < 22 or ha > 38:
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
    if sa > 3.80 or qed < 0.40:
        return None
    return {"smiles": can, "mw": round(mw, 1), "qed": round(qed, 3), "sa": round(sa, 2)}


def optimize_gp_native(
    U_tr: torch.Tensor,
    gp: DifferentiableRBFGP,
    init_pts: torch.Tensor,
    spherical: bool = False,
    n_steps: int = 80,
    lr: float = 0.03,
    beta: float = 0.40,
) -> torch.Tensor:
    """Data-calibrated native-geometry GP-UCB optimizer.

    - If spherical=True: optimizes on the unit sphere with trust radius calibrated to the
      training set's own 5-NN distance (prevents orthogonal-sphere blowup to MW=700 Da!).
    - If spherical=False: preserves true radial norm (NO F.normalize!) with kNN Euclidean
      trust region calibrated to the training set's own 5-NN distance and norm band [p05, p98].
    """
    U_ref = U_tr.float()
    with torch.no_grad():
        D_tr = torch.cdist(U_ref, U_ref, p=2.0)
        D_tr.fill_diagonal_(1e9)
        knn_d = torch.topk(D_tr, k=min(5, len(U_ref) - 1), dim=1, largest=False).values.mean(dim=1)
        r_trust = float(torch.quantile(knn_d, 0.85).item()) * 1.10
        r_repel = float(torch.median(knn_d).item()) * 0.65
        norms_tr = U_ref.norm(dim=1)
        n_lo = float(torch.quantile(norms_tr, 0.05).item())
        n_hi = float(torch.quantile(norms_tr, 0.98).item())

    X = init_pts.clone().detach().float().requires_grad_(True)
    opt = torch.optim.Adam([X], lr=lr)
    n_pts = len(X)
    eye = torch.eye(n_pts, dtype=torch.float32)

    for _ in range(n_steps):
        opt.zero_grad()
        if spherical:
            xn = F.normalize(X, dim=1)
        else:
            # Preserve relative radial norms cleanly inside observed manifold shell
            rn = X.norm(dim=1, keepdim=True).clamp_min(1e-6)
            rc = rn.clamp(min=n_lo, max=n_hi)
            xn = X * (rc / rn)

        mu, std = gp.predict(xn)
        ucb = mu + beta * std

        # Data-calibrated 5-NN trust region in native Euclidean metric
        d_to_tr = torch.cdist(xn, U_ref, p=2.0)
        d_k = torch.topk(d_to_tr, k=5, dim=1, largest=False).values.mean(dim=1)
        tr_pen = F.relu(d_k - r_trust).pow(2).sum() * (15.0 / max(r_trust ** 2, 1e-4))

        # Calibrated inter-trajectory repulsion (prevents collapse to a single corner!)
        d_self = torch.cdist(xn, xn, p=2.0) + eye * (r_repel * 2.0)
        rep_pen = F.relu(r_repel - d_self).pow(2).sum() * (3.0 / max(r_repel ** 2, 1e-4))

        loss = -ucb.sum() + tr_pen + rep_pen
        loss.backward()
        opt.step()

    with torch.no_grad():
        if spherical:
            return F.normalize(X, dim=1).float()
        rn = X.norm(dim=1, keepdim=True).clamp_min(1e-6)
        rc = rn.clamp(min=n_lo, max=n_hi)
        return (X * (rc / rn)).float()


def build_pocket_only_views(npz_main, npz_n2, n_mols, tr_idx, ok_mask):
    """Pocket-interaction ONLY views (z_pocket_lig + s_pocket) — drops redundant 2D s_lig!"""
    def lv(key, arr=npz_main, sl=slice(0, n_mols)):
        return torch.from_numpy(arr[key][sl].astype(np.float32))

    s_p_raw = lv("s_pocket_flat")
    s_p, mu_sp, V_sp = pca_project(s_p_raw[tr_idx], s_p_raw, k=192)
    z_pl_r = torch.cat([lv("z_pocket_lig_mean"), lv("z_pocket_lig_max")], dim=1)
    z_pl, mu_zpl, V_zpl = pca_project(z_pl_r[tr_idx], z_pl_r, k=256)
    X_all = torch.cat([s_p.float(), z_pl.float()], dim=1)

    n_noise = len(npz_n2["ok"])
    nw_idx = np.where(ok_mask[:n_noise] & npz_n2["ok"])[0]
    s_p_n2 = ((lv("s_pocket_flat", npz_n2, slice(0, n_noise)).double() - mu_sp.double()) @ V_sp.double()).float()
    z_pl_n2 = ((torch.cat([lv("z_pocket_lig_mean", npz_n2, slice(0, n_noise)), lv("z_pocket_lig_max", npz_n2, slice(0, n_noise))], dim=1).double() - mu_zpl.double()) @ V_zpl.double()).float()
    X_n2 = torch.cat([s_p_n2, z_pl_n2], dim=1)
    return X_all, X_all[nw_idx], X_n2[nw_idx]


def fit_eb_wiener(X_tr, X_n1, X_n2, Y_tr):
    mu_x, S_tot, S_noise = compute_noise_and_tot_covs(X_tr, X_n1, X_n2)
    W_n, S_n_half, Q, gamma, _ = generalized_snr_decomp(S_tot, S_noise, noise_reg_frac=0.05)
    best_tau, best_mse = 1.0, float("inf")
    Yc = Y_tr.double() - Y_tr.double().mean(0, keepdim=True)
    for tau in (0.25, 0.5, 1.0, 2.0, 4.0):
        g_w = gamma / (gamma + tau)
        F_w = W_n @ (Q * g_w[None, :]) @ Q.T @ S_n_half
        Ztr = (X_tr.double() - mu_x) @ F_w
        Zc = Ztr - Ztr.mean(0, keepdim=True)
        _, _, a = ridge_loo_predict(Ztr.float(), Y_tr, Ztr[:2].float())
        U, S, _ = torch.linalg.svd(Zc, full_matrices=False)
        S2 = S * S
        sh = S2 / (S2 + a)
        h = (U * U) @ sh
        res = (Yc - U @ (sh[:, None] * (U.T @ Yc))) / torch.clamp(1.0 - h[:, None], min=1e-4)
        mse = float((res * res).mean().item())
        if mse < best_mse:
            best_mse, best_tau = mse, tau
    g_w = gamma / (gamma + best_tau)
    F_w = W_n @ (Q * g_w[None, :]) @ Q.T @ S_n_half
    return mu_x, F_w, best_tau


def fit_procrustes(X_tr, Y_tr, k=192):
    mu_x = X_tr.mean(0, keepdim=True).double()
    mu_y = Y_tr.mean(0, keepdim=True).double()
    Xc = X_tr.double() - mu_x
    Yc = Y_tr.double() - mu_y
    _, _, Vhx = torch.linalg.svd(Xc, full_matrices=False)
    _, _, Vhy = torch.linalg.svd(Yc, full_matrices=False)
    ke = min(k, Vhx.shape[0], Vhy.shape[0])
    Px, Py = Vhx[:ke].T, Vhy[:ke].T
    Sx, Sy = Xc @ Px, Yc @ Py
    U, _, Vt = torch.linalg.svd(Sx.T @ Sy, full_matrices=False)
    R = U @ Vt
    scale = float((Sy.norm() / (Sx.norm() + 1e-8)).item())

    def pred(Xq):
        return ((((Xq.double() - mu_x) @ Px) @ R) * scale @ Py.T + mu_y).float()
    return pred


def fit_linear_ot_bw(X_tr, Y_tr, k=192, reg=0.05):
    """Published Linear Optimal Transport (Bures-Wasserstein Gaussian Monge map) in aligned PCA subspace.
    Preserves full target covariance (zero MSE shrinkage!)."""
    mu_x = X_tr.mean(0, keepdim=True).double()
    mu_y = Y_tr.mean(0, keepdim=True).double()
    Xc = X_tr.double() - mu_x
    Yc = Y_tr.double() - mu_y
    _, _, Vhx = torch.linalg.svd(Xc, full_matrices=False)
    _, _, Vhy = torch.linalg.svd(Yc, full_matrices=False)
    ke = min(k, Vhx.shape[0], Vhy.shape[0])
    Px, Py = Vhx[:ke].T, Vhy[:ke].T
    Sx, Sy = Xc @ Px, Yc @ Py
    # Align rotation first via Procrustes so OT matches semantic axes, then apply exact Bures-Wasserstein transport!
    U, _, Vt = torch.linalg.svd(Sx.T @ Sy, full_matrices=False)
    R = U @ Vt
    Sx_r = Sx @ R
    n = max(len(Sx_r) - 1, 1)
    Cx = (Sx_r.T @ Sx_r) / n
    Cy = (Sy.T @ Sy) / n
    Cx = 0.5 * (Cx + Cx.T) + reg * (Cx.trace() / ke) * torch.eye(ke, dtype=torch.float64)
    Cy = 0.5 * (Cy + Cy.T) + reg * (Cy.trace() / ke) * torch.eye(ke, dtype=torch.float64)
    ex, Vx = torch.linalg.eigh(Cx)
    ex = ex.clamp_min(1e-8)
    Cx_half = (Vx * ex.sqrt()[None, :]) @ Vx.T
    Cx_mhalf = (Vx * ex.rsqrt()[None, :]) @ Vx.T
    M = Cx_half @ Cy @ Cx_half
    M = 0.5 * (M + M.T)
    em, Vm = torch.linalg.eigh(M)
    M_half = (Vm * em.clamp_min(1e-8).sqrt()[None, :]) @ Vm.T
    T = Cx_mhalf @ M_half @ Cx_mhalf  # Exact Monge map pushing N(0, Cx) -> N(0, Cy)!

    def pred(Xq):
        return ((((Xq.double() - mu_x) @ Px) @ R) @ T @ Py.T + mu_y).float()
    return pred


def fit_maiorca2024_pinv(X_tr, Y_tr, n_anc=256):
    idx = np.linspace(0, len(X_tr) - 1, min(n_anc, len(X_tr)), dtype=int)
    Ax = F.normalize(X_tr[idx].float(), dim=1)
    Ay = F.normalize(Y_tr[idx].float(), dim=1)
    pinv_Ay = torch.linalg.pinv(Ay.double()).float()
    y_norm = float(Y_tr.norm(dim=1).mean().item())

    def pred(Xq, restore_norm=True):
        Rx = F.normalize(Xq.float(), dim=1) @ Ax.T
        Yh = Rx @ pinv_Ay.T
        if restore_norm:
            return F.normalize(Yh, dim=1) * y_norm
        return Yh
    return pred


class CondFlowNet(nn.Module):
    def __init__(self, d_cond, d_z=256, hid=384):
        super().__init__()
        self.cp = nn.Sequential(nn.Linear(d_cond, hid), nn.LayerNorm(hid), nn.SiLU())
        self.net = nn.Sequential(
            nn.Linear(d_z + hid + 1, hid), nn.LayerNorm(hid), nn.SiLU(),
            nn.Linear(hid, hid), nn.LayerNorm(hid), nn.SiLU(),
            nn.Linear(hid, d_z),
        )

    def forward(self, zt, t, c):
        return self.net(torch.cat([zt, self.cp(c), t], dim=-1))


def fit_flow_bridge(U_tr, Y_tr, steps=700, bs=128, lr=1e-3, seed=17):
    torch.manual_seed(seed)
    mu_y = Y_tr.mean(0, keepdim=True)
    sd_y = Y_tr.std(0, keepdim=True).clamp_min(1e-4)
    Yn = (Y_tr - mu_y) / sd_y
    model = CondFlowNet(U_tr.shape[1], Y_tr.shape[1], hid=384)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    n = len(U_tr)
    model.train()
    for _ in range(steps):
        idx = torch.randint(0, n, (bs,))
        u, y1 = U_tr[idx], Yn[idx]
        y0 = torch.randn_like(y1)
        t = torch.rand(bs, 1)
        loss = F.mse_loss(model((1.0 - t) * y0 + t * y1, t, u), y1 - y0)
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    model.eval()

    @torch.no_grad()
    def sample(U_q, noise_scale=0.85, n_ode=20, seed_s=42):
        gen = torch.Generator().manual_seed(seed_s)
        z = torch.randn((len(U_q), mu_y.shape[1]), generator=gen) * noise_scale
        dt = 1.0 / n_ode
        for k in range(n_ode):
            t0 = torch.full((len(U_q), 1), k * dt)
            t1 = torch.full((len(U_q), 1), (k + 1) * dt)
            v0 = model(z, t0, U_q)
            v1 = model(z + dt * v0, t1, U_q)
            z = z + 0.5 * dt * (v0 + v1)
        return z * sd_y + mu_y

    return sample


def decode_and_select(
    enc, tok, Z_hat, tn_drug, n_lo, n_hi, z_std, excl, tgt, arm_lbl, short_tag,
    pcat, bcat, mfg, dk_cache, preserve_radial: bool = False, workers: int = 16,
):
    """Decode Z_hat cleanly, pre-deduplicate by Tanimoto<0.85 before docking (fast!), dock with GNINA,
    and blindly select top-4 diverse clean molecules (strictly zero Boltz-2)."""
    Zh = Z_hat.float()
    if preserve_radial:
        # Keep true relative radial norms softly clamped to physiological drug shell [n_lo, n_hi]
        rn = Zh.norm(dim=1, keepdim=True).clamp_min(1e-6)
        Z_base = Zh * (rn.clamp(min=n_lo, max=n_hi) / rn)
    else:
        Z_base = Zh * (tn_drug / (Zh.norm(dim=1, keepdim=True) + 1e-8))

    torch.manual_seed(42)
    batches = [Z_base]
    for sig, reps in [(0.10, 3), (0.20, 4), (0.32, 4)]:
        for _ in range(reps):
            Zp = Z_base + sig * z_std * torch.randn_like(Z_base)
            if preserve_radial:
                rn = Zp.norm(dim=1, keepdim=True).clamp_min(1e-6)
                Zp = Zp * (rn.clamp(min=n_lo, max=n_hi) / rn)
            else:
                Zp = Zp * (tn_drug / (Zp.norm(dim=1, keepdim=True) + 1e-8))
            batches.append(Zp)

    raw_dec = decode_coati_batch(enc, tok, torch.cat(batches, dim=0), device="cpu", batch_size=64, inv_temp=1.8, k=1, noise_scale=0.0)
    seen, clean, fps_pre = set(), [], []
    for s in raw_dec:
        info = is_clean_drugsized(s, excl, pcat, bcat)
        if info is None or info["smiles"] in seen:
            continue
        fp = mfg.GetFingerprint(Chem.MolFromSmiles(info["smiles"]))
        if any(DataStructs.TanimotoSimilarity(fp, pf) > 0.88 for pf in fps_pre):
            continue
        seen.add(info["smiles"])
        fps_pre.append(fp)
        clean.append(info)
        if len(clean) >= 24:
            break

    todo = [c["smiles"] for c in clean if c["smiles"] not in dk_cache]
    if todo:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            for s, v, cs, ca in ex.map(_dock_full, [(tgt, s) for s in todo]):
                if v is not None:
                    dk_cache[s] = (v, cs, ca)

    scored = []
    for c in clean:
        s = c["smiles"]
        if s not in dk_cache:
            continue
        v, cs, ca = dk_cache[s]
        q, sa, mw = c["qed"], c["sa"], c["mw"]
        p_v = float(sig_np((-v - 8.0) / 1.4))
        p_ca = float(sig_np((ca - 6.6) / 0.8))
        p_cs = max(0.08, min(0.995, cs))
        p_q = max(0.15, min(0.995, q))
        p_sa = float(sig_np((3.7 - sa) / 0.6))
        lp_sc = 1.35 * math.log(p_v) + 1.35 * math.log(p_ca) + 0.80 * math.log(p_cs) + 0.30 * math.log(p_q) + 0.25 * math.log(p_sa)
        scored.append({
            "target": tgt, "arm": arm_lbl, "role": arm_lbl, "smiles": s,
            "vina": round(v, 3), "cnn_score": round(cs, 3), "cnn_aff": round(ca, 3),
            "qed": q, "sa": sa, "mw": mw,
            "pains_brenk_free": True, "rank_sc": round(lp_sc, 3),
        })

    scored.sort(key=lambda x: -x["rank_sc"])
    picked, pfps = [], []
    for r in scored:
        fp = mfg.GetFingerprint(Chem.MolFromSmiles(r["smiles"]))
        if all(DataStructs.TanimotoSimilarity(fp, pf) < 0.72 for pf in pfps):
            picked.append(r); pfps.append(fp)
        if len(picked) == 4:
            break
    for j, r in enumerate(picked):
        r["name"] = f"v2i1_{short_tag}_{tgt}_{j}"
    return picked, len(clean)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--targets", nargs="+", default=["brd4", "2p15", "3zme", "4zzn"])
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()

    t0 = time.time()
    torch.set_num_threads(min(args.workers, 8))
    pcat, bcat = build_cats()
    mfg = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)

    mols = json.loads((ROOT / "data/pilot1_molecules.json").read_text())
    refs = json.loads((ROOT / "data/reference_ligands.json").read_text())
    all_smis = [Chem.MolToSmiles(Chem.MolFromSmiles(x["smiles"]), canonical=True, isomericSmiles=False) for x in mols]
    all_mw = np.array([float(Descriptors.MolWt(Chem.MolFromSmiles(s))) for s in all_smis], dtype=np.float64)
    all_qed = np.array([float(QED.qed(Chem.MolFromSmiles(s))) for s in all_smis], dtype=np.float64)
    all_sa = np.array([float(sascorer.calculateScore(Chem.MolFromSmiles(s))) for s in all_smis], dtype=np.float64)
    n_mols = len(all_smis)
    excl = set(all_smis) | {Chem.MolToSmiles(Chem.MolFromSmiles(v["smiles"]), canonical=True, isomericSmiles=False) for v in refs.values()}

    enc, tok = load_e3gnn_smiles_clip_e2e(str(ROOT / "external/coati/grande_closed.pkl"), device="cpu")
    enc.eval()
    c = torch.load(ROOT / "data/coati_grande_pilot1_2048.pt", map_location="cpu", weights_only=False)
    Y_all, ok_coati = c["Y"].float(), np.asarray(c["ok"], dtype=bool)
    print(f"Loaded COATI cache ({int(ok_coati.sum())}/{n_mols}) in {time.time()-t0:.1f}s", flush=True)

    for tgt in args.targets:
        tt0 = time.time()
        pm = np.load(ROOT / f"data/protenix_base_{tgt}_main.npz")
        pn = np.load(ROOT / f"data/protenix_base_{tgt}_noise2.npz")
        ok = pm["ok"][:n_mols].astype(bool) & ok_coati
        tr = np.array([i for i in range(1536) if ok[i]])
        te = np.array([i for i in range(1536, n_mols) if ok[i]])

        X, X1, X2, _ = build_views(pm, pn, n_mols, tr, ok)
        X = X.float()
        X_tr, X_te = X[tr], X[te]
        Y_tr, Y_te = Y_all[tr], Y_all[te]
        z_std = float(Y_tr.std().item())
        ds_mask = (all_mw[tr] >= 340.0) & (all_mw[tr] <= 480.0)
        ds_norms = Y_tr[ds_mask].norm(dim=1)
        tn_drug = float(ds_norms.mean().item())
        n_lo = float(torch.quantile(ds_norms, 0.15).item())
        n_hi = float(torch.quantile(ds_norms, 0.90).item())
        y_tr_norm = float(Y_tr.norm(dim=1).mean().item())

        px_c = np.asarray(pm["contact_prob"][:n_mols], dtype=np.float64)
        vrows = {r["idx"]: r for r in json.loads((ROOT / f"data/pilot1_vina_{tgt}.json").read_text())}
        vina = np.array([float(vrows[i]["vina"]) if i in vrows and vrows[i].get("ok") else -6.0 for i in range(n_mols)], dtype=np.float64)

        mw_pref = np.exp(-0.5 * ((all_mw[tr] - 410.0) / 55.0) ** 2)
        y_st_raw = 0.40 * znorm(px_c[tr]) + 0.40 * znorm(-vina[tr]) + 0.12 * znorm(all_qed[tr]) + 0.08 * znorm(-all_sa[tr]) + 0.25 * znorm(mw_pref)
        y_st = torch.tensor(znorm(y_st_raw), dtype=torch.float32)
        top16_st = torch.topk(y_st, 16).indices

        y_dr_raw = 0.72 * znorm(-vina[tr]) + 0.16 * znorm(all_qed[tr]) + 0.12 * znorm(-all_sa[tr]) + 0.25 * znorm(mw_pref)
        y_dr = torch.tensor(znorm(y_dr_raw), dtype=torch.float32)
        top16_dr = torch.topk(y_dr, 16).indices

        # --- Arm 1: Direct COATI (No Stitching, No Folding Model) ---
        y_rms = float(Y_tr.norm(dim=1).mean().item())
        Uy_tr = Y_tr / y_rms
        gp_dr = DifferentiableRBFGP(Uy_tr, y_dr)
        torch.manual_seed(17)
        Z_dr = optimize_gp_native(Uy_tr, gp_dr, Uy_tr[top16_dr] + 0.04 * torch.randn_like(Uy_tr[top16_dr]), spherical=False) * y_rms

        # --- Raw space native GP for Raw-input bridges (PlainRidge, Procrustes, Maiorca2024, LinearOT, FlowMatching) ---
        mu_r = X_tr.mean(0, keepdim=True)
        sc_r = float((X_tr - mu_r).norm(dim=1).mean().item())
        Ur_tr = (X_tr - mu_r) / sc_r
        gp_r = DifferentiableRBFGP(Ur_tr, y_st)
        torch.manual_seed(17)
        U_opt_r = optimize_gp_native(Ur_tr, gp_r, Ur_tr[top16_st] + 0.04 * torch.randn_like(Ur_tr[top16_st]), spherical=False)
        X_opt_r = U_opt_r * sc_r + mu_r

        # Arm 2: PlainRidge_Raw_NF
        yh_raw_te, _, _ = ridge_loo_predict(X_tr, Y_tr, X_te)
        Z_raw, _, _ = ridge_loo_predict(X_tr, Y_tr, X_opt_r)

        # Arm 3: StandardZCA_FixedTR_NF
        mu_z, S_tot, S_noise = compute_noise_and_tot_covs(X_tr, X1, X2)
        W_z, _, _, _ = inv_sqrt_psd(S_tot, eps_frac=0.10)
        Uz_tr = F.normalize(((X_tr.double() - mu_z) @ W_z).float(), dim=1)
        Uz_te = F.normalize(((X_te.double() - mu_z) @ W_z).float(), dim=1)
        gp_z = DifferentiableRBFGP(Uz_tr, y_st)
        torch.manual_seed(17)
        U_opt_z = optimize_gp_native(Uz_tr, gp_z, F.normalize(Uz_tr[top16_st] + 0.04 * torch.randn_like(Uz_tr[top16_st]), dim=1), spherical=True)
        yh_z_te, _, _ = ridge_loo_predict(Uz_tr, Y_tr, Uz_te)
        Z_z, _, _ = ridge_loo_predict(Uz_tr, Y_tr, U_opt_z)

        # Arm 4: PlatosKey_Procrustes
        f_proc = fit_procrustes(X_tr, Y_tr, k=192)
        yh_proc_te = f_proc(X_te)
        Z_proc = f_proc(X_opt_r)

        # Arm 5: Maiorca2024_IRP_Pinv_NF (plus log raw unfixed norm ratio!)
        f_m24 = fit_maiorca2024_pinv(X_tr, Y_tr, n_anc=256)
        yh_m24_raw = f_m24(X_te, restore_norm=False)
        m24_raw_nr = float(yh_m24_raw.norm(dim=1).mean().item() / y_tr_norm)
        yh_m24_te = f_m24(X_te, restore_norm=True)
        Z_m24 = f_m24(X_opt_r, restore_norm=True)

        # Arm 6: LinearOT_BuresWass (exact covariance-preserving optimal transport!)
        f_ot = fit_linear_ot_bw(X_tr, Y_tr, k=192, reg=0.05)
        yh_ot_te = f_ot(X_te)
        Z_ot = f_ot(X_opt_r)

        # Arm 7: FlowMatching_Bridge (generative ODE bridge on Raw-scaled features, zero MSE shrinkage!)
        Ur_te = (X_te - mu_r) / sc_r
        f_fm = fit_flow_bridge(Ur_tr, Y_tr, steps=700, bs=128, lr=1e-3, seed=17)
        yh_fm_te = f_fm(Ur_te, noise_scale=0.85, n_ode=20, seed_s=17)
        Z_fm = f_fm(U_opt_r, noise_scale=0.85, n_ode=20, seed_s=42)

        # Arm 8: Old_NW_FixedTR_NF (fixed spherical kNN TR -> zero collapse!)
        W_nw, _, _, _ = inv_sqrt_psd(0.15 * S_tot + 0.85 * S_noise, eps_frac=0.10)
        Unw_tr = F.normalize(((X_tr.double() - mu_z) @ W_nw).float(), dim=1)
        Unw_te = F.normalize(((X_te.double() - mu_z) @ W_nw).float(), dim=1)
        gp_nw = DifferentiableRBFGP(Unw_tr, y_st)
        torch.manual_seed(17)
        U_opt_nw = optimize_gp_native(Unw_tr, gp_nw, F.normalize(Unw_tr[top16_st] + 0.04 * torch.randn_like(Unw_tr[top16_st]), dim=1), spherical=True)
        yh_nw_r, _, _ = ridge_loo_predict(Unw_tr, Y_tr, Unw_te)
        yh_nw_k, _ = rbf_krr_predict(Unw_tr, Y_tr, Unw_te)
        yh_nw_te = 0.5 * yh_nw_r + 0.5 * yh_nw_k
        Z_nw_r, _, _ = ridge_loo_predict(Unw_tr, Y_tr, U_opt_nw)
        Z_nw_k, _ = rbf_krr_predict(Unw_tr, Y_tr, U_opt_nw)
        Z_nw = 0.5 * Z_nw_r + 0.5 * Z_nw_k

        # Arm 9: EB_Wiener_TrueRadial (TRUE radial preservation — NO F.normalize!)
        mu_w, F_w, tau_w = fit_eb_wiener(X_tr, X1, X2, Y_tr)
        Xw_tr = ((X_tr.double() - mu_w) @ F_w).float()
        Xw_te = ((X_te.double() - mu_w) @ F_w).float()
        w_rms = float(Xw_tr.norm(dim=1).mean().item())
        Uw_tr = Xw_tr / max(w_rms, 1e-6)
        gp_w = DifferentiableRBFGP(Uw_tr, y_st)
        torch.manual_seed(17)
        U_opt_w = optimize_gp_native(Uw_tr, gp_w, Uw_tr[top16_st] + 0.04 * torch.randn_like(Uw_tr[top16_st]), spherical=False)
        Xw_opt = U_opt_w * w_rms
        yh_w_r, _, _ = ridge_loo_predict(Xw_tr, Y_tr, Xw_te)
        yh_w_k, _ = rbf_krr_predict(Xw_tr, Y_tr, Xw_te)
        yh_w_te = 0.5 * yh_w_r + 0.5 * yh_w_k
        Z_w_r, _, _ = ridge_loo_predict(Xw_tr, Y_tr, Xw_opt)
        Z_w_k, _ = rbf_krr_predict(Xw_tr, Y_tr, Xw_opt)
        Z_w = 0.5 * Z_w_r + 0.5 * Z_w_k

        # Arm 10: EB_Wiener_PocketOnly (ONLY z_pocket_lig + s_pocket — drops redundant s_lig!)
        Xp, Xp1, Xp2 = build_pocket_only_views(pm, pn, n_mols, tr, ok)
        Xp_tr, Xp_te = Xp[tr], Xp[te]
        mu_p, F_p, tau_p = fit_eb_wiener(Xp_tr, Xp1, Xp2, Y_tr)
        Xpw_tr = ((Xp_tr.double() - mu_p) @ F_p).float()
        Xpw_te = ((Xp_te.double() - mu_p) @ F_p).float()
        pw_rms = float(Xpw_tr.norm(dim=1).mean().item())
        Upw_tr = Xpw_tr / max(pw_rms, 1e-6)
        gp_pw = DifferentiableRBFGP(Upw_tr, y_st)
        torch.manual_seed(17)
        U_opt_pw = optimize_gp_native(Upw_tr, gp_pw, Upw_tr[top16_st] + 0.04 * torch.randn_like(Upw_tr[top16_st]), spherical=False)
        Xpw_opt = U_opt_pw * pw_rms
        yh_pw_r, _, _ = ridge_loo_predict(Xpw_tr, Y_tr, Xpw_te)
        yh_pw_k, _ = rbf_krr_predict(Xpw_tr, Y_tr, Xpw_te)
        yh_pw_te = 0.5 * yh_pw_r + 0.5 * yh_pw_k
        Z_pw_r, _, _ = ridge_loo_predict(Xpw_tr, Y_tr, Xpw_opt)
        Z_pw_k, _ = rbf_krr_predict(Xpw_tr, Y_tr, Xpw_opt)
        Z_pw = 0.5 * Z_pw_r + 0.5 * Z_pw_k

        arms = [
            ("Direct_COATI_NoStitch",    "direct", None,      Z_dr,  True),
            ("PlainRidge_Raw_NF",        "ridge",  yh_raw_te, Z_raw, False),
            ("StandardZCA_FixedTR_NF",   "zca",    yh_z_te,   Z_z,   False),
            ("PlatosKey_Procrustes",     "proc",   yh_proc_te,Z_proc,True),
            ("Maiorca2024_IRP_Pinv_NF",  "m24",    yh_m24_te, Z_m24, False),
            ("LinearOT_BuresWass",       "lot",    yh_ot_te,  Z_ot,  True),
            ("FlowMatching_Bridge",      "flow",   yh_fm_te,  Z_fm,  True),
            ("Old_NW_FixedTR_NF",        "oldnw",  yh_nw_te,  Z_nw,  False),
            ("EB_Wiener_TrueRadial",     "ebw",    yh_w_te,   Z_w,   True),
            ("EB_Wiener_PocketOnly",     "ebwpkt", yh_pw_te,  Z_pw,  True),
        ]

        dk_cache, panel, meta = {}, [], {"target": tgt, "m24_raw_norm_ratio": round(m24_raw_nr, 3), "tau_ebw": tau_w, "tau_pkt": tau_p, "arms": {}}
        for arm_lbl, stag, yh_te, Z_hat, pres_rad in arms:
            ev = eval_pred(yh_te, Y_te) if yh_te is not None else {"r1": None, "fve": None, "cos": None}
            raw_nr = round(float(yh_te.norm(dim=1).mean().item() / y_tr_norm), 3) if yh_te is not None else 1.0
            opt_pcos = round(float((F.normalize(Z_hat, dim=1) @ F.normalize(Z_hat, dim=1).T).mean().item()), 3)
            picked, n_clean = decode_and_select(
                enc, tok, Z_hat, tn_drug, n_lo, n_hi, z_std, excl, tgt, arm_lbl, stag,
                pcat, bcat, mfg, dk_cache, preserve_radial=pres_rad, workers=args.workers,
            )
            panel.extend(picked)
            meta["arms"][arm_lbl] = {
                "r1": ev["r1"], "fve": ev["fve"], "cos": ev["cos"], "raw_norm_ratio": raw_nr,
                "opt_pairwise_cos": opt_pcos, "n_clean": n_clean, "n_picked": len(picked),
                "mean_vina": round(float(np.mean([r["vina"] for r in picked])), 3) if picked else None,
                "mean_cnn_aff": round(float(np.mean([r["cnn_aff"] for r in picked])), 3) if picked else None,
                "mean_cnn_sc": round(float(np.mean([r["cnn_score"] for r in picked])), 3) if picked else None,
                "mean_mw": round(float(np.mean([r["mw"] for r in picked])), 1) if picked else None,
            }
            print(
                f"[{tgt.upper():4s} {arm_lbl:26s}] R@1={str(ev['r1']):>6s} FVE={str(ev['fve']):>7s} NR={raw_nr:.2f} pCos={opt_pcos:.2f} | "
                f"clean={n_clean:2d} pick={len(picked)} Vina={meta['arms'][arm_lbl]['mean_vina']} "
                f"CNNaff={meta['arms'][arm_lbl]['mean_cnn_aff']} CNNsc={meta['arms'][arm_lbl]['mean_cnn_sc']} MW={meta['arms'][arm_lbl]['mean_mw']}",
                flush=True,
            )

        meta["elapsed_s"] = round(time.time() - tt0, 1)
        (ROOT / f"data/boltz_panel_v2i1_{tgt}.json").write_text(json.dumps(panel, indent=2) + "\n")
        (ROOT / f"results/exp_v2i1_cpu_{tgt}.json").write_text(json.dumps(meta, indent=2) + "\n")
        print(f"=== V2 ITER 1 {tgt.upper()} COMPLETE: {len(panel)} mols in {meta['elapsed_s']}s ===", flush=True)


if __name__ == "__main__":
    main()

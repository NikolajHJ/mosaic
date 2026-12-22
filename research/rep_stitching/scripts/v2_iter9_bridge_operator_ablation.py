"""Stitching v2 — Iteration 9: Controlled Local-Delta Bridge Operator Ablation inside JointTangentAPTS.

Tests Oscar's hypothesis directly inside the active local-delta (JointTangentAPTS) loop on 2P15 & 21ER:
  Do the earlier operators that led on alignment in Iteration 1 (CovMatch/BW, StandardZCA, Noise-Whitened NW,
  Empirical-Bayes Wiener, Maiorca-2024 IRP) — which previously failed only under absolute-coordinate decoding —
  improve over PlainRidge when used as LOCAL-DELTA tangent operators, both unit-normalized and
  magnitude-preserving (preserving relative per-anchor step norms ||T(U_opt) - T(U_anc)||)?

Design (zero overengineering, strict apples-to-apples control, downstream-only judging):
  1. Never drops any operator via upstream proxies (cosine, R@1, or FVE). Diagnostic metrics (including
     raw relative L2 difference and per-anchor step-norm ratios, not just cosine) are logged purely
     for post-hoc mechanistic analysis.
  2. Controlled Active JointTangentAPTS Loop (matched budget):
     - Holds the exact same cold-start seeds, exact same rec=0 trunks, exact same gp_h, exact same H_opt,
       and exact same beta_chem=0.50; swaps ONLY the dU -> dZ_fold bridge operator (and optional magnitude
       preservation)!
     - Outputs diverse top-5 panel per operator for held-out Blind HF Boltz-2 + Full-3D Protenix + GNINA grading.
"""
import argparse
import json
import math
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "4")

import numpy as np
import torch
import torch.nn.functional as F
torch.set_num_threads(4)

from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem, Descriptors, QED, rdFingerprintGenerator
from rdkit.Contrib.SA_Score import sascorer

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
from v2_iter2c_tangent_stitch import (  # noqa: E402
    BOLTZ_CACHE,
    COATI_DIR,
    SimpleRBFGP,
    balanced_objective,
    build_cats,
    build_pocket_pca,
    coati_encode,
    decode_clean_pool,
    extract_boltz2_trunks,
    fold_batch_boltz2,
    get_fixture_dir,
    load_boltz2_trunk_model,
    load_e3gnn_smiles_clip_e2e,
    optimize_gp_native,
)

RDLogger.DisableLog("rdApp.*")

ALL_OPERATORS = [
    "PlainRidge",
    "CovMatch_BW",
    "StandardZCA_Ridge",
    "NW_NoiseWhitened",
    "EB_Wiener",
    "Maiorca2024_IRP",
    "PlainRidge_MagPres",
    "CovMatch_BW_MagPres",
    "EB_Wiener_MagPres",
]


def parse_op_spec(spec: str) -> tuple[str, bool]:
    if spec.endswith("_MagPres"):
        return spec[:-8], True
    return spec, False


def extract_boltz2_trunks_seeded(model, seq, ppos, smis, device, cache, mode="blind", rec=0, conformer_seed=42):
    """Exact Boltz-2 rec=0 trunk extractor with explicit RDKit conformer seed for genuine S_noise repeats."""
    orig_embed = AllChem.EmbedMolecule

    def embed_seeded(mol, options):
        options.randomSeed = int(conformer_seed) + int(bool(options.useRandomCoords))
        return orig_embed(mol, options)

    with patch.object(AllChem, "EmbedMolecule", embed_seeded):
        return extract_boltz2_trunks(model, seq, ppos, smis, device, cache, mode=mode, rec=rec)


def ridge_loo_fit(X_tr: torch.Tensor, Y_tr: torch.Tensor, alphas=None):
    """Exact closed-form LOO-CV SVD Ridge: Y_hat = (X - mu_x) @ W + mu_y."""
    if alphas is None:
        alphas = (1e-3, 1e-2, 5e-2, 0.2, 1.0, 5.0, 20.0, 100.0, 500.0)
    Xd, Yd = X_tr.double(), Y_tr.double()
    mu_x, mu_y = Xd.mean(0, keepdim=True), Yd.mean(0, keepdim=True)
    Xc, Yc = Xd - mu_x, Yd - mu_y
    U, S, Vh = torch.linalg.svd(Xc, full_matrices=False)
    S2 = S * S
    UtY = U.T @ Yc
    best_loss, best_a = float("inf"), alphas[0]
    for a in alphas:
        sh = S2 / (S2 + a)
        h = (U * U) @ sh
        res = (Yc - U @ (sh[:, None] * UtY)) / torch.clamp(1.0 - h[:, None], min=1e-4)
        loss = float((res * res).mean().item())
        if loss < best_loss:
            best_loss, best_a = loss, a
    W = Vh.T @ ((S / (S2 + best_a))[:, None] * UtY)
    r2 = 1.0 - best_loss / max(float((Yc * Yc).mean().item()), 1e-8)
    return mu_x, mu_y, W, best_a, round(r2, 4)


def compute_noise_and_tot_covs(X_tr: torch.Tensor, X_n1: torch.Tensor, X_n2: torch.Tensor):
    Xd = X_tr.double()
    mu = Xd.mean(0, keepdim=True)
    Xc = Xd - mu
    S_tot = (Xc.T @ Xc) / max(len(Xc) - 1, 1)
    S_tot = 0.5 * (S_tot + S_tot.T)
    diff = X_n1.double() - X_n2.double()
    S_noise = (diff.T @ diff) / max(2 * len(diff), 1)
    S_noise = 0.5 * (S_noise + S_noise.T)
    return mu, S_tot, S_noise


def inv_sqrt_psd(M: torch.Tensor, eps_frac: float = 0.10):
    ev, V = torch.linalg.eigh(M)
    tr_scale = float(torch.clamp(ev, min=0.0).mean().item())
    eps = eps_frac * max(tr_scale, 1e-8)
    ev_c = torch.clamp(ev, min=0.0) + eps
    return (V * ev_c.rsqrt()[None, :]) @ V.T


def generalized_snr_decomp(S_tot: torch.Tensor, S_noise: torch.Tensor, noise_reg_frac: float = 0.05):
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


def fit_bridge_operator(op_name: str, U_tr: torch.Tensor, Y_tr: torch.Tensor, U_n1: torch.Tensor, U_n2: torch.Tensor):
    """Fit any Iteration-1 bridge operator T: U -> Z, returning a callable `predict(U_q)` + meta dict."""
    if op_name == "PlainRidge":
        mu_x, mu_y, W, best_a, r2 = ridge_loo_fit(U_tr, Y_tr)

        def pred(Uq: torch.Tensor) -> torch.Tensor:
            return (mu_y + (Uq.double() - mu_x) @ W).float()

        return pred, {"alpha": best_a, "loo_r2": r2}

    if op_name == "CovMatch_BW":
        mu_x, mu_y, W, best_a, r2 = ridge_loo_fit(U_tr, Y_tr)
        Yc = Y_tr.double() - mu_y
        Yh = mu_y + (U_tr.double() - mu_x) @ W
        mu_yh = Yh.mean(0, keepdim=True)
        Yhc = Yh - mu_yh
        n, d = max(len(Yc) - 1, 1), Yc.shape[1]
        reg = 0.05
        C_yh = (Yhc.T @ Yhc) / n
        C_yt = (Yc.T @ Yc) / n
        C_yh = 0.5 * (C_yh + C_yh.T) + reg * (C_yh.trace() / d) * torch.eye(d, dtype=torch.float64)
        C_yt = 0.5 * (C_yt + C_yt.T) + reg * (C_yt.trace() / d) * torch.eye(d, dtype=torch.float64)
        eh, Vh_c = torch.linalg.eigh(C_yh)
        Ch_h = (Vh_c * eh.clamp_min(1e-8).sqrt()[None, :]) @ Vh_c.T
        Ch_mh = (Vh_c * eh.clamp_min(1e-8).rsqrt()[None, :]) @ Vh_c.T
        M = 0.5 * (Ch_h @ C_yt @ Ch_h + (Ch_h @ C_yt @ Ch_h).T)
        em, Vm = torch.linalg.eigh(M)
        T_bw = Ch_mh @ ((Vm * em.clamp_min(1e-8).sqrt()[None, :]) @ Vm.T) @ Ch_mh
        cm_blend = 0.80

        def pred(Uq: torch.Tensor) -> torch.Tensor:
            yh = mu_y + (Uq.double() - mu_x) @ W
            y_cm = mu_y + (yh - mu_yh) @ T_bw
            return ((1.0 - cm_blend) * yh + cm_blend * y_cm).float()

        return pred, {"alpha": best_a, "loo_r2": r2, "cm_blend": cm_blend}

    if op_name == "StandardZCA_Ridge":
        mu_u, S_tot, _ = compute_noise_and_tot_covs(U_tr, U_n1, U_n2)
        W_z = inv_sqrt_psd(S_tot, eps_frac=0.10)
        Uz_tr = F.normalize(((U_tr.double() - mu_u) @ W_z).float(), dim=1)
        mu_x, mu_y, W_r, best_a, r2 = ridge_loo_fit(Uz_tr, Y_tr)

        def pred(Uq: torch.Tensor) -> torch.Tensor:
            uz = F.normalize(((Uq.double() - mu_u) @ W_z).float(), dim=1)
            return (mu_y + (uz.double() - mu_x) @ W_r).float()

        return pred, {"alpha": best_a, "loo_r2": r2}

    if op_name == "NW_NoiseWhitened":
        mu_u, S_tot, S_noise = compute_noise_and_tot_covs(U_tr, U_n1, U_n2)
        eta = 0.85
        M_nw = (1.0 - eta) * S_tot + eta * S_noise
        W_nw = inv_sqrt_psd(M_nw, eps_frac=0.10)
        Unw_tr = F.normalize(((U_tr.double() - mu_u) @ W_nw).float(), dim=1)
        mu_x, mu_y, W_r, best_a, r2 = ridge_loo_fit(Unw_tr, Y_tr)

        def pred(Uq: torch.Tensor) -> torch.Tensor:
            unw = F.normalize(((Uq.double() - mu_u) @ W_nw).float(), dim=1)
            return (mu_y + (unw.double() - mu_x) @ W_r).float()

        return pred, {"alpha": best_a, "loo_r2": r2, "eta": eta}

    if op_name == "EB_Wiener":
        mu_u, S_tot, S_noise = compute_noise_and_tot_covs(U_tr, U_n1, U_n2)
        W_n, S_n_half, Q, gamma, _ = generalized_snr_decomp(S_tot, S_noise, noise_reg_frac=0.05)
        best_tau, best_r2, best_state = 1.0, -1e9, None
        for tau in (0.25, 0.5, 1.0, 2.0, 4.0):
            g_w = gamma / (gamma + tau)
            F_w = W_n @ (Q * g_w[None, :]) @ Q.T @ S_n_half
            Uw_tr = ((U_tr.double() - mu_u) @ F_w).float()
            mu_x, mu_y, W_r, best_a, r2 = ridge_loo_fit(Uw_tr, Y_tr)
            if r2 > best_r2:
                best_r2, best_tau = r2, tau
                best_state = (F_w, mu_x, mu_y, W_r, best_a, r2)
        F_w, mu_x, mu_y, W_r, best_a, r2 = best_state

        def pred(Uq: torch.Tensor) -> torch.Tensor:
            uw = ((Uq.double() - mu_u) @ F_w).float()
            return (mu_y + (uw.double() - mu_x) @ W_r).float()

        return pred, {"tau": best_tau, "alpha": best_a, "loo_r2": r2}

    if op_name == "Maiorca2024_IRP":
        # Relative Representation Cosine Pseudo-Inverse (exact Iteration 1 Arm 5)
        n_anc = min(192, len(U_tr))
        idx = np.linspace(0, len(U_tr) - 1, n_anc, dtype=int)
        mu_u = U_tr.mean(0, keepdim=True).double()
        mu_y = Y_tr.mean(0, keepdim=True).double()
        Au = F.normalize((U_tr[idx].double() - mu_u), dim=1)
        Ay = F.normalize((Y_tr[idx].double() - mu_y), dim=1)
        # Regularized pseudo-inverse of Ay so small-N noisy anchors don't explode
        Ua, Sa, Vha = torch.linalg.svd(Ay, full_matrices=False)
        reg_pinv = 0.05 * float(Sa[0].item())
        pinv_Ay = Vha.T @ ((Sa / (Sa * Sa + reg_pinv * reg_pinv))[:, None] * Ua.T)

        def pred(Uq: torch.Tensor) -> torch.Tensor:
            Ru = F.normalize((Uq.double() - mu_u), dim=1) @ Au.T
            return (Ru @ pinv_Ay.T + mu_y).float()

        return pred, {"n_anc": n_anc}

    raise ValueError(f"Unknown operator: {op_name}")


def joint_tangent_propose_with_op(
    Z_anc: torch.Tensor,
    U_anc: torch.Tensor,
    H_opt: torch.Tensor,
    op_pred,
    z_rms: float,
    gamma_z: float,
    beta_chem: float,
    z_step_scale: float,
    n_lo: float,
    n_hi: float,
    preserve_mag: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Unified Joint Tangent Step using an arbitrary bridge operator T: U -> Z via local delta.
    - preserve_mag=False: per-anchor unit normalization (original JointTangentAPTS).
    - preserve_mag=True : preserves relative per-anchor step magnitudes ||T(U_opt) - T(U_anc)||
                          using only a single global batch RMS normalization (clamped to [0.35, 2.2]x).
    Returns (Z_props [3*K, d_z], dZ_fold_unit [K, d_z], dZ_fold_raw [K, d_z]).
    """
    d_u = U_anc.shape[1]
    U_opt = H_opt[:, :d_u].float()
    dZ_fold_raw = (op_pred(U_opt) - op_pred(U_anc.float())).float()
    dZ_fold_unit = F.normalize(dZ_fold_raw, dim=1)
    Z_anc_scaled = (Z_anc.float() / max(z_rms, 1e-6)) * gamma_z
    dZ_chem_raw = (H_opt[:, d_u:] - Z_anc_scaled).float()
    if preserve_mag:
        rms_f = dZ_fold_raw.norm(dim=1).mean().clamp_min(1e-6)
        rms_c = dZ_chem_raw.norm(dim=1).mean().clamp_min(1e-6)
        dZ_comb = (dZ_fold_raw / rms_f) + beta_chem * (dZ_chem_raw / rms_c)
        rms_comb = dZ_comb.norm(dim=1).mean().clamp_min(1e-6)
        dZ_vec = dZ_comb / rms_comb
        # Clamp per-anchor relative multiplier cleanly to [0.35, 2.2] so relative magnitude is preserved without blowup
        vn = dZ_vec.norm(dim=1, keepdim=True).clamp_min(1e-6)
        dZ_step = dZ_vec * (vn.clamp(min=0.35, max=2.20) / vn)
    else:
        dZ_chem = F.normalize(dZ_chem_raw, dim=1)
        dZ_step = F.normalize(dZ_fold_unit + beta_chem * dZ_chem, dim=1)
    props = []
    for alpha in (0.45, 0.85, 1.30):
        Zp = Z_anc.float() + (alpha * z_step_scale) * dZ_step
        rn = Zp.norm(dim=1, keepdim=True).clamp_min(1e-6)
        props.append(Zp * (rn.clamp(min=n_lo, max=n_hi) / rn))
    return torch.cat(props, dim=0), dZ_fold_unit, dZ_fold_raw


def eval_cv_operators(U_all: torch.Tensor, Z_all: torch.Tensor, U_n1: torch.Tensor, U_n2: torch.Tensor, k: int = 8):
    """Strict 8-fold CV alignment (R@1, R@5, FVE) + local-delta directional cosine on kNN pairs."""
    n = len(U_all)
    folds = np.array_split(np.arange(n), k)
    # Build real nearest-neighbor pairs in U space on held-out points to test local-delta direction quality!
    with torch.no_grad():
        D_u = torch.cdist(U_all, U_all, p=2.0)
        D_u.fill_diagonal_(1e9)
        nn_idx = torch.topk(D_u, k=3, dim=1, largest=False).indices.numpy()  # [n, 3]

    out = {}
    base_ops = ["PlainRidge", "CovMatch_BW", "StandardZCA_Ridge", "NW_NoiseWhitened", "EB_Wiener", "Maiorca2024_IRP"]
    for op in base_ops:
        Y_hat = torch.zeros_like(Z_all)
        delta_cos = []
        for fi in range(k):
            te = folds[fi]
            tr = np.concatenate([folds[j] for j in range(k) if j != fi])
            pred, meta = fit_bridge_operator(op, U_all[tr], Z_all[tr], U_n1, U_n2)
            Y_hat[te] = pred(U_all[te])
            # Evaluate local delta T(U_te) - T(U_nn_in_tr) vs true Z_te - Z_nn_in_tr!
            tr_set = set(tr.tolist())
            u_a, u_b, z_a, z_b = [], [], [], []
            for ti in te:
                for nb in nn_idx[ti]:
                    if int(nb) in tr_set:
                        u_a.append(U_all[nb]); u_b.append(U_all[ti])
                        z_a.append(Z_all[nb]); z_b.append(Z_all[ti])
            if u_a:
                Ua_t, Ub_t = torch.stack(u_a), torch.stack(u_b)
                Za_t, Zb_t = torch.stack(z_a), torch.stack(z_b)
                dz_pred = F.normalize(pred(Ub_t) - pred(Ua_t), dim=1)
                dz_true = F.normalize(Zb_t - Za_t, dim=1)
                delta_cos.extend((dz_pred * dz_true).sum(dim=1).tolist())

        yp = F.normalize(Y_hat, dim=1)
        yt = F.normalize(Z_all, dim=1)
        sim = (yp @ yt.T).numpy()
        ranks = np.argsort(-sim, axis=1)
        r1 = float(np.mean([ranks[i, 0] == i for i in range(n)]))
        r5 = float(np.mean([i in ranks[i, :5] for i in range(n)]))
        fve = 1.0 - float(((Y_hat - Z_all) ** 2).sum().item() / (((Z_all - Z_all.mean(0, keepdim=True)) ** 2).sum().item() + 1e-12))
        out[op] = {
            "cv_r1": round(r1, 4),
            "cv_r5": round(r5, 4),
            "cv_fve": round(fve, 4),
            "cv_local_delta_cos": round(float(np.mean(delta_cos)) if delta_cos else 0.0, 4),
        }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", required=True)
    ap.add_argument("--seed64-json", default="")
    ap.add_argument("--n-cold-seeds", type=int, default=30)
    ap.add_argument("--n-unlabeled", type=int, default=192)
    ap.add_argument("--n-noise-mols", type=int, default=64)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--per-round", type=int, default=10)
    ap.add_argument("--trunk-mode", default="auto", choices=["auto", "pocket", "blind"])
    ap.add_argument("--fold-mode", default="blind", choices=["pocket", "blind"])
    ap.add_argument("--gamma-z", type=float, default=0.65)
    ap.add_argument("--beta-chem", type=float, default=0.50)
    ap.add_argument("--operators", nargs="+", default=["PlainRidge", "CovMatch_BW", "StandardZCA_Ridge", "NW_NoiseWhitened", "EB_Wiener", "Maiorca2024_IRP", "PlainRidge_MagPres"])
    ap.add_argument("--diag-only", action="store_true")
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    t0 = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    work_dir = out_dir / "work"
    work_dir.mkdir(exist_ok=True)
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
    if pkt.get("ligand_smiles"):
        m_pkt = Chem.MolFromSmiles(pkt["ligand_smiles"])
        if m_pkt is not None:
            base_excl.add(Chem.MolToSmiles(m_pkt, canonical=True, isomericSmiles=False))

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
    D_z = torch.cdist(ds_Y[:512], ds_Y[:512], p=2.0); D_z.fill_diagonal_(1e9)
    z_step_scale = float(torch.median(torch.topk(D_z, k=5, dim=1, largest=False).values.mean(dim=1)).item()) * 0.55

    trunk_model = load_boltz2_trunk_model(device)
    trunk_mode = args.trunk_mode
    if trunk_mode == "auto":
        probe_idx = [i for i in range(1536) if ok_p1[i] and 340 <= mw_p1[i] <= 460][:12]
        probe_cache = {}
        extract_boltz2_trunks_seeded(trunk_model, seq, ppos, [all_smis[i] for i in probe_idx], device, probe_cache, mode="blind", rec=0, conformer_seed=42)
        c_blind = float(np.mean([v["c_mean"] for v in probe_cache.values()])) if probe_cache else 0.0
        trunk_mode = "blind" if c_blind >= 0.45 else "pocket"
        print(f"[AUTO-TRUNK {args.target.upper()}] c_blind={c_blind:.3f} -> trunk_mode={trunk_mode}", flush=True)

    fold_cache = {}

    def run_fold_safe(smis_to_fold, seed_f):
        trunk_model.cpu(); enc.cpu(); torch.cuda.empty_cache()
        res = fold_batch_boltz2(seq, ppos, smis_to_fold, work_dir, fold_cache, fold_mode=args.fold_mode, seed=seed_f, rec=3, steps=25)
        enc.to(device); trunk_model.to(device)
        return res

    # Load or compute shared cold-start seeds (cached cleanly for reuse!)
    cold_cache_p = out_dir / f"cold_seeds_{args.target}.json"
    if args.seed64_json and Path(args.seed64_json).exists():
        raw_s = [r for r in json.loads(Path(args.seed64_json).read_text()) if r.get("ok") and r.get("ipsae") is not None and r.get("aff_val") is not None]
        seed_rows = []
        for r in raw_s:
            m = Chem.MolFromSmiles(r["smiles"])
            if m is None:
                continue
            can = Chem.MolToSmiles(m, canonical=True, isomericSmiles=False)
            row = {
                "ok": True, "smiles": can, "ipsae": float(r["ipsae"]), "iptm": float(r.get("iptm", 0.0)),
                "aff_prob": float(r.get("aff_prob", 0.0)), "aff_val": float(r["aff_val"]),
                "g3": bool(r.get("geom_pass", r.get("g3", True))),
                "qed": round(float(QED.qed(m)), 3), "sa": round(float(sascorer.calculateScore(m)), 2),
                "mw": round(float(Descriptors.MolWt(m)), 1),
            }
            seed_rows.append(row); fold_cache[can] = row
        print(f"Loaded {len(seed_rows)} shared seed molecules from {args.seed64_json}", flush=True)
    elif cold_cache_p.exists():
        seed_rows = json.loads(cold_cache_p.read_text())
        for r in seed_rows:
            fold_cache[r["smiles"]] = r
        print(f"Loaded {len(seed_rows)} cached cold-start seeds from {cold_cache_p}", flush=True)
    else:
        cand_idx = [i for i in range(1536) if ok_p1[i] and 320 <= mw_p1[i] <= 470]
        n_cold = min(int(args.n_cold_seeds), len(cand_idx))
        cold_smis = [all_smis[cand_idx[j]] for j in np.linspace(0, len(cand_idx) - 1, n_cold, dtype=int)]
        seed_rows = [r for r in run_fold_safe(cold_smis, seed_f=17) if r["ok"]]
        cold_cache_p.write_text(json.dumps(seed_rows, indent=2) + "\n")
        print(f"Cold-start folded {len(seed_rows)}/{n_cold} ok -> saved {cold_cache_p}", flush=True)

    c_aff = float(np.percentile([-r["aff_val"] for r in seed_rows], 85))
    for r in seed_rows:
        r["J"] = balanced_objective(r["ipsae"], r["aff_prob"], r["aff_val"], r["qed"], r["sa"], r["g3"], c_aff=c_aff)

    seed_smis = [r["smiles"] for r in seed_rows]
    u_pool_idx = [i for i in range(1536) if ok_p1[i] and all_smis[i] not in set(seed_smis)]
    unlab_smis = [all_smis[u_pool_idx[j]] for j in np.linspace(0, len(u_pool_idx) - 1, min(args.n_unlabeled, len(u_pool_idx)), dtype=int)]
    bridge_base_smis = seed_smis + unlab_smis
    noise_smis = bridge_base_smis[: min(args.n_noise_mols, len(bridge_base_smis))]

    # Cache base + noise trunks to disk so follow-up tweaks take seconds!
    trk_pt = out_dir / f"trunks_{args.target}_{trunk_mode}_n{len(bridge_base_smis)}.pt"
    if trk_pt.exists():
        ck = torch.load(trk_pt, map_location="cpu", weights_only=False)
        trunk_cache = ck["trunk_cache"]
        noise_cache = ck["noise_cache"]
        print(f"[Cache HIT] Loaded {len(trunk_cache)} main trunks + {len(noise_cache)} noise repeats from {trk_pt}", flush=True)
    else:
        trunk_cache, noise_cache = {}, {}
        t_tr = time.time()
        extract_boltz2_trunks_seeded(trunk_model, seq, ppos, bridge_base_smis, device, trunk_cache, mode=trunk_mode, rec=0, conformer_seed=42)
        extract_boltz2_trunks_seeded(trunk_model, seq, ppos, noise_smis, device, noise_cache, mode=trunk_mode, rec=0, conformer_seed=137)
        torch.save({"trunk_cache": trunk_cache, "noise_cache": noise_cache}, trk_pt)
        print(f"Extracted {len(trunk_cache)} main + {len(noise_cache)} conformer-repeat trunks in {time.time()-t_tr:.1f}s", flush=True)

    all_bridge_smis = [s for s in bridge_base_smis if s in trunk_cache]
    Z_all_br, ok_br = coati_encode(enc, tok, all_bridge_smis, "cuda")
    all_bridge_smis = [s for s, o in zip(all_bridge_smis, ok_br) if o]
    Z_all_br = Z_all_br[ok_br]
    proj_u = build_pocket_pca([trunk_cache[s] for s in all_bridge_smis])
    U_all_br = proj_u([trunk_cache[s] for s in all_bridge_smis])
    u_rms = max(float(U_all_br.norm(dim=1).mean().item()), 1e-6)
    U_all_n = U_all_br / u_rms

    n_ok_smis = [s for s in noise_smis if s in trunk_cache and s in noise_cache]
    U_n1 = proj_u([trunk_cache[s] for s in n_ok_smis]) / u_rms
    U_n2 = proj_u([noise_cache[s] for s in n_ok_smis]) / u_rms
    noise_ratio = float((U_n1 - U_n2).norm(dim=1).mean().item() / max(U_n1.norm(dim=1).mean().item(), 1e-6))

    # ==========================================================================
    # PHASE 1: ZERO-FOLD DIAGNOSTIC — ALIGNMENT + LOCAL-DELTA COSINE + DEDUP GATE
    # ==========================================================================
    cv_stats = eval_cv_operators(U_all_n, Z_all_br, U_n1, U_n2, k=8)

    # Compute exact Round-1 JointTangentAPTS GP step H_opt and compare dZ_fold directions across ALL operators!
    s_ok_rows = [r for r in seed_rows if r["smiles"] in trunk_cache]
    Z_s, ok_s = coati_encode(enc, tok, [r["smiles"] for r in s_ok_rows], "cuda")
    s_ok_rows = [r for r, o in zip(s_ok_rows, ok_s) if o]
    Z_s = Z_s[ok_s]
    U_s_n = proj_u([trunk_cache[r["smiles"]] for r in s_ok_rows]) / u_rms
    H_s = torch.cat([U_s_n, args.gamma_z * (Z_s / z_rms)], dim=1)
    y_s = torch.tensor([r["J"] for r in s_ok_rows], dtype=torch.float32)
    gp_h0 = SimpleRBFGP(H_s, y_s)
    top12_0 = torch.topk(y_s, min(12, len(y_s))).indices
    torch.manual_seed(301)
    H_opt0 = optimize_gp_native(H_s, gp_h0, H_s[top12_0] + 0.05 * torch.randn_like(H_s[top12_0]), n_steps=80, lr=0.03, beta=0.45)

    r1_dz_folds = {}
    r1_dz_raws = {}
    r1_meta = {}
    base_pred, _ = fit_bridge_operator("PlainRidge", U_all_n, Z_all_br, U_n1, U_n2)
    _, base_dz, base_raw = joint_tangent_propose_with_op(Z_s[top12_0], U_s_n[top12_0], H_opt0, base_pred, z_rms, args.gamma_z, args.beta_chem, z_step_scale, n_lo, n_hi, preserve_mag=False)
    for op_spec in args.operators:
        base_op, pmag = parse_op_spec(op_spec)
        pred_op, meta_op = fit_bridge_operator(base_op, U_all_n, Z_all_br, U_n1, U_n2)
        _, dz_f, dz_r = joint_tangent_propose_with_op(Z_s[top12_0], U_s_n[top12_0], H_opt0, pred_op, z_rms, args.gamma_z, args.beta_chem, z_step_scale, n_lo, n_hi, preserve_mag=pmag)
        r1_dz_folds[op_spec] = dz_f
        r1_dz_raws[op_spec] = dz_r
        r1_meta[op_spec] = meta_op

    cos_to_ridge = {}
    rel_l2_to_ridge = {}
    raw_norm_ratio = {}
    base_norm_mean = float(base_raw.norm(dim=1).mean().item()) + 1e-8
    for op_spec in args.operators:
        cos_to_ridge[op_spec] = round(float((r1_dz_folds[op_spec] * base_dz).sum(dim=1).mean().item()), 4)
        rel_l2_to_ridge[op_spec] = round(float((r1_dz_raws[op_spec] - base_raw).norm(dim=1).mean().item() / base_norm_mean), 4)
        raw_norm_ratio[op_spec] = round(float(r1_dz_raws[op_spec].norm(dim=1).mean().item() / base_norm_mean), 4)

    _, S_tot0, S_noise0 = compute_noise_and_tot_covs(U_all_n, U_n1, U_n2)
    _, _, _, gamma0, _ = generalized_snr_decomp(S_tot0, S_noise0, noise_reg_frac=0.05)

    # NEVER auto-drop operators based on upstream cosine/R@1/FVE! Run ALL requested operators and judge strictly downstream!
    active_ops = list(args.operators)

    diag = {
        "target": args.target,
        "trunk_mode": trunk_mode,
        "n_bridge": len(all_bridge_smis),
        "n_noise_pairs": len(n_ok_smis),
        "conformer_noise_ratio": round(noise_ratio, 4),
        "snr_max": round(float(gamma0.max().item()), 2),
        "snr_n_gt1": int((gamma0 > 1.0).sum().item()),
        "r1_gp_h_loo_r2": gp_h0.loo_r2,
        "cv_8fold_telemetry": cv_stats,
        "r1_tangent_cos_to_PlainRidge": cos_to_ridge,
        "r1_raw_rel_l2_to_PlainRidge": rel_l2_to_ridge,
        "r1_raw_norm_ratio_to_PlainRidge": raw_norm_ratio,
        "r1_fit_meta": r1_meta,
        "active_ops_run": active_ops,
    }
    print("\n=== ITER 9 BRIDGE OPERATOR LOCAL-DELTA DIAGNOSTIC ===", flush=True)
    print(json.dumps(diag, indent=2), flush=True)
    (out_dir / f"iter9_diag_{args.target}.json").write_text(json.dumps(diag, indent=2) + "\n")

    if args.diag_only:
        return

    # ==========================================================================
    # PHASE 2: CONTROLLED ACTIVE JointTangentAPTS LOOP (ONLY SWAPPING BRIDGE OP!)
    # ==========================================================================
    def make_joint_H(U_mat: torch.Tensor, Z_mat: torch.Tensor) -> torch.Tensor:
        return torch.cat([U_mat.float() / u_rms, args.gamma_z * (Z_mat.float() / z_rms)], dim=1)

    arm_results, final_panel = {}, []
    for arm_idx, op in enumerate(active_ops):
        arm_name = f"JT_{op}"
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
            U_p_n = U_p / u_rms
            H_p = make_joint_H(U_p, Z_p)
            y_J = torch.tensor([r["J"] for r in pool_ok], dtype=torch.float32)

            gp_z = SimpleRBFGP(Z_p / z_rms, y_J)
            gp_h = SimpleRBFGP(H_p, y_J)
            top12 = torch.topk(y_J, min(12, len(y_J))).indices

            # Identical GP optimization seed across all operators for apples-to-apples pairing!
            torch.manual_seed(100 + rd)
            Z_opt = optimize_gp_native(Z_p / z_rms, gp_z, Z_p[top12] / z_rms + 0.05 * torch.randn_like(Z_p[top12]), n_steps=80, lr=0.03, beta=0.45) * z_rms

            base_op, pmag = parse_op_spec(op)
            U_br_n = proj_u([trunk_cache[s] for s in br_smis]) / u_rms
            op_pred, op_meta = fit_bridge_operator(base_op, U_br_n, br_Z, U_n1, U_n2)

            torch.manual_seed(300 + rd)
            H_opt = optimize_gp_native(H_p, gp_h, H_p[top12] + 0.05 * torch.randn_like(H_p[top12]), n_steps=80, lr=0.03, beta=0.45)
            Z_tan, dz_f, _ = joint_tangent_propose_with_op(
                Z_p[top12], U_p_n[top12], H_opt, op_pred, z_rms, args.gamma_z, args.beta_chem, z_step_scale, n_lo, n_hi, preserve_mag=pmag
            )

            # Matched decoding seeds across operators (only Z_tan differs via op_pred!)
            cands_z = decode_clean_pool(enc, tok, Z_opt, n_lo, n_hi, z_std, excl, pcat, bcat, mfg, "cuda", target_n=28, seed=400 + rd)
            excl_z = excl | {c["smiles"] for c in cands_z}
            cands_u = decode_clean_pool(enc, tok, Z_tan, n_lo, n_hi, z_std, excl_z, pcat, bcat, mfg, "cuda", target_n=28, seed=500 + rd)
            src_tag = {c["smiles"]: "Z_nat" for c in cands_z}
            src_tag.update({c["smiles"]: "U_tan" for c in cands_u})
            cands = cands_z + cands_u
            if not cands:
                break

            c_smis = [c["smiles"] for c in cands]
            extract_boltz2_trunks_seeded(trunk_model, seq, ppos, c_smis, device, trunk_cache, mode=trunk_mode, rec=0, conformer_seed=42)
            cands_ok = [c for c in cands if c["smiles"] in trunk_cache]
            if not cands_ok:
                break
            c_smis_ok = [c["smiles"] for c in cands_ok]
            Z_c, ok_c = coati_encode(enc, tok, c_smis_ok, "cuda")
            cands_ok = [c for c, o in zip(cands_ok, ok_c) if o]
            Z_c = Z_c[ok_c]
            U_c = proj_u([trunk_cache[c["smiles"]] for c in cands_ok])
            H_c = make_joint_H(U_c, Z_c)
            mu_s, sd_s = gp_h.predict(H_c)
            acq = (mu_s + 0.35 * sd_s).numpy()

            # Expand unlabeled bridge pool with newly extracted trunks
            br_set = set(br_smis)
            add_s, add_z = [], []
            for j, c in enumerate(cands_ok):
                if c["smiles"] not in br_set:
                    add_s.append(c["smiles"]); add_z.append(Z_c[j]); br_set.add(c["smiles"])
            if add_s:
                br_smis.extend(add_s)
                br_Z = torch.cat([br_Z, torch.stack(add_z)], dim=0)

            order = np.argsort(-acq)
            picked_smis, pfps = [], []
            for j in order:
                s = cands_ok[j]["smiles"]
                fp = mfg.GetFingerprint(Chem.MolFromSmiles(s))
                if all(DataStructs.TanimotoSimilarity(fp, pf) < 0.72 for pf in pfps):
                    picked_smis.append(s); pfps.append(fp); excl.add(s)
                if len(picked_smis) == args.per_round:
                    break

            folded = run_fold_safe(picked_smis, seed_f=17 + rd)
            new_ok = []
            for r in folded:
                if r["ok"]:
                    r["J"] = balanced_objective(r["ipsae"], r["aff_prob"], r["aff_val"], r["qed"], r["sa"], r["g3"], c_aff=c_aff)
                    r["round"] = rd
                    pool.append(r); new_ok.append(r)

            n_z = sum(1 for s in picked_smis if src_tag.get(s) == "Z_nat")
            n_u = sum(1 for s in picked_smis if src_tag.get(s) == "U_tan")
            r_stat = {
                "round": rd, "gp_h_r2": gp_h.loo_r2, "n_from_z": n_z, "n_from_u": n_u,
                "mean_J": round(float(np.mean([r["J"] for r in new_ok])), 3) if new_ok else None,
                "best_J": round(float(max(r["J"] for r in new_ok)), 3) if new_ok else None,
                "mean_ipsae": round(float(np.mean([r["ipsae"] for r in new_ok])), 3) if new_ok else None,
                "mean_affp": round(float(np.mean([r["aff_prob"] for r in new_ok])), 3) if new_ok else None,
                "mean_affv": round(float(np.mean([r["aff_val"] for r in new_ok])), 3) if new_ok else None,
                "pass3d_pct": round(100.0 * float(np.mean([float(r["g3"]) for r in new_ok])), 1) if new_ok else None,
            }
            round_logs.append(r_stat)
            print(
                f"[{args.target.upper()} {arm_name:22s} R{rd}] gpH={gp_h.loo_r2:+.2f} src={n_z}Z+{n_u}U | "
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
                entry["name"] = f"i9_{args.target}_{op[:10].lower()}_{len(top5)}"
                top5.append(entry); pfps.append(fp)
            if len(top5) == 5:
                break
        final_panel.extend(top5)
        arm_results[arm_name] = {
            "operator": op,
            "cos_to_PlainRidge": cos_to_ridge[op],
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

    (out_dir / f"iter9_panel_{args.target}.json").write_text(json.dumps(final_panel, indent=2) + "\n")
    (out_dir / f"iter9_summary_{args.target}.json").write_text(json.dumps({
        "target": args.target, "trunk_mode": trunk_mode, "fold_mode": args.fold_mode,
        "total_s": round(time.time() - t0, 1), "diagnostic": diag, "arms": arm_results,
    }, indent=2) + "\n")
    print(f"ITER 9 COMPLETE for {args.target.upper()} in {time.time()-t0:.1f}s -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()

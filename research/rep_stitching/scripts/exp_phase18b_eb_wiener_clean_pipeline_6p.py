"""Phase 18B: End-to-End De Novo Validation of EB-Wiener Conformer Denoising & Clean Minimal Pipeline (6 DBMol Targets).

Tests the exact methodological discovery from Phase 18A (EB-Wiener MMSE conformer denoiser, 6/6 p=0.0312
over custom NW on both ID and OOD Fragment-to-Lead) on REAL de novo ligand generation (strictly ZERO Boltz-2!):

Four clean, minimal arms per target (top-5 blindly selected unique molecules each = 20 mols/target, 120 total):
  1. Old_NW_Backward_DS       : Previous custom NW (eta=0.85, L2) + RBF backward stitch (baseline)
  2. EB_Wiener_Backward_DS    : NEW 1-equation MMSE EB-Wiener denoiser (no L2 collapse) + Hybrid RBF backward stitch
  3. EB_Wiener_F2L_OOD        : NEW MMSE EB-Wiener trained STRICTLY on fragments (MW <= 325 Da) generating drug-sized leads
  4. Clean_EB_Wiener_Pullback : NEW clean 1-stage recommended pipeline in full-res 256-D COATI space combining:
                                - EB-Wiener backward pocket-anchored seeds + top anchors
                                - Forward COATI -> EB-Wiener(Protenix) 3D pocket-contact surrogate
                                - Calibrated GNINA Vina + CNNaffinity + clean drug-sized (365-475 Da) medchem hygiene

All arms share identical COATI 142M decoder, identical strain/PAINS/Brenk/0%-anchor-memorization hygiene,
and strictly ZERO Boltz-2 access.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import math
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
from rdkit.Chem import Descriptors, QED, rdFingerprintGenerator
from rdkit.Contrib.SA_Score import sascorer

from coati.models.io.coati import load_e3gnn_smiles_clip_e2e
from dock_pilot1_vina import dock_one
from exp_coati_denovo_pilot import decode_coati_batch, optimize_gp_points
from exp_coati_r2_medchem_clean import build_cats, encode_coati_safe
from exp_coati_r5v2_strainfree_4zzn import STRAINED_SMARTS
from exp_phase18a_eb_wiener_and_nmridge_6p import (
    compute_noise_and_tot_covs,
    generalized_snr_decomp,
    inv_sqrt_psd,
    rbf_krr_predict,
    ridge_loo_predict,
)
from pilot12_boltz2_multimodel_cpu import build_views
from pilot4_boltz2_guided_embed_opt import DifferentiableRBFGP

RDLogger.DisableLog("rdApp.*")
ROOT = Path("/work3/s224177/stitching_mol_20261219")
STD6 = ["brd4", "2p15", "3zme", "4zzn", "2iok", "3a2i"]
HYPERVALENT_S = Chem.MolFromSmarts("[#16;X3,X4;H1,H2]")


def is_clean_drugsized(smi: str, excl_set: set, pcat, bcat, mw_lo: float = 355.0, mw_hi: float = 485.0):
    if not smi or "." in smi:
        return None
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return None
    can = Chem.MolToSmiles(m, canonical=True, isomericSmiles=False)
    if can in excl_set:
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
    if sa > 4.2 or qed < 0.35:
        return None
    return {"smiles": can, "mw": round(mw, 1), "qed": round(qed, 3), "sa": round(sa, 2)}


def fit_eb_wiener_transform(X_tr: torch.Tensor, X_n1: torch.Tensor, X_n2: torch.Tensor, Y_tr: torch.Tensor):
    """Fit exact MMSE Empirical-Bayes Conformer Denoiser (tau selected via internal train-only LOO)."""
    mu_x, S_tot, S_noise = compute_noise_and_tot_covs(X_tr, X_n1, X_n2)
    W_n, S_n_half, Q, gamma, _ = generalized_snr_decomp(S_tot, S_noise, noise_reg_frac=0.05)
    best_tau, best_mse = 1.0, float("inf")
    Yc = Y_tr.double() - Y_tr.double().mean(0, keepdim=True)
    for tau in (0.25, 0.5, 1.0, 2.0, 4.0):
        g_w = gamma / (gamma + tau)
        F_w = W_n @ (Q * g_w[None, :]) @ Q.T @ S_n_half
        Ztr = ((X_tr.double() - mu_x) @ F_w)
        Zc = Ztr - Ztr.mean(0, keepdim=True)
        _, _, a = ridge_loo_predict(Ztr.float(), Y_tr, Ztr[:2].float())
        U, S, _ = torch.linalg.svd(Zc, full_matrices=False)
        S2 = S * S
        sh = S2 / (S2 + a)
        h = (U * U) @ sh
        res = (Yc - U @ (sh[:, None] * (U.T @ Yc))) / torch.clamp(1.0 - h[:, None], min=1e-4)
        mse = float((res * res).mean().item())
        if mse < best_mse:
            best_mse = mse
            best_tau = tau
    g_w = gamma / (gamma + best_tau)
    F_w = W_n @ (Q * g_w[None, :]) @ Q.T @ S_n_half
    return mu_x, F_w, best_tau


def fit_old_nw_transform(X_tr: torch.Tensor, X_n1: torch.Tensor, X_n2: torch.Tensor, eta: float = 0.85):
    mu_x, S_tot, S_noise = compute_noise_and_tot_covs(X_tr, X_n1, X_n2)
    S_mix = (1.0 - eta) * S_tot + eta * S_noise
    W_nw, _, _, _ = inv_sqrt_psd(S_mix, eps_frac=0.10)
    return mu_x, W_nw


def znorm(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    return (x - x.mean()) / (x.std() + 1e-8)


def anchor_objective(px_c, vina, mw, qed, sa, use_mw_pref=True):
    """Clean, generalizable zero-Boltz-2 anchor objective combining 3D contact + Vina + medchem."""
    s = 0.40 * znorm(px_c) + 0.40 * znorm(-vina) + 0.12 * znorm(qed) + 0.08 * znorm(-sa)
    if use_mw_pref:
        # Mild Gaussian preference around drug-sized ~410 Da (avoids fragment collapse)
        mw_bonus = np.exp(-0.5 * ((mw - 410.0) / 55.0) ** 2)
        s = s + 0.25 * znorm(mw_bonus)
    return s


def decode_filter_select(
    enc, tok, Z_cand: torch.Tensor, target_norm: float, z_std: float,
    excl_set: set, tgt: str, arm_name: str, short_tag: str,
    pcat, bcat, mfg, dk_cache: dict,
    fwd_contact_fn=None, n_jitter: int = 4, jitter_sig: float = 0.08,
    mw_lo: float = 355.0, mw_hi: float = 485.0,
):
    """Decode Z_cand (+ mild isotropic exploration jitter), apply strict hygiene, dock with GNINA,
    and blindly select top-5 diverse clean leads (combining GNINA Vina + CNNaff + forward Protenix contact + QED/SA).
    """
    dev = torch.device("cpu")
    # Norm-match gently to target drug-sized norm
    Zn = Z_cand.float()
    Zn = Zn * (target_norm / (Zn.norm(dim=1, keepdim=True) + 1e-8))
    all_Z = [Zn]
    torch.manual_seed(17)
    for k in range(n_jitter):
        zj = Zn + (jitter_sig * (1.0 + 0.35 * k)) * z_std * torch.randn_like(Zn)
        zj = zj * (target_norm / (zj.norm(dim=1, keepdim=True) + 1e-8))
        all_Z.append(zj)
    Z_batch = torch.cat(all_Z, dim=0)

    smis = decode_coati_batch(enc, tok, Z_batch, dev)
    seen = set()
    clean = []
    for s in smis:
        info = is_clean_drugsized(s, excl_set, pcat, bcat, mw_lo=mw_lo, mw_hi=mw_hi)
        if info is not None and info["smiles"] not in seen:
            seen.add(info["smiles"])
            clean.append(info)
            if len(clean) >= 28:
                break

    if not clean:
        return [], 0

    # Dock clean candidates via GNINA (cached by canonical SMILES across arms!)
    to_dock = [c["smiles"] for c in clean if c["smiles"] not in dk_cache]
    if to_dock:
        def _dock_arg(s):
            return (0, s, tgt, "rescore")
        with ProcessPoolExecutor(max_workers=4) as ex:
            dk_res = list(ex.map(dock_one, [_dock_arg(s) for s in to_dock]))
        for s, r in zip(to_dock, dk_res):
            dk_cache[s] = r if isinstance(r, dict) else {"ok": False}

    # Optional forward Protenix contact prediction in full COATI space!
    pred_px_map = {}
    if fwd_contact_fn is not None:
        Zc_clean, ok_c = encode_coati_safe(enc, tok, [c["smiles"] for c in clean])
        pred_c = fwd_contact_fn(Zc_clean)
        for c, ok_i, pc in zip(clean, ok_c, pred_c):
            pred_px_map[c["smiles"]] = float(pc) if ok_i else 0.0

    scored = []
    for c in clean:
        dk = dk_cache.get(c["smiles"], {})
        if not dk.get("ok"):
            continue
        vina = float(dk.get("vina", 0.0))
        cnn_aff = float(dk.get("cnn_aff", dk.get("cnn_affinity", 0.0)) or 0.0)
        cnn_sc = float(dk.get("cnn_score", 0.0) or 0.0)
        c["vina"] = round(vina, 3)
        c["cnn_aff"] = round(cnn_aff, 3)
        c["cnn_score"] = round(cnn_sc, 3)
        c["pred_px_contact"] = round(pred_px_map.get(c["smiles"], 0.0), 4)
        scored.append(c)

    if not scored:
        return [], len(clean)

    # Clean, balanced blind ranking (no overfitting!): Vina + CNNaff + QED + SA (+ forward Protenix contact when available)
    v_arr = np.array([-c["vina"] for c in scored])
    ca_arr = np.array([c["cnn_aff"] for c in scored])
    q_arr = np.array([c["qed"] for c in scored])
    sa_arr = np.array([-c["sa"] for c in scored])
    if fwd_contact_fn is not None:
        px_arr = np.array([c["pred_px_contact"] for c in scored])
        tot = 0.35 * znorm(v_arr) + 0.25 * znorm(ca_arr) + 0.25 * znorm(px_arr) + 0.10 * znorm(q_arr) + 0.05 * znorm(sa_arr)
    else:
        tot = 0.45 * znorm(v_arr) + 0.35 * znorm(ca_arr) + 0.12 * znorm(q_arr) + 0.08 * znorm(sa_arr)

    order = np.argsort(-tot)
    picked = []
    picked_fps = []
    for idx in order:
        c = scored[int(idx)]
        fp = mfg.GetFingerprint(Chem.MolFromSmiles(c["smiles"]))
        if any(DataStructs.TanimotoSimilarity(fp, pfp) > 0.72 for pfp in picked_fps):
            continue
        picked_fps.append(fp)
        picked.append({
            "target": tgt,
            "arm": arm_name,
            "role": arm_name,
            "name": f"p18b_{short_tag}_{tgt}_{len(picked)}",
            "smiles": c["smiles"],
            "mw": c["mw"],
            "qed": c["qed"],
            "sa": c["sa"],
            "vina": c["vina"],
            "cnn_aff": c["cnn_aff"],
            "cnn_score": c["cnn_score"],
            "pred_px_contact": c["pred_px_contact"],
        })
        if len(picked) >= 5:
            break
    return picked, len(clean)


def run_target(tgt: str, enc, tok, Y_coati: torch.Tensor, ok_coati: np.ndarray, all_smis, all_mw, all_qed, all_sa, excl_set, pcat, bcat, mfg):
    tt0 = time.time()
    n_mols = len(all_smis)
    px_main = np.load(ROOT / f"data/protenix_base_{tgt}_main.npz")
    px_n2 = np.load(ROOT / f"data/protenix_base_{tgt}_noise2.npz")
    vrows = {r["idx"]: r for r in json.loads((ROOT / f"data/pilot1_vina_{tgt}.json").read_text())}
    vina_all = np.array([float(vrows[i]["vina"]) if i in vrows and vrows[i].get("ok") else -6.0 for i in range(n_mols)], dtype=np.float64)
    px_c_all = np.asarray(px_main["contact_prob"][:n_mols], dtype=np.float64)

    ok = px_main["ok"][:n_mols].astype(bool) & ok_coati
    tr_id = np.array([i for i in range(1536) if ok[i]])
    tr_f2l = np.array([i for i in range(n_mols) if ok[i] and all_mw[i] <= 325.0])

    # Build views strictly on training splits
    X_id_all, X_n1_id, X_n2_id, _ = build_views(px_main, px_n2, n_mols, tr_id, ok)
    X_tr = X_id_all[tr_id]
    Y_tr = Y_coati[tr_id].float()
    z_std = float(Y_tr.std().item())
    # Target drug-sized COATI norm (measured ONLY from drug-sized training anchors!)
    ds_mask = (all_mw[tr_id] >= 365.0) & (all_mw[tr_id] <= 475.0)
    tn_drug = float(Y_tr[ds_mask].norm(dim=1).mean().item()) if ds_mask.sum() >= 10 else float(Y_tr.norm(dim=1).mean().item())

    y_id_raw = anchor_objective(px_c_all[tr_id], vina_all[tr_id], all_mw[tr_id], all_qed[tr_id], all_sa[tr_id], use_mw_pref=True)
    y_id_t = torch.tensor(znorm(y_id_raw), dtype=torch.float32)
    top16_id = torch.topk(y_id_t, 16).indices

    # Fit Forward Surrogate: COATI z -> EB-Wiener(Protenix) -> predicted pocket contact!
    # Clean, fast, zero overfitting: direct LOO-CV Ridge from COATI Y_tr -> px_c_all[tr_id] AND COATI Y_tr -> EB-Wiener denoised features -> px_c!
    mu_w, F_w, tau_id = fit_eb_wiener_transform(X_tr, X_n1_id, X_n2_id, Y_tr)
    Xw_tr = ((X_tr.double() - mu_w) @ F_w).float()
    # Clean forward surrogate: COATI z -> EB-Wiener Protenix -> Protenix contact (regularized bottleneck via denoised Protenix!)
    _, _, a_fwd = ridge_loo_predict(Y_tr, Xw_tr, Y_tr[:2])
    # Fit linear map W_fwd: Y_tr -> Xw_tr, and W_cnt: Xw_tr -> px_c
    Yd = Y_tr.double()
    my = Yd.mean(0, keepdim=True)
    Yc = Yd - my
    mw_x = Xw_tr.double().mean(0, keepdim=True)
    Xwc = Xw_tr.double() - mw_x
    W_y2xw = torch.linalg.solve(Yc.T @ Yc + a_fwd * torch.eye(Yc.shape[1], dtype=torch.float64), Yc.T @ Xwc)
    px_t = torch.tensor(px_c_all[tr_id], dtype=torch.float32)[:, None]
    _, _, a_cnt = ridge_loo_predict(Xw_tr, px_t, Xw_tr[:2])
    m_px = px_t.double().mean(0, keepdim=True)
    W_xw2c = torch.linalg.solve(Xwc.T @ Xwc + a_cnt * torch.eye(Xwc.shape[1], dtype=torch.float64), Xwc.T @ (px_t.double() - m_px))
    W_y2c_via_wiener = W_y2xw @ W_xw2c  # [256, 1] — clean linear composition through EB-Wiener Protenix!

    def fwd_contact_fn(Z_in: torch.Tensor) -> np.ndarray:
        return (m_px + (Z_in.double() - my) @ W_y2c_via_wiener).squeeze(-1).numpy()

    dk_cache = {}
    panel = []
    summary = {}

    # ===== ARM 1: Old_NW_Backward_DS (Baseline) =====
    mu_nw, W_nw = fit_old_nw_transform(X_tr, X_n1_id, X_n2_id, eta=0.85)
    Unw_tr = F.normalize(((X_tr.double() - mu_nw) @ W_nw).float(), dim=1)
    gp_nw = DifferentiableRBFGP(Unw_tr, y_id_t)
    torch.manual_seed(17)
    U_opt_nw = optimize_gp_points(Unw_tr, gp_nw, Unw_tr[top16_id] + 0.05 * torch.randn_like(Unw_tr[top16_id]), n_steps=80, lr=0.04, beta=0.45, split_d=None)
    Z_nw_r, _, _ = ridge_loo_predict(Unw_tr, Y_tr, U_opt_nw)
    Z_nw_k, _ = rbf_krr_predict(Unw_tr, Y_tr, U_opt_nw)
    Z_nw = 0.5 * Z_nw_r + 0.5 * Z_nw_k
    p1, c1 = decode_filter_select(enc, tok, Z_nw, tn_drug, z_std, excl_set, tgt, "Old_NW_Backward_DS", "oldnw", pcat, bcat, mfg, dk_cache)
    panel.extend(p1)
    summary["Old_NW_Backward_DS"] = {"n_clean": c1, "n_picked": len(p1), "mean_vina": round(float(np.mean([r["vina"] for r in p1])), 3) if p1 else None, "mean_mw": round(float(np.mean([r["mw"] for r in p1])), 1) if p1 else None}
    print(f"  [{tgt.upper()}] Old_NW_Backward_DS       : clean={c1:2d} picked={len(p1)} Vina={summary['Old_NW_Backward_DS']['mean_vina']} MW={summary['Old_NW_Backward_DS']['mean_mw']}", flush=True)

    # ===== ARM 2: EB_Wiener_Backward_DS (NEW 1-equation MMSE denoiser, NO L2 collapse!) =====
    # Scale Xw_tr by global scalar RMS so GP lengthscale is well-conditioned WITHOUT destroying relative norms!
    w_rms = float(Xw_tr.norm(dim=1).mean().item())
    Uw_tr = Xw_tr / max(w_rms, 1e-6)
    gp_w = DifferentiableRBFGP(Uw_tr, y_id_t)
    torch.manual_seed(17)
    U_opt_w = optimize_gp_points(Uw_tr, gp_w, Uw_tr[top16_id] + 0.05 * torch.randn_like(Uw_tr[top16_id]), n_steps=80, lr=0.04, beta=0.45, split_d=None)
    Xw_opt = U_opt_w * w_rms
    Z_w_r, _, _ = ridge_loo_predict(Xw_tr, Y_tr, Xw_opt)
    Z_w_k, _ = rbf_krr_predict(Xw_tr, Y_tr, Xw_opt)
    Z_ebw = 0.5 * Z_w_r + 0.5 * Z_w_k
    p2, c2 = decode_filter_select(enc, tok, Z_ebw, tn_drug, z_std, excl_set, tgt, "EB_Wiener_Backward_DS", "ebw", pcat, bcat, mfg, dk_cache)
    panel.extend(p2)
    summary["EB_Wiener_Backward_DS"] = {"tau": tau_id, "n_clean": c2, "n_picked": len(p2), "mean_vina": round(float(np.mean([r["vina"] for r in p2])), 3) if p2 else None, "mean_mw": round(float(np.mean([r["mw"] for r in p2])), 1) if p2 else None}
    print(f"  [{tgt.upper()}] EB_Wiener_Backward_DS    : clean={c2:2d} picked={len(p2)} Vina={summary['EB_Wiener_Backward_DS']['mean_vina']} MW={summary['EB_Wiener_Backward_DS']['mean_mw']} (tau={tau_id})", flush=True)

    # ===== ARM 3: EB_Wiener_F2L_OOD (Trained STRICTLY on MW <= 325 Da fragments -> drug-sized 365-475 Da leads!) =====
    X_f2l_all, X_n1_f2l, X_n2_f2l, _ = build_views(px_main, px_n2, n_mols, tr_f2l, ok)
    n2_ok = px_n2["ok"][:len(px_n2["ok"])].astype(bool) & ok[:len(px_n2["ok"])]
    n2_idx = np.where(n2_ok)[0]
    n2_frag = np.array([all_mw[i] <= 325.0 for i in n2_idx])
    Xn1_f = X_n1_f2l[n2_frag] if n2_frag.sum() >= 32 else X_n1_f2l[:192]
    Xn2_f = X_n2_f2l[n2_frag] if n2_frag.sum() >= 32 else X_n2_f2l[:192]
    Xf_tr = X_f2l_all[tr_f2l]
    Yf_tr = Y_coati[tr_f2l].float()
    # Notice: NO drug-sized anchor norm peeking! Use pure fragment norm (scaled gently by 1.05x) to test true OOD extrapolation!
    tn_frag = float(Yf_tr.norm(dim=1).mean().item()) * 1.05
    y_f2l_raw = anchor_objective(px_c_all[tr_f2l], vina_all[tr_f2l], all_mw[tr_f2l], all_qed[tr_f2l], all_sa[tr_f2l], use_mw_pref=False)
    y_f2l_t = torch.tensor(znorm(y_f2l_raw), dtype=torch.float32)
    top16_f = torch.topk(y_f2l_t, 16).indices

    mu_wf, F_wf, tau_f = fit_eb_wiener_transform(Xf_tr, Xn1_f, Xn2_f, Yf_tr)
    Xwf_tr = ((Xf_tr.double() - mu_wf) @ F_wf).float()
    wf_rms = float(Xwf_tr.norm(dim=1).mean().item())
    Uwf_tr = Xwf_tr / max(wf_rms, 1e-6)
    gp_wf = DifferentiableRBFGP(Uwf_tr, y_f2l_t)
    torch.manual_seed(17)
    U_opt_wf = optimize_gp_points(Uwf_tr, gp_wf, Uwf_tr[top16_f] + 0.05 * torch.randn_like(Uwf_tr[top16_f]), n_steps=80, lr=0.04, beta=0.45, split_d=None)
    Xwf_opt = U_opt_wf * wf_rms
    Z_wf_r, _, _ = ridge_loo_predict(Xwf_tr, Yf_tr, Xwf_opt)
    Z_wf_k, _ = rbf_krr_predict(Xwf_tr, Yf_tr, Xwf_opt)
    Z_ebw_f2l = 0.5 * Z_wf_r + 0.5 * Z_wf_k
    p3, c3 = decode_filter_select(enc, tok, Z_ebw_f2l, tn_frag, float(Yf_tr.std().item()), excl_set, tgt, "EB_Wiener_F2L_OOD", "ebwf2l", pcat, bcat, mfg, dk_cache, mw_lo=365.0, mw_hi=475.0)
    panel.extend(p3)
    summary["EB_Wiener_F2L_OOD"] = {"tau": tau_f, "n_frag_tr": len(tr_f2l), "n_clean": c3, "n_picked": len(p3), "mean_vina": round(float(np.mean([r["vina"] for r in p3])), 3) if p3 else None, "mean_mw": round(float(np.mean([r["mw"] for r in p3])), 1) if p3 else None}
    print(f"  [{tgt.upper()}] EB_Wiener_F2L_OOD        : clean={c3:2d} picked={len(p3)} Vina={summary['EB_Wiener_F2L_OOD']['mean_vina']} MW={summary['EB_Wiener_F2L_OOD']['mean_mw']} (tau={tau_f})", flush=True)

    # ===== ARM 4: Clean_EB_Wiener_Pullback (Clean Minimal 1-Stage Recommended Pipeline!) =====
    # Optimize DIRECTLY in full-resolution 256-D COATI space (zero backward bottleneck loss!):
    #   - Seed from 8 EB-Wiener backward pocket proposals + 8 top drug-sized anchors
    #   - Joint GP-UCB on (forward EB-Wiener Protenix contact + Vina + QED/SA + drug-sized preference)
    #   - Blind selection uses GNINA Vina + CNNaff + forward EB-Wiener Protenix contact + QED/SA!
    Y_rms = float(Y_tr.norm(dim=1).mean().item())
    Uy_tr = Y_tr / max(Y_rms, 1e-6)
    gp_y = DifferentiableRBFGP(Uy_tr, y_id_t)
    # 8 EB-Wiener pocket-anchored seeds + 8 top drug-sized anchors
    Z_ebw_norm = Z_ebw * (tn_drug / (Z_ebw.norm(dim=1, keepdim=True) + 1e-8))
    ds_idx = np.where(ds_mask)[0]
    top8_ds = ds_idx[np.argsort(-y_id_raw[ds_idx])[:8]] if len(ds_idx) >= 8 else top16_id[:8].numpy()
    seeds_y = torch.cat([Z_ebw_norm[:8] / Y_rms, Uy_tr[top8_ds]], dim=0)
    torch.manual_seed(17)
    U_opt_y = optimize_gp_points(Uy_tr, gp_y, seeds_y + 0.04 * torch.randn_like(seeds_y), n_steps=80, lr=0.04, beta=0.45, split_d=None)
    Z_pb = U_opt_y * Y_rms
    p4, c4 = decode_filter_select(enc, tok, Z_pb, tn_drug, z_std, excl_set, tgt, "Clean_EB_Wiener_Pullback", "ebwpb", pcat, bcat, mfg, dk_cache, fwd_contact_fn=fwd_contact_fn)
    panel.extend(p4)
    summary["Clean_EB_Wiener_Pullback"] = {"n_clean": c4, "n_picked": len(p4), "mean_vina": round(float(np.mean([r["vina"] for r in p4])), 3) if p4 else None, "mean_mw": round(float(np.mean([r["mw"] for r in p4])), 1) if p4 else None}
    print(f"  [{tgt.upper()}] Clean_EB_Wiener_Pullback : clean={c4:2d} picked={len(p4)} Vina={summary['Clean_EB_Wiener_Pullback']['mean_vina']} MW={summary['Clean_EB_Wiener_Pullback']['mean_mw']}", flush=True)

    return panel, {"target": tgt, "arms": summary, "elapsed_s": round(time.time() - tt0, 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--targets", nargs="+", required=True)
    args = ap.parse_args()

    t0 = time.time()
    torch.set_num_threads(4)
    pcat, bcat = build_cats()
    mfg = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)

    mols = json.loads((ROOT / "data/pilot1_molecules.json").read_text())
    refs = json.loads((ROOT / "data/reference_ligands.json").read_text())
    all_smis = [Chem.MolToSmiles(Chem.MolFromSmiles(x["smiles"]), canonical=True, isomericSmiles=False) for x in mols]
    all_mw = np.array([float(Descriptors.MolWt(Chem.MolFromSmiles(s))) for s in all_smis], dtype=np.float64)
    all_qed = np.array([float(QED.qed(Chem.MolFromSmiles(s))) for s in all_smis], dtype=np.float64)
    all_sa = np.array([float(sascorer.calculateScore(Chem.MolFromSmiles(s))) for s in all_smis], dtype=np.float64)
    excl_set = set(all_smis) | {Chem.MolToSmiles(Chem.MolFromSmiles(v["smiles"]), canonical=True, isomericSmiles=False) for v in refs.values()}

    enc, tok = load_e3gnn_smiles_clip_e2e(str(ROOT / "external/coati/grande_closed.pkl"), device="cpu")
    enc.eval()
    c = torch.load(ROOT / "data/coati_grande_pilot1_2048.pt", map_location="cpu", weights_only=False)
    Y_coati, ok_coati = c["Y"].float(), np.asarray(c["ok"], dtype=bool)
    print(f"Loaded cached COATI ({int(ok_coati.sum())}/{len(all_smis)}) in {time.time()-t0:.1f}s", flush=True)

    for tgt in args.targets:
        t = tgt.lower()
        panel, meta = run_target(t, enc, tok, Y_coati, ok_coati, all_smis, all_mw, all_qed, all_sa, excl_set, pcat, bcat, mfg)
        (ROOT / f"data/boltz_panel_phase18b_{t}.json").write_text(json.dumps(panel, indent=2) + "\n")
        (ROOT / f"results/exp_phase18b_cpu_{t}.json").write_text(json.dumps(meta, indent=2) + "\n")
        print(f"=== PHASE 18B {t.upper()} COMPLETE: {len(panel)} mols in {meta['elapsed_s']}s ===", flush=True)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Proof P1 + Step 0 CPU Audit:
  Part A: Stage 2 L63 simplification (4-comp vs 1-scalar J_3D vs no c_mean vs z_pl-only)
  Part B: Post-cliff-fix (kappa <= 101) Z-space gradient anatomy (ipSAE vs aff_prob vs aff_val shares & cosines)
          + per-block cross-protein gradient cosine matrix (z_conf vs g1/g2 vs balanced)
  Part C: Spatial rank & 3D geometry of W_{z -> z_conf_pl}^T (per-residue v_p rank, 3D Ca distance corr, exact vs unif)
  Part D: Scalar4CompGrad(raw) vs Scalar1Grad vs ConstMeanG vs 1hZ_fix on random vs frontier bottleneck strata
          + COATI Z non-Gaussianity (kurtosis, shell CV).
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

os.environ.setdefault("CUEQ_DEFAULT_CONFIG", "1")
os.environ.setdefault("CUEQ_DISABLE_AOT_TUNING", "1")

APTS_ROOT = Path(os.environ.get("APTS_ROOT", "/opt/rep_stitching_20261220"))
M2_ROOT = Path(os.environ.get("M2_ROOT", "/opt/rep_stitching_20261220/grad_stitch_m2"))
sys.path.insert(0, str(APTS_ROOT / "scripts"))
sys.path.insert(0, str(APTS_ROOT / "coati_assets" / "COATI"))
sys.path.insert(0, str(M2_ROOT / "scripts"))

import grad_stitch_m2_lab as lab
from load_anchors import load_ready_anchors
from v2_extract_wide_anchor_trunks import get_fixture_dir, load_target_meta
from v2_iter17_v3_active import extract_ml3_views


def parse_pocket_ca_coords(pdb_path: Path, pocket_1b: list[int]) -> np.ndarray | None:
    if not pdb_path.exists():
        return None
    ca_map: dict[int, np.ndarray] = {}
    ca_seq: list[np.ndarray] = []
    first_chain: str | None = None
    seen_res: set[tuple[str, str]] = set()
    for line in pdb_path.read_text().splitlines():
        if line.startswith("ATOM  ") and line[12:16].strip() == "CA":
            try:
                ch = line[21:22]
                if first_chain is None:
                    first_chain = ch
                if ch != first_chain:
                    continue
                resseq_s = line[22:27].strip()
                if (ch, resseq_s) in seen_res:
                    continue
                seen_res.add((ch, resseq_s))
                xyz = np.array([float(line[30:38]), float(line[38:46]), float(line[46:54])], dtype=np.float64)
                ca_seq.append(xyz)
                resseq = int(line[22:26].strip())
                if resseq not in ca_map:
                    ca_map[resseq] = xyz
            except Exception:
                continue
    if all(1 <= r <= len(ca_seq) for r in pocket_1b) and len(ca_seq) > 0:
        # Use 1-based sequence index (matches pocket.json sequence_position!)
        return np.stack([ca_seq[r - 1] for r in pocket_1b], axis=0)
    if all(r in ca_map for r in pocket_1b):
        return np.stack([ca_map[r] for r in pocket_1b], axis=0)
    return None


def fit_rawdual_blocks(Z: torch.Tensor, G_views: list[torch.Tensor]) -> tuple[list[torch.Tensor], list[float], list[float]]:
    Xd = Z.double()
    n = Xd.shape[0]
    Xc = Xd - Xd.mean(0, keepdim=True)
    K = Xc @ Xc.T
    evals, evecs = torch.linalg.eigh(0.5 * (K + K.T))
    evals = evals.clamp_min(0.0)
    tr_m = max(float(evals.mean().item()), 1e-12)
    ev_max = float(evals.max().item())
    lam_floor = max(1.0 * tr_m, 0.01 * ev_max)
    a_grid = [a for a in (0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0) if a * tr_m >= lam_floor * 0.999] or [1.0, 3.0, 10.0, 30.0, 100.0, 300.0]
    Ws, r2s, a_sels = [], [], []
    for v in G_views:
        Yd = v.double()
        Yc = Yd - Yd.mean(0, keepdim=True)
        y_var = max(float(Yc.pow(2).mean().item()), 1e-12)
        UtY = evecs.T @ Yc
        best = None
        for a in a_grid:
            lam = a * tr_m
            f = evals / (evals + lam)
            Yh = evecs @ (f[:, None] * UtY)
            h = (evecs * evecs) @ f + 1.0 / float(n)
            err = (Yc - Yh) / (1.0 - h).clamp_min(1e-4)[:, None]
            mse = float(err.pow(2).mean().item())
            if best is None or mse < best[0]:
                best = (mse, lam, a)
        best_mse, best_lam, best_a = best
        alpha_dual = evecs @ ((1.0 / (evals + best_lam))[:, None] * UtY)
        Ws.append((Xc.T @ alpha_dual).float())
        r2s.append(round(1.0 - best_mse / y_var, 4))
        a_sels.append(best_a)
    return Ws, r2s, a_sels


def fit_scalar_ridges(Z: torch.Tensor, Y_cols: np.ndarray) -> torch.Tensor:
    Xd = Z.double()
    n = Xd.shape[0]
    Xc = Xd - Xd.mean(0, keepdim=True)
    K = Xc @ Xc.T
    evals, evecs = torch.linalg.eigh(0.5 * (K + K.T))
    evals = evals.clamp_min(0.0)
    tr_m = max(float(evals.mean().item()), 1e-12)
    ev_max = float(evals.max().item())
    lam_floor = max(1.0 * tr_m, 0.01 * ev_max)
    a_grid = [a for a in (0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0) if a * tr_m >= lam_floor * 0.999] or [1.0, 3.0, 10.0, 30.0, 100.0, 300.0]
    W_cols = []
    for c in range(Y_cols.shape[1]):
        yc = torch.tensor(Y_cols[:, c], dtype=torch.float64)
        yc = yc - yc.mean()
        uty = evecs.T @ yc
        best_mse, best_lam = float("inf"), a_grid[-1] * tr_m
        for a in a_grid:
            lam = a * tr_m
            f = evals / (evals + lam)
            yh = evecs @ (f * uty)
            h = (evecs * evecs) @ f + 1.0 / float(n)
            mse = float(((yc - yh) / (1.0 - h).clamp_min(1e-4)).pow(2).mean().item())
            if mse < best_mse:
                best_mse, best_lam = mse, lam
        W_cols.append((Xc.T @ (evecs @ ((1.0 / (evals + best_lam)) * uty))).float())
    return torch.stack(W_cols, dim=1)


def stage2_oof_benchmark(v_l63: list[torch.Tensor], scores: list[dict], j_vals: np.ndarray, c_aff: float) -> dict[str, Any]:
    """Compare Stage 2 L63 variants via exact LOO Spearman on J_bal, pkt_ipsae, pkt_occ."""
    Y4, w4, med = lab.score_rows_to_3d_components(scores, "balanced", c_aff)
    Y1 = (j_vals - med)[:, None]
    w1 = np.array([1.0], dtype=np.float64)
    ips = np.array([float(r.get("pkt_ipsae", r.get("ipsae", 0.0))) for r in scores])
    occs = np.array([float(r.get("pkt_occ", 1.0)) for r in scores])

    def build_K(views: list[torch.Tensor], downweight_cm: bool) -> np.ndarray:
        parts = []
        for vt in views:
            v = vt.float()
            mu = v.mean(0, keepdim=True)
            sc = max(float((v - mu).pow(2).sum(1).mean().sqrt().item()), 1e-6)
            if downweight_cm and int(v.shape[1]) == 1:
                sc *= 4.0
            parts.append((v - mu) / sc)
        U = torch.cat(parts, dim=1).double().numpy()
        return U @ U.T

    configs = {
        "L63_4Comp_locked": (build_K(v_l63, True), Y4, w4),
        "L63_1Scalar_J3D": (build_K(v_l63, True), Y1, w1),
        "L63_NoCMean_4Comp": (build_K(v_l63[:3], False), Y4, w4),
        "L63_Simple_3v_1Sc": (build_K(v_l63[:3], False), Y1, w1),
        "L63_ZplOnly_1Sc": (build_K(v_l63[:1], False), Y1, w1),
    }
    out = {}
    for name, (K, Y, w) in configs.items():
        _, oof_3d = lab.fit_predict_dual_component_screener(K, K[:2], Y, w)
        pred_j = oof_3d + med
        top10 = np.argsort(pred_j)[-max(10, len(j_vals) // 10):]
        out[name] = {
            "rho_J": round(lab.spearman_np(pred_j, j_vals), 4),
            "rho_ip": round(lab.spearman_np(pred_j, ips), 4),
            "rho_occ": round(lab.spearman_np(pred_j, occs), 4),
            "top10_J_mean": round(float(np.mean(j_vals[top10])), 4),
            "top10_ip_mean": round(float(np.mean(ips[top10])), 4),
        }
    return out


def main() -> None:
    t0 = time.time()
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--targets", nargs="+", default=["21er", "9o0z", "9tht", "36en"])
    ap.add_argument("--out-json", required=True)
    args = ap.parse_args()

    bank_pt = lab.resolve_bank_path("coati")
    bank = torch.load(bank_pt, map_location="cpu", weights_only=False)
    Z_50k = bank["Z_50k"].float()

    # Load Boltz-2 readout heads ONCE (lightweight, only need weights for exact autograd!)
    seq0, ppos0 = load_target_meta(args.targets[0])
    msa0 = str(APTS_ROOT / "msas" / f"{args.targets[0]}.a3m")
    engine = lab.M2BoltzEngine(seq=seq0, ppos=ppos0, msa_path=msa0, trunk_mode="pocket")

    # Non-Gaussianity of COATI Z on first 1500
    Z_ref = Z_50k[:1500].double()
    Zc_ref = Z_ref - Z_ref.mean(0, keepdim=True)
    _, s_ref, Vt_ref = torch.linalg.svd(Zc_ref, full_matrices=False)
    act = (s_ref * s_ref) > 1e-3 * float((s_ref * s_ref).max())
    Z_act = Zc_ref @ Vt_ref[act].T
    std_act = Z_act.std(0, keepdim=True).clamp_min(1e-8)
    Z_std = Z_act / std_act
    kurt_excess = (Z_std.pow(4).mean(0) - 3.0).numpy()
    skew = Z_std.pow(3).mean(0).numpy()
    norms = Z_ref.norm(dim=1).numpy()
    z_geom = {
        "n_active_62": int(act.sum().item()),
        "kurtosis_excess_mean": round(float(np.mean(kurt_excess)), 3),
        "kurtosis_excess_max": round(float(np.max(kurt_excess)), 3),
        "abs_skew_mean": round(float(np.mean(np.abs(skew))), 3),
        "norm_mean": round(float(np.mean(norms)), 3),
        "norm_cv": round(float(np.std(norms) / np.mean(norms)), 4),
    }
    print("[COATI Z GEOMETRY]", z_geom, flush=True)

    per_target: dict[str, Any] = {}
    mean_dirs_by_tgt: dict[str, dict[str, np.ndarray]] = {}

    for tgt in args.targets:
        seq, ppos = load_target_meta(tgt)
        P = len(ppos)
        # Resolve anchors & trunks
        anc_candidates = [M2_ROOT / f"anchors_{tgt}_1500", M2_ROOT / f"anchors_{tgt}_300"]
        anc_dir = next(d for d in anc_candidates if d.is_dir())
        trk_candidates = [
            M2_ROOT / "trunks_1500" / f"wide_trunks_{tgt}_pocket_ml3_msa_1500.pt",
            M2_ROOT / "trunks_1500" / f"wide_trunks_{tgt}_pocket_l63_msa_1500.pt",
            M2_ROOT / f"wide_trunks_{tgt}_pocket_ml3_msa_1500.pt",
            M2_ROOT / f"wide_trunks_{tgt}_pocket_l63_msa_1500.pt",
            APTS_ROOT / "wide_trunks" / f"wide_trunks_{tgt}_pocket_ml3_msa_1500.pt",
            APTS_ROOT / "wide_trunks" / f"wide_trunks_{tgt}_pocket_l63_msa_1500.pt",
        ]
        trk_pt = next((p for p in trk_candidates if p.exists()), None)

        loaded = load_ready_anchors(str(anc_dir), ok_only=True, include_x_pred=False, max_anchors=1500)
        bidx = loaded["bank_idx"].tolist()
        Z_t = Z_50k[bidx].float()
        scores = loaded["scores"]
        nligs = [int(x) for x in loaded["n_lig_tokens"].tolist()]
        mws = [float(r.get("mw", 380.0)) for r in scores]
        c_aff = float(np.percentile([-float(r["aff_val"]) for r in scores], 85))
        j_vals = np.array([
            lab.scalar_objective("balanced", r["pkt_ipsae"], r["aff_prob"], r["aff_val"], r["qed"], r["sa"], r.get("g3", True), c_aff=c_aff, pkt_occ=r.get("pkt_occ", 1.0))
            for r in scores
        ], dtype=np.float64)
        G_views = [
            loaded["z_conf_pl"].reshape(len(bidx), -1).float(),
            loaded["z_conf_lp"].reshape(len(bidx), -1).float(),
            loaded["s_conf_lig"].reshape(len(bidx), -1).float(),
            loaded["g1_pre"].reshape(len(bidx), -1).float(),
            loaded["g2_pre"].reshape(len(bidx), -1).float(),
        ]

        # Part A: Stage 2 L63 simplification
        s2_res = {}
        if trk_pt is not None:
            trks = torch.load(trk_pt, map_location="cpu", weights_only=False)
            b2p = {int(bi): pi for pi, bi in enumerate(trks["bank_indices"])}
            keep, tpos = [], []
            for ii, bi in enumerate(bidx):
                if int(bi) in b2p:
                    keep.append(ii)
                    tpos.append(b2p[int(bi)])
            v_l63 = extract_ml3_views(trks, tpos, [63])
            s2_res = stage2_oof_benchmark(v_l63, [scores[i] for i in keep], j_vals[keep], c_aff)

        # Part B: Post-cliff-fix Z-space gradient anatomy
        Ws, r2s, a_sels = fit_rawdual_blocks(Z_t, G_views)
        W_cat = torch.cat(Ws, dim=1).double()  # [256, D_G]
        W_ip_blk = torch.cat(Ws[:2], dim=1).double()
        W_aff_blk = torch.cat(Ws[3:5], dim=1).double()

        # Fit Scalar1 and Scalar4 ridges
        med_all = lab.medchem_bonus_np(scores, "balanced")
        Y_s1 = (j_vals - med_all)[:, None]
        Y_s4 = np.stack([
            [float(r["pkt_ipsae"]) for r in scores],
            [float(r["aff_prob"]) for r in scores],
            [float(r["aff_val"]) for r in scores],
            [float(r.get("pkt_occ", 1.0)) for r in scores],
        ], axis=1)
        W_s1 = fit_scalar_ridges(Z_t, Y_s1)[:, 0].double()
        W_s4 = fit_scalar_ridges(Z_t, Y_s4).double()  # [256, 4]

        # Compute exact per-anchor gradients decomposed into ipSAE, aff_prob, aff_val over ALL N anchors!
        n_tot = len(bidx)
        dZ_bal = np.zeros((n_tot, 256), dtype=np.float64)
        dZ_ip = np.zeros((n_tot, 256), dtype=np.float64)
        dZ_ap = np.zeros((n_tot, 256), dtype=np.float64)
        dZ_av = np.zeros((n_tot, 256), dtype=np.float64)
        dZ_s4 = np.zeros((n_tot, 256), dtype=np.float64)
        g_pl_sum = torch.zeros((P, 128), dtype=torch.float64)
        g_pl_all = np.zeros((n_tot, P, 128), dtype=np.float32)

        for i0 in range(0, n_tot, 64):
            i1 = min(n_tot, i0 + 64)
            zpl = loaded["z_conf_pl"][i0:i1].clone().detach().float().requires_grad_(True)
            zlp = loaded["z_conf_lp"][i0:i1].clone().detach().float().requires_grad_(True)
            scl = loaded["s_conf_lig"][i0:i1].clone().detach().float().requires_grad_(True)
            g1 = loaded["g1_pre"][i0:i1].clone().detach().float().requires_grad_(True)
            g2 = loaded["g2_pre"][i0:i1].clone().detach().float().requires_grad_(True)
            with torch.enable_grad():
                L_bal, info = engine.eval_frozen_readout_heads(zpl, zlp, scl, g1, g2, mw=mws[i0:i1], n_lig_tokens=nligs[i0:i1], obj_name="balanced", c_aff=c_aff)
                L_ip = 1.45 * torch.log(info["pkt_ip"].clamp(0.05, 0.995))
                L_ap = 1.00 * torch.log(info["aff_p"].clamp(0.05, 0.995))
                L_av = 1.25 * torch.log(torch.sigmoid((-info["aff_v"] - float(c_aff)) / 0.55).clamp(0.02, 0.995))
                g_ip_pl, g_ip_lp = torch.autograd.grad(L_ip.sum(), (zpl, zlp), retain_graph=True)
                g_ap_1, g_ap_2 = torch.autograd.grad(L_ap.sum(), (g1, g2), retain_graph=True)
                g_av_1, g_av_2 = torch.autograd.grad(L_av.sum(), (g1, g2), retain_graph=False)

            g_pl_cpu = g_ip_pl.detach().cpu()
            g_pl_sum += g_pl_cpu.double().sum(0)
            g_pl_all[i0:i1] = g_pl_cpu.numpy()
            g_ip_cat = torch.cat([g_pl_cpu.reshape(i1 - i0, -1), g_ip_lp.detach().cpu().reshape(i1 - i0, -1)], dim=1).double()
            g_ap_cat = torch.cat([g_ap_1.detach().cpu().reshape(i1 - i0, -1), g_ap_2.detach().cpu().reshape(i1 - i0, -1)], dim=1).double()
            g_av_cat = torch.cat([g_av_1.detach().cpu().reshape(i1 - i0, -1), g_av_2.detach().cpu().reshape(i1 - i0, -1)], dim=1).double()

            z_ip = (g_ip_cat @ W_ip_blk.T).numpy()
            z_ap = (g_ap_cat @ W_aff_blk.T).numpy()
            z_av = (g_av_cat @ W_aff_blk.T).numpy()
            dZ_ip[i0:i1] = z_ip
            dZ_ap[i0:i1] = z_ap
            dZ_av[i0:i1] = z_av
            dZ_bal[i0:i1] = z_ip + z_ap + z_av

        # Scalar4Comp per-anchor gradients
        for i, r in enumerate(scores):
            ip, ap, av, occ = float(r["pkt_ipsae"]), float(r["aff_prob"]), float(r["aff_val"]), float(r.get("pkt_occ", 1.0))
            gy = torch.tensor([
                1.45 / max(0.05, min(0.995, ip)),
                1.00 / max(0.05, min(0.995, ap)),
                -(1.25 / 0.55) * (1.0 - lab.sig((-av - c_aff) / 0.55)),
                (0.90 / max(0.025, min(0.50, occ))) if occ < 0.50 else 0.0,
            ], dtype=torch.float64)
            dZ_s4[i] = (W_s4 @ gy).numpy()

        # Norm shares in Z-space (post-cliff-fix!)
        n_ip = np.linalg.norm(dZ_ip, axis=1)
        n_ap = np.linalg.norm(dZ_ap, axis=1)
        n_av = np.linalg.norm(dZ_av, axis=1)
        n_tot_sum = n_ip + n_ap + n_av + 1e-12
        cos_ip_aff = np.sum(dZ_ip * (dZ_ap + dZ_av), axis=1) / (n_ip * np.linalg.norm(dZ_ap + dZ_av, axis=1) + 1e-12)
        cos_ap_av = np.sum(dZ_ap * dZ_av, axis=1) / (n_ap * n_av + 1e-12)

        # Frontier bottleneck strata!
        ips_arr = np.array([float(r["pkt_ipsae"]) for r in scores])
        aps_arr = np.array([float(r["aff_prob"]) for r in scores])
        hi_ip_lo_ap = np.where((ips_arr >= np.percentile(ips_arr, 75)) & (aps_arr <= np.percentile(aps_arr, 40)))[0]
        lo_ip_hi_ap = np.where((ips_arr <= np.percentile(ips_arr, 40)) & (aps_arr >= np.percentile(aps_arr, 75)))[0]
        top10_j = np.argsort(j_vals)[-max(20, n_tot // 10):]

        def row_cos(A: np.ndarray, B: np.ndarray) -> float:
            c = np.sum(A * B, axis=1) / (np.linalg.norm(A, axis=1) * np.linalg.norm(B, axis=1) + 1e-12)
            return round(float(np.mean(c)), 4)

        cm_dir = dZ_bal.mean(axis=0, keepdims=True)
        s1_dir = W_s1.numpy()[None, :]

        # Part C: Spatial rank & geometry of W_{z -> z_conf_pl}^T
        W_pl = Ws[0].double().reshape(256, P, 128)
        g_pl_mean = g_pl_sum / float(n_tot)  # [P, 128]
        V_res = np.stack([(W_pl[:, p, :] @ g_pl_mean[p]).numpy() for p in range(P)], axis=0)  # [P, 256]
        _, s_res, _ = np.linalg.svd(V_res, full_matrices=False)
        p_sv = (s_res ** 2) / max(float(np.sum(s_res ** 2)), 1e-12)
        eff_rank_res = float(np.exp(-np.sum(p_sv * np.log(np.maximum(p_sv, 1e-12)))))
        top1_var_res = float(p_sv[0])
        # Exact vs residue-averaged pullback cosine per molecule
        g_pl_unif = np.broadcast_to(g_pl_all.mean(axis=1, keepdims=True), g_pl_all.shape)
        W_pl_flat = Ws[0].double().numpy()  # [256, P*128]
        dz_pl_exact = g_pl_all.reshape(n_tot, -1) @ W_pl_flat.T
        dz_pl_unif = g_pl_unif.reshape(n_tot, -1) @ W_pl_flat.T
        cos_exact_vs_unif = row_cos(dz_pl_exact, dz_pl_unif)

        # Pairwise residue cosine vs 3D Ca distance (if crystal PDB available)
        dist_cos_corr = None
        fdir_t = get_fixture_dir(tgt)
        pdb_list = [fdir_t / "protein.pdb", fdir_t / "receptor.pdb"] + sorted(fdir_t.glob("*.pdb"))
        for pdb_cand in pdb_list:
            ca = parse_pocket_ca_coords(pdb_cand, ppos)
            if ca is not None and len(ca) == P:
                Vn = V_res / (np.linalg.norm(V_res, axis=1, keepdims=True) + 1e-12)
                C_mat = Vn @ Vn.T
                D_mat = np.linalg.norm(ca[:, None, :] - ca[None, :, :], axis=2)
                iu = np.triu_indices(P, k=1)
                dist_cos_corr = round(lab.spearman_np(D_mat[iu], C_mat[iu]), 4)
                break

        mean_dirs_by_tgt[tgt] = {
            "bal": dZ_bal.mean(0),
            "ip": dZ_ip.mean(0),
            "aff": (dZ_ap + dZ_av).mean(0),
            "s1": W_s1.numpy(),
        }

        per_target[tgt] = {
            "P": P, "n": n_tot, "c_aff_pre1500": round(c_aff, 4),
            "rawdual_r2": r2s, "rawdual_a": a_sels,
            "stage2_oof": s2_res,
            "z_grad_shares_all": {
                "ip_pct": round(100.0 * float(np.mean(n_ip / n_tot_sum)), 1),
                "ap_pct": round(100.0 * float(np.mean(n_ap / n_tot_sum)), 1),
                "av_pct": round(100.0 * float(np.mean(n_av / n_tot_sum)), 1),
                "cos_ip_vs_aff": round(float(np.mean(cos_ip_aff)), 4),
                "cos_ap_vs_av": round(float(np.mean(cos_ap_av)), 4),
            },
            "z_grad_shares_top10": {
                "ip_pct": round(100.0 * float(np.mean(n_ip[top10_j] / n_tot_sum[top10_j])), 1),
                "ap_pct": round(100.0 * float(np.mean(n_ap[top10_j] / n_tot_sum[top10_j])), 1),
                "av_pct": round(100.0 * float(np.mean(n_av[top10_j] / n_tot_sum[top10_j])), 1),
            },
            "bottleneck_adaptation": {
                "hi_ip_lo_ap_n": len(hi_ip_lo_ap),
                "hi_ip_lo_ap_ip_pct": round(100.0 * float(np.mean(n_ip[hi_ip_lo_ap] / n_tot_sum[hi_ip_lo_ap])), 1) if len(hi_ip_lo_ap) else None,
                "lo_ip_hi_ap_n": len(lo_ip_hi_ap),
                "lo_ip_hi_ap_ip_pct": round(100.0 * float(np.mean(n_ip[lo_ip_hi_ap] / n_tot_sum[lo_ip_hi_ap])), 1) if len(lo_ip_hi_ap) else None,
                "cos_1hZ_vs_ConstMeanG_all": row_cos(dZ_bal, np.repeat(cm_dir, n_tot, axis=0)),
                "cos_1hZ_vs_ConstMeanG_top10": row_cos(dZ_bal[top10_j], np.repeat(cm_dir, len(top10_j), axis=0)),
                "cos_1hZ_vs_Scalar1_all": row_cos(dZ_bal, np.repeat(s1_dir, n_tot, axis=0)),
                "cos_1hZ_vs_Scalar4_all": row_cos(dZ_bal, dZ_s4),
                "cos_1hZ_vs_Scalar4_top10": row_cos(dZ_bal[top10_j], dZ_s4[top10_j]),
            },
            "spatial_pae_rank": {
                "eff_rank_v_p": round(eff_rank_res, 2),
                "top1_var_frac": round(top1_var_res, 3),
                "cos_exact_vs_unif_pae": cos_exact_vs_unif,
                "spearman_3d_dist_vs_cos": dist_cos_corr,
            },
        }
        print(f"[{tgt.upper()}] shares_all={per_target[tgt]['z_grad_shares_all']} | adapt={per_target[tgt]['bottleneck_adaptation']} | spatial={per_target[tgt]['spatial_pae_rank']}", flush=True)
        if s2_res:
            print(f"  Stage2 OOF: { {k: v['rho_J'] for k, v in s2_res.items()} }", flush=True)

    # Cross-protein off-diagonal cosines by head!
    xprot_cos = {}
    for kind in ("bal", "ip", "aff", "s1"):
        off = []
        for i, t1 in enumerate(args.targets):
            for j, t2 in enumerate(args.targets):
                if i < j:
                    v1, v2 = mean_dirs_by_tgt[t1][kind], mean_dirs_by_tgt[t2][kind]
                    off.append(float(np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-12)))
        xprot_cos[kind] = round(float(np.mean(off)), 4) if off else None
    print("[CROSS-PROTEIN MEAN OFF-DIAG COSINE BY HEAD]", xprot_cos, flush=True)

    out = {"coati_z_geometry": z_geom, "xprot_offdiag_cos": xprot_cos, "per_target": per_target, "elapsed_s": round(time.time() - t0, 1)}
    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps(out, indent=2))
    print(f"WROTE {args.out_json} in {out['elapsed_s']}s")


if __name__ == "__main__":
    main()

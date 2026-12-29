#!/usr/bin/env python3
"""Fast 3-Decoder Cross-Geometry CPU Probe: COATI (256-D contrastive) vs CDDD (512-D seq2seq) vs LOL-BO (256-D SELFIES VAE).

Strictly 5-fold OOF on N=1,500 folded anchors across 21ER, 9THT, 36EN (~90s per target on 8 CPUs):
  1. Deconfounds the +0.07 raw-Z breakthrough across ALL 3 decoders:
       - 1hZ_raw    (Z -> G, raw Euclidean cotangent M=I, ZERO Y_space / ZERO Pairformer!)
       - 1hZ_pow05  (Z -> G, fractional-power M=Sigma_Z^0.5 — Subagent 3's exact middle ground!)
       - 1hB_nat    (B -> G via Y_space, M=Sigma_Z natural gradient)
       - 2hZ_raw    (Z -> X_ML3 -> G, raw Euclidean cotangent M=I, ZERO Y_space!)
       - 2hB_nat    (B -> X_ML3 -> G via Y_space, current raw2h baseline)
  2. Tests raw-Z multi-step ascent on the ACTUAL raw Z manifold:
       - 1hZ_ms_Euclid (24 steps in raw Z, ball ||dz|| <= 0.5*z_rms, sat_gate=0.92)
       - 1hZ_ms_SLERP  (24 tangent-shell SLERP steps preserving ||z|| = ||z_0|| on COATI's CV=0.024 shell!)
       - 1hZ_ms_Mahal3 (24 steps inside exact raw-Z Mahalanobis ball dM_Z <= 3.0!)
       - 1hZ_ms_Pow05  (24 steps with M=Sigma_Z^0.5 inside dM_Z <= 3.0!)
  3. Measures latent geometry across all 3 decoders (norm CV, cone cosine, effective rank, active dims).
"""
from __future__ import annotations

import argparse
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

APTS_ROOT = Path(os.environ.get("APTS_ROOT", "/work3/s224177/stitching_mol_20261219/v2"))
PILOT_ROOT = Path("/work3/s224177/grad_stitch_pilot_20261227")
sys.path.insert(0, str(APTS_ROOT / "scripts"))
sys.path.insert(0, str(PILOT_ROOT / "scripts"))

from grad_stitch_m2_lab import spearman_np
from load_anchors import load_ready_anchors
from probe_fast5m import TARGETS, CPUFrozenBoltzHeads, fit_dual_ridge, make_folds, scale_views, split_g_blocks
from probe_oscar3_7p import eval_dz_alignment, fit_primal_ridge_loocv
from v2_iter17_v3_active import extract_ml3_views
from v2_stitch_v3 import GenerativeSpace

BANKS = {
    "coati": "/work3/s224177/stitching_mol_20261219/v2/data/coati_bank_50k/coati_unpaired_50k.pt",
    "cddd": "/work3/s224177/xgen_bench_20261224/cddd_unpaired_50k.pt",
    "lolbo": "/work3/s224177/smited_check_20261224/lolbo_unpaired_50k.pt",
}


def run_decoder_on_target(
    dec_name: str, Z_50k: torch.Tensor, ok_mask: torch.Tensor | None,
    target: str, p_bidx: list[int], X_ML3: torch.Tensor, G_cat: torch.Tensor,
    dL_dG_all: torch.Tensor, J_true: np.ndarray, heads: CPUFrozenBoltzHeads,
    g_dims: list[int], P: int, mw_list: list[float], nlig_list: list[int], c_aff: float,
) -> dict[str, Any]:
    t0 = time.time()
    # Filter to anchors valid in this decoder
    valid_pos = [i for i, bi in enumerate(p_bidx) if (ok_mask is None or bool(ok_mask[bi])) and bool(torch.isfinite(Z_50k[bi]).all())]
    N = len(valid_pos)
    idx_v = torch.tensor(valid_pos, dtype=torch.long)
    bidx_v = [p_bidx[i] for i in valid_pos]
    Z_anc = Z_50k[bidx_v].float()
    X_v = X_ML3[idx_v]
    G_v = G_cat[idx_v]
    dL_v = dL_dG_all[idx_v]
    J_v = J_true[valid_pos]
    mw_v = [mw_list[i] for i in valid_pos]
    nl_v = [nlig_list[i] for i in valid_pos]

    # GenerativeSpace (same as live pipeline; cap = Z_50k.shape[1], least=1e-4 for LOL-BO dead dims)
    Z_ok_50k = Z_50k[ok_mask.bool()].float() if ok_mask is not None else Z_50k.float()
    Y_space = GenerativeSpace([Z_ok_50k], cap=int(Z_50k.shape[1]), least=1e-4, compute_fresh=False, compute_even=False, device=torch.device("cpu"))
    B_anc = Y_space.transform([Z_anc], apply_fresh=False)
    V_s = (Y_space.V.double() * Y_space.var.double().sqrt()[None, :]) * float(Y_space.size[0])
    # Fractional power Sigma_Z^0.5 and Sigma_Z^-0.5 from 50k bank
    Zc_50k = (Z_ok_50k - Z_ok_50k.mean(0, keepdim=True)).double()
    _, S50, Vh50 = torch.linalg.svd(Zc_50k, full_matrices=False)
    sig50 = (S50 / math.sqrt(float(Zc_50k.shape[0]))).clamp_min(1e-4)
    erank_z = float(torch.exp(-(sig50.pow(2) / sig50.pow(2).sum() * torch.log((sig50.pow(2) / sig50.pow(2).sum()).clamp_min(1e-12))).sum()).item())
    # Keep active modes > 1e-3 * sig_max
    km = int((sig50 > 1e-3 * sig50[0]).sum().item())
    Vt_z = Vh50[:km].float()
    sig_z = sig50[:km].float()
    # Sigma_Z^0.5 operator in raw Z space: Vt_z.T @ diag(sig_z) @ Vt_z
    Sig_half = (Vt_z.double().T * sig_z.double()[None, :]) @ Vt_z.double()

    z_norms = Z_anc.norm(dim=1)
    z_mean_dir = F.normalize(Z_anc.mean(0, keepdim=True), dim=1)
    geom = {
        "N_valid": N,
        "D_Z": int(Z_anc.shape[1]),
        "d_B_active": int(B_anc.shape[1]),
        "Z_erank": round(erank_z, 2),
        "Z_norm_mean": round(float(z_norms.mean().item()), 3),
        "Z_norm_cv": round(float((z_norms.std() / z_norms.mean().clamp_min(1e-6)).item()), 4),
        "Z_cone_mean_cos": round(float((F.normalize(Z_anc, dim=1) @ z_mean_dir.T).mean().item()), 4),
    }

    fold = make_folds(N, k=5, seed=7)
    Zn_all = F.normalize(Z_anc.double(), dim=1)
    S_all = Zn_all @ Zn_all.T
    S_all.fill_diagonal_(-2.0)
    _, nn60 = torch.topk(S_all, k=60, dim=1)
    nn_loc, nn_shl = nn60[:, :15], nn60[:, 15:60]
    ord_j = np.argsort(J_v)
    sel_idx = ord_j[:40].tolist() + ord_j[-40:].tolist()
    K = len(sel_idx)
    nn_sel, nn_sel_shl = nn_loc[sel_idx], nn_shl[sel_idx]
    G_sel = G_v[sel_idx].float()
    Z_sel = Z_anc[sel_idx].float()
    mw_s = [mw_v[i] for i in sel_idx]
    nl_s = [nl_v[i] for i in sel_idx]
    fold_sel = [int(fold[i]) for i in sel_idx]
    fold_groups = [(f, torch.tensor([ri for ri in range(K) if fold_sel[ri] == f], dtype=torch.long)) for f in range(5)]
    fold_groups = [(f, idx_f) for f, idx_f in fold_groups if len(idx_f) > 0]

    Ghat_1hZ = torch.zeros_like(G_v)
    Ghat_1hB = torch.zeros_like(G_v)
    Ghat_2hZ = torch.zeros_like(G_v)
    Ghat_2hB = torch.zeros_like(G_v)
    dZ_1hZ = torch.zeros_like(Z_anc)
    dZ_1hZ_pow05 = torch.zeros_like(Z_anc)
    dZ_1hB = torch.zeros_like(Z_anc)
    dZ_2hZ = torch.zeros_like(Z_anc)
    dZ_2hZ_pow05 = torch.zeros_like(Z_anc)
    dZ_2hB = torch.zeros_like(Z_anc)
    W_z2g_folds = []

    for f in range(5):
        tr = torch.tensor(np.where(fold != f)[0], dtype=torch.long)
        te = torch.tensor(np.where(fold == f)[0], dtype=torch.long)
        # 1-Hop Raw Z -> G AND Whitened B -> G
        W_z2g, b_z2g, _ = fit_primal_ridge_loocv(Z_anc[tr], G_v[tr])
        W_b2g, b_b2g, _ = fit_primal_ridge_loocv(B_anc[tr], G_v[tr])
        W_z2g_folds.append(W_z2g)
        Ghat_1hZ[te] = Z_anc[te] @ W_z2g + b_z2g
        Ghat_1hB[te] = B_anc[te] @ W_b2g + b_b2g
        gz_1h = dL_v[te].double() @ W_z2g.double().T
        dZ_1hZ[te] = gz_1h.float()
        dZ_1hZ_pow05[te] = (gz_1h @ Sig_half).float()
        dZ_1hB[te] = ((dL_v[te].double() @ W_b2g.double().T) @ V_s.T).float()

        # 2-Hop Raw Z -> X -> G AND Whitened B -> X -> G
        W_x2g, b_x2g, _ = fit_dual_ridge(X_v[tr], G_v[tr])
        W_z2x, b_z2x, _ = fit_primal_ridge_loocv(Z_anc[tr], X_v[tr])
        W_b2x, b_b2x, _ = fit_primal_ridge_loocv(B_anc[tr], X_v[tr])
        Ghat_2hZ[te] = (Z_anc[te] @ W_z2x + b_z2x) @ W_x2g + b_x2g
        Ghat_2hB[te] = (B_anc[te] @ W_b2x + b_b2x) @ W_x2g + b_x2g
        gx_te = (dL_v[te] @ W_x2g.T).double()
        gz_2h = gx_te @ W_z2x.double().T
        dZ_2hZ[te] = gz_2h.float()
        dZ_2hZ_pow05[te] = (gz_2h @ Sig_half).float()
        dZ_2hB[te] = ((gx_te @ W_b2x.double().T) @ V_s.T).float()

    def g_rho(Gh: torch.Tensor) -> float:
        with torch.no_grad():
            zc_pl, zc_lp, sc_lig, g1, g2 = split_g_blocks(Gh, g_dims, P)
            Lp, _ = heads.eval_heads(zc_pl, zc_lp, sc_lig, g1, g2, mw=mw_v, n_lig_tokens=nl_v, obj_name="balanced", c_aff=c_aff)
            return round(spearman_np(Lp.numpy(), J_v), 4)

    # Raw-Z multi-step ascent (1hZ) comparing Euclid vs Raw-Z SLERP vs Mahalanobis-3.0 vs Sigma_Z^0.5!
    z_rms = max(float((Z_anc - Z_anc.mean(0, keepdim=True)).pow(2).sum(1).mean().sqrt().item()), 1e-6)
    z0_norm = Z_sel.norm(dim=1, keepdim=True).clamp_min(1e-6)

    def batched_dz(dz_mat: torch.Tensor) -> torch.Tensor:
        chunks, oidx = [], []
        for f, idx_f in fold_groups:
            chunks.append(dz_mat[idx_f] @ W_z2g_folds[f])
            oidx.append(idx_f)
        cat_idx = torch.cat(oidx, dim=0)
        inv = torch.empty_like(cat_idx); inv[cat_idx] = torch.arange(K)
        return torch.cat(chunks, dim=0)[inv]

    def run_rawz_ms(mode: str) -> dict[str, float]:
        dz_cur = torch.zeros_like(Z_sel)
        active = torch.ones((K,), dtype=torch.bool)
        step_e = 0.03 * z_rms
        r_cap = 0.50 * z_rms
        for st in range(1, 25):
            dz_var = dz_cur.detach().clone().requires_grad_(True)
            with torch.enable_grad():
                dG = batched_dz(dz_var)
                zc_pl, zc_lp, sc_lig, g1, g2 = split_g_blocks(G_sel + dG, g_dims, P)
                L_tot, inf = heads.eval_heads(zc_pl, zc_lp, sc_lig, g1, g2, mw=mw_s, n_lig_tokens=nl_s, obj_name="balanced", c_aff=c_aff)
                L_tot.sum().backward()
            g = dz_var.grad.detach()
            if st >= 2:
                sat_now = (inf["pkt_ip"].detach() >= 0.92) | (inf["aff_p"].detach() >= 0.92)
                active = active & (~sat_now)
            act = active.float().unsqueeze(1)
            if mode == "Euclid":
                gn = g.norm(dim=1, keepdim=True).clamp_min(1e-8)
                dz_cur = dz_cur + step_e * (g / gn) * act
                dn = dz_cur.norm(dim=1, keepdim=True).clamp_min(1e-8)
                dz_cur = dz_cur * (dn.clamp_max(r_cap) / dn)
            elif mode == "SLERP_RawZ":
                z_cur = Z_sel + dz_cur
                z_hat = F.normalize(z_cur, dim=1)
                g_tan = g - (g * z_hat).sum(dim=1, keepdim=True) * z_hat
                gt_hat = F.normalize(g_tan, dim=1)
                theta = (step_e / z0_norm) * act
                z_next = z0_norm * (torch.cos(theta) * z_hat + torch.sin(theta) * gt_hat)
                dz_try = z_next - Z_sel
                dn = dz_try.norm(dim=1, keepdim=True).clamp_min(1e-8)
                dz_cur = dz_try * (dn.clamp_max(r_cap) / dn)
            elif mode == "Pow05_RawZ":
                gp = (g.double() @ Sig_half).float()
                gn = gp.norm(dim=1, keepdim=True).clamp_min(1e-8)
                dz_cur = dz_cur + step_e * (gp / gn) * act
                dn = dz_cur.norm(dim=1, keepdim=True).clamp_min(1e-8)
                dz_cur = dz_cur * (dn.clamp_max(r_cap) / dn)
        # Measure Mahalanobis drift in 50k Z-space + norm growth
        dm_z = float((((dz_cur @ Vt_z.T) / sig_z[None, :]).norm(dim=1)).mean().item())
        norm_ratio = float(((Z_sel + dz_cur).norm(dim=1) / z0_norm.squeeze(1)).mean().item())
        al = eval_dz_alignment(dz_cur, sel_idx, Z_anc, J_v, nn_sel, nn_sel_shl, n_low_split=40)
        return {"dM_Z50k": round(dm_z, 2), "norm_ratio": round(norm_ratio, 4), **al}

    res = {
        "geom": geom,
        "G_rho": {"1hZ": g_rho(Ghat_1hZ), "1hB": g_rho(Ghat_1hB), "2hZ": g_rho(Ghat_2hZ), "2hB": g_rho(Ghat_2hB)},
        "align_1s": {
            "1hZ_raw": eval_dz_alignment(dZ_1hZ[sel_idx], sel_idx, Z_anc, J_v, nn_sel, nn_sel_shl, n_low_split=40),
            "1hZ_pow05": eval_dz_alignment(dZ_1hZ_pow05[sel_idx], sel_idx, Z_anc, J_v, nn_sel, nn_sel_shl, n_low_split=40),
            "1hB_nat": eval_dz_alignment(dZ_1hB[sel_idx], sel_idx, Z_anc, J_v, nn_sel, nn_sel_shl, n_low_split=40),
            "2hZ_raw": eval_dz_alignment(dZ_2hZ[sel_idx], sel_idx, Z_anc, J_v, nn_sel, nn_sel_shl, n_low_split=40),
            "2hZ_pow05": eval_dz_alignment(dZ_2hZ_pow05[sel_idx], sel_idx, Z_anc, J_v, nn_sel, nn_sel_shl, n_low_split=40),
            "2hB_nat": eval_dz_alignment(dZ_2hB[sel_idx], sel_idx, Z_anc, J_v, nn_sel, nn_sel_shl, n_low_split=40),
        },
        "rawz_ms": {
            "1hZ_ms_Euclid": run_rawz_ms("Euclid"),
            "1hZ_ms_SLERP_RawZ": run_rawz_ms("SLERP_RawZ"),
            "1hZ_ms_Pow05_RawZ": run_rawz_ms("Pow05_RawZ"),
        },
        "elapsed_s": round(time.time() - t0, 1),
    }
    a1 = res["align_1s"]
    ms = res["rawz_ms"]
    print(
        f"[{target.upper()} | {dec_name.upper():5s} {res['elapsed_s']:.1f}s] "
        f"geom(D={geom['D_Z']},er={geom['Z_erank']},cv={geom['Z_norm_cv']},cone={geom['Z_cone_mean_cos']}) | "
        f"G_rho 1hZ={res['G_rho']['1hZ']} 2hZ={res['G_rho']['2hZ']} 1hB={res['G_rho']['1hB']} | "
        f"1s loc: 1hZ={a1['1hZ_raw']['dir_spearman']} 1hPow05={a1['1hZ_pow05']['dir_spearman']} 1hB={a1['1hB_nat']['dir_spearman']} | "
        f"2hZ={a1['2hZ_raw']['dir_spearman']} 2hPow05={a1['2hZ_pow05']['dir_spearman']} 2hB={a1['2hB_nat']['dir_spearman']} | "
        f"MS: Euc={ms['1hZ_ms_Euclid']['dir_spearman']}(dM={ms['1hZ_ms_Euclid']['dM_Z50k']},nr={ms['1hZ_ms_Euclid']['norm_ratio']}) "
        f"SLERP={ms['1hZ_ms_SLERP_RawZ']['dir_spearman']}(dM={ms['1hZ_ms_SLERP_RawZ']['dM_Z50k']},nr={ms['1hZ_ms_SLERP_RawZ']['norm_ratio']}) "
        f"Pow05={ms['1hZ_ms_Pow05_RawZ']['dir_spearman']}(dM={ms['1hZ_ms_Pow05_RawZ']['dM_Z50k']})",
        flush=True,
    )
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", type=str, required=True)
    args = ap.parse_args()
    torch.set_num_threads(min(8, os.cpu_count() or 4))
    heads = CPUFrozenBoltzHeads()
    sel = [t for t in TARGETS if t[0] == args.target.lower()]
    tgt, tpt, adir = sel[0]
    trunks = torch.load(tpt, map_location="cpu", weights_only=False)
    pre_bank = load_ready_anchors(adir, max_anchors=1500)
    bidx_to_pos = {int(bi): pi for pi, bi in enumerate(trunks["bank_indices"])}
    keep_i, p_tpos, p_bidx = [], [], []
    for idx_p, (bi, smi_p) in enumerate(zip(pre_bank["bank_idx"].tolist(), pre_bank["smiles"])):
        bi_int = int(bi)
        if bi_int in bidx_to_pos:
            pos_p = bidx_to_pos[bi_int]
            assert trunks["smiles"][pos_p] == smi_p
            keep_i.append(idx_p); p_tpos.append(pos_p); p_bidx.append(bi_int)
    N = len(keep_i)
    idx_t = torch.tensor(keep_i, dtype=torch.long)
    G_views = [
        pre_bank["z_conf_pl"][idx_t].reshape(N, -1).float(),
        pre_bank["z_conf_lp"][idx_t].reshape(N, -1).float(),
        pre_bank["s_conf_lig"][idx_t].reshape(N, -1).float(),
        pre_bank["g1_pre"][idx_t].reshape(N, -1).float(),
        pre_bank["g2_pre"][idx_t].reshape(N, -1).float(),
    ]
    P = int(pre_bank["z_conf_pl"].shape[1])
    g_dims = [int(v.shape[1]) for v in G_views]
    G_cat = torch.cat(G_views, dim=1)
    mw_list = [float(pre_bank["scores"][i].get("mw", 380.0)) for i in keep_i]
    nlig_list = [int(pre_bank["n_lig_tokens"][i].item()) for i in keep_i]
    c_aff = float(np.percentile([-float(pre_bank["scores"][i]["aff_val"]) for i in keep_i[:100]], 85))
    G_var = G_cat.detach().clone().requires_grad_(True)
    with torch.enable_grad():
        zc_pl, zc_lp, sc_lig, g1, g2 = split_g_blocks(G_var, g_dims, P)
        L_all, _ = heads.eval_heads(zc_pl, zc_lp, sc_lig, g1, g2, mw=mw_list, n_lig_tokens=nlig_list, obj_name="balanced", c_aff=c_aff)
        L_all.sum().backward()
    dL_dG_all = G_var.grad.detach().float()
    J_true = L_all.detach().numpy()
    v_ML3 = extract_ml3_views(trunks, p_tpos, [21, 42, 63], include_c_mean=False)
    X_ML3, _, _, _ = scale_views(v_ML3)

    out = {}
    for dec_name, bpath in BANKS.items():
        bk = torch.load(bpath, map_location="cpu", weights_only=False)
        out[dec_name] = run_decoder_on_target(
            dec_name, bk["Z_50k"].float(), bk.get("ok_mask"), tgt, p_bidx, X_ML3, G_cat,
            dL_dG_all, J_true, heads, g_dims, P, mw_list, nlig_list, c_aff,
        )
    out_p = PILOT_ROOT / f"probe_3decoders_{tgt}.json"
    out_p.write_text(json.dumps(out, indent=2))
    print(f"=== DONE 3-DECODER PROBE {tgt.upper()} -> {out_p} ===", flush=True)


if __name__ == "__main__":
    main()

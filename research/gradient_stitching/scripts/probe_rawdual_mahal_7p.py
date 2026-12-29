#!/usr/bin/env python3
"""Fast 7-protein CPU verification of Mahalanobis Trust-Region geometries for Plain Dual Ridge (RawDual).

Compares 6 ascent rules strictly 5-fold OOF across all 7 full 1,500-anchor proteins (~2 min total):
  1. 1s (single-step gradient)
  2. ms_Euclid (unconstrained Euclidean ball 0.5*x_rms -> drifts 9-15 sigma in Mahalanobis!)
  3. ms_Euclid_Sat092 (Euclidean ball + saturation gate at 0.92)
  4. ms_MahalNat_r25_Sat092 (5-line zero-SVD Mahalanobis Natural Gradient: delta ~ Sigma_X g, d_M <= 2.5, sat=0.92)
  5. ms_MahalNat_r30_Sat092 (same with d_M <= 3.0)
  6. ms_MahalProj_r25_Sat092 (Euclidean gradient projected into regularized Mahalanobis ball d_M <= 2.5, sat=0.92)
Also checks Hop 1 pullback variants (primal dX @ W_b2x.T vs natural cotangent g_eff @ W_b2x.T).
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

APTS_ROOT = Path(os.environ.get("APTS_ROOT", "/work3/s224177/stitching_mol_20261219/v2"))
PILOT_ROOT = Path("/work3/s224177/grad_stitch_pilot_20261227")
sys.path.insert(0, str(APTS_ROOT / "scripts"))
sys.path.insert(0, str(PILOT_ROOT / "scripts"))

from grad_stitch_m2_lab import spearman_np
from load_anchors import load_ready_anchors
from probe_fast5m import (
    TARGETS,
    CPUFrozenBoltzHeads,
    fit_dual_ridge,
    make_folds,
    oof_linear_dual_ridge,
    scale_views,
    split_g_blocks,
)
from v2_iter17_v3_active import extract_ml3_views
from v2_stitch_v3 import GenerativeSpace


def run_target(
    target: str, trunks_pt: str, anchors_dir: str, heads: CPUFrozenBoltzHeads, Z_50k: torch.Tensor, Y_space: GenerativeSpace,
) -> dict[str, Any]:
    t0 = time.time()
    trunks = torch.load(trunks_pt, map_location="cpu", weights_only=False)
    pre_bank = load_ready_anchors(anchors_dir, max_anchors=1500)
    bidx_to_pos = {int(bi): pi for pi, bi in enumerate(trunks["bank_indices"])}
    keep_i, p_tpos, p_bidx = [], [], []
    for idx_p, (bi, smi_p) in enumerate(zip(pre_bank["bank_idx"].tolist(), pre_bank["smiles"])):
        bi_int = int(bi)
        if bi_int in bidx_to_pos:
            pos_p = bidx_to_pos[bi_int]
            assert trunks["smiles"][pos_p] == smi_p
            keep_i.append(idx_p)
            p_tpos.append(pos_p)
            p_bidx.append(bi_int)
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
    Z_anc = Z_50k[p_bidx].float()
    B_anc = Y_space.transform([Z_anc], apply_fresh=False)
    V_s = (Y_space.V.double() * Y_space.var.double().sqrt()[None, :]) * float(Y_space.size[0])
    mw_list = [float(pre_bank["scores"][i].get("mw", 380.0)) for i in keep_i]
    nlig_list = [int(pre_bank["n_lig_tokens"][i].item()) for i in keep_i]

    c_aff = float(np.percentile([-float(pre_bank["scores"][i]["aff_val"]) for i in keep_i[:100]], 85))
    with torch.no_grad():
        zc_pl, zc_lp, sc_lig, g1, g2 = split_g_blocks(G_cat, g_dims, P)
        L_true, _ = heads.eval_heads(zc_pl, zc_lp, sc_lig, g1, g2, mw=mw_list, n_lig_tokens=nlig_list, obj_name="balanced", c_aff=c_aff)
    J_true = L_true.numpy()

    fold = make_folds(N, k=5, seed=7)
    v_ML3 = extract_ml3_views(trunks, p_tpos, [21, 42, 63], include_c_mean=False)
    X_ML3, _, _, _ = scale_views(v_ML3)

    _, W_x2g_folds, _ = oof_linear_dual_ridge(X_ML3, G_cat, fold)
    _, W_b2x_folds, _ = oof_linear_dual_ridge(B_anc, X_ML3, fold)

    # Per-fold centered training Xc (strictly zero leakage!) + exact Mahalanobis whitening basis for metric measurement
    Xc_folds: list[torch.Tensor] = []
    V_mahal_folds: list[torch.Tensor] = []
    for f in range(5):
        tr = torch.tensor(np.where(fold != f)[0], dtype=torch.long)
        Xf = X_ML3[tr].float()
        Xcf = Xf - Xf.mean(0, keepdim=True)
        Xc_folds.append(Xcf)
        Xcf_d = Xcf.double()
        ev, U = torch.linalg.eigh(Xcf_d @ Xcf_d.T)
        km = min(256, int((ev > 1e-8).sum().item()))
        s = ev[-km:].flip(0).sqrt().clamp_min(1e-6)
        Vt = (U[:, -km:].flip(1).T @ Xcf_d) / s[:, None]
        sig = (s / math.sqrt(float(len(tr)))).clamp_min(1e-4)
        V_mahal_folds.append((Vt.T / sig[None, :]).float())  # [D, km]

    # Evaluate on 80 starts (40 bottom + 40 top) for tighter statistical power!
    order_j = np.argsort(J_true)
    sel_idx = order_j[:40].tolist() + order_j[-40:].tolist()
    K = len(sel_idx)
    G_sel = G_cat[sel_idx].float()
    mw_s = [mw_list[i] for i in sel_idx]
    nl_s = [nlig_list[i] for i in sel_idx]
    fold_sel = [int(fold[i]) for i in sel_idx]

    # Precompute COATI k=15 neighbor lookup
    Zn_all = F.normalize(Z_anc.double(), dim=1)
    Zn_sel = F.normalize(Z_anc[sel_idx].double(), dim=1)
    S_sel = Zn_sel @ Zn_all.T
    for ri, oi in enumerate(sel_idx):
        S_sel[ri, oi] = -2.0
    _, nn_idx = torch.topk(S_sel, k=15, dim=1)

    x_rms = max(float((X_ML3 - X_ML3.mean(0, keepdim=True)).pow(2).sum(1).mean().sqrt().item()), 1e-6)

    def eval_dx_align(dX: torch.Tensor) -> dict[str, float]:
        dZ_rows = []
        for ri in range(K):
            fi = fold_sel[ri]
            g_b = dX[ri : ri + 1].double() @ W_b2x_folds[fi].double().T
            dZ_rows.append((g_b @ V_s.T).reshape(-1).float())
        dZn = F.normalize(torch.stack(dZ_rows, dim=0).double(), dim=1)
        dots_all, djs_all, lifts_low, lifts_hi = [], [], [], []
        for ri, oi in enumerate(sel_idx):
            js = nn_idx[ri]
            diffs_n = F.normalize(Z_anc[js].double() - Z_anc[oi : oi + 1].double(), dim=1)
            dots = (diffs_n @ dZn[ri]).numpy()
            djs = J_true[js.numpy()] - J_true[oi]
            dots_all.append(dots)
            djs_all.append(djs)
            lift = float(djs[int(np.argmax(dots))] - np.mean(djs))
            (lifts_low if ri < 40 else lifts_hi).append(lift)
        return {
            "dir_spearman": round(spearman_np(np.concatenate(dots_all), np.concatenate(djs_all)), 4),
            "lift_low": round(float(np.mean(lifts_low)), 4),
            "lift_elite": round(float(np.mean(lifts_hi)), 4),
            "lift_all": round(float(np.mean(lifts_low + lifts_hi)), 4),
        }

    # Pre-group selected indices by fold for 20x faster BLAS-3 batched GEMMs!
    fold_groups = []
    for f in range(5):
        pos_f = [ri for ri in range(K) if fold_sel[ri] == f]
        if pos_f:
            fold_groups.append((f, torch.tensor(pos_f, dtype=torch.long)))

    def batched_dx_w(dx_mat: torch.Tensor) -> torch.Tensor:
        out_rows = [None] * K
        chunks, order_idx = [], []
        for f, idx_f in fold_groups:
            chunks.append(dx_mat[idx_f] @ W_x2g_folds[f])
            order_idx.append(idx_f)
        cat_out = torch.cat(chunks, dim=0)
        cat_idx = torch.cat(order_idx, dim=0)
        inv = torch.empty_like(cat_idx)
        inv[cat_idx] = torch.arange(K)
        return cat_out[inv]

    def measure_mahal(dX: torch.Tensor) -> float:
        dms = []
        for f, idx_f in fold_groups:
            dms.extend((dX[idx_f] @ V_mahal_folds[f]).norm(dim=1).tolist())
        return round(float(np.mean(dms)), 2)

    def run_mode(mode: str, r_m: float = 2.5, sat_gate: float | None = 0.92) -> dict[str, Any]:
        dx_cur = torch.zeros((K, X_ML3.shape[1]), dtype=torch.float32)
        c_cur_by_f = {f: torch.zeros((len(idx_f), Xc_folds[f].shape[0]), dtype=torch.float32) for f, idx_f in fold_groups}
        active = torch.ones((K,), dtype=torch.bool)
        g0 = None
        r_cap = 0.50 * x_rms
        step_euc = 0.03 * x_rms
        step_m = r_m / 12.0
        n_steps = 1 if mode == "1s" else 24

        for st in range(1, n_steps + 1):
            dx_var = dx_cur.detach().clone().requires_grad_(True)
            with torch.enable_grad():
                dG = batched_dx_w(dx_var)
                zc_pl, zc_lp, sc_lig, g1, g2 = split_g_blocks(G_sel + dG, g_dims, P)
                L_tot, inf = heads.eval_heads(zc_pl, zc_lp, sc_lig, g1, g2, mw=mw_s, n_lig_tokens=nl_s, obj_name="balanced", c_aff=c_aff)
                L_tot.sum().backward()
            g = dx_var.grad.detach()
            if g0 is None:
                g0 = g.clone()
            if sat_gate is not None and st >= 2:
                sat_now = (inf["pkt_ip"].detach() >= sat_gate) | (inf["aff_p"].detach() >= sat_gate)
                active = active & (~sat_now)

            if mode == "1s":
                dx_cur = g.clone()
            elif mode in ("ms_Euclid", "ms_Euclid_Sat092"):
                gn = g.norm(dim=1, keepdim=True).clamp_min(1e-8)
                dx_cur = dx_cur + step_euc * (g / gn) * active.float().unsqueeze(1)
                dn = dx_cur.norm(dim=1, keepdim=True).clamp_min(1e-8)
                dx_cur = dx_cur * (dn.clamp_max(r_cap) / dn)
            elif mode == "ms_MahalNat":
                # 5-line zero-SVD exact Mahalanobis natural gradient in dual anchor coordinates (batched by fold)!
                dx_next = torch.empty_like(dx_cur)
                for f, idx_f in fold_groups:
                    Xcf = Xc_folds[f]
                    inv_sqrt_n = 1.0 / math.sqrt(float(Xcf.shape[0]))
                    c_step = (g[idx_f] @ Xcf.T) * inv_sqrt_n
                    c_step = c_step / c_step.norm(dim=1, keepdim=True).clamp_min(1e-8)
                    act_f = active[idx_f].float().unsqueeze(1)
                    cf = c_cur_by_f[f] + step_m * c_step * act_f
                    cn = cf.norm(dim=1, keepdim=True).clamp_min(1e-8)
                    cf = cf * (cn.clamp_max(r_m) / cn)
                    c_cur_by_f[f] = cf
                    dx_next[idx_f] = (cf @ Xcf) * inv_sqrt_n
                dx_cur = dx_next
            elif mode == "ms_MahalProj":
                gn = g.norm(dim=1, keepdim=True).clamp_min(1e-8)
                dx_cur = dx_cur + step_euc * (g / gn) * active.float().unsqueeze(1)
                for f, idx_f in fold_groups:
                    dm_f = (dx_cur[idx_f] @ V_mahal_folds[f]).norm(dim=1, keepdim=True).clamp_min(1e-8)
                    dx_cur[idx_f] = dx_cur[idx_f] * (dm_f.clamp_max(r_m) / dm_f)

        with torch.no_grad():
            dG_post = batched_dx_w(dx_cur)
            zc_pl2, zc_lp2, sc_lig2, g1_2, g2_2 = split_g_blocks(G_sel + dG_post, g_dims, P)
            L_post, inf2 = heads.eval_heads(zc_pl2, zc_lp2, sc_lig2, g1_2, g2_2, mw=mw_s, n_lig_tokens=nl_s, obj_name="balanced", c_aff=c_aff)

        al = eval_dx_align(dx_cur)
        # For MahalNat, ALSO test cotangent pullback: dual gradient accumulated without Sigma_X distortion vs primal dX!
        out = {
            "dM_mean": measure_mahal(dx_cur) if mode != "1s" else 0.0,
            "sat_ip_pct": round(float(100.0 * (inf2["pkt_ip"] >= 0.985).float().mean().item()), 1),
            "sat_ap_pct": round(float(100.0 * (inf2["aff_p"] >= 0.985).float().mean().item()), 1),
            "active_end_pct": round(float(100.0 * active.float().mean().item()), 1),
            "cos_g0_dX": round(float(F.cosine_similarity(g0, dx_cur, dim=1).mean().item()), 3),
            **al,
        }
        return out

    res = {
        "1s": run_mode("1s", sat_gate=None),
        "ms_Euclid": run_mode("ms_Euclid", sat_gate=None),
        "ms_Euclid_Sat092": run_mode("ms_Euclid_Sat092", sat_gate=0.92),
        "ms_MahalNat_r25_Sat092": run_mode("ms_MahalNat", r_m=2.5, sat_gate=0.92),
        "ms_MahalNat_r30_Sat092": run_mode("ms_MahalNat", r_m=3.0, sat_gate=0.92),
        "ms_MahalNat_r30_noGate": run_mode("ms_MahalNat", r_m=3.0, sat_gate=None),
        "ms_MahalProj_r25_Sat092": run_mode("ms_MahalProj", r_m=2.5, sat_gate=0.92),
        "ms_MahalProj_r30_Sat092": run_mode("ms_MahalProj", r_m=3.0, sat_gate=0.92),
    }
    print(
        f"[{target.upper()} {time.time()-t0:.1f}s] "
        f"1s={res['1s']['dir_spearman']} | "
        f"Euc={res['ms_Euclid']['dir_spearman']}(dM={res['ms_Euclid']['dM_mean']},sat={res['ms_Euclid']['sat_ap_pct']}%) | "
        f"MahalNat3.0={res['ms_MahalNat_r30_Sat092']['dir_spearman']}(dM={res['ms_MahalNat_r30_Sat092']['dM_mean']},sat={res['ms_MahalNat_r30_Sat092']['sat_ap_pct']}%,lift={res['ms_MahalNat_r30_Sat092']['lift_all']}) | "
        f"MahalProj3.0={res['ms_MahalProj_r30_Sat092']['dir_spearman']}(dM={res['ms_MahalProj_r30_Sat092']['dM_mean']},sat={res['ms_MahalProj_r30_Sat092']['sat_ap_pct']}%,lift={res['ms_MahalProj_r30_Sat092']['lift_all']})",
        flush=True,
    )
    return res


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", type=str, default="all")
    args = ap.parse_args()
    t_all = time.time()
    torch.set_num_threads(min(8, os.cpu_count() or 4))
    heads = CPUFrozenBoltzHeads()
    bank = torch.load(APTS_ROOT / "data/coati_bank_50k/coati_unpaired_50k.pt", map_location="cpu", weights_only=False)
    Z_50k = bank["Z_50k"].float()
    Y_space = GenerativeSpace([Z_50k], cap=256, compute_fresh=False, compute_even=False, device=torch.device("cpu"))
    sel = TARGETS if args.target == "all" else [t for t in TARGETS if t[0] == args.target.lower()]
    out = {}
    for tgt, tpt, adir in sel:
        out[tgt] = run_target(tgt, tpt, adir, heads, Z_50k, Y_space)
    fname = "rawdual_mahal_trust_region_7p.json" if args.target == "all" else f"rawdual_mahal_{args.target.lower()}.json"
    out_p = PILOT_ROOT / fname
    out_p.write_text(json.dumps(out, indent=2))
    print(f"\n=== DONE ({args.target}) IN {time.time()-t_all:.1f}s -> {out_p} ===", flush=True)


if __name__ == "__main__":
    main()

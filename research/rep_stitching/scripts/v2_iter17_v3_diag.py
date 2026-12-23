#!/usr/bin/env python3
"""Iteration 17 Fast GPU Diagnostic Sweep for StitchV3 across all 4 cached trunk pools on mypc RTX 4080.

Tests (strictly telemetry — downstream 3D triple-oracle decides every keep/drop!):
  1. Direction 1 (Operator-Norm Blow-Up Fix & 256 -> 1k -> 3k -> 10k Scaling on 21ER & 2P15):
     - Old CovMatch_BW_wsrc vs new KneeCCA_{Mean,Gain2,BW} & KneeRidge_BW
     - With vs without _fresh OOF rescaling; reading 0 vs reading 1; per_block vs per_coord RMS
     - Measures spectral norm ||W||_2 AND held-out FVE, R@1, R@5, PR, rel_norm, ldCos!
  2. Direction 2 (Upgraded Displacement Decoding on 21ER, 2P15, 4ZZN):
     - DirectGlobal (KneeCCA_Gain2, KneeRidge_BW) vs BankKalman_Top16 vs BankKalman_Match64
       vs KneeRidge_BankKalman vs MultiAnc_K16 vs MultiAnc_W32_a125!
  3. Direction 3a (Zero-Extraction Dual-Model Side-by-Side Fusion on Post-Cutoff 21ER, N=256..2,500):
     - Boltz-2 only vs Protenix Base only vs Side-by-Side [Boltz-2 + Protenix Base] (separate per-view RMS)!
  4. Direction 4 (2-Protein Cross-Pocket Prior at N = 64, 256, 1,000 on 21ER & 4ZZN):
     - Target-Only Full vs 2-Protein Residual Transfer vs METHOD.md §3 Matrix-Addition Fusion (AddedPriorFusion)
       vs hour11.py SeenByOtherProteins target view!
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from v2_wide_bridges import (
    _bw_transport_matrix,
    _solve_wsrc_loo_given_gamma,
    compute_anchor_svd,
    fit_bridge,
    fit_pocket_feature_transform,
)
from v2_stitch_v3 import (
    AddedPriorFusion,
    GenerativeSpace,
    KneeCCA,
    KneeRidgeBW,
    build_seen_by_other_proteins_view,
    eval_coati_diagnostics,
    extract_trunk_views,
)


def _norm_w(br) -> float:
    if br.state.get("kind") == "linear":
        return float(torch.linalg.svdvals(br.state["W"].double())[0].item())
    return -1.0


@torch.no_grad()
def run_all(args):
    t0 = time.time()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== ITER 17 STITCH-V3 DIAGNOSTIC SUITE | dev={dev} ===", flush=True)

    wt_dir = Path(args.wide_trunks_dir)
    bank = torch.load(Path(args.bank_pt), map_location="cpu", weights_only=False)
    Z_50k = bank["Z_50k"].float()
    strict_mask = bank["strict_clean"].bool().clone()
    mu_coati = bank["mu_coati"].double()
    Sigma_coati = bank["Sigma_coati"].double()

    tr_21er = torch.load(wt_dir / "wide_trunks_21er_blind.pt", map_location="cpu", weights_only=False)
    tr_2p15 = torch.load(wt_dir / "wide_trunks_2p15_pocket.pt", map_location="cpu", weights_only=False)
    tr_4zzn = torch.load(wt_dir / "wide_trunks_4zzn_pocket_3k.pt", map_location="cpu", weights_only=False)
    tr_21px = torch.load(wt_dir / "wide_trunks_21er_protenix_base.pt", map_location="cpu", weights_only=False)

    # Build exact 50k unpaired COATI target Space ONCE (n=50,000 >> 256 -> exact population cov I_256!)
    Y_space = GenerativeSpace([Z_50k], cap=256, view_scale_mode="per_coord", compute_fresh=False, compute_even=False, device=dev)
    B_50k_sp = Y_space.transform([Z_50k], apply_fresh=False)  # [50000, 256]

    out = {"dir1_scaling": [], "dir2_decoders": [], "dir3a_dual_model": [], "dir4_multi_protein": []}

    # =========================================================================
    # DIRECTION 1 & 2: Operator-Norm Conditioning (N=256..10,000) + Decoders
    # =========================================================================
    dir12_targets = [] if args.dir4_only else [
        ("21er", tr_21er, [256, 1000, 3000, 10000]),
        ("2p15", tr_2p15, [256, 1000, 3000, 10000]),
        ("4zzn", tr_4zzn, [256, 1000, 3000]),
    ]
    for tname, tr, ns in dir12_targets:
        ok = tr["ok_mask"].numpy()
        bidx = tr["bank_indices"]
        val_pos = [p for p in tr["val_500_union_pos"] if ok[p]]
        val_bidx = [bidx[p] for p in val_pos]
        rand_pos = [p for p in tr["rand_10k_union_pos"] if ok[p]]
        Z_val = Z_50k[val_bidx].to(dev)

        # Strict leak-free unpaired 50k bank (exclude val_500!)
        sm = strict_mask.clone()
        sm[val_bidx] = False
        B_bank_sp = B_50k_sp[sm]
        Z_bank_raw = Z_50k[sm].to(dev)

        print(f"\n==================== DIR 1 & 2: {tname.upper()} (val={len(val_pos)}) ====================", flush=True)
        for n_a in ns:
            pos = rand_pos[:n_a]
            tr_bidx = [bidx[p] for p in pos]
            Y_tr = Z_50k[tr_bidx].to(dev)
            B_tr_sp = B_50k_sp[tr_bidx]

            # (A) Legacy baseline: v2_wide_bridges CovMatch_BW_wsrc & CCA_Factor1
            tfm_old = fit_pocket_feature_transform(
                tr["z_pl"][pos], tr["s_pkt"][pos], tr["s_lig"][pos], tr["c_mean"][pos],
                dim_mode="full_raw", device=dev,
            )
            U_tr_old = tfm_old.transform_blocks(tr["z_pl"][pos], tr["s_pkt"][pos], tr["s_lig"][pos], tr["c_mean"][pos])
            U_va_old = tfm_old.transform_blocks(tr["z_pl"][val_pos], tr["s_pkt"][val_pos], tr["s_lig"][val_pos], tr["c_mean"][val_pos])
            svd_old = compute_anchor_svd(U_tr_old)
            for op_old in ("PlainRidge", "CovMatch_BW_wsrc", "CCA_Factor1"):
                br = fit_bridge(op_old, U_tr_old, Y_tr, svd=svd_old, mu_coati=mu_coati, Sigma_coati=Sigma_coati)
                w2 = _norm_w(br)
                d = eval_coati_diagnostics(br(U_va_old), Z_val, mu_coati, U_va_old)
                row = {"target": tname, "n": n_a, "method": f"OLD_{op_old}", "w_norm2": round(w2, 2), **d}
                out["dir1_scaling"].append(row)
                print(f"  [{tname} N={n_a:5d}] {row['method']:28s} | ||W||2={w2:6.2f} | FVE={d['val_fve']:+.3f} R@1={d['val_r1']:.3f} R@5={d['val_r5']:.3f} PR={d['val_pr']:4.1f} relN={d['rel_norm']:.2f} ldCos={d['ld_cos']:+.3f}", flush=True)

            # (B) New StitchV3: GenerativeSpace + KneeCCA + KneeRidgeBW (test fresh=True vs False!)
            v_tr = extract_trunk_views(tr, pos, include_c_mean=True)
            v_va = extract_trunk_views(tr, val_pos, include_c_mean=True)
            cap = min(2048, n_a - 1)
            X_sp = GenerativeSpace(v_tr, cap=cap, view_scale_mode="per_block", compute_fresh=True, compute_even=True, device=dev)
            A_tr_sp = X_sp.transform(v_tr, apply_fresh=False)
            A_va_fresh = X_sp.transform(v_va, apply_fresh=True)
            A_va_raw = X_sp.transform(v_va, apply_fresh=False)

            kcca = KneeCCA(X_sp, Y_space, A_tr_sp, B_tr_sp, y_exact_pop=True, allow_read_search=True, cv_metric="prob")
            kridge = KneeRidgeBW(X_sp, A_tr_sp, Y_tr, Sigma_coati, with_bw=True, allow_read_search=True)

            for tag, Aval in (("fresh", A_va_fresh), ("nofresh", A_va_raw)):
                for gmode in ("mean", "gain2", "bw"):
                    if tag == "nofresh" and gmode != "gain2":
                        continue
                    Zh = kcca.predict_coati(Aval, mode=gmode)
                    w2 = kcca.operator_spectral_norm(mode=gmode)
                    d = eval_coati_diagnostics(Zh, Z_val, mu_coati, U_va_old)
                    row = {
                        "target": tname, "n": n_a, "method": f"KneeCCA_{gmode}_{tag}",
                        "w_norm2": round(w2, 2), "set": [str(x) for x in kcca.best_set],
                        "read_x": kcca.read_x, "n_dirs": int(len(kcca.r)),
                        "top4_r": [round(float(x), 3) for x in kcca.r[:4]], **d,
                    }
                    out["dir1_scaling"].append(row)
                    print(f"  [{tname} N={n_a:5d}] {row['method']:28s} | ||W||2={w2:6.2f} | FVE={d['val_fve']:+.3f} R@1={d['val_r1']:.3f} R@5={d['val_r5']:.3f} PR={d['val_pr']:4.1f} relN={d['rel_norm']:.2f} ldCos={d['ld_cos']:+.3f} set={kcca.best_set[:2]} rx={kcca.read_x}", flush=True)

                for bw_flag, rtag in ((False, "plain"), (True, "BW")):
                    if tag == "nofresh" and not bw_flag:
                        continue
                    Zh = kridge.predict(Aval, use_bw=bw_flag)
                    w2 = kridge.operator_spectral_norm(use_bw=bw_flag)
                    d = eval_coati_diagnostics(Zh, Z_val, mu_coati, U_va_old)
                    row = {
                        "target": tname, "n": n_a, "method": f"KneeRidge_{rtag}_{tag}",
                        "w_norm2": round(w2, 2), "t": str(kridge.t_best), "c": kridge.c_best,
                        "read_x": kridge.read_x, **d,
                    }
                    out["dir1_scaling"].append(row)
                    print(f"  [{tname} N={n_a:5d}] {row['method']:28s} | ||W||2={w2:6.2f} | FVE={d['val_fve']:+.3f} R@1={d['val_r1']:.3f} R@5={d['val_r5']:.3f} PR={d['val_pr']:4.1f} relN={d['rel_norm']:.2f} ldCos={d['ld_cos']:+.3f} t={kridge.t_best} c={kridge.c_best} rx={kridge.read_x}", flush=True)

            # Direction 2 decoders at N=1000 and max N (3000/10000)
            if n_a in (1000, max(ns)):
                for dec_name, Zh in [
                    ("BankKalman_Top16_fresh", kcca.bank_kalman_coati(A_va_fresh, B_bank_sp, base_mode="top16", top_k=16)),
                    ("BankKalman_Match64_fresh", kcca.bank_kalman_coati(A_va_fresh, B_bank_sp, base_mode="match_top64")),
                    ("BankKalman_MatchAll_fresh", kcca.bank_kalman_coati(A_va_fresh, B_bank_sp, base_mode="match_all")),
                    ("BankKalman_Match64_nofresh", kcca.bank_kalman_coati(A_va_raw, B_bank_sp, base_mode="match_top64")),
                    ("KneeRidge_BankKalman16", kridge.bank_kalman(A_va_fresh, Z_bank_raw, top_k=16)),
                    ("MultiAnc_K16_a10", kcca.multi_anchor_disp_coati(A_va_fresh, A_tr_sp, Y_tr, base_gain="gain2", k_nn=16, rebuilding=False, alpha=1.0)),
                    ("MultiAnc_W32_a10", kcca.multi_anchor_disp_coati(A_va_fresh, A_tr_sp, Y_tr, base_gain="gain2", k_nn=32, rebuilding=True, alpha=1.0)),
                    ("MultiAnc_W32_a125", kcca.multi_anchor_disp_coati(A_va_fresh, A_tr_sp, Y_tr, base_gain="gain2", k_nn=32, rebuilding=True, alpha=1.25)),
                ]:
                    d = eval_coati_diagnostics(Zh, Z_val, mu_coati, U_va_old)
                    row = {"target": tname, "n": n_a, "decoder": dec_name, **d}
                    out["dir2_decoders"].append(row)
                    print(f"  [DEC {tname} N={n_a:5d}] {dec_name:26s} | FVE={d['val_fve']:+.3f} R@1={d['val_r1']:.3f} R@5={d['val_r5']:.3f} PR={d['val_pr']:4.1f} relN={d['rel_norm']:.2f} ldCos={d['ld_cos']:+.3f}", flush=True)

            del U_tr_old, U_va_old, svd_old, X_sp, A_tr_sp, A_va_fresh, A_va_raw, kcca, kridge
            torch.cuda.empty_cache()

    # =========================================================================
    # DIRECTION 3a: Zero-Extraction Dual-Model Side-by-Side Fusion on 21ER!
    # =========================================================================
    if not args.dir4_only:
        print("\n==================== DIR 3a: DUAL-MODEL SIDE-BY-SIDE (Boltz-2 + Protenix Base on 21ER) ====================", flush=True)
    ok_bz = tr_21er["ok_mask"].numpy()
    ok_px = tr_21px["ok_mask"].numpy()
    bidx_bz = tr_21er["bank_indices"]
    bidx_px = tr_21px["bank_indices"]
    # Align strictly by SMILES across tr_21er and tr_21px!
    smi2pos_bz = {s: i for i, s in enumerate(tr_21er["smiles"]) if ok_bz[i]}
    val_pairs = [(smi2pos_bz[tr_21px["smiles"][p]], p) for p in tr_21px["val_500_union_pos"] if ok_px[p] and tr_21px["smiles"][p] in smi2pos_bz]
    tr_pairs = [(smi2pos_bz[tr_21px["smiles"][p]], p) for p in tr_21px["rand_10k_union_pos"] if ok_px[p] and tr_21px["smiles"][p] in smi2pos_bz]
    val_bz = [a for a, _ in val_pairs]
    val_px = [b for _, b in val_pairs]
    val_bidx = [bidx_px[b] for b in val_px]
    Z_val_dual = Z_50k[val_bidx].to(dev)
    sm_dual = strict_mask.clone()
    sm_dual[val_bidx] = False
    B_bank_dual = B_50k_sp[sm_dual]

    # Reference U_val for consistent neighbor pairs in ldCos
    v_va_bz_all = extract_trunk_views(tr_21er, val_bz, include_c_mean=True)
    U_va_ref = torch.cat([v / max(float((v - v.mean(0)).pow(2).sum(1).mean().sqrt()), 1e-6) for v in v_va_bz_all], dim=1)

    for n_a in ([] if args.dir4_only else (256, 1000, min(2500, len(tr_pairs)))):
        pbz = [a for a, _ in tr_pairs[:n_a]]
        ppx = [b for _, b in tr_pairs[:n_a]]
        tr_bidx = [bidx_px[b] for b in ppx]
        Y_tr = Z_50k[tr_bidx].to(dev)
        B_tr_sp = B_50k_sp[tr_bidx]

        v_tr_bz = extract_trunk_views(tr_21er, pbz, include_c_mean=True)
        v_va_bz = extract_trunk_views(tr_21er, val_bz, include_c_mean=True)
        v_tr_px = extract_trunk_views(tr_21px, ppx, include_c_mean=True)
        v_va_px = extract_trunk_views(tr_21px, val_px, include_c_mean=True)

        for vtag, vtr, vva in [
            ("Boltz2_Only", v_tr_bz, v_va_bz),
            ("Protenix_Only", v_tr_px, v_va_px),
            ("Dual_Boltz2+Protenix", v_tr_bz + v_tr_px, v_va_bz + v_va_px),
        ]:
            X_sp = GenerativeSpace(vtr, cap=min(2048, n_a - 1), view_scale_mode="per_block", compute_fresh=True, compute_even=True, device=dev)
            Atr = X_sp.transform(vtr, apply_fresh=False)
            Ava = X_sp.transform(vva, apply_fresh=True)
            kcca = KneeCCA(X_sp, Y_space, Atr, B_tr_sp, y_exact_pop=True, allow_read_search=True)
            for mtag, Zh in [
                ("KneeCCA_gain2", kcca.predict_coati(Ava, mode="gain2")),
                ("BankKalman_Match64", kcca.bank_kalman_coati(Ava, B_bank_dual, base_mode="match_top64")),
            ]:
                d = eval_coati_diagnostics(Zh, Z_val_dual, mu_coati, U_va_ref)
                row = {"n": n_a, "views": vtag, "decoder": mtag, "w_norm2": round(kcca.operator_spectral_norm("gain2"), 2), **d}
                out["dir3a_dual_model"].append(row)
                print(f"  [DUAL N={n_a:4d}] {vtag:21s} {mtag:18s} | FVE={d['val_fve']:+.3f} R@1={d['val_r1']:.3f} R@5={d['val_r5']:.3f} PR={d['val_pr']:4.1f} ldCos={d['ld_cos']:+.3f}", flush=True)
            del X_sp, Atr, Ava, kcca
            torch.cuda.empty_cache()

    # =========================================================================
    # DIRECTION 4: 2-Protein Prior at N=64, 256, 1000 (Added_K vs TrRes vs hour11 Seen!)
    # =========================================================================
    print("\n==================== DIR 4: 2-PROTEIN PRIOR (N=64, 256, 1000 on 21ER & 4ZZN) ====================", flush=True)
    for tgt_name, tr_tgt, helpers in [
        ("21er", tr_21er, [("2p15", tr_2p15, 8000), ("4zzn", tr_4zzn, 2500)]),
        ("4zzn", tr_4zzn, [("2p15", tr_2p15, 8000), ("21er", tr_21er, 8000)]),
    ]:
        ok_t = tr_tgt["ok_mask"].numpy()
        bidx_t = tr_tgt["bank_indices"]
        val_pos = [p for p in tr_tgt["val_500_union_pos"] if ok_t[p]]
        val_bidx = [bidx_t[p] for p in val_pos]
        val_smis = {tr_tgt["smiles"][p] for p in val_pos}
        rand_t = [p for p in tr_tgt["rand_10k_union_pos"] if ok_t[p]]
        Z_val = Z_50k[val_bidx].to(dev)
        sm_t = strict_mask.clone()
        sm_t[val_bidx] = False
        B_bank_t = B_50k_sp[sm_t]

        # Build helper full-pocket KneeCCAs for hour11.py SeenByOtherProteins (strictly excluding val_500 and tgt[:1000]!)
        tgt_1k_smis = {tr_tgt["smiles"][p] for p in rand_t[:1000]}
        excl_smis = val_smis | tgt_1k_smis

        slig_prior_chunks, b_prior_chunks, y_prior_chunks = [], [], []
        helper_full_ccas = []
        for hname, trh, h_max in helpers:
            ok_h = trh["ok_mask"].numpy()
            hpos = [p for p in trh["rand_10k_union_pos"] if ok_h[p] and trh["smiles"][p] not in excl_smis][:h_max]
            hbidx = [trh["bank_indices"][p] for p in hpos]
            # Per-protein standardized s_lig (768-d) for pooled cross-pocket prior!
            sl = trh["s_lig"][hpos].float()
            sl = (sl - sl.mean(0, keepdim=True)) / max(float((sl - sl.mean(0)).pow(2).sum(1).mean().sqrt()), 1e-6)
            slig_prior_chunks.append(sl)
            b_prior_chunks.append(B_50k_sp[hbidx])
            y_prior_chunks.append(Z_50k[hbidx].to(dev))

            # Full-pocket helper KneeCCA (for hour11.py SeenByOtherProteins COATI coordinates!)
            vh = extract_trunk_views(trh, hpos[:2500], include_c_mean=True)
            Xh_sp = GenerativeSpace(vh, cap=min(1536, len(hpos[:2500]) - 1), view_scale_mode="per_block", compute_fresh=False, compute_even=False, device=dev)
            Ah = Xh_sp.transform(vh, apply_fresh=False)
            Bh = B_50k_sp[hbidx[:2500]]
            helper_full_ccas.append(KneeCCA(Xh_sp, Y_space, Ah, Bh, y_exact_pop=True, allow_read_search=False))
            del Xh_sp, Ah

        Sl_prior = torch.cat(slig_prior_chunks, dim=0).to(dev)
        B_prior_sp = torch.cat(b_prior_chunks, dim=0).to(dev)
        Y_prior = torch.cat(y_prior_chunks, dim=0).to(dev)

        # Shared s_lig Space (built from the ~10.5k-16k helper standardized s_lig -> zero small-N instability!)
        Slig_space = GenerativeSpace([Sl_prior], cap=768, view_scale_mode="per_coord", compute_fresh=False, compute_even=False, device=dev)
        A_sl_prior = Slig_space.transform([Sl_prior], apply_fresh=False)
        prior_slig_cca = KneeCCA(Slig_space, Y_space, A_sl_prior, B_prior_sp, y_exact_pop=True, allow_read_search=False)
        # Also fit linear s_lig prior for Residual Transfer (TrRes_2Prot_BW)
        W_sl_prior = prior_slig_cca.linear_map_in_space("mean")  # [kx_sl, 256]

        # hour11.py SeenByOtherProteins: target COATI space augmented by helper pocket views!
        ky_y = Y_space.axes.shape[1]
        W_imp = torch.zeros((ky_y, ky_y), dtype=torch.float64, device=dev)
        for hcca in helper_full_ccas:
            Qh = hcca.Q.double()
            rh = hcca.r.double()
            W_imp += (Qh * (rh * rh)[None, :]) @ Qh.T
        W_imp = W_imp / float(len(helper_full_ccas))
        e_imp, V_imp = torch.linalg.eigh(0.5 * (W_imp + W_imp.T))
        e_imp = e_imp.clamp_min(0.0)
        # Hour11 target-side emphasis matrix: boosts COATI axes that other proteins see, dampens unseen noise!
        M_seen = (V_imp * (e_imp + 0.10 * e_imp.mean()).sqrt()[None, :]) @ V_imp.T
        M_seen_inv = (V_imp * (e_imp + 0.10 * e_imp.mean()).rsqrt()[None, :]) @ V_imp.T

        U_va_ref_t = extract_trunk_views(tr_tgt, val_pos, include_c_mean=True)[2].to(dev)
        for n_t in (64, 256, 1000):
            pos_t = rand_t[:n_t]
            tbidx = [bidx_t[p] for p in pos_t]
            Y_t = Z_50k[tbidx].to(dev)
            B_t_sp = B_50k_sp[tbidx]

            # (1) Target-Only Full-Pocket KneeCCA
            v_tr = extract_trunk_views(tr_tgt, pos_t, include_c_mean=True)
            v_va = extract_trunk_views(tr_tgt, val_pos, include_c_mean=True)
            X_full = GenerativeSpace(v_tr, cap=min(1024, n_t - 1), view_scale_mode="per_block", compute_fresh=True, compute_even=False, device=dev)
            Af_tr = X_full.transform(v_tr, apply_fresh=False)
            Af_va = X_full.transform(v_va, apply_fresh=True)
            kcca_tgt_full = KneeCCA(X_full, Y_space, Af_tr, B_t_sp, y_exact_pop=True, allow_read_search=False)

            # (2) METHOD.md §3 Matrix-Addition Fusion on shared s_lig (K_tgt + b * K_prior)!
            sl_tr = tr_tgt["s_lig"][pos_t].float().to(dev)
            sl_va = tr_tgt["s_lig"][val_pos].float().to(dev)
            mu_sl = sl_tr.mean(0, keepdim=True)
            sc_sl = max(float((sl_tr - mu_sl).pow(2).sum(1).mean().sqrt().item()), 1e-6)
            sl_tr_n = (sl_tr - mu_sl) / sc_sl
            sl_va_n = (sl_va - mu_sl) / sc_sl
            A_sl_tr = Slig_space.transform([sl_tr_n], apply_fresh=False)
            A_sl_va = Slig_space.transform([sl_va_n], apply_fresh=False)
            tgt_slig_cca = KneeCCA(Slig_space, Y_space, A_sl_tr, B_t_sp, y_exact_pop=True, allow_read_search=False)
            added = AddedPriorFusion(tgt_slig_cca, prior_slig_cca)

            # (3) Added_K + Full-Pocket Residual (best of BOTH: exact Added_K prior on s_lig + target full-pocket residual!)
            P_tr_y = added.predict_y_space(A_sl_tr, mode="mean")
            P_va_y = added.predict_y_space(A_sl_va, mode="mean")
            # Fit clean KneeRidge residual on full target pocket Af_tr -> (B_t_sp - P_tr_y)
            kr_res = KneeRidgeBW(X_full, Af_tr, (B_t_sp - P_tr_y), torch.eye(ky_y, device=dev), with_bw=False, allow_read_search=False)
            Y_added_res_sp = P_va_y + kr_res.predict(Af_va, use_bw=False)
            Z_added_res = Y_space.unmap_single_view(Y_added_res_sp)
            # Also apply OOF-style BankKalman anchored on the Added_K + Residual prediction!

            # (4) 2-Protein Residual Transfer (TrRes_2Prot_BW — direct generalization of Wave 2 winner!)
            P0_tr = Y_space.unmap_single_view(prior_slig_cca.predict_y_space(A_sl_tr, mode="mean"))
            P0_va = Y_space.unmap_single_view(prior_slig_cca.predict_y_space(A_sl_va, mode="mean"))
            svd_f = compute_anchor_svd(Af_tr)
            Yc_t = Y_t.double() - Y_t.double().mean(0, keepdim=True)
            Pc_tr = P0_tr.double() - P0_tr.double().mean(0, keepdim=True)
            Pc_va = P0_va.double() - P0_tr.double().mean(0, keepdim=True)
            best_wp = None
            for wp in (0.25, 0.5, 0.75, 0.9, 1.0):
                sol = _solve_wsrc_loo_given_gamma(svd_f, Yc_t - wp * Pc_tr, gamma=1.0)
                mse = float(((Yc_t - (wp * Pc_tr + sol["loo_pred_c"])) ** 2).sum().item())
                if best_wp is None or mse < best_wp["mse"]:
                    best_wp = {"mse": mse, "wp": wp, "sol": sol}
            wp, sol = best_wp["wp"], best_wp["sol"]
            Y_oof = wp * Pc_tr + sol["loo_pred_c"]
            C_oof = ((Y_oof - Y_oof.mean(0)).T @ (Y_oof - Y_oof.mean(0))) / float(max(n_t - 1, 1))
            T_bw = _bw_transport_matrix(C_oof, Sigma_coati.to(dev, torch.float64), reg_src=min(0.35, 256.0 / (256.0 + n_t)), reg_tgt=1e-4)
            cm_b = 0.65 if n_t <= 64 else 0.85
            T_eff = (1.0 - cm_b) * torch.eye(256, dtype=torch.float64, device=dev) + cm_b * T_bw
            Z_trres = Y_t.double().mean(0, keepdim=True) + (wp * Pc_va + (Af_va.double() - svd_f.mu_x) @ sol["W_lin"]) @ T_eff

            # (5) hour11.py SeenByOtherProteins Full-Pocket KneeCCA:
            # Exact hour11.py mechanism: scale COATI axes by helper-resolved strength sqrt(e_imp) AND allow Y-side
            # knee/ridge (y_exact_pop=False) so small-N fits prioritize COATI directions that other pockets actually see!
            B_t_seen = (B_t_sp.double() @ M_seen).float()
            Y_seen_sp = GenerativeSpace([B_50k_sp.double() @ M_seen], cap=ky_y, least=1e-9, view_scale_mode="per_coord", compute_fresh=False, compute_even=False, device=dev)
            kcca_seen = KneeCCA(X_full, Y_seen_sp, Af_tr, Y_seen_sp.transform([B_t_seen], apply_fresh=False), y_exact_pop=False, allow_read_search=False)
            B_hat_seen = Y_seen_sp.unmap_single_view(kcca_seen.predict_y_space(Af_va, mode="gain2"))
            Z_seen_full = Y_space.unmap_single_view((B_hat_seen.double() @ M_seen_inv).float())

            for mname, Zh, extra in [
                ("TargetOnly_Full_KneeCCA", kcca_tgt_full.predict_coati(Af_va, mode="gain2"), {}),
                ("TargetOnly_Full_BankKalman", kcca_tgt_full.bank_kalman_coati(Af_va, B_bank_t, base_mode="match_top64"), {}),
                ("AddedK_2Prot_slig_Gain2", added.predict_coati(A_sl_va, mode="gain2"), {"b": added.b}),
                ("AddedK_2Prot_slig_BankKalman", added.bank_kalman_coati(A_sl_va, B_bank_t, base_mode="match_top64"), {"b": added.b}),
                ("AddedK_2Prot_PlusFullRes", Z_added_res, {"b": added.b}),
                ("TrRes_2Prot_slig_BW", Z_trres.float(), {"wp": wp}),
                ("Hour11_SeenBy2Prot_Full", Z_seen_full, {}),
            ]:
                d = eval_coati_diagnostics(Zh, Z_val, mu_coati, U_va_ref_t)
                row = {"target": tgt_name, "n_tgt": n_t, "method": mname, **extra, **d}
                out["dir4_multi_protein"].append(row)
                print(f"  [4-PRIOR {tgt_name} N={n_t:4d}] {mname:29s} | FVE={d['val_fve']:+.3f} R@1={d['val_r1']:.3f} R@5={d['val_r5']:.3f} PR={d['val_pr']:4.1f} ldCos={d['ld_cos']:+.3f} {extra}", flush=True)

            del X_full, Af_tr, Af_va, kcca_tgt_full, tgt_slig_cca, added, kr_res, kcca_seen, Y_seen_sp
            torch.cuda.empty_cache()

        del helper_full_ccas, Slig_space, prior_slig_cca
        torch.cuda.empty_cache()

    out["elapsed_s"] = round(time.time() - t0, 1)
    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(out, indent=2) + "\n")
    print(f"\nSAVED {out_p} in {out['elapsed_s']:.1f}s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wide-trunks-dir", required=True)
    ap.add_argument("--bank-pt", required=True)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--dir4-only", action="store_true")
    args = ap.parse_args()
    run_all(args)


if __name__ == "__main__":
    main()

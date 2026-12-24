#!/usr/bin/env python3
"""Iteration 27 Offline Diagnostic: Claude Point 31/32 StackedKneeCCA (Log-Odds Stacking + Precision-Summed Kalman)
vs Glued KneeCCA across:
  1. Single-oracle 5 MSA proteins (21ER, 2P15, 4ZZN, 36EN, 9THT):
       - Glued_ML3          : [L21, L42, L63] glued in one GenerativeSpace (current baseline)
       - Stacked_Layers     : separate KneeCCA for (L21 | L42 | L63)
       - Stacked_Blocks     : separate KneeCCA for (ML3_s_lig | ML3_s_pkt | ML3_z_pl)
       - Stacked_LigVsCtx   : separate KneeCCA for (ML3_s_lig | ML3_z_pl_s_pkt)
  2. Dual-oracle 21ER (Boltz-2 MSA ML3 + Protenix Base MSA):
       - BZ_MSA_ML3_Alone
       - PX_Base_MSA_Alone
       - Dual_Glued         : [BZ_ML3 + PX] glued in one GenerativeSpace
       - Dual_Stacked       : separate KneeCCA for (BZ_ML3 | PX)
       - Dual_Stacked_Blk   : separate KneeCCA for (BZ_s_lig | BZ_z_pl_s_pkt | PX_s_lig | PX_z_pl_s_pkt)

NOTE: Diagnostic only (logs OOF prob, stacking weights w_m, bank_oof_fve, held-out val_500 FVE/R@1/PR/ld_cos).
All keep/drop decisions are made strictly on downstream Triple-Oracle 3D folding!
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

from v2_iter11_wide_anchor_active import select_anchor_positions
from v2_iter17_v3_active import extract_ml3_views
from v2_stitch_v3 import (
    GenerativeSpace,
    KneeCCA,
    StackedKneeCCA,
    eval_coati_diagnostics,
    extract_trunk_views,
)


def _ml3_layer_groups(trunks: dict, pos: list[int], layers: list[int]) -> tuple[list[str], list[list[torch.Tensor]]]:
    names, groups = [], []
    for li in layers:
        ld = trunks["layers"][li]
        names.append(f"L{li}")
        groups.append([ld["z_pl"][pos].float(), ld["s_pkt"][pos].float(), ld["s_lig"][pos].float()])
    return names, groups


def _ml3_block_groups(trunks: dict, pos: list[int], layers: list[int], merge_ctx: bool = False) -> tuple[list[str], list[list[torch.Tensor]]]:
    z_pl = [trunks["layers"][li]["z_pl"][pos].float() for li in layers]
    s_pkt = [trunks["layers"][li]["s_pkt"][pos].float() for li in layers]
    s_lig = [trunks["layers"][li]["s_lig"][pos].float() for li in layers]
    if merge_ctx:
        return ["s_lig", "z_pl+s_pkt"], [s_lig, z_pl + s_pkt]
    return ["s_lig", "s_pkt", "z_pl"], [s_lig, s_pkt, z_pl]


def _eval_single(name: str, v_tr, v_va, Y_sp, B_tr, B_bank, Z_val, mu_coati, U_val_ref, dev, cap: int) -> dict:
    t0 = time.time()
    xs = GenerativeSpace(v_tr, cap=cap, view_scale_mode="per_block", compute_fresh=True, compute_even=True, device=dev)
    A_tr = xs.transform(v_tr, apply_fresh=False)
    A_va = xs.transform(v_va, apply_fresh=True)
    cca = KneeCCA(xs, Y_sp, A_tr, B_tr, y_exact_pop=True, allow_read_search=True)
    bk = cca.fit_bank_softmax_temp(B_bank)
    Z_lin = cca.predict_coati(A_va, mode="mean")
    Z_bk = cca.bank_kalman_coati(A_va, B_bank, base_mode="fullsoft", kalman_alpha=0.3, kalman_mode="bayes")
    d_lin = eval_coati_diagnostics(Z_lin, Z_val, mu_coati, U_val_ref)
    d_bk = eval_coati_diagnostics(Z_bk, Z_val, mu_coati, U_val_ref)
    return {
        "name": name,
        "sec": round(time.time() - t0, 1),
        "oof_prob": round(cca.oof_prob, 4),
        "n_dirs": int(len(cca.r)),
        "w_norm2": round(cca.operator_spectral_norm("mean"), 2),
        **bk,
        "lin": d_lin,
        "bk_h03": d_bk,
    }


def _eval_stacked(name: str, g_names, g_tr, g_va, Y_sp, B_tr, B_bank, Z_val, mu_coati, U_val_ref, dev, cap_per: int) -> dict:
    t0 = time.time()
    xss, As_tr, As_va = [], [], []
    for vt, vv in zip(g_tr, g_va):
        c_m = min(cap_per, len(vt[0]) - 1, sum(int(x.shape[1]) for x in vt))
        xs = GenerativeSpace(vt, cap=c_m, view_scale_mode="per_block", compute_fresh=True, compute_even=True, device=dev)
        xss.append(xs)
        As_tr.append(xs.transform(vt, apply_fresh=False))
        As_va.append(xs.transform(vv, apply_fresh=True))
    st = StackedKneeCCA(g_names, xss, Y_sp, As_tr, B_tr, allow_read_search=True, B_strangers_sp=B_bank)
    bk = st.fit_bank_softmax_temp(B_bank)
    Z_lin = st.predict_coati(As_va, mode="mean")
    Z_bk = st.bank_kalman_coati(As_va, B_bank, base_mode="fullsoft", kalman_alpha=0.3, kalman_mode="bayes")
    d_lin = eval_coati_diagnostics(Z_lin, Z_val, mu_coati, U_val_ref)
    d_bk = eval_coati_diagnostics(Z_bk, Z_val, mu_coati, U_val_ref)
    return {
        "name": name,
        "sec": round(time.time() - t0, 1),
        "oof_prob": round(st.oof_prob, 4),
        "oof_mse": round(st.oof_mse, 4),
        "weights": {k: round(float(w), 3) for k, w in zip(st.group_names, st.weights)},
        "kalman_alphas": {k: round(float(a), 3) for k, a in zip(st.group_names, st.kalman_alphas)},
        "alone_probs": st.alone_probs,
        **bk,
        "lin": d_lin,
        "bk_h03": d_bk,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bank-pt", required=True)
    ap.add_argument("--trunks-dir", required=True)
    ap.add_argument("--targets", nargs="+", default=["21er", "2p15", "4zzn", "36en", "9tht"])
    ap.add_argument("--n-list", nargs="+", type=int, default=[256, 1000])
    ap.add_argument("--px-21er-pt", default="")
    ap.add_argument("--out-json", required=True)
    args = ap.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[I27 STACK DIAG] dev={dev} targets={args.targets} n_list={args.n_list}", flush=True)
    bank = torch.load(args.bank_pt, map_location="cpu", weights_only=False)
    Z_50k = bank["Z_50k"].float()
    strict_mask = bank["strict_clean"].bool()
    mu_coati = bank["mu_coati"].float()
    Y_sp = GenerativeSpace([Z_50k], cap=256, view_scale_mode="per_coord", compute_fresh=False, compute_even=False, device=dev)
    B_50k = Y_sp.transform([Z_50k], apply_fresh=False)
    B_bank = Y_sp.transform([Z_50k[strict_mask]], apply_fresh=False)

    td = Path(args.trunks_dir)
    layers = [21, 42, 63]
    out = {"single_oracle": {}, "dual_oracle_21er": {}}

    for tgt in args.targets:
        fname = f"wide_trunks_{tgt}_{'blind' if tgt == '21er' else 'pocket'}_ml3_msa.pt"
        tp = td / fname
        if not tp.exists():
            print(f"  [SKIP] {tgt}: missing {tp}", flush=True)
            continue
        tr = torch.load(tp, map_location="cpu", weights_only=False)
        ok = tr["ok_mask"].numpy()
        val_pos = [p for p in tr["val_500_union_pos"] if ok[p]]
        val_bidx = [tr["bank_indices"][p] for p in val_pos]
        Z_val = Z_50k[val_bidx].to(dev)
        v_va_full = extract_ml3_views(tr, val_pos, layers)
        U_val_ref = torch.cat([v / max(float(v.pow(2).sum(1).mean().sqrt()), 1e-6) for v in v_va_full], dim=1)

        out["single_oracle"][tgt] = {}
        for n_a in args.n_list:
            pos = select_anchor_positions(tr, "rand", n_a)
            tr_bidx = [tr["bank_indices"][p] for p in pos]
            B_tr = B_50k[tr_bidx].to(dev)
            cap = min(2048, n_a - 1)
            rows = []

            v_tr_full = extract_ml3_views(tr, pos, layers)
            rows.append(_eval_single("Glued_ML3", v_tr_full, v_va_full, Y_sp, B_tr, B_bank, Z_val, mu_coati, U_val_ref, dev, cap))

            ln_n, l_tr = _ml3_layer_groups(tr, pos, layers)
            _, l_va = _ml3_layer_groups(tr, val_pos, layers)
            rows.append(_eval_stacked("Stacked_Layers", ln_n, l_tr, l_va, Y_sp, B_tr, B_bank, Z_val, mu_coati, U_val_ref, dev, cap))

            bn_n, b_tr = _ml3_block_groups(tr, pos, layers, merge_ctx=False)
            _, b_va = _ml3_block_groups(tr, val_pos, layers, merge_ctx=False)
            rows.append(_eval_stacked("Stacked_Blocks", bn_n, b_tr, b_va, Y_sp, B_tr, B_bank, Z_val, mu_coati, U_val_ref, dev, cap))

            cn_n, c_tr = _ml3_block_groups(tr, pos, layers, merge_ctx=True)
            _, c_va = _ml3_block_groups(tr, val_pos, layers, merge_ctx=True)
            rows.append(_eval_stacked("Stacked_LigVsCtx", cn_n, c_tr, c_va, Y_sp, B_tr, B_bank, Z_val, mu_coati, U_val_ref, dev, cap))

            out["single_oracle"][tgt][str(n_a)] = rows
            print(f"\n=== {tgt.upper()} N={n_a} ===", flush=True)
            for r in rows:
                w_str = f" w={r['weights']}" if "weights" in r else ""
                print(
                    f"  {r['name']:18s} | oofP={r['oof_prob']:.4f} bkFVE={r['bank_oof_fve']:.4f} keff={r['bank_keff']:5.1f} | "
                    f"val_bk(FVE={r['bk_h03']['val_fve']:.4f} R1={r['bk_h03']['val_r1']:.3f} PR={r['bk_h03']['val_pr']:4.1f} ldC={r['bk_h03']['ld_cos']:.3f}) | "
                    f"val_lin(FVE={r['lin']['val_fve']:.4f} R1={r['lin']['val_r1']:.3f}){w_str}",
                    flush=True,
                )

    # Dual-Oracle 21ER (Boltz-2 MSA ML3 + Protenix Base MSA)
    px_p = Path(args.px_21er_pt) if args.px_21er_pt else (td / "wide_trunks_21er_protenix_base.pt")
    bz_p = td / "wide_trunks_21er_blind_ml3_msa.pt"
    if px_p.exists() and bz_p.exists():
        tr_bz = torch.load(bz_p, map_location="cpu", weights_only=False)
        tr_px = torch.load(px_p, map_location="cpu", weights_only=False)
        ok_bz = tr_bz["ok_mask"].numpy()
        ok_px = tr_px["ok_mask"].numpy()
        smi2bz = {s: i for i, s in enumerate(tr_bz["smiles"]) if ok_bz[i]}
        tr_pairs = [(smi2bz[tr_px["smiles"][p]], p) for p in tr_px["rand_10k_union_pos"] if ok_px[p] and tr_px["smiles"][p] in smi2bz]
        va_pairs = [(smi2bz[tr_px["smiles"][p]], p) for p in tr_px["val_500_union_pos"] if ok_px[p] and tr_px["smiles"][p] in smi2bz]
        pbz_v = [a for a, _ in va_pairs]
        ppx_v = [b for _, b in va_pairs]
        Z_val = Z_50k[[tr_px["bank_indices"][b] for b in ppx_v]].to(dev)
        vbz_v = extract_ml3_views(tr_bz, pbz_v, layers)
        vpx_v = extract_trunk_views(tr_px, ppx_v, include_c_mean=True)
        U_val_ref = torch.cat([v / max(float(v.pow(2).sum(1).mean().sqrt()), 1e-6) for v in (vbz_v + vpx_v)], dim=1)

        for n_a in args.n_list:
            if len(tr_pairs) < n_a:
                continue
            pbz = [a for a, _ in tr_pairs[:n_a]]
            ppx = [b for _, b in tr_pairs[:n_a]]
            B_tr = B_50k[[tr_px["bank_indices"][b] for b in ppx]].to(dev)
            cap = min(2048, n_a - 1)
            vbz_t = extract_ml3_views(tr_bz, pbz, layers)
            vpx_t = extract_trunk_views(tr_px, ppx, include_c_mean=True)
            rows = []
            rows.append(_eval_single("BZ_MSA_ML3_Alone", vbz_t, vbz_v, Y_sp, B_tr, B_bank, Z_val, mu_coati, U_val_ref, dev, cap))
            rows.append(_eval_single("PX_Base_MSA_Alone", vpx_t, vpx_v, Y_sp, B_tr, B_bank, Z_val, mu_coati, U_val_ref, dev, cap))
            rows.append(_eval_single("Dual_Glued", vbz_t + vpx_t, vbz_v + vpx_v, Y_sp, B_tr, B_bank, Z_val, mu_coati, U_val_ref, dev, cap))
            rows.append(_eval_stacked("Dual_Stacked", ["BZ_ML3", "PX_Base"], [vbz_t, vpx_t], [vbz_v, vpx_v], Y_sp, B_tr, B_bank, Z_val, mu_coati, U_val_ref, dev, cap))
            _, bz_b_t = _ml3_block_groups(tr_bz, pbz, layers, merge_ctx=True)
            _, bz_b_v = _ml3_block_groups(tr_bz, pbz_v, layers, merge_ctx=True)
            px_b_t = [[tr_px["s_lig"][ppx].float()], [tr_px["z_pl"][ppx].float(), tr_px["s_pkt"][ppx].float()]]
            px_b_v = [[tr_px["s_lig"][ppx_v].float()], [tr_px["z_pl"][ppx_v].float(), tr_px["s_pkt"][ppx_v].float()]]
            rows.append(_eval_stacked(
                "Dual_Stacked_Blk",
                ["BZ_slig", "BZ_ctx", "PX_slig", "PX_ctx"],
                bz_b_t + px_b_t, bz_b_v + px_b_v,
                Y_sp, B_tr, B_bank, Z_val, mu_coati, U_val_ref, dev, cap,
            ))
            out["dual_oracle_21er"][str(n_a)] = rows
            print(f"\n=== DUAL ORACLE 21ER (BZ_MSA_ML3 + PX_Base_MSA) N={n_a} (val={len(va_pairs)}) ===", flush=True)
            for r in rows:
                w_str = f" w={r['weights']}" if "weights" in r else ""
                print(
                    f"  {r['name']:18s} | oofP={r['oof_prob']:.4f} bkFVE={r['bank_oof_fve']:.4f} keff={r['bank_keff']:5.1f} | "
                    f"val_bk(FVE={r['bk_h03']['val_fve']:.4f} R1={r['bk_h03']['val_r1']:.3f} PR={r['bk_h03']['val_pr']:4.1f} ldC={r['bk_h03']['ld_cos']:.3f}) | "
                    f"val_lin(FVE={r['lin']['val_fve']:.4f} R1={r['lin']['val_r1']:.3f}){w_str}",
                    flush=True,
                )

    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps(out, indent=2))
    print(f"\nSAVED {args.out_json}", flush=True)


if __name__ == "__main__":
    main()

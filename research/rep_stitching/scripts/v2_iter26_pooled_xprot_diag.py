#!/usr/bin/env python3
"""Iter 26: 5-Protein MSA-ML3 Cross-Pocket Transfer Benchmark (Single-Target vs AddedPriorFusion vs PooledCovPrior).

Tests Claude LOG.md Point 12 ("Earlier pairs are samples, so they belong inside the fit") head-to-head against
METHOD.md §3 matrix addition (AddedPriorFusion) and single-target KneeCCA across ALL 5 MSA-ML3 targets
(21er, 2p15, 4zzn, 36en, 9tht) using leave-one-protein-out 4-helper pools at N in {64, 256, 1000}.

Logs full diagnostics (OOF partner prob, held-out val_500 FVE, R@1, R@5, ld_cos, PR, rel_norm, chosen w_old/b)
without dropping on upstream proxies — used to select exact matched arms for Triple-Oracle 3D active validation!
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from v2_iter11_wide_anchor_active import select_anchor_positions
from v2_iter17_v3_active import extract_ml3_views
from v2_stitch_v3 import (
    AddedPriorFusion,
    GenerativeSpace,
    KneeCCA,
    eval_coati_diagnostics,
)


def _ml3_slig_views(tr: dict, pos: list[int], layers: list[int], dev: torch.device, stats=None):
    vs, out_stats = [], []
    for j, li in enumerate(layers):
        sl = tr["layers"][li]["s_lig"][pos].float().to(dev)
        if stats is None:
            mu = sl.mean(0, keepdim=True)
            sc = max(float((sl - mu).pow(2).sum(1).mean().sqrt().item()), 1e-6)
        else:
            mu, sc = stats[j]
        vs.append((sl - mu) / sc)
        out_stats.append((mu, sc))
    return vs, out_stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bank-pt", required=True)
    ap.add_argument("--targets", nargs="+", required=True, help="List of name:path_to_ml3_msa.pt")
    ap.add_argument("--n-list", nargs="+", type=int, default=[64, 256, 1000])
    ap.add_argument("--layers", nargs="+", type=int, default=[21, 42, 63])
    ap.add_argument("--max-helper", type=int, default=1000)
    ap.add_argument("--output-json", required=True)
    args = ap.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    bank = torch.load(Path(args.bank_pt), map_location="cpu", weights_only=False)
    Z_50k = bank["Z_50k"].float()
    strict_mask = bank["strict_clean"].bool()
    Z_bank_raw = Z_50k[strict_mask]
    mu_coati = bank["mu_coati"].double()

    Y_space = GenerativeSpace([Z_50k], cap=256, view_scale_mode="per_coord", compute_fresh=False, compute_even=False, device=dev)
    B_50k_sp = Y_space.transform([Z_50k], apply_fresh=False)
    B_bank_sp = Y_space.transform([Z_bank_raw], apply_fresh=False)

    loaded = {}
    for spec in args.targets:
        name, path = spec.split(":", 1)
        loaded[name] = torch.load(Path(path), map_location="cpu", weights_only=False)

    rows = []
    for tgt_name, tr_t in loaded.items():
        ok_t = tr_t["ok_mask"].numpy()
        val_pos = [p for p in tr_t["val_500_union_pos"] if ok_t[p]]
        val_bidx = [tr_t["bank_indices"][p] for p in val_pos]
        Z_val = Z_50k[val_bidx].to(dev)
        val_smis = {tr_t["smiles"][p] for p in val_pos}

        helpers = [(hn, htr) for hn, htr in loaded.items() if hn != tgt_name]
        print(f"\n=== TARGET={tgt_name.upper()} (val={len(val_pos)}, helpers={[h[0] for h in helpers]}) ===", flush=True)

        for n_a in args.n_list:
            t0 = time.time()
            pos = select_anchor_positions(tr_t, "rand", n_a)
            tr_bidx = [tr_t["bank_indices"][p] for p in pos]
            B_tr_sp = B_50k_sp[tr_bidx].to(dev)
            excl = val_smis | {tr_t["smiles"][p] for p in pos}

            # 1. Single-Target Full-Pocket ML3 KneeCCA
            v_tr = extract_ml3_views(tr_t, pos, args.layers)
            v_va = extract_ml3_views(tr_t, val_pos, args.layers)
            X_full = GenerativeSpace(v_tr, cap=min(2048, n_a - 1), view_scale_mode="per_block", compute_fresh=True, compute_even=True, device=dev)
            A_tr = X_full.transform(v_tr, apply_fresh=False)
            A_va = X_full.transform(v_va, apply_fresh=True)
            cca_single = KneeCCA(X_full, Y_space, A_tr, B_tr_sp, y_exact_pop=True, allow_read_search=True)
            cca_single.fit_bank_softmax_temp(B_bank_sp)
            for dec_name, Z_hat in [
                ("Single_ML3_Direct", cca_single.predict_coati(A_va, mode="mean")),
                ("Single_ML3_FullSoft_h0.3", cca_single.bank_kalman_coati(A_va, B_bank_sp, base_mode="fullsoft", kalman_alpha=0.3, kalman_mode="bayes")),
            ]:
                d = eval_coati_diagnostics(Z_hat, Z_val, mu_coati, A_va)
                rows.append({"target": tgt_name, "n": n_a, "method": dec_name, "oof_prob": round(cca_single.oof_prob, 4), "w_old": 0.0, **d})
                print(f"  N={n_a:4d} {dec_name:28s} | oofP={cca_single.oof_prob:.4f} | FVE={d['val_fve']:+.4f} R1={d['val_r1']:.3f} R5={d['val_r5']:.3f} ldC={d['ld_cos']:+.3f} PR={d['val_pr']:4.1f}", flush=True)

            # 2. Build shared 4-helper ML3 s_lig space (excluding target train + val SMILES!)
            sl_lists = [[] for _ in args.layers]
            b_h_list = []
            helper_per_prot = []
            for hn, htr in helpers:
                ok_h = htr["ok_mask"].numpy()
                hpos = [p for p in htr["rand_10k_union_pos"] if ok_h[p] and htr["smiles"][p] not in excl][: args.max_helper]
                if len(hpos) < 32:
                    continue
                hbidx = [htr["bank_indices"][p] for p in hpos]
                h_vs, _ = _ml3_slig_views(htr, hpos, args.layers, dev)
                for j in range(len(args.layers)):
                    sl_lists[j].append(h_vs[j])
                b_h_list.append(B_50k_sp[hbidx].to(dev))
                helper_per_prot.append((h_vs, B_50k_sp[hbidx].to(dev)))
            if not helper_per_prot:
                print(f"  [SKIP helpers for {tgt_name} N={n_a}: 0 non-overlapping helper anchors]", flush=True)
                continue

            h_cat = [torch.cat(lst, dim=0) for lst in sl_lists]
            B_prior = torch.cat(b_h_list, dim=0)
            Slig_sp = GenerativeSpace(h_cat, cap=1536, view_scale_mode="per_block", compute_fresh=False, compute_even=False, device=dev)
            A_sl_prior = Slig_sp.transform(h_cat, apply_fresh=False)

            t_sl_tr, t_stats = _ml3_slig_views(tr_t, pos, args.layers, dev)
            t_sl_va, _ = _ml3_slig_views(tr_t, val_pos, args.layers, dev, stats=t_stats)
            A_sl_tr = Slig_sp.transform(t_sl_tr, apply_fresh=False)
            A_sl_va = Slig_sp.transform(t_sl_va, apply_fresh=False)

            # 2A. AddedPriorFusion (METHOD.md §3 matrix addition)
            prior_cca = KneeCCA(Slig_sp, Y_space, A_sl_prior, B_prior, y_exact_pop=True, allow_read_search=False)
            tgt_sl_cca = KneeCCA(Slig_sp, Y_space, A_sl_tr, B_tr_sp, y_exact_pop=True, allow_read_search=False)
            added = AddedPriorFusion(tgt_sl_cca, prior_cca)
            for dec_name, Z_hat in [
                ("AddedK_4Prot_Direct", added.predict_coati(A_sl_va, mode="mean")),
                ("AddedK_4Prot_FullSoft_h0.3", added.bank_kalman_coati(A_sl_va, B_bank_sp, base_mode="fullsoft", kalman_alpha=0.3, kalman_mode="bayes")),
            ]:
                d = eval_coati_diagnostics(Z_hat, Z_val, mu_coati, A_va)
                rows.append({"target": tgt_name, "n": n_a, "method": dec_name, "oof_prob": round(added.oof_prob, 4), "b": added.b, **d})
                print(f"  N={n_a:4d} {dec_name:28s} | oofP={added.oof_prob:.4f} (b={added.b:<4}) | FVE={d['val_fve']:+.4f} R1={d['val_r1']:.3f} R5={d['val_r5']:.3f} ldC={d['ld_cos']:+.3f} PR={d['val_pr']:4.1f}", flush=True)

            # 2B. PooledCovPrior (Claude LOG.md Point 12: samples poured into covariance fit!)
            kx_s, ky_s = Slig_sp.axes.shape[1], B_tr_sp.shape[1]
            Cxx_o = torch.zeros((kx_s, kx_s), dtype=torch.float64, device=dev)
            Cyy_o = torch.zeros((ky_s, ky_s), dtype=torch.float64, device=dev)
            Cxy_o = torch.zeros((kx_s, ky_s), dtype=torch.float64, device=dev)
            for h_vs, Bh in helper_per_prot:
                Ah = Slig_sp.transform(h_vs, apply_fresh=False).double()
                Ah_c, Bh_c = Ah - Ah.mean(0, keepdim=True), Bh.double() - Bh.double().mean(0, keepdim=True)
                nh = float(len(Ah_c))
                Cxx_o += (Ah_c.T @ Ah_c) / nh
                Cyy_o += (Bh_c.T @ Bh_c) / nh
                Cxy_o += (Ah_c.T @ Bh_c) / nh
            inv_h = 1.0 / float(len(helper_per_prot))
            pooled = KneeCCA(
                Slig_sp, Y_space, A_sl_tr, B_tr_sp,
                y_exact_pop=True, allow_read_search=False,
                old_cov=(Cxx_o * inv_h, Cyy_o * inv_h, Cxy_o * inv_h),
            )
            pooled.fit_bank_softmax_temp(B_bank_sp)
            for dec_name, Z_hat in [
                ("PooledCov_4Prot_Direct", pooled.predict_coati(A_sl_va, mode="mean")),
                ("PooledCov_4Prot_FullSoft_h0.3", pooled.bank_kalman_coati(A_sl_va, B_bank_sp, base_mode="fullsoft", kalman_alpha=0.3, kalman_mode="bayes")),
            ]:
                d = eval_coati_diagnostics(Z_hat, Z_val, mu_coati, A_va)
                rows.append({"target": tgt_name, "n": n_a, "method": dec_name, "oof_prob": round(pooled.oof_prob, 4), "w_old": pooled.w_old, **d})
                print(f"  N={n_a:4d} {dec_name:28s} | oofP={pooled.oof_prob:.4f} (w={pooled.w_old:<4}) | FVE={d['val_fve']:+.4f} R1={d['val_r1']:.3f} R5={d['val_r5']:.3f} ldC={d['ld_cos']:+.3f} PR={d['val_pr']:4.1f}", flush=True)
            print(f"  [done {tgt_name} N={n_a} in {time.time()-t0:.1f}s]", flush=True)

    out_p = Path(args.output_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps({"rows": rows}, indent=2) + "\n")
    print(f"\nSAVED {out_p} ({len(rows)} rows)", flush=True)


if __name__ == "__main__":
    main()

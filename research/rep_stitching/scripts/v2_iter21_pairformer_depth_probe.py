#!/usr/bin/env python3
"""Iteration 21A: Full Pairformer Depth-Curve Probe across Boltz-2's 64-block Pairformer.

Hooks 8 evenly spaced layers [0, 8, 16, 24, 32, 42, 52, 63] in ONE rec=0 forward pass (0% extra
inference time!) on 1,500 molecules (val_500 + rand_1,000), then evaluates:
  1) Single-layer curve: L0, L8, L16, L24, L32, L42, L52, L63 (where does ligand identity peak?)
  2) Multi-layer combinations: L63 vs ML2[42,63] vs ML3[21/24,42,63] vs ML4[8,24,42,63]
     vs ML4_early[0,16,32,63] vs ML5[0,16,32,42,63] vs ML8[all 8] at N=256 and N=1,000!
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

from v2_iter17_v3_active import extract_ml3_views
from v2_stitch_v3 import GenerativeSpace, KneeCCA, KneeRidgeBW, eval_coati_diagnostics, extract_trunk_views


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trunks-pt", required=True)
    ap.add_argument("--bank-pt", required=True)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--ns", nargs="+", type=int, default=[256, 1000])
    args = ap.parse_args()

    t0 = time.time()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    bank = torch.load(Path(args.bank_pt), map_location="cpu", weights_only=False)
    tr = torch.load(Path(args.trunks_pt), map_location="cpu", weights_only=False)

    Z_50k = bank["Z_50k"].float()
    strict_mask = bank["strict_clean"].bool().clone()
    mu_coati = bank["mu_coati"].double()
    Sigma_coati = bank["Sigma_coati"].double()

    ok = tr["ok_mask"].numpy()
    bidx = tr["bank_indices"]
    val_pos = [p for p in tr["val_500_union_pos"] if ok[p]]
    val_bidx = [bidx[p] for p in val_pos]
    rand_pos = [p for p in tr["rand_10k_union_pos"] if ok[p]]
    Z_val = Z_50k[val_bidx].to(dev)
    strict_mask[val_bidx] = False

    Y_space = GenerativeSpace([Z_50k], cap=256, view_scale_mode="per_coord", compute_fresh=False, compute_even=False, device=dev)
    B_50k_sp = Y_space.transform([Z_50k], apply_fresh=False)
    B_bank_sp = B_50k_sp[strict_mask]
    Z_bank_raw = Z_50k[strict_mask].to(dev)

    avail = sorted(tr["layer_indices"])
    v_va_ref = extract_trunk_views(tr, val_pos, include_c_mean=True)
    U_va_ref = torch.cat([v / max(float((v - v.mean(0)).pow(2).sum(1).mean().sqrt()), 1e-6) for v in v_va_ref], dim=1)

    # Single-layer depth curve + clean multi-layer subsets
    combos = [(f"Single_L{l:02d}", [l]) for l in avail]
    combos += [
        ("ML2_42+63", [42, 63]),
        ("ML3_21+42+63", [21, 42, 63]),
        ("ML3_08+32+63", [8, 32, 63]),
        ("ML3_00+21+63", [0, 21, 63]),
        ("ML4_08+21+42+63", [8, 21, 42, 63]),
        ("ML4_00+21+42+63", [0, 21, 42, 63]),
        ("ML5_00+08+21+42+63", [0, 8, 21, 42, 63]),
        ("ML6_00+08+21+32+42+63", [0, 8, 21, 32, 42, 63]),
        ("ML8_ALL", avail),
    ]
    combos = [(name, [l for l in ls if l in avail]) for name, ls in combos]

    rows = []
    print(f"=== PAIRFORMER DEPTH PROBE target={tr['target']} avail={avail} val={len(val_pos)} dev={dev} ===", flush=True)
    for n_a in args.ns:
        pos = rand_pos[:n_a]
        tr_bidx = [bidx[p] for p in pos]
        Y_tr = Z_50k[tr_bidx].to(dev)
        B_tr_sp = B_50k_sp[tr_bidx]
        print(f"\n--- N={n_a} ---", flush=True)
        for tag, l_list in combos:
            if not l_list:
                continue
            v_tr = extract_ml3_views(tr, pos, l_list)
            v_va = extract_ml3_views(tr, val_pos, l_list)
            X_sp = GenerativeSpace(v_tr, cap=min(2048, n_a - 1), view_scale_mode="per_block", compute_fresh=True, compute_even=True, device=dev)
            Atr = X_sp.transform(v_tr, apply_fresh=False)
            Ava = X_sp.transform(v_va, apply_fresh=True)
            kcca = KneeCCA(X_sp, Y_space, Atr, B_tr_sp, y_exact_pop=True, allow_read_search=True)
            kridge = KneeRidgeBW(X_sp, Atr, Y_tr, Sigma_coati, with_bw=False, allow_read_search=True)
            for mtag, Zh, w2 in [
                ("KneeCCA_gain2", kcca.predict_coati(Ava, mode="gain2"), kcca.operator_spectral_norm("gain2")),
                ("BankKalman_Top16", kcca.bank_kalman_coati(Ava, B_bank_sp, base_mode="top16"), kcca.operator_spectral_norm("mean")),
                ("KneeRidge_BK16", kridge.bank_kalman(Ava, Z_bank_raw, top_k=16), kridge.operator_spectral_norm(False)),
            ]:
                d = eval_coati_diagnostics(Zh, Z_val, mu_coati, U_va_ref)
                row = {"target": tr["target"], "n": n_a, "layers": tag, "layer_ids": l_list, "method": mtag, "w_norm2": round(w2, 2), "rx": kcca.read_x, **d}
                rows.append(row)
                if mtag in ("BankKalman_Top16", "KneeRidge_BK16"):
                    print(f"  N={n_a:4d} {tag:22s} {mtag:17s} | ||W||={w2:5.1f} FVE={d['val_fve']:+.3f} R1={d['val_r1']:.3f} R5={d['val_r5']:.3f} ldC={d['ld_cos']:+.3f} PR={d['val_pr']:4.1f}", flush=True)
            del X_sp, Atr, Ava, kcca, kridge
            torch.cuda.empty_cache()

    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps({"target": tr["target"], "avail_layers": avail, "elapsed_s": round(time.time() - t0, 1), "rows": rows}, indent=2) + "\n")
    print(f"\nSAVED {out_p} ({len(rows)} rows) in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()

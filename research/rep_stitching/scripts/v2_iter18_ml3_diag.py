#!/usr/bin/env python3
"""Direction 3b Fast GPU Diagnostic: Multi-Layer Pairformer [L21, L42, L63] vs Final-Layer [L63] Only.

Uses exact GenerativeSpace per-view RMS scaling (layers stay separate views, NEVER glued raw!) and KneeCCA /
BankKalman_Top16 across N = 256, 1000, 3000 on any `_ml3.pt` trunk cache (21ER, 36EN, 9THT).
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
from v2_stitch_v3 import GenerativeSpace, KneeCCA, KneeRidgeBW, eval_coati_diagnostics, extract_trunk_views
from v2_iter17_v3_active import extract_ml3_views


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trunks-ml3-pt", required=True)
    ap.add_argument("--bank-pt", required=True)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--ns", nargs="+", type=int, default=[256, 1000, 3000])
    args = ap.parse_args()

    t0 = time.time()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    bank = torch.load(Path(args.bank_pt), map_location="cpu", weights_only=False)
    tr = torch.load(Path(args.trunks_ml3_pt), map_location="cpu", weights_only=False)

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
    layers = tr["layer_indices"]
    final_l = layers[-1]

    v_va_ref = extract_trunk_views(tr, val_pos, include_c_mean=True)
    U_va_ref = torch.cat([v / max(float((v - v.mean(0)).pow(2).sum(1).mean().sqrt()), 1e-6) for v in v_va_ref], dim=1)

    rows = []
    print(f"=== ML3 DIAG target={tr['target']} layers={layers} val={len(val_pos)} dev={dev} ===", flush=True)
    for n_a in args.ns:
        pos = rand_pos[:n_a]
        tr_bidx = [bidx[p] for p in pos]
        Y_tr = Z_50k[tr_bidx].to(dev)
        B_tr_sp = B_50k_sp[tr_bidx]

        configs = [
            (f"Single_L{final_l}", [final_l]),
            (f"ML2_L{layers[1]}+L{final_l}", [layers[1], final_l]),
            (f"ML3_L{layers[0]}+L{layers[1]}+L{final_l}", list(layers)),
        ]
        for tag, l_list in configs:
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
                ("KneeRidge_BankKalman16", kridge.bank_kalman(Ava, Z_bank_raw, top_k=16), kridge.operator_spectral_norm(False)),
            ]:
                d = eval_coati_diagnostics(Zh, Z_val, mu_coati, U_va_ref)
                row = {"target": tr["target"], "n": n_a, "layers": tag, "method": mtag, "w_norm2": round(w2, 2), "rx": kcca.read_x, **d}
                rows.append(row)
                print(f"  [{tr['target']} N={n_a:4d}] {tag:18s} {mtag:22s} | ||W||2={w2:5.1f} | FVE={d['val_fve']:+.3f} R@1={d['val_r1']:.3f} R@5={d['val_r5']:.3f} PR={d['val_pr']:4.1f} ldCos={d['ld_cos']:+.3f}", flush=True)
            del X_sp, Atr, Ava, kcca, kridge
            torch.cuda.empty_cache()

    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps({"target": tr["target"], "layers": layers, "elapsed_s": round(time.time() - t0, 1), "rows": rows}, indent=2) + "\n")
    print(f"SAVED {out_p} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()

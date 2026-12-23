#!/usr/bin/env python3
"""Iter 23 Fast Multi-Protein Diagnostic (PURE TELEMETRY — NEVER a hard drop gate!):
Full-Bank Softmax + Kalman Step (alpha/h in {0.0, 0.3, 0.5, 1.0}, Linear vs Bayes step(h) vs OwnKDE)
on 3-Layer Pairformer Soft-Whitened CCA (ML3 [21, 42, 63]).

Measures on held-out 500 validation molecules (zero leakage):
  - OOF-calibrated full-bank softmax temperature v_bank & K_eff
  - val_fve, val_r1, val_r5, ld_cos, val_pr, rel_norm, live K_eff
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from v2_stitch_v3 import GenerativeSpace, KneeCCA, eval_coati_diagnostics


def select_anchor_positions(trunks: dict, mode: str, n_a: int) -> list[int]:
    ok = trunks["ok_mask"].numpy()
    return [int(p) for p in trunks["rand_10k_union_pos"] if ok[p]][:n_a]


def extract_ml3_views(trunks: dict, pos: list[int], layers=(21, 42, 63)) -> list[torch.Tensor]:
    views = []
    for li in layers:
        ld = trunks["layers"][li]
        views.extend([ld["z_pl"][pos].float(), ld["s_pkt"][pos].float(), ld["s_lig"][pos].float()])
    if "c_mean" in trunks:
        cm = trunks["c_mean"][pos].float().reshape(-1, 1)
        if float((cm - cm.mean()).pow(2).mean().item()) > 1e-12:
            views.append(cm)
    return views


@torch.no_grad()
def run_target_diag(
    target: str,
    trunks_pt: Path,
    bank: dict,
    n_list: list[int],
    dev: torch.device,
) -> list[dict]:
    t0 = time.time()
    trunks = torch.load(trunks_pt, map_location="cpu", weights_only=False)
    Z_50k = bank["Z_50k"].float()
    strict = bank["strict_clean"].bool()
    Z_bank_raw = Z_50k[strict]
    mu_coati = bank["mu_coati"].float()

    Y_sp = GenerativeSpace([Z_50k], cap=256, view_scale_mode="per_coord", compute_fresh=False, compute_even=False, device=dev)
    B_50k_sp = Y_sp.transform([Z_50k], apply_fresh=False)
    B_bank_sp = Y_sp.transform([Z_bank_raw], apply_fresh=False)

    ok = trunks["ok_mask"].numpy()
    val_pos = [p for p in trunks["val_500_union_pos"] if ok[p]]
    bidx = trunks["bank_indices"]
    val_bidx = [bidx[p] for p in val_pos]
    Z_val = Z_50k[val_bidx].to(dev)
    val_smis = {trunks["smiles"][p] for p in val_pos}
    bank_smis = [bank["smiles"][i] for i in range(len(bank["smiles"])) if bool(strict[i])]
    # Mask exact validation molecules from bank so held-out diagnostics are 100% honest!
    val_excl = torch.tensor([s in val_smis for s in bank_smis], dtype=torch.bool, device=dev)

    v_va = extract_ml3_views(trunks, val_pos, (21, 42, 63))
    U_va_ref = trunks["layers"][63]["s_lig"][val_pos].float().to(dev)

    rows = []
    for n_a in n_list:
        pos = select_anchor_positions(trunks, "rand", n_a)
        if len(pos) < min(n_a, 64):
            continue
        tr_bidx = [bidx[p] for p in pos]
        v_tr = extract_ml3_views(trunks, pos, (21, 42, 63))
        X_sp = GenerativeSpace(v_tr, cap=min(2048, len(pos) - 1), view_scale_mode="per_block", compute_fresh=True, compute_even=True, device=dev)
        A_tr = X_sp.transform(v_tr, apply_fresh=False)
        A_va = X_sp.transform(v_va, apply_fresh=True)
        B_tr = B_50k_sp[tr_bidx].to(dev)

        kcca = KneeCCA(X_sp, Y_sp, A_tr, B_tr, y_exact_pop=True, allow_read_search=True)
        bk_cal = kcca.fit_bank_softmax_temp(B_bank_sp)
        w2 = round(kcca.operator_spectral_norm("gain2"), 2)
        print(f"\n[{target.upper()} N={len(pos)} ML3] set={kcca.best_set} rx={kcca.read_x} link_temp={kcca.temp} "
              f"oof_prob={kcca.oof_prob:.4f} | bank_temp={bk_cal['bank_temp']} keff_oof={bk_cal['bank_keff']} oof_fve={bk_cal['bank_oof_fve']} ||W||={w2}")

        configs = [
            ("Top16_a1.0", "top16", 1.0, "linear", None),
            ("Top16_a0.3_lin", "top16", 0.3, "linear", None),
            ("Top16_a0.3_bayes", "top16", 0.3, "bayes", None),
            ("Top16_a0.0", "top16", 0.0, "linear", None),
            ("FullSoft_OOF_a0.0", "fullsoft", 0.0, "linear", None),
            ("FullSoft_OOF_a0.3_lin", "fullsoft", 0.3, "linear", None),
            ("FullSoft_OOF_a0.3_bayes", "fullsoft", 0.3, "bayes", None),
            ("FullSoft_OOF_a0.5_bayes", "fullsoft", 0.5, "bayes", None),
            ("FullSoft_OOF_a1.0", "fullsoft", 1.0, "linear", None),
            ("FullSoft_v0.1_a0.0", "fullsoft", 0.0, "linear", 0.1),
            ("FullSoft_v0.1_a0.3_bayes", "fullsoft", 0.3, "bayes", 0.1),
            ("FullSoft_v0.2_a0.3_bayes", "fullsoft", 0.3, "bayes", 0.2),
            ("OwnKDE_h0.3", "fullsoft_own", 0.3, "bayes", None),
            ("OwnKDE_h0.5", "fullsoft_own", 0.5, "bayes", None),
            ("OwnKDE_h0.7", "fullsoft_own", 0.7, "bayes", None),
        ]
        for cname, bm, alpha, kmode, stemp in configs:
            Zh = kcca.bank_kalman_coati(
                A_va, B_bank_sp, base_mode=bm, exclude_mask=val_excl,
                kalman_alpha=alpha, kalman_mode=kmode, softmax_temp=stemp,
            )
            keff = round(float(getattr(kcca, "last_keff", 0.0)), 1)
            m = eval_coati_diagnostics(Zh, Z_val, mu_coati, U_va_ref)
            row = {
                "target": target, "n": len(pos), "method": cname, "base_mode": bm,
                "alpha": alpha, "kmode": kmode, "stemp": stemp if stemp is not None else bk_cal["bank_temp"],
                "link_temp": kcca.temp, "keff": keff, "w_norm2": w2, **m,
            }
            rows.append(row)
            print(f"  {cname:26s} | Keff={keff:6.1f} | FVE={m['val_fve']:+.4f} R1={m['val_r1']:.3f} R5={m['val_r5']:.3f} "
                  f"ldC={m['ld_cos']:+.4f} PR={m['val_pr']:4.1f} relN={m['rel_norm']:.3f}")

        # Direct linear gain2 reference
        Zg = kcca.predict_coati(A_va, mode="gain2")
        mg = eval_coati_diagnostics(Zg, Z_val, mu_coati, U_va_ref)
        rows.append({"target": target, "n": len(pos), "method": "Direct_Gain2", "keff": 0.0, "w_norm2": w2, **mg})
        print(f"  {'Direct_Gain2':26s} | Keff=   0.0 | FVE={mg['val_fve']:+.4f} R1={mg['val_r1']:.3f} R5={mg['val_r5']:.3f} "
              f"ldC={mg['ld_cos']:+.4f} PR={mg['val_pr']:4.1f} relN={mg['rel_norm']:.3f}")

    print(f"[{target.upper()}] done in {time.time() - t0:.1f}s")
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bank-pt", required=True)
    ap.add_argument("--targets", nargs="+", required=True, help="Pairs target:trunks_ml3_pt")
    ap.add_argument("--n-list", type=int, nargs="+", default=[256, 1000, 3000])
    ap.add_argument("--output-json", required=True)
    args = ap.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    bank = torch.load(args.bank_pt, map_location="cpu", weights_only=False)
    all_rows = []
    for spec in args.targets:
        tgt, pt = spec.split(":", 1)
        all_rows.extend(run_target_diag(tgt, Path(pt), bank, args.n_list, dev))
    Path(args.output_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output_json).write_text(json.dumps(all_rows, indent=2))
    print(f"SAVED {args.output_json} ({len(all_rows)} rows)")


if __name__ == "__main__":
    main()

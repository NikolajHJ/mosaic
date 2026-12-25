#!/usr/bin/env python3
"""Iteration 51 Fast Diagnostic: MultiRidgeCCA v2 vs Paired C_yy ('sample') vs Adaptive r_cap vs Near (fin_v39.py Point 136).

Strictly diagnostic (NEVER used as a hard drop gate — downstream Triple-Oracle decides!).
Measures exact 5-fold cross-fold `near_told`, `oof_joint_loss`, `oof_cond_nll`, `||W||_2`, and held-out
`val_500` raw-COATI FVE, R@1, R@5, PR, rel_norm, local-delta cos/L2 across:
  - 21ER ML3+MSA (N = 256, 1000, 3000, 10000)
  - 36EN ML3+MSA (N = 256, 1000, 10000)
  - 4ZZN ML3+MSA (N = 1000)
  - 2P15 ML3+MSA (N = 1000)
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
from v2_stitch_v3 import GenerativeSpace, MultiRidgeCCA, eval_coati_diagnostics


def run_cell(
    name: str,
    trunk_path: Path,
    n_anchors: int,
    Z_50k: torch.Tensor,
    Y_space: GenerativeSpace,
    B_50k_sp: torch.Tensor,
    mu_coati: torch.Tensor,
    dev: torch.device,
    near_k: int = 128,
    near_asked: int = 400,
) -> list[dict]:
    tr = torch.load(trunk_path, map_location="cpu", weights_only=False)
    ok = tr["ok_mask"].numpy()
    pos_tr = [p for p in tr["rand_10k_union_pos"] if ok[p]][:n_anchors]
    pos_va = [p for p in tr["val_500_union_pos"] if ok[p]]
    layers = [21, 42, 63]

    views_tr = extract_ml3_views(tr, pos_tr, layers)
    views_va = extract_ml3_views(tr, pos_va, layers)
    bidx_tr = [tr["bank_indices"][p] for p in pos_tr]
    bidx_va = [tr["bank_indices"][p] for p in pos_va]
    B_tr_sp = B_50k_sp[bidx_tr].to(dev)
    Z_va = Z_50k[bidx_va].to(dev)
    U_va_ref = torch.cat([v / v.pow(2).sum(1).mean().sqrt().clamp_min(1e-6) for v in views_va], dim=1)

    cap_x = min(2048, max(256, len(pos_tr) - 1))
    X_sp = GenerativeSpace(
        views_tr, cap=cap_x, least=1e-9, view_scale_mode="per_block",
        compute_fresh=False, compute_even=(len(pos_tr) < 10 * cap_x), device=dev,
    )
    A_tr_sp = X_sp.transform(views_tr, apply_fresh=False).to(dev)
    A_va_sp = X_sp.transform(views_va, apply_fresh=False).to(dev)

    variants = [
        ("v2_pop_knee", dict(y_damping="pop_knee", adaptive_rcap=False, use_near=False)),
        ("v2_rcap", dict(y_damping="pop_knee", adaptive_rcap=True, use_near=False)),
        ("v3_sample_cyy", dict(y_damping="sample", adaptive_rcap=True, use_near=False)),
        ("v3_pop_near", dict(y_damping="pop_knee", adaptive_rcap=True, use_near=True, near_k=near_k, near_asked=near_asked)),
        ("v3_sample_near", dict(y_damping="sample", adaptive_rcap=True, use_near=True, near_k=near_k, near_asked=near_asked)),
    ]

    rows = []
    for vname, kw in variants:
        t0 = time.time()
        mr = MultiRidgeCCA(
            X_sp, Y_space, A_tr_sp, B_tr_sp,
            allow_read_search=True, weight_mode="joint_nll",
            B_strangers_sp=B_50k_sp, simplex_weights=True, use_tx_knee=True,
            **kw,
        )
        dt = time.time() - t0
        Z_hat = mr.predict_coati(A_va_sp, mode="mean")
        diag = eval_coati_diagnostics(Z_hat, Z_va, mu_coati, U_va_ref)
        row = {
            "cell": name,
            "n": len(pos_tr),
            "variant": vname,
            "fit_s": round(dt, 1),
            "raw_w_sum": round(mr.raw_w_sum, 4),
            "a_sum": round(mr.a_sum, 4),
            "oof_jloss": round(mr.oof_joint_loss, 4),
            "oof_cnll": round(mr.oof_cond_nll, 2),
            "oof_mse": round(mr.oof_mse, 4),
            "w_norm2": round(mr.operator_spectral_norm("mean"), 2),
            "near_told": round(mr.near_told, 4),
            "near_at": mr.near_at,
            **diag,
        }
        rows.append(row)
        print(
            f"  [{name:12s} N={len(pos_tr):5d}] {vname:16s} | {dt:5.1f}s | wsum={mr.raw_w_sum:.3f}->{mr.a_sum:.3f} "
            f"jL={mr.oof_joint_loss:.4f} cNLL={mr.oof_cond_nll:6.2f} ||W||={row['w_norm2']:5.2f} | "
            f"nearTold={mr.near_told:+.4f} ({mr.near_at}) | "
            f"FVE={diag['val_fve']:.4f} R1={diag['val_r1']:.4f} R5={diag['val_r5']:.4f} "
            f"PR={diag['val_pr']:4.1f}/{diag['real_pr']:4.1f} rNorm={diag['rel_norm']:.3f} ldCos={diag['ld_cos']:.4f} ldL2={diag['ld_rel_l2']:.3f}",
            flush=True,
        )
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--near-k", type=int, default=128)
    ap.add_argument("--near-asked", type=int, default=400)
    args = ap.parse_args()

    dev = torch.device(args.device if (args.device == "cpu" or torch.cuda.is_available()) else "cpu")
    bank = torch.load(args.root / "data/coati_bank_50k/coati_unpaired_50k.pt", map_location="cpu", weights_only=False)
    Z_50k = bank["Z_50k"].float()
    mu_coati = Z_50k.mean(0, keepdim=True)
    Y_space = GenerativeSpace([Z_50k], cap=256, least=1e-12, view_scale_mode="per_coord", compute_fresh=False, compute_even=False, device=dev)
    B_50k_sp = Y_space.transform([Z_50k], apply_fresh=False)

    wt = args.root / "data/wide_trunks"
    cells = [
        ("21ER_N256", wt / "wide_trunks_21er_blind_ml3_msa.pt", 256),
        ("21ER_N1000", wt / "wide_trunks_21er_blind_ml3_msa.pt", 1000),
        ("21ER_N3000", wt / "wide_trunks_21er_blind_ml3_msa.pt", 3000),
        ("21ER_N10000", wt / "wide_trunks_21er_blind_ml3_msa.pt", 10000),
        ("36EN_N1000", wt / "wide_trunks_36en_pocket_ml3_msa_10k.pt", 1000),
        ("36EN_N10000", wt / "wide_trunks_36en_pocket_ml3_msa_10k.pt", 10000),
        ("4ZZN_N1000", wt / "wide_trunks_4zzn_pocket_ml3_msa.pt", 1000),
        ("2P15_N1000", wt / "wide_trunks_2p15_pocket_ml3_msa.pt", 1000),
    ]

    all_rows = []
    for cname, p, n in cells:
        if not p.exists():
            print(f"SKIP missing {p}", flush=True)
            continue
        print(f"\n=== CELL {cname} ({p.name}) ===", flush=True)
        all_rows.extend(run_cell(cname, p, n, Z_50k, Y_space, B_50k_sp, mu_coati, dev, near_k=args.near_k, near_asked=args.near_asked))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(all_rows, indent=2))
    print(f"\nSAVED {args.out} ({len(all_rows)} rows)", flush=True)


if __name__ == "__main__":
    main()

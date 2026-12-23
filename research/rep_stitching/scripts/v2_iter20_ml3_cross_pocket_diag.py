#!/usr/bin/env python3
"""Iteration 20 Diagnostic — Combining Multi-Layer Pairformer (L21+L42+L63) with Cross-Pocket Transfer
(METHOD.md §3 AddedK on universal 3-layer 2304-d s_lig + hour11.py ML3 SeenBy2Prot COATI weighting).

Strictly Leave-One-Protein-Out across the three 2026-12-16 post-cutoff ML3 targets (21ER, 36EN, 9THT),
and strictly molecule-disjoint between helper anchors, target train anchors, and target held-out val_500.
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
from v2_stitch_v3 import AddedPriorFusion, GenerativeSpace, KneeCCA, KneeRidgeBW, eval_coati_diagnostics, extract_trunk_views


def extract_slig_layers(trunks: dict, pos: list[int], layers: list[int]) -> list[torch.Tensor]:
    """Universal pocket-size-agnostic multi-layer ligand views [L21 s_lig, L42 s_lig, L63 s_lig]."""
    out = []
    for li in layers:
        sl = trunks["layers"][li]["s_lig"][pos].float()
        sl = sl - sl.mean(0, keepdim=True)
        sc = max(float(sl.pow(2).sum(1).mean().sqrt().item()), 1e-6)
        out.append(sl / sc)
    return out


def run_target_lopo(
    tgt_name: str,
    tr_tgt: dict,
    helpers: list[tuple[str, dict]],
    bank: dict,
    ns: list[int],
    layers: list[int],
    dev: torch.device,
) -> list[dict]:
    Z_50k = bank["Z_50k"].float()
    mu_coati = bank["mu_coati"].double()
    Sigma_coati = bank["Sigma_coati"].double()
    ok_t = tr_tgt["ok_mask"].numpy()
    val_pos = [p for p in tr_tgt["val_500_union_pos"] if ok_t[p]]
    val_bidx = [tr_tgt["bank_indices"][p] for p in val_pos]
    val_smis = {tr_tgt["smiles"][p] for p in val_pos}
    Z_val = Z_50k[val_bidx].to(dev)

    strict_mask = bank["strict_clean"].bool().clone()
    strict_mask[val_bidx] = False
    Z_bank_clean = Z_50k[strict_mask].to(dev)

    Y_space = GenerativeSpace([Z_50k], cap=256, view_scale_mode="per_coord", compute_fresh=False, compute_even=False, device=dev)
    B_50k_sp = Y_space.transform([Z_50k], apply_fresh=False)
    B_bank_sp = Y_space.transform([Z_bank_clean], apply_fresh=False)
    ky_y = Y_space.axes.shape[1]

    v_va_ref = extract_trunk_views(tr_tgt, val_pos, include_c_mean=True)
    U_va_ref = torch.cat([v / max(float((v - v.mean(0)).pow(2).sum(1).mean().sqrt()), 1e-6) for v in v_va_ref], dim=1)

    rows = []
    tgt_pool = [p for p in tr_tgt["rand_10k_union_pos"] if ok_t[p]]

    # Precompute helper ML3 full-pocket CCAs for Hour11_SeenBy2Prot (molecule-disjoint vs tgt val_500!)
    # Note: for each n_tgt we also exclude tgt train SMILES cleanly.
    for n_tgt in ns:
        pos_t = tgt_pool[:n_tgt]
        bidx_t = [tr_tgt["bank_indices"][p] for p in pos_t]
        tr_smis = {tr_tgt["smiles"][p] for p in pos_t}
        excl = val_smis | tr_smis
        Y_tr = Z_50k[bidx_t].to(dev)
        B_tr = B_50k_sp[bidx_t].to(dev)

        print(f"\n=== TARGET={tgt_name.upper()} N={n_tgt} (helpers={[h[0] for h in helpers]}) ===", flush=True)

        # 1) Single_L63 TargetOnly baseline
        v_l63_tr = extract_trunk_views(tr_tgt, pos_t, include_c_mean=True)
        v_l63_va = extract_trunk_views(tr_tgt, val_pos, include_c_mean=True)
        X_l63 = GenerativeSpace(v_l63_tr, cap=min(2048, n_tgt - 1), view_scale_mode="per_block", compute_fresh=True, compute_even=True, device=dev)
        A_l63_tr = X_l63.transform(v_l63_tr, apply_fresh=False)
        A_l63_va = X_l63.transform(v_l63_va, apply_fresh=True)
        cca_l63 = KneeCCA(X_l63, Y_space, A_l63_tr, B_tr, y_exact_pop=True, allow_read_search=True)
        for mname, Zp in [
            ("L63_TargetOnly_Gain2", cca_l63.predict_coati(A_l63_va, mode="gain2")),
            ("L63_TargetOnly_BankKalman16", cca_l63.bank_kalman_coati(A_l63_va, B_bank_sp, base_mode="top16")),
        ]:
            ev = eval_coati_diagnostics(Zp, Z_val, mu_coati, U_va_ref)
            rec = {"target": tgt_name, "n_tgt": n_tgt, "method": mname, "w_norm2": round(cca_l63.operator_spectral_norm("mean"), 2), **ev}
            rows.append(rec)
            print(f"  {mname:34s} | ||W||={rec['w_norm2']:5.2f} FVE={ev['val_fve']:+.3f} R1={ev['val_r1']:.3f} R5={ev['val_r5']:.3f} ldC={ev['ld_cos']:+.3f} PR={ev['val_pr']:4.1f}", flush=True)

        # 2) ML3 TargetOnly baseline (L21+L42+L63)
        v_ml3_tr = extract_ml3_views(tr_tgt, pos_t, layers)
        v_ml3_va = extract_ml3_views(tr_tgt, val_pos, layers)
        X_ml3 = GenerativeSpace(v_ml3_tr, cap=min(2048, n_tgt - 1), view_scale_mode="per_block", compute_fresh=True, compute_even=True, device=dev)
        A_ml3_tr = X_ml3.transform(v_ml3_tr, apply_fresh=False)
        A_ml3_va = X_ml3.transform(v_ml3_va, apply_fresh=True)
        cca_ml3 = KneeCCA(X_ml3, Y_space, A_ml3_tr, B_tr, y_exact_pop=True, allow_read_search=True)
        kr_ml3 = KneeRidgeBW(X_ml3, A_ml3_tr, Y_tr, Sigma_coati.to(dev), with_bw=False, allow_read_search=True)
        for mname, Zp, wn in [
            ("ML3_TargetOnly_Gain2", cca_ml3.predict_coati(A_ml3_va, mode="gain2"), cca_ml3.operator_spectral_norm("gain2")),
            ("ML3_TargetOnly_BankKalman16", cca_ml3.bank_kalman_coati(A_ml3_va, B_bank_sp, base_mode="top16"), cca_ml3.operator_spectral_norm("mean")),
            ("ML3_TargetOnly_KneeRidge_BK16", kr_ml3.bank_kalman(A_ml3_va, Z_bank_clean, top_k=16), kr_ml3.operator_spectral_norm(False)),
        ]:
            ev = eval_coati_diagnostics(Zp, Z_val, mu_coati, U_va_ref)
            rec = {"target": tgt_name, "n_tgt": n_tgt, "method": mname, "w_norm2": round(wn, 2), **ev}
            rows.append(rec)
            print(f"  {mname:34s} | ||W||={rec['w_norm2']:5.2f} FVE={ev['val_fve']:+.3f} R1={ev['val_r1']:.3f} R5={ev['val_r5']:.3f} ldC={ev['ld_cos']:+.3f} PR={ev['val_pr']:4.1f}", flush=True)

        # Build strictly disjoint helper pools (L63 s_lig, ML3 s_lig, and ML3 full-pocket for Hour11!)
        sl63_h_list, slml3_h_lists, bh_list = [], [[] for _ in layers], []
        helper_ml3_ccas = []
        min_h = 999999
        for hname, trh in helpers:
            ok_h = trh["ok_mask"].numpy()
            hpos = [p for p in trh["rand_10k_union_pos"] if ok_h[p] and trh["smiles"][p] not in excl][:2500]
            min_h = min(min_h, len(hpos))
        if min_h < 64:
            print(f"  [SKIP cross-pocket helpers at N={n_tgt}: only {min_h} disjoint helper anchors in 3k cache]", flush=True)
            continue
        for hname, trh in helpers:
            ok_h = trh["ok_mask"].numpy()
            hpos = [p for p in trh["rand_10k_union_pos"] if ok_h[p] and trh["smiles"][p] not in excl][:2500]
            hbidx = [trh["bank_indices"][p] for p in hpos]
            sl63 = extract_slig_layers(trh, hpos, [layers[-1]])[0]
            sl63_h_list.append(sl63)
            slml = extract_slig_layers(trh, hpos, layers)
            for j, tens in enumerate(slml):
                slml3_h_lists[j].append(tens)
            bh_list.append(B_50k_sp[hbidx])
            # Full-pocket ML3 CCA for Hour11 target COATI weighting
            vh_ml3 = extract_ml3_views(trh, hpos, layers)
            Xh = GenerativeSpace(vh_ml3, cap=min(1536, len(hpos) - 1), view_scale_mode="per_block", compute_fresh=False, compute_even=False, device=dev)
            helper_ml3_ccas.append(KneeCCA(Xh, Y_space, Xh.transform(vh_ml3, apply_fresh=False), B_50k_sp[hbidx].to(dev), y_exact_pop=True, allow_read_search=False))

        B_h_pool = torch.cat(bh_list, dim=0).to(dev)

        # 3) Single-Layer L63 AddedK (768-d s_lig) vs ML3 AddedK (2304-d L21+L42+L63 s_lig)
        for tag, l_use, h_views in [
            ("L63_AddedK_2Prot_slig", [layers[-1]], [torch.cat(sl63_h_list, dim=0)]),
            ("ML3_AddedK_2Prot_slig", layers, [torch.cat(lst, dim=0) for lst in slml3_h_lists]),
        ]:
            t_views_tr = extract_slig_layers(tr_tgt, pos_t, l_use)
            t_views_va = extract_slig_layers(tr_tgt, val_pos, l_use)
            # Note: compute target-val normalization using target-train stats (zero leakage!)
            t_views_va_clean = []
            for li in l_use:
                sl_tr_raw = tr_tgt["layers"][li]["s_lig"][pos_t].float()
                mu_li = sl_tr_raw.mean(0, keepdim=True)
                sc_li = max(float((sl_tr_raw - mu_li).pow(2).sum(1).mean().sqrt().item()), 1e-6)
                t_views_va_clean.append((tr_tgt["layers"][li]["s_lig"][val_pos].float() - mu_li) / sc_li)

            Sl_sp = GenerativeSpace(h_views, cap=min(1536, sum(v.shape[1] for v in h_views)), view_scale_mode="per_block", compute_fresh=False, compute_even=False, device=dev)
            A_h_sl = Sl_sp.transform(h_views, apply_fresh=False)
            A_t_sl = Sl_sp.transform(t_views_tr, apply_fresh=False)
            A_v_sl = Sl_sp.transform(t_views_va_clean, apply_fresh=False)
            cca_pr = KneeCCA(Sl_sp, Y_space, A_h_sl, B_h_pool, y_exact_pop=True, allow_read_search=False)
            cca_t_sl = KneeCCA(Sl_sp, Y_space, A_t_sl, B_tr, y_exact_pop=True, allow_read_search=False)
            added = AddedPriorFusion(cca_t_sl, cca_pr)
            for suf, Zp in [
                ("Gain2", added.predict_coati(A_v_sl, mode="gain2")),
                ("BankKalman16", added.bank_kalman_coati(A_v_sl, B_bank_sp, base_mode="top16")),
            ]:
                ev = eval_coati_diagnostics(Zp, Z_val, mu_coati, U_va_ref)
                mname = f"{tag}_{suf}"
                rec = {"target": tgt_name, "n_tgt": n_tgt, "method": mname, "b": added.b, **ev}
                rows.append(rec)
                print(f"  {mname:34s} | b={added.b:4.2f} FVE={ev['val_fve']:+.3f} R1={ev['val_r1']:.3f} R5={ev['val_r5']:.3f} ldC={ev['ld_cos']:+.3f} PR={ev['val_pr']:4.1f}", flush=True)

        # 4) ML3 Hour11_SeenBy2Prot_Full (helper ML3 proteins re-weight COATI subspace!)
        W_imp = torch.zeros((ky_y, ky_y), dtype=torch.float64, device=dev)
        for hcca in helper_ml3_ccas:
            W_imp += (hcca.Q.double() * (hcca.r.double() ** 2)[None, :]) @ hcca.Q.double().T
        W_imp /= float(len(helper_ml3_ccas))
        e_imp, V_imp = torch.linalg.eigh(0.5 * (W_imp + W_imp.T))
        e_imp = e_imp.clamp_min(0.0)
        M_seen = (V_imp * (e_imp + 0.10 * e_imp.mean()).sqrt()[None, :]) @ V_imp.T
        M_seen_inv = (V_imp * (e_imp + 0.10 * e_imp.mean()).rsqrt()[None, :]) @ V_imp.T
        Y_seen_sp = GenerativeSpace([B_50k_sp.double() @ M_seen], cap=ky_y, least=1e-9, view_scale_mode="per_coord", compute_fresh=False, compute_even=False, device=dev)
        B_bank_seen = Y_seen_sp.transform([(B_bank_sp.double() @ M_seen).float()], apply_fresh=False)
        B_t_seen = Y_seen_sp.transform([(B_tr.double() @ M_seen).float()], apply_fresh=False)

        cca_h11 = KneeCCA(X_ml3, Y_seen_sp, A_ml3_tr, B_t_seen, y_exact_pop=False, allow_read_search=True)
        for suf, Z_seen in [
            ("Gain2", Y_seen_sp.unmap_single_view(cca_h11.predict_y_space(A_ml3_va, mode="gain2"))),
            ("BankKalman16", cca_h11.bank_kalman_coati(A_ml3_va, B_bank_seen, base_mode="top16")),
        ]:
            Zp = Y_space.unmap_single_view((Z_seen.double() @ M_seen_inv).float())
            ev = eval_coati_diagnostics(Zp, Z_val, mu_coati, U_va_ref)
            mname = f"ML3_Hour11_SeenBy2Prot_{suf}"
            rec = {"target": tgt_name, "n_tgt": n_tgt, "method": mname, "w_norm2": round(cca_h11.operator_spectral_norm("mean"), 2), **ev}
            rows.append(rec)
            print(f"  {mname:34s} | ||W||={rec['w_norm2']:5.2f} FVE={ev['val_fve']:+.3f} R1={ev['val_r1']:.3f} R5={ev['val_r5']:.3f} ldC={ev['ld_cos']:+.3f} PR={ev['val_pr']:4.1f}", flush=True)

        del helper_ml3_ccas
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bank-pt", required=True)
    ap.add_argument("--trunks-21er", required=True)
    ap.add_argument("--trunks-36en", required=True)
    ap.add_argument("--trunks-9tht", required=True)
    ap.add_argument("--ns", nargs="+", type=int, default=[64, 256, 1000, 3000])
    ap.add_argument("--layers", nargs="+", type=int, default=[21, 42, 63])
    ap.add_argument("--out-json", required=True)
    args = ap.parse_args()

    t0 = time.time()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    bank = torch.load(Path(args.bank_pt), map_location="cpu", weights_only=False)
    tr_map = {
        "21er": torch.load(Path(args.trunks_21er), map_location="cpu", weights_only=False),
        "36en": torch.load(Path(args.trunks_36en), map_location="cpu", weights_only=False),
        "9tht": torch.load(Path(args.trunks_9tht), map_location="cpu", weights_only=False),
    }

    all_rows = []
    for tgt in ("21er", "36en", "9tht"):
        helpers = [(k, v) for k, v in tr_map.items() if k != tgt]
        all_rows.extend(run_target_lopo(tgt, tr_map[tgt], helpers, bank, args.ns, args.layers, dev))

    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps({"layers": args.layers, "ns": args.ns, "elapsed_s": round(time.time() - t0, 1), "rows": all_rows}, indent=2) + "\n")
    print(f"\nSAVED {out_p} ({len(all_rows)} rows) in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()

"""Follow-up Diagnostic across ALL 8 DBMol Targets:
1. Tests the regularization anomaly spotted in Part 1 single-model scaling:
   Compares NW + fixed-gamma fit_wridge(gamma=0.10) vs NW + exact-LOO Ridge (1-block BlockRidge, maps.fit_ridge(Z_nw, Y))
   vs NW-LOO-Ridge + RBF vs Plain Ridge vs PLS vs RelRep across N = 128, 256, 512, 1536!
2. Tests the exact Compute-Optimal Repeat Fraction at STRICTLY EQUAL 512 Protenix Forward Passes:
   - 512 unique + 0 repeats   (Plain Ridge, PLS, RelRep, ZCA-LOO)
   - 448 unique + 64 repeats  (NW-LOO-Ridge & NW-LOO-Ridge+RBF = 512 total passes!)
   - 384 unique + 128 repeats (NW-LOO-Ridge & NW-LOO-Ridge+RBF = 512 total passes!)
   - 256 unique + 256 repeats (NW-LOO-Ridge & NW-LOO-Ridge+RBF & Plain Ridge conformer-avg = 512 total passes!)
"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, "/work3/s224177/stitching_mol_20261219")
sys.path.insert(0, "/work3/s224177/stitching_mol_20261219/pydeps")
sys.path.insert(0, "/work3/s224177/stitching_mol_20261219/scripts")

import numpy as np
import torch
import torch.nn.functional as F
from rdkit import RDLogger
from rdkit.Chem import rdFingerprintGenerator

from ks import maps
from diag1_vae_decoder_ceiling import safe_encode_selfies
from diag2b_anchor_selection_fve_vs_binders import fit_rbf_callable
from pilot1_multitarget_v3_eval import eval_greedy_decode
from pilot1_stitch_eval import stats_from_noise_cov
from pilot12_boltz2_multimodel_cpu import build_views, eval_pred
from pub_bench_bridges import fit_pls_cv, fit_relative_reps, zscore_fit_apply
from train_selfies_vae import SelfiesVAE

RDLogger.DisableLog("rdApp.*")
ROOT = Path("/work3/s224177/stitching_mol_20261219")
TARGETS = ["brd4", "2p15", "3zme", "2iok", "3a2i", "4zzn", "2v3d", "5l2m"]


def main():
    t0 = time.time()
    torch.set_num_threads(8)
    mols = json.loads((ROOT / "data/pilot1_molecules.json").read_text())
    n_mols = len(mols)
    mfg = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)

    ckpt = torch.load(ROOT / "models/selfies_vae_chem_v3_broad_z192.pt", map_location="cpu", weights_only=True)
    vocab, max_len = ckpt["vocab"], ckpt["max_len"]
    tok2id = {t: i for i, t in enumerate(vocab)}
    vae = SelfiesVAE(len(vocab), ckpt["emb_dim"], ckpt["hid_dim"], ckpt["z_dim"], max_len).eval()
    vae.load_state_dict(ckpt["state_dict"])

    xt = safe_encode_selfies([m["selfies"] for m in mols], tok2id, max_len)
    zs = []
    with torch.no_grad():
        for i in range(0, len(xt), 512):
            zs.append(vae.encode(xt[i : i + 512].long())[0])
    Y_vae = torch.cat(zs, dim=0)

    all_res = {}
    for tgt in TARGETS:
        px_main = np.load(ROOT / f"data/protenix_base_{tgt}_main.npz")
        px_n2 = np.load(ROOT / f"data/protenix_base_{tgt}_noise2.npz")
        ok = px_main["ok"][:n_mols].copy()
        tr_idx = np.array([i for i in range(1536) if ok[i]])
        te_idx = np.array([i for i in range(1536, n_mols) if ok[i]])
        gt_te = [mols[i]["smiles"] for i in te_idx]
        X_px, X_px1, X_px2, _ = build_views(px_main, px_n2, n_mols, tr_idx, ok)

        tgt_r = {"scaling": {}, "eq512": {}}

        # Part 1: Scaling N = 128, 256, 512, 1536 comparing NW-fixed-gamma vs NW-LOO-Ridge vs NW-LOO+RBF vs ZCA-LOO vs Plain Ridge
        for n_anc in (128, 256, 512, len(tr_idx)):
            sub = tr_idx[:n_anc]
            mu_y = Y_vae[sub].mean(0, keepdim=True)
            Xs, _, _ = zscore_fit_apply(X_px[sub], X_px)

            st_nw = stats_from_noise_cov(X_px[sub], X_px1, X_px2, eta=0.85)
            W_nw, _ = st_nw.whitener(0.10)
            Z_nw = F.normalize(((X_px.to(maps.DT) - st_nw.mu) @ W_nw).float(), dim=1)

            st_zca = maps.Stats(X_px[sub])
            W_zca, _ = st_zca.whitener(0.10)
            Z_zca = F.normalize(((X_px.to(maps.DT) - st_zca.mu) @ W_zca).float(), dim=1)

            M_nw_fix = maps.fit_wridge(Z_nw[sub], Y_vae[sub], maps.Stats(Z_nw[sub]), maps.Stats(Y_vae[sub]), gamma=0.10)
            M_nw_loo = maps.fit_ridge(Z_nw[sub], Y_vae[sub])
            fn_nw_rbf = fit_rbf_callable(Z_nw[sub], Y_vae[sub])
            M_zca_loo = maps.fit_ridge(Z_zca[sub], Y_vae[sub])
            M_pr = maps.fit_ridge(Xs[sub], Y_vae[sub])
            fn_rr = fit_relative_reps(Xs[sub], Y_vae[sub])

            yh_nw_loo = M_nw_loo(Z_nw[te_idx]).float()
            yh_nw_rbf = fn_nw_rbf(Z_nw[te_idx])
            preds = {
                "nw_fixed_gamma": M_nw_fix(Z_nw[te_idx]).float(),
                "nw_loo_ridge": yh_nw_loo,
                "nw_loo_plus_rbf": 0.5 * yh_nw_loo + 0.5 * yh_nw_rbf,
                "zca_loo_ridge": M_zca_loo(Z_zca[te_idx]).float(),
                "plain_ridge": M_pr(Xs[te_idx]).float(),
                "relrep_ridge": fn_rr(Xs[te_idx]),
            }
            tgt_r["scaling"][f"N{n_anc}"] = {}
            for k, yh in preds.items():
                ep = eval_pred(yh, Y_vae[te_idx], mu_y)
                dc = eval_greedy_decode(vae, vocab, max_len, yh, gt_te, mfg)
                tgt_r["scaling"][f"N{n_anc}"][k] = {**ep, **dc}

        # Part 2: Exact Equal-Compute 512 Forward Passes sweep: (512+0) vs (448+64) vs (384+128) vs (256+256)!
        # Note: X_px1/X_px2 are for indices 0..255 (n_rep ~ 256).
        for n_uniq, n_rep in [(448, 64), (384, 128), (256, min(256, len(X_px1)))]:
            sub = tr_idx[:n_uniq]
            mu_y = Y_vae[sub].mean(0, keepdim=True)
            nr = min(n_rep, len(X_px1))
            st_nw = stats_from_noise_cov(X_px[sub], X_px1[:nr], X_px2[:nr], eta=0.85)
            W_nw, _ = st_nw.whitener(0.10)
            Z_nw = F.normalize(((X_px.to(maps.DT) - st_nw.mu) @ W_nw).float(), dim=1)
            M_nw_loo = maps.fit_ridge(Z_nw[sub], Y_vae[sub])
            fn_nw_rbf = fit_rbf_callable(Z_nw[sub], Y_vae[sub])
            yh_l = M_nw_loo(Z_nw[te_idx]).float()
            yh_h = 0.5 * yh_l + 0.5 * fn_nw_rbf(Z_nw[te_idx])
            tgt_r["eq512"][f"u{n_uniq}_r{nr}_nw_loo"] = {**eval_pred(yh_l, Y_vae[te_idx], mu_y), **eval_greedy_decode(vae, vocab, max_len, yh_l, gt_te, mfg)}
            tgt_r["eq512"][f"u{n_uniq}_r{nr}_nw_loo_rbf"] = {**eval_pred(yh_h, Y_vae[te_idx], mu_y), **eval_greedy_decode(vae, vocab, max_len, yh_h, gt_te, mfg)}

        all_res[tgt] = tgt_r
        print(f"Finished {tgt.upper()} in {time.time()-t0:.1f}s", flush=True)

    # Aggregate 8-protein tables
    agg_scaling = {}
    for nk in ("N128", "N256", "N512", "N1536"):
        # Handle actual N key for 1536 (e.g. N1536 or N1535)
        agg_scaling[nk] = {}
        for m in ("nw_fixed_gamma", "nw_loo_ridge", "nw_loo_plus_rbf", "zca_loo_ridge", "plain_ridge", "relrep_ridge"):
            vals = []
            for t in TARGETS:
                k_actual = nk if nk in all_res[t]["scaling"] else [k for k in all_res[t]["scaling"] if k.startswith("N15")][0]
                vals.append(all_res[t]["scaling"][k_actual][m])
            agg_scaling[nk][m] = {
                "r1": round(float(np.mean([v["r1"] for v in vals])), 2),
                "fve": round(float(np.mean([v["fve"] for v in vals])), 4),
                "dectan": round(float(np.mean([v["dec_tan_mean"] for v in vals])), 4),
                "exact_total": int(sum(v["exact_n"] for v in vals)),
            }

    agg_eq = {}
    for ek in list(all_res[TARGETS[0]]["eq512"].keys()):
        vals = [all_res[t]["eq512"][ek] for t in TARGETS]
        agg_eq[ek] = {
            "r1": round(float(np.mean([v["r1"] for v in vals])), 2),
            "fve": round(float(np.mean([v["fve"] for v in vals])), 4),
            "dectan": round(float(np.mean([v["dec_tan_mean"] for v in vals])), 4),
            "exact_total": int(sum(v["exact_n"] for v in vals)),
        }

    print("\n=== 8-PROTEIN AGGREGATE: NW FIXED-GAMMA vs NW EXACT-LOO RIDGE ===")
    for nk in ("N128", "N256", "N512", "N1536"):
        print(f"--- {nk} ---")
        for m, v in agg_scaling[nk].items():
            print(f"  {m:18s} | R@1={v['r1']:6.2f}% FVE={v['fve']:+7.4f} DecTan={v['dectan']:.4f} Exact={v['exact_total']:2d}/4096")

    print("\n=== 8-PROTEIN EQUAL-COMPUTE 512-PASS SWEEP (0% vs 12.5% vs 25% vs 50% repeats) ===")
    print(f"  {'u512_r0_plain_ridge':26s} | R@1={agg_scaling['N512']['plain_ridge']['r1']:6.2f}% FVE={agg_scaling['N512']['plain_ridge']['fve']:+7.4f} DecTan={agg_scaling['N512']['plain_ridge']['dectan']:.4f} Exact={agg_scaling['N512']['plain_ridge']['exact_total']:2d}/4096")
    print(f"  {'u512_r0_relrep_ridge':26s} | R@1={agg_scaling['N512']['relrep_ridge']['r1']:6.2f}% FVE={agg_scaling['N512']['relrep_ridge']['fve']:+7.4f} DecTan={agg_scaling['N512']['relrep_ridge']['dectan']:.4f} Exact={agg_scaling['N512']['relrep_ridge']['exact_total']:2d}/4096")
    print(f"  {'u512_r0_zca_loo_ridge':26s} | R@1={agg_scaling['N512']['zca_loo_ridge']['r1']:6.2f}% FVE={agg_scaling['N512']['zca_loo_ridge']['fve']:+7.4f} DecTan={agg_scaling['N512']['zca_loo_ridge']['dectan']:.4f} Exact={agg_scaling['N512']['zca_loo_ridge']['exact_total']:2d}/4096")
    for ek, v in agg_eq.items():
        print(f"  {ek:26s} | R@1={v['r1']:6.2f}% FVE={v['fve']:+7.4f} DecTan={v['dectan']:.4f} Exact={v['exact_total']:2d}/4096")

    out_p = ROOT / "results/exp_nw_loo_vs_fixed_gamma_8p.json"
    out_p.write_text(json.dumps({"elapsed_s": round(time.time() - t0, 1), "agg_scaling": agg_scaling, "agg_eq512": agg_eq, "per_target": all_res}, indent=2) + "\n")
    print(f"Saved {out_p} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()

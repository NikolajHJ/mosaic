"""Publication Benchmark Part 1: CPU Alignment, Zero-Gallery Reconstruction, Equal-Compute Repeat-Pass, & Timing.

Runs per target in single-model mode (all 8 DBMol targets) or multi-model mode (4 targets: brd4, 2p15, 3zme, 4zzn).
Evaluates ALL 12 bridge methods (+ shuffled negative control) on 512 unseen scaffold-disjoint molecules:
  - N = 128, 256, 512 (3 random anchor draws each: seeds 0, 1, 2 -> mean +/- SD)
  - N = 1,536 (full anchor set) with fit & end-to-end wall-clock timing
  - Equal-compute repeat-pass check (512 Protenix forward passes):
      * irp_nw_blockridge @ N=256 (256x2 = 512 passes)
      * plain_ridge_conformer_avg @ N=256 (Plain Ridge on 0.5*(X_main + X_noise2) = 512 passes)
      * plain_ridge / relrep_ridge / zca_blockridge / pls_regression @ N=512 single-pass (512x1 = 512 passes)
"""
import argparse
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
from pub_bench_bridges import (
    fit_clip_adapter,
    fit_flow_matching,
    fit_pls_cv,
    fit_relative_reps,
    fit_residual_mlp,
    fit_uab_bus,
    zscore_fit_apply,
)
from train_selfies_vae import SelfiesVAE

RDLogger.DisableLog("rdApp.*")
ROOT = Path("/work3/s224177/stitching_mol_20261219")


def fit_and_eval_all_bridges(
    mode,
    X_px, X_px1, X_px2,
    X_bz, X_bz1, X_bz2,
    Y_vae,
    sub_idx, te_idx,
    gt_te_smis, vae, vocab, max_len, mfg,
    include_neural=True,
    do_decode=True,
    seed=42,
):
    mu_y = Y_vae[sub_idx].mean(0, keepdim=True)
    results = {}

    def record(name, yh, t_fit, t_e2e_start):
        ep = eval_pred(yh, Y_vae[te_idx], mu_y)
        dc = eval_greedy_decode(vae, vocab, max_len, yh, gt_te_smis, mfg) if do_decode else {}
        results[name] = {
            **ep, **dc,
            "fit_s": round(t_fit, 3),
            "e2e_s": round(time.time() - t_e2e_start, 3),
        }

    # Build Raw z-scored, ZCA (eta=0.0, no conformer noise), and NW (conformer-noise whitened) features strictly from sub_idx
    t_prep = time.time()
    X_px_z, _, _ = zscore_fit_apply(X_px[sub_idx], X_px)
    d_px = X_px.shape[1]

    # ZCA (no conformer noise)
    t0 = time.time()
    st_px_zca = maps.Stats(X_px[sub_idx])
    W_px_zca, _ = st_px_zca.whitener(0.10)
    Z_px_zca = F.normalize(((X_px.to(maps.DT) - st_px_zca.mu) @ W_px_zca).float(), dim=1)
    t_zca_prep = time.time() - t0

    # NW (conformer noise)
    t0 = time.time()
    st_px_nw = stats_from_noise_cov(X_px[sub_idx], X_px1, X_px2, eta=0.85)
    W_px_nw, _ = st_px_nw.whitener(0.10)
    Z_px_nw = F.normalize(((X_px.to(maps.DT) - st_px_nw.mu) @ W_px_nw).float(), dim=1)
    t_nw_prep = time.time() - t0

    if mode == "multi":
        X_bz_z, _, _ = zscore_fit_apply(X_bz[sub_idx], X_bz)
        d_bz = X_bz.shape[1]
        X_raw = torch.cat([X_px_z / (d_px ** 0.5), X_bz_z / (d_bz ** 0.5)], dim=1)

        t0 = time.time()
        st_bz_zca = maps.Stats(X_bz[sub_idx])
        W_bz_zca, _ = st_bz_zca.whitener(0.10)
        Z_bz_zca = F.normalize(((X_bz.to(maps.DT) - st_bz_zca.mu) @ W_bz_zca).float(), dim=1)
        t_zca_prep += time.time() - t0

        t0 = time.time()
        st_bz_nw = stats_from_noise_cov(X_bz[sub_idx], X_bz1, X_bz2, eta=1.00)
        W_bz_nw, _ = st_bz_nw.whitener(0.10)
        Z_bz_nw = F.normalize(((X_bz.to(maps.DT) - st_bz_nw.mu) @ W_bz_nw).float(), dim=1)
        t_nw_prep += time.time() - t0
        U_nw = torch.cat([Z_px_nw, Z_bz_nw], dim=1)
    else:
        X_raw = X_px_z
        U_nw = Z_px_nw

    # 1. irp_nw_blockridge
    ts = time.time()
    if mode == "multi":
        M_nw = maps.BlockRidge([Z_px_nw[sub_idx], Z_bz_nw[sub_idx]], Y_vae[sub_idx], rescale=False)
        tf = (time.time() - ts) + t_nw_prep
        yh_nw = M_nw([Z_px_nw[te_idx], Z_bz_nw[te_idx]]).float()
    else:
        M_nw = maps.fit_wridge(Z_px_nw[sub_idx], Y_vae[sub_idx], maps.Stats(Z_px_nw[sub_idx]), maps.Stats(Y_vae[sub_idx]), gamma=0.10)
        tf = (time.time() - ts) + t_nw_prep
        yh_nw = M_nw(Z_px_nw[te_idx]).float()
    record("irp_nw_blockridge", yh_nw, tf, ts)

    # 2. irp_nw_br_rbf
    ts = time.time()
    fn_rbf = fit_rbf_callable(U_nw[sub_idx], Y_vae[sub_idx])
    tf_rbf = (time.time() - ts) + tf
    yh_nw_rbf = 0.5 * yh_nw + 0.5 * fn_rbf(U_nw[te_idx])
    record("irp_nw_br_rbf", yh_nw_rbf, tf_rbf, ts)

    # 3. zca_blockridge (no conformer noise!)
    ts = time.time()
    if mode == "multi":
        M_zca = maps.BlockRidge([Z_px_zca[sub_idx], Z_bz_zca[sub_idx]], Y_vae[sub_idx], rescale=False)
        tf_z = (time.time() - ts) + t_zca_prep
        yh_zca = M_zca([Z_px_zca[te_idx], Z_bz_zca[te_idx]]).float()
    else:
        M_zca = maps.fit_wridge(Z_px_zca[sub_idx], Y_vae[sub_idx], maps.Stats(Z_px_zca[sub_idx]), maps.Stats(Y_vae[sub_idx]), gamma=0.10)
        tf_z = (time.time() - ts) + t_zca_prep
        yh_zca = M_zca(Z_px_zca[te_idx]).float()
    record("zca_blockridge", yh_zca, tf_z, ts)

    # 4. plain_ridge
    ts = time.time()
    M_pr = maps.fit_ridge(X_raw[sub_idx], Y_vae[sub_idx])
    tf_pr = time.time() - ts
    record("plain_ridge", M_pr(X_raw[te_idx]).float(), tf_pr, ts)

    # 5. pls_regression
    ts = time.time()
    fn_pls = fit_pls_cv(X_raw[sub_idx], Y_vae[sub_idx])
    tf_pls = time.time() - ts
    record("pls_regression", fn_pls(X_raw[te_idx]), tf_pls, ts)

    # 6. relrep_ridge
    ts = time.time()
    fn_rr = fit_relative_reps(X_raw[sub_idx], Y_vae[sub_idx])
    tf_rr = time.time() - ts
    record("relrep_ridge", fn_rr(X_raw[te_idx]), tf_rr, ts)

    # 7. platos_key_procrustes
    ts = time.time()
    M_proc = maps.fit_procrustes(X_raw[sub_idx], Y_vae[sub_idx])
    tf_proc = time.time() - ts
    record("platos_key_procrustes", M_proc(X_raw[te_idx]).float(), tf_proc, ts)

    # 8-11. Published neural bridges (UAB, CLIP, Flow Matching, Residual MLP)
    if include_neural:
        ts = time.time()
        H_tr = {"px": X_px[sub_idx], "vae": Y_vae[sub_idx]} if mode == "single" else {"px": X_px[sub_idx], "bz": X_bz[sub_idx], "vae": Y_vae[sub_idx]}
        H_te = {"px": X_px[te_idx]} if mode == "single" else {"px": X_px[te_idx], "bz": X_bz[te_idx]}
        fn_uab, _ = fit_uab_bus(H_tr, target_key="vae", D=256, steps=500, seed=seed)
        tf_u = time.time() - ts
        record("uab_bus", fn_uab(H_te).float(), tf_u, ts)

        ts = time.time()
        fn_clip = fit_clip_adapter(X_raw[sub_idx], Y_vae[sub_idx], D=256, steps=500, seed=seed)
        tf_c = time.time() - ts
        record("clip_adapter", fn_clip(X_raw[te_idx]).float(), tf_c, ts)

        ts = time.time()
        fn_cfm = fit_flow_matching(X_raw[sub_idx], Y_vae[sub_idx], hid=384, steps=600, n_ode=20, seed=seed)
        tf_f = time.time() - ts
        record("flow_matching", fn_cfm(X_raw[te_idx]).float(), tf_f, ts)

        ts = time.time()
        fn_mlp = fit_residual_mlp(X_raw[sub_idx], Y_vae[sub_idx], hid=384, steps=500, seed=seed)
        tf_m = time.time() - ts
        record("residual_mlp", fn_mlp(X_raw[te_idx]).float(), tf_m, ts)

    # 12. Shuffled-Anchor negative control (only at full N or requested)
    ts = time.time()
    g = torch.Generator().manual_seed(seed + 999)
    perm_y = torch.randperm(len(sub_idx), generator=g)
    Y_shuf = Y_vae[sub_idx][perm_y]
    if mode == "multi":
        M_shuf = maps.BlockRidge([Z_px_nw[sub_idx], Z_bz_nw[sub_idx]], Y_shuf, rescale=False)
        yh_shuf = M_shuf([Z_px_nw[te_idx], Z_bz_nw[te_idx]]).float()
    else:
        M_shuf = maps.fit_wridge(Z_px_nw[sub_idx], Y_shuf, maps.Stats(Z_px_nw[sub_idx]), maps.Stats(Y_shuf), gamma=0.10)
        yh_shuf = M_shuf(Z_px_nw[te_idx]).float()
    record("shuffled_anchor_stitcher", yh_shuf, time.time() - ts, ts)

    return results


def eval_equal_compute_512_passes(mode, X_px, X_px1, X_px2, X_bz, X_bz1, X_bz2, Y_vae, tr_idx, te_idx, gt_te_smis, vae, vocab, max_len, mfg):
    """Equal-Compute Repeat-Pass Check (exact 512 forward-pass budget per structure model):
      - N=256 with 2 conformer passes (256x2 = 512 passes):
          1. irp_nw_blockridge (using noise covariance from those exact 256 repeat pairs)
          2. irp_nw_br_rbf     (same 256 repeat pairs)
          3. plain_ridge_conformer_avg (Plain Ridge trained on conformer-averaged 0.5*(X_main + X_noise2) of those 256 mols!)
      - N=512 single-pass (512x1 = 512 passes, averaged across 3 random draws of 512):
          4. plain_ridge @ N=512
          5. relrep_ridge @ N=512
          6. zca_blockridge @ N=512
    """
    # Indices in 0..255 that are valid in tr_idx (exact repeat-pass anchors)
    rep_pos = [p for p, i in enumerate(tr_idx) if i < 256]
    # Note X_px1 and X_px2 correspond to nw_idx inside 0..255! Let's align directly using len(X_px1)
    n_rep = min(len(X_px1), len(X_bz1)) if mode == "multi" else len(X_px1)
    # Build exact conformer-averaged X for the repeat anchors
    X_px_avg_tr = 0.5 * (X_px1[:n_rep] + X_px2[:n_rep])
    # Corresponding indices in mols are tr_idx[:n_rep] (since ok mask is identical for first 256!)
    # Verify via exact match to X_px[tr_idx[:n_rep]]
    sub256 = tr_idx[:n_rep]
    mu_y = Y_vae[sub256].mean(0, keepdim=True)

    # 1) Plain Ridge on conformer-averaged 256 anchors (exact 512 forward passes)
    t0 = time.time()
    X_px_avg_z, mu_a, sd_a = zscore_fit_apply(X_px_avg_tr, X_px_avg_tr)
    X_px_te_z = (X_px[te_idx] - mu_a) / sd_a
    if mode == "multi":
        X_bz_avg_tr = 0.5 * (X_bz1[:n_rep] + X_bz2[:n_rep])
        X_bz_avg_z, mu_ba, sd_ba = zscore_fit_apply(X_bz_avg_tr, X_bz_avg_tr)
        X_bz_te_z = (X_bz[te_idx] - mu_ba) / sd_ba
        X_avg_tr = torch.cat([X_px_avg_z / (X_px.shape[1] ** 0.5), X_bz_avg_z / (X_bz.shape[1] ** 0.5)], dim=1)
        X_avg_te = torch.cat([X_px_te_z / (X_px.shape[1] ** 0.5), X_bz_te_z / (X_bz.shape[1] ** 0.5)], dim=1)
    else:
        X_avg_tr, X_avg_te = X_px_avg_z, X_px_te_z

    M_avg = maps.fit_ridge(X_avg_tr, Y_vae[sub256])
    yh_avg = M_avg(X_avg_te).float()
    ep_avg = eval_pred(yh_avg, Y_vae[te_idx], mu_y)
    dc_avg = eval_greedy_decode(vae, vocab, max_len, yh_avg, gt_te_smis, mfg)
    res_avg = {**ep_avg, **dc_avg, "n_anchors": int(n_rep), "total_passes": int(2 * n_rep), "fit_s": round(time.time() - t0, 3)}

    # 2) irp_nw_blockridge & irp_nw_br_rbf on those exact n_rep repeat anchors (exact 512 forward passes!)
    t0 = time.time()
    st_p = stats_from_noise_cov(X_px[sub256], X_px1[:n_rep], X_px2[:n_rep], eta=0.85)
    Wp, _ = st_p.whitener(0.10)
    Zp_tr = F.normalize(((X_px[sub256].to(maps.DT) - st_p.mu) @ Wp).float(), dim=1)
    Zp_te = F.normalize(((X_px[te_idx].to(maps.DT) - st_p.mu) @ Wp).float(), dim=1)
    if mode == "multi":
        st_b = stats_from_noise_cov(X_bz[sub256], X_bz1[:n_rep], X_bz2[:n_rep], eta=1.00)
        Wb, _ = st_b.whitener(0.10)
        Zb_tr = F.normalize(((X_bz[sub256].to(maps.DT) - st_b.mu) @ Wb).float(), dim=1)
        Zb_te = F.normalize(((X_bz[te_idx].to(maps.DT) - st_b.mu) @ Wb).float(), dim=1)
        M_nw = maps.BlockRidge([Zp_tr, Zb_tr], Y_vae[sub256], rescale=False)
        yh_nw = M_nw([Zp_te, Zb_te]).float()
        U_tr, U_te = torch.cat([Zp_tr, Zb_tr], dim=1), torch.cat([Zp_te, Zb_te], dim=1)
    else:
        M_nw = maps.fit_wridge(Zp_tr, Y_vae[sub256], maps.Stats(Zp_tr), maps.Stats(Y_vae[sub256]), gamma=0.10)
        yh_nw = M_nw(Zp_te).float()
        U_tr, U_te = Zp_tr, Zp_te
    t_nw = time.time() - t0
    res_nw = {**eval_pred(yh_nw, Y_vae[te_idx], mu_y), **eval_greedy_decode(vae, vocab, max_len, yh_nw, gt_te_smis, mfg), "n_anchors": int(n_rep), "total_passes": int(2 * n_rep), "fit_s": round(t_nw, 3)}

    fn_rbf = fit_rbf_callable(U_tr, Y_vae[sub256])
    yh_nwr = 0.5 * yh_nw + 0.5 * fn_rbf(U_te)
    res_nwr = {**eval_pred(yh_nwr, Y_vae[te_idx], mu_y), **eval_greedy_decode(vae, vocab, max_len, yh_nwr, gt_te_smis, mfg), "n_anchors": int(n_rep), "total_passes": int(2 * n_rep), "fit_s": round(time.time() - t0, 3)}

    return {
        "n256x2_plain_ridge_conformer_avg": res_avg,
        "n256x2_irp_nw_blockridge": res_nw,
        "n256x2_irp_nw_br_rbf": res_nwr,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["single", "multi"], required=True)
    ap.add_argument("--targets", nargs="+", required=True)
    args = ap.parse_args()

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

    for tgt in args.targets:
        t0 = time.time()
        print(f"\n================ PUB PART 1 ALIGNMENT [{args.mode.upper()} | {tgt.upper()}] ================", flush=True)
        px_main = np.load(ROOT / f"data/protenix_base_{tgt}_main.npz")
        px_n2 = np.load(ROOT / f"data/protenix_base_{tgt}_noise2.npz")
        ok = px_main["ok"][:n_mols].copy()
        if args.mode == "multi":
            bz_main = np.load(ROOT / f"data/boltz2_{tgt}_main.npz")
            bz_n2 = np.load(ROOT / f"data/boltz2_{tgt}_noise2.npz")
            ok = ok & bz_main["ok"][:n_mols]
        tr_idx = np.array([i for i in range(1536) if ok[i]])
        te_idx = np.array([i for i in range(1536, n_mols) if ok[i]])
        gt_te_smis = [mols[i]["smiles"] for i in te_idx]

        X_px, X_px1, X_px2, _ = build_views(px_main, px_n2, n_mols, tr_idx, ok)
        if args.mode == "multi":
            X_bz, X_bz1, X_bz2, _ = build_views(bz_main, bz_n2, n_mols, tr_idx, ok)
        else:
            X_bz = X_bz1 = X_bz2 = None

        # 1) N = 128, 256, 512 (3 random draws each: seeds 0, 1, 2!)
        scaling = {}
        for n_anc in (128, 256, 512):
            draws = []
            for d_seed in (0, 1, 2):
                rng = np.random.default_rng(1000 * n_anc + d_seed)
                sub = np.sort(rng.choice(tr_idx, size=n_anc, replace=False))
                # Decode on draw 0 for speed + full metrics; R@1/FVE/cos on all 3 draws! (Wait: decoding 512 mols takes ~0.8s on 8 cores, so decode ALL 3 draws!)
                res_d = fit_and_eval_all_bridges(
                    args.mode, X_px, X_px1, X_px2, X_bz, X_bz1, X_bz2, Y_vae,
                    sub, te_idx, gt_te_smis, vae, vocab, max_len, mfg,
                    include_neural=True, do_decode=True, seed=42 + d_seed,
                )
                draws.append(res_d)
            # Aggregate mean +/- sd across 3 draws
            agg = {}
            for mname in draws[0]:
                agg[mname] = {
                    "r1_mean": round(float(np.mean([d[mname]["r1"] for d in draws])), 2),
                    "r1_sd": round(float(np.std([d[mname]["r1"] for d in draws], ddof=1)), 2),
                    "fve_mean": round(float(np.mean([d[mname]["fve"] for d in draws])), 4),
                    "fve_sd": round(float(np.std([d[mname]["fve"] for d in draws], ddof=1)), 4),
                    "cos_mean": round(float(np.mean([d[mname]["cos"] for d in draws])), 4),
                    "dectan_mean": round(float(np.mean([d[mname]["dec_tan_mean"] for d in draws])), 4),
                    "dectan_sd": round(float(np.std([d[mname]["dec_tan_mean"] for d in draws], ddof=1)), 4),
                    "exact_mean": round(float(np.mean([d[mname]["exact_n"] for d in draws])), 2),
                    "fit_s_mean": round(float(np.mean([d[mname]["fit_s"] for d in draws])), 3),
                }
            scaling[f"N{n_anc}"] = {"agg": agg, "draws": draws}
            print(f"  [{tgt.upper()} N={n_anc:3d} 3-draw avg] NW_BR={agg['irp_nw_blockridge']['r1_mean']}%/{agg['irp_nw_blockridge']['dectan_mean']} | NW_RBF={agg['irp_nw_br_rbf']['r1_mean']}%/{agg['irp_nw_br_rbf']['dectan_mean']} | ZCA={agg['zca_blockridge']['r1_mean']}%/{agg['zca_blockridge']['dectan_mean']} | Ridge={agg['plain_ridge']['r1_mean']}%/{agg['plain_ridge']['dectan_mean']} | RelRep={agg['relrep_ridge']['r1_mean']}%/{agg['relrep_ridge']['dectan_mean']} | CFM={agg['flow_matching']['r1_mean']}%", flush=True)

        # 2) Equal-Compute 512-pass repeat check
        eq_comp = eval_equal_compute_512_passes(args.mode, X_px, X_px1, X_px2, X_bz, X_bz1, X_bz2, Y_vae, tr_idx, te_idx, gt_te_smis, vae, vocab, max_len, mfg)
        print(
            f"  [{tgt.upper()} EqCompute 512 passes] N256x2_NW_RBF={eq_comp['n256x2_irp_nw_br_rbf']['r1']}%/FVE={eq_comp['n256x2_irp_nw_br_rbf']['fve']:+.3f}/DT={eq_comp['n256x2_irp_nw_br_rbf']['dec_tan_mean']} "
            f"| N256x2_RidgeAvg={eq_comp['n256x2_plain_ridge_conformer_avg']['r1']}%/FVE={eq_comp['n256x2_plain_ridge_conformer_avg']['fve']:+.3f}/DT={eq_comp['n256x2_plain_ridge_conformer_avg']['dec_tan_mean']} "
            f"| N512x1_Ridge={scaling['N512']['agg']['plain_ridge']['r1_mean']}%/FVE={scaling['N512']['agg']['plain_ridge']['fve_mean']:+.3f}/DT={scaling['N512']['agg']['plain_ridge']['dectan_mean']}",
            flush=True,
        )

        # 3) Full N = 1,536
        full_res = fit_and_eval_all_bridges(
            args.mode, X_px, X_px1, X_px2, X_bz, X_bz1, X_bz2, Y_vae,
            tr_idx, te_idx, gt_te_smis, vae, vocab, max_len, mfg,
            include_neural=True, do_decode=True, seed=42,
        )
        print(f"  [{tgt.upper()} N=1536 FULL]", flush=True)
        for mname, mr in full_res.items():
            print(
                f"    {mname:24s} | R@1={mr['r1']:6.2f}% FVE={mr['fve']:+.4f} DecTan={mr['dec_tan_mean']:.4f} "
                f"Ex={mr['exact_n']:2d}/512 | fit={mr['fit_s']:.2f}s e2e={mr['e2e_s']:.2f}s",
                flush=True,
            )

        out_p = ROOT / f"results/pub_part1_align_{args.mode}_{tgt}.json"
        out_p.write_text(json.dumps({
            "mode": args.mode,
            "target": tgt,
            "n_train": len(tr_idx),
            "n_test": len(te_idx),
            "elapsed_s": round(time.time() - t0, 1),
            "scaling_3draws": scaling,
            "equal_compute_512_passes": eq_comp,
            "full_1536": full_res,
        }, indent=2) + "\n")
        print(f"Saved {out_p} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()

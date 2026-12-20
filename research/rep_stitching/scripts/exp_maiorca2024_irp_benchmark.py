"""Benchmark True Published Maiorca et al. (ICLR 2024) IRP (NO Ridge):
  - maiorca2024_irp_pinv_raw:    r(x) = cos(x, Ax) -> y = mu_y + r(x) @ pinv(Ay^T)
  - maiorca2024_irp_pinv:        r(x) = cos(x, Ax) -> y = mu_y + rad_y * norm(r(x) @ pinv(Ay^T))
  - maiorca2024_irp_cosmatch:    direct cosine-matching min_y ||cos(y, Ay) - cos(x, Ax)||^2 (NO Ridge)
Compared head-to-head against:
  - relrep_ridge_hybrid (explicitly labeled as our RelRep + Ridge hybrid, NOT published Moschella 2023)
  - irp_nw_blockridge / irp_nw_br_rbf

Evaluates:
  1. Part 1 Alignment & Zero-Gallery Reconstruction across ALL 8 single-model + ALL 4 multi-model targets
     at N = 128, 256, 512 (3 draws each) and N = 1,536!
  2. Part 2 Unfiltered 32-mol Generation (GNINA Vina + CNN + PAINS + Brenk + QED + SA + blind top-5 panel)
     for BOTH maiorca2024_irp_pinv and maiorca2024_irp_cosmatch across ALL 8 single + 4 multi targets
     using exact matched neutral inputs (VAE-v3-Broad, GP-UCB, zero Boltz-2, 0% anchor mem)!
"""
import json, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, "/work3/s224177/stitching_mol_20261219")
sys.path.insert(0, "/work3/s224177/stitching_mol_20261219/pydeps")
sys.path.insert(0, "/work3/s224177/stitching_mol_20261219/scripts")

import numpy as np, torch
import torch.nn.functional as F
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import Descriptors, FilterCatalog, QED, rdFingerprintGenerator
from rdkit.Contrib.SA_Score import sascorer

from dock_pilot1_vina import dock_one
from exp_nw_normrestore_anticollapse import decode_lc16, load_vae, optimize_anticollapse_gp
from ks import maps
from pilot1_multitarget_v3_eval import eval_greedy_decode
from pilot1_stitch_eval import stats_from_noise_cov
from pilot12_boltz2_multimodel_cpu import build_views, eval_pred
from pilot4_boltz2_guided_embed_opt import DifferentiableRBFGP
from pub_bench_bridges import fit_maiorca2024_irp_cosmatch, fit_maiorca2024_irp_pinv, fit_relative_reps

RDLogger.DisableLog("rdApp.*")
ROOT = Path("/work3/s224177/stitching_mol_20261219")


def build_filters():
    p_params = FilterCatalog.FilterCatalogParams()
    p_params.AddCatalog(FilterCatalog.FilterCatalogParams.FilterCatalogs.PAINS)
    b_params = FilterCatalog.FilterCatalogParams()
    b_params.AddCatalog(FilterCatalog.FilterCatalogParams.FilterCatalogs.BRENK)
    return FilterCatalog.FilterCatalog(p_params), FilterCatalog.FilterCatalog(b_params)


def _dock_cnn_worker(t_s):
    target, smi = t_s
    try:
        return smi, dock_one((0, smi, target, "rescore"))
    except Exception:
        return smi, {"ok": False}


def eval_scaling_and_full(X_all, Y_all, tr_idx, te_idx, gt_smis, vae, vocab, max_len, mfg):
    mu_t = Y_all[tr_idx].mean(0, keepdim=True)
    # Standardize source cleanly (matches Raw space in pub_bench_part1_alignment.py)
    mu_x = X_all[tr_idx].mean(0, keepdim=True)
    sd_x = X_all[tr_idx].std(0, keepdim=True).clamp_min(1e-5)
    Xs = (X_all - mu_x) / sd_x

    out = {"scaling": {}, "full_1536": {}}
    # Scaling curve at N=128, 256, 512 (3 draws each)
    for N in (128, 256, 512):
        per_m = {m: [] for m in ("maiorca2024_irp_pinv_raw", "maiorca2024_irp_pinv", "maiorca2024_irp_cosmatch", "relrep_ridge_hybrid")}
        for draw in range(3):
            rng = np.random.default_rng(1000 + N * 10 + draw)
            sub = tr_idx[rng.choice(len(tr_idx), size=min(N, len(tr_idx)), replace=False)]
            Xtr, Ytr = Xs[sub], Y_all[sub]
            Xte, Yte = Xs[te_idx], Y_all[te_idx]
            mu_s = Ytr.mean(0, keepdim=True)
            for name, fn in [
                ("maiorca2024_irp_pinv_raw", fit_maiorca2024_irp_pinv(Xtr, Ytr, restore_norm=False)),
                ("maiorca2024_irp_pinv", fit_maiorca2024_irp_pinv(Xtr, Ytr, restore_norm=True)),
                ("maiorca2024_irp_cosmatch", fit_maiorca2024_irp_cosmatch(Xtr, Ytr, steps=80, lr=0.08)),
                ("relrep_ridge_hybrid", fit_relative_reps(Xtr, Ytr)),
            ]:
                Yh = fn(Xte)
                per_m[name].append(eval_pred(Yh, Yte, mu_s))
        out["scaling"][str(N)] = {
            m: {k: round(float(np.mean([d[k] for d in lst])), 4) for k in ("r1", "fve", "cos")}
            for m, lst in per_m.items()
        }

    # Full N=1536 with zero-gallery greedy decode!
    Xtr, Ytr = Xs[tr_idx], Y_all[tr_idx]
    Xte, Yte = Xs[te_idx], Y_all[te_idx]
    true_norm = float(Ytr.norm(dim=1).mean().item())
    fitted = {}
    for name, maker in [
        ("maiorca2024_irp_pinv_raw", lambda: fit_maiorca2024_irp_pinv(Xtr, Ytr, restore_norm=False)),
        ("maiorca2024_irp_pinv", lambda: fit_maiorca2024_irp_pinv(Xtr, Ytr, restore_norm=True)),
        ("maiorca2024_irp_cosmatch", lambda: fit_maiorca2024_irp_cosmatch(Xtr, Ytr, steps=120, lr=0.08)),
        ("relrep_ridge_hybrid", lambda: fit_relative_reps(Xtr, Ytr)),
    ]:
        tf0 = time.time()
        fn = maker()
        fit_s = round(time.time() - tf0, 2)
        Yh = fn(Xte)
        mp = eval_pred(Yh, Yte, mu_t)
        dec = eval_greedy_decode(vae, vocab, max_len, Yh, gt_smis, mfg)
        norm_ratio = round(float(Yh.norm(dim=1).mean().item()) / (true_norm + 1e-8), 3)
        out["full_1536"][name] = {**mp, **dec, "norm_ratio": norm_ratio, "fit_s": fit_s}
        fitted[name] = fn
    return out, Xs, fitted


def main():
    t0 = time.time()
    torch.set_num_threads(8)
    mols = json.loads((ROOT / "data/pilot1_molecules.json").read_text())
    n_mols = len(mols)
    all_smis = [Chem.MolToSmiles(Chem.MolFromSmiles(m["smiles"]), canonical=True, isomericSmiles=False) for m in mols]
    mfg = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    pains_cat, brenk_cat = build_filters()
    vae, vocab, tok2id, max_len, Y_all = load_vae("selfies_vae_chem_v3_broad_z192.pt", mols)

    single_tgts = ["brd4", "2p15", "3zme", "2iok", "3a2i", "4zzn", "2v3d", "5l2m"]
    multi_tgts = ["brd4", "2p15", "3zme", "4zzn"]
    res = {"single": {}, "multi": {}}

    for mode, tgts in [("single", single_tgts), ("multi", multi_tgts)]:
        for tgt in tgts:
            px_main = np.load(ROOT / f"data/protenix_base_{tgt}_main.npz")
            px_n2 = np.load(ROOT / f"data/protenix_base_{tgt}_noise2.npz")
            ok = px_main["ok"][:n_mols].copy()
            if mode == "multi":
                bz_main = np.load(ROOT / f"data/boltz2_{tgt}_main.npz")
                bz_n2 = np.load(ROOT / f"data/boltz2_{tgt}_noise2.npz")
                ok = ok & bz_main["ok"][:n_mols]
            tr_idx = np.array([i for i in range(1536) if ok[i]])
            te_idx = np.array([i for i in range(1536, n_mols) if ok[i]])
            gt_smis = [all_smis[i] for i in te_idx]
            exclude_smis = set(all_smis[i] for i in tr_idx)

            X_px, _, _, _ = build_views(px_main, px_n2, n_mols, tr_idx, ok)
            if mode == "multi":
                X_bz, _, _, _ = build_views(bz_main, bz_n2, n_mols, tr_idx, ok)
                X_all = torch.cat([X_px, X_bz], dim=1)
            else:
                X_all = X_px

            p1, Xs, fitted = eval_scaling_and_full(X_all, Y_all, tr_idx, te_idx, gt_smis, vae, vocab, max_len, mfg)
            for mn in ("maiorca2024_irp_pinv_raw", "maiorca2024_irp_pinv", "maiorca2024_irp_cosmatch", "relrep_ridge_hybrid"):
                r = p1["full_1536"][mn]
                print(f"[{mode:6s} {tgt.upper():4s} | {mn:24s}] R@1={r['r1']:6.2f}% FVE={r['fve']:+.4f} cos={r['cos']:.3f} norm={r['norm_ratio']:.2f} DecTan={r['dec_tan_mean']:.4f} Exact={r['exact_n']}", flush=True)

            # Part 2: Generate 32 zero-Boltz-2 candidates + blind top-5 panel for BOTH Maiorca-2024 IRP methods!
            vina_rows = {r["idx"]: r for r in json.loads((ROOT / f"data/pilot1_vina_{tgt}.json").read_text())}
            px_c = np.asarray(px_main["contact_prob"][:n_mols], dtype=np.float64)[tr_idx]
            v_tr = np.array([float(vina_rows[int(i)]["vina"]) if int(i) in vina_rows and vina_rows[int(i)].get("ok") else -6.0 for i in tr_idx])
            q_tr = np.array([float(mols[int(i)]["qed"]) for i in tr_idx])
            def zs(a): return (a - a.mean()) / (a.std() + 1e-8)
            if mode == "multi":
                bz_c = np.asarray(bz_main["pocket_contact_mean"][:n_mols], dtype=np.float64)[tr_idx]
                y_obj = torch.tensor(0.30 * zs(px_c) + 0.30 * zs(bz_c) - 0.50 * zs(v_tr) + 0.25 * zs(q_tr), dtype=torch.float32)
            else:
                y_obj = torch.tensor(0.50 * zs(px_c) - 0.50 * zs(v_tr) + 0.25 * zs(q_tr), dtype=torch.float32)

            X_tr_n = F.normalize(Xs[tr_idx], dim=1)
            gp = DifferentiableRBFGP(X_tr_n, y_obj)
            torch.manual_seed(17)
            U_opt = optimize_anticollapse_gp(X_tr_n, gp, y_obj, n_pts=32, n_steps=75, lr=0.035, beta=0.5)
            # Match scale of standardized Xs[tr_idx] before calling Maiorca functions (cosine invariant, clean anyway)
            U_opt_s = U_opt * float(Xs[tr_idx].norm(dim=1).mean().item())

            arms_smis = {}
            for mn in ("maiorca2024_irp_pinv", "maiorca2024_irp_cosmatch"):
                Zq = fitted[mn](U_opt_s)
                arms_smis[mn] = decode_lc16(vae, vocab, tok2id, max_len, Zq, exclude_smis)

            all_u = list(dict.fromkeys(s for sl in arms_smis.values() for s in sl))
            dock_map = {}
            with ProcessPoolExecutor(max_workers=8) as ex:
                for smi, dres in ex.map(_dock_cnn_worker, [(tgt, s) for s in all_u]):
                    if dres.get("ok"):
                        dock_map[smi] = dres

            panel = []
            gen_stats = {}
            for mn, sl in arms_smis.items():
                scored = []
                p_clean, b_clean, pb_clean = 0, 0, 0
                for s in sl:
                    m = Chem.MolFromSmiles(s)
                    if m is None:
                        continue
                    has_p = pains_cat.HasMatch(m)
                    has_b = brenk_cat.HasMatch(m)
                    if not has_p: p_clean += 1
                    if not has_b: b_clean += 1
                    if (not has_p) and (not has_b): pb_clean += 1
                    if s not in dock_map:
                        continue
                    dr = dock_map[s]
                    q = float(QED.qed(m))
                    sa = float(sascorer.calculateScore(m))
                    mw = float(Descriptors.MolWt(m))
                    scored.append({
                        "arm": mn, "smiles": s, "vina": round(float(dr["vina"]), 3),
                        "cnn_score": round(float(dr["cnn_score"]), 4) if dr.get("cnn_score") is not None else None,
                        "cnn_aff": round(float(dr["cnn_aff"]), 3) if dr.get("cnn_aff") is not None else None,
                        "qed": round(q, 3), "sa": round(sa, 3), "mw": round(mw, 1),
                        "pains_free": not has_p, "brenk_free": not has_b,
                        "rank_sc": -float(dr["vina"]) + 1.8 * q - 0.5 * sa,
                    })
                scored.sort(key=lambda x: -x["rank_sc"])
                picked, pfps = [], []
                for c in scored:
                    fp = mfg.GetFingerprint(Chem.MolFromSmiles(c["smiles"]))
                    if all(DataStructs.TanimotoSimilarity(fp, pf) < 0.70 for pf in pfps):
                        picked.append(c); pfps.append(fp)
                    if len(picked) == 5:
                        break
                for j, c in enumerate(picked):
                    c["label"] = f"m24_{mode}_{tgt}_{mn}_{j}"
                    panel.append(c)
                n_s = max(1, len(sl))
                gen_stats[mn] = {
                    "n_uniq": len(sl),
                    "pains_free_pct": round(100.0 * p_clean / n_s, 1),
                    "brenk_free_pct": round(100.0 * b_clean / n_s, 1),
                    "pains_brenk_free_pct": round(100.0 * pb_clean / n_s, 1),
                    "unfilt_vina_mean": round(float(np.mean([c["vina"] for c in scored])), 2) if scored else None,
                    "unfilt_cnn_mean": round(float(np.mean([c["cnn_score"] for c in scored if c["cnn_score"] is not None])), 3) if scored else None,
                    "top5_vina_mean": round(float(np.mean([c["vina"] for c in picked])), 2) if picked else None,
                    "top5_cnn_mean": round(float(np.mean([c["cnn_score"] for c in picked if c["cnn_score"] is not None])), 3) if picked else None,
                }
            (ROOT / f"data/pub_panel_maiorca2024_{mode}_{tgt}.json").write_text(json.dumps(panel, indent=2) + "\n")
            res[mode][tgt] = {"part1": p1, "part2_gen": gen_stats}

    out_p = ROOT / "results/exp_maiorca2024_irp_8protein.json"
    out_p.write_text(json.dumps({"elapsed_s": round(time.time() - t0, 1), "note": "True published Maiorca et al. (ICLR 2024) IRP without Ridge vs our RelRep+Ridge hybrid", "results": res}, indent=2) + "\n")
    print(f"Saved {out_p} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()

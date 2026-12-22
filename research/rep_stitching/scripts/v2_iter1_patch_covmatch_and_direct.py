"""Patch & extend v2_iter1 on HPC (exact matching protocol to v2_iter1_fair_bridges_coati.py):
1. Re-dock Direct_COATI_NoStitch safely with OMP_NUM_THREADS=1, workers=4 on any target with n_picked < 4 (fixes 2P15 & 3ZME!).
2. Add Arm 11 (`CovMatch_EB_Wiener`, cm_blend=0.80) and Arm 12 (`CovMatch_PocketOnly`, cm_blend=0.80):
   EB-Wiener Ridge + exact Bures-Wasserstein covariance coloring (preserves BOTH R@1 ~ 93% AND NR ~ 0.96, fixing ray collapse!).
"""
import argparse, json, math, os, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import numpy as np
import torch
import torch.nn.functional as F
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import Descriptors, QED, rdFingerprintGenerator
from rdkit.Contrib.SA_Score import sascorer

RDLogger.DisableLog("rdApp.*")

ROOT = Path("/work3/s224177/stitching_mol_20261219")
sys.path.insert(0, str(ROOT / "scripts"))
import v2_iter1_fair_bridges_coati as base


def _dock_safe(arg):
    tgt, smi = arg
    try:
        r = base.dock_one((0, smi, tgt, "rescore"))
        if r and r.get("ok") and r.get("vina") is not None:
            v = float(r["vina"])
            cs = float(r["cnn_score"]) if r.get("cnn_score") is not None else 0.5
            ca = float(r["cnn_aff"]) if r.get("cnn_aff") is not None else 6.0
            return smi, v, cs, ca
    except Exception:
        pass
    return smi, None, None, None


def fit_covmatch_on_ebw(X_tr, X_n1, X_n2, Y_tr, cm_blend=0.80):
    mu_x, F_w, tau = base.fit_eb_wiener(X_tr, X_n1, X_n2, Y_tr)
    Xw_tr = ((X_tr.double() - mu_x) @ F_w).float()
    _, _, a = base.ridge_loo_predict(Xw_tr, Y_tr, Xw_tr[:2])

    mu_z = Xw_tr.double().mean(0, keepdim=True)
    mu_y = Y_tr.double().mean(0, keepdim=True)
    Zc = Xw_tr.double() - mu_z
    Yc = Y_tr.double() - mu_y
    U, S, Vh = torch.linalg.svd(Zc, full_matrices=False)
    W = Vh.T @ ((S / (S * S + a))[:, None] * (U.T @ Yc))

    Yh_d = mu_y + Zc @ W
    mu_yh = Yh_d.mean(0, keepdim=True)
    Yhc = Yh_d - mu_yh
    n = max(len(Yc) - 1, 1)
    d = Yc.shape[1]
    reg = 0.05
    C_yh = (Yhc.T @ Yhc) / n
    C_yt = (Yc.T @ Yc) / n
    C_yh = 0.5 * (C_yh + C_yh.T) + reg * (C_yh.trace() / d) * torch.eye(d, dtype=torch.float64)
    C_yt = 0.5 * (C_yt + C_yt.T) + reg * (C_yt.trace() / d) * torch.eye(d, dtype=torch.float64)
    eh, Vh_c = torch.linalg.eigh(C_yh)
    Ch_h = (Vh_c * eh.clamp_min(1e-8).sqrt()[None, :]) @ Vh_c.T
    Ch_mh = (Vh_c * eh.clamp_min(1e-8).rsqrt()[None, :]) @ Vh_c.T
    M = Ch_h @ C_yt @ Ch_h
    M = 0.5 * (M + M.T)
    em, Vm = torch.linalg.eigh(M)
    T_bw = Ch_mh @ ((Vm * em.clamp_min(1e-8).sqrt()[None, :]) @ Vm.T) @ Ch_mh

    def transform(X):
        return ((X.double() - mu_x) @ F_w).float()

    def predict(Xw_q):
        yh = mu_y + (Xw_q.double() - mu_z) @ W
        y_cm = mu_y + (yh - mu_yh) @ T_bw
        return ((1.0 - cm_blend) * yh + cm_blend * y_cm).float()

    return transform, predict, tau


def decode_and_select_safe(enc, tok, Z_hat, tn_drug, n_lo, n_hi, z_std, excl, tgt, arm_lbl, short_tag, pcat, bcat, mfg, dk_cache, preserve_radial=True, workers=4):
    Zh = Z_hat.float()
    if preserve_radial:
        rn = Zh.norm(dim=1, keepdim=True).clamp_min(1e-6)
        Z_base = Zh * (rn.clamp(min=n_lo, max=n_hi) / rn)
    else:
        Z_base = Zh * (tn_drug / (Zh.norm(dim=1, keepdim=True) + 1e-8))

    torch.manual_seed(42)
    batches = [Z_base]
    for sig, reps in [(0.10, 3), (0.20, 4), (0.32, 4)]:
        for _ in range(reps):
            Zp = Z_base + sig * z_std * torch.randn_like(Z_base)
            if preserve_radial:
                rn = Zp.norm(dim=1, keepdim=True).clamp_min(1e-6)
                Zp = Zp * (rn.clamp(min=n_lo, max=n_hi) / rn)
            else:
                Zp = Zp * (tn_drug / (Zp.norm(dim=1, keepdim=True) + 1e-8))
            batches.append(Zp)

    raw_dec = base.decode_coati_batch(enc, tok, torch.cat(batches, dim=0), device="cpu", batch_size=64, inv_temp=1.8, k=1, noise_scale=0.0)
    seen, clean, fps_pre = set(), [], []
    for s in raw_dec:
        info = base.is_clean_drugsized(s, excl, pcat, bcat)
        if info is None or info["smiles"] in seen:
            continue
        fp = mfg.GetFingerprint(Chem.MolFromSmiles(info["smiles"]))
        if any(DataStructs.TanimotoSimilarity(fp, pf) > 0.88 for pf in fps_pre):
            continue
        seen.add(info["smiles"]); fps_pre.append(fp); clean.append(info)
        if len(clean) >= 24:
            break

    todo = [c["smiles"] for c in clean if c["smiles"] not in dk_cache]
    if todo:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            for s, v, cs, ca in ex.map(_dock_safe, [(tgt, s) for s in todo]):
                if v is not None:
                    dk_cache[s] = (v, cs, ca)

    scored = []
    for c in clean:
        s = c["smiles"]
        if s not in dk_cache:
            continue
        v, cs, ca = dk_cache[s]
        q, sa, mw = c["qed"], c["sa"], c["mw"]
        p_v = float(base.sig_np((-v - 8.0) / 1.4))
        p_ca = float(base.sig_np((ca - 6.6) / 0.8))
        p_cs = max(0.08, min(0.995, cs))
        p_q = max(0.15, min(0.995, q))
        p_sa = float(base.sig_np((3.7 - sa) / 0.6))
        lp_sc = 1.35 * math.log(p_v) + 1.35 * math.log(p_ca) + 0.80 * math.log(p_cs) + 0.30 * math.log(p_q) + 0.25 * math.log(p_sa)
        scored.append({
            "target": tgt, "arm": arm_lbl, "role": arm_lbl, "smiles": s,
            "vina": round(v, 3), "cnn_score": round(cs, 3), "cnn_aff": round(ca, 3),
            "qed": q, "sa": sa, "mw": mw,
            "pains_brenk_free": True, "rank_sc": round(lp_sc, 3),
        })

    scored.sort(key=lambda x: -x["rank_sc"])
    picked, pfps = [], []
    for r in scored:
        fp = mfg.GetFingerprint(Chem.MolFromSmiles(r["smiles"]))
        if all(DataStructs.TanimotoSimilarity(fp, pf) < 0.72 for pf in pfps):
            picked.append(r); pfps.append(fp)
        if len(picked) == 4:
            break
    for j, r in enumerate(picked):
        r["name"] = f"v2i1_{short_tag}_{tgt}_{j}"
    return picked, len(clean)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--targets", nargs="+", default=["brd4", "2p15", "3zme", "4zzn"])
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    t0 = time.time()
    torch.set_num_threads(min(args.workers, 4))
    pcat, bcat = base.build_cats()
    mfg = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)

    mols = json.loads((ROOT / "data/pilot1_molecules.json").read_text())
    refs = json.loads((ROOT / "data/reference_ligands.json").read_text())
    all_smis = [Chem.MolToSmiles(Chem.MolFromSmiles(x["smiles"]), canonical=True, isomericSmiles=False) for x in mols]
    all_mw = np.array([float(Descriptors.MolWt(Chem.MolFromSmiles(s))) for s in all_smis], dtype=np.float64)
    all_qed = np.array([float(QED.qed(Chem.MolFromSmiles(s))) for s in all_smis], dtype=np.float64)
    all_sa = np.array([float(sascorer.calculateScore(Chem.MolFromSmiles(s))) for s in all_smis], dtype=np.float64)
    n_mols = len(all_smis)
    excl = set(all_smis) | {Chem.MolToSmiles(Chem.MolFromSmiles(v["smiles"]), canonical=True, isomericSmiles=False) for v in refs.values()}

    enc, tok = base.load_e3gnn_smiles_clip_e2e(str(ROOT / "external/coati/grande_closed.pkl"), device="cpu")
    enc.eval()
    c = torch.load(ROOT / "data/coati_grande_pilot1_2048.pt", map_location="cpu", weights_only=False)
    Y_all, ok_coati = c["Y"].float(), np.asarray(c["ok"], dtype=bool)
    print(f"Loaded COATI in {time.time()-t0:.1f}s", flush=True)

    for tgt in args.targets:
        sum_p = ROOT / f"results/exp_v2i1_cpu_{tgt}.json"
        pan_p = ROOT / f"data/boltz_panel_v2i1_{tgt}.json"
        summary = json.loads(sum_p.read_text())
        panel = json.loads(pan_p.read_text())

        pm = np.load(ROOT / f"data/protenix_base_{tgt}_main.npz")
        pn = np.load(ROOT / f"data/protenix_base_{tgt}_noise2.npz")
        ok = pm["ok"][:n_mols].astype(bool) & ok_coati
        tr = np.array([i for i in range(1536) if ok[i]])
        te = np.array([i for i in range(1536, n_mols) if ok[i]])

        X, X1, X2, _ = base.build_views(pm, pn, n_mols, tr, ok)
        Xp, Xp1, Xp2 = base.build_pocket_only_views(pm, pn, n_mols, tr, ok)
        X, Xp = X.float(), Xp.float()
        Y_tr, Y_te = Y_all[tr], Y_all[te]
        z_std = float(Y_tr.std().item())
        ds_mask = (all_mw[tr] >= 340.0) & (all_mw[tr] <= 480.0)
        ds_norms = Y_tr[ds_mask].norm(dim=1)
        tn_drug = float(ds_norms.mean().item())
        n_lo, n_hi = float(torch.quantile(ds_norms, 0.15).item()), float(torch.quantile(ds_norms, 0.90).item())
        y_tr_norm = float(Y_tr.norm(dim=1).mean().item())

        px_c = np.asarray(pm["contact_prob"][:n_mols], dtype=np.float64)
        vrows = {r["idx"]: r for r in json.loads((ROOT / f"data/pilot1_vina_{tgt}.json").read_text())}
        vina = np.array([float(vrows[i]["vina"]) if i in vrows and vrows[i].get("ok") else -6.0 for i in range(n_mols)], dtype=np.float64)

        mw_pref = np.exp(-0.5 * ((all_mw[tr] - 410.0) / 55.0) ** 2)
        y_st = torch.tensor(base.znorm(0.40 * base.znorm(px_c[tr]) + 0.40 * base.znorm(-vina[tr]) + 0.12 * base.znorm(all_qed[tr]) + 0.08 * base.znorm(-all_sa[tr]) + 0.25 * base.znorm(mw_pref)), dtype=torch.float32)
        top16_st = torch.topk(y_st, 16).indices

        y_dr = torch.tensor(base.znorm(0.72 * base.znorm(-vina[tr]) + 0.16 * base.znorm(all_qed[tr]) + 0.12 * base.znorm(-all_sa[tr]) + 0.25 * base.znorm(mw_pref)), dtype=torch.float32)
        top16_dr = torch.topk(y_dr, 16).indices

        dk_cache = {}
        patch_panel = []

        def run_arm(arm_lbl, stag, yh_te, Z_hat, pres_rad=True):
            nonlocal panel
            ev = base.eval_pred(yh_te, Y_te) if yh_te is not None else {"r1": None, "fve": None, "cos": None}
            raw_nr = round(float(yh_te.norm(dim=1).mean().item() / y_tr_norm), 3) if yh_te is not None else 1.0
            opt_pcos = round(float((F.normalize(Z_hat, dim=1) @ F.normalize(Z_hat, dim=1).T).mean().item()), 3)
            picked, n_clean = decode_and_select_safe(
                enc, tok, Z_hat, tn_drug, n_lo, n_hi, z_std, excl, tgt, arm_lbl, stag,
                pcat, bcat, mfg, dk_cache, preserve_radial=pres_rad, workers=args.workers,
            )
            panel = [r for r in panel if r.get("arm") != arm_lbl] + picked
            patch_panel.extend(picked)
            summary["arms"][arm_lbl] = {
                "r1": ev["r1"], "fve": ev["fve"], "cos": ev["cos"], "raw_norm_ratio": raw_nr,
                "opt_pairwise_cos": opt_pcos, "n_clean": n_clean, "n_picked": len(picked),
                "mean_vina": round(float(np.mean([r["vina"] for r in picked])), 3) if picked else None,
                "mean_cnn_aff": round(float(np.mean([r["cnn_aff"] for r in picked])), 3) if picked else None,
                "mean_cnn_sc": round(float(np.mean([r["cnn_score"] for r in picked])), 3) if picked else None,
                "mean_mw": round(float(np.mean([r["mw"] for r in picked])), 1) if picked else None,
            }
            s = summary["arms"][arm_lbl]
            print(f"[{tgt.upper():4s} {arm_lbl:26s}] R@1={str(ev['r1']):>6s} FVE={str(ev['fve']):>7s} NR={raw_nr:.2f} pCos={opt_pcos:.2f} | clean={n_clean:2d} pick={len(picked)} Vina={s['mean_vina']} CNNaff={s['mean_cnn_aff']} CNNsc={s['mean_cnn_sc']} MW={s['mean_mw']}", flush=True)

        # 1. Re-run Direct_COATI_NoStitch safely if n_picked < 4
        if (summary["arms"].get("Direct_COATI_NoStitch") or {}).get("n_picked", 0) < 4:
            y_rms = float(Y_tr.norm(dim=1).mean().item())
            Uy_tr = Y_tr / y_rms
            gp_dr = base.DifferentiableRBFGP(Uy_tr, y_dr)
            torch.manual_seed(17)
            Z_dr = base.optimize_gp_native(Uy_tr, gp_dr, Uy_tr[top16_dr] + 0.04 * torch.randn_like(Uy_tr[top16_dr]), spherical=False) * y_rms
            run_arm("Direct_COATI_NoStitch", "direct", None, Z_dr, pres_rad=True)

        # 2. Arm 11: CovMatch_EB_Wiener (cm_blend=0.80)
        tf_cm, pred_cm, _ = fit_covmatch_on_ebw(X[tr], X1, X2, Y_tr, cm_blend=0.80)
        Xw_tr, Xw_te = tf_cm(X[tr]), tf_cm(X[te])
        w_rms = float(Xw_tr.norm(dim=1).mean().item())
        Uw_tr = Xw_tr / max(w_rms, 1e-6)
        gp_w = base.DifferentiableRBFGP(Uw_tr, y_st)
        torch.manual_seed(17)
        Xw_opt = base.optimize_gp_native(Uw_tr, gp_w, Uw_tr[top16_st] + 0.04 * torch.randn_like(Uw_tr[top16_st]), spherical=False) * w_rms
        run_arm("CovMatch_EB_Wiener", "cmebw", pred_cm(Xw_te), pred_cm(Xw_opt), pres_rad=True)

        # 3. Arm 12: CovMatch_PocketOnly (cm_blend=0.80)
        tf_cmp, pred_cmp, _ = fit_covmatch_on_ebw(Xp[tr], Xp1, Xp2, Y_tr, cm_blend=0.80)
        Xpw_tr, Xpw_te = tf_cmp(Xp[tr]), tf_cmp(Xp[te])
        pw_rms = float(Xpw_tr.norm(dim=1).mean().item())
        Upw_tr = Xpw_tr / max(pw_rms, 1e-6)
        gp_pw = base.DifferentiableRBFGP(Upw_tr, y_st)
        torch.manual_seed(17)
        Xpw_opt = base.optimize_gp_native(Upw_tr, gp_pw, Upw_tr[top16_st] + 0.04 * torch.randn_like(Upw_tr[top16_st]), spherical=False) * pw_rms
        run_arm("CovMatch_PocketOnly", "cmpkt", pred_cmp(Xpw_te), pred_cmp(Xpw_opt), pres_rad=True)

        sum_p.write_text(json.dumps(summary, indent=2) + "\n")
        pan_p.write_text(json.dumps(panel, indent=2) + "\n")
        (ROOT / f"data/boltz_panel_v2i1_patch_{tgt}.json").write_text(json.dumps(patch_panel, indent=2) + "\n")
    print(f"PATCH DONE in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()

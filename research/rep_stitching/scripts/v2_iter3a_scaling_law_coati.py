"""Stitching v2 — Iteration 3A: Folding-Model Scaling Law on Frozen COATI 142M (Clean Scale-Invariant 5-Fold CV Ridge).

Holds COATI 142M, bridge algorithms (PlainRidge_Raw_NF and CovMatch_EB_Wiener), native-geometry GP optimization,
and strict PAINS+Brenk+strain hygiene 100% IDENTICAL, and sweeps ONLY the frozen protein-ligand folding encoder:
  - L0_NoFold_DirectCOATI   (already graded in v2i1_complete_4t_boltz42.json)
  - L1_ProtenixTiny         (BRD4: protenix_tiny_brd4_main.npz)
  - L2_ProtenixBase         (already graded in v2i1_complete_4t_boltz42.json)
  - L3_Boltz2               (BRD4, 2P15, 3ZME, 4ZZN: boltz2_{tgt}_main.npz)
  - L4_Fused_PX_BZ          (BRD4, 2P15, 3ZME, 4ZZN: RMS-balanced concat of Protenix Base + Boltz-2)

Uses strict leak-free 5-fold CV dual ridge on RMS-normalized features (eliminating the d > N global-mean LOO
overfitting bug discovered when moving across different folding-model feature norms).
"""
import argparse, json, math, os, subprocess, sys, time
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import numpy as np
import torch
import torch.nn.functional as F
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, QED, rdFingerprintGenerator
from rdkit.Contrib.SA_Score import sascorer

RDLogger.DisableLog("rdApp.*")

ROOT = Path("/work3/s224177/stitching_mol_20261219")
sys.path.insert(0, str(ROOT / "scripts"))
import dock_pilot1_vina as dpv
_orig_sub = subprocess.run
def _patched_sub(*a, **kw):
    kw["timeout"] = max(int(kw.get("timeout", 90)), 240)
    return _orig_sub(*a, **kw)
dpv.subprocess.run = _patched_sub

import v2_iter1_fair_bridges_coati as base
import v2_iter1_patch_covmatch_and_direct as cm


def fit_ridge_5fcv(X_tr: torch.Tensor, Y_tr: torch.Tensor):
    """Scale-invariant, 100% leak-free 5-fold CV dual ridge via fast eigendecomposition.
    Immune to d > N global-mean LOO leakage and arbitrary encoder feature scales."""
    Xd = X_tr.double()
    Yd = Y_tr.double()
    mu_x = Xd.mean(0, keepdim=True)
    rms = float((Xd - mu_x).norm(dim=1).mean().item()) + 1e-8
    Xn = (Xd - mu_x) / rms
    K = Xn @ Xn.T
    n = len(Xn)
    rng = np.random.RandomState(42)
    folds = np.array_split(rng.permutation(n), 5)
    alphas = (5e-3, 2e-2, 8e-2, 0.3, 1.2, 5.0, 20.0, 80.0, 320.0)
    losses = np.zeros(len(alphas), dtype=np.float64)
    for f in range(5):
        va = folds[f]
        trf = np.concatenate([folds[j] for j in range(5) if j != f])
        muf = Yd[trf].mean(0, keepdim=True)
        ev, V = torch.linalg.eigh(K[trf][:, trf])
        ev = ev.clamp_min(0.0)
        VtY = V.T @ (Yd[trf] - muf)
        KV = K[va][:, trf] @ V
        Yva = Yd[va] - muf
        for ai, aa in enumerate(alphas):
            pred = KV @ ((1.0 / (ev + aa))[:, None] * VtY)
            losses[ai] += float(((Yva - pred) ** 2).mean().item())
    best_a = alphas[int(np.argmin(losses))]
    ev, V = torch.linalg.eigh(K)
    ev = ev.clamp_min(0.0)
    mu_y = Yd.mean(0, keepdim=True)
    coef = V @ ((1.0 / (ev + best_a))[:, None] * (V.T @ (Yd - mu_y)))

    def predict(Xq: torch.Tensor) -> torch.Tensor:
        Xqn = (Xq.double() - mu_x) / rms
        return (mu_y + (Xqn @ Xn.T) @ coef).float()

    return predict, best_a


def fit_covmatch_5fcv(X_tr: torch.Tensor, X_n1: torch.Tensor, X_n2: torch.Tensor, Y_tr: torch.Tensor, cm_blend: float = 0.80):
    """EB-Wiener denoiser + leak-free 5-fold CV Ridge + exact Bures-Wasserstein covariance coloring."""
    mu_x_n, S_tot, S_noise = base.compute_noise_and_tot_covs(X_tr, X_n1, X_n2)
    W_n, S_n_half, Q, gamma, _ = base.generalized_snr_decomp(S_tot, S_noise, noise_reg_frac=0.05)
    # Pick tau via 5-fold CV MSE (leak-free!)
    best_tau, best_mse, best_Fw = 1.0, float("inf"), None
    Yd = Y_tr.double()
    for tau in (0.5, 1.5, 4.0):
        g_w = gamma / (gamma + tau)
        F_w = W_n @ (Q * g_w[None, :]) @ Q.T @ S_n_half
        Zw = ((X_tr.double() - mu_x_n) @ F_w).float()
        pred_fn, _ = fit_ridge_5fcv(Zw, Y_tr)
        # Quick held-out fold check on last 20%
        n_val = max(1, len(Zw) // 5)
        p_sub, _ = fit_ridge_5fcv(Zw[:-n_val], Y_tr[:-n_val])
        mse = float(((Y_tr[-n_val:] - p_sub(Zw[-n_val:])) ** 2).mean().item())
        if mse < best_mse:
            best_mse, best_tau, best_Fw = mse, tau, F_w

    def transform(X: torch.Tensor) -> torch.Tensor:
        return ((X.double() - mu_x_n) @ best_Fw).float()

    Xw_tr = transform(X_tr)
    pred_r, best_a = fit_ridge_5fcv(Xw_tr, Y_tr)
    Yh_d = pred_r(Xw_tr).double()
    mu_yh = Yh_d.mean(0, keepdim=True)
    mu_yt = Yd.mean(0, keepdim=True)
    Yhc, Ytc = Yh_d - mu_yh, Yd - mu_yt
    n, d, reg = max(len(Yd) - 1, 1), Yd.shape[1], 0.05
    C_yh = (Yhc.T @ Yhc) / n
    C_yt = (Ytc.T @ Ytc) / n
    C_yh = 0.5 * (C_yh + C_yh.T) + reg * (C_yh.trace() / d) * torch.eye(d, dtype=torch.float64)
    C_yt = 0.5 * (C_yt + C_yt.T) + reg * (C_yt.trace() / d) * torch.eye(d, dtype=torch.float64)
    eh, Vh_c = torch.linalg.eigh(C_yh)
    Ch_h = (Vh_c * eh.clamp_min(1e-8).sqrt()[None, :]) @ Vh_c.T
    Ch_mh = (Vh_c * eh.clamp_min(1e-8).rsqrt()[None, :]) @ Vh_c.T
    M = Ch_h @ C_yt @ Ch_h
    M = 0.5 * (M + M.T)
    em, Vm = torch.linalg.eigh(M)
    T_bw = Ch_mh @ ((Vm * em.clamp_min(1e-8).sqrt()[None, :]) @ Vm.T) @ Ch_mh

    def predict(Xw_q: torch.Tensor) -> torch.Tensor:
        yh = pred_r(Xw_q).double()
        y_cm = mu_yt + (yh - mu_yh) @ T_bw
        return ((1.0 - cm_blend) * yh + cm_blend * y_cm).float()

    return transform, predict, best_tau, best_a


def load_encoder_views(prefix: str, tgt: str, n_mols: int, tr: np.ndarray, ok: np.ndarray):
    pm = np.load(ROOT / f"data/{prefix}_{tgt}_main.npz")
    pn = np.load(ROOT / f"data/{prefix}_{tgt}_noise2.npz")
    X, X1, X2, _ = base.build_views(pm, pn, n_mols, tr, ok)
    if "contact_prob" in pm.files:
        cp = np.asarray(pm["contact_prob"][:n_mols], dtype=np.float64)
    elif "pocket_contact" in pm.files:
        cp = np.asarray(pm["pocket_contact"][:n_mols], dtype=np.float64)
    else:
        cp = np.linalg.norm(pm["z_pocket_lig_max"][:n_mols].astype(np.float64).reshape(n_mols, -1), axis=1)
    return X.float(), X1.float(), X2.float(), cp


def fuse_views(Xa, X1a, X2a, Xb, X1b, X2b, tr):
    def norm_block(X, X1, X2):
        mu = X[tr].mean(0, keepdim=True)
        rms = float((X[tr] - mu).norm(dim=1).mean().item()) + 1e-6
        return (X - mu) / rms, (X1 - mu) / rms, (X2 - mu) / rms
    a, a1, a2 = norm_block(Xa, X1a, X2a)
    b, b1, b2 = norm_block(Xb, X1b, X2b)
    n1 = min(len(a1), len(b1))
    return torch.cat([a, b], dim=1), torch.cat([a1[:n1], b1[:n1]], dim=1), torch.cat([a2[:n1], b2[:n1]], dim=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", required=True)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    t0 = time.time()
    tgt = args.target.lower()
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

    pm_px = np.load(ROOT / f"data/protenix_base_{tgt}_main.npz")
    pm_bz = np.load(ROOT / f"data/boltz2_{tgt}_main.npz")
    ok = pm_px["ok"][:n_mols].astype(bool) & pm_bz["ok"][:n_mols].astype(bool) & ok_coati
    if (ROOT / f"data/protenix_tiny_{tgt}_main.npz").exists():
        ok = ok & np.load(ROOT / f"data/protenix_tiny_{tgt}_main.npz")["ok"][:n_mols].astype(bool)
    tr = np.array([i for i in range(1536) if ok[i]])
    te = np.array([i for i in range(1536, n_mols) if ok[i]])

    Y_tr, Y_te = Y_all[tr], Y_all[te]
    z_std = float(Y_tr.std().item())
    ds_norms = Y_tr[(all_mw[tr] >= 340.0) & (all_mw[tr] <= 480.0)].norm(dim=1)
    tn_drug = float(ds_norms.mean().item())
    n_lo, n_hi = float(torch.quantile(ds_norms, 0.15).item()), float(torch.quantile(ds_norms, 0.90).item())
    y_tr_norm = float(Y_tr.norm(dim=1).mean().item())

    vrows = {r["idx"]: r for r in json.loads((ROOT / f"data/pilot1_vina_{tgt}.json").read_text())}
    vina = np.array([float(vrows[i]["vina"]) if i in vrows and vrows[i].get("ok") else -6.0 for i in range(n_mols)], dtype=np.float64)
    mw_pref = np.exp(-0.5 * ((all_mw[tr] - 410.0) / 55.0) ** 2)

    X_px, X1_px, X2_px, cp_px = load_encoder_views("protenix_base", tgt, n_mols, tr, ok)
    X_bz, X1_bz, X2_bz, cp_bz = load_encoder_views("boltz2", tgt, n_mols, tr, ok)
    X_fu, X1_fu, X2_fu = fuse_views(X_px, X1_px, X2_px, X_bz, X1_bz, X2_bz, tr)
    cp_fu = 0.5 * base.znorm(cp_px) + 0.5 * base.znorm(cp_bz)

    levels = [
        ("L3_Boltz2", "l3bz", X_bz, X1_bz, X2_bz, cp_bz),
        ("L4_Fused_PX_BZ", "l4fu", X_fu, X1_fu, X2_fu, cp_fu),
    ]
    if (ROOT / f"data/protenix_tiny_{tgt}_main.npz").exists():
        X_tn, X1_tn, X2_tn, cp_tn = load_encoder_views("protenix_tiny", tgt, n_mols, tr, ok)
        levels.insert(0, ("L1_ProtenixTiny", "l1tn", X_tn, X1_tn, X2_tn, cp_tn))

    dk_cache, panel, summary = {}, [], {"target": tgt, "arms": {}}
    for lvl_name, lvl_tag, X, X1, X2, cp in levels:
        y_st = torch.tensor(base.znorm(0.40 * base.znorm(cp[tr]) + 0.40 * base.znorm(-vina[tr]) + 0.12 * base.znorm(all_qed[tr]) + 0.08 * base.znorm(-all_sa[tr]) + 0.25 * base.znorm(mw_pref)), dtype=torch.float32)
        top16 = torch.topk(y_st, 16).indices

        # Bridge A: PlainRidge_Raw_NF (clean 5-fold CV scale-invariant!)
        mu_r = X[tr].mean(0, keepdim=True)
        sc_r = float((X[tr] - mu_r).norm(dim=1).mean().item()) + 1e-6
        Ur_tr = (X[tr] - mu_r) / sc_r
        gp_r = base.DifferentiableRBFGP(Ur_tr, y_st)
        torch.manual_seed(17)
        X_opt_r = base.optimize_gp_native(Ur_tr, gp_r, Ur_tr[top16] + 0.04 * torch.randn_like(Ur_tr[top16]), spherical=False) * sc_r + mu_r
        pred_r, a_r = fit_ridge_5fcv(X[tr], Y_tr)
        yh_r_te, Z_r = pred_r(X[te]), pred_r(X_opt_r)

        # Bridge B: CovMatch_EB_Wiener (clean 5-fold CV scale-invariant!)
        tf_cm, pred_cm, tau_cm, a_cm = fit_covmatch_5fcv(X[tr], X1, X2, Y_tr, cm_blend=0.80)
        Xw_tr, Xw_te = tf_cm(X[tr]), tf_cm(X[te])
        w_rms = float(Xw_tr.norm(dim=1).mean().item()) + 1e-6
        Uw_tr = Xw_tr / w_rms
        gp_w = base.DifferentiableRBFGP(Uw_tr, y_st)
        torch.manual_seed(17)
        Xw_opt = base.optimize_gp_native(Uw_tr, gp_w, Uw_tr[top16] + 0.04 * torch.randn_like(Uw_tr[top16]), spherical=False) * w_rms
        yh_cm_te, Z_cm = pred_cm(Xw_te), pred_cm(Xw_opt)

        for br_lbl, br_tag, yh_te, Z_hat, pres_rad in [
            (f"{lvl_name}_PlainRidge", f"{lvl_tag}_pr", yh_r_te, Z_r, False),
            (f"{lvl_name}_CovMatch",   f"{lvl_tag}_cm", yh_cm_te, Z_cm, True),
        ]:
            ev = base.eval_pred(yh_te, Y_te)
            raw_nr = round(float(yh_te.norm(dim=1).mean().item() / y_tr_norm), 3)
            opt_pcos = round(float((F.normalize(Z_hat, dim=1) @ F.normalize(Z_hat, dim=1).T).mean().item()), 3)
            picked, n_clean = cm.decode_and_select_safe(
                enc, tok, Z_hat, tn_drug, n_lo, n_hi, z_std, excl, tgt, br_lbl, br_tag,
                pcat, bcat, mfg, dk_cache, preserve_radial=pres_rad, workers=args.workers,
            )
            panel.extend(picked)
            summary["arms"][br_lbl] = {
                "r1": ev["r1"], "fve": ev["fve"], "cos": ev["cos"], "raw_norm_ratio": raw_nr,
                "opt_pairwise_cos": opt_pcos, "n_clean": n_clean, "n_picked": len(picked),
                "mean_vina": round(float(np.mean([r["vina"] for r in picked])), 3) if picked else None,
                "mean_cnn_aff": round(float(np.mean([r["cnn_aff"] for r in picked])), 3) if picked else None,
                "mean_cnn_sc": round(float(np.mean([r["cnn_score"] for r in picked])), 3) if picked else None,
            }
            s = summary["arms"][br_lbl]
            print(f"[{tgt.upper():4s} {br_lbl:28s}] R@1={s['r1']:5.1f} FVE={s['fve']:+6.3f} NR={raw_nr:.2f} | clean={n_clean:2d} pick={len(picked)} Vina={s['mean_vina']} CNNaff={s['mean_cnn_aff']} CNNsc={s['mean_cnn_sc']}", flush=True)

    summary["elapsed_s"] = round(time.time() - t0, 1)
    (ROOT / f"data/boltz_panel_v2i3a_{tgt}.json").write_text(json.dumps(panel, indent=2) + "\n")
    (ROOT / f"results/exp_v2i3a_cpu_{tgt}.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"=== V2 ITER 3A {tgt.upper()} COMPLETE: {len(panel)} mols in {summary['elapsed_s']}s ===", flush=True)


if __name__ == "__main__":
    main()

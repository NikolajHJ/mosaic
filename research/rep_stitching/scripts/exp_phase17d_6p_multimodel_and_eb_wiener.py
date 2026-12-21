"""Phase 17D: Full 6/6 DBMol Model-Agnostic EB-Wiener & Cross-Model / Multi-Model Fusion Proof.

Now that ALL 6/6 well-folded DBMol proteins (BRD4, 2P15, 3ZME, 4ZZN, 2IOK, 3A2I) have BOTH real
Protenix Base v1.0.0 AND real Boltz-2 Pairformer trunks (2,049 anchors + 256 conformer-noise2 repeats),
this experiment tests three core thesis hypotheses with full 6/6 Wilcoxon power (exact floor p = 0.03125):

  1. Model-Agnostic Conformer Denoising (Boltz-2 -> COATI 142M, ID + OOD Fragment-to-Lead):
     Does our 1-equation EB-Wiener MMSE Conformer Denoiser beat Old_NW, StandardZCA, and PlainRidge_Raw
     on a SECOND completely independent structure-prediction trunk (Boltz-2)?
  2. Multi-Model Fusion (Protenix + Boltz-2 -> COATI 142M, ID + OOD Fragment-to-Lead):
     Does concatenating EB-Wiener(Protenix) + EB-Wiener(Boltz-2) beat BOTH single-model trunks
     AND Old_NW(Protenix + Boltz-2) 6/6?
  3. Cross-Model Alignment (Protenix -> Boltz-2, 6/6 targets):
     Does EB-Wiener denoising improve direct cross-model alignment between Protenix Base and Boltz-2
     (retrieving the exact same unseen ligand across two independent structure-prediction engines)?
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
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors

from exp_phase18a_eb_wiener_and_nmridge_6p import (
    compute_noise_and_tot_covs,
    generalized_snr_decomp,
    inv_sqrt_psd,
    pearson_r,
    rbf_krr_predict,
    ridge_loo_predict,
)
from pilot12_boltz2_multimodel_cpu import build_views, eval_pred

RDLogger.DisableLog("rdApp.*")
ROOT = Path("/work3/s224177/stitching_mol_20261219")
STD6 = ["brd4", "2p15", "3zme", "4zzn", "2iok", "3a2i"]


def fit_eb_wiener_map(X_tr, X_n1, X_n2, Y_tr):
    mu_x, S_tot, S_noise = compute_noise_and_tot_covs(X_tr, X_n1, X_n2)
    W_n, S_n_half, Q, gamma, _ = generalized_snr_decomp(S_tot, S_noise, noise_reg_frac=0.05)
    Yc = Y_tr.double() - Y_tr.double().mean(0, keepdim=True)
    best_tau, best_mse = 1.0, float("inf")
    for tau in (0.25, 0.5, 1.0, 2.0, 4.0):
        g_w = gamma / (gamma + tau)
        F_w = W_n @ (Q * g_w[None, :]) @ Q.T @ S_n_half
        Ztr = (X_tr.double() - mu_x) @ F_w
        Zc = Ztr - Ztr.mean(0, keepdim=True)
        _, _, a = ridge_loo_predict(Ztr.float(), Y_tr, Ztr[:2].float())
        U, S, _ = torch.linalg.svd(Zc, full_matrices=False)
        S2 = S * S
        sh = S2 / (S2 + a)
        h = (U * U) @ sh
        res = (Yc - U @ (sh[:, None] * (U.T @ Yc))) / torch.clamp(1.0 - h[:, None], min=1e-4)
        mse = float((res * res).mean().item())
        if mse < best_mse:
            best_mse = mse
            best_tau = tau
    g_w = gamma / (gamma + best_tau)
    F_w = W_n @ (Q * g_w[None, :]) @ Q.T @ S_n_half
    return mu_x, F_w, best_tau


def run_4ops(X_tr, X_te, X_n1, X_n2, Y_tr, Y_te, mw_tr, mw_te, X_n1_te, X_n2_te):
    """Compare PlainRidge_Raw, StandardZCA, Old_NW_L2_RBF, and EB_Wiener_HybridRBF cleanly."""
    mu_x, S_tot, S_noise = compute_noise_and_tot_covs(X_tr, X_n1, X_n2)
    x_sd = X_tr.double().std(0, keepdim=True).clamp(min=1e-6)

    # MW linear probe on Y_tr
    mw_t = torch.tensor(mw_tr, dtype=torch.float32)[:, None]
    _, _, pa = ridge_loo_predict(Y_tr, mw_t, Y_te)
    my = Y_tr.double().mean(0, keepdim=True)
    mm = mw_t.double().mean(0, keepdim=True)
    Yc = Y_tr.double() - my
    Wp = torch.linalg.solve(Yc.T @ Yc + pa * torch.eye(Yc.shape[1], dtype=torch.float64), Yc.T @ (mw_t.double() - mm))

    def score(Yh, Yn1=None, Yn2=None, extra=None):
        m = eval_pred(Yh, Y_te)
        m["norm_ratio"] = round(float((Yh.norm(dim=1).mean() / (Y_te.norm(dim=1).mean() + 1e-8)).item()), 4)
        pmw = (mm + (Yh.double() - my) @ Wp).squeeze(-1).numpy()
        m["mw_r"] = round(pearson_r(pmw, mw_te), 4)
        m["mw_bias"] = round(float(np.mean(pmw - mw_te)), 2)
        if Yn1 is not None and Yn2 is not None and len(Yn1) > 0:
            m["conf_cos_stab"] = round(float(F.cosine_similarity(Yn1, Yn2, dim=1).mean().item()), 4)
            m["conf_rel_drift"] = round(float(((Yn1 - Yn2).norm(dim=1) / (Yn1.norm(dim=1) + 1e-8)).mean().item()), 4)
        if extra:
            m.update(extra)
        return m

    out = {}

    # 1. PlainRidge_Raw
    Ztr = ((X_tr.double() - mu_x) / x_sd).float()
    Zte = ((X_te.double() - mu_x) / x_sd).float()
    Yh, _, a = ridge_loo_predict(Ztr, Y_tr, Zte)
    Yn1 = ridge_loo_predict(Ztr, Y_tr, ((X_n1_te.double() - mu_x) / x_sd).float(), alphas=[a])[0] if len(X_n1_te) > 0 else None
    Yn2 = ridge_loo_predict(Ztr, Y_tr, ((X_n2_te.double() - mu_x) / x_sd).float(), alphas=[a])[0] if len(X_n2_te) > 0 else None
    out["PlainRidge_Raw"] = score(Yh, Yn1, Yn2)

    # 2. StandardZCA
    W_z, _, _, _ = inv_sqrt_psd(S_tot, eps_frac=0.10)
    Ztr = F.normalize(((X_tr.double() - mu_x) @ W_z).float(), dim=1)
    Zte = F.normalize(((X_te.double() - mu_x) @ W_z).float(), dim=1)
    Yh, _, a = ridge_loo_predict(Ztr, Y_tr, Zte)
    Yn1 = ridge_loo_predict(Ztr, Y_tr, F.normalize(((X_n1_te.double() - mu_x) @ W_z).float(), dim=1), alphas=[a])[0] if len(X_n1_te) > 0 else None
    Yn2 = ridge_loo_predict(Ztr, Y_tr, F.normalize(((X_n2_te.double() - mu_x) @ W_z).float(), dim=1), alphas=[a])[0] if len(X_n2_te) > 0 else None
    out["StandardZCA_Ridge"] = score(Yh, Yn1, Yn2)

    # 3. Old_NW_eta85_L2_RBF
    W_nw, _, _, _ = inv_sqrt_psd(0.15 * S_tot + 0.85 * S_noise, eps_frac=0.10)
    Ztr_nw = F.normalize(((X_tr.double() - mu_x) @ W_nw).float(), dim=1)
    Zte_nw = F.normalize(((X_te.double() - mu_x) @ W_nw).float(), dim=1)
    Yr, _, a = ridge_loo_predict(Ztr_nw, Y_tr, Zte_nw)
    Yk, cfg = rbf_krr_predict(Ztr_nw, Y_tr, Zte_nw)
    Yh = 0.5 * Yr + 0.5 * Yk
    Yn1 = Yn2 = None
    if len(X_n1_te) > 0:
        z1 = F.normalize(((X_n1_te.double() - mu_x) @ W_nw).float(), dim=1)
        z2 = F.normalize(((X_n2_te.double() - mu_x) @ W_nw).float(), dim=1)
        Yn1 = 0.5 * ridge_loo_predict(Ztr_nw, Y_tr, z1, alphas=[a])[0] + 0.5 * rbf_krr_predict(Ztr_nw, Y_tr, z1, gammas=(cfg[0],), regs=(cfg[1],))[0]
        Yn2 = 0.5 * ridge_loo_predict(Ztr_nw, Y_tr, z2, alphas=[a])[0] + 0.5 * rbf_krr_predict(Ztr_nw, Y_tr, z2, gammas=(cfg[0],), regs=(cfg[1],))[0]
    out["Old_NW_eta85_L2_RBF"] = score(Yh, Yn1, Yn2)

    # 4. NEW EB_Wiener_HybridRBF
    mu_w, F_w, tau = fit_eb_wiener_map(X_tr, X_n1, X_n2, Y_tr)
    Ztr_w = ((X_tr.double() - mu_w) @ F_w).float()
    Zte_w = ((X_te.double() - mu_w) @ F_w).float()
    Yr, _, a = ridge_loo_predict(Ztr_w, Y_tr, Zte_w)
    Yk, cfg = rbf_krr_predict(Ztr_w, Y_tr, Zte_w)
    Yh = 0.5 * Yr + 0.5 * Yk
    Yn1 = Yn2 = None
    if len(X_n1_te) > 0:
        z1 = ((X_n1_te.double() - mu_w) @ F_w).float()
        z2 = ((X_n2_te.double() - mu_w) @ F_w).float()
        Yn1 = 0.5 * ridge_loo_predict(Ztr_w, Y_tr, z1, alphas=[a])[0] + 0.5 * rbf_krr_predict(Ztr_w, Y_tr, z1, gammas=(cfg[0],), regs=(cfg[1],))[0]
        Yn2 = 0.5 * ridge_loo_predict(Ztr_w, Y_tr, z2, alphas=[a])[0] + 0.5 * rbf_krr_predict(Ztr_w, Y_tr, z2, gammas=(cfg[0],), regs=(cfg[1],))[0]
    out["EB_Wiener_HybridRBF"] = score(Yh, Yn1, Yn2, {"tau": tau})
    return out, (Ztr_nw, Zte_nw), (Ztr_w, Zte_w)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--targets", nargs="+", required=True)
    ap.add_argument("--output-json", required=True)
    args = ap.parse_args()

    t0 = time.time()
    torch.set_num_threads(4)

    mols = json.loads((ROOT / "data/pilot1_molecules.json").read_text())
    all_smis = [Chem.MolToSmiles(Chem.MolFromSmiles(x["smiles"]), canonical=True, isomericSmiles=False) for x in mols]
    n_mols = len(all_smis)
    mw_all = np.array([float(Descriptors.MolWt(Chem.MolFromSmiles(s))) for s in all_smis], dtype=np.float64)

    c = torch.load(ROOT / "data/coati_grande_pilot1_2048.pt", map_location="cpu", weights_only=False)
    Y_coati, ok_coati = c["Y"].float(), np.asarray(c["ok"], dtype=bool)

    out = {"targets": {}}

    for tgt in args.targets:
        tt0 = time.time()
        px_m = np.load(ROOT / f"data/protenix_base_{tgt}_main.npz")
        px_n = np.load(ROOT / f"data/protenix_base_{tgt}_noise2.npz")
        bz_m = np.load(ROOT / f"data/boltz2_{tgt}_main.npz")
        bz_n = np.load(ROOT / f"data/boltz2_{tgt}_noise2.npz")

        ok = px_m["ok"][:n_mols].astype(bool) & bz_m["ok"][:n_mols].astype(bool) & ok_coati
        tr_id = np.array([i for i in range(1536) if ok[i]])
        te_id = np.array([i for i in range(1536, n_mols) if ok[i]])
        tr_f2l = np.array([i for i in range(n_mols) if ok[i] and mw_all[i] <= 325.0])
        te_f2l = np.array([i for i in range(n_mols) if ok[i] and 375.0 <= mw_all[i] <= 465.0])

        t_res = {"n_tr_id": len(tr_id), "n_te_id": len(te_id), "n_tr_f2l": len(tr_f2l), "n_te_f2l": len(te_f2l)}

        for split_name, tr, te in [("id", tr_id, te_id), ("f2l_ood", tr_f2l, te_f2l)]:
            Xpx, Xpx1, Xpx2, _ = build_views(px_m, px_n, n_mols, tr, ok)
            Xbz, Xbz1, Xbz2, _ = build_views(bz_m, bz_n, n_mols, tr, ok)

            # Separate noise pairs into train-fit vs held-out stability check
            n2_px_ok = px_n["ok"][:len(px_n["ok"])].astype(bool) & ok[:len(px_n["ok"])]
            n2_bz_ok = bz_n["ok"][:len(bz_n["ok"])].astype(bool) & ok[:len(bz_n["ok"])]
            n2_px_idx = np.where(n2_px_ok)[0]
            n2_bz_idx = np.where(n2_bz_ok)[0]
            if split_name == "id":
                nf_px = int(0.75 * len(Xpx1)); px1_tr, px2_tr, px1_te, px2_te = Xpx1[:nf_px], Xpx2[:nf_px], Xpx1[nf_px:], Xpx2[nf_px:]
                nf_bz = int(0.75 * len(Xbz1)); bz1_tr, bz2_tr, bz1_te, bz2_te = Xbz1[:nf_bz], Xbz2[:nf_bz], Xbz1[nf_bz:], Xbz2[nf_bz:]
            else:
                m_px_tr = np.array([mw_all[i] <= 325.0 for i in n2_px_idx])
                m_px_te = np.array([mw_all[i] >= 350.0 for i in n2_px_idx])
                px1_tr, px2_tr, px1_te, px2_te = Xpx1[m_px_tr], Xpx2[m_px_tr], Xpx1[m_px_te], Xpx2[m_px_te]
                m_bz_tr = np.array([mw_all[i] <= 325.0 for i in n2_bz_idx])
                m_bz_te = np.array([mw_all[i] >= 350.0 for i in n2_bz_idx])
                bz1_tr, bz2_tr, bz1_te, bz2_te = Xbz1[m_bz_tr], Xbz2[m_bz_tr], Xbz1[m_bz_te], Xbz2[m_bz_te]

            # 1. Protenix -> COATI (single)
            res_px, (px_nw_tr, px_nw_te), (px_w_tr, px_w_te) = run_4ops(
                Xpx[tr], Xpx[te], px1_tr, px2_tr, Y_coati[tr], Y_coati[te], mw_all[tr], mw_all[te], px1_te, px2_te
            )
            # 2. Boltz-2 -> COATI (single — model-agnostic test!)
            res_bz, (bz_nw_tr, bz_nw_te), (bz_w_tr, bz_w_te) = run_4ops(
                Xbz[tr], Xbz[te], bz1_tr, bz2_tr, Y_coati[tr], Y_coati[te], mw_all[tr], mw_all[te], bz1_te, bz2_te
            )

            # 3. Multi-Model Fusion (Protenix + Boltz-2 -> COATI)
            # 3a. Multi-Model Old_NW: concat unit-normed NW blocks -> Ridge + RBF
            M_nw_tr = torch.cat([px_nw_tr, bz_nw_tr], dim=1)
            M_nw_te = torch.cat([px_nw_te, bz_nw_te], dim=1)
            Y_mm_nw = 0.5 * ridge_loo_predict(M_nw_tr, Y_coati[tr], M_nw_te)[0] + 0.5 * rbf_krr_predict(M_nw_tr, Y_coati[tr], M_nw_te)[0]
            mm_nw = eval_pred(Y_mm_nw, Y_coati[te])
            mm_nw["norm_ratio"] = round(float((Y_mm_nw.norm(dim=1).mean() / (Y_coati[te].norm(dim=1).mean() + 1e-8)).item()), 4)

            # 3b. Multi-Model EB-Wiener: RMS-balanced concat of EB-Wiener(PX) + EB-Wiener(BZ) -> Ridge + RBF (no L2 collapse!)
            s_px = float(px_w_tr.norm(dim=1).mean().item()) + 1e-8
            s_bz = float(bz_w_tr.norm(dim=1).mean().item()) + 1e-8
            M_w_tr = torch.cat([px_w_tr / s_px, bz_w_tr / s_bz], dim=1)
            M_w_te = torch.cat([px_w_te / s_px, bz_w_te / s_bz], dim=1)
            Y_mm_w = 0.5 * ridge_loo_predict(M_w_tr, Y_coati[tr], M_w_te)[0] + 0.5 * rbf_krr_predict(M_w_tr, Y_coati[tr], M_w_te)[0]
            mm_w = eval_pred(Y_mm_w, Y_coati[te])
            mm_w["norm_ratio"] = round(float((Y_mm_w.norm(dim=1).mean() / (Y_coati[te].norm(dim=1).mean() + 1e-8)).item()), 4)

            # 3c. Multi-Model PlainRidge_Raw
            px_r_tr = (Xpx[tr].double() - Xpx[tr].double().mean(0, keepdim=True)) / Xpx[tr].double().std(0, keepdim=True).clamp(min=1e-6)
            px_r_te = (Xpx[te].double() - Xpx[tr].double().mean(0, keepdim=True)) / Xpx[tr].double().std(0, keepdim=True).clamp(min=1e-6)
            bz_r_tr = (Xbz[tr].double() - Xbz[tr].double().mean(0, keepdim=True)) / Xbz[tr].double().std(0, keepdim=True).clamp(min=1e-6)
            bz_r_te = (Xbz[te].double() - Xbz[tr].double().mean(0, keepdim=True)) / Xbz[tr].double().std(0, keepdim=True).clamp(min=1e-6)
            Y_mm_raw = ridge_loo_predict(torch.cat([px_r_tr, bz_r_tr], dim=1).float(), Y_coati[tr], torch.cat([px_r_te, bz_r_te], dim=1).float())[0]
            mm_raw = eval_pred(Y_mm_raw, Y_coati[te])
            mm_raw["norm_ratio"] = round(float((Y_mm_raw.norm(dim=1).mean() / (Y_coati[te].norm(dim=1).mean() + 1e-8)).item()), 4)

            # 4. Cross-Model Stitching: Protenix -> Boltz-2 (target space = top-256 PCA of EB-Wiener Boltz-2 or NW Boltz-2)
            # Evaluate in standardized Boltz-2 PCA-128 target space (common yardstick!) so all methods predict identical target!
            U_b, S_b, Vh_b = torch.linalg.svd(bz_r_tr, full_matrices=False)
            P128 = Vh_b[:128].T  # [d_bz, 128]
            T_bz_tr = (bz_r_tr @ P128).float()
            T_bz_te = (bz_r_te @ P128).float()
            # Also in EB-Wiener Boltz-2 PCA-128 target space!
            Ub_w, _, Vhb_w = torch.linalg.svd(bz_w_tr.double() - bz_w_tr.double().mean(0, keepdim=True), full_matrices=False)
            Pw128 = Vhb_w[:128].T
            Tw_bz_tr = ((bz_w_tr.double() - bz_w_tr.double().mean(0, keepdim=True)) @ Pw128).float()
            Tw_bz_te = ((bz_w_te.double() - bz_w_tr.double().mean(0, keepdim=True)) @ Pw128).float()

            xm_raw = eval_pred(ridge_loo_predict(px_r_tr.float(), T_bz_tr, px_r_te.float())[0], T_bz_te)
            xm_nw = eval_pred(0.5 * ridge_loo_predict(px_nw_tr, Tw_bz_tr, px_nw_te)[0] + 0.5 * rbf_krr_predict(px_nw_tr, Tw_bz_tr, px_nw_te)[0], Tw_bz_te)
            xm_ebw = eval_pred(0.5 * ridge_loo_predict(px_w_tr, Tw_bz_tr, px_w_te)[0] + 0.5 * rbf_krr_predict(px_w_tr, Tw_bz_tr, px_w_te)[0], Tw_bz_te)

            t_res[split_name] = {
                "protenix_to_coati": res_px,
                "boltz2_to_coati": res_bz,
                "multimodel_to_coati": {"PlainRidge_Raw": mm_raw, "Old_NW_L2_RBF": mm_nw, "EB_Wiener_HybridRBF": mm_w},
                "crossmodel_px_to_bz": {"Raw_to_RawPCA128": xm_raw, "OldNW_to_WienerBZ128": xm_nw, "EBWiener_to_WienerBZ128": xm_ebw},
            }
            print(
                f"[{tgt.upper():4s} {split_name:7s}] BZ->COATI: Raw={res_bz['PlainRidge_Raw']['r1']:5.1f}%/{res_bz['PlainRidge_Raw']['fve']:+.3f} "
                f"NW={res_bz['Old_NW_eta85_L2_RBF']['r1']:5.1f}%/{res_bz['Old_NW_eta85_L2_RBF']['fve']:+.3f} "
                f"EBW={res_bz['EB_Wiener_HybridRBF']['r1']:5.1f}%/{res_bz['EB_Wiener_HybridRBF']['fve']:+.3f} | "
                f"MM(PX+BZ)->COATI: NW={mm_nw['r1']:5.1f}%/{mm_nw['fve']:+.3f} EBW={mm_w['r1']:5.1f}%/{mm_w['fve']:+.3f} | "
                f"PX->BZ: Raw={xm_raw['r1']:5.1f}% NW={xm_nw['r1']:5.1f}% EBW={xm_ebw['r1']:5.1f}%",
                flush=True,
            )

        t_res["elapsed_s"] = round(time.time() - tt0, 1)
        out["targets"][tgt] = t_res

    out_p = Path(args.output_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(out, indent=2) + "\n")
    print(f"SAVED {out_p} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()

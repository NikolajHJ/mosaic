"""Phase 16B — 100% Fair Norm-Restored 7-Bridge Head-to-Head on Published COATI 142M (6 DBMol Targets, Strictly Zero-Boltz-2):

Directly addresses the #1 methodological defensibility question from Phase 13B:
In Phase 13B, restoring latent norm (`normfix`) leaped our NW-BlockRidge+RBF from #23 (+0.540) to #2 (-0.423),
while un-norm-fixed published bridges on custom VAE-v3-Broad suffered latent norm shrinkage.
Here, EVERY SINGLE bridge receives the EXACT SAME:
  - N=1,536 neutral anchors, identical Protenix Base embeddings, identical target-side norm restoration (`tn_drug`),
  - Identical Protenix_Contact + Vina + QED + SA GP-UCB optimization inside each bridge's own source space,
  - Identical published COATI 142M decoder + noise schedule + drug-sized hygiene gate (340 <= MW <= 480, SA <= 3.80,
    PAINS+Brenk-free, strain-free, no hypervalent-S),
  - Identical blind GNINA LogProd(Vina, CNNaffinity, CNNscore, QED, SA) top-5 (Tanimoto < 0.72) selector!

7 Bridges compared head-to-head on CPU alignment (512 held-out molecules) AND real High-Fidelity Boltz-2:
  1. COATI_NF_PureNoiseNW_RBF       (Pure Conformer-Noise Whitening eta=1.00, eps=0.10 + 0.5*Ridge + 0.5*RBF)
  2. COATI_NF_StandardZCA           (Standard ZCA eta=0.00, eps=0.10 + Ridge)
  3. COATI_NF_PlainRidge_Raw        (Unwhitened Raw Primal Ridge)
  4. COATI_NF_PLS                   (PLSRegression, 64 components)
  5. COATI_NF_RelRep_Ridge_Hybrid   (Cosine Relative Representations + Ridge hybrid [ours; not Moschella 2023])
  6. COATI_NF_PlatosKey_Procrustes  (Orthogonal Procrustes in top-160 PCA subspace)
  7. COATI_NF_Maiorca2024_IRP_Pinv  (True published Maiorca-2024 cosine-matching pseudo-inverse, no Ridge)
"""
import argparse, json, math, sys, time, types
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, "/work3/s224177/stitching_mol_20261219")
sys.path.insert(0, "/work3/s224177/stitching_mol_20261219/pydeps")
sys.path.insert(0, "/work3/s224177/stitching_mol_20261219/scripts")
sys.path.insert(0, "/work3/s224177/stitching_mol_20261219/external/coati/COATI")

s3_mod = types.ModuleType("coati.common.s3")
s3_mod.cache_read = lambda path, mode="rb": open(path, mode)
sys.modules["coati.common.s3"] = s3_mod

import numpy as np, torch
import torch.nn.functional as F
from sklearn.cross_decomposition import PLSRegression
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import Descriptors, QED, rdFingerprintGenerator
from rdkit.Contrib.SA_Score import sascorer

from coati.models.io.coati import load_e3gnn_smiles_clip_e2e
from dock_pilot1_vina import dock_one
from exp_coati_denovo_pilot import decode_coati_batch, optimize_gp_points
from exp_coati_r2_medchem_clean import build_cats, encode_coati_safe
from exp_coati_r5v2_strainfree_4zzn import STRAINED_SMARTS
from exp_ood_whitening_causal_decomp_6p import zca_whitener
from exp_zero_shot_lopo_universal_bridge import fast_primal_ridge
from ks import maps
from pilot1_multitarget_v3_eval import fit_rbf_pred
from pilot1_stitch_eval import stats_from_noise_cov
from pilot12_boltz2_multimodel_cpu import build_views, eval_pred
from pilot4_boltz2_guided_embed_opt import DifferentiableRBFGP

RDLogger.DisableLog("rdApp.*")
ROOT = Path("/work3/s224177/stitching_mol_20261219")
STD6 = ["brd4", "2p15", "3zme", "4zzn", "2iok", "3a2i"]
HYPERVALENT_S = Chem.MolFromSmarts("[#16;X3,X4;H1,H2]")


def _dock_full(args):
    tgt, smi = args
    try:
        r = dock_one((0, smi, tgt, "rescore"))
        if r and r.get("ok") and r.get("vina") is not None:
            v = float(r["vina"])
            cs = float(r["cnn_score"]) if r.get("cnn_score") is not None else 0.5
            ca = float(r["cnn_aff"]) if r.get("cnn_aff") is not None else 6.0
            return smi, v, cs, ca
    except Exception:
        pass
    return smi, None, None, None


def sig_np(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -20.0, 20.0)))


def is_clean_drugsized(mol, pcat, bcat):
    if mol is None: return False
    if pcat.HasMatch(mol) or bcat.HasMatch(mol): return False
    if HYPERVALENT_S is not None and mol.HasSubstructMatch(HYPERVALENT_S): return False
    if any(mol.HasSubstructMatch(p) for p in STRAINED_SMARTS if p is not None): return False
    mw = float(Descriptors.MolWt(mol))
    if not (340.0 <= mw <= 480.0): return False
    if float(QED.qed(mol)) < 0.40: return False
    if float(sascorer.calculateScore(mol)) > 3.80: return False
    return True


def lp_anchor(px_c, vina, mw, qed, sa):
    p_px = np.clip(px_c / 0.25, 0.05, 0.995)
    p_v = np.clip(sig_np((-vina - 7.8) / 1.4), 0.05, 0.995)
    p_mw = np.clip(sig_np((mw - 340.0) / 35.0), 0.15, 0.995)
    p_q = np.clip(qed, 0.15, 0.995)
    p_sa = np.clip(sig_np((3.8 - sa) / 0.6), 0.15, 0.995)
    return 1.05 * np.log(p_px) + 1.40 * np.log(p_v) + 0.45 * np.log(p_mw) + 0.30 * np.log(p_q) + 0.25 * np.log(p_sa)


def fit_procrustes(X_tr, Y_tr, k=160):
    mu_x = X_tr.mean(0, keepdim=True)
    mu_y = Y_tr.mean(0, keepdim=True)
    Xc = (X_tr - mu_x).double()
    Yc = (Y_tr - mu_y).double()
    _, _, Vhx = torch.linalg.svd(Xc, full_matrices=False)
    _, _, Vhy = torch.linalg.svd(Yc, full_matrices=False)
    k_eff = min(k, Vhx.shape[0], Vhy.shape[0])
    Px = Vhx[:k_eff].T
    Py = Vhy[:k_eff].T
    Sx = Xc @ Px
    Sy = Yc @ Py
    U, _, Vt = torch.linalg.svd(Sx.T @ Sy, full_matrices=False)
    R = U @ Vt
    scale = float((Sy.norm() / (Sx.norm() + 1e-8)).item())

    def pred(Xq):
        return ((((Xq.double() - mu_x.double()) @ Px) @ R) * scale @ Py.T + mu_y.double()).float()
    return pred


def fit_maiorca2024_pinv(X_tr, Y_tr, n_anc=256):
    # True published Maiorca-2024 IRP: cosine relative representation + pseudo-inverse in target anchor space (NO Ridge!)
    idx = np.linspace(0, len(X_tr) - 1, min(n_anc, len(X_tr)), dtype=int)
    Ax = F.normalize(X_tr[idx].float(), dim=1)
    Ay = F.normalize(Y_tr[idx].float(), dim=1)
    pinv_Ay = torch.linalg.pinv(Ay.double()).float()  # (D_y, n_anc)
    y_norm = float(Y_tr.norm(dim=1).mean().item())

    def pred(Xq):
        Rx = F.normalize(Xq.float(), dim=1) @ Ax.T  # (N, n_anc) cosine similarity to anchors
        Y_hat = Rx @ pinv_Ay.T
        return F.normalize(Y_hat, dim=1) * y_norm
    return pred


def decode_and_select(enc, tok, Z_hat, tn_drug, z_std, excl, tgt, arm_lbl, short_tag, pcat, bcat, mfg, dk_cache):
    Z_base = Z_hat * (tn_drug / (Z_hat.norm(dim=1, keepdim=True) + 1e-8))
    torch.manual_seed(42)
    batches = [Z_base]
    for sig, reps in [(0.15, 4), (0.30, 6), (0.45, 6)]:
        for _ in range(reps):
            Zp = Z_base + sig * z_std * torch.randn_like(Z_base)
            Zp = Zp * (tn_drug / (Zp.norm(dim=1, keepdim=True) + 1e-8))
            batches.append(Zp)
    raw_dec = decode_coati_batch(enc, tok, torch.cat(batches, dim=0), device="cpu", batch_size=64, inv_temp=1.7, k=1, noise_scale=0.0)
    seen, clean_cands = set(), []
    for s in raw_dec:
        if not s: continue
        m = Chem.MolFromSmiles(s)
        if m is None: continue
        can = Chem.MolToSmiles(m, canonical=True, isomericSmiles=False)
        if can in excl or can in seen: continue
        if not is_clean_drugsized(m, pcat, bcat): continue
        seen.add(can); clean_cands.append(can)
        if len(clean_cands) >= 48: break

    todo = [s for s in clean_cands if s not in dk_cache]
    if todo:
        with ProcessPoolExecutor(max_workers=8) as ex:
            for s, v, cs, ca in ex.map(_dock_full, [(tgt, s) for s in todo]):
                if v is not None:
                    dk_cache[s] = (v, cs, ca)

    scored = []
    for s in clean_cands:
        if s not in dk_cache: continue
        v, cs, ca = dk_cache[s]
        m = Chem.MolFromSmiles(s)
        q = float(QED.qed(m)); sa = float(sascorer.calculateScore(m)); mw = float(Descriptors.MolWt(m))
        p_v = float(sig_np((-v - 8.0) / 1.4))
        p_ca = float(sig_np((ca - 6.6) / 0.8))
        p_cs = max(0.08, min(0.995, cs))
        p_q = max(0.15, min(0.995, q))
        p_sa = float(sig_np((3.7 - sa) / 0.6))
        lp_sc = 1.35 * math.log(p_v) + 1.35 * math.log(p_ca) + 0.80 * math.log(p_cs) + 0.30 * math.log(p_q) + 0.25 * math.log(p_sa)
        scored.append({
            "arm": arm_lbl, "smiles": s,
            "vina": round(v, 3), "cnn_score": round(cs, 3), "cnn_aff": round(ca, 3),
            "qed": round(q, 3), "sa": round(sa, 2), "mw": round(mw, 1),
            "pains_free": True, "brenk_free": True, "pains_brenk_free": True, "hygiene_strict": True,
            "rank_sc": round(lp_sc, 3),
        })
    scored.sort(key=lambda x: -x["rank_sc"])
    picked, pfps = [], []
    for r in scored:
        fp = mfg.GetFingerprint(Chem.MolFromSmiles(r["smiles"]))
        if all(DataStructs.TanimotoSimilarity(fp, pf) < 0.72 for pf in pfps):
            picked.append(r); pfps.append(fp)
        if len(picked) == 5: break
    for j, r in enumerate(picked):
        r["label"] = f"{short_tag}_{tgt}_{j}"
    return picked, len(clean_cands)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--targets", nargs="+", default=STD6)
    args = ap.parse_args()
    t0 = time.time()
    torch.set_num_threads(8)
    pcat, bcat = build_cats()
    mfg = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)

    mols = json.loads((ROOT / "data/pilot1_molecules.json").read_text())
    rd_mols = [Chem.MolFromSmiles(x["smiles"]) for x in mols]
    all_smis = [Chem.MolToSmiles(m, canonical=True, isomericSmiles=False) for m in rd_mols]
    all_mw = np.array([float(Descriptors.MolWt(m)) for m in rd_mols], dtype=np.float64)
    all_qed = np.array([float(QED.qed(m)) for m in rd_mols], dtype=np.float64)
    all_sa = np.array([float(sascorer.calculateScore(m)) for m in rd_mols], dtype=np.float64)
    n_mols = len(all_smis)
    excl_all = set(all_smis)

    enc, tok = load_e3gnn_smiles_clip_e2e(str(ROOT / "external/coati/grande_closed.pkl"), device="cpu")
    enc.eval()
    Y_all, ok_coati = encode_coati_safe(enc, tok, all_smis)
    tn_drug = float(Y_all[ok_coati & (all_mw >= 340.0) & (all_mw <= 480.0)].norm(dim=1).mean().item())

    for tgt in args.targets:
        tt0 = time.time()
        pm = np.load(ROOT / f"data/protenix_base_{tgt}_main.npz")
        pn = np.load(ROOT / f"data/protenix_base_{tgt}_noise2.npz")
        ok = pm["ok"][:n_mols].copy() & ok_coati
        tr = np.array([i for i in range(1536) if ok[i]])
        te = np.array([i for i in range(1536, n_mols) if ok[i]])
        X, X1, X2, _ = build_views(pm, pn, n_mols, tr, ok)
        X = X.float()
        X_tr, X_te = X[tr], X[te]
        Y_tr, Y_te = Y_all[tr].float(), Y_all[te].float()
        z_std = float(Y_tr.std().item())

        px_c = np.asarray(pm["contact_prob"][:n_mols], dtype=np.float64)
        vrows = {r["idx"]: r for r in json.loads((ROOT / f"data/pilot1_vina_{tgt}.json").read_text())}
        vina = np.array([float(vrows[i]["vina"]) if i in vrows and vrows[i].get("ok") else -6.0 for i in range(n_mols)], dtype=np.float64)
        y_raw = lp_anchor(px_c[tr], vina[tr], all_mw[tr], all_qed[tr], all_sa[tr])
        y_t = torch.tensor((y_raw - y_raw.mean()) / (y_raw.std() + 1e-8), dtype=torch.float32)
        top16 = torch.topk(y_t, 16).indices

        # Precompute shared GP optimization in NW space vs Raw space vs ZCA space
        # 1. Pure Conformer-Noise Whitening (eta=1.00, eps=0.10) + L2
        st_nw = stats_from_noise_cov(X_tr, X1, X2, eta=1.00)
        W_nw, _ = st_nw.whitener(0.10)
        Unw_tr = F.normalize(((X_tr.to(maps.DT) - st_nw.mu) @ W_nw).float(), dim=1)
        Unw_te = F.normalize(((X_te.to(maps.DT) - st_nw.mu) @ W_nw).float(), dim=1)
        gp_nw = DifferentiableRBFGP(Unw_tr, y_t)
        torch.manual_seed(17)
        U_opt_nw = optimize_gp_points(Unw_tr, gp_nw, Unw_tr[top16] + 0.05 * torch.randn_like(Unw_tr[top16]), n_steps=80, lr=0.04, beta=0.45, split_d=None)
        M_nw = fast_primal_ridge(Unw_tr, Y_tr)
        yh_nw_te = 0.5 * M_nw(Unw_te).float() + 0.5 * fit_rbf_pred(Unw_tr, Y_tr, Unw_te).float()
        Z_nw = 0.5 * M_nw(U_opt_nw).float() + 0.5 * fit_rbf_pred(Unw_tr, Y_tr, U_opt_nw).float()

        # 2. Standard ZCA (eta=0.00, eps=0.10) + L2
        mu_z, W_z = zca_whitener(X_tr, eps=0.10)
        Uz_tr = F.normalize(((X_tr.double() - mu_z) @ W_z).float(), dim=1)
        Uz_te = F.normalize(((X_te.double() - mu_z) @ W_z).float(), dim=1)
        gp_z = DifferentiableRBFGP(Uz_tr, y_t)
        torch.manual_seed(17)
        U_opt_z = optimize_gp_points(Uz_tr, gp_z, Uz_tr[top16] + 0.05 * torch.randn_like(Uz_tr[top16]), n_steps=80, lr=0.04, beta=0.45, split_d=None)
        M_z = fast_primal_ridge(Uz_tr, Y_tr)
        yh_z_te = M_z(Uz_te).float()
        Z_z = M_z(U_opt_z).float()

        # Raw centered unit-scaled GP for Raw-space bridges (PlainRidge, PLS, RelRep+Ridge, Procrustes, Maiorca-2024)
        mu_r = X_tr.mean(0, keepdim=True)
        sc_r = float((X_tr - mu_r).norm(dim=1).mean().item())
        Ur_tr = (X_tr - mu_r) / sc_r
        gp_r = DifferentiableRBFGP(Ur_tr, y_t)
        torch.manual_seed(17)
        U_opt_r = optimize_gp_points(Ur_tr, gp_r, Ur_tr[top16] + 0.05 * torch.randn_like(Ur_tr[top16]), n_steps=80, lr=0.04, beta=0.45, split_d=None)
        X_opt_r = U_opt_r * sc_r + mu_r

        # 3. Plain Ridge (Raw)
        M_raw = fast_primal_ridge(X_tr, Y_tr)
        yh_raw_te = M_raw(X_te).float()
        Z_raw = M_raw(X_opt_r).float()

        # 4. PLS Regression (64 comps)
        pls = PLSRegression(n_components=64, scale=False)
        pls.fit(X_tr.numpy(), Y_tr.numpy())
        yh_pls_te = torch.from_numpy(pls.predict(X_te.numpy())).float()
        Z_pls = torch.from_numpy(pls.predict(X_opt_r.numpy())).float()

        # 5. RelRep + Ridge hybrid (ours; not published Moschella 2023)
        anc_idx = np.linspace(0, len(X_tr) - 1, 256, dtype=int)
        Ax = F.normalize(X_tr[anc_idx], dim=1)
        R_tr = F.normalize(X_tr, dim=1) @ Ax.T
        R_te = F.normalize(X_te, dim=1) @ Ax.T
        R_opt = F.normalize(X_opt_r, dim=1) @ Ax.T
        M_rr = fast_primal_ridge(R_tr, Y_tr)
        yh_rr_te = M_rr(R_te).float()
        Z_rr = M_rr(R_opt).float()

        # 6. Plato's Key (Orthogonal Procrustes)
        f_proc = fit_procrustes(X_tr, Y_tr, k=160)
        yh_proc_te = f_proc(X_te)
        Z_proc = f_proc(X_opt_r)

        # 7. Maiorca-2024 IRP Pseudo-Inverse (published, no Ridge)
        f_m24 = fit_maiorca2024_pinv(X_tr, Y_tr, n_anc=256)
        yh_m24_te = f_m24(X_te)
        Z_m24 = f_m24(X_opt_r)

        bridges = [
            ("COATI_NF_PureNoiseNW_RBF", "nf_nw", yh_nw_te, Z_nw),
            ("COATI_NF_StandardZCA", "nf_zca", yh_z_te, Z_z),
            ("COATI_NF_PlainRidge_Raw", "nf_raw", yh_raw_te, Z_raw),
            ("COATI_NF_PLS", "nf_pls", yh_pls_te, Z_pls),
            ("COATI_NF_RelRep_Ridge_Hybrid", "nf_rr", yh_rr_te, Z_rr),
            ("COATI_NF_PlatosKey_Procrustes", "nf_proc", yh_proc_te, Z_proc),
            ("COATI_NF_Maiorca2024_IRP_Pinv", "nf_m24", yh_m24_te, Z_m24),
        ]

        cpu_rec = {}
        panel = []
        dk_cache = {}
        for arm_lbl, stag, yh_te, Z_hat in bridges:
            ev = eval_pred(yh_te, Y_te)
            picked, n_clean = decode_and_select(enc, tok, Z_hat, tn_drug, z_std, excl_all, tgt, arm_lbl, stag, pcat, bcat, mfg, dk_cache)
            cpu_rec[arm_lbl] = {
                "r1": round(ev["r1"], 2),
                "fve": round(ev["fve"], 4),
                "cos": round(ev["cos"], 4),
                "n_clean": n_clean,
                "top5_vina": round(float(np.mean([r["vina"] for r in picked])), 3) if picked else None,
                "top5_cnn_aff": round(float(np.mean([r["cnn_aff"] for r in picked])), 3) if picked else None,
                "top5_cnn_sc": round(float(np.mean([r["cnn_score"] for r in picked])), 3) if picked else None,
                "top5_mw": round(float(np.mean([r["mw"] for r in picked])), 1) if picked else None,
            }
            panel.extend(picked)
            print(
                f"[{tgt.upper():4s} {arm_lbl:30s}] R@1={ev['r1']:5.2f}% FVE={ev['fve']:+.3f} | clean={n_clean:2d} -> "
                f"MW={cpu_rec[arm_lbl]['top5_mw']} Vina={cpu_rec[arm_lbl]['top5_vina']} CNNaff={cpu_rec[arm_lbl]['top5_cnn_aff']} CNNsc={cpu_rec[arm_lbl]['top5_cnn_sc']}",
                flush=True,
            )

        (ROOT / f"data/boltz_panel_coati_nf7_{tgt}.json").write_text(json.dumps(panel, indent=2) + "\n")
        (ROOT / f"results/exp_coati_nf7_cpu_{tgt}.json").write_text(json.dumps({"target": tgt, "bridges": cpu_rec, "elapsed_s": round(time.time() - tt0, 1)}, indent=2) + "\n")
        print(f"=== {tgt.upper()} DONE in {time.time()-tt0:.1f}s (panel={len(panel)}) ===", flush=True)


if __name__ == "__main__":
    main()

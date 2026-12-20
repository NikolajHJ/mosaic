"""Referee-proof 4-bridge head-to-head fairness control (Strictly Zero-Boltz-2 Mode, VAE-v3-Broad):
Applies the EXACT SAME Anti-Collapse GP-UCB + Size-Balanced Zero-Boltz-2 Objective + Latent Norm Restoration
fairly to 4 bridges on a single target:
  1. irp_nw_br_rbf_normfix   (NW GP space + NW-Ridge/RBF + Norm Restoration)
  2. raw_nw_br_rbf_normfix   (Raw GP space + NW-Ridge/RBF + Norm Restoration)
  3. plain_ridge_normfix     (Raw GP space + Plain Ridge + Norm Restoration)
  4. relrep_ridge_normfix    (Raw GP space + Cosine Relative Reps + Ridge + Norm Restoration)
  5. platos_key_anticollapse (Raw GP space + Orthogonal Procrustes — naturally norm-preserving)
Outputs pub_panel_nf4_{target}.json (25 mols) for held-out Boltz-2 + 3D geometry check on RTX 4080.
"""
import argparse, json, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, "/work3/s224177/stitching_mol_20261219")
sys.path.insert(0, "/work3/s224177/stitching_mol_20261219/pydeps")
sys.path.insert(0, "/work3/s224177/stitching_mol_20261219/scripts")

import numpy as np, torch
import torch.nn.functional as F
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import Descriptors, QED, rdFingerprintGenerator
from rdkit.Contrib.SA_Score import sascorer

from dock_pilot1_vina import dock_one
from exp_nw_normrestore_anticollapse import load_vae, optimize_anticollapse_gp, decode_lc16
from ks import maps
from pilot1_multitarget_v3_eval import fit_rbf_pred
from pilot1_stitch_eval import stats_from_noise_cov
from pilot12_boltz2_multimodel_cpu import build_views
from pilot4_boltz2_guided_embed_opt import DifferentiableRBFGP

RDLogger.DisableLog("rdApp.*")
ROOT = Path("/work3/s224177/stitching_mol_20261219")


def _dock_worker(t_s):
    target, smi = t_s
    try:
        res = dock_one((0, smi, target))
        return smi, res.get("vina")
    except Exception:
        return smi, None


def restore_norm(Yh: torch.Tensor, target_norm: float) -> torch.Tensor:
    return Yh * (target_norm / (Yh.norm(dim=1, keepdim=True) + 1e-8))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", required=True)
    args = ap.parse_args()
    tgt = args.target
    t0 = time.time()
    torch.set_num_threads(8)

    mols = json.loads((ROOT / "data/pilot1_molecules.json").read_text())
    n_mols = len(mols)
    all_smis = [Chem.MolToSmiles(Chem.MolFromSmiles(m["smiles"]), canonical=True, isomericSmiles=False) for m in mols]
    mfg = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)

    vae, vocab, tok2id, max_len, Y = load_vae("selfies_vae_chem_v3_broad_z192.pt", mols)

    px_main = np.load(ROOT / f"data/protenix_base_{tgt}_main.npz")
    px_n2 = np.load(ROOT / f"data/protenix_base_{tgt}_noise2.npz")
    vina_rows = {r["idx"]: r for r in json.loads((ROOT / f"data/pilot1_vina_{tgt}.json").read_text())}
    ok = px_main["ok"][:n_mols].copy()
    tr_idx = np.array([i for i in range(1536) if ok[i]])
    exclude_smis = set(all_smis[i] for i in tr_idx)

    X_px, X_px1, X_px2, _ = build_views(px_main, px_n2, n_mols, tr_idx, ok)
    # 1. NW space
    st_px = stats_from_noise_cov(X_px[tr_idx], X_px1, X_px2, eta=0.85)
    W_px, _ = st_px.whitener(0.10)
    Z_nw = F.normalize(((X_px.to(maps.DT) - st_px.mu) @ W_px).float(), dim=1)
    # 2. Raw standardized space (exact same centering/norm for fair GP-UCB!)
    mu_raw = X_px[tr_idx].mean(0, keepdim=True)
    sd_raw = X_px[tr_idx].std(0, keepdim=True).clamp_min(1e-6)
    Z_raw = F.normalize(((X_px - mu_raw) / sd_raw).float(), dim=1)

    Y_tr = Y[tr_idx]
    tn = float(Y_tr.norm(dim=1).mean().item())

    # Exact same strictly zero-Boltz-2 size-balanced objective for ALL 5 arms!
    px_c = np.asarray(px_main["contact_prob"][:n_mols], dtype=np.float64)[tr_idx]
    v_tr = np.array([float(vina_rows[int(i)]["vina"]) if int(i) in vina_rows and vina_rows[int(i)].get("ok") else -6.0 for i in tr_idx])
    q_tr = np.array([float(mols[int(i)]["qed"]) for i in tr_idx])
    ha_tr = np.array([float(mols[int(i)]["heavy_atoms"]) for i in tr_idx])
    def zs(a): return (a - a.mean()) / (a.std() + 1e-8)
    size_bonus = -np.abs(ha_tr - 27.0) / 6.0
    y_obj = torch.tensor(0.35 * zs(px_c) - 0.65 * zs(v_tr) + 0.25 * zs(q_tr) + 0.25 * zs(size_bonus), dtype=torch.float32)

    gp_nw = DifferentiableRBFGP(Z_nw[tr_idx], y_obj)
    gp_raw = DifferentiableRBFGP(Z_raw[tr_idx], y_obj)
    print(f"[{tgt.upper()} NF4] GP LOO-R2: NW={gp_nw.loo_r2:.3f}, Raw={gp_raw.loo_r2:.3f}", flush=True)

    torch.manual_seed(17)
    U_opt_nw = optimize_anticollapse_gp(Z_nw[tr_idx], gp_nw, y_obj, n_pts=32, n_steps=75, lr=0.035, beta=0.5)
    torch.manual_seed(17)
    U_opt_raw = optimize_anticollapse_gp(Z_raw[tr_idx], gp_raw, y_obj, n_pts=32, n_steps=75, lr=0.035, beta=0.5)

    # Fit all 5 bridges cleanly on identical tr_idx
    # 1. irp_nw_br_rbf_normfix (NW GP -> NW Ridge+RBF -> norm restore)
    M_nw = maps.fit_ridge(Z_nw[tr_idx], Y_tr)
    Yh_nw = restore_norm(0.5 * M_nw(U_opt_nw).float() + 0.5 * fit_rbf_pred(Z_nw[tr_idx], Y_tr, U_opt_nw).float(), tn)

    # 2. raw_nw_br_rbf_normfix (Raw GP -> map Raw to NW via ridge/whitener -> NW Ridge+RBF -> norm restore)
    M_raw2nw = maps.fit_ridge(Z_raw[tr_idx], Z_nw[tr_idx])
    U_raw_in_nw = F.normalize(M_raw2nw(U_opt_raw).float(), dim=1)
    Yh_rawnw = restore_norm(0.5 * M_nw(U_raw_in_nw).float() + 0.5 * fit_rbf_pred(Z_nw[tr_idx], Y_tr, U_raw_in_nw).float(), tn)

    # 3. plain_ridge_normfix (Raw GP -> Plain Ridge -> norm restore)
    M_pr = maps.fit_ridge(Z_raw[tr_idx], Y_tr)
    Yh_pr = restore_norm(M_pr(U_opt_raw).float(), tn)

    # 4. relrep_ridge_normfix (Raw GP -> Cosine Relative Reps to 512 anchors -> Ridge -> norm restore)
    anc_rr = Z_raw[tr_idx[:512]]
    R_tr = Z_raw[tr_idx] @ anc_rr.T
    R_opt = U_opt_raw @ anc_rr.T
    M_rr = maps.fit_ridge(R_tr, Y_tr)
    Yh_rr = restore_norm(M_rr(R_opt).float(), tn)

    # 5. platos_key_anticollapse (Raw GP -> PCA/SVD Orthogonal Procrustes -> Y)
    Xc = Z_raw[tr_idx] - Z_raw[tr_idx].mean(0, keepdim=True)
    Yc = Y_tr - Y_tr.mean(0, keepdim=True)
    d_y = Yc.shape[1]
    _, _, Vt_x = torch.linalg.svd(Xc, full_matrices=False)
    Px = Vt_x[:d_y].T  # [Dx, Dy]
    Xp = Xc @ Px
    # Match scales per singular direction / global norm then orthogonal Procrustes
    U_sv, _, Vt_sv = torch.linalg.svd(Xp.T @ Yc, full_matrices=False)
    R_proc = U_sv @ Vt_sv
    scale = Yc.norm() / Xp.norm().clamp_min(1e-8)
    Yh_pk = ((U_opt_raw - Z_raw[tr_idx].mean(0, keepdim=True)) @ Px) @ R_proc * scale + Y_tr.mean(0, keepdim=True)
    Yh_pk = restore_norm(Yh_pk.float(), tn)

    arms_z = {
        "irp_nw_br_rbf_normfix": Yh_nw,
        "raw_nw_br_rbf_normfix": Yh_rawnw,
        "plain_ridge_normfix": Yh_pr,
        "relrep_ridge_normfix": Yh_rr,
        "platos_key_normfix": Yh_pk,
    }

    arms_smis = {k: decode_lc16(vae, vocab, tok2id, max_len, Zq, exclude_smis) for k, Zq in arms_z.items()}
    all_u = list(dict.fromkeys(s for sl in arms_smis.values() for s in sl))
    print(f"[{tgt.upper()} NF4] Decoded unique: { {k: len(v) for k, v in arms_smis.items()} } -> docking {len(all_u)}...", flush=True)

    vina_map = {}
    with ProcessPoolExecutor(max_workers=8) as ex:
        for smi, val in ex.map(_dock_worker, [(tgt, s) for s in all_u]):
            if val is not None:
                vina_map[smi] = float(val)

    panel = []
    for arm, sl in arms_smis.items():
        scored = []
        for s in sl:
            if s not in vina_map:
                continue
            m = Chem.MolFromSmiles(s)
            q = float(QED.qed(m))
            sa = float(sascorer.calculateScore(m))
            ha = m.GetNumHeavyAtoms()
            mw = float(Descriptors.MolWt(m))
            v = vina_map[s]
            scored.append({"arm": arm, "smiles": s, "vina": round(v, 3), "qed": round(q, 3), "sa": round(sa, 3), "heavy_atoms": ha, "mw": round(mw, 1), "rank_sc": -v + 1.8 * q - 0.5 * sa})
        scored.sort(key=lambda x: -x["rank_sc"])
        picked, pfps = [], []
        for c in scored:
            fp = mfg.GetFingerprint(Chem.MolFromSmiles(c["smiles"]))
            if all(DataStructs.TanimotoSimilarity(fp, pf) < 0.70 for pf in pfps):
                picked.append(c); pfps.append(fp)
            if len(picked) == 5:
                break
        for j, c in enumerate(picked):
            c["label"] = f"nf4_{tgt}_{arm}_{j}"
            panel.append(c)
        print(f"  [{tgt.upper()} | {arm:24s}] n={len(picked)} Vina={np.mean([c['vina'] for c in picked]):.2f} MW={np.mean([c['mw'] for c in picked]):.0f} QED={np.mean([c['qed'] for c in picked]):.3f}", flush=True)

    out_p = ROOT / f"data/pub_panel_nf4_{tgt}.json"
    out_p.write_text(json.dumps(panel, indent=2) + "\n")
    print(f"Saved {out_p} ({len(panel)} mols) in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()

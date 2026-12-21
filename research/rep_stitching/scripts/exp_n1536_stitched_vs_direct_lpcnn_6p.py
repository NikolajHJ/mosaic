"""Zero-Confound Full-Budget (N=1,536) Showdown:
`Stitched_N1536_NW_LogProd_PX_Vina_CNN` vs `Direct_COATI_N1536_LogProd_Vina_CNN` across ALL 6 DBMol Targets!

Strictly Zero-Boltz-2 and 100% matched on every experimental hyperparameter:
  - Identical N=1,536 anchor set (`tr_h`), identical precomputed Vina + QED + SA scores,
    identical COATI 142M decoder + noise schedule, identical strict hygiene gate (SA<=3.60,
    PAINS+Brenk-free, strain-free, no hypervalent-S, 60-candidate budget), and identical
    blind `LogProd(Vina, GNINA_CNNscore, QED, SA)` top-5 (Tanimoto<0.72) selector!
  - ONLY difference between the two arms:
      1. Stitched_N1536_NW_LogProd_PX_Vina_CNN:
           GP-UCB runs in Pure Conformer-Noise Whitened (eta=1.00, eps=0.10) Protenix Base
           protein-pocket space with `LogProd(Protenix_Contact, Vina, QED, SA)`, then stitches
           `U_opt -> Z_hat` via NW-Ridge + RBF residual (`0.5*Ridge + 0.5*RBF`).
      2. Direct_COATI_N1536_LogProd_Vina_CNN:
           GP-UCB runs directly in L2-normalized COATI ligand space with `LogProd(Vina, QED, SA)`
           (ZERO folding model / ZERO Protenix representation / ZERO Protenix contact!).

Emits `data/boltz_panel_n1536_cmp_{tgt}.json` (10 mols/target = 60 total across 6 targets)
for apples-to-apples High-Fidelity Boltz-2 (rec=3, steps=50, --affinity_mw_correction) + 3D PktJacc!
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
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import Descriptors, QED, rdFingerprintGenerator
from rdkit.Contrib.SA_Score import sascorer

from coati.models.io.coati import load_e3gnn_smiles_clip_e2e
from dock_pilot1_vina import dock_one
from exp_coati_denovo_pilot import decode_coati_batch, optimize_gp_points
from exp_coati_r2_medchem_clean import build_cats, encode_coati_safe
from exp_coati_r6_logprod_6p import is_hygiene_clean
from exp_zero_shot_lopo_universal_bridge import fast_primal_ridge
from ks import maps
from pilot1_multitarget_v3_eval import fit_rbf_pred
from pilot1_stitch_eval import stats_from_noise_cov
from pilot12_boltz2_multimodel_cpu import build_views
from pilot4_boltz2_guided_embed_opt import DifferentiableRBFGP

RDLogger.DisableLog("rdApp.*")
ROOT = Path("/work3/s224177/stitching_mol_20261219")
STD6 = ["brd4", "2p15", "3zme", "4zzn", "2iok", "3a2i"]


def _dock_cnn(args):
    tgt, smi = args
    try:
        r = dock_one((0, smi, tgt, "rescore"))
        if r and r.get("ok") and r.get("vina") is not None:
            return smi, float(r["vina"]), float(r["cnn_score"]) if r.get("cnn_score") is not None else 0.5
    except Exception:
        pass
    return smi, None, None


def sig_np(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -20.0, 20.0)))


def lp_anchor_stitched(px_c, vina, qed, sa):
    p_px = np.clip(px_c / 0.25, 0.05, 0.995)
    p_v = np.clip(sig_np((-vina - 7.5) / 1.5), 0.05, 0.995)
    p_q = np.clip(qed, 0.10, 0.995)
    p_sa = np.clip(sig_np((3.5 - sa) / 0.6), 0.10, 0.995)
    return 1.00 * np.log(p_px) + 1.30 * np.log(p_v) + 0.50 * np.log(p_q) + 0.35 * np.log(p_sa)


def lp_anchor_direct(vina, qed, sa):
    p_v = np.clip(sig_np((-vina - 7.5) / 1.5), 0.05, 0.995)
    p_q = np.clip(qed, 0.10, 0.995)
    p_sa = np.clip(sig_np((3.5 - sa) / 0.6), 0.10, 0.995)
    return 1.30 * np.log(p_v) + 0.50 * np.log(p_q) + 0.35 * np.log(p_sa)


def decode_and_rank(enc, tok, Z_hat, tn, z_std, excl, tgt, arm_lbl, short_tag, pcat, bcat, mfg):
    torch.manual_seed(42)
    batches = [Z_hat]
    for sig, reps in [(0.15, 4), (0.30, 6), (0.45, 6)]:
        for _ in range(reps):
            Zp = Z_hat + sig * z_std * torch.randn_like(Z_hat)
            Zp = Zp * (tn / (Zp.norm(dim=1, keepdim=True) + 1e-8))
            batches.append(Zp)
    raw_dec = decode_coati_batch(enc, tok, torch.cat(batches, dim=0), device="cpu", batch_size=64, inv_temp=1.8, k=1, noise_scale=0.0)
    seen, clean_cands = set(), []
    for s in raw_dec:
        if not s: continue
        m = Chem.MolFromSmiles(s)
        if m is None: continue
        can = Chem.MolToSmiles(m, canonical=True, isomericSmiles=False)
        if can in excl or can in seen: continue
        if not is_hygiene_clean(m, pcat, bcat): continue
        seen.add(can); clean_cands.append(can)
        if len(clean_cands) >= 60: break

    cand_dk = {}
    with ProcessPoolExecutor(max_workers=8) as ex:
        for s, v, c in ex.map(_dock_cnn, [(tgt, s) for s in clean_cands]):
            if v is not None:
                cand_dk[s] = (v, c)

    scored = []
    for s in clean_cands:
        if s not in cand_dk: continue
        v, c = cand_dk[s]
        m = Chem.MolFromSmiles(s)
        q = float(QED.qed(m)); sa = float(sascorer.calculateScore(m)); mw = float(Descriptors.MolWt(m))
        p_v = float(sig_np((-v - 7.5) / 1.5))
        p_c = max(0.05, min(0.995, c))
        p_q = max(0.10, min(0.995, q))
        p_sa = float(sig_np((3.5 - sa) / 0.6))
        lp_sc = 1.15 * math.log(p_v) + 1.40 * math.log(p_c) + 0.50 * math.log(p_q) + 0.35 * math.log(p_sa)
        scored.append({
            "arm": arm_lbl, "smiles": s,
            "vina": round(v, 3), "cnn_score": round(c, 3),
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
    all_qed = np.array([float(QED.qed(m)) for m in rd_mols], dtype=np.float64)
    all_sa = np.array([float(sascorer.calculateScore(m)) for m in rd_mols], dtype=np.float64)
    n_mols = len(all_smis)
    excl_all = set(all_smis)

    enc, tok = load_e3gnn_smiles_clip_e2e(str(ROOT / "external/coati/grande_closed.pkl"), device="cpu")
    enc.eval()
    Y_all, ok_coati = encode_coati_safe(enc, tok, all_smis)
    tn = float(Y_all[ok_coati].norm(dim=1).mean().item())

    for tgt in args.targets:
        tt0 = time.time()
        pm = np.load(ROOT / f"data/protenix_base_{tgt}_main.npz")
        pn = np.load(ROOT / f"data/protenix_base_{tgt}_noise2.npz")
        ok = pm["ok"][:n_mols].copy() & ok_coati
        tr = np.array([i for i in range(1536) if ok[i]])
        X, X1, X2, _ = build_views(pm, pn, n_mols, tr, ok)
        X = X.float()
        px_c = np.asarray(pm["contact_prob"][:n_mols], dtype=np.float64)
        vrows = {r["idx"]: r for r in json.loads((ROOT / f"data/pilot1_vina_{tgt}.json").read_text())}
        vina = np.array([float(vrows[i]["vina"]) if i in vrows and vrows[i].get("ok") else -6.0 for i in range(n_mols)], dtype=np.float64)

        z_std = float(Y_all[tr].std().item())

        # Arm 1: Stitched_N1536_NW_LogProd_PX_Vina_CNN (Pure Conformer-Noise Whitening eta=1.00 + Ridge+RBF)
        st_nw = stats_from_noise_cov(X[tr], X1, X2, eta=1.00)
        W_nw, _ = st_nw.whitener(0.10)
        U_tr = F.normalize(((X[tr].to(maps.DT) - st_nw.mu) @ W_nw).float(), dim=1)
        M_lin = fast_primal_ridge(U_tr, Y_all[tr])

        y_st_raw = lp_anchor_stitched(px_c[tr], vina[tr], all_qed[tr], all_sa[tr])
        y_st = torch.tensor((y_st_raw - y_st_raw.mean()) / (y_st_raw.std() + 1e-8), dtype=torch.float32)
        gp_st = DifferentiableRBFGP(U_tr, y_st)
        top16_st = torch.topk(y_st, 16).indices
        torch.manual_seed(17)
        U_opt = optimize_gp_points(U_tr, gp_st, U_tr[top16_st] + 0.05 * torch.randn_like(U_tr[top16_st]), n_steps=80, lr=0.04, beta=0.45, split_d=None)
        Z_st = 0.5 * M_lin(U_opt).float() + 0.5 * fit_rbf_pred(U_tr, Y_all[tr], U_opt).float()
        Z_st = Z_st * (tn / (Z_st.norm(dim=1, keepdim=True) + 1e-8))
        p_st, n_st = decode_and_rank(enc, tok, Z_st, tn, z_std, excl_all, tgt, "Stitched_N1536_NW_LogProd_PX_Vina_CNN", "st1536lpcnn", pcat, bcat, mfg)

        # Arm 2: Direct_COATI_N1536_LogProd_Vina_CNN (ZERO folding model / ZERO Protenix!)
        Y_tr_n = F.normalize(Y_all[tr].float(), dim=1)
        y_dr_raw = lp_anchor_direct(vina[tr], all_qed[tr], all_sa[tr])
        y_dr = torch.tensor((y_dr_raw - y_dr_raw.mean()) / (y_dr_raw.std() + 1e-8), dtype=torch.float32)
        gp_dr = DifferentiableRBFGP(Y_tr_n, y_dr)
        top16_dr = torch.topk(y_dr, 16).indices
        torch.manual_seed(17)
        Z_dr = optimize_gp_points(Y_tr_n, gp_dr, Y_tr_n[top16_dr] + 0.05 * torch.randn_like(Y_tr_n[top16_dr]), n_steps=80, lr=0.04, beta=0.45, split_d=None)
        Z_dr = Z_dr * (tn / (Z_dr.norm(dim=1, keepdim=True) + 1e-8))
        p_dr, n_dr = decode_and_rank(enc, tok, Z_dr, tn, z_std, excl_all, tgt, "Direct_COATI_N1536_LogProd_Vina_CNN", "dc1536lpcnn", pcat, bcat, mfg)

        panel = p_st + p_dr
        p_out = ROOT / f"data/boltz_panel_n1536_cmp_{tgt}.json"
        p_out.write_text(json.dumps(panel, indent=2) + "\n")
        print(
            f"[{tgt.upper():4s} N=1536 CMP] ST({n_st}) Vina={np.mean([r['vina'] for r in p_st]):+.2f} CNN={np.mean([r['cnn_score'] for r in p_st]):.3f} | "
            f"DR({n_dr}) Vina={np.mean([r['vina'] for r in p_dr]):+.2f} CNN={np.mean([r['cnn_score'] for r in p_dr]):.3f} ({time.time()-tt0:.0f}s)",
            flush=True,
        )

    print(f"DONE in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()

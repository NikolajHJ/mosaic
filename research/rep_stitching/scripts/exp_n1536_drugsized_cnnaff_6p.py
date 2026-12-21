"""Drug-Sized (365-475 Da) Zero-Boltz-2 Showdown with GNINA CNNaffinity + CNNscore + Vina:
Fixes the Phase 12C fragment-collapse discovery (where weighting pose-only CNNscore + QED + SA
without a lower MW floor shrank MW from 441 Da to 327.7 Da — great for 3D/ipSAE/BRD4, too small
for deep pockets 2P15/2IOK/3A2I!).

Tests TWO 100% matched zero-Boltz-2 arms across ALL 6 DBMol targets:
  1. Stitched_N1536_NW_DrugSized_CNNAff : Pure Conformer-Noise Whitening (eta=1.00) Protenix Base
     pocket space + LogProd(Protenix_Contact, Vina, MW_drug) -> NW-Ridge+RBF -> COATI 142M decode
     with strict hygiene gate (365 <= MW <= 475, SA <= 3.60, PAINS+Brenk-free, strain-free) ->
     blind LogProd(Vina, GNINA_CNNaffinity, GNINA_CNNscore, QED, SA)!
  2. Direct_COATI_N1536_DrugSized_CNNAff: Exact zero-confound matched control (ZERO folding model /
     ZERO Protenix representation / ZERO Protenix contact), identical N=1,536 anchors, identical
     365..475 Da hygiene gate, identical 60-candidate budget, identical blind LogProd(Vina, CNNaff, CNNsc)!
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


def lp_anchor_stitched(px_c, vina, mw, qed, sa):
    p_px = np.clip(px_c / 0.25, 0.05, 0.995)
    p_v = np.clip(sig_np((-vina - 7.8) / 1.4), 0.05, 0.995)
    p_mw = np.clip(sig_np((mw - 340.0) / 35.0), 0.15, 0.995)
    p_q = np.clip(qed, 0.15, 0.995)
    p_sa = np.clip(sig_np((3.7 - sa) / 0.6), 0.15, 0.995)
    return 1.05 * np.log(p_px) + 1.45 * np.log(p_v) + 0.55 * np.log(p_mw) + 0.30 * np.log(p_q) + 0.25 * np.log(p_sa)


def lp_anchor_direct(vina, mw, qed, sa):
    p_v = np.clip(sig_np((-vina - 7.8) / 1.4), 0.05, 0.995)
    p_mw = np.clip(sig_np((mw - 340.0) / 35.0), 0.15, 0.995)
    p_q = np.clip(qed, 0.15, 0.995)
    p_sa = np.clip(sig_np((3.7 - sa) / 0.6), 0.15, 0.995)
    return 1.45 * np.log(p_v) + 0.55 * np.log(p_mw) + 0.30 * np.log(p_q) + 0.25 * np.log(p_sa)


def decode_and_rank_drugsized(enc, tok, Z_hat, tn_drug, z_std, excl, tgt, arm_lbl, short_tag, pcat, bcat, mfg):
    torch.manual_seed(42)
    batches = [Z_hat]
    for sig, reps in [(0.15, 5), (0.30, 8), (0.45, 8)]:
        for _ in range(reps):
            Zp = Z_hat + sig * z_std * torch.randn_like(Z_hat)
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
        mw = float(Descriptors.MolWt(m))
        if not (365.0 <= mw <= 475.0): continue
        if not is_hygiene_clean(m, pcat, bcat): continue
        seen.add(can); clean_cands.append(can)
        if len(clean_cands) >= 60: break

    cand_dk = {}
    with ProcessPoolExecutor(max_workers=8) as ex:
        for s, v, cs, ca in ex.map(_dock_full, [(tgt, s) for s in clean_cands]):
            if v is not None:
                cand_dk[s] = (v, cs, ca)

    scored = []
    for s in clean_cands:
        if s not in cand_dk: continue
        v, cs, ca = cand_dk[s]
        m = Chem.MolFromSmiles(s)
        q = float(QED.qed(m)); sa = float(sascorer.calculateScore(m)); mw = float(Descriptors.MolWt(m))
        # Balanced affinity (Vina + GNINA CNNaffinity) AND pose quality (GNINA CNNscore) + clean medchem!
        p_v = float(sig_np((-v - 8.2) / 1.4))
        p_ca = float(sig_np((ca - 6.8) / 0.8))
        p_cs = max(0.08, min(0.995, cs))
        p_q = max(0.15, min(0.995, q))
        p_sa = float(sig_np((3.6 - sa) / 0.6))
        lp_sc = 1.35 * math.log(p_v) + 1.35 * math.log(p_ca) + 0.85 * math.log(p_cs) + 0.30 * math.log(p_q) + 0.25 * math.log(p_sa)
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
    tn_drug = float(Y_all[ok_coati & (all_mw >= 365.0) & (all_mw <= 475.0)].norm(dim=1).mean().item())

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

        # Arm 1: Stitched_N1536_NW_DrugSized_CNNAff
        st_nw = stats_from_noise_cov(X[tr], X1, X2, eta=1.00)
        W_nw, _ = st_nw.whitener(0.10)
        U_tr = F.normalize(((X[tr].to(maps.DT) - st_nw.mu) @ W_nw).float(), dim=1)
        M_lin = fast_primal_ridge(U_tr, Y_all[tr])

        y_st_raw = lp_anchor_stitched(px_c[tr], vina[tr], all_mw[tr], all_qed[tr], all_sa[tr])
        y_st = torch.tensor((y_st_raw - y_st_raw.mean()) / (y_st_raw.std() + 1e-8), dtype=torch.float32)
        gp_st = DifferentiableRBFGP(U_tr, y_st)
        top16_st = torch.topk(y_st, 16).indices
        torch.manual_seed(17)
        U_opt = optimize_gp_points(U_tr, gp_st, U_tr[top16_st] + 0.05 * torch.randn_like(U_tr[top16_st]), n_steps=80, lr=0.04, beta=0.45, split_d=None)
        Z_st = 0.5 * M_lin(U_opt).float() + 0.5 * fit_rbf_pred(U_tr, Y_all[tr], U_opt).float()
        Z_st = Z_st * (tn_drug / (Z_st.norm(dim=1, keepdim=True) + 1e-8))
        p_st, n_st = decode_and_rank_drugsized(enc, tok, Z_st, tn_drug, z_std, excl_all, tgt, "Stitched_N1536_NW_DrugSized_CNNAff", "st1536dsca", pcat, bcat, mfg)

        # Arm 2: Direct_COATI_N1536_DrugSized_CNNAff (ZERO folding model / ZERO Protenix!)
        Y_tr_n = F.normalize(Y_all[tr].float(), dim=1)
        y_dr_raw = lp_anchor_direct(vina[tr], all_mw[tr], all_qed[tr], all_sa[tr])
        y_dr = torch.tensor((y_dr_raw - y_dr_raw.mean()) / (y_dr_raw.std() + 1e-8), dtype=torch.float32)
        gp_dr = DifferentiableRBFGP(Y_tr_n, y_dr)
        top16_dr = torch.topk(y_dr, 16).indices
        torch.manual_seed(17)
        Z_dr = optimize_gp_points(Y_tr_n, gp_dr, Y_tr_n[top16_dr] + 0.05 * torch.randn_like(Y_tr_n[top16_dr]), n_steps=80, lr=0.04, beta=0.45, split_d=None)
        Z_dr = Z_dr * (tn_drug / (Z_dr.norm(dim=1, keepdim=True) + 1e-8))
        p_dr, n_dr = decode_and_rank_drugsized(enc, tok, Z_dr, tn_drug, z_std, excl_all, tgt, "Direct_COATI_N1536_DrugSized_CNNAff", "dc1536dsca", pcat, bcat, mfg)

        panel = p_st + p_dr
        p_out = ROOT / f"data/boltz_panel_n1536_dsca_{tgt}.json"
        p_out.write_text(json.dumps(panel, indent=2) + "\n")
        print(
            f"[{tgt.upper():4s} DS-CNNAff] ST({n_st}) MW={np.mean([r['mw'] for r in p_st]):.0f} Vina={np.mean([r['vina'] for r in p_st]):+.2f} CNNaff={np.mean([r['cnn_aff'] for r in p_st]):.2f} CNNsc={np.mean([r['cnn_score'] for r in p_st]):.3f} | "
            f"DR({n_dr}) MW={np.mean([r['mw'] for r in p_dr]):.0f} Vina={np.mean([r['vina'] for r in p_dr]):+.2f} CNNaff={np.mean([r['cnn_aff'] for r in p_dr]):.2f} CNNsc={np.mean([r['cnn_score'] for r in p_dr]):.3f} ({time.time()-tt0:.0f}s)",
            flush=True,
        )

    print(f"DONE in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()

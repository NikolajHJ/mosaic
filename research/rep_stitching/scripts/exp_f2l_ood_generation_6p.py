"""Phase 10V — Fragment-to-Lead (F2L) Molecular-Weight OOD Extrapolation on Real Boltz-2 (6 Targets):
Directly tests whether our CPU discovery (Pure Conformer-Noise Whitening eta=1.00 + RBF achieves
75.8% R@1 on MW<=325 -> MW>=375 extrapolation, vs 47.0% for Standard ZCA eta=0.00 and 9.2% for
Plain Ridge Raw!) translates directly into REAL 3D Boltz-2 binding affinity when growing de novo
drug-sized ligands (375 <= MW <= 465 Da) strictly from fragment-sized anchors (MW <= 325 Da)!

Strict zero-leakage F2L protocol across ALL 6 DBMol targets:
  - Training anchors for bridge AND GP: ONLY molecules with MW <= 325 Da (~750 fragments/target;
    ZERO molecule with MW > 325 Da EVER seen by the bridge or GP!).
  - Target generation pool: strictly novel, 100% PAINS+Brenk-free, strain-free, DRUG-SIZED
    de novo molecules with 375 <= MW <= 465 Da!
  - Three strictly matched bridges:
      1. F2L_PlainRidge_Raw           (unnormalized Ridge on MW<=325 fragments)
      2. F2L_StandardZCA_eta000       (Standard ZCA eta=0.00, eps=0.10 + L2 on MW<=325 fragments)
      3. F2L_PureNoiseNW_eta100_RBF   (Pure Conformer-Noise Whitening eta=1.00, eps=0.10 + RBF on MW<=325)
  - ZERO Vina post-hoc rescoring! Candidates in 375..465 Da are ranked PURELY by their cosine
    fidelity to the bridge-predicted target embedding `Z_hat` + mild medchem (QED, SA) so bridge
    extrapolation fidelity is tested cleanly without post-hoc docking masking bridge failures!
"""
import json, sys, time, types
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


def zs(a):
    a = np.asarray(a, dtype=np.float64)
    return (a - a.mean()) / (a.std() + 1e-8)


def is_f2l_drugsized(mol, pcat, bcat):
    if mol is None: return False
    if pcat.HasMatch(mol) or bcat.HasMatch(mol): return False
    if any(mol.HasSubstructMatch(p) for p in STRAINED_SMARTS if p is not None): return False
    mw = float(Descriptors.MolWt(mol))
    if not (375.0 <= mw <= 465.0): return False
    if float(QED.qed(mol)) < 0.45: return False
    if float(sascorer.calculateScore(mol)) > 4.0: return False
    return True


def main():
    t0 = time.time()
    torch.set_num_threads(8)
    pcat, bcat = build_cats()
    mfg = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)

    mols = json.loads((ROOT / "data/pilot1_molecules.json").read_text())
    rd_mols = [Chem.MolFromSmiles(x["smiles"]) for x in mols]
    all_smis = [Chem.MolToSmiles(m, canonical=True, isomericSmiles=False) for m in rd_mols]
    n_mols = len(all_smis)
    mws = np.array([float(Descriptors.MolWt(m)) for m in rd_mols])
    excl_all = set(all_smis)

    enc, tok = load_e3gnn_smiles_clip_e2e(str(ROOT / "external/coati/grande_closed.pkl"), device="cpu")
    enc.eval()
    Y_all, ok_coati = encode_coati_safe(enc, tok, all_smis)
    tn_large = float(Y_all[ok_coati & (mws >= 375.0)].norm(dim=1).mean().item())

    cpu_summary = {}
    for tgt in STD6:
        pm = np.load(ROOT / f"data/protenix_base_{tgt}_main.npz")
        pn = np.load(ROOT / f"data/protenix_base_{tgt}_noise2.npz")
        ok = pm["ok"][:n_mols].copy() & ok_coati
        tr_frag = np.array([i for i in range(n_mols) if ok[i] and mws[i] <= 325.0])
        te_drug = np.array([i for i in range(n_mols) if ok[i] and mws[i] >= 375.0])[:512]

        X, X1, X2, _ = build_views(pm, pn, n_mols, tr_frag, ok)
        X = X.float()
        px_c = np.asarray(pm["contact_prob"][:n_mols], dtype=np.float64)
        vina_rows = {r["idx"]: r for r in json.loads((ROOT / f"data/pilot1_vina_{tgt}.json").read_text())}
        vina = np.array([float(vina_rows[i]["vina"]) if i in vina_rows and vina_rows[i].get("ok") else 0.0 for i in range(n_mols)])

        # Fragment-only objective encouraging BOTH strong pocket binding AND fragment growth (higher MW within <=325)!
        y_frag = torch.tensor(
            0.35 * zs(px_c[tr_frag]) - 0.70 * zs(vina[tr_frag]) + 0.35 * zs(mws[tr_frag]) + 0.20 * zs([float(mols[int(i)]["qed"]) for i in tr_frag]),
            dtype=torch.float32,
        )
        top16 = torch.topk(y_frag, 16).indices

        # Build the 3 controlled representations strictly from MW <= 325 Da!
        # 1. Plain Raw (standardized scale only for GP numerical stability, bridge trained on raw X)
        X_tr, X_te = X[tr_frag], X[te_drug]
        M_raw = fast_primal_ridge(X_tr, Y_all[tr_frag])
        ev_raw = eval_pred(M_raw(X_te), Y_all[te_drug])

        # Optimize GP in NW space (shared exact protein-space target U_opt_nw -> map back to raw X_opt via linear inverse!)
        # WAIT: Even cleaner & 100% fair per-method: optimize GP in EACH bridge's own representation space!
        # 1a. Raw space GP (unit-scaled so RBF lengthscale matches)
        mu_r = X_tr.mean(0, keepdim=True)
        sc_r = float((X_tr - mu_r).norm(dim=1).mean().item())
        U_raw_tr = (X_tr - mu_r) / sc_r
        gp_raw = DifferentiableRBFGP(U_raw_tr, y_frag)
        torch.manual_seed(17)
        U_opt_raw = optimize_gp_points(U_raw_tr, gp_raw, U_raw_tr[top16] + 0.05 * torch.randn_like(U_raw_tr[top16]), n_steps=80, lr=0.04, beta=0.45, split_d=None)
        X_opt_raw = U_opt_raw * sc_r + mu_r
        Z_raw = M_raw(X_opt_raw).float()

        # 2. Standard ZCA (eta=0.00, eps=0.10) + L2
        mu_z, W_z = zca_whitener(X_tr, eps=0.10)
        Uz_tr = F.normalize(((X_tr.double() - mu_z) @ W_z).float(), dim=1)
        Uz_te = F.normalize(((X_te.double() - mu_z) @ W_z).float(), dim=1)
        M_zca = fast_primal_ridge(Uz_tr, Y_all[tr_frag])
        ev_zca = eval_pred(M_zca(Uz_te), Y_all[te_drug])
        gp_zca = DifferentiableRBFGP(Uz_tr, y_frag)
        torch.manual_seed(17)
        U_opt_zca = optimize_gp_points(Uz_tr, gp_zca, Uz_tr[top16] + 0.05 * torch.randn_like(Uz_tr[top16]), n_steps=80, lr=0.04, beta=0.45, split_d=None)
        Z_zca = M_zca(U_opt_zca).float()

        # 3. Pure Conformer-Noise Whitening (eta=1.00, eps=0.10) + RBF + L2
        st_nw = stats_from_noise_cov(X_tr, X1, X2, eta=1.00)
        W_nw, _ = st_nw.whitener(0.10)
        Unw_tr = F.normalize(((X_tr.to(maps.DT) - st_nw.mu) @ W_nw).float(), dim=1)
        Unw_te = F.normalize(((X_te.to(maps.DT) - st_nw.mu) @ W_nw).float(), dim=1)
        M_nw = fast_primal_ridge(Unw_tr, Y_all[tr_frag])
        yh_te_nw = 0.5 * M_nw(Unw_te) + 0.5 * fit_rbf_pred(Unw_tr, Y_all[tr_frag], Unw_te).float()
        ev_nw = eval_pred(yh_te_nw, Y_all[te_drug])
        gp_nw = DifferentiableRBFGP(Unw_tr, y_frag)
        torch.manual_seed(17)
        U_opt_nw = optimize_gp_points(Unw_tr, gp_nw, Unw_tr[top16] + 0.05 * torch.randn_like(Unw_tr[top16]), n_steps=80, lr=0.04, beta=0.45, split_d=None)
        Z_nw = 0.5 * M_nw(U_opt_nw).float() + 0.5 * fit_rbf_pred(Unw_tr, Y_all[tr_frag], U_opt_nw).float()

        cpu_summary[tgt] = {
            "n_frag_tr": int(len(tr_frag)),
            "F2L_PlainRidge_Raw": {"r1": round(ev_raw["r1"], 2), "fve": round(ev_raw["fve"], 4)},
            "F2L_StandardZCA_eta000": {"r1": round(ev_zca["r1"], 2), "fve": round(ev_zca["fve"], 4)},
            "F2L_PureNoiseNW_eta100_RBF": {"r1": round(ev_nw["r1"], 2), "fve": round(ev_nw["fve"], 4)},
        }

        panel = []
        z_std = float(Y_all[tr_frag].std().item())
        for arm_lbl, Z_pred in [
            ("F2L_PlainRidge_Raw", Z_raw),
            ("F2L_StandardZCA_eta000", Z_zca),
            ("F2L_PureNoiseNW_eta100_RBF", Z_nw),
        ]:
            # Normalize to drug-sized norm (only scalar norm fix, preserving direction!)
            Z_base = Z_pred * (tn_large / (Z_pred.norm(dim=1, keepdim=True) + 1e-8))
            Z_base_n = F.normalize(Z_base, dim=1)
            torch.manual_seed(77)
            batches = [Z_base]
            for sig, reps in [(0.18, 6), (0.32, 8), (0.48, 8)]:
                for _ in range(reps):
                    Zp = Z_base + sig * z_std * torch.randn_like(Z_base)
                    Zp = Zp * (tn_large / (Zp.norm(dim=1, keepdim=True) + 1e-8))
                    batches.append(Zp)
            raw_dec = decode_coati_batch(enc, tok, torch.cat(batches, dim=0), device="cpu", batch_size=64, inv_temp=1.6, k=1, noise_scale=0.0)
            seen, clean_drug = set(), []
            for s in raw_dec:
                if not s: continue
                m = Chem.MolFromSmiles(s)
                if m is None: continue
                can = Chem.MolToSmiles(m, canonical=True, isomericSmiles=False)
                if can in excl_all or can in seen: continue
                if not is_f2l_drugsized(m, pcat, bcat): continue
                seen.add(can); clean_drug.append(can)

            Z_c, ok_c = encode_coati_safe(enc, tok, clean_drug)
            Z_cn = F.normalize(Z_c.float(), dim=1)
            rows_a = []
            for s, zrow, o in zip(clean_drug, Z_cn, ok_c):
                if not o: continue
                cos_max = float((zrow.unsqueeze(0) @ Z_base_n.T).max().item())
                m = Chem.MolFromSmiles(s)
                q = float(QED.qed(m)); sa = float(sascorer.calculateScore(m)); mw = float(Descriptors.MolWt(m))
                # Purely neural cosine fidelity to target latent + mild QED/SA (ZERO Vina post-hoc rescoring!)
                rank_sc = 4.0 * cos_max + 0.4 * q - 0.15 * sa
                rows_a.append({
                    "arm": arm_lbl, "smiles": s, "cos_to_target": round(cos_max, 4),
                    "mw": round(mw, 1), "qed": round(q, 3), "sa": round(sa, 2),
                    "pains_free": True, "brenk_free": True, "pains_brenk_free": True, "strain_free": True,
                    "rank_sc": round(rank_sc, 3),
                })
            rows_a.sort(key=lambda x: -x["rank_sc"])
            picked, pfps = [], []
            for r in rows_a:
                fp = mfg.GetFingerprint(Chem.MolFromSmiles(r["smiles"]))
                if all(DataStructs.TanimotoSimilarity(fp, pf) < 0.72 for pf in pfps):
                    picked.append(r); pfps.append(fp)
                if len(picked) == 5: break
            for j, r in enumerate(picked):
                r["label"] = f"f2l_{tgt}_{arm_lbl.split('_')[1].lower()}_{j}"
            panel.extend(picked)
            print(f"[{tgt.upper():4s} {arm_lbl:26s}] n_drugsized={len(clean_drug):3d} -> top5 cos={np.mean([r['cos_to_target'] for r in picked]):.3f} MW={np.mean([r['mw'] for r in picked]):.1f}", flush=True)

        p_out = ROOT / f"data/boltz_panel_f2l_ood_{tgt}.json"
        p_out.write_text(json.dumps(panel, indent=2) + "\n")

    res_out = ROOT / "results/exp_f2l_ood_generation_cpu.json"
    res_out.write_text(json.dumps({"per_target": cpu_summary, "elapsed_s": round(time.time() - t0, 1)}, indent=2) + "\n")
    print(f"DONE all 6 F2L targets in {time.time()-t0:.1f}s -> {res_out}", flush=True)


if __name__ == "__main__":
    main()

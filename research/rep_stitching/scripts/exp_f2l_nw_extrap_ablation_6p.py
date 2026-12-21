"""Phase 12C — Fragment-to-Lead (F2L) Extrapolation Causal Ablation (6 Targets):
Directly tests our Phase 10V mechanistic hypothesis on MW <= 325 -> 375..465 Da extrapolation:
In Phase 10V, F2L_PureNoiseNW_eta100_RBF swept ipSAE (0.473), 3D (96.7%), QED (0.744), and
cosine fidelity (0.818), while unbounded F2L_PlainRidge_Raw extrapolated +22.4 Da heavier
(417.9 vs 395.5 Da) to stronger AffV (+0.359 vs +0.638).

This controlled 2-arm ablation isolates the exact two geometric causes under the identical
strict zero-leakage F2L protocol (MW <= 325 Da training anchors ONLY, zero Vina post-ranking):
  1. F2L_PureNoiseNW_eta100_L2_LinearOnly     : Identical L2-normalized NW (eta=1.00, eps=0.10)
                                                space & U_opt_nw, removing ONLY the bounded
                                                0.5*RBF residual pullback.
  2. F2L_PureNoiseNW_eta100_Unnorm_LinearOnly : Pure Conformer-Noise Whitening (eta=1.00, eps=0.10)
                                                with global RMS scaling (no spherical L2 clipping)
                                                and pure linear Ridge (no RBF pullback), enabling
                                                outward radial MW extrapolation in noise-whitened space.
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
from exp_f2l_ood_generation_6p import is_f2l_drugsized, zs
from exp_zero_shot_lopo_universal_bridge import fast_primal_ridge
from ks import maps
from pilot1_stitch_eval import stats_from_noise_cov
from pilot12_boltz2_multimodel_cpu import build_views, eval_pred
from pilot4_boltz2_guided_embed_opt import DifferentiableRBFGP

RDLogger.DisableLog("rdApp.*")
ROOT = Path("/work3/s224177/stitching_mol_20261219")
STD6 = ["brd4", "2p15", "3zme", "4zzn", "2iok", "3a2i"]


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

        y_frag = torch.tensor(
            0.35 * zs(px_c[tr_frag]) - 0.70 * zs(vina[tr_frag]) + 0.35 * zs(mws[tr_frag]) + 0.20 * zs([float(mols[int(i)]["qed"]) for i in tr_frag]),
            dtype=torch.float32,
        )
        top16 = torch.topk(y_frag, 16).indices

        X_tr, X_te = X[tr_frag], X[te_drug]
        st_nw = stats_from_noise_cov(X_tr, X1, X2, eta=1.00)
        W_nw, _ = st_nw.whitener(0.10)
        H_tr = ((X_tr.to(maps.DT) - st_nw.mu) @ W_nw).float()
        H_te = ((X_te.to(maps.DT) - st_nw.mu) @ W_nw).float()

        # Arm 1: Identical L2-normalized NW (eta=1.00, eps=0.10), pure linear Ridge (NO RBF pullback)
        Unw_l2_tr = F.normalize(H_tr, dim=1)
        Unw_l2_te = F.normalize(H_te, dim=1)
        M_nw_l2 = fast_primal_ridge(Unw_l2_tr, Y_all[tr_frag])
        ev_l2 = eval_pred(M_nw_l2(Unw_l2_te), Y_all[te_drug])
        gp_l2 = DifferentiableRBFGP(Unw_l2_tr, y_frag)
        torch.manual_seed(17)
        U_opt_l2 = optimize_gp_points(Unw_l2_tr, gp_l2, Unw_l2_tr[top16] + 0.05 * torch.randn_like(Unw_l2_tr[top16]), n_steps=80, lr=0.04, beta=0.45, split_d=None)
        Z_l2 = M_nw_l2(U_opt_l2).float()

        # Arm 2: Unnormalized (RMS-scaled) NW (eta=1.00, eps=0.10), pure linear Ridge (NO L2 clip, NO RBF)
        sc_nw = float(H_tr.norm(dim=1).mean().item())
        Unw_un_tr = H_tr / (sc_nw + 1e-8)
        Unw_un_te = H_te / (sc_nw + 1e-8)
        M_nw_un = fast_primal_ridge(Unw_un_tr, Y_all[tr_frag])
        ev_un = eval_pred(M_nw_un(Unw_un_te), Y_all[te_drug])
        gp_un = DifferentiableRBFGP(Unw_un_tr, y_frag)
        torch.manual_seed(17)
        U_opt_un = optimize_gp_points(Unw_un_tr, gp_un, Unw_un_tr[top16] + 0.05 * torch.randn_like(Unw_un_tr[top16]), n_steps=80, lr=0.04, beta=0.45, split_d=None)
        Z_un = M_nw_un(U_opt_un).float()

        cpu_summary[tgt] = {
            "n_frag_tr": int(len(tr_frag)),
            "F2L_PureNoiseNW_eta100_L2_LinearOnly": {"r1": round(ev_l2["r1"], 2), "fve": round(ev_l2["fve"], 4)},
            "F2L_PureNoiseNW_eta100_Unnorm_LinearOnly": {"r1": round(ev_un["r1"], 2), "fve": round(ev_un["fve"], 4)},
        }

        panel = []
        z_std = float(Y_all[tr_frag].std().item())
        for arm_lbl, short_tag, Z_pred in [
            ("F2L_PureNoiseNW_eta100_L2_LinearOnly", "nwl2lin", Z_l2),
            ("F2L_PureNoiseNW_eta100_Unnorm_LinearOnly", "nwunlin", Z_un),
        ]:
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
                r["label"] = f"f2l_{tgt}_{short_tag}_{j}"
            panel.extend(picked)
            print(f"[{tgt.upper():4s} {arm_lbl:40s}] R@1={cpu_summary[tgt][arm_lbl]['r1']:5.2f}% FVE={cpu_summary[tgt][arm_lbl]['fve']:+.3f} | n={len(clean_drug):3d} -> cos={np.mean([r['cos_to_target'] for r in picked]):.3f} MW={np.mean([r['mw'] for r in picked]):.1f}", flush=True)

        p_out = ROOT / f"data/boltz_panel_f2l_nwabl_{tgt}.json"
        p_out.write_text(json.dumps(panel, indent=2) + "\n")

    res_out = ROOT / "results/exp_f2l_nw_extrap_ablation_cpu.json"
    res_out.write_text(json.dumps({"per_target": cpu_summary, "elapsed_s": round(time.time() - t0, 1)}, indent=2) + "\n")
    print(f"DONE all 6 F2L ablation targets in {time.time()-t0:.1f}s -> {res_out}", flush=True)


if __name__ == "__main__":
    main()

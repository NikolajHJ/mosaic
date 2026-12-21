"""Frontier F — Controlled 4-Arm Causal Factorial Ablation (Folding Model vs Classical Docking + N=16 Ultra-Low Compute)
across ALL 6 Well-Folded DBMol Targets (BRD4, 2P15, 3ZME, 4ZZN, 2IOK, 3A2I):

Directly answers the #1 most important causal defense question for our thesis:
  "How much of our strictly Zero-Boltz-2 de novo binding performance on real held-out Boltz-2
   comes from (1) classical Vina docking alone, (2) the neural protein-folding representation
   (Protenix Base trunk + contact + stitching) alone with ZERO docking, vs (3) their synergy
   in stitched folding-model space — AND how low can N_pocket_passes go (N=16 ~ 35s on 1 GPU)?"

Strictly matched 4-arm factorial design (identical 1,536 anchor pool, identical frozen COATI 142M
decoder, identical 100% PAINS+Brenk-free LC16 decoding, identical 5 diverse Tanimoto<0.72 picks/arm):
  - Arm 1: COATI_Direct_VinaOnly_NoFold  (N_px = 0! GP on Vina+QED+HA directly in COATI Z-space; ZERO Protenix Base!)
  - Arm 2: Protenix_PureContact_ZeroVina (ZERO classical docking anywhere! GP on Protenix contact+QED+HA in U_px,
                                          stitched via NW+RBF -> COATI, ranked blindly purely by GP contact + QED + SA!)
  - Arm 3: Protenix_Joint_Stitched_Full  (Full Zero-Boltz-2 stitching: GP on Protenix contact+Vina+QED+HA in U_px,
                                          stitched via NW+RBF -> COATI, ranked blindly by Vina + QED + SA!)
  - Arm 4: LOPO_UltraLow_N16_96xCheaper  (Frozen 5-protein Universal Bridge + ONLY N=16 Protenix passes [~35s on 1 GPU,
                                          96x cheaper than N=1,536!] + 16-anchor residual + 16-pass GP!)

Also measures CPU GP LOO R^2 in COATI Z-space vs Protenix U_px space on Vina and Protenix contact!
Emits data/boltz_panel_causal_factorial_{target}.json (20 mols/target -> 120 total across 6 proteins)!
"""
import argparse, json, sys, time, types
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
from exp_coati_denovo_pilot import optimize_gp_points
from exp_coati_r2_medchem_clean import build_cats, encode_coati_safe
from exp_nonvae_coati_single_6p import decode_coati_lc16_clean
from exp_zero_shot_lopo_universal_bridge import fast_primal_ridge
from ks import maps
from pilot1_multitarget_v3_eval import fit_rbf_pred
from pilot1_stitch_eval import stats_from_noise_cov
from pilot12_boltz2_multimodel_cpu import build_views
from pilot4_boltz2_guided_embed_opt import DifferentiableRBFGP

RDLogger.DisableLog("rdApp.*")
ROOT = Path("/work3/s224177/stitching_mol_20261219")
STD6 = ["brd4", "2p15", "3zme", "4zzn", "2iok", "3a2i"]


def _dock_vina(t_s):
    target, smi = t_s
    try:
        res = dock_one((0, smi, target))
        return smi, res.get("vina")
    except Exception:
        return smi, None


def zs(a):
    a = np.asarray(a, dtype=np.float64)
    return (a - a.mean()) / (a.std() + 1e-8)


def select_diverse_top5(rows, mfg, prefix_lbl):
    rows.sort(key=lambda x: -x["rank_sc"])
    picked, pfps = [], []
    for c in rows:
        fp = mfg.GetFingerprint(Chem.MolFromSmiles(c["smiles"]))
        if all(DataStructs.TanimotoSimilarity(fp, pf) < 0.72 for pf in pfps):
            picked.append(c); pfps.append(fp)
        if len(picked) == 5:
            break
    for j, c in enumerate(picked):
        c["label"] = f"{prefix_lbl}_{j}"
    return picked


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--targets", required=True)
    args = ap.parse_args()
    req_targets = [t.strip() for t in args.targets.split(",") if t.strip()]

    t0 = time.time()
    torch.set_num_threads(8)
    pcat, bcat = build_cats()
    mfg = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)

    mols = json.loads((ROOT / "data/pilot1_molecules.json").read_text())
    all_smis = [Chem.MolToSmiles(Chem.MolFromSmiles(x["smiles"]), canonical=True, isomericSmiles=False) for x in mols]
    n_mols = len(all_smis)

    enc, tok = load_e3gnn_smiles_clip_e2e(str(ROOT / "external/coati/grande_closed.pkl"), device="cpu")
    enc.eval()
    Y_all, valid_coati = encode_coati_safe(enc, tok, all_smis)
    Y_all_n = F.normalize(Y_all, dim=1)
    tn = float(Y_all[valid_coati].norm(dim=1).mean().item())

    # Preload all 6 targets' Protenix Base (needed for LOPO universal bridge on Arm 4!)
    px_data = {}
    for tgt in STD6:
        pm = np.load(ROOT / f"data/protenix_base_{tgt}_main.npz")
        pn = np.load(ROOT / f"data/protenix_base_{tgt}_noise2.npz")
        ok = pm["ok"][:n_mols].copy() & valid_coati
        tr = np.array([i for i in range(1536) if ok[i]])
        X, X1, X2, _ = build_views(pm, pn, n_mols, tr, ok)
        vina_rows = {r["idx"]: r for r in json.loads((ROOT / f"data/pilot1_vina_{tgt}.json").read_text())}
        vina_arr = np.array([float(vina_rows[i]["vina"]) if i in vina_rows and vina_rows[i].get("ok") else -6.0 for i in range(n_mols)])
        px_data[tgt] = {
            "ok": ok, "tr": tr, "X": X.float(), "X1": X1.float(), "X2": X2.float(),
            "px_c": np.asarray(pm["contact_prob"][:n_mols], dtype=np.float64),
            "vina": vina_arr,
        }

    meta_out = {}
    for tgt in req_targets:
        tt0 = time.time()
        d = px_data[tgt]
        tr = d["tr"]
        excl = set(all_smis[int(i)] for i in tr)

        # Target-specific NW U_px (for Arms 2 & 3)
        st_t = stats_from_noise_cov(d["X"][tr], d["X1"], d["X2"], eta=0.85)
        W_t, _ = st_t.whitener(0.10)
        U_tr = F.normalize(((d["X"][tr].to(maps.DT) - st_t.mu) @ W_t).float(), dim=1)
        Z_tr_n = Y_all_n[tr]

        v_tr = d["vina"][tr]
        pxc_tr = d["px_c"][tr]
        q_tr = np.array([float(mols[int(i)]["qed"]) for i in tr])
        ha_tr = np.array([float(mols[int(i)]["heavy_atoms"]) for i in tr])

        # Exact matched objectives
        y_vina_only = torch.tensor(-0.85 * zs(v_tr) + 0.25 * zs(q_tr) - 0.25 * np.abs(ha_tr - 27.0) / 6.0, dtype=torch.float32)
        y_px_only = torch.tensor(0.85 * zs(pxc_tr) + 0.25 * zs(q_tr) - 0.25 * np.abs(ha_tr - 27.0) / 6.0, dtype=torch.float32)
        y_joint = torch.tensor(0.35 * zs(pxc_tr) - 0.70 * zs(v_tr) + 0.25 * zs(q_tr) - 0.25 * np.abs(ha_tr - 27.0) / 6.0, dtype=torch.float32)

        # Diagnostics: Compare GP LOO R^2 in COATI Z-space vs Protenix U_px space!
        gp_z_vina = DifferentiableRBFGP(Z_tr_n, y_vina_only)
        gp_u_pxc = DifferentiableRBFGP(U_tr, y_px_only)
        gp_u_joint = DifferentiableRBFGP(U_tr, y_joint)
        gp_z_pxc = DifferentiableRBFGP(Z_tr_n, torch.tensor(zs(pxc_tr), dtype=torch.float32))
        gp_u_vina_raw = DifferentiableRBFGP(U_tr, torch.tensor(-zs(v_tr), dtype=torch.float32))
        gp_z_vina_raw = DifferentiableRBFGP(Z_tr_n, torch.tensor(-zs(v_tr), dtype=torch.float32))

        # Fit target-specific NW+RBF stitcher U_px -> COATI (for Arms 2 & 3)
        M_t = fast_primal_ridge(U_tr, Y_all[tr])

        # ---- ARM 1: COATI_Direct_VinaOnly_NoFold (ZERO Folding Model!) ----
        top1 = torch.topk(y_vina_only, 16).indices
        torch.manual_seed(17)
        Z_opt1 = optimize_gp_points(Z_tr_n, gp_z_vina, Z_tr_n[top1] + 0.05 * torch.randn_like(Z_tr_n[top1]), n_steps=80, lr=0.04, beta=0.45, split_d=None)
        Z_arm1 = (F.normalize(Z_opt1, dim=1) * tn).float()

        # ---- ARM 2: Protenix_PureContact_ZeroVina (ZERO Classical Docking!) ----
        top2 = torch.topk(y_px_only, 16).indices
        torch.manual_seed(17)
        U_opt2 = optimize_gp_points(U_tr, gp_u_pxc, U_tr[top2] + 0.05 * torch.randn_like(U_tr[top2]), n_steps=80, lr=0.04, beta=0.45, split_d=None)
        Z_arm2 = 0.5 * M_t(U_opt2).float() + 0.5 * fit_rbf_pred(U_tr, Y_all[tr], U_opt2).float()
        Z_arm2 = Z_arm2 * (tn / (Z_arm2.norm(dim=1, keepdim=True) + 1e-8))
        # Also fit pure-neural inverse stitcher COATI -> U_px so Arm 2 ranks decoded candidates with ZERO Vina!
        M_inv_t = fast_primal_ridge(Y_all[tr], U_tr)

        # ---- ARM 3: Protenix_Joint_Stitched_Full (Matched Joint Contact + Vina Stitched!) ----
        top3 = torch.topk(y_joint, 16).indices
        torch.manual_seed(17)
        U_opt3 = optimize_gp_points(U_tr, gp_u_joint, U_tr[top3] + 0.05 * torch.randn_like(U_tr[top3]), n_steps=80, lr=0.04, beta=0.45, split_d=None)
        Z_arm3 = 0.5 * M_t(U_opt3).float() + 0.5 * fit_rbf_pred(U_tr, Y_all[tr], U_opt3).float()
        Z_arm3 = Z_arm3 * (tn / (Z_arm3.norm(dim=1, keepdim=True) + 1e-8))

        # ---- ARM 4: LOPO_UltraLow_N16_96xCheaper (ONLY 16 Protenix passes ~ 35s on 1 GPU!) ----
        others = [o for o in STD6 if o != tgt]
        Xp_ctr = torch.cat([px_data[o]["X"][px_data[o]["tr"]] - px_data[o]["X"][px_data[o]["tr"]].mean(0, keepdim=True) for o in others], dim=0)
        X1p = torch.cat([px_data[o]["X1"] for o in others], dim=0)
        X2p = torch.cat([px_data[o]["X2"] for o in others], dim=0)
        Yp = torch.cat([Y_all[px_data[o]["tr"]] for o in others], dim=0)
        st_u = stats_from_noise_cov(Xp_ctr, X1p, X2p, eta=0.85)
        W_u, _ = st_u.whitener(0.10)
        M_univ = fast_primal_ridge(F.normalize(((Xp_ctr.to(maps.DT) - st_u.mu) @ W_u).float(), dim=1), Yp)

        rng16 = np.random.RandomState(17)
        sub16 = np.sort(rng16.choice(tr, size=16, replace=False))
        X16 = d["X"][sub16]
        mu16 = X16.mean(0, keepdim=True)
        U16 = F.normalize((((X16 - mu16).to(maps.DT) - st_u.mu) @ W_u).float(), dim=1)
        y16 = torch.tensor(
            0.35 * zs(d["px_c"][sub16]) - 0.70 * zs(d["vina"][sub16])
            + 0.25 * zs([float(mols[int(i)]["qed"]) for i in sub16])
            - 0.25 * np.abs(np.array([float(mols[int(i)]["heavy_atoms"]) for i in sub16]) - 27.0) / 6.0,
            dtype=torch.float32,
        )
        gp16 = DifferentiableRBFGP(U16, y16)
        torch.manual_seed(17)
        U_opt16 = optimize_gp_points(U16, gp16, U16 + 0.06 * torch.randn_like(U16), n_steps=80, lr=0.04, beta=0.45, split_d=None)
        M_res16 = maps.fit_ridge(U16, Y_all[sub16] - M_univ(U16).float())
        Z_arm4 = M_univ(U_opt16).float() + M_res16(U_opt16).float()
        Z_arm4 = Z_arm4 * (tn / (Z_arm4.norm(dim=1, keepdim=True) + 1e-8))

        panel = []
        # Decode & rank each arm strictly according to its own information boundary!
        arm_specs = [
            ("COATI_Direct_VinaOnly_NoFold", Z_arm1, excl, True),
            ("Protenix_PureContact_ZeroVina", Z_arm2, excl, False),
            ("Protenix_Joint_Stitched_Full", Z_arm3, excl, True),
            ("LOPO_UltraLow_N16_96xCheaper", Z_arm4, set(all_smis[int(i)] for i in sub16), True),
        ]
        for arm_lbl, Zc, ex_set, uses_vina in arm_specs:
            smis_c = decode_coati_lc16_clean(enc, tok, Zc, ex_set, pcat, bcat, n_stoch=16)
            rows_a = []
            if uses_vina:
                dk = {}
                with ProcessPoolExecutor(max_workers=8) as ex:
                    for s, v in ex.map(_dock_vina, [(tgt, s) for s in smis_c]):
                        if v is not None: dk[s] = v
                for s in smis_c:
                    if s not in dk: continue
                    m = Chem.MolFromSmiles(s)
                    q = float(QED.qed(m)); sa = float(sascorer.calculateScore(m)); mw = float(Descriptors.MolWt(m))
                    v = float(dk[s])
                    rows_a.append({
                        "arm": arm_lbl, "smiles": s, "vina": round(v, 3),
                        "qed": round(q, 3), "sa": round(sa, 2), "mw": round(mw, 1),
                        "pains_free": True, "brenk_free": True, "pains_brenk_free": True,
                        "rank_sc": round(-v + 1.5 * q - 0.35 * sa, 3),
                    })
            else:
                # ZERO Vina anywhere! Rank purely by GP-predicted Protenix contact via inverse stitcher + QED - SA!
                Z_cand, ok_c = encode_coati_safe(enc, tok, smis_c)
                with torch.no_grad():
                    U_cand = F.normalize(M_inv_t(Z_cand).float(), dim=1)
                    pred_pxc, _ = gp_u_pxc.predict(U_cand)
                for s, ppc, ok_i in zip(smis_c, pred_pxc.tolist(), ok_c):
                    if not ok_i: continue
                    m = Chem.MolFromSmiles(s)
                    q = float(QED.qed(m)); sa = float(sascorer.calculateScore(m)); mw = float(Descriptors.MolWt(m))
                    rows_a.append({
                        "arm": arm_lbl, "smiles": s, "vina": None,
                        "pred_px_contact_z": round(float(ppc), 3),
                        "qed": round(q, 3), "sa": round(sa, 2), "mw": round(mw, 1),
                        "pains_free": True, "brenk_free": True, "pains_brenk_free": True,
                        "rank_sc": round(1.5 * float(ppc) + 1.5 * q - 0.35 * sa, 3),
                    })
            picked = select_diverse_top5(rows_a, mfg, f"fact_{tgt}_{arm_lbl}")
            panel.extend(picked)

        p_pan = ROOT / f"data/boltz_panel_causal_factorial_{tgt}.json"
        p_pan.write_text(json.dumps(panel, indent=2) + "\n")
        meta_out[tgt] = {
            "gp_loo_r2": {
                "vina_in_coati_Z": round(float(gp_z_vina_raw.loo_r2), 4),
                "vina_in_protenix_U": round(float(gp_u_vina_raw.loo_r2), 4),
                "pxc_in_coati_Z": round(float(gp_z_pxc.loo_r2), 4),
                "pxc_in_protenix_U": round(float(gp_u_pxc.loo_r2), 4),
            },
            "panel_n": len(panel),
            "elapsed_s": round(time.time() - tt0, 1),
        }
        print(
            f"[FACTORIAL {tgt.upper()}] GP Vina R2(COATI_Z={gp_z_vina_raw.loo_r2:+.3f} vs PX_U={gp_u_vina_raw.loo_r2:+.3f}) | "
            f"GP PxContact R2(COATI_Z={gp_z_pxc.loo_r2:+.3f} vs PX_U={gp_u_pxc.loo_r2:+.3f}) | "
            f"Saved {p_pan} (n={len(panel)}) in {time.time()-tt0:.0f}s",
            flush=True,
        )

    tag = "_".join(req_targets)
    p_meta = ROOT / f"results/exp_causal_factorial_meta_{tag}.json"
    p_meta.write_text(json.dumps(meta_out, indent=2))
    print(f"DONE {p_meta} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()

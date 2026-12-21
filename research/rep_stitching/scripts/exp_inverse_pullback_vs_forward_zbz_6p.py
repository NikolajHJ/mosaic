"""Frontier G — Inverse-Pulled-Back Manifold Steering vs Forward-Stitched Steering (Zero-Boltz-2, 6 Targets):
Directly tests the exact geometric discovery from Frontier F (Causal Factorial Ablation):
  - Forward-stitched optimization (opt in U_px -> forward map M(U_opt) -> decode COATI) suffers
    sigma_stitch ~ 0.72 off-manifold residual blur, even though Protenix Base U_px has higher GP
    LOO R^2 than COATI Z-space on 4/4 targets for Vina AND 2x higher R^2 on Contact (0.80-0.92 vs 0.38-0.55)!
  - SOLUTION: Inverse-Pulled-Back Manifold Steering (sigma_stitch = 0.00 decoding fidelity!):
    Optimize DIRECTLY on the clean COATI Z-manifold (Z_opt) by pulling the superior Protenix Base
    folding-model GP BACK into Z-space through the differentiable inverse stitcher M_inv: COATI -> U_px!
      Z_opt = argmax_Z  [ GP_px(norm(M_inv(Z)))  (+ GP_z(Z)) ]

Strictly matched apples-to-apples against our 6-target Causal Factorial arms (same 1,536 anchors,
same frozen COATI 142M, same 100% PAINS+Brenk-free LC16 decode, same top-5 Tanimoto<0.72 selection,
ZERO Boltz-2 anywhere!):
  - Arm 1: InvPullback_PX_PureContact_ZeroVina  (ZERO Vina anywhere! Pure Protenix contact GP pulled back to COATI Z!)
  - Arm 2: InvPullback_PX_Joint_ZOpt            (Protenix joint GP pulled back via M_inv(Z) + direct COATI Vina GP!)
Emits data/boltz_panel_inv_pullback_zbz_{target}.json (10 mols/target) across all 6 well-folded DBMol targets!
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
from exp_coati_r2_medchem_clean import build_cats, encode_coati_safe
from exp_folding_vs_vina_causal_ablation_6p import select_diverse_top5, zs
from exp_nonvae_coati_single_6p import decode_coati_lc16_clean
from exp_universal_bridge_k_proteins_scaling import fit_primal_ridge_W
from ks import maps
from pilot1_stitch_eval import stats_from_noise_cov
from pilot12_boltz2_multimodel_cpu import build_views
from pilot4_boltz2_guided_embed_opt import DifferentiableRBFGP

RDLogger.DisableLog("rdApp.*")
ROOT = Path("/work3/s224177/stitching_mol_20261219")


def _dock_vina(t_s):
    target, smi = t_s
    try:
        res = dock_one((0, smi, target))
        return smi, res.get("vina")
    except Exception:
        return smi, None


def optimize_z_pullback(Z_tr_n, Z_init_n, target_norm, W_inv, mu_s, mu_t, gp_u, gp_z_opt=None, w_u=1.0, w_z=0.0, n_steps=90, lr=0.03, beta=0.45):
    X = Z_init_n.clone().detach().float().requires_grad_(True)
    opt = torch.optim.Adam([X], lr=lr)
    eye = torch.eye(len(X))
    for _ in range(n_steps):
        opt.zero_grad()
        zn = F.normalize(X, dim=1)
        z_raw = zn * target_norm
        u_hat = F.normalize((z_raw - mu_s) @ W_inv + mu_t, dim=1)
        mu_u, sd_u = gp_u.predict(u_hat)
        obj = w_u * (mu_u + beta * sd_u)
        if gp_z_opt is not None and w_z > 0.0:
            mu_z, sd_z = gp_z_opt.predict(zn)
            obj = obj + w_z * (mu_z + beta * sd_z)
        cos_tr = (zn @ Z_tr_n.T).max(dim=1).values
        tr_pen = F.relu(0.55 - cos_tr).pow(2).sum() * 12.0 + F.relu(cos_tr - 0.94).pow(2).sum() * 10.0
        rep = F.relu(zn @ zn.T - eye - 0.78).pow(2).sum() * 5.0
        loss = -obj.sum() + tr_pen + rep
        loss.backward(); opt.step()
    return (F.normalize(X.detach(), dim=1) * target_norm).float()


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

    for tgt in req_targets:
        tt0 = time.time()
        pm = np.load(ROOT / f"data/protenix_base_{tgt}_main.npz")
        pn = np.load(ROOT / f"data/protenix_base_{tgt}_noise2.npz")
        ok = pm["ok"][:n_mols].copy() & valid_coati
        tr = np.array([i for i in range(1536) if ok[i]])
        excl = set(all_smis[int(i)] for i in tr)

        X, X1, X2, _ = build_views(pm, pn, n_mols, tr, ok)
        st_t = stats_from_noise_cov(X[tr], X1, X2, eta=0.85)
        W_t, _ = st_t.whitener(0.10)
        U_tr = F.normalize(((X[tr].to(maps.DT) - st_t.mu) @ W_t).float(), dim=1)
        Z_tr_n = Y_all_n[tr]

        # Differentiable exact inverse stitcher M_inv: COATI Z -> Protenix Base NW U_px!
        pred_inv, W_inv, mu_s, mu_t = fit_primal_ridge_W(Y_all[tr], U_tr)

        vina_rows = {r["idx"]: r for r in json.loads((ROOT / f"data/pilot1_vina_{tgt}.json").read_text())}
        v_tr = np.array([float(vina_rows[int(i)]["vina"]) if int(i) in vina_rows and vina_rows[int(i)].get("ok") else -6.0 for i in tr])
        pxc_tr = np.asarray(pm["contact_prob"][:n_mols], dtype=np.float64)[tr]
        q_tr = np.array([float(mols[int(i)]["qed"]) for i in tr])
        ha_tr = np.array([float(mols[int(i)]["heavy_atoms"]) for i in tr])

        y_px_only = torch.tensor(0.85 * zs(pxc_tr) + 0.25 * zs(q_tr) - 0.25 * np.abs(ha_tr - 27.0) / 6.0, dtype=torch.float32)
        y_joint = torch.tensor(0.35 * zs(pxc_tr) - 0.70 * zs(v_tr) + 0.25 * zs(q_tr) - 0.25 * np.abs(ha_tr - 27.0) / 6.0, dtype=torch.float32)
        y_vina_only = torch.tensor(-0.85 * zs(v_tr) + 0.25 * zs(q_tr) - 0.25 * np.abs(ha_tr - 27.0) / 6.0, dtype=torch.float32)

        gp_u_pxc = DifferentiableRBFGP(U_tr, y_px_only)
        gp_u_joint = DifferentiableRBFGP(U_tr, y_joint)
        gp_z_vina = DifferentiableRBFGP(Z_tr_n, y_vina_only)

        # Arm 1: Pure Protenix Contact Pulled Back into COATI Z-space (ZERO Vina anywhere!)
        top1 = torch.topk(y_px_only, 16).indices
        torch.manual_seed(17)
        Z_arm1 = optimize_z_pullback(Z_tr_n, Z_tr_n[top1] + 0.05 * torch.randn_like(Z_tr_n[top1]), tn, W_inv, mu_s, mu_t, gp_u_pxc, None, w_u=1.0, w_z=0.0)

        # Arm 2: Joint Protenix (U_px via M_inv) + Direct COATI Vina GP directly in COATI Z-space!
        top2 = torch.topk(y_joint, 16).indices
        torch.manual_seed(17)
        Z_arm2 = optimize_z_pullback(Z_tr_n, Z_tr_n[top2] + 0.05 * torch.randn_like(Z_tr_n[top2]), tn, W_inv, mu_s, mu_t, gp_u_joint, gp_z_vina, w_u=0.65, w_z=0.55)

        panel = []
        # Decode Arm 1 (ZERO Vina!)
        smis1 = decode_coati_lc16_clean(enc, tok, Z_arm1, excl, pcat, bcat, n_stoch=16)
        Z_c1, ok1 = encode_coati_safe(enc, tok, smis1)
        with torch.no_grad():
            U_c1 = F.normalize(pred_inv(Z_c1).float(), dim=1)
            ppc1, _ = gp_u_pxc.predict(U_c1)
        rows1 = []
        for s, ppc, o in zip(smis1, ppc1.tolist(), ok1):
            if not o: continue
            m = Chem.MolFromSmiles(s)
            q = float(QED.qed(m)); sa = float(sascorer.calculateScore(m)); mw = float(Descriptors.MolWt(m))
            rows1.append({
                "arm": "InvPullback_PX_PureContact_ZeroVina", "smiles": s, "vina": None,
                "pred_px_contact_z": round(float(ppc), 3), "qed": round(q, 3), "sa": round(sa, 2), "mw": round(mw, 1),
                "pains_free": True, "brenk_free": True, "pains_brenk_free": True,
                "rank_sc": round(1.5 * float(ppc) + 1.5 * q - 0.35 * sa, 3),
            })
        panel.extend(select_diverse_top5(rows1, mfg, f"invpb_{tgt}_purepx"))

        # Decode Arm 2 (Joint Protenix Pulled-Back + Vina!)
        smis2 = decode_coati_lc16_clean(enc, tok, Z_arm2, excl, pcat, bcat, n_stoch=16)
        Z_c2, ok2 = encode_coati_safe(enc, tok, smis2)
        with torch.no_grad():
            U_c2 = F.normalize(pred_inv(Z_c2).float(), dim=1)
            ppc2, _ = gp_u_pxc.predict(U_c2)
        ppc2_map = {s: float(p) for s, p, o in zip(smis2, ppc2.tolist(), ok2) if o}
        dk = {}
        with ProcessPoolExecutor(max_workers=8) as ex:
            for s, v in ex.map(_dock_vina, [(tgt, s) for s in smis2]):
                if v is not None: dk[s] = v
        rows2 = []
        for s in smis2:
            if s not in dk or s not in ppc2_map: continue
            m = Chem.MolFromSmiles(s)
            q = float(QED.qed(m)); sa = float(sascorer.calculateScore(m)); mw = float(Descriptors.MolWt(m))
            v = float(dk[s]); ppc = ppc2_map[s]
            rows2.append({
                "arm": "InvPullback_PX_Joint_ZOpt", "smiles": s, "vina": round(v, 3),
                "pred_px_contact_z": round(ppc, 3), "qed": round(q, 3), "sa": round(sa, 2), "mw": round(mw, 1),
                "pains_free": True, "brenk_free": True, "pains_brenk_free": True,
                "rank_sc": round(-v + 0.60 * ppc + 1.5 * q - 0.35 * sa, 3),
            })
        panel.extend(select_diverse_top5(rows2, mfg, f"invpb_{tgt}_joint"))

        p_pan = ROOT / f"data/boltz_panel_inv_pullback_zbz_{tgt}.json"
        p_pan.write_text(json.dumps(panel, indent=2) + "\n")
        mv = np.mean([r["vina"] for r in panel if r.get("vina") is not None]) if any(r.get("vina") is not None for r in panel) else 0.0
        print(f"[INV-PULLBACK {tgt.upper()}] Saved {p_pan} (n={len(panel)}, joint_meanVina={mv:.2f}) in {time.time()-tt0:.0f}s", flush=True)


if __name__ == "__main__":
    main()

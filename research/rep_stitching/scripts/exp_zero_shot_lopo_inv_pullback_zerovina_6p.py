"""Frontier I — The Ultimate Minimal-Assumption De Novo Drug Design Pipeline:
ZERO Boltz-2 + ZERO Classical Docking (Vina) + ZERO Bridge Training on Target (N_bridge = 0!)
+ ZERO Custom VAE (Frozen 142M COATI) + ONLY 64 Protenix Base Pocket Passes (~2.5 min on 1 GPU, 24x cheaper)!

Combines our three highest-leverage discoveries of this study:
  1. Zero-Shot LOPO Universal Inverse Bridge g_univ: COATI -> U_px_centered (84.1% R@1 at N_paired = 0!)
  2. Inverse-Pulled-Back Manifold Steering (sigma_stitch = 0.00 decoding fidelity, #1 Zero-Boltz-2 ipSAE=0.503!)
  3. Only N = 64 target-pocket Protenix Base passes (~2.5 min on 1 GPU) to recenter mu_64 and fit GP_contact!

Evaluates two strictly Zero-Vina, Zero-Boltz-2, 100% PAINS+Brenk-free arms across all 6 well-folded DBMol targets:
  - Arm 1: ZS_InvPB_ZeroVina_N64    (N_bridge = 0 frozen 5-protein inverse bridge + 64-pass contact GP!)
  - Arm 2: Res64_InvPB_ZeroVina_N64 (5-protein inverse bridge + 64-anchor residual inverse + 64-pass contact GP!)
Emits data/boltz_panel_zs_invpb_0vina_{target}.json (10 mols/target -> 60 total across 6/6 targets)!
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
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, QED, rdFingerprintGenerator
from rdkit.Contrib.SA_Score import sascorer

from coati.models.io.coati import load_e3gnn_smiles_clip_e2e
from exp_coati_r2_medchem_clean import build_cats, encode_coati_safe
from exp_folding_vs_vina_causal_ablation_6p import select_diverse_top5, zs
from exp_inverse_pullback_vs_forward_zbz_6p import optimize_z_pullback
from exp_nonvae_coati_single_6p import decode_coati_lc16_clean
from exp_universal_bridge_k_proteins_scaling import fit_primal_ridge_W
from ks import maps
from pilot1_stitch_eval import stats_from_noise_cov
from pilot12_boltz2_multimodel_cpu import build_views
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
    all_smis = [Chem.MolToSmiles(Chem.MolFromSmiles(x["smiles"]), canonical=True, isomericSmiles=False) for x in mols]
    n_mols = len(all_smis)

    enc, tok = load_e3gnn_smiles_clip_e2e(str(ROOT / "external/coati/grande_closed.pkl"), device="cpu")
    enc.eval()
    Y_all, valid_coati = encode_coati_safe(enc, tok, all_smis)
    Y_all_n = F.normalize(Y_all, dim=1)
    tn = float(Y_all[valid_coati].norm(dim=1).mean().item())

    px_data = {}
    for tgt in STD6:
        pm = np.load(ROOT / f"data/protenix_base_{tgt}_main.npz")
        pn = np.load(ROOT / f"data/protenix_base_{tgt}_noise2.npz")
        ok = pm["ok"][:n_mols].copy() & valid_coati
        tr = np.array([i for i in range(1536) if ok[i]])
        X, X1, X2, _ = build_views(pm, pn, n_mols, tr, ok)
        px_data[tgt] = {
            "ok": ok, "tr": tr, "X": X.float(), "X1": X1.float(), "X2": X2.float(),
            "px_c": np.asarray(pm["contact_prob"][:n_mols], dtype=np.float64),
        }

    for held in STD6:
        tt0 = time.time()
        others = [o for o in STD6 if o != held]
        Xp_ctr = torch.cat([px_data[o]["X"][px_data[o]["tr"]] - px_data[o]["X"][px_data[o]["tr"]].mean(0, keepdim=True) for o in others], dim=0)
        X1p = torch.cat([px_data[o]["X1"] for o in others], dim=0)
        X2p = torch.cat([px_data[o]["X2"] for o in others], dim=0)
        Zp = torch.cat([Y_all[px_data[o]["tr"]] for o in others], dim=0)

        st_c = stats_from_noise_cov(Xp_ctr, X1p, X2p, eta=0.85)
        Wc, _ = st_c.whitener(0.10)
        Up_ctr = F.normalize(((Xp_ctr.to(maps.DT) - st_c.mu) @ Wc).float(), dim=1)

        # Universal 5-protein INVERSE bridge g_univ: COATI Z -> U_px_centered (N_bridge = 0 on `held`!)
        pred_inv_u, W_inv_u, mu_s_u, mu_t_u = fit_primal_ridge_W(Zp, Up_ctr)

        # Sample ONLY N = 64 target-pocket Protenix Base passes!
        d = px_data[held]
        tr_h = d["tr"]
        rng = np.random.RandomState(17)
        sub64 = np.sort(rng.choice(tr_h, size=64, replace=False))
        X64 = d["X"][sub64]
        mu64 = X64.mean(0, keepdim=True)
        U64 = F.normalize((((X64 - mu64).to(maps.DT) - st_c.mu) @ Wc).float(), dim=1)
        Z64 = Y_all[sub64]
        Z64_n = Y_all_n[sub64]
        excl = set(all_smis[int(i)] for i in sub64)

        # Pure Protenix contact + QED + HA objective on ONLY those 64 pocket passes (ZERO Vina, ZERO Boltz-2!)
        y64_px = torch.tensor(
            0.85 * zs(d["px_c"][sub64])
            + 0.25 * zs([float(mols[int(i)]["qed"]) for i in sub64])
            - 0.25 * np.abs(np.array([float(mols[int(i)]["heavy_atoms"]) for i in sub64]) - 27.0) / 6.0,
            dtype=torch.float32,
        )
        gp64 = DifferentiableRBFGP(U64, y64_px)
        top16 = torch.topk(y64_px, 16).indices

        # Arm 1: STRICTLY ZERO-SHOT INVERSE BRIDGE (N_bridge = 0!) + 64-pass contact GP!
        torch.manual_seed(17)
        Z_arm1 = optimize_z_pullback(Z64_n, Z64_n[top16] + 0.06 * torch.randn_like(Z64_n[top16]), tn, W_inv_u, mu_s_u, mu_t_u, gp64, None, w_u=1.0, w_z=0.0)

        # Arm 2: Universal Inverse Bridge + 64-anchor Residual Inverse Adaptation!
        U64_base = pred_inv_u(Z64).float()
        _, W_res, mu_sr, mu_tr = fit_primal_ridge_W(Z64, U64 - U64_base)
        # Combined linear map: (z - mu_s_u) W_inv_u + mu_t_u + (z - mu_sr) W_res + mu_tr
        W_comb = W_inv_u + W_res
        mu_t_comb = mu_t_u + mu_tr - (mu_sr - mu_s_u) @ W_res
        torch.manual_seed(17)
        Z_arm2 = optimize_z_pullback(Z64_n, Z64_n[top16] + 0.06 * torch.randn_like(Z64_n[top16]), tn, W_comb, mu_s_u, mu_t_comb, gp64, None, w_u=1.0, w_z=0.0)

        panel = []
        for arm_lbl, Zc, W_eval, ms_eval, mt_eval, tag in [
            ("ZS_InvPB_ZeroVina_N64", Z_arm1, W_inv_u, mu_s_u, mu_t_u, "zsinv"),
            ("Res64_InvPB_ZeroVina_N64", Z_arm2, W_comb, mu_s_u, mu_t_comb, "resinv"),
        ]:
            smis_c = decode_coati_lc16_clean(enc, tok, Zc, excl, pcat, bcat, n_stoch=16)
            Z_cand, ok_c = encode_coati_safe(enc, tok, smis_c)
            with torch.no_grad():
                U_cand = F.normalize(((Z_cand - ms_eval) @ W_eval + mt_eval).float(), dim=1)
                ppc, _ = gp64.predict(U_cand)
            rows_a = []
            for s, pval, o in zip(smis_c, ppc.tolist(), ok_c):
                if not o: continue
                m = Chem.MolFromSmiles(s)
                q = float(QED.qed(m)); sa = float(sascorer.calculateScore(m)); mw = float(Descriptors.MolWt(m))
                rows_a.append({
                    "arm": arm_lbl, "smiles": s, "vina": None,
                    "pred_px_contact_z": round(float(pval), 3),
                    "qed": round(q, 3), "sa": round(sa, 2), "mw": round(mw, 1),
                    "pains_free": True, "brenk_free": True, "pains_brenk_free": True,
                    "rank_sc": round(1.5 * float(pval) + 1.5 * q - 0.35 * sa, 3),
                })
            panel.extend(select_diverse_top5(rows_a, mfg, f"zs0v_{held}_{tag}"))

        p_pan = ROOT / f"data/boltz_panel_zs_invpb_0vina_{held}.json"
        p_pan.write_text(json.dumps(panel, indent=2) + "\n")
        print(f"[ZS-INVPB-0VINA-N64 {held.upper()}] GP64_R2={gp64.loo_r2:+.3f} | Saved {p_pan} (n={len(panel)}) in {time.time()-tt0:.1f}s", flush=True)

    print(f"ALL 6 DONE in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()

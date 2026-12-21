"""Frontier H — Bidirectional Symmetry & Cycle-Consistency Law of Representation Stitching (All 8/8 DBMol Targets):
Completes the mathematical geometry of cross-modal representation stitching between folding-model
trunks (Protenix Base) and molecular generative spaces (COATI 142M & VAE-v3-Broad):

Across all 8 DBMol targets (BRD4, 2P15, 3ZME, 4ZZN, 2IOK, 3A2I, 2V3D, 5L2M; 1,536 train / 512 unseen test):
  1. Forward Bridge  f: U_px  -> Z_mol   (R@1, FVE, cos)
  2. Inverse Bridge  g: Z_mol -> U_px    (R@1, FVE, cos) — measures how faithfully molecular latent Z_mol
                                           reconstructs the 1,280-d noise-whitened Protenix pocket embedding!
  3. Zero-Shot LOPO Inverse Bridge g_univ: Z_mol -> U_px_centered (trained on 7 OTHER proteins, N_paired = 0!)
     — tests whether the INVERSE direction ALSO generalizes zero-shot across completely unseen proteins!
  4. Round-Trip Cycle Consistency:
       - Mol -> Protein -> Mol  : f(g(Z_te)) vs Z_te  (R@1, FVE, cos, norm preservation)
       - Protein -> Mol -> Prot : g(f(U_te)) vs U_te  (R@1, FVE, cos, norm preservation)
  5. Zero-Shot Pulled-Back Contact GP R^2:
     Compares predicting Protenix Base contact_prob via:
       (a) True target U_px,
       (b) Target-specific inverse g(Z_te),
       (c) ZERO-SHOT LOPO universal inverse g_univ(Z_te) (zero paired anchors on target!),
       (d) Direct Z_mol alone!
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

from coati.models.io.coati import load_e3gnn_smiles_clip_e2e
from diag1_vae_decoder_ceiling import safe_encode_selfies
from exp_coati_r2_medchem_clean import encode_coati_safe
from exp_zero_shot_lopo_universal_bridge import fast_primal_ridge
from ks import maps
from pilot1_stitch_eval import stats_from_noise_cov
from pilot12_boltz2_multimodel_cpu import build_views, eval_pred
from pilot4_boltz2_guided_embed_opt import DifferentiableRBFGP
from train_selfies_vae import SelfiesVAE

RDLogger.DisableLog("rdApp.*")
ROOT = Path("/work3/s224177/stitching_mol_20261219")
ALL8 = ["brd4", "2p15", "3zme", "4zzn", "2iok", "3a2i", "2v3d", "5l2m"]


def run_decoder_bidir(dec_name, Y_all, ok_y, px_data):
    per_t = {}
    for held in ALL8:
        d = px_data[held]
        ok = d["ok"] & ok_y
        tr = np.array([i for i in range(1536) if ok[i]])
        te = np.array([i for i in range(1536, len(ok)) if ok[i]])

        st_h = stats_from_noise_cov(d["X"][tr], d["X1"], d["X2"], eta=0.85)
        Wh, _ = st_h.whitener(0.10)
        U_tr = F.normalize(((d["X"][tr].to(maps.DT) - st_h.mu) @ Wh).float(), dim=1)
        U_te = F.normalize(((d["X"][te].to(maps.DT) - st_h.mu) @ Wh).float(), dim=1)
        Z_tr, Z_te = Y_all[tr], Y_all[te]

        # 1. Forward f: U -> Z & Inverse g: Z -> U
        f_fwd = fast_primal_ridge(U_tr, Z_tr)
        g_inv = fast_primal_ridge(Z_tr, U_tr)
        Z_hat = f_fwd(U_te)
        U_hat = g_inv(Z_te)
        r_fwd = eval_pred(Z_hat, Z_te)
        r_inv = eval_pred(U_hat, U_te)

        # 2. Cycle consistency: Z -> U_hat -> Z_cyc and U -> Z_hat -> U_cyc
        Z_cyc = f_fwd(F.normalize(U_hat, dim=1))
        U_cyc = g_inv(Z_hat)
        r_cyc_z = eval_pred(Z_cyc, Z_te)
        r_cyc_u = eval_pred(U_cyc, U_te)

        # 3. Zero-Shot LOPO Inverse Bridge g_univ: Z -> U_centered (trained on 7 OTHER proteins ONLY!)
        others = [o for o in ALL8 if o != held]
        Xp_ctr = torch.cat([px_data[o]["X"][np.array([i for i in range(1536) if (px_data[o]["ok"] & ok_y)[i]])] - px_data[o]["X"][np.array([i for i in range(1536) if (px_data[o]["ok"] & ok_y)[i]])].mean(0, keepdim=True) for o in others], dim=0)
        X1p = torch.cat([px_data[o]["X1"] for o in others], dim=0)
        X2p = torch.cat([px_data[o]["X2"] for o in others], dim=0)
        Zp = torch.cat([Y_all[np.array([i for i in range(1536) if (px_data[o]["ok"] & ok_y)[i]])] for o in others], dim=0)
        st_c = stats_from_noise_cov(Xp_ctr, X1p, X2p, eta=0.85)
        Wc, _ = st_c.whitener(0.10)
        Up_ctr = F.normalize(((Xp_ctr.to(maps.DT) - st_c.mu) @ Wc).float(), dim=1)
        g_univ = fast_primal_ridge(Zp, Up_ctr)

        # Evaluate zero-shot inverse against held protein's k=32 unlabeled-recentered target embedding!
        rng = np.random.RandomState(17)
        u32 = tr[rng.choice(len(tr), size=32, replace=False)]
        mu32 = d["X"][u32].mean(0, keepdim=True)
        U_te_c32 = F.normalize((((d["X"][te] - mu32).to(maps.DT) - st_c.mu) @ Wc).float(), dim=1)
        U_hat_lopo = g_univ(Z_te)
        r_inv_lopo = eval_pred(U_hat_lopo, U_te_c32)

        # 4. Contact-predictability GP LOO R^2 on 512 unseen test mols: U_true vs g(Z) vs g_univ(Z) vs Z_raw!
        y_pxc = torch.tensor(d["px_c"][te], dtype=torch.float32)
        r2_u_true = round(DifferentiableRBFGP(U_te, y_pxc).loo_r2, 4)
        r2_g_tgt = round(DifferentiableRBFGP(F.normalize(U_hat, dim=1), y_pxc).loo_r2, 4)
        r2_g_lopo = round(DifferentiableRBFGP(F.normalize(U_hat_lopo, dim=1), y_pxc).loo_r2, 4)
        r2_z_raw = round(DifferentiableRBFGP(F.normalize(Z_te, dim=1), y_pxc).loo_r2, 4)

        per_t[held] = {
            "fwd_U_to_Z": r_fwd, "inv_Z_to_U": r_inv,
            "inv_lopo_zeroshot_Z_to_U": r_inv_lopo,
            "cycle_Z_U_Z": r_cyc_z, "cycle_U_Z_U": r_cyc_u,
            "contact_gp_r2_te512": {"U_true": r2_u_true, "g_target_Z": r2_g_tgt, "g_lopo_zeroshot_Z": r2_g_lopo, "Z_raw": r2_z_raw},
        }
        print(
            f"[{dec_name:10s} {held.upper():4s}] Fwd(U->Z)={r_fwd['r1']:5.1f}% | Inv(Z->U)={r_inv['r1']:5.1f}%(FVE={r_inv['fve']:+.3f}) | "
            f"LOPO-ZS-Inv={r_inv_lopo['r1']:5.1f}%(FVE={r_inv_lopo['fve']:+.3f}) | Cyc(Z->U->Z)={r_cyc_z['r1']:5.1f}% Cyc(U->Z->U)={r_cyc_u['r1']:5.1f}% | "
            f"ContactR2(U={r2_u_true:.3f}, gTgt={r2_g_tgt:.3f}, gLOPO={r2_g_lopo:.3f}, Z={r2_z_raw:.3f})",
            flush=True,
        )

    summary = {}
    for k in ["fwd_U_to_Z", "inv_Z_to_U", "inv_lopo_zeroshot_Z_to_U", "cycle_Z_U_Z", "cycle_U_Z_U"]:
        summary[k] = {m: round(float(np.mean([per_t[t][k][m] for t in ALL8])), 4) for m in ["r1", "fve", "cos"]}
    summary["contact_gp_r2_te512"] = {
        m: round(float(np.mean([per_t[t]["contact_gp_r2_te512"][m] for t in ALL8])), 4)
        for m in ["U_true", "g_target_Z", "g_lopo_zeroshot_Z", "Z_raw"]
    }
    print(f"\n=== 8-TARGET MEAN [{dec_name}] ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)
    return {"summary_8p": summary, "targets": per_t}


def main():
    t0 = time.time()
    torch.set_num_threads(8)
    mols = json.loads((ROOT / "data/pilot1_molecules.json").read_text())
    all_smis = [Chem.MolToSmiles(Chem.MolFromSmiles(x["smiles"]), canonical=True, isomericSmiles=False) for x in mols]
    n_mols = len(all_smis)

    # Load all 8 Protenix Base
    px_data = {}
    for tgt in ALL8:
        pm = np.load(ROOT / f"data/protenix_base_{tgt}_main.npz")
        pn = np.load(ROOT / f"data/protenix_base_{tgt}_noise2.npz")
        ok = pm["ok"][:n_mols].copy()
        tr = np.array([i for i in range(1536) if ok[i]])
        X, X1, X2, _ = build_views(pm, pn, n_mols, tr, ok)
        px_data[tgt] = {"ok": ok, "X": X.float(), "X1": X1.float(), "X2": X2.float(), "px_c": np.asarray(pm["contact_prob"][:n_mols], dtype=np.float64)}

    # 1. VAE-v3-Broad
    ckpt = torch.load(ROOT / "models/selfies_vae_chem_v3_broad_z192.pt", map_location="cpu", weights_only=True)
    vocab, max_len = ckpt["vocab"], ckpt["max_len"]
    tok2id = {t: i for i, t in enumerate(vocab)}
    vae = SelfiesVAE(len(vocab), ckpt["emb_dim"], ckpt["hid_dim"], ckpt["z_dim"], max_len).eval()
    vae.load_state_dict(ckpt["state_dict"])
    xt = safe_encode_selfies([m["selfies"] for m in mols], tok2id, max_len)
    with torch.no_grad():
        Y_v3 = vae.encode(xt.long())[0].float()
    del vae

    # 2. COATI 142M
    enc, tok = load_e3gnn_smiles_clip_e2e(str(ROOT / "external/coati/grande_closed.pkl"), device="cpu")
    enc.eval()
    Y_coati, ok_coati = encode_coati_safe(enc, tok, all_smis)

    out = {
        "coati_142m": run_decoder_bidir("COATI142M", Y_coati, ok_coati, px_data),
        "vae_v3_broad": run_decoder_bidir("VAE-v3", Y_v3, np.ones(n_mols, dtype=bool), px_data),
        "elapsed_s": round(time.time() - t0, 1),
    }
    p_out = ROOT / "results/exp_bidirectional_cycle_consistency_8p.json"
    p_out.write_text(json.dumps(out, indent=2))
    print(f"SAVED {p_out} in {out['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()

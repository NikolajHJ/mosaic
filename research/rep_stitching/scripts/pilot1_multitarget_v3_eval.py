"""Multi-target Pilot 1 stitching & zero-gallery decoding comparison: VAE-v2 vs VAE-v3-Broad across all completed targets.

Tests Protenix Base (noise-whitened) -> VAE-v2 vs VAE-v3-Broad (Ridge, BlockRidge, RBF Kernel Ridge, and 50/50 Champion)
on 512 scaffold-disjoint unseen molecules across BRD4, 2P15, 3ZME, 2IOK, 3A2I (+ multi-model where Boltz-2 trunk exists).
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, "/work3/s224177/stitching_mol_20261219")
sys.path.insert(0, "/work3/s224177/stitching_mol_20261219/pydeps")
sys.path.insert(0, "/work3/s224177/stitching_mol_20261219/scripts")

import numpy as np
import torch
import torch.nn.functional as F
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import QED, rdFingerprintGenerator
from rdkit.Contrib.SA_Score import sascorer

from ks import maps
from diag1_vae_decoder_ceiling import safe_encode_selfies
from pilot1_stitch_eval import stats_from_noise_cov
from pilot12_boltz2_multimodel_cpu import build_views, eval_pred
from train_selfies_vae import SelfiesVAE, tokens_to_smiles

RDLogger.DisableLog("rdApp.*")
ROOT = Path("/work3/s224177/stitching_mol_20261219")


def fit_rbf_pred(U_tr, Y_tr, U_te):
    U_tr_d, Y_tr_d, U_te_d = U_tr.double(), Y_tr.double(), U_te.double()
    mu_y = Y_tr_d.mean(0, keepdim=True)
    d2_tr = torch.cdist(U_tr_d, U_tr_d).pow(2)
    med_d2 = float(d2_tr[d2_tr > 0].median().item())
    best_e, best_alpha, best_ls2 = 1e18, None, None
    for sm in (0.6, 0.8, 1.1, 1.5):
        ls2 = 2.0 * sm * sm * med_d2
        K = torch.exp(-d2_tr / ls2)
        ev, Uv = torch.linalg.eigh(K)
        UtY = Uv.T @ (Y_tr_d - mu_y)
        for lam in (1e-2, 5e-2, 2e-1):
            idv = 1.0 / (ev.clamp_min(0.0) + lam)
            Kd = (Uv.pow(2) * idv.unsqueeze(0)).sum(dim=1)
            al = Uv @ (idv.unsqueeze(1) * UtY)
            err = float(((al / Kd.unsqueeze(1).clamp_min(1e-12)) ** 2).mean().item())
            if err < best_e:
                best_e, best_alpha, best_ls2 = err, al, ls2
    d2_te = torch.cdist(U_te_d, U_tr_d).pow(2)
    return (torch.exp(-d2_te / best_ls2) @ best_alpha + mu_y).float()


def eval_greedy_decode(vae, vocab, max_len, Z_hat, gt_smis, mfg):
    tans, exact, qeds, sas, valid = [], 0, [], [], 0
    with torch.no_grad():
        toks = vae.decode_greedy(Z_hat, max_len=max_len + 2)
    for i, gt in enumerate(gt_smis):
        smi = tokens_to_smiles(toks[i].tolist(), vocab)
        mol = Chem.MolFromSmiles(smi) if smi else None
        gt_mol = Chem.MolFromSmiles(gt)
        if mol is None or gt_mol is None:
            tans.append(0.0)
            continue
        valid += 1
        cs = Chem.MolToSmiles(mol, canonical=True)
        cg = Chem.MolToSmiles(gt_mol, canonical=True)
        if cs == cg:
            exact += 1
        t = float(DataStructs.TanimotoSimilarity(mfg.GetFingerprint(mol), mfg.GetFingerprint(gt_mol)))
        tans.append(t)
        qeds.append(float(QED.qed(mol)))
        sas.append(float(sascorer.calculateScore(mol)))
    return {
        "valid_pct": round(valid / max(len(gt_smis), 1) * 100.0, 1),
        "dec_tan_mean": round(float(np.mean(tans)), 4),
        "dec_tan_p90": round(float(np.percentile(tans, 90)), 4),
        "exact_pct": round(exact / max(len(gt_smis), 1) * 100.0, 2),
        "exact_n": exact,
        "qed_mean": round(float(np.mean(qeds)), 3) if qeds else None,
        "sa_mean": round(float(np.mean(sas)), 2) if sas else None,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--targets", nargs="+", default=["brd4", "2p15", "3zme", "2iok", "3a2i"])
    args = ap.parse_args()

    t0 = time.time()
    torch.set_num_threads(8)
    mols = json.loads((ROOT / "data/pilot1_molecules.json").read_text())
    n_mols = len(mols)
    mfg = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)

    vaes = {}
    for label, ckpt_name in [("v2_z160", "selfies_vae_chem_v2_z160.pt"), ("v3_broad_z192", "selfies_vae_chem_v3_broad_z192.pt")]:
        ckpt = torch.load(ROOT / "models" / ckpt_name, map_location="cpu", weights_only=True)
        vocab, max_len = ckpt["vocab"], ckpt["max_len"]
        tok2id = {t: i for i, t in enumerate(vocab)}
        vae = SelfiesVAE(len(vocab), ckpt["emb_dim"], ckpt["hid_dim"], ckpt["z_dim"], max_len).eval()
        vae.load_state_dict(ckpt["state_dict"])
        xt = safe_encode_selfies([m["selfies"] for m in mols], tok2id, max_len)
        zs = []
        with torch.no_grad():
            for i in range(0, len(xt), 512):
                zs.append(vae.encode(xt[i : i + 512].long())[0])
        vaes[label] = (vae, vocab, max_len, torch.cat(zs, dim=0))
        print(f"Encoded {n_mols} mols for {label} (z_dim={ckpt['z_dim']})", flush=True)

    results = {}
    for tgt in args.targets:
        px_p = ROOT / f"data/protenix_base_{tgt}_main.npz"
        px_n2_p = ROOT / f"data/protenix_base_{tgt}_noise2.npz"
        if not px_p.exists():
            continue
        px_main = np.load(px_p)
        px_n2 = np.load(px_n2_p)
        bz_p = ROOT / f"data/boltz2_{tgt}_main.npz"
        has_bz = bz_p.exists()

        ok = px_main["ok"][:n_mols].copy()
        if has_bz:
            bz_main = np.load(bz_p)
            bz_n2 = np.load(ROOT / f"data/boltz2_{tgt}_noise2.npz")
            ok = ok & bz_main["ok"][:n_mols]

        tr_idx = np.array([i for i in range(1536) if ok[i]])
        te_idx = np.array([i for i in range(1536, n_mols) if ok[i]])
        gt_smis = [mols[i]["smiles"] for i in te_idx]

        X_px, X_px1, X_px2, _ = build_views(px_main, px_n2, n_mols, tr_idx, ok)
        st_px = stats_from_noise_cov(X_px[tr_idx], X_px1, X_px2, eta=0.85)
        W_px, _ = st_px.whitener(0.10)
        Z_px = F.normalize(((X_px.to(maps.DT) - st_px.mu) @ W_px).float(), dim=1)

        if has_bz:
            X_bz, X_bz1, X_bz2, _ = build_views(bz_main, bz_n2, n_mols, tr_idx, ok)
            st_bz = stats_from_noise_cov(X_bz[tr_idx], X_bz1, X_bz2, eta=1.00)
            W_bz, _ = st_bz.whitener(0.10)
            Z_bz = F.normalize(((X_bz.to(maps.DT) - st_bz.mu) @ W_bz).float(), dim=1)

        tgt_res = {"n_train": len(tr_idx), "n_test": len(te_idx), "has_boltz2_trunk": has_bz}
        for label, (vae, vocab, max_len, Y) in vaes.items():
            mu_t = Y[tr_idx].mean(0, keepdim=True)
            # Single-model Protenix Base (50/50 NW-Ridge + RBF-KR)
            M_px = maps.fit_wridge(Z_px[tr_idx], Y[tr_idx], maps.Stats(Z_px[tr_idx]), maps.Stats(Y[tr_idx]), gamma=0.10)
            Yh_px_lin = M_px(Z_px[te_idx]).float()
            Yh_px_rbf = fit_rbf_pred(Z_px[tr_idx], Y[tr_idx], Z_px[te_idx])
            Yh_px_ch = 0.5 * Yh_px_lin + 0.5 * Yh_px_rbf
            m_px = eval_pred(Yh_px_ch, Y[te_idx], mu_t)
            d_px = eval_greedy_decode(vae, vocab, max_len, Yh_px_ch, gt_smis, mfg)
            tgt_res[f"{label}_px_champ"] = {**m_px, **d_px}
            print(
                f"[{tgt.upper():4s} | {label:13s} | PX-Champ] R@1={m_px['r1']:6.2f}% FVE={m_px['fve']:+.4f} "
                f"cos={m_px['cos']:.4f} | DecTan={d_px['dec_tan_mean']:.4f} (p90={d_px['dec_tan_p90']:.3f}) "
                f"Exact={d_px['exact_n']}/{len(te_idx)} ({d_px['exact_pct']:.2f}%) QED={d_px['qed_mean']:.3f}",
                flush=True,
            )

            if has_bz:
                U_mm = torch.cat([Z_px, Z_bz], dim=1)
                M_br = maps.BlockRidge([Z_px[tr_idx], Z_bz[tr_idx]], Y[tr_idx], rescale=False)
                Yh_mm_br = M_br([Z_px[te_idx], Z_bz[te_idx]]).float()
                Yh_mm_rbf = fit_rbf_pred(U_mm[tr_idx], Y[tr_idx], U_mm[te_idx])
                Yh_mm_ch = 0.5 * Yh_mm_br + 0.5 * Yh_mm_rbf
                m_mm = eval_pred(Yh_mm_ch, Y[te_idx], mu_t)
                d_mm = eval_greedy_decode(vae, vocab, max_len, Yh_mm_ch, gt_smis, mfg)
                tgt_res[f"{label}_mm_champ"] = {**m_mm, **d_mm}
                print(
                    f"[{tgt.upper():4s} | {label:13s} | MM-Champ] R@1={m_mm['r1']:6.2f}% FVE={m_mm['fve']:+.4f} "
                    f"cos={m_mm['cos']:.4f} | DecTan={d_mm['dec_tan_mean']:.4f} (p90={d_mm['dec_tan_p90']:.3f}) "
                    f"Exact={d_mm['exact_n']}/{len(te_idx)} ({d_mm['exact_pct']:.2f}%) QED={d_mm['qed_mean']:.3f}",
                    flush=True,
                )
        results[tgt] = tgt_res

    out_p = ROOT / "results/pilot1_multitarget_v3_broad.json"
    out_p.write_text(json.dumps({"elapsed_s": round(time.time() - t0, 1), "targets": results}, indent=2) + "\n")
    print(f"Saved {out_p} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()

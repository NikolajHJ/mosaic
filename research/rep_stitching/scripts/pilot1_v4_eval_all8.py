"""Head-to-head 8-target Pilot 1 stitching & zero-gallery decoding benchmark: VAE-v3-Broad (z=192) vs VAE-v4-MS256 (z=256).

Evaluates:
  1. Single-model Protenix Base (50/50 NW-Ridge + RBF-KR) across ALL 8 DBMol targets.
  2. Multi-Model (Protenix Base + Boltz-2 Trunk 50/50 BlockRidge + RBF-KR) across all targets with Boltz-2 trunk.
  3. Both greedy zero-gallery decoding (all 512 unseen scaffold-disjoint mols) AND zero-oracle LC8 decoding (first 128 unseen).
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
import selfies as sf
import torch
import torch.nn.functional as F
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import QED, rdFingerprintGenerator
from rdkit.Contrib.SA_Score import sascorer

from ks import maps
from diag1_vae_decoder_ceiling import safe_encode_selfies
from pilot1_multitarget_v3_eval import eval_greedy_decode, fit_rbf_pred
from pilot1_stitch_eval import stats_from_noise_cov
from pilot12_boltz2_multimodel_cpu import build_views, eval_pred
from train_selfies_vae import SelfiesVAE, tokens_to_smiles

RDLogger.DisableLog("rdApp.*")
ROOT = Path("/work3/s224177/stitching_mol_20261219")


def eval_lc8_subset(vae, vocab, tok2id, max_len, Z_hat, gt_smis, mfg, n_sub=128):
    tans, exact = [], 0
    for i in range(min(n_sub, len(gt_smis))):
        zi = Z_hat[i : i + 1]
        with torch.no_grad():
            sg = tokens_to_smiles(vae.decode_greedy(zi, max_len=max_len + 2)[0].tolist(), vocab)
            ss = vae.decode_greedy(zi.repeat(8, 1), max_len=max_len + 2, temperature=0.65)
        cands = []
        if sg:
            mg = Chem.MolFromSmiles(sg)
            if mg is not None and mg.GetNumHeavyAtoms() >= 6:
                cands.append(Chem.MolToSmiles(mg, canonical=True))
        for j in range(8):
            sc = tokens_to_smiles(ss[j].tolist(), vocab)
            mc = Chem.MolFromSmiles(sc) if sc else None
            if mc is not None and mc.GetNumHeavyAtoms() >= 6:
                cands.append(Chem.MolToSmiles(mc, canonical=True))
        cands = list(dict.fromkeys(cands))
        best_smi = sg
        if len(cands) > 1:
            sfs, vc = [], []
            for cs in cands:
                try:
                    sfs.append(sf.encoder(cs))
                    vc.append(cs)
                except Exception:
                    pass
            if vc:
                xt = safe_encode_selfies(sfs, tok2id, max_len)
                with torch.no_grad():
                    mu_c = vae.encode(xt.long())[0]
                d = torch.cdist(mu_c, zi).squeeze(1)
                best_smi = vc[int(torch.argmin(d).item())]
        mol = Chem.MolFromSmiles(best_smi) if best_smi else None
        gt_mol = Chem.MolFromSmiles(gt_smis[i])
        if mol is not None and gt_mol is not None:
            if Chem.MolToSmiles(mol, canonical=True) == Chem.MolToSmiles(gt_mol, canonical=True):
                exact += 1
            tans.append(float(DataStructs.TanimotoSimilarity(mfg.GetFingerprint(mol), mfg.GetFingerprint(gt_mol))))
        else:
            tans.append(0.0)
    return {
        "lc8_tan_mean": round(float(np.mean(tans)), 4),
        "lc8_exact_n": exact,
        "lc8_n": len(tans),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--targets", nargs="+", default=["brd4", "2p15", "3zme", "2iok", "3a2i", "2v3d", "5l2m", "4zzn"])
    args = ap.parse_args()

    t0 = time.time()
    torch.set_num_threads(8)
    mols = json.loads((ROOT / "data/pilot1_molecules.json").read_text())
    n_mols = len(mols)
    mfg = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)

    vaes = {}
    for label, ckpt_name in [
        ("v3_broad_z192", "selfies_vae_chem_v3_broad_z192.pt"),
        ("v4_ms256", "selfies_vae_chem_v4_ms256.pt"),
    ]:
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
        vaes[label] = (vae, vocab, tok2id, max_len, torch.cat(zs, dim=0))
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
        bz_n2_p = ROOT / f"data/boltz2_{tgt}_noise2.npz"
        has_bz = bz_p.exists() and bz_n2_p.exists()

        ok = px_main["ok"][:n_mols].copy()
        if has_bz:
            bz_main = np.load(bz_p)
            bz_n2 = np.load(bz_n2_p)
            if int(bz_main["ok"][:n_mols].sum()) >= 2000:
                ok = ok & bz_main["ok"][:n_mols]
            else:
                has_bz = False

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
        for label, (vae, vocab, tok2id, max_len, Y) in vaes.items():
            mu_t = Y[tr_idx].mean(0, keepdim=True)
            M_px = maps.fit_wridge(Z_px[tr_idx], Y[tr_idx], maps.Stats(Z_px[tr_idx]), maps.Stats(Y[tr_idx]), gamma=0.10)
            Yh_px_ch = 0.5 * M_px(Z_px[te_idx]).float() + 0.5 * fit_rbf_pred(Z_px[tr_idx], Y[tr_idx], Z_px[te_idx])
            m_px = eval_pred(Yh_px_ch, Y[te_idx], mu_t)
            d_px = eval_greedy_decode(vae, vocab, max_len, Yh_px_ch, gt_smis, mfg)
            lc_px = eval_lc8_subset(vae, vocab, tok2id, max_len, Yh_px_ch, gt_smis, mfg, n_sub=128)
            tgt_res[f"{label}_px_champ"] = {**m_px, **d_px, **lc_px}
            print(
                f"[{tgt.upper():4s} | {label:13s} | PX] R@1={m_px['r1']:6.2f}% FVE={m_px['fve']:+.4f} "
                f"| DecTan={d_px['dec_tan_mean']:.4f} (LC8={lc_px['lc8_tan_mean']:.4f}) "
                f"Exact={d_px['exact_n']}/{len(te_idx)} ({d_px['exact_pct']:.2f}%) QED={d_px['qed_mean']:.3f}",
                flush=True,
            )

            if has_bz:
                U_mm = torch.cat([Z_px, Z_bz], dim=1)
                M_br = maps.BlockRidge([Z_px[tr_idx], Z_bz[tr_idx]], Y[tr_idx], rescale=False)
                Yh_mm_ch = 0.5 * M_br([Z_px[te_idx], Z_bz[te_idx]]).float() + 0.5 * fit_rbf_pred(U_mm[tr_idx], Y[tr_idx], U_mm[te_idx])
                m_mm = eval_pred(Yh_mm_ch, Y[te_idx], mu_t)
                d_mm = eval_greedy_decode(vae, vocab, max_len, Yh_mm_ch, gt_smis, mfg)
                lc_mm = eval_lc8_subset(vae, vocab, tok2id, max_len, Yh_mm_ch, gt_smis, mfg, n_sub=128)
                tgt_res[f"{label}_mm_champ"] = {**m_mm, **d_mm, **lc_mm}
                print(
                    f"[{tgt.upper():4s} | {label:13s} | MM] R@1={m_mm['r1']:6.2f}% FVE={m_mm['fve']:+.4f} "
                    f"| DecTan={d_mm['dec_tan_mean']:.4f} (LC8={lc_mm['lc8_tan_mean']:.4f}) "
                    f"Exact={d_mm['exact_n']}/{len(te_idx)} ({d_mm['exact_pct']:.2f}%) QED={d_mm['qed_mean']:.3f}",
                    flush=True,
                )
        results[tgt] = tgt_res

    out_p = ROOT / "results/pilot1_v4_ms256_eval.json"
    out_p.write_text(json.dumps({"elapsed_s": round(time.time() - t0, 1), "targets": results}, indent=2) + "\n")
    print(f"Saved {out_p} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()

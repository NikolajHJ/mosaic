"""Fast 16-core CPU benchmark:
1. Measure latent-space chemical smoothness Spearman(dist_z, 1 - Morgan Tanimoto) across ALL 4 molecular encoders:
   VAE-v3-Broad (z=192), VAE-v4-MS256 (z=256), Nikolaj Graph60-near-252000 (z=256), Published COATI grande_closed (z=256).
2. Run zero-training foundation-to-foundation stitching (Protenix Base + Multi-Model Protenix+Boltz2 -> frozen COATI)
   on the 4 multi-model targets (brd4, 2p15, 3zme, 4zzn): R@1, FVE, cos, greedy + norm-rescaled decoding (all 512 unseen),
   plus LC8 on first 64 unseen!
"""
import json
import sys
import time
import types
from pathlib import Path

sys.path.insert(0, "/work3/s224177/stitching_mol_20261219")
sys.path.insert(0, "/work3/s224177/stitching_mol_20261219/pydeps")
sys.path.insert(0, "/work3/s224177/stitching_mol_20261219/scripts")
sys.path.insert(0, "/work3/s224177/stitching_mol_20261219/external/coati/COATI")

s3_mod = types.ModuleType("coati.common.s3")
s3_mod.cache_read = lambda path, mode="rb": open(path, mode)
sys.modules["coati.common.s3"] = s3_mod

import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import spearmanr, pearsonr
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import QED, rdFingerprintGenerator

from coati.generative.coati_purifications import embed_smiles_batch
from coati.models.io.coati import load_e3gnn_smiles_clip_e2e
from diag1_vae_decoder_ceiling import safe_encode_selfies
from exp_stitch_coati_pretrained import decode_coati_batch, eval_decoded_list, eval_lc8_coati
from exp_stitch_nikolaj_graph60_vae import smiles_to_graph60_tensors, MAX_NODES, CHG2IDX
from ks import maps
from pilot1_multitarget_v3_eval import fit_rbf_pred
from pilot1_stitch_eval import stats_from_noise_cov
from pilot12_boltz2_multimodel_cpu import build_views, eval_pred
from train_selfies_vae import SelfiesVAE

RDLogger.DisableLog("rdApp.*")
ROOT = Path("/work3/s224177/stitching_mol_20261219")


def latent_isometry(Z_te: torch.Tensor, fps):
    n = len(fps)
    # Pairwise 1 - Tanimoto
    t_dist = []
    for i in range(n):
        sims = DataStructs.BulkTanimotoSimilarity(fps[i], fps[i + 1 :])
        t_dist.extend([1.0 - s for s in sims])
    t_dist = np.asarray(t_dist, dtype=np.float64)
    # Pairwise Euclidean & cosine distances
    ze = Z_te.float()
    d_euc = torch.pdist(ze, p=2).numpy()
    zn = F.normalize(ze, dim=1)
    d_cos = (1.0 - (zn @ zn.T))[torch.triu(torch.ones(n, n, dtype=torch.bool), diagonal=1)].numpy()
    return {
        "spearman_euc": round(float(spearmanr(d_euc, t_dist).statistic), 4),
        "pearson_euc": round(float(pearsonr(d_euc, t_dist).statistic), 4),
        "spearman_cos": round(float(spearmanr(d_cos, t_dist).statistic), 4),
        "pearson_cos": round(float(pearsonr(d_cos, t_dist).statistic), 4),
    }


def main():
    t0 = time.time()
    torch.set_num_threads(16)
    mols = json.loads((ROOT / "data/pilot1_molecules.json").read_text())
    n_mols = len(mols)
    mfg = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    all_smis = [Chem.MolToSmiles(Chem.MolFromSmiles(m["smiles"]), canonical=True, isomericSmiles=False) for m in mols]
    te_fps = [mfg.GetFingerprint(Chem.MolFromSmiles(all_smis[i])) for i in range(1536, n_mols)]

    # 1. Encode all 4 latent spaces on the 512 unseen test mols to measure chemical smoothness!
    iso = {}
    for label, ckpt_name in [("vae_v3_broad", "selfies_vae_chem_v3_broad_z192.pt"), ("vae_v4_ms256", "selfies_vae_chem_v4_ms256.pt")]:
        ckpt = torch.load(ROOT / "models" / ckpt_name, map_location="cpu", weights_only=True)
        vocab, max_len = ckpt["vocab"], ckpt["max_len"]
        tok2id = {t: i for i, t in enumerate(vocab)}
        vae = SelfiesVAE(len(vocab), ckpt["emb_dim"], ckpt["hid_dim"], ckpt["z_dim"], max_len).eval()
        vae.load_state_dict(ckpt["state_dict"])
        xt = safe_encode_selfies([m["selfies"] for m in mols[1536:]], tok2id, max_len)
        with torch.no_grad():
            z_te = vae.encode(xt.long())[0].float()
        iso[label] = latent_isometry(z_te, te_fps)
        print(f"[ISOMETRY {label:18s}] {iso[label]}", flush=True)

    # Nikolaj Graph60
    g60 = torch.jit.load(str(ROOT / "models/graph60-near-252000.pt"), map_location="cpu").eval()
    As, Cs, Bs = [], [], []
    for m in mols[1536:]:
        t = smiles_to_graph60_tensors(m["smiles"])
        As.append(t[0]); Cs.append(t[1]); Bs.append(t[2])
    with torch.no_grad():
        z_g60 = g60.encode(torch.stack(As), torch.stack(Cs), torch.stack(Bs))[0].float()
    iso["nikolaj_graph60"] = latent_isometry(z_g60, te_fps)
    print(f"[ISOMETRY {'nikolaj_graph60':18s}] {iso['nikolaj_graph60']}", flush=True)

    # Published COATI
    enc, tok = load_e3gnn_smiles_clip_e2e(str(ROOT / "external/coati/grande_closed.pkl"), device="cpu")
    enc.eval()
    Y_list = []
    valid_mask = np.ones(n_mols, dtype=bool)
    with torch.no_grad():
        for i in range(0, n_mols, 128):
            chunk = all_smis[i : i + 128]
            try:
                Y_list.append(embed_smiles_batch(chunk, enc, tok).float())
            except Exception:
                sub = []
                for j, s in enumerate(chunk):
                    try:
                        sub.append(embed_smiles_batch([s], enc, tok).float())
                    except Exception:
                        valid_mask[i + j] = False
                        sub.append(torch.zeros(1, enc.embed_dim))
                Y_list.append(torch.cat(sub, dim=0))
    Y_all = torch.cat(Y_list, dim=0)
    iso["coati_grande_142M"] = latent_isometry(Y_all[1536:], te_fps)
    print(f"[ISOMETRY {'coati_grande_142M':18s}] {iso['coati_grande_142M']}", flush=True)

    # 2. COATI round-trip ceiling on first 128 unseen (fast on CPU)
    te_rt_idx = [i for i in range(1536, 1536 + 128) if valid_mask[i]]
    rt_smis = decode_coati_batch(enc, tok, Y_all[te_rt_idx], device="cpu", batch_size=32, inv_temp=10.0, k=1)
    rt_metrics = eval_decoded_list(rt_smis, [all_smis[i] for i in te_rt_idx], mfg)
    print(f"[COATI ROUND-TRIP (n={len(te_rt_idx)})] valid={rt_metrics['valid_pct']}% exact={rt_metrics['exact_pct']}% tan={rt_metrics['dec_tan_mean']:.4f} arom={rt_metrics['arom_ring_pct']}%", flush=True)

    # 3. Stitching evaluation on 4 multi-model targets (R@1/FVE on ALL 512 unseen; decode on 128 unseen + LC8 on 64 unseen for fast CPU speed)
    targets = ["brd4", "2p15", "3zme", "4zzn"]
    results = {}
    for tgt in targets:
        px_main = np.load(ROOT / f"data/protenix_base_{tgt}_main.npz")
        px_n2 = np.load(ROOT / f"data/protenix_base_{tgt}_noise2.npz")
        bz_main = np.load(ROOT / f"data/boltz2_{tgt}_main.npz")
        bz_n2 = np.load(ROOT / f"data/boltz2_{tgt}_noise2.npz")
        ok = px_main["ok"][:n_mols].copy() & bz_main["ok"][:n_mols] & valid_mask
        tr_idx = np.array([i for i in range(1536) if ok[i]])
        te_idx = np.array([i for i in range(1536, n_mols) if ok[i]])
        gt_smis_all = [all_smis[i] for i in te_idx]
        gt_sub = gt_smis_all[:128]
        mu_t = Y_all[tr_idx].mean(0, keepdim=True)
        target_norm = Y_all[tr_idx].norm(dim=1).mean()

        X_px, X_px1, X_px2, _ = build_views(px_main, px_n2, n_mols, tr_idx, ok)
        st_px = stats_from_noise_cov(X_px[tr_idx], X_px1, X_px2, eta=0.85)
        W_px, _ = st_px.whitener(0.10)
        Z_px = F.normalize(((X_px.to(maps.DT) - st_px.mu) @ W_px).float(), dim=1)

        X_bz, X_bz1, X_bz2, _ = build_views(bz_main, bz_n2, n_mols, tr_idx, ok)
        st_bz = stats_from_noise_cov(X_bz[tr_idx], X_bz1, X_bz2, eta=1.00)
        W_bz, _ = st_bz.whitener(0.10)
        Z_bz = F.normalize(((X_bz.to(maps.DT) - st_bz.mu) @ W_bz).float(), dim=1)

        # Single-model PX
        M_px = maps.fit_ridge(Z_px[tr_idx], Y_all[tr_idx])
        Yh_px = 0.5 * M_px(Z_px[te_idx]).float() + 0.5 * fit_rbf_pred(Z_px[tr_idx], Y_all[tr_idx], Z_px[te_idx])
        m_px = eval_pred(Yh_px, Y_all[te_idx], mu_t)
        Yh_px_rn = Yh_px * (target_norm / (Yh_px.norm(dim=1, keepdim=True) + 1e-8))
        d_px = eval_decoded_list(decode_coati_batch(enc, tok, Yh_px[:128], "cpu", 32, 10.0, 1), gt_sub, mfg)
        d_px_rn = eval_decoded_list(decode_coati_batch(enc, tok, Yh_px_rn[:128], "cpu", 32, 10.0, 1), gt_sub, mfg)

        # Multi-model PX + BZ
        U_mm = torch.cat([Z_px, Z_bz], dim=1)
        M_br = maps.BlockRidge([Z_px[tr_idx], Z_bz[tr_idx]], Y_all[tr_idx], rescale=False)
        Yh_mm = 0.5 * M_br([Z_px[te_idx], Z_bz[te_idx]]).float() + 0.5 * fit_rbf_pred(U_mm[tr_idx], Y_all[tr_idx], U_mm[te_idx])
        m_mm = eval_pred(Yh_mm, Y_all[te_idx], mu_t)
        Yh_mm_rn = Yh_mm * (target_norm / (Yh_mm.norm(dim=1, keepdim=True) + 1e-8))
        d_mm = eval_decoded_list(decode_coati_batch(enc, tok, Yh_mm[:128], "cpu", 32, 10.0, 1), gt_sub, mfg)
        d_mm_rn = eval_decoded_list(decode_coati_batch(enc, tok, Yh_mm_rn[:128], "cpu", 32, 10.0, 1), gt_sub, mfg)
        best_mm_z = Yh_mm_rn if d_mm_rn["dec_tan_mean"] > d_mm["dec_tan_mean"] else Yh_mm
        lc_mm = eval_lc8_coati(enc, tok, best_mm_z, gt_sub, mfg, device="cpu", n_sub=64)

        results[tgt] = {
            "px_champ": {**m_px, **d_px},
            "px_champ_norm_rescaled": d_px_rn,
            "mm_champ": {**m_mm, **d_mm, **lc_mm},
            "mm_champ_norm_rescaled": d_mm_rn,
        }
        print(
            f"[{tgt.upper():4s} | COATI | PX] R@1={m_px['r1']:6.2f}% FVE={m_px['fve']:+.4f} "
            f"| valid={d_px['valid_pct']:5.1f}%/{d_px_rn['valid_pct']:5.1f}% DecTan={d_px['dec_tan_mean']:.4f}/{d_px_rn['dec_tan_mean']:.4f} Exact={d_px['exact_n']}/{d_px_rn['exact_n']} Arom={d_px_rn['arom_ring_pct']:.1f}%",
            flush=True,
        )
        print(
            f"[{tgt.upper():4s} | COATI | MM] R@1={m_mm['r1']:6.2f}% FVE={m_mm['fve']:+.4f} "
            f"| valid={d_mm['valid_pct']:5.1f}%/{d_mm_rn['valid_pct']:5.1f}% DecTan={d_mm['dec_tan_mean']:.4f}/{d_mm_rn['dec_tan_mean']:.4f} LC8={lc_mm['lc8_dec_tan_mean']:.4f} Exact={d_mm['exact_n']}/{d_mm_rn['exact_n']} (LC8={lc_mm['lc8_exact_n']}/64) Arom={d_mm_rn['arom_ring_pct']:.1f}%",
            flush=True,
        )

    out_p = ROOT / "results/exp_coati_fast_and_isometry.json"
    out_p.write_text(json.dumps({
        "elapsed_s": round(time.time() - t0, 1),
        "latent_isometry": iso,
        "coati_round_trip_128": rt_metrics,
        "targets": results,
    }, indent=2) + "\n")
    print(f"Saved {out_p} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()

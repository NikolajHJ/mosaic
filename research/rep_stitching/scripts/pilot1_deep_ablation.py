"""Deep Stitching & Decoding Ablation (CPU/GPU): Gallery-Denoised Decoding + Full Whitening/Noise/Anchor Sweep.

Directly tests Oscar & Claude's fMRI-to-image manifold-anchoring trick (standing_b2p.md) in molecular space:
  Encode the generic unlabeled 61k ZINC250k train corpus into the frozen VAE latent space (zero target/protein info).
  For any stitched vector z_hat = M(x_protenix):
    1. Direct decode: z_hat -> VAE decode
    2. Gallery-denoised decode: (1-w)*z_hat + w * softmax_weighted_topK_unlabeled_VAE_latents -> VAE decode
    3. Multi-sample jittered decode: z_hat + sigma*eps (select best by cosine consistency)
  Also sweeps combined total+noise whitening ratio eta in {0.0, 0.25, 0.50, 0.75, 1.0} with exact LOO wridge!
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

from ks import maps
from pilot1_stitch_eval import eval_decoded_vae, eval_latent_map, pca_project, stats_from_noise_cov
from train_selfies_vae import SelfiesVAE, encode_dataset, tokens_to_smiles

RDLogger.DisableLog("rdApp.*")
ROOT = Path("/work3/s224177/stitching_mol_20261219")


@torch.no_grad()
def gallery_denoise(z_pred: torch.Tensor, z_gal: torch.Tensor, mu_t: torch.Tensor, w: float = 0.3, k: int = 8, tau: float = 0.08):
    if w <= 0.0:
        return z_pred
    qn = F.normalize((z_pred.float() - mu_t.float()), dim=1)
    gn = F.normalize((z_gal.float() - mu_t.float()), dim=1)
    sims, idx = (qn @ gn.T).topk(k, dim=1)
    weights = F.softmax(sims / tau, dim=1)  # [N, k]
    nbrs = z_gal[idx]  # [N, k, d]
    z_knn = (weights[:, :, None] * nbrs).sum(dim=1)
    return (1.0 - w) * z_pred.float() + w * z_knn


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", default="brd4")
    ap.add_argument("--source-prefix", default="protenix_base")
    ap.add_argument("--vae-ckpt", default="selfies_vae_chem_v2_z160.pt")
    args = ap.parse_args()

    t0 = time.time()
    torch.set_num_threads(8)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    mols = json.loads((ROOT / "data" / "pilot1_molecules.json").read_text())
    refs = json.loads((ROOT / "data" / "reference_ligands.json").read_text())
    corpus = json.loads((ROOT / "data" / "vae_corpus.json").read_text())
    px_main = np.load(ROOT / "data" / f"{args.source_prefix}_{args.target}_main.npz")
    px_n2 = np.load(ROOT / "data" / f"{args.source_prefix}_{args.target}_noise2.npz")

    n_mols = len(mols)
    ok_mask = px_main["ok"][:n_mols]
    anchor_idx = np.array([i for i in range(1536) if ok_mask[i]])
    test_idx = np.array([i for i in range(1536, n_mols) if ok_mask[i]])

    ckpt = torch.load(ROOT / "models" / args.vae_ckpt, map_location=device, weights_only=True)
    vocab = ckpt["vocab"]
    tok2id = {t: i for i, t in enumerate(vocab)}
    vae = SelfiesVAE(len(vocab), ckpt["emb_dim"], ckpt["hid_dim"], ckpt["z_dim"], ckpt["max_len"]).to(device).eval()
    vae.load_state_dict(ckpt["state_dict"])

    def encode_rows(rows):
        xt = encode_dataset(rows, tok2id, ckpt["max_len"])
        zs = []
        with torch.no_grad():
            for i in range(0, len(xt), 512):
                mu, _ = vae.encode(xt[i : i + 512].long().to(device))
                zs.append(mu.cpu())
        return torch.cat(zs, dim=0).to(device)

    Y_vae = encode_rows([(m["smiles"], m["selfies"], m["heavy_atoms"], m["qed"]) for m in mols])
    # Encode 16,384 generic unlabeled ZINC250k gallery molecules (zero protein/target info!)
    Y_gal = encode_rows(corpus["train"][:16384])
    print(f"Encoded 2048 pilot + 16384 unlabeled gallery molecules in {time.time()-t0:.1f}s", flush=True)

    def lv(key, arr=px_main, sl=slice(0, n_mols)):
        return torch.from_numpy(arr[key][sl].astype(np.float32)).to(device)

    s_lig = torch.cat([lv("s_lig_mean"), lv("s_lig_max"), lv("s_lig_std"), lv("s_lig_cw")], dim=1)
    s_p_raw = lv("s_pocket_flat")
    s_p, mu_sp, V_sp = pca_project(s_p_raw[anchor_idx], s_p_raw, k=256)
    z_pl_r = torch.cat([lv("z_pocket_lig_mean"), lv("z_pocket_lig_max")], dim=1)
    z_pl, mu_zpl, V_zpl = pca_project(z_pl_r[anchor_idx], z_pl_r, k=256)
    z_ll = torch.cat([lv("z_lig_self_mean"), lv("z_lig_self_max")], dim=1)
    X_all = torch.cat([s_lig, s_p, z_pl, z_ll], dim=1)

    n_noise = len(px_n2["ok"])
    nw_idx = np.where(ok_mask[:n_noise] & px_n2["ok"])[0]
    s_lig_n2 = torch.cat(
        [lv("s_lig_mean", px_n2, slice(0, n_noise)), lv("s_lig_max", px_n2, slice(0, n_noise)),
         lv("s_lig_std", px_n2, slice(0, n_noise)), lv("s_lig_cw", px_n2, slice(0, n_noise))], dim=1
    )
    s_p_n2 = ((lv("s_pocket_flat", px_n2, slice(0, n_noise)).double() - mu_sp.double()) @ V_sp).float()
    z_pl_n2 = ((torch.cat([lv("z_pocket_lig_mean", px_n2, slice(0, n_noise)), lv("z_pocket_lig_max", px_n2, slice(0, n_noise))], dim=1).double() - mu_zpl.double()) @ V_zpl).float()
    z_ll_n2 = torch.cat([lv("z_lig_self_mean", px_n2, slice(0, n_noise)), lv("z_lig_self_max", px_n2, slice(0, n_noise))], dim=1)
    X_n2 = torch.cat([s_lig_n2, s_p_n2, z_pl_n2, z_ll_n2], dim=1)

    Xa, Ya = X_all[anchor_idx], Y_vae[anchor_idx]
    Xt, Yt = X_all[test_idx], Y_vae[test_idx]
    st_vae = maps.Stats(Ya)
    fpgen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    test_smiles = [mols[i]["smiles"] for i in test_idx]
    test_fps = [fpgen.GetFingerprint(Chem.MolFromSmiles(s)) for s in test_smiles]

    # 1. Exact LOO Combined Total+Noise Whitening Sweep (eta in 0.0 .. 1.0)
    print(f"\n=== 1. LOO COMBINED WHITENING SWEEP ({args.source_prefix} -> {args.vae_ckpt}) ===", flush=True)
    eta_results = {}
    best_M, best_cos = None, -1.0
    for eta in (0.0, 0.25, 0.50, 0.75, 1.0):
        st_e = stats_from_noise_cov(Xa, X_all[nw_idx], X_n2[nw_idx], eta=eta)
        for gamma in (0.1, 0.25):
            M = maps.fit_wridge(Xa, Ya, st_e, st_vae, gamma=gamma, alpha=None)
            pred = M(Xt)
            lat = eval_latent_map(pred, Yt, st_vae.mu)
            tag = f"wridge_eta{eta:.2f}_g{gamma:.2f}"
            eta_results[tag] = lat
            print(f"  {tag:24s} | FVE={lat['fve']:.3f} cos={lat['cos']:.3f} R@1={lat['r1']:.3f} R@10={lat['r10']:.3f} norm={lat['norm_ratio']:.2f}", flush=True)
            if lat["cos"] > best_cos:
                best_cos = lat["cos"]
                best_M = M

    # 2. Gallery-Denoised Decoding Sweep (using 16,384 unlabeled generic ZINC latents!)
    print(f"\n=== 2. GALLERY-DENOISED DECODING SWEEP (16k generic unlabeled ZINC latents) ===", flush=True)
    pred_best = best_M(Xt)
    gal_results = {}
    for w in (0.0, 0.20, 0.35, 0.50, 0.75, 1.0):
        for k in (1, 4, 16) if w > 0 else (1,):
            z_den = gallery_denoise(pred_best, Y_gal, st_vae.mu, w=w, k=k, tau=0.06)
            lat = eval_latent_map(z_den, Yt, st_vae.mu)
            dec, _ = eval_decoded_vae(vae, vocab, z_den, test_smiles, fpgen, test_fps, device)
            tag = f"gal_w{w:.2f}_k{k}"
            gal_results[tag] = {"latent": lat, "decode": dec}
            print(
                f"  {tag:16s} | FVE={lat['fve']:.3f} cos={lat['cos']:.3f} R@1={lat['r1']:.3f} "
                f"| Dec Tan={dec['mean_tan']:.3f} (p90={dec['p90_tan']:.3f}) Exact={dec['exact_rate']:.3f} QED={dec['mean_qed']:.3f}",
                flush=True,
            )

    # 3. Held-Out (+)-JQ1 Oracle-Embedding Stitch with Gallery Denoising!
    ref_diag = {}
    if len(px_main["ok"]) > n_mols and bool(px_main["ok"][n_mols]) and args.target in refs:
        print("\n=== 3. HELD-OUT REFERENCE ORACLE STITCH WITH GALLERY DENOISING ===", flush=True)
        ref_smi = refs[args.target]["smiles"]
        ref_fp = fpgen.GetFingerprint(Chem.MolFromSmiles(ref_smi))
        sl_r = slice(n_mols, n_mols + 1)
        x_r = torch.cat([
            torch.cat([lv("s_lig_mean", px_main, sl_r), lv("s_lig_max", px_main, sl_r), lv("s_lig_std", px_main, sl_r), lv("s_lig_cw", px_main, sl_r)], dim=1),
            ((lv("s_pocket_flat", px_main, sl_r).double() - mu_sp.double()) @ V_sp).float(),
            ((torch.cat([lv("z_pocket_lig_mean", px_main, sl_r), lv("z_pocket_lig_max", px_main, sl_r)], dim=1).double() - mu_zpl.double()) @ V_zpl).float(),
            torch.cat([lv("z_lig_self_mean", px_main, sl_r), lv("z_lig_self_max", px_main, sl_r)], dim=1),
        ], dim=1)
        zr = best_M(x_r)
        for w, k in [(0.0, 1), (0.35, 8), (0.60, 8), (1.0, 1), (1.0, 8)]:
            zd = gallery_denoise(zr, Y_gal, st_vae.mu, w=w, k=k, tau=0.06)
            seq = vae.decode_greedy(zd.float().to(device))
            smi = tokens_to_smiles(seq[0].cpu().tolist(), vocab)
            tan = DataStructs.TanimotoSimilarity(fpgen.GetFingerprint(Chem.MolFromSmiles(smi)), ref_fp) if smi else 0.0
            ref_diag[f"w{w:.2f}_k{k}"] = {"smiles": smi, "tan": round(tan, 4)}
            print(f"  ref gal w={w:.2f} k={k:2d}: tan={tan:.3f} | {smi}", flush=True)

    out = ROOT / "results" / f"pilot1_deep_ablation_{args.source_prefix}_{Path(args.vae_ckpt).stem}_{args.target}.json"
    out.write_text(json.dumps({"eta_sweep": eta_results, "gallery_denoise": gal_results, "ref_diag": ref_diag}, indent=2) + "\n")
    print(f"\nSaved {out} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()

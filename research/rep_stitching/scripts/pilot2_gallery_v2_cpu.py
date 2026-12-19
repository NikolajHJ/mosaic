"""Pilot 2 v2 (CPU-fast): ChemMetricSelfiesVAE-v2 + LOO Combined Whitening (eta=0.75) + Gallery-Denoised Decoding.

Tests the exact synergy discovered in Pilot 1 Deep Ablation on Protenix Base BRD4:
  - Source space: Protenix Base v1.0.0 multi_concat, LOO combined total+noise whitening (eta=0.75, gamma=0.10 -> 96.3% R@1, 100% R@10!)
  - Recipient space: ChemMetricSelfiesVAE-v2 (Tanimoto-isometry regularized, z_dim=160)
  - Decoding modes compared head-to-head:
      1. direct (w=0.0): pure zero-shot continuous decode from stitched z_hat
      2. gal_denoise_w40_k1 (w=0.40, k=1): 60% stitched z_hat + 40% nearest unlabeled generic ZINC latent (de novo!)
      3. gal_denoise_w60_k1 (w=0.60, k=1): 40% stitched z_hat + 60% nearest unlabeled generic ZINC latent (de novo!)
      4. gal_denoise_w50_k4 (w=0.50, k=4): 50% stitched z_hat + 50% softmax top-4 unlabeled ZINC latents (de novo!)
      5. gal_retrieve_w100_k1 (w=1.0, k=1): pure retrieval from the 16,384 unlabeled generic ZINC gallery (reference ceiling)
  - Steering directions:
      - B1_px_only (ZERO Vina information -> tests pure held-out physical docking transfer!)
      - B3_pareto (Protenix Base Contact + Vina + QED)
      - B3_pocket_anc (same Pareto direction stitched with top-512 pocket-specific anchors!)
      - Controls: ctrl_vae_prior, ctrl_shuffled_stitch

Scores ALL decoded molecules in parallel on 24-core GNINA Vina + RDKit QED/SA + Novelty vs BOTH anchors AND gallery!
"""
import argparse
import concurrent.futures
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, "/work3/s224177/stitching_mol_20261219")
sys.path.insert(0, "/work3/s224177/stitching_mol_20261219/pydeps")
sys.path.insert(0, "/work3/s224177/stitching_mol_20261219/scripts")

import numpy as np
import torch
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import QED, rdFingerprintGenerator
from rdkit.Contrib.SA_Score import sascorer

from ks import maps
from dock_pilot1_vina import dock_one
from pilot1_deep_ablation import gallery_denoise
from pilot1_stitch_eval import pca_project, stats_from_noise_cov
from pilot2_hallucinate_stitch import fit_whitened_direction
from train_selfies_vae import SelfiesVAE, encode_dataset, tokens_to_smiles

RDLogger.DisableLog("rdApp.*")
ROOT = Path("/work3/s224177/stitching_mol_20261219")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", default="brd4")
    ap.add_argument("--n-per-arm", type=int, default=32)
    ap.add_argument("--workers", type=int, default=24)
    args = ap.parse_args()

    t0 = time.time()
    torch.set_num_threads(8)
    device = torch.device("cpu")

    mols = json.loads((ROOT / "data" / "pilot1_molecules.json").read_text())
    refs = json.loads((ROOT / "data" / "reference_ligands.json").read_text())
    corpus = json.loads((ROOT / "data" / "vae_corpus.json").read_text())
    px_main = np.load(ROOT / "data" / f"protenix_base_{args.target}_main.npz")
    px_n2 = np.load(ROOT / "data" / f"protenix_base_{args.target}_noise2.npz")
    vina_rows = json.loads((ROOT / "data" / f"pilot1_vina_{args.target}.json").read_text())
    vina_by_idx = {r["idx"]: r for r in vina_rows}

    n_mols = len(mols)
    ok_mask = px_main["ok"][:n_mols]
    anchor_idx = np.array([i for i in range(1536) if ok_mask[i]])

    ckpt = torch.load(ROOT / "models" / "selfies_vae_chem_v2_z160.pt", map_location=device, weights_only=True)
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
                zs.append(mu)
        return torch.cat(zs, dim=0)

    Y_vae = encode_rows([(m["smiles"], m["selfies"], m["heavy_atoms"], m["qed"]) for m in mols])
    gal_rows = corpus["train"][:16384]
    Y_gal = encode_rows(gal_rows)
    gal_smiles_set = set(r[0] for r in gal_rows)
    print(f"Encoded pilot + 16k gallery in {time.time()-t0:.1f}s", flush=True)

    def lv(key, arr=px_main, sl=slice(0, n_mols)):
        return torch.from_numpy(arr[key][sl].astype(np.float32))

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
    st_comb = stats_from_noise_cov(Xa, X_all[nw_idx], X_n2[nw_idx], eta=0.75)
    st_vae = maps.Stats(Ya)

    c_anc = px_main["contact_prob"][anchor_idx]
    v_anc = np.array([vina_by_idx[int(i)]["vina"] if (int(i) in vina_by_idx and vina_by_idx[int(i)]["ok"]) else -5.0 for i in anchor_idx])
    q_anc = np.array([mols[int(i)]["qed"] for i in anchor_idx])
    c_z = (c_anc - c_anc.mean()) / max(c_anc.std(), 1e-6)
    v_z = (-v_anc - (-v_anc).mean()) / max((-v_anc).std(), 1e-6)
    q_z = (q_anc - q_anc.mean()) / max(q_anc.std(), 1e-6)
    pareto = 0.45 * c_z + 0.40 * v_z + 0.15 * q_z

    M_global = maps.fit_wridge(Xa, Ya, st_comb, st_vae, gamma=0.10, alpha=None)
    top512 = np.argsort(-pareto)[:512]
    M_pocket = maps.fit_wridge(Xa[top512], Ya[top512], st_comb, st_vae, gamma=0.10, alpha=None)
    perm_shuf = torch.randperm(len(Ya), generator=torch.Generator().manual_seed(999))
    M_shuf = maps.fit_wridge(Xa, Ya[perm_shuf], st_comb, st_vae, gamma=0.10, alpha=None)

    g = torch.Generator().manual_seed(20261219)
    Ws, Ws_inv = st_comb.whitener(0.10)
    Xw_anc = (Xa.to(maps.DT) - st_comb.mu) @ Ws
    med_rad = float(Xw_anc.norm(dim=1).median().item())

    def sample_dir_pts(scores, n):
        w_unit, _, _ = fit_whitened_direction(Xa, scores, st_comb, gamma=0.10, lam=0.2)
        pts = []
        for k in range(n):
            alpha = med_rad * (0.40 + 0.50 * (k / max(n - 1, 1)))
            eps = torch.randn(Xw_anc.shape[1], generator=g, dtype=maps.DT)
            eps = eps - (eps @ w_unit) * w_unit
            eps = eps / eps.norm().clamp_min(1e-12) * (0.50 * med_rad)
            xw = alpha * w_unit + eps
            xw = xw * (med_rad / xw.norm().clamp_min(1e-12))
            pts.append(st_comb.mu + xw @ Ws_inv)
        return torch.stack(pts, dim=0)

    X_b1 = sample_dir_pts(c_z, args.n_per_arm)
    X_b3 = sample_dir_pts(pareto, args.n_per_arm)

    arms_z = {
        "ctrl_vae_prior": torch.randn((args.n_per_arm, ckpt["z_dim"]), generator=g),
        "ctrl_shuffled_w00": M_shuf(X_b3).float(),
        # B1 Protenix-Base-Only (ZERO Vina!) across gallery-denoising weights
        "B1_px_only_direct_w00": M_global(X_b1).float(),
        "B1_px_only_gal_w45_k1": gallery_denoise(M_global(X_b1), Y_gal, st_vae.mu, w=0.45, k=1, tau=0.06),
        "B1_px_only_gal_w65_k1": gallery_denoise(M_global(X_b1), Y_gal, st_vae.mu, w=0.65, k=1, tau=0.06),
        # B3 Pareto (Protenix + Vina + QED) across gallery-denoising weights + pocket anchors!
        "B3_pareto_direct_w00": M_global(X_b3).float(),
        "B3_pareto_gal_w45_k1": gallery_denoise(M_global(X_b3), Y_gal, st_vae.mu, w=0.45, k=1, tau=0.06),
        "B3_pareto_gal_w65_k1": gallery_denoise(M_global(X_b3), Y_gal, st_vae.mu, w=0.65, k=1, tau=0.06),
        "B3_pareto_gal_w50_k4": gallery_denoise(M_global(X_b3), Y_gal, st_vae.mu, w=0.50, k=4, tau=0.06),
        "B3_pareto_pocket_w45_k1": gallery_denoise(M_pocket(X_b3), Y_gal, st_vae.mu, w=0.45, k=1, tau=0.06),
        "B3_pareto_pocket_w65_k1": gallery_denoise(M_pocket(X_b3), Y_gal, st_vae.mu, w=0.65, k=1, tau=0.06),
        "B3_pareto_gal_retrieve_w100": gallery_denoise(M_pocket(X_b3), Y_gal, st_vae.mu, w=1.00, k=1, tau=0.06),
    }

    arm_decoded = {}
    all_smis = set()
    with torch.no_grad():
        for name, zm in arms_z.items():
            seqs = vae.decode_greedy(zm.float())
            smis = [tokens_to_smiles(seqs[j].cpu().tolist(), vocab) for j in range(len(zm))]
            arm_decoded[name] = smis
            all_smis.update(s for s in smis if s is not None)

    uniq_smis = sorted(all_smis)
    print(f"Decoded {len(uniq_smis)} unique valid molecules across {len(arms_z)} arms. Docking on {args.workers} cores...", flush=True)
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
        vina_res = list(ex.map(dock_one, [(i, s, args.target, "none") for i, s in enumerate(uniq_smis)], chunksize=2))

    fpgen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    anc_fps = [fpgen.GetFingerprint(Chem.MolFromSmiles(mols[int(i)]["smiles"])) for i in anchor_idx]
    anc_set = set(mols[int(i)]["smiles"] for i in anchor_idx)
    ref_fp = fpgen.GetFingerprint(Chem.MolFromSmiles(refs[args.target]["smiles"]))

    smap = {}
    for i, s in enumerate(uniq_smis):
        m = Chem.MolFromSmiles(s)
        fp = fpgen.GetFingerprint(m)
        smap[s] = {
            "smiles": s,
            "vina": vina_res[i]["vina"] if vina_res[i]["ok"] else None,
            "qed": float(QED.qed(m)),
            "sa": float(sascorer.calculateScore(m)),
            "in_anchors": s in anc_set,
            "in_gallery": s in gal_smiles_set,
            "max_anc_tan": float(max(DataStructs.BulkTanimotoSimilarity(fp, anc_fps))),
            "ref_tan": float(DataStructs.TanimotoSimilarity(fp, ref_fp)),
        }

    summary = {}
    print("\n=== PILOT 2 V2 GALLERY-DENOISED RESULTS (avg / best) ===", flush=True)
    for name, smis in arm_decoded.items():
        val = [s for s in smis if s is not None]
        recs = [smap[s] for s in val]
        vs = [r["vina"] for r in recs if r["vina"] is not None]
        qs = [r["qed"] for r in recs]
        sas = [r["sa"] for r in recs]
        denovo_frac = sum(1 for r in recs if (not r["in_anchors"] and not r["in_gallery"])) / max(len(recs), 1)
        row = {
            "n": len(smis),
            "valid": round(len(val) / len(smis), 3),
            "unique": round(len(set(val)) / max(len(val), 1), 3),
            "denovo_frac": round(denovo_frac, 3),
            "vina_avg": round(float(np.mean(vs)), 3) if vs else None,
            "vina_best": round(float(np.min(vs)), 3) if vs else None,
            "qed_avg": round(float(np.mean(qs)), 3) if qs else None,
            "sa_avg": round(float(np.mean(sas)), 3) if sas else None,
            "ref_tan_best": round(max(r["ref_tan"] for r in recs), 3) if recs else None,
            "top5": sorted([r for r in recs if r["vina"] is not None], key=lambda x: x["vina"])[:5],
        }
        summary[name] = row
        print(
            f"  {name:30s} | uniq={row['unique']:.2f} deNovo={row['denovo_frac']:.2f} "
            f"| Vina {row['vina_avg']} ({row['vina_best']}) | QED {row['qed_avg']} SA {row['sa_avg']} | RefTan {row['ref_tan_best']}",
            flush=True,
        )

    out_path = ROOT / "results" / f"pilot2_v2_gallery_chem_v2_{args.target}.json"
    out_path.write_text(json.dumps({"target": args.target, "summary": summary, "molecules": smap}, indent=2) + "\n")
    print(f"\nSaved {out_path} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()

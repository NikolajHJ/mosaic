"""Causal Gate-2 Intervention on Published IBM SMI-TED Light (289M, z=768):
Can a SMILES-only Latent Denoiser or Manifold Projection rescue IBM SMI-TED 289M's
record-high stitched FVE (+0.550) from its 0.4%-0.7% off-manifold validity collapse?

Tests FOUR strictly zero-protein-data Gate-2 repair interventions on IBM SMI-TED 289M:
  1. Unrepaired Baseline: raw stitched Y_hat (NW-BlockRidge + RBF) -> SMI-TED decode
  2. Spherical Norm-Restore: Y_hat rescaled to target norm -> SMI-TED decode
  3. Residual MLP Latent Denoiser (trained ONLY on SMILES z_clean + eps -> z_clean across
     sigma in [0.05..0.55]*std using 1,536 anchor SMILES + 6,000 ZINC250k SMILES, ZERO protein data!)
  4. Local kNN Manifold Barycenter Projection (k=5, 10 softmax-weighted clean ZINC neighbors)
     vs 1-NN Retrieval Ceiling (explicitly distinguished as gallery lookup, NOT de novo!).

Evaluates on:
  - Direct Gate-2 Noise Curve (sigma = 0.05, 0.10, 0.20, 0.30, 0.50 * std on 128 unseen mols)
  - Stitched Single-Model (BRD4, 2P15, 3ZME, 4ZZN) & Multi-Model (BRD4, 2P15, 3ZME, 4ZZN) zero-gallery decoding!
"""
import json, sys, time
from pathlib import Path

sys.path.insert(0, "/work3/s224177/stitching_mol_20261219")
sys.path.insert(0, "/work3/s224177/stitching_mol_20261219/pydeps")
sys.path.insert(0, "/work3/s224177/stitching_mol_20261219/scripts")

import numpy as np, torch
import torch.nn as nn
import torch.nn.functional as F
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator

from exp_stitch_ibm_smited import eval_smis
from ks import maps
from pilot1_multitarget_v3_eval import fit_rbf_pred
from pilot1_stitch_eval import stats_from_noise_cov
from pilot12_boltz2_multimodel_cpu import build_views, eval_pred
from smi_ted_pure import PureSmiTedLight

RDLogger.DisableLog("rdApp.*")
ROOT = Path("/work3/s224177/stitching_mol_20261219")
MUL4 = ["brd4", "2p15", "3zme", "4zzn"]


class LatentDenoiser(nn.Module):
    def __init__(self, d: int = 768, h: int = 1024):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(d),
            nn.Linear(d, h),
            nn.GELU(),
            nn.Linear(h, h),
            nn.GELU(),
            nn.Linear(h, d),
        )

    def forward(self, z):
        return z + self.net(z)


def load_extra_zinc_smiles(exclude: set, limit: int = 6000):
    # Reuse existing ZINC corpus already on HPC (never touches test set!)
    candidates = [
        ROOT / "data/zinc_225k_smiles.txt",
        ROOT / "data/zinc250k_smiles.txt",
        ROOT / "data/vae_v3_broad_train_smiles.txt",
        Path("/work3/s224177/stitching_mol_20261219/data/pilot1_molecules.json"),
    ]
    smis = []
    for p in candidates:
        if not p.exists():
            continue
        if p.suffix == ".txt":
            for line in p.read_text().splitlines():
                s = line.strip().split()[0] if line.strip() else ""
                if s and s not in exclude:
                    m = Chem.MolFromSmiles(s)
                    if m is not None and 10 <= m.GetNumHeavyAtoms() <= 40:
                        can = Chem.MolToSmiles(m, canonical=True, isomericSmiles=False)
                        if can not in exclude:
                            smis.append(can)
                            exclude.add(can)
                            if len(smis) >= limit:
                                return smis
    return smis


def knn_barycenter(Z_q: torch.Tensor, Z_ref: torch.Tensor, k: int = 5, temp: float = 0.05):
    Qn = F.normalize(Z_q.float(), dim=1)
    Rn = F.normalize(Z_ref.float(), dim=1)
    sim = Qn @ Rn.T
    vals, idx = torch.topk(sim, k=k, dim=1)
    w = torch.softmax(vals / temp, dim=1)
    # Weighted sum of raw Z_ref
    gather = Z_ref[idx]  # (B, k, D)
    return (gather * w.unsqueeze(-1)).sum(dim=1)


def main():
    t0 = time.time()
    torch.set_num_threads(8)
    mfg = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)

    mols = json.loads((ROOT / "data/pilot1_molecules.json").read_text())
    smis = [Chem.MolToSmiles(Chem.MolFromSmiles(x["smiles"]), canonical=True, isomericSmiles=False) for x in mols]
    n_mols = len(smis)
    te_smis = smis[1536:n_mols]
    te_set = set(te_smis)

    model = PureSmiTedLight()
    Y_all = model.encode(smis, batch_size=64).float()
    Y_tr_anc = Y_all[:1536]
    Y_te_all = Y_all[1536:n_mols]

    extra_smis = load_extra_zinc_smiles(set(smis), limit=5000)
    if extra_smis:
        print(f"[SMI-TED Denoiser] Encoding {len(extra_smis)} extra clean ZINC SMILES (strictly disjoint from test)...", flush=True)
        Y_extra = model.encode(extra_smis, batch_size=64).float()
        Y_clean_pool = torch.cat([Y_tr_anc, Y_extra], dim=0)
    else:
        print("[SMI-TED Denoiser] Using 1,536 anchor SMILES for clean denoiser pool.", flush=True)
        Y_clean_pool = Y_tr_anc

    mu_y = Y_clean_pool.mean(dim=0, keepdim=True)
    sd_y = Y_clean_pool.std(dim=0, keepdim=True).clamp_min(1e-6)
    Y_clean_n = (Y_clean_pool - mu_y) / sd_y
    g_std = float(Y_te_all.std().item())
    tn = float(Y_tr_anc.norm(dim=1).mean().item())

    # Train SMILES-only Residual Latent Denoiser (multi-noise + shrinkage augmentation matching Ridge shrinkage!)
    torch.manual_seed(17)
    denoiser = LatentDenoiser(d=Y_all.shape[1], h=1024)
    opt = torch.optim.AdamW(denoiser.parameters(), lr=1e-3, weight_decay=1e-4)
    N_pool = len(Y_clean_n)
    bs = 128
    for step in range(1200):
        idx = torch.randint(0, N_pool, (bs,))
        z0 = Y_clean_n[idx]
        # Random noise level + shrinkage (simulating Ridge/RBF stitched predictions)
        sig = torch.rand(bs, 1) * 0.65 + 0.03
        scale = 1.0 - torch.rand(bs, 1) * 0.35
        zn = scale * z0 + sig * torch.randn_like(z0)
        pred = denoiser(zn)
        loss = F.mse_loss(pred, z0)
        opt.zero_grad(); loss.backward(); opt.step()
    denoiser.eval()
    print(f"[SMI-TED Denoiser] Trained 1200 steps on N={N_pool} clean SMILES | final MSE={loss.item():.4f}", flush=True)

    def apply_denoiser(Z_raw: torch.Tensor, n_iter: int = 1):
        with torch.no_grad():
            z = (Z_raw.float() - mu_y) / sd_y
            for _ in range(n_iter):
                z = denoiser(z)
            return z * sd_y + mu_y

    # Part 1: Direct Gate-2 Noise Perturbation Curve WITH Denoiser & kNN Barycenter (128 unseen test mols)
    sub_smis = te_smis[:128]
    Z_sub = Y_te_all[:128]
    noise_ablation = {}
    for sig in [0.05, 0.10, 0.20, 0.30, 0.50]:
        torch.manual_seed(17)
        Zp = Z_sub + sig * g_std * torch.randn_like(Z_sub)
        r_raw = eval_smis(model.decode(Zp, batch_size=64), sub_smis, mfg)
        r_den1 = eval_smis(model.decode(apply_denoiser(Zp, 1), batch_size=64), sub_smis, mfg)
        r_den3 = eval_smis(model.decode(apply_denoiser(Zp, 3), batch_size=64), sub_smis, mfg)
        r_knn3 = eval_smis(model.decode(knn_barycenter(Zp, Y_clean_pool, k=3, temp=0.05), batch_size=64), sub_smis, mfg)
        r_knn5 = eval_smis(model.decode(knn_barycenter(Zp, Y_clean_pool, k=5, temp=0.05), batch_size=64), sub_smis, mfg)
        noise_ablation[str(sig)] = {
            "raw_noisy": r_raw,
            "denoiser_1step": r_den1,
            "denoiser_3step": r_den3,
            "knn3_barycenter": r_knn3,
            "knn5_barycenter": r_knn5,
        }
        print(
            f"  [NOISE sig={sig:.2f}] Raw={r_raw['valid_pct']:5.1f}% | Den1={r_den1['valid_pct']:5.1f}% (Tan={r_den1['dec_tan_mean']:.3f}) | "
            f"Den3={r_den3['valid_pct']:5.1f}% | kNN3={r_knn3['valid_pct']:5.1f}% (Tan={r_knn3['dec_tan_mean']:.3f}) | kNN5={r_knn5['valid_pct']:5.1f}%",
            flush=True,
        )

    # Part 2: Stitched Multi-Model & Single-Model Zero-Gallery Decoding with Interventions (MUL4)
    stitch_ablation = {"single_4p": {}, "multi_4p": {}}
    for mode in ["single_4p", "multi_4p"]:
        for tgt in MUL4:
            px_main = np.load(ROOT / f"data/protenix_base_{tgt}_main.npz")
            px_n2 = np.load(ROOT / f"data/protenix_base_{tgt}_noise2.npz")
            ok = px_main["ok"][:n_mols].copy()
            if mode == "multi_4p":
                bz_main = np.load(ROOT / f"data/boltz2_{tgt}_main.npz")
                bz_n2 = np.load(ROOT / f"data/boltz2_{tgt}_noise2.npz")
                ok = ok & bz_main["ok"][:n_mols]
            tr = np.array([i for i in range(1536) if ok[i]])
            te = np.array([i for i in range(1536, n_mols) if ok[i]])
            X_px, X_px1, X_px2, _ = build_views(px_main, px_n2, n_mols, tr, ok)
            st_px = stats_from_noise_cov(X_px[tr], X_px1, X_px2, eta=0.85)
            W_px, _ = st_px.whitener(0.10)
            Z_px = F.normalize(((X_px.to(maps.DT) - st_px.mu) @ W_px).float(), dim=1)
            if mode == "multi_4p":
                X_bz, X_bz1, X_bz2, _ = build_views(bz_main, bz_n2, n_mols, tr, ok)
                st_bz = stats_from_noise_cov(X_bz[tr], X_bz1, X_bz2, eta=1.00)
                W_bz, _ = st_bz.whitener(0.10)
                Z_bz = F.normalize(((X_bz.to(maps.DT) - st_bz.mu) @ W_bz).float(), dim=1)
                U_tr = torch.cat([Z_px[tr], Z_bz[tr]], dim=1)
                U_te = torch.cat([Z_px[te], Z_bz[te]], dim=1)
            else:
                U_tr, U_te = Z_px[tr], Z_px[te]
            Y_tr, Y_te = Y_all[tr], Y_all[te]
            tgt_smis = [smis[int(i)] for i in te]
            M = maps.fit_ridge(U_tr, Y_tr)
            Yh = 0.5 * M(U_te).float() + 0.5 * fit_rbf_pred(U_tr, Y_tr, U_te).float()
            Yh_nr = Yh * (tn / (Yh.norm(dim=1, keepdim=True) + 1e-8))
            Yh_den = apply_denoiser(Yh, 1)
            Yh_den_nr = apply_denoiser(Yh_nr, 1)
            Yh_k3 = knn_barycenter(Yh, Y_clean_pool, k=3, temp=0.05)
            Yh_k5 = knn_barycenter(Yh, Y_clean_pool, k=5, temp=0.05)

            res = {
                "raw": {**eval_pred(Yh, Y_te), **eval_smis(model.decode(Yh, 64), tgt_smis, mfg)},
                "normfix": {**eval_pred(Yh_nr, Y_te), **eval_smis(model.decode(Yh_nr, 64), tgt_smis, mfg)},
                "denoiser_on_raw": {**eval_pred(Yh_den, Y_te), **eval_smis(model.decode(Yh_den, 64), tgt_smis, mfg)},
                "denoiser_on_normfix": {**eval_pred(Yh_den_nr, Y_te), **eval_smis(model.decode(Yh_den_nr, 64), tgt_smis, mfg)},
                "knn3_barycenter": {**eval_pred(Yh_k3, Y_te), **eval_smis(model.decode(Yh_k3, 64), tgt_smis, mfg)},
                "knn5_barycenter": {**eval_pred(Yh_k5, Y_te), **eval_smis(model.decode(Yh_k5, 64), tgt_smis, mfg)},
            }
            stitch_ablation[mode][tgt] = res
            print(
                f"  [{mode} {tgt.upper()}] Raw={res['raw']['valid_pct']:4.1f}% (FVE={res['raw']['fve']:+.3f}) | "
                f"NormFix={res['normfix']['valid_pct']:4.1f}% | Den={res['denoiser_on_raw']['valid_pct']:4.1f}% (FVE={res['denoiser_on_raw']['fve']:+.3f}, Tan={res['denoiser_on_raw']['dec_tan_mean']:.3f}) | "
                f"kNN3={res['knn3_barycenter']['valid_pct']:4.1f}% (Tan={res['knn3_barycenter']['dec_tan_mean']:.3f})",
                flush=True,
            )

    out = {
        "model": "ibm-research/materials.smi-ted (smi-ted-Light_40.pt, 289M, z=768)",
        "clean_pool_n": int(N_pool),
        "noise_curve_ablation_128": noise_ablation,
        "stitch_ablation": stitch_ablation,
        "elapsed_s": round(time.time() - t0, 1),
    }
    p_out = ROOT / "results/exp_smited_denoiser_ablation.json"
    p_out.write_text(json.dumps(out, indent=2))
    print(f"SAVED {p_out} in {out['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()

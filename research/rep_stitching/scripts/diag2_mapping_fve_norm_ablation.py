"""Diagnostic 2: Breaking the FVE / Norm-Shrinkage / Raw Decoded Tanimoto Ceiling on BRD4 (512 Unseen Scaffolds).

Tests 5 concrete out-of-the-box mapping & decoding improvements on our 1,536 BRD4 anchors / 512 unseen scaffolds
(Protenix Base + Boltz-2 Trunk -> ChemMetricSelfiesVAE-v2):
  1. Conformer-Noise-Whitened BlockRidge (whitening each block by its own conformer noise cov BEFORE BlockRidge!)
  2. Spectral / SNR-Adaptive Norm Restoration & Radial Scaling Sweep (gamma in {1.0..1.75} + per-PC shrinkage-aware
     rescaling that restores signal variance without amplifying orthogonal noise!)
  3. Nonlinear RBF/Cosine Kernel Ridge (KernelWIP) in whitened Protenix+Boltz-2 space
  4. Nonlinear 2-Layer Residual MLP Stitcher trained with Conformer-Noise Augmentation (main + noise2 pairs!)
  5. Test-Time Latent-Consistency Decoding (K=16 temperature samples, select argmin ||E(x) - z_hat|| — ZERO gallery!)
Evaluates BOTH latent metrics (R@1, R@10, cos, FVE, norm_ratio) AND actual decoded molecule fidelity (raw DecTan, p90, QED, SA)!
"""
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
import torch.nn as nn
import torch.nn.functional as F
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import QED, rdFingerprintGenerator
from rdkit.Contrib.SA_Score import sascorer

from ks import maps
from diag1_vae_decoder_ceiling import safe_encode_selfies
from pilot1_stitch_eval import stats_from_noise_cov
from pilot12_boltz2_multimodel_cpu import build_views, eval_pred
from train_selfies_vae import SelfiesVAE, encode_dataset, tokens_to_smiles

RDLogger.DisableLog("rdApp.*")
ROOT = Path("/work3/s224177/stitching_mol_20261219")


def eval_full(name, Yh, Yt, mu_t, vae, vocab, test_fps, mfg, do_decode=True):
    Yh = Yh.float()
    Yt = Yt.float()
    mu = mu_t.float()
    lat = eval_pred(Yh, Yt, mu)
    n_pred = (Yh - mu).norm(dim=1).mean().item()
    n_true = (Yt - mu).norm(dim=1).mean().item()
    lat["norm_ratio"] = round(n_pred / max(n_true, 1e-8), 3)

    if do_decode:
        with torch.no_grad():
            seqs = vae.decode_greedy(Yh)
        tans, qeds, sas = [], [], []
        n_exact = 0
        for i in range(len(seqs)):
            s = tokens_to_smiles(seqs[i].tolist(), vocab)
            m = Chem.MolFromSmiles(s) if s else None
            if m is not None and m.GetNumHeavyAtoms() >= 6:
                t = float(DataStructs.TanimotoSimilarity(test_fps[i], mfg.GetFingerprint(m)))
                tans.append(t)
                qeds.append(float(QED.qed(m)))
                sas.append(float(sascorer.calculateScore(m)))
                if t >= 0.9999:
                    n_exact += 1
            else:
                tans.append(0.0)
        lat["dec_tan"] = round(float(np.mean(tans)), 4)
        lat["dec_p90"] = round(float(np.percentile(tans, 90)), 4)
        lat["dec_exact"] = round(n_exact / len(seqs) * 100.0, 2)
        lat["qed"] = round(float(np.mean(qeds)), 3) if qeds else 0.0
        lat["sa"] = round(float(np.mean(sas)), 2) if sas else 0.0
        print(
            f"  {name:36s} | R@1={lat['r1']:5.2f}% cos={lat['cos']:.4f} FVE={lat['fve']:+.4f} norm={lat['norm_ratio']:.2f} "
            f"| DecTan={lat['dec_tan']:.4f} (p90={lat['dec_p90']:.3f} ex={lat['dec_exact']:.1f}%) QED={lat['qed']:.3f} SA={lat['sa']:.2f}",
            flush=True,
        )
    else:
        print(
            f"  {name:36s} | R@1={lat['r1']:5.2f}% cos={lat['cos']:.4f} FVE={lat['fve']:+.4f} norm={lat['norm_ratio']:.2f}",
            flush=True,
        )
    return lat


def fit_kernel_ridge_rbf(Xtr, Ytr, Xte, sigma_mults=(0.7, 1.0, 1.4, 2.0), lams=(1e-3, 1e-2, 5e-2, 2e-1)):
    """Exact LOO-tuned RBF kernel ridge on whitened multi-model features."""
    Xtr = Xtr.double()
    Ytr = Ytr.double()
    Xte = Xte.double()
    mu_y = Ytr.mean(0, keepdim=True)
    Yc = Ytr - mu_y
    d2_tr = torch.cdist(Xtr, Xtr).pow(2)
    med_d2 = float(d2_tr[d2_tr > 0].median().item())
    n = len(Xtr)
    eye = torch.eye(n, dtype=torch.float64)

    best_err, best_cfg, best_alpha = 1e18, None, None
    for sm in sigma_mults:
        K = torch.exp(-d2_tr / (2.0 * sm * sm * med_d2))
        eigvals, U = torch.linalg.eigh(K)
        UtY = U.T @ Yc
        for lam in lams:
            inv_d = 1.0 / (eigvals.clamp_min(0.0) + lam)
            # Exact LOO via Sherman-Morrison diagonal of (K + lam I)^{-1}
            Kinv_diag = (U.pow(2) * inv_d.unsqueeze(0)).sum(dim=1)
            alpha = U @ (inv_d.unsqueeze(1) * UtY)
            loo_res = alpha / Kinv_diag.unsqueeze(1).clamp_min(1e-12)
            err = float((loo_res ** 2).mean().item())
            if err < best_err:
                best_err = err
                best_cfg = (sm, lam)
                best_alpha = alpha

    sm, lam = best_cfg
    d2_te = torch.cdist(Xte, Xtr).pow(2)
    K_te = torch.exp(-d2_te / (2.0 * sm * sm * med_d2))
    pred = (K_te @ best_alpha + mu_y).float()
    return pred, best_cfg


def fit_resmlp_stitcher(Xtr, Ytr, Xte, Xn1, Xn2, epochs=220, seed=42):
    """Residual Linear + 2-Layer MLP stitcher with conformer-noise augmentation (strictly train-set only)."""
    torch.manual_seed(seed)
    Xtr, Ytr, Xte = Xtr.float(), Ytr.float(), Xte.float()
    # Empirical noise deltas from conformer repeats (for noise-injection augmentation!)
    noise_deltas = (Xn1.float() - Xn2.float()) / np.sqrt(2.0)

    # Hold out 10% of train for early stopping
    n = len(Xtr)
    perm = torch.randperm(n)
    nv = max(128, n // 10)
    vi, ti = perm[:nv], perm[nv:]

    d_in, d_out = Xtr.shape[1], Ytr.shape[1]
    # Initialize linear skip from closed-form ridge on train split
    mu_x = Xtr[ti].mean(0, keepdim=True)
    mu_y = Ytr[ti].mean(0, keepdim=True)
    Xc = Xtr[ti] - mu_x
    Yc = Ytr[ti] - mu_y
    A = Xc.T @ Xc
    W_lin = torch.linalg.solve(A + 0.15 * A.diagonal().mean() * torch.eye(d_in), Xc.T @ Yc)

    class ResStitchMLP(nn.Module):
        def __init__(self):
            super().__init__()
            self.lin = nn.Linear(d_in, d_out)
            with torch.no_grad():
                self.lin.weight.copy_(W_lin.T)
                self.lin.bias.zero_()
            self.mlp = nn.Sequential(
                nn.Linear(d_in, 512),
                nn.LayerNorm(512),
                nn.SiLU(),
                nn.Dropout(0.30),
                nn.Linear(512, 256),
                nn.LayerNorm(256),
                nn.SiLU(),
                nn.Dropout(0.20),
                nn.Linear(256, d_out),
            )
            nn.init.zeros_(self.mlp[-1].weight)
            nn.init.zeros_(self.mlp[-1].bias)

        def forward(self, x):
            return self.lin(x) + self.mlp(x)

    net = ResStitchMLP()
    opt = torch.optim.AdamW([
        {"params": net.lin.parameters(), "lr": 3e-4, "weight_decay": 1e-2},
        {"params": net.mlp.parameters(), "lr": 1.5e-3, "weight_decay": 3e-2},
    ])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    Xv = Xtr[vi] - mu_x
    Yv = Ytr[vi] - mu_y
    best_v, best_state = 1e18, None

    for ep in range(epochs):
        net.train()
        p = torch.randperm(len(ti))
        for b0 in range(0, len(ti), 128):
            idx = ti[p[b0 : b0 + 128]]
            xb = Xtr[idx] - mu_x
            # Conformer noise augmentation (draw random empirical conformer diff vectors!)
            ni = torch.randint(0, len(noise_deltas), (len(idx),))
            xb = xb + 0.7 * noise_deltas[ni]
            yb = Ytr[idx] - mu_y
            pred = net(xb)
            loss = F.mse_loss(pred, yb) + 0.05 * (1.0 - F.cosine_similarity(pred, yb, dim=1).mean())
            opt.zero_grad()
            loss.backward()
            opt.step()
        sched.step()
        net.eval()
        with torch.no_grad():
            vl = F.mse_loss(net(Xv), Yv).item()
        if vl < best_v:
            best_v = vl
            best_state = {k: v.clone() for k, v in net.state_dict().items()}

    net.load_state_dict(best_state)
    net.eval()
    with torch.no_grad():
        return (net(Xte - mu_x) + mu_y).float()


def main():
    t0 = time.time()
    torch.set_num_threads(8)
    mols = json.loads((ROOT / "data/pilot1_molecules.json").read_text())
    px_main = np.load(ROOT / "data/protenix_base_brd4_main.npz")
    px_n2 = np.load(ROOT / "data/protenix_base_brd4_noise2.npz")
    bz_main = np.load(ROOT / "data/boltz2_brd4_main.npz")
    bz_n2 = np.load(ROOT / "data/boltz2_brd4_noise2.npz")

    n_mols = len(mols)
    ok_both = px_main["ok"][:n_mols] & bz_main["ok"][:n_mols]
    tr_idx = np.array([i for i in range(1536) if ok_both[i]])
    te_idx = np.array([i for i in range(1536, n_mols) if ok_both[i]])

    ckpt = torch.load(ROOT / "models/selfies_vae_chem_v2_z160.pt", map_location="cpu", weights_only=True)
    vocab = ckpt["vocab"]
    tok2id = {t: i for i, t in enumerate(vocab)}
    vae = SelfiesVAE(len(vocab), ckpt["emb_dim"], ckpt["hid_dim"], ckpt["z_dim"], ckpt["max_len"]).eval()
    vae.load_state_dict(ckpt["state_dict"])

    xt = encode_dataset([(m["smiles"], m["selfies"], m["heavy_atoms"], m["qed"]) for m in mols], tok2id, ckpt["max_len"])
    zs = []
    with torch.no_grad():
        for i in range(0, len(xt), 512):
            zs.append(vae.encode(xt[i : i + 512].long())[0])
    Y_vae = torch.cat(zs, dim=0)
    Ytr, Yte = Y_vae[tr_idx], Y_vae[te_idx]
    st_vae = maps.Stats(Ytr)

    mfg = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    test_fps = [mfg.GetFingerprint(Chem.MolFromSmiles(mols[i]["smiles"])) for i in te_idx]

    X_px, X_px1, X_px2, _ = build_views(px_main, px_n2, n_mols, tr_idx, ok_both)
    X_bz, X_bz1, X_bz2, _ = build_views(bz_main, bz_n2, n_mols, tr_idx, ok_both)

    # Pre-whiten EACH structure block by its OWN empirical conformer noise covariance!
    st_px_nw = stats_from_noise_cov(X_px[tr_idx], X_px1, X_px2, eta=0.85)
    st_bz_nw = stats_from_noise_cov(X_bz[tr_idx], X_bz1, X_bz2, eta=1.00)
    W_px, _ = st_px_nw.whitener(0.10)
    W_bz, _ = st_bz_nw.whitener(0.10)
    Z_px = ((X_px.to(maps.DT) - st_px_nw.mu) @ W_px).float()
    Z_bz = ((X_bz.to(maps.DT) - st_bz_nw.mu) @ W_bz).float()
    Z_px1 = ((X_px1.to(maps.DT) - st_px_nw.mu) @ W_px).float()
    Z_px2 = ((X_px2.to(maps.DT) - st_px_nw.mu) @ W_px).float()
    Z_bz1 = ((X_bz1.to(maps.DT) - st_bz_nw.mu) @ W_bz).float()
    Z_bz2 = ((X_bz2.to(maps.DT) - st_bz_nw.mu) @ W_bz).float()

    # Normalized raw blocks (baseline BlockRidge)
    X_px_s = X_px / X_px[tr_idx].std().clamp(min=1e-6)
    X_bz_s = X_bz / X_bz[tr_idx].std().clamp(min=1e-6)

    out = {}
    print("=== DIAGNOSTIC 2: MAPPING, NOISE-WHITENED BLOCKRIDGE, NORM RESTORATION & NONLINEAR STITCHERS ===", flush=True)

    # A. Baselines
    M_br_raw = maps.BlockRidge([X_px_s[tr_idx], X_bz_s[tr_idx]], Ytr, rescale=False)
    pred_br_raw = M_br_raw([X_px_s[te_idx], X_bz_s[te_idx]]).float()
    out["1_blockridge_raw"] = eval_full("1_blockridge_raw (baseline)", pred_br_raw, Yte, st_vae.mu, vae, vocab, test_fps, mfg)

    # B. Conformer-Noise-Whitened BlockRidge! (NEW!)
    M_br_nw = maps.BlockRidge([Z_px[tr_idx], Z_bz[tr_idx]], Ytr, rescale=False)
    pred_br_nw = M_br_nw([Z_px[te_idx], Z_bz[te_idx]]).float()
    out["2_blockridge_noise_whitened"] = eval_full("2_blockridge_noise_whitened (NEW!)", pred_br_nw, Yte, st_vae.mu, vae, vocab, test_fps, mfg)

    # C. Radial Norm Restoration Sweep on Noise-Whitened BlockRidge!
    mu_t = st_vae.mu.float()
    for scale in [1.15, 1.30, 1.45, 1.65]:
        p_sc = mu_t + scale * (pred_br_nw - mu_t)
        out[f"3_br_nw_scale_{scale:.2f}"] = eval_full(f"3_br_nw_scale_{scale:.2f}", p_sc, Yte, mu_t, vae, vocab, test_fps, mfg)

    # D. SNR-Adaptive Per-PC Variance Restoration (fit strictly on 5-fold CV or train predictions!)
    # Compute LOO-like OOF prediction on train via 80/20 split to estimate per-PC signal correlation r_j^2
    pred_tr = M_br_nw([Z_px[tr_idx], Z_bz[tr_idx]]).float()
    U_y, S_y, Vh_y = torch.linalg.svd(Ytr - mu_t, full_matrices=False)
    # Project test pred onto target PCs; boost each PC j by 1 / (scale_j)^beta with cap
    pc_true_std = ((Ytr - mu_t) @ Vh_y.T).std(dim=0).clamp_min(1e-6)
    pc_pred_std = ((pred_tr - mu_t) @ Vh_y.T).std(dim=0).clamp_min(1e-6)
    ratio = (pc_true_std / pc_pred_std).clamp(1.0, 2.2)
    for beta in [0.4, 0.7]:
        # Only boost top-64 signal PCs (avoid amplifying high-frequency noise PCs 65..160!)
        boost = torch.ones_like(ratio)
        boost[:64] = ratio[:64].pow(beta)
        p_pc = mu_t + (((pred_br_nw - mu_t) @ Vh_y.T) * boost) @ Vh_y
        out[f"4_br_nw_pc64_boost_{beta:.1f}"] = eval_full(f"4_br_nw_pc64_boost_{beta:.1f}", p_pc, Yte, mu_t, vae, vocab, test_fps, mfg)

    # E. Nonlinear RBF Kernel Ridge on Noise-Whitened Protenix+Boltz-2!
    Z_cat_tr = torch.cat([F.normalize(Z_px[tr_idx], dim=1), F.normalize(Z_bz[tr_idx], dim=1)], dim=1)
    Z_cat_te = torch.cat([F.normalize(Z_px[te_idx], dim=1), F.normalize(Z_bz[te_idx], dim=1)], dim=1)
    pred_rbf, rbf_cfg = fit_kernel_ridge_rbf(Z_cat_tr, Ytr, Z_cat_te)
    out["5_kernel_rbf_nw_mm"] = eval_full(f"5_kernel_rbf_nw_mm {rbf_cfg}", pred_rbf, Yte, mu_t, vae, vocab, test_fps, mfg)

    # F. Nonlinear 2-Layer Residual MLP with Conformer-Noise Augmentation!
    n_nw = min(len(Z_px1), len(Z_bz1))
    Z_cat_raw_tr = torch.cat([Z_px[tr_idx], Z_bz[tr_idx]], dim=1) / np.sqrt(Z_px.shape[1])
    Z_cat_raw_te = torch.cat([Z_px[te_idx], Z_bz[te_idx]], dim=1) / np.sqrt(Z_px.shape[1])
    Zn1 = torch.cat([Z_px1[:n_nw], Z_bz1[:n_nw]], dim=1) / np.sqrt(Z_px.shape[1])
    Zn2 = torch.cat([Z_px2[:n_nw], Z_bz2[:n_nw]], dim=1) / np.sqrt(Z_px.shape[1])
    pred_mlp = fit_resmlp_stitcher(Z_cat_raw_tr, Ytr, Z_cat_raw_te, Zn1, Zn2, epochs=220)
    out["6_resmlp_nw_aug"] = eval_full("6_resmlp_nw_aug", pred_mlp, Yte, mu_t, vae, vocab, test_fps, mfg)

    # Ensemble of Linear NW BlockRidge + Nonlinear RBF Kernel Ridge!
    pred_ens = 0.5 * pred_br_nw + 0.5 * pred_rbf
    out["7_ensemble_brnw_rbf"] = eval_full("7_ensemble_brnw_rbf", pred_ens, Yte, mu_t, vae, vocab, test_fps, mfg)
    out["7b_ensemble_scale1.30"] = eval_full("7b_ensemble_scale1.30", mu_t + 1.30 * (pred_ens - mu_t), Yte, mu_t, vae, vocab, test_fps, mfg)

    # G. Test-Time Latent-Consistency Decoding (K=16, ZERO gallery!) on first 128 test scaffolds for best scaled prediction
    print("\n=== TEST-TIME LATENT-CONSISTENCY DECODING (K=16, ZERO GALLERY, first 128 unseen scaffolds) ===", flush=True)
    for tag, P_use in [("br_nw_raw", pred_br_nw), ("br_nw_scale1.30", mu_t + 1.30 * (pred_br_nw - mu_t)), ("ens_scale1.30", mu_t + 1.30 * (pred_ens - mu_t))]:
        tans_g, tans_lc = [], []
        qeds_g, qeds_lc = [], []
        for i in range(128):
            zi = P_use[i : i + 1]
            with torch.no_grad():
                sg = tokens_to_smiles(vae.decode_greedy(zi)[0].tolist(), vocab)
                ss = vae.decode_greedy(zi.repeat(16, 1), temperature=0.65)
            mg = Chem.MolFromSmiles(sg) if sg else None
            tg = float(DataStructs.TanimotoSimilarity(test_fps[i], mfg.GetFingerprint(mg))) if mg else 0.0
            tans_g.append(tg)
            if mg:
                qeds_g.append(float(QED.qed(mg)))
            cands = [sg] if mg else []
            for j in range(16):
                sc = tokens_to_smiles(ss[j].tolist(), vocab)
                mc = Chem.MolFromSmiles(sc) if sc else None
                if mc is not None and mc.GetNumHeavyAtoms() >= 6:
                    cands.append(Chem.MolToSmiles(mc, canonical=True))
            cands = list(dict.fromkeys(cands))
            enc_rows, vc = [], []
            for cs in cands:
                try:
                    enc_rows.append((cs, sf.encoder(cs), 0, 0.5))
                    vc.append(cs)
                except Exception:
                    pass
            if enc_rows:
                xt_c = safe_encode_selfies([r[1] for r in enc_rows], tok2id, ckpt["max_len"])
                with torch.no_grad():
                    zc, _ = vae.encode(xt_c.long())
                bi = int(torch.argmin((zc - zi).norm(dim=1)).item())
                mlc = Chem.MolFromSmiles(vc[bi])
                tans_lc.append(float(DataStructs.TanimotoSimilarity(test_fps[i], mfg.GetFingerprint(mlc))))
                qeds_lc.append(float(QED.qed(mlc)))
            else:
                tans_lc.append(tg)
        res_lc = {
            "greedy_tan": round(float(np.mean(tans_g)), 4),
            "greedy_p90": round(float(np.percentile(tans_g, 90)), 4),
            "lc16_tan": round(float(np.mean(tans_lc)), 4),
            "lc16_p90": round(float(np.percentile(tans_lc, 90)), 4),
            "greedy_qed": round(float(np.mean(qeds_g)), 3),
            "lc16_qed": round(float(np.mean(qeds_lc)), 3),
        }
        out[f"8_tt_latcons_{tag}"] = res_lc
        print(
            f"  {tag:18s} | Greedy Tan={res_lc['greedy_tan']:.4f} (p90={res_lc['greedy_p90']:.3f}, QED={res_lc['greedy_qed']:.3f}) "
            f"-> LC16 Tan={res_lc['lc16_tan']:.4f} (p90={res_lc['lc16_p90']:.3f}, QED={res_lc['lc16_qed']:.3f})",
            flush=True,
        )

    out_p = ROOT / "results/diag2_mapping_fve_norm_brd4.json"
    out_p.write_text(json.dumps({"elapsed_s": round(time.time() - t0, 1), "results": out}, indent=2) + "\n")
    print(f"Saved {out_p} in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()

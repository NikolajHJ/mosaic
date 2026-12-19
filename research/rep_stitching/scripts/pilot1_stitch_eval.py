"""Pilot 1: Comprehensive cross-space stitching benchmark (Protenix Base -> SELFIES VAE / CausalVAE / Morgan).

Tests every stitching lever from irp_keyswap + Oscar's requested tweaks:
- Unwhitened baselines (ridge, procrustes)
- Source-Gram WIP (wsrc), Target-Gram WIP (wip)
- Both-side Combined Whitening (spectral p=0.5, CCA)
- Conformer Noise Whitening (~nw using Sigma_noise from 2nd conformers)
- Combined Total + Noise Whitening (blended covariance AND stacked multi-view BlockRidge)
- Noise-augmented robust fitting (Gaussian jitter in whitened space)
- NormMatched, LocalWIP (k=64), LocalCorrected (lirp residual), KernelWIP
- Anchor selection: generic random vs pocket-specific high-scoring anchors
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
from train_selfies_vae import SelfiesVAE, encode_dataset, tokens_to_smiles

RDLogger.DisableLog("rdApp.*")

ROOT = Path("/work3/s224177/stitching_mol_20261219")


def stats_from_noise_cov(X_all: torch.Tensor, X1: torch.Tensor, X2: torch.Tensor, eta: float = 1.0):
    """Build Stats whose covariance blends (1-eta)*Sigma_total + eta*Sigma_noise (conformer repeat diff)."""
    X_all = X_all.to(maps.DT)
    mu = X_all.mean(0)
    Xc = X_all - mu
    cov_tot = (Xc.T @ Xc) / max(len(Xc) - 1, 1)
    diff = (X1.to(maps.DT) - X2.to(maps.DT))
    cov_noise = (diff.T @ diff) / max(2 * len(diff), 1)
    # Match trace scales before blending so eta is a clean dimensionless mix ratio
    tr_tot = cov_tot.trace().clamp_min(1e-12)
    tr_noise = cov_noise.trace().clamp_min(1e-12)
    cov_blend = (1.0 - eta) * cov_tot + eta * cov_noise * (tr_tot / tr_noise)
    return maps.Stats.from_cov(mu, cov_blend, len(X_all))


def pca_project(X_fit: torch.Tensor, X_apply: torch.Tensor, k: int = 256):
    mu = X_fit.mean(0, keepdim=True)
    Xc = (X_fit - mu).double()
    U, S, Vh = torch.linalg.svd(Xc, full_matrices=False)
    V = Vh[: min(k, Vh.shape[0])].T
    return ((X_apply.double() - mu.double()) @ V).float(), mu, V


def fit_noisy_wsrc(X, Y, st_s, st_t, gamma=0.2, alpha=0.1, sigma_noise=0.15, n_aug=4):
    """Augment anchors with calibrated Gaussian jitter in whitened source space (robustness for hallucinated queries)."""
    Ws, _ = st_s.whitener(gamma)
    As = (X.to(maps.DT) - st_s.mu) @ Ws
    Yc = Y.to(maps.DT) - st_t.mu
    # Analytical equivalent of infinite isotropic Gaussian noise of variance sigma^2 in whitened space:
    # adds n * sigma^2 * I to As^T As! We verify empirically with explicit draws too.
    g = torch.Generator(device=X.device).manual_seed(2026)
    As_aug = [As]
    Y_aug = [Yc]
    for _ in range(n_aug):
        As_aug.append(As + sigma_noise * torch.randn(As.shape, generator=g, device=As.device, dtype=As.dtype))
        Y_aug.append(Yc)
    Aa = torch.cat(As_aug, dim=0)
    Ya = torch.cat(Y_aug, dim=0)
    a = alpha * (Aa ** 2).sum() / Aa.shape[0]
    Lw = torch.linalg.solve(Aa.T @ Aa + a * torch.eye(Aa.shape[1], dtype=maps.DT, device=Aa.device), Aa.T @ Ya)
    return maps.Affine(st_s.mu, Ws @ Lw, st_t.mu, {"gamma": gamma, "alpha": alpha, "sigma_noise": sigma_noise})


def eval_latent_map(pred_y: torch.Tensor, true_y: torch.Tensor, mu_t: torch.Tensor):
    py = pred_y.double()
    ty = true_y.double()
    mt = mu_t.double()
    py_c = py - mt
    ty_c = ty - mt
    fve = float(1.0 - (py - ty).pow(2).sum() / ty_c.pow(2).sum().clamp_min(1e-12))
    cos = float(F.cosine_similarity(py_c, ty_c, dim=1).mean())
    sim = F.normalize(py_c, dim=1) @ F.normalize(ty_c, dim=1).T
    ranks = (sim > sim.diag()[:, None]).sum(dim=1) + 1
    r1 = float((ranks == 1).float().mean())
    r5 = float((ranks <= 5).float().mean())
    r10 = float((ranks <= 10).float().mean())
    norm_ratio = float(py_c.norm(dim=1).mean() / ty_c.norm(dim=1).mean().clamp_min(1e-12))
    return {
        "fve": round(fve, 4),
        "cos": round(cos, 4),
        "r1": round(r1, 4),
        "r5": round(r5, 4),
        "r10": round(r10, 4),
        "norm_ratio": round(norm_ratio, 3),
    }


@torch.no_grad()
def eval_decoded_vae(vae_model, vocab, pred_z, true_smiles, fpgen, true_fps, device):
    z = pred_z.float().to(device)
    seqs = vae_model.decode_greedy(z)
    valid, exact, tans, qeds = 0, 0, [], []
    decoded_smis = []
    for i in range(len(true_smiles)):
        smi = tokens_to_smiles(seqs[i].cpu().tolist(), vocab)
        decoded_smis.append(smi)
        if smi is not None:
            valid += 1
            if smi == true_smiles[i]:
                exact += 1
            m = Chem.MolFromSmiles(smi)
            tans.append(DataStructs.TanimotoSimilarity(fpgen.GetFingerprint(m), true_fps[i]))
            qeds.append(float(QED.qed(m)))
    return {
        "valid_rate": round(valid / len(true_smiles), 4),
        "exact_rate": round(exact / len(true_smiles), 4),
        "mean_tan": round(float(np.mean(tans)) if tans else 0.0, 4),
        "p90_tan": round(float(np.percentile(tans, 90)) if tans else 0.0, 4),
        "mean_qed": round(float(np.mean(qeds)) if qeds else 0.0, 4),
    }, decoded_smis


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", default="brd4")
    ap.add_argument("--source-prefix", default="protenix_base")
    ap.add_argument("--vae-ckpt", default="selfies_vae_z128.pt")
    args = ap.parse_args()
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    mols = json.loads((ROOT / "data" / "pilot1_molecules.json").read_text())
    refs = json.loads((ROOT / "data" / "reference_ligands.json").read_text())
    px_main = np.load(ROOT / "data" / f"{args.source_prefix}_{args.target}_main.npz")
    px_n2 = np.load(ROOT / "data" / f"{args.source_prefix}_{args.target}_noise2.npz")
    vina_path = ROOT / "data" / f"pilot1_vina_{args.target}.json"
    vina_rows = json.loads(vina_path.read_text()) if vina_path.exists() else []
    vina_by_idx = {r["idx"]: r for r in vina_rows}

    n_mols = len(mols)
    ok_mask = px_main["ok"][:n_mols]
    print(f"Loaded {args.source_prefix} features for {args.target}: {int(ok_mask.sum())}/{n_mols} ok (vina rows={len(vina_rows)})", flush=True)

    # Load SelfiesVAE and encode all 2048 pilot molecules
    ckpt = torch.load(ROOT / "models" / args.vae_ckpt, map_location=device, weights_only=True)
    vocab = ckpt["vocab"]
    tok2id = {t: i for i, t in enumerate(vocab)}
    vae = SelfiesVAE(len(vocab), ckpt["emb_dim"], ckpt["hid_dim"], ckpt["z_dim"], ckpt["max_len"]).to(device).eval()
    vae.load_state_dict(ckpt["state_dict"])

    rows_for_enc = [(m["smiles"], m["selfies"], m["heavy_atoms"], m["qed"]) for m in mols]
    x_tok = encode_dataset(rows_for_enc, tok2id, ckpt["max_len"])
    zs = []
    with torch.no_grad():
        for i in range(0, len(x_tok), 256):
            mu, _ = vae.encode(x_tok[i : i + 256].long().to(device))
            zs.append(mu.cpu())
    Y_vae = torch.cat(zs, dim=0).to(device)  # [2048, 128]

    # Compute Morgan-r2 512-d SVD as diagnostic chemical recipient space
    fpgen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    all_smiles = [m["smiles"] for m in mols]
    all_fps = [fpgen.GetFingerprint(Chem.MolFromSmiles(s)) for s in all_smiles]
    raw_morgan = np.log1p(
        np.stack([fpgen.GetCountFingerprintAsNumPy(Chem.MolFromSmiles(s)) for s in all_smiles]).astype(np.float32)
    )
    anchor_idx = np.array([i for i in range(1536) if ok_mask[i]])
    test_idx = np.array([i for i in range(1536, n_mols) if ok_mask[i]])
    M_t = torch.from_numpy(raw_morgan).to(device)
    Y_morgan, _, _ = pca_project(M_t[anchor_idx], M_t, k=256)

    # Build source views from Protenix Base
    def load_view(key, arr=px_main, sl=slice(0, n_mols)):
        return torch.from_numpy(arr[key][sl].astype(np.float32)).to(device)

    s_lig_pool = torch.cat(
        [load_view("s_lig_mean"), load_view("s_lig_max"), load_view("s_lig_std"), load_view("s_lig_cw")], dim=1
    )
    s_pocket_raw = load_view("s_pocket_flat")
    s_pocket_pca, mu_sp, V_sp = pca_project(s_pocket_raw[anchor_idx], s_pocket_raw, k=256)
    z_pl_raw = torch.cat([load_view("z_pocket_lig_mean"), load_view("z_pocket_lig_max")], dim=1)
    z_pl_pca, mu_zpl, V_zpl = pca_project(z_pl_raw[anchor_idx], z_pl_raw, k=256)
    s_inp = torch.cat([load_view("s_inputs_lig_mean"), load_view("s_inputs_lig_max")], dim=1)
    z_ll = torch.cat([load_view("z_lig_self_mean"), load_view("z_lig_self_max")], dim=1)

    # Multi-view combined source representation
    multi_concat = torch.cat([s_lig_pool, s_pocket_pca, z_pl_pca, z_ll], dim=1)

    # Noise-repeat tensors for the first n_noise molecules (valid in both main and noise2)
    n_noise = len(px_n2["ok"])
    nw_mask = ok_mask[:n_noise] & px_n2["ok"]
    nw_idx = np.where(nw_mask)[0]
    s_lig_pool_n2 = torch.cat(
        [
            load_view("s_lig_mean", px_n2, slice(0, n_noise)),
            load_view("s_lig_max", px_n2, slice(0, n_noise)),
            load_view("s_lig_std", px_n2, slice(0, n_noise)),
            load_view("s_lig_cw", px_n2, slice(0, n_noise)),
        ],
        dim=1,
    )
    s_pocket_n2 = ((load_view("s_pocket_flat", px_n2, slice(0, n_noise)).double() - mu_sp.double()) @ V_sp).float()
    z_pl_n2_raw = torch.cat(
        [load_view("z_pocket_lig_mean", px_n2, slice(0, n_noise)), load_view("z_pocket_lig_max", px_n2, slice(0, n_noise))],
        dim=1,
    )
    z_pl_n2 = ((z_pl_n2_raw.double() - mu_zpl.double()) @ V_zpl).float()
    z_ll_n2 = torch.cat(
        [load_view("z_lig_self_mean", px_n2, slice(0, n_noise)), load_view("z_lig_self_max", px_n2, slice(0, n_noise))],
        dim=1,
    )
    multi_n2 = torch.cat([s_lig_pool_n2, s_pocket_n2, z_pl_n2, z_ll_n2], dim=1)

    views = {
        "s_lig_mean": (load_view("s_lig_mean"), load_view("s_lig_mean", px_n2, slice(0, n_noise))),
        "s_lig_pool": (s_lig_pool, s_lig_pool_n2),
        "s_pocket_pca": (s_pocket_pca, s_pocket_n2),
        "z_pocket_lig_pca": (z_pl_pca, z_pl_n2),
        "s_inputs_lig": (s_inp, None),
        "multi_concat": (multi_concat, multi_n2),
    }

    report = {"target": args.target, "n_anchor": len(anchor_idx), "n_test": len(test_idx), "view_sweep": {}, "method_sweep": {}, "anchor_selection": {}}

    st_vae = maps.Stats(Y_vae[anchor_idx])
    st_morg = maps.Stats(Y_morgan[anchor_idx])
    test_smiles = [all_smiles[i] for i in test_idx]
    test_fps = [all_fps[i] for i in test_idx]

    # 1. Source view sweep (using wsrc + NormMatched)
    print("\n=== 1. SOURCE VIEW SWEEP (Protenix Base -> SELFIES VAE & Morgan) ===", flush=True)
    for vname, (Xv, _) in views.items():
        st_s = maps.Stats(Xv[anchor_idx])
        M_vae = maps.NormMatched(
            maps.fit_wip(Xv[anchor_idx], Y_vae[anchor_idx], st_s, st_vae, gamma=0.2, alpha=0.1, gram="source"),
            Y_vae[anchor_idx],
        )
        M_morg = maps.fit_wip(Xv[anchor_idx], Y_morgan[anchor_idx], st_s, st_morg, gamma=0.2, alpha=0.1, gram="source")
        pred_z = M_vae(Xv[test_idx])
        lat_vae = eval_latent_map(pred_z, Y_vae[test_idx], st_vae.mu)
        dec_vae, _ = eval_decoded_vae(vae, vocab, pred_z, test_smiles, fpgen, test_fps, device)
        lat_morg = eval_latent_map(M_morg(Xv[test_idx]), Y_morgan[test_idx], st_morg.mu)
        report["view_sweep"][vname] = {"vae_latent": lat_vae, "vae_decode": dec_vae, "morgan_latent": lat_morg}
        print(
            f"  {vname:18s} | VAE FVE={lat_vae['fve']:.3f} cos={lat_vae['cos']:.3f} R@1={lat_vae['r1']:.3f} R@10={lat_vae['r10']:.3f} "
            f"| Dec Tan={dec_vae['mean_tan']:.3f} (p90={dec_vae['p90_tan']:.3f}) | Morgan R@1={lat_morg['r1']:.3f}",
            flush=True,
        )

    # 2. Method & Whitening / Noise / Local Sweep on multi_concat -> SELFIES VAE
    print("\n=== 2. STITCHING METHOD SWEEP (multi_concat -> SELFIES VAE) ===", flush=True)
    X_all, X_n2 = views["multi_concat"]
    Xa, Ya = X_all[anchor_idx], Y_vae[anchor_idx]
    Xt, Yt = X_all[test_idx], Y_vae[test_idx]
    st_s = maps.Stats(Xa)
    st_nw = stats_from_noise_cov(Xa, X_all[nw_idx], X_n2[nw_idx], eta=1.0)
    st_comb30 = stats_from_noise_cov(Xa, X_all[nw_idx], X_n2[nw_idx], eta=0.3)
    st_comb50 = stats_from_noise_cov(Xa, X_all[nw_idx], X_n2[nw_idx], eta=0.5)

    methods = {
        "procrustes": maps.fit_procrustes(Xa, Ya),
        "ridge_loo": maps.fit_ridge(Xa, Ya),
        "wsrc_g01": maps.fit_wip(Xa, Ya, st_s, st_vae, gamma=0.1, alpha=0.1, gram="source"),
        "wsrc_g02_nm": maps.NormMatched(maps.fit_wip(Xa, Ya, st_s, st_vae, gamma=0.2, alpha=0.1, gram="source"), Ya),
        "wip_target_nm": maps.NormMatched(maps.fit_wip(Xa, Ya, st_s, st_vae, gamma=0.2, alpha=0.1, gram="target"), Ya),
        "combined_whiten_cca": maps.NormMatched(maps.fit_cca(Xa, Ya, st_s, st_vae), Ya),
        "combined_whiten_spectral_p05": maps.NormMatched(maps.fit_spectral(Xa, Ya, st_s, st_vae, gamma=0.2, p=0.5), Ya),
        "noise_whiten_only": maps.NormMatched(maps.fit_wip(Xa, Ya, st_nw, st_vae, gamma=0.2, alpha=0.1, gram="source"), Ya),
        "noise_whiten_raw": maps.fit_wip(Xa, Ya, st_nw, st_vae, gamma=0.2, alpha=0.1, gram="source"),
        "combined_total_noise_eta03": maps.NormMatched(maps.fit_wip(Xa, Ya, st_comb30, st_vae, gamma=0.2, alpha=0.1, gram="source"), Ya),
        "combined_total_noise_eta05": maps.NormMatched(maps.fit_wip(Xa, Ya, st_comb50, st_vae, gamma=0.2, alpha=0.1, gram="source"), Ya),
        "combined_total_noise_raw": maps.fit_wip(Xa, Ya, st_comb50, st_vae, gamma=0.2, alpha=0.1, gram="source"),
        "stacked_total_and_noise": maps.BlockRidge(
            [(Xa.to(maps.DT) - st_s.mu) @ st_s.whitener(0.2)[0], (Xa.to(maps.DT) - st_nw.mu) @ st_nw.whitener(0.2)[0]],
            Ya,
            rescale=False,
        ),
        "noise_aug_s015": maps.NormMatched(fit_noisy_wsrc(Xa, Ya, st_s, st_vae, gamma=0.2, alpha=0.1, sigma_noise=0.15), Ya),
        "local_wip_k64": maps.LocalWIP(Xa, Ya, st_s, st_vae, gamma=0.2, alpha=0.1, k=64, mode="source", norm="local"),
        "local_corrected_lirp": maps.fit_local(
            Xa,
            Ya,
            k=32,
            tau=0.2,
            beta=0.8,
            fitter=lambda x, y: maps.fit_wip(x, y, st_s, st_vae, gamma=0.2, alpha=0.1, gram="source"),
        ),
        "kernel_wip": maps.KernelWIP(Xa, Ya, st_s, st_vae, gamma=0.2, alpha=0.1, beta=1.0, tau=0.5).rescaled(Xa, Ya),
        "block_ridge_multiview": maps.NormMatched(
            maps.BlockRidge(
                [s_lig_pool[anchor_idx], s_pocket_pca[anchor_idx], z_pl_pca[anchor_idx], z_ll[anchor_idx]],
                Ya,
            ),
            Ya,
        ),
    }

    for mname, M in methods.items():
        if mname == "block_ridge_multiview":
            Xq_in = [s_lig_pool[test_idx], s_pocket_pca[test_idx], z_pl_pca[test_idx], z_ll[test_idx]]
        elif mname == "stacked_total_and_noise":
            Xq_in = [(Xt.to(maps.DT) - st_s.mu) @ st_s.whitener(0.2)[0], (Xt.to(maps.DT) - st_nw.mu) @ st_nw.whitener(0.2)[0]]
        else:
            Xq_in = Xt
        pred_z = M(Xq_in)
        lat = eval_latent_map(pred_z, Yt, st_vae.mu)
        dec, _ = eval_decoded_vae(vae, vocab, pred_z, test_smiles, fpgen, test_fps, device)
        report["method_sweep"][mname] = {"vae_latent": lat, "vae_decode": dec}
        print(
            f"  {mname:30s} | FVE={lat['fve']:.3f} cos={lat['cos']:.3f} R@1={lat['r1']:.3f} R@10={lat['r10']:.3f} "
            f"| Dec Tan={dec['mean_tan']:.3f} (p90={dec['p90_tan']:.3f}) QED={dec['mean_qed']:.3f}",
            flush=True,
        )

    # 3. Task-specific anchor selection ablation (Oscar's "Satellite Images" hypothesis!)
    print("\n=== 3. TASK-SPECIFIC ANCHOR SELECTION (on top-100 held-out pocket binders) ===", flush=True)
    c_all = px_main["contact_prob"][:n_mols]
    has_vina = sum(1 for i in anchor_idx if (i in vina_by_idx and vina_by_idx[i]["ok"])) >= len(anchor_idx) * 0.8
    c_z = (c_all - np.nanmean(c_all[anchor_idx])) / max(np.nanstd(c_all[anchor_idx]), 1e-6)
    if has_vina:
        v_all = np.array([vina_by_idx[i]["vina"] if (i in vina_by_idx and vina_by_idx[i]["ok"]) else 0.0 for i in range(n_mols)])
        v_z = (-v_all - np.nanmean(-v_all[anchor_idx])) / max(np.nanstd(-v_all[anchor_idx]), 1e-6)
        bind_score = 0.5 * c_z + 0.5 * v_z
    else:
        bind_score = c_z
    report["anchor_selection_metric"] = "contact+vina" if has_vina else "contact_only"

    # Top-100 held-out test molecules by pocket binding score
    top_test_order = test_idx[np.argsort(-bind_score[test_idx])[:100]]
    top_test_smiles = [all_smiles[i] for i in top_test_order]
    top_test_fps = [all_fps[i] for i in top_test_order]

    rng = np.random.default_rng(2026)
    anchor_sets = {
        "random_256": rng.choice(anchor_idx, size=256, replace=False),
        "pocket_top_256": anchor_idx[np.argsort(-bind_score[anchor_idx])[:256]],
        "random_512": rng.choice(anchor_idx, size=512, replace=False),
        "pocket_top_512": anchor_idx[np.argsort(-bind_score[anchor_idx])[:512]],
        "all_1536": anchor_idx,
    }
    for aname, a_idx in anchor_sets.items():
        M = maps.NormMatched(maps.fit_wip(X_all[a_idx], Y_vae[a_idx], st_s, st_vae, gamma=0.2, alpha=0.1, gram="source"), Y_vae[a_idx])
        pred_z = M(X_all[top_test_order])
        lat = eval_latent_map(pred_z, Y_vae[top_test_order], st_vae.mu)
        dec, _ = eval_decoded_vae(vae, vocab, pred_z, top_test_smiles, fpgen, top_test_fps, device)
        report["anchor_selection"][aname] = {"vae_latent": lat, "vae_decode": dec}
        print(
            f"  {aname:18s} | Top-100 binders: FVE={lat['fve']:.3f} cos={lat['cos']:.3f} R@1={lat['r1']:.3f} "
            f"| Dec Tan={dec['mean_tan']:.3f} (p90={dec['p90_tan']:.3f})",
            flush=True,
        )

    # 4. Oracle-Embedding Reference Ligand Diagnostic (strictly held-out test-only: index n_mols)
    if len(px_main["ok"]) > n_mols and bool(px_main["ok"][n_mols]) and args.target in refs:
        print("\n=== 4. HELD-OUT REFERENCE LIGAND ORACLE-EMBEDDING STITCH DIAGNOSTIC ===", flush=True)
        ref_smi = refs[args.target]["smiles"]
        ref_mol = Chem.MolFromSmiles(ref_smi)
        ref_fp = fpgen.GetFingerprint(ref_mol)
        sl_ref = slice(n_mols, n_mols + 1)
        x_ref_lig = torch.cat([load_view("s_lig_mean", px_main, sl_ref), load_view("s_lig_max", px_main, sl_ref),
                               load_view("s_lig_std", px_main, sl_ref), load_view("s_lig_cw", px_main, sl_ref)], dim=1)
        x_ref_sp = ((load_view("s_pocket_flat", px_main, sl_ref).double() - mu_sp.double()) @ V_sp).float()
        x_ref_zpl = ((torch.cat([load_view("z_pocket_lig_mean", px_main, sl_ref), load_view("z_pocket_lig_max", px_main, sl_ref)], dim=1).double() - mu_zpl.double()) @ V_zpl).float()
        x_ref_zll = torch.cat([load_view("z_lig_self_mean", px_main, sl_ref), load_view("z_lig_self_max", px_main, sl_ref)], dim=1)
        x_ref_multi = torch.cat([x_ref_lig, x_ref_sp, x_ref_zpl, x_ref_zll], dim=1)
        ref_diag = {"ref_smiles": ref_smi, "ref_px_contact": float(px_main["contact_prob"][n_mols]), "stitched_decodes": {}}
        for mname in ["ridge_loo", "wsrc_g02_nm", "noise_whiten_only", "noise_whiten_raw", "combined_total_noise_raw", "kernel_wip"]:
            if mname not in methods:
                continue
            pred_z_ref = methods[mname](x_ref_multi).float().to(device)
            # Greedy + 16 mild-jittered decodes
            g_ref = torch.Generator(device=device).manual_seed(17)
            z_samples = torch.cat([pred_z_ref, pred_z_ref.repeat(16, 1) + 0.15 * torch.randn((16, pred_z_ref.shape[1]), generator=g_ref, device=device)], dim=0)
            with torch.no_grad():
                seqs = vae.decode_greedy(z_samples)
            smis = [tokens_to_smiles(seqs[j].cpu().tolist(), vocab) for j in range(len(z_samples))]
            tans = [DataStructs.TanimotoSimilarity(fpgen.GetFingerprint(Chem.MolFromSmiles(s)), ref_fp) for s in smis if s is not None]
            best_i = int(np.argmax(tans)) if tans else 0
            valid_smis = [s for s in smis if s is not None]
            ref_diag["stitched_decodes"][mname] = {
                "greedy_smiles": smis[0],
                "greedy_tan": round(tans[0], 4) if smis[0] else 0.0,
                "best16_smiles": valid_smis[best_i] if valid_smis else None,
                "best16_tan": round(max(tans), 4) if tans else 0.0,
            }
            print(f"  ref stitch {mname:28s}: greedy_tan={ref_diag['stitched_decodes'][mname]['greedy_tan']:.3f}, best16_tan={ref_diag['stitched_decodes'][mname]['best16_tan']:.3f} | {ref_diag['stitched_decodes'][mname]['greedy_smiles']}", flush=True)
        report["ref_oracle_stitch"] = ref_diag

    out_path = ROOT / "results" / f"pilot1_{args.source_prefix}_{Path(args.vae_ckpt).stem}_{args.target}.json"
    out_path.write_text(json.dumps(report, indent=2) + "\n")
    print(f"\nSaved {out_path} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()

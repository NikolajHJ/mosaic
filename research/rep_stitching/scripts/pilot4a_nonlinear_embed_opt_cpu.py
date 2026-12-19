"""Direction 3A (CPU-only, ~3 min): Nonlinear GP-UCB Multi-Start Optimization Directly in (Protenix Base + Boltz-2 Trunk) Space.

Completes the first half of the 2x2 Direction-3 factorial ablation (Linear vs Nonlinear GP-UCB in protein-pocket
embedding space, using trunk contact + Vina + LE + QED - SA, ZERO Boltz-2 diffusion):
  1. linear_trunk_le_gal45_lc8  : Baseline linear whitened direction in (Protenix+Boltz2) space -> RBF+BR + Gal45 + LC8
  2. nonlin_gp_pareto_lc16      : Multi-start nonlinear RBF-GP-UCB gradient ascent (180 Adam steps, 32 starts,
                                  manifold trust-region + trajectory repulsion) -> RBF+BR + zero-gallery LC16!
  3. nonlin_gp_pareto_gal45_lc8 : Same nonlinear GP-UCB target embeddings -> RBF+BR + Gallery45 + LC8!
  4. nonlin_gp_le_lc16          : Nonlinear GP-UCB optimizing compact Ligand Efficiency + Vina + Contact + QED -> LC16!
  5. nonlin_gp_le_gal45_lc8     : Nonlinear GP-UCB optimizing compact LE + Vina + Contact + QED -> Gallery45 + LC8!
Tests directly on BRD4 and 2P15 using our Diagnostic-2 Champion Stitcher (NW-BlockRidge + RBF Kernel, 99.2-99.4% R@1)!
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
import torch.nn.functional as F
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import QED, rdFingerprintGenerator
from rdkit.Contrib.SA_Score import sascorer

from ks import maps
from diag1_vae_decoder_ceiling import safe_encode_selfies
from dock_pilot1_vina import dock_one
from pilot1_deep_ablation import gallery_denoise
from pilot1_stitch_eval import stats_from_noise_cov
from pilot12_boltz2_multimodel_cpu import build_views
from pilot2_hallucinate_stitch import fit_whitened_direction
from pilot2_multimodel_blockridge_cpu import residualize
from pilot4_boltz2_guided_embed_opt import DifferentiableRBFGP, decode_lc
from train_selfies_vae import SelfiesVAE

RDLogger.DisableLog("rdApp.*")
ROOT = Path("/work3/s224177/stitching_mol_20261219")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", default="brd4")
    ap.add_argument("--n-per-arm", type=int, default=32)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    t0 = time.time()
    torch.set_num_threads(8)
    mols = json.loads((ROOT / "data/pilot1_molecules.json").read_text())
    refs = json.loads((ROOT / "data/reference_ligands.json").read_text())
    corpus = json.loads((ROOT / "data/vae_corpus.json").read_text())
    vina_rows = json.loads((ROOT / f"data/pilot1_vina_{args.target}.json").read_text())
    vina_by_idx = {r["idx"]: r for r in vina_rows}

    px_main = np.load(ROOT / f"data/protenix_base_{args.target}_main.npz")
    px_n2 = np.load(ROOT / f"data/protenix_base_{args.target}_noise2.npz")
    bz_main = np.load(ROOT / f"data/boltz2_{args.target}_main.npz")
    bz_n2 = np.load(ROOT / f"data/boltz2_{args.target}_noise2.npz")

    n_mols = len(mols)
    ok_both = px_main["ok"][:n_mols] & bz_main["ok"][:n_mols]
    tr_idx = np.array([i for i in range(1536) if ok_both[i]])

    ckpt = torch.load(ROOT / "models/selfies_vae_chem_v2_z160.pt", map_location="cpu", weights_only=True)
    vocab = ckpt["vocab"]
    max_len = ckpt["max_len"]
    tok2id = {t: i for i, t in enumerate(vocab)}
    vae = SelfiesVAE(len(vocab), ckpt["emb_dim"], ckpt["hid_dim"], ckpt["z_dim"], max_len).eval()
    vae.load_state_dict(ckpt["state_dict"])

    def encode_sfs(sf_list):
        xt = safe_encode_selfies(sf_list, tok2id, max_len)
        zs = []
        with torch.no_grad():
            for i in range(0, len(xt), 512):
                zs.append(vae.encode(xt[i : i + 512].long())[0])
        return torch.cat(zs, dim=0)

    Y_vae = encode_sfs([m["selfies"] for m in mols])
    gal_rows = corpus["train"][:16384]
    Y_gal = encode_sfs([r[1] for r in gal_rows])
    gal_set = set(r[0] for r in gal_rows)
    st_vae = maps.Stats(Y_vae[tr_idx])

    X_px, X_px1, X_px2, _ = build_views(px_main, px_n2, n_mols, tr_idx, ok_both)
    X_bz, X_bz1, X_bz2, _ = build_views(bz_main, bz_n2, n_mols, tr_idx, ok_both)
    st_px_nw = stats_from_noise_cov(X_px[tr_idx], X_px1, X_px2, eta=0.85)
    st_bz_nw = stats_from_noise_cov(X_bz[tr_idx], X_bz1, X_bz2, eta=1.00)
    W_px, _ = st_px_nw.whitener(0.10)
    W_bz, _ = st_bz_nw.whitener(0.10)
    Z_px_n = F.normalize(((X_px.to(maps.DT) - st_px_nw.mu) @ W_px).float(), dim=1)
    Z_bz_n = F.normalize(((X_bz.to(maps.DT) - st_bz_nw.mu) @ W_bz).float(), dim=1)
    U_tr = torch.cat([Z_px_n[tr_idx], Z_bz_n[tr_idx]], dim=1)
    d_px = Z_px_n.shape[1]

    # Diagnostic-2 Champion Stitcher: 50/50 NW-BlockRidge + Exact-LOO RBF Kernel Ridge!
    M_br_nw = maps.BlockRidge([Z_px_n[tr_idx], Z_bz_n[tr_idx]], Y_vae[tr_idx], rescale=False)
    U_tr_d = U_tr.double()
    Y_tr_d = Y_vae[tr_idx].double()
    mu_y_d = Y_tr_d.mean(0, keepdim=True)
    d2_tr = torch.cdist(U_tr_d, U_tr_d).pow(2)
    med_d2 = float(d2_tr[d2_tr > 0].median().item())
    best_e, best_alpha, best_ls2 = 1e18, None, None
    for sm in (0.6, 0.8, 1.1, 1.5):
        ls2 = 2.0 * sm * sm * med_d2
        K = torch.exp(-d2_tr / ls2)
        ev, Uv = torch.linalg.eigh(K)
        UtY = Uv.T @ (Y_tr_d - mu_y_d)
        for lam in (1e-2, 5e-2, 2e-1):
            idv = 1.0 / (ev.clamp_min(0.0) + lam)
            Kd = (Uv.pow(2) * idv.unsqueeze(0)).sum(dim=1)
            al = Uv @ (idv.unsqueeze(1) * UtY)
            err = float(((al / Kd.unsqueeze(1).clamp_min(1e-12)) ** 2).mean().item())
            if err < best_e:
                best_e, best_alpha, best_ls2 = err, al, ls2

    def stitch_champ(Uq_raw):
        Uq = torch.cat([F.normalize(Uq_raw[:, :d_px], dim=1), F.normalize(Uq_raw[:, d_px:], dim=1)], dim=1)
        z_br = M_br_nw([Uq[:, :d_px], Uq[:, d_px:]]).float()
        z_rbf = (torch.exp(-torch.cdist(Uq.double(), U_tr_d).pow(2) / best_ls2) @ best_alpha + mu_y_d).float()
        return 0.5 * z_br + 0.5 * z_rbf

    vina_tr = np.array([vina_by_idx[i]["vina"] if (i in vina_by_idx and vina_by_idx[i]["ok"]) else -6.0 for i in tr_idx], dtype=np.float64)
    ha_tr = np.array([mols[i]["heavy_atoms"] for i in tr_idx], dtype=np.float64)
    le_tr = -vina_tr / np.maximum(ha_tr, 10.0)
    qed_tr = np.array([mols[i]["qed"] for i in tr_idx], dtype=np.float64)
    sa_tr = np.array([sascorer.calculateScore(Chem.MolFromSmiles(mols[i]["smiles"])) for i in tr_idx], dtype=np.float64)
    px_c_res = residualize(px_main["contact_prob"][tr_idx].astype(np.float64), ha_tr)
    bz_c_res = residualize(bz_main["pocket_contact_mean"][tr_idx].astype(np.float64), ha_tr)

    # Fit Differentiable RBF-GP Surrogates directly in noise-whitened (Protenix Base + Boltz-2 Trunk) space!
    gp_vina = DifferentiableRBFGP(U_tr, torch.tensor(-vina_tr, dtype=torch.float32))
    gp_le = DifferentiableRBFGP(U_tr, torch.tensor(le_tr, dtype=torch.float32))
    gp_pxc = DifferentiableRBFGP(U_tr, torch.tensor(px_c_res, dtype=torch.float32))
    gp_bzc = DifferentiableRBFGP(U_tr, torch.tensor(bz_c_res, dtype=torch.float32))
    gp_qed = DifferentiableRBFGP(U_tr, torch.tensor(qed_tr, dtype=torch.float32))
    gp_sa = DifferentiableRBFGP(U_tr, torch.tensor(-sa_tr, dtype=torch.float32))
    print(
        f"[{args.target}] GP LOO-R^2 in (Protenix+Boltz2) space: -Vina={gp_vina.loo_r2:+.3f}, LE={gp_le.loo_r2:+.3f}, "
        f"PxC_res={gp_pxc.loo_r2:+.3f}, BzC_res={gp_bzc.loo_r2:+.3f}, QED={gp_qed.loo_r2:+.3f}, -SA={gp_sa.loo_r2:+.3f}",
        flush=True,
    )

    with torch.no_grad():
        d2_a = torch.cdist(U_tr, U_tr).pow(2)
        d2_a.fill_diagonal_(1e9)
        knn8_ref = float(d2_a.topk(8, largest=False, dim=1).values.mean().item())

    zsc = lambda a: (a - a.mean()) / max(a.std(), 1e-8)
    s_pareto = 0.45 * zsc(-vina_tr) + 0.15 * zsc(px_c_res) + 0.15 * zsc(bz_c_res) + 0.15 * zsc(qed_tr) + 0.10 * zsc(-sa_tr)
    s_le = 0.30 * zsc(-vina_tr) + 0.30 * zsc(le_tr) + 0.12 * zsc(px_c_res) + 0.12 * zsc(bz_c_res) + 0.10 * zsc(qed_tr) + 0.06 * zsc(-sa_tr)

    # 1. Baseline Linear Steering
    st_u = maps.Stats(U_tr)
    Ws_u, Ws_u_inv = st_u.whitener(0.10)
    Uw_tr = (U_tr.to(maps.DT) - st_u.mu) @ Ws_u
    med_rad = float(Uw_tr.norm(dim=1).median().item())
    w_u, _, _ = fit_whitened_direction(U_tr, s_pareto, st_u, gamma=0.10, lam=0.25)
    g = torch.Generator().manual_seed(777)
    lin_pts = []
    for k in range(args.n_per_arm):
        alpha = med_rad * (0.45 + 0.50 * (k / max(args.n_per_arm - 1, 1)))
        eps = torch.randn(Uw_tr.shape[1], generator=g, dtype=maps.DT)
        eps = eps - (eps @ w_u) * w_u
        eps = eps / eps.norm().clamp_min(1e-12) * (0.45 * med_rad)
        xw = alpha * w_u + eps
        xw = xw * (med_rad / xw.norm().clamp_min(1e-12))
        lin_pts.append((st_u.mu + xw @ Ws_u_inv).float())
    U_lin = torch.stack(lin_pts, dim=0)

    # 2. Multi-Start Nonlinear RBF-GP-UCB Gradient Ascent in Protein-Pocket Space!
    def optimize_gp_in_embed_space(weights_dict, seed_score, seed=42):
        torch.manual_seed(seed)
        top_idx = np.argsort(-seed_score)[: args.n_per_arm]
        U_opt = (U_tr[top_idx] + 0.03 * torch.randn(args.n_per_arm, U_tr.shape[1])).clone().detach().requires_grad_(True)
        opt = torch.optim.Adam([U_opt], lr=0.015)
        for step in range(180):
            Up = torch.cat([F.normalize(U_opt[:, :d_px], dim=1), F.normalize(U_opt[:, d_px:], dim=1)], dim=1)
            mv, sv = gp_vina.predict(Up)
            ml, sl = gp_le.predict(Up)
            mp, _ = gp_pxc.predict(Up)
            mb, _ = gp_bzc.predict(Up)
            mq, _ = gp_qed.predict(Up)
            ms, _ = gp_sa.predict(Up)

            d2_to_anc = torch.cdist(Up, U_tr).pow(2)
            knn_d2 = d2_to_anc.topk(8, largest=False, dim=1).values.mean(dim=1)
            man_pen = F.relu(knn_d2 - 1.15 * knn8_ref).pow(2) * 8.0

            d2_self = torch.cdist(Up, Up).pow(2) + torch.eye(len(Up)) * 10.0
            repel = torch.exp(-d2_self / (0.25 * knn8_ref)).mean(dim=1) * 0.35

            beta = 0.20 * (1.0 - step / 180.0)
            obj = (
                weights_dict["vina"] * mv
                + weights_dict["le"] * ml
                + weights_dict["pxc"] * mp
                + weights_dict["bzc"] * mb
                + weights_dict["qed"] * mq
                + weights_dict["sa"] * ms
                + beta * (sv + sl)
                - man_pen
                - repel
            )
            opt.zero_grad()
            (-obj.mean()).backward()
            opt.step()
        with torch.no_grad():
            return torch.cat([F.normalize(U_opt[:, :d_px], dim=1), F.normalize(U_opt[:, d_px:], dim=1)], dim=1)

    U_gp_pareto = optimize_gp_in_embed_space({"vina": 0.45, "le": 0.05, "pxc": 0.15, "bzc": 0.15, "qed": 0.12, "sa": 0.08}, s_pareto, seed=11)
    U_gp_le = optimize_gp_in_embed_space({"vina": 0.30, "le": 0.35, "pxc": 0.10, "bzc": 0.10, "qed": 0.10, "sa": 0.05}, s_le, seed=22)

    Z_lin = gallery_denoise(stitch_champ(U_lin), Y_gal, st_vae.mu, w=0.45, k=4, tau=0.06)
    Z_gp_p = stitch_champ(U_gp_pareto)
    Z_gp_p_g = gallery_denoise(Z_gp_p, Y_gal, st_vae.mu, w=0.45, k=4, tau=0.06)
    Z_gp_l = stitch_champ(U_gp_le)
    Z_gp_l_g = gallery_denoise(Z_gp_l, Y_gal, st_vae.mu, w=0.45, k=4, tau=0.06)

    arms_smis = {
        "1_linear_pareto_gal45_lc8": decode_lc(vae, vocab, tok2id, max_len, Z_lin, k_samples=8, temp=0.60),
        "2_nonlin_gp_pareto_lc16_nogal": decode_lc(vae, vocab, tok2id, max_len, Z_gp_p, k_samples=16, temp=0.62),
        "3_nonlin_gp_pareto_gal45_lc8": decode_lc(vae, vocab, tok2id, max_len, Z_gp_p_g, k_samples=8, temp=0.60),
        "4_nonlin_gp_le_lc16_nogal": decode_lc(vae, vocab, tok2id, max_len, Z_gp_l, k_samples=16, temp=0.62),
        "5_nonlin_gp_le_gal45_lc8": decode_lc(vae, vocab, tok2id, max_len, Z_gp_l_g, k_samples=8, temp=0.60),
    }

    mfg = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    ref_fp = mfg.GetFingerprint(Chem.MolFromSmiles(refs[args.target]["smiles"]))
    anchor_smis = set(m["smiles"] for m in mols[:1536])

    decoded_by_arm, unique_to_dock = {}, {}
    for arm, smis in arms_smis.items():
        rows = []
        for s in smis:
            mol = Chem.MolFromSmiles(s) if s else None
            if mol is None or mol.GetNumHeavyAtoms() < 10:
                continue
            cs = Chem.MolToSmiles(mol, canonical=True)
            rows.append({
                "smiles": cs, "heavy_atoms": mol.GetNumHeavyAtoms(),
                "qed": float(QED.qed(mol)), "sa": float(sascorer.calculateScore(mol)),
                "ref_tan": float(DataStructs.TanimotoSimilarity(mfg.GetFingerprint(mol), ref_fp)),
                "novel_anc": cs not in anchor_smis, "novel_gal": cs not in gal_set,
            })
            unique_to_dock[cs] = None
        decoded_by_arm[arm] = rows

    smis_list = list(unique_to_dock.keys())
    print(f"[{args.target}] Docking {len(smis_list)} unique mols across 5 linear vs nonlinear GP arms...", flush=True)
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
        vres = list(ex.map(dock_one, [(i, s, args.target, "none") for i, s in enumerate(smis_list)], chunksize=2))
    for s, res in zip(smis_list, vres):
        unique_to_dock[s] = res["vina"] if res.get("ok") else None

    summary = {}
    print(f"\n=== DIRECTION 3A: LINEAR vs NONLINEAR GP-UCB EMBEDDING OPT ({args.target.upper()}) ===", flush=True)
    for arm, rows in decoded_by_arm.items():
        scored = []
        for r in rows:
            v = unique_to_dock.get(r["smiles"])
            if v is not None:
                r2 = dict(r)
                r2["vina"] = float(v)
                r2["le"] = float(-v / max(r["heavy_atoms"], 1))
                scored.append(r2)
        vinas = [r["vina"] for r in scored]
        les = [r["le"] for r in scored]
        has = [r["heavy_atoms"] for r in scored]
        qeds = [r["qed"] for r in scored]
        sas = [r["sa"] for r in scored]
        nov = sum(1 for r in scored if r["novel_anc"] and r["novel_gal"]) / max(len(scored), 1) * 100.0
        summ = {
            "n_ok": len(scored),
            "uniq_pct": round(len(set(r["smiles"] for r in scored)) / max(len(rows), 1) * 100.0, 1),
            "denovo_pct": round(nov, 1),
            "ha_avg": round(float(np.mean(has)), 1) if has else None,
            "vina_avg": round(float(np.mean(vinas)), 3) if vinas else None,
            "vina_best": round(float(np.min(vinas)), 3) if vinas else None,
            "le_avg": round(float(np.mean(les)), 3) if les else None,
            "le_best": round(float(np.max(les)), 3) if les else None,
            "qed_avg": round(float(np.mean(qeds)), 3) if qeds else None,
            "sa_avg": round(float(np.mean(sas)), 2) if sas else None,
            "top5": sorted(scored, key=lambda x: x["vina"])[:5],
        }
        summary[arm] = summ
        print(
            f"  {arm:30s} | ok={summ['n_ok']:2d} uniq={summ['uniq_pct']:5.1f}% nov={summ['denovo_pct']:5.1f}% "
            f"HA={summ['ha_avg']:4.1f} | Vina={summ['vina_avg']:.3f} ({summ['vina_best']:.3f}) "
            f"| LE={summ['le_avg']:.3f} ({summ['le_best']:.3f}) | QED={summ['qed_avg']:.3f} | SA={summ['sa_avg']:.2f}",
            flush=True,
        )

    out_p = ROOT / f"results/pilot4a_nonlinear_gp_embed_{args.target}.json"
    out_p.write_text(json.dumps({
        "elapsed_s": round(time.time() - t0, 1),
        "gp_loo_r2": {
            "vina": round(gp_vina.loo_r2, 4), "le": round(gp_le.loo_r2, 4),
            "pxc_res": round(gp_pxc.loo_r2, 4), "bzc_res": round(gp_bzc.loo_r2, 4),
            "qed": round(gp_qed.loo_r2, 4), "sa": round(gp_sa.loo_r2, 4),
        },
        "summary": summary,
    }, indent=2) + "\n")
    print(f"Saved {out_p} in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()

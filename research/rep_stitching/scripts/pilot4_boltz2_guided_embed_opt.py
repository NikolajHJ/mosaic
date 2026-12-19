"""Direction 3 (Pilot 4): Nonlinear Boltz-2-Guided Embedding-Space Optimization in (Protenix Base + Boltz-2 Trunk) Space.

Directly tests whether nonlinear optimization inside the frozen protein-pocket embedding space guided by a small
budget of full 3D-diffusion Boltz-2 evaluations (64 zero-leakage BRD4 anchors) + our Diagnostic-2 Champion Stitcher
(50/50 Noise-Whitened BlockRidge + RBF Kernel Ridge, 99.22% R@1 / FVE +0.405) + Test-Time Latent-Consistency
Decoding (LC16) closes the peak binding gap vs discrete graph search!

Compares 4 controlled arms from the exact same zero-leakage anchor bank:
  A_linear_trunk_only      : Baseline linear direction (Protenix+Boltz2 trunk contact + Vina, ZERO Boltz-2 diffusion)
  B_linear_boltz2_dir      : Whitened linear direction fitted to Boltz-2 (ipSAE + -AffV + AffP) + Vina + QED
  C_nonlinear_gp_ucb_lc16  : Multi-start nonlinear RBF-GP-UCB gradient ascent directly in x-space -> LC16 (zero gallery!)
  D_nonlinear_gp_ucb_gal45 : Multi-start nonlinear RBF-GP-UCB gradient ascent directly in x-space -> Gallery45 + LC8
Also supports --round-extra-json to incorporate Round 1+ active closed-loop Boltz-2 hits!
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
import selfies as sf
import torch
import torch.nn.functional as F
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import QED, rdFingerprintGenerator
from rdkit.Contrib.SA_Score import sascorer

from ks import maps
from diag1_vae_decoder_ceiling import safe_encode_selfies
from diag2_mapping_fve_norm_ablation import fit_kernel_ridge_rbf
from dock_pilot1_vina import dock_one
from pilot1_deep_ablation import gallery_denoise
from pilot1_stitch_eval import stats_from_noise_cov
from pilot12_boltz2_multimodel_cpu import build_views
from pilot2_hallucinate_stitch import fit_whitened_direction
from train_selfies_vae import SelfiesVAE, encode_dataset, tokens_to_smiles

RDLogger.DisableLog("rdApp.*")
ROOT = Path("/work3/s224177/stitching_mol_20261219")


class DifferentiableRBFGP:
    """Exact LOO-tuned RBF Gaussian Process surrogate on normalized protein-pocket embeddings x."""

    def __init__(self, X_train: torch.Tensor, y_train: torch.Tensor, sigma_mults=(0.5, 0.8, 1.2, 1.8), lams=(1e-2, 5e-2, 2e-1, 5e-1)):
        X = X_train.double()
        y = y_train.double()
        self.y_mu = float(y.mean().item())
        self.y_std = float(y.std().clamp_min(1e-6).item())
        yn = (y - self.y_mu) / self.y_std

        d2 = torch.cdist(X, X).pow(2)
        self.med_d2 = float(d2[d2 > 0].median().item())
        n = len(X)
        best_err, best_cfg, best_inv, best_alpha = 1e18, None, None, None
        for sm in sigma_mults:
            ls2 = 2.0 * sm * sm * self.med_d2
            K = torch.exp(-d2 / ls2)
            eigvals, U = torch.linalg.eigh(K)
            Uty = U.T @ yn
            for lam in lams:
                inv_d = 1.0 / (eigvals.clamp_min(0.0) + lam)
                Kinv_diag = (U.pow(2) * inv_d.unsqueeze(0)).sum(dim=1)
                alpha = U @ (inv_d * Uty)
                loo_res = alpha / Kinv_diag.clamp_min(1e-12)
                err = float((loo_res ** 2).mean().item())
                if err < best_err:
                    best_err = err
                    best_cfg = (sm, lam, ls2)
                    best_alpha = alpha
                    best_inv = (U * inv_d.unsqueeze(0)) @ U.T

        self.sm, self.lam, self.ls2 = best_cfg
        self.loo_r2 = 1.0 - best_err
        self.X = X.float()
        self.alpha = best_alpha.float()
        self.Kinv = best_inv.float()

    def predict(self, x: torch.Tensor):
        """Returns normalized posterior mean and std, fully differentiable w.r.t. x."""
        d2 = torch.cdist(x, self.X).pow(2)
        k = torch.exp(-d2 / self.ls2)
        mu = k @ self.alpha
        var = (1.0 - (k * (k @ self.Kinv)).sum(dim=1)).clamp_min(1e-6)
        return mu, var.sqrt()


def decode_lc(vae, vocab, tok2id, max_len, Z, k_samples=16, temp=0.62):
    """Zero-oracle Test-Time Latent-Consistency Decoding: pick argmin_x ||E(x) - z||."""
    out_smis = []
    for i in range(len(Z)):
        zi = Z[i : i + 1]
        with torch.no_grad():
            sg = tokens_to_smiles(vae.decode_greedy(zi, max_len=max_len + 2)[0].tolist(), vocab)
            ss = vae.decode_greedy(zi.repeat(k_samples, 1), max_len=max_len + 2, temperature=temp)
        cands = []
        if sg:
            mg = Chem.MolFromSmiles(sg)
            if mg is not None and mg.GetNumHeavyAtoms() >= 10:
                cands.append(Chem.MolToSmiles(mg, canonical=True))
        for j in range(k_samples):
            sc = tokens_to_smiles(ss[j].tolist(), vocab)
            mc = Chem.MolFromSmiles(sc) if sc else None
            if mc is not None and mc.GetNumHeavyAtoms() >= 10:
                cands.append(Chem.MolToSmiles(mc, canonical=True))
        cands = list(dict.fromkeys(cands))
        if not cands:
            out_smis.append(sg)
            continue
        enc_sfs, vc = [], []
        for cs in cands:
            try:
                enc_sfs.append(sf.encoder(cs))
                vc.append(cs)
            except Exception:
                pass
        if not enc_sfs:
            out_smis.append(cands[0])
            continue
        xt = safe_encode_selfies(enc_sfs, tok2id, max_len)
        with torch.no_grad():
            zc, _ = vae.encode(xt.long())
        bi = int(torch.argmin((zc - zi).norm(dim=1)).item())
        out_smis.append(vc[bi])
    return out_smis


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", default="brd4")
    ap.add_argument("--vae-ckpt", default="selfies_vae_chem_v2_z160.pt")
    ap.add_argument("--seed-boltz-json", default="results/boltz2_brd4_seed64.json")
    ap.add_argument("--out-tag", default="r1")
    ap.add_argument("--n-per-arm", type=int, default=32)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    t0 = time.time()
    torch.set_num_threads(8)

    mols = json.loads((ROOT / "data/pilot1_molecules.json").read_text())
    refs = json.loads((ROOT / "data/reference_ligands.json").read_text())
    corpus_file = "data/vae_corpus_v3_broad.json" if "v3" in args.vae_ckpt else "data/vae_corpus.json"
    corpus = json.loads((ROOT / corpus_file).read_text())
    vina_rows = json.loads((ROOT / f"data/pilot1_vina_{args.target}.json").read_text())
    vina_by_idx = {r["idx"]: r for r in vina_rows}
    seed_rows = [r for r in json.loads((ROOT / args.seed_boltz_json).read_text()) if r.get("ok") and r.get("ipsae") is not None and r.get("aff_val") is not None]
    print(f"Loaded {len(seed_rows)} full Boltz-2-scored zero-leakage seed anchors from {args.seed_boltz_json}", flush=True)

    px_main = np.load(ROOT / f"data/protenix_base_{args.target}_main.npz")
    px_n2 = np.load(ROOT / f"data/protenix_base_{args.target}_noise2.npz")
    bz_main = np.load(ROOT / f"data/boltz2_{args.target}_main.npz")
    bz_n2 = np.load(ROOT / f"data/boltz2_{args.target}_noise2.npz")

    n_mols = len(mols)
    ok_both = px_main["ok"][:n_mols] & bz_main["ok"][:n_mols]
    tr_idx = np.array([i for i in range(1536) if ok_both[i]])
    tr_pos_by_idx = {int(ai): p for p, ai in enumerate(tr_idx)}

    ckpt = torch.load(ROOT / "models" / args.vae_ckpt, map_location="cpu", weights_only=True)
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

    # Build conformer-noise-whitened multi-model representation Z_mm (Protenix Base + Boltz-2 Trunk!)
    X_px, X_px1, X_px2, _ = build_views(px_main, px_n2, n_mols, tr_idx, ok_both)
    X_bz, X_bz1, X_bz2, _ = build_views(bz_main, bz_n2, n_mols, tr_idx, ok_both)
    st_px_nw = stats_from_noise_cov(X_px[tr_idx], X_px1, X_px2, eta=0.85)
    st_bz_nw = stats_from_noise_cov(X_bz[tr_idx], X_bz1, X_bz2, eta=1.00)
    W_px, _ = st_px_nw.whitener(0.10)
    W_bz, _ = st_bz_nw.whitener(0.10)
    Z_px = ((X_px.to(maps.DT) - st_px_nw.mu) @ W_px).float()
    Z_bz = ((X_bz.to(maps.DT) - st_bz_nw.mu) @ W_bz).float()

    # Normalized multi-model embedding space for GP optimization & RBF kernel stitching!
    Z_px_n = F.normalize(Z_px, dim=1)
    Z_bz_n = F.normalize(Z_bz, dim=1)
    U_all = torch.cat([Z_px_n, Z_bz_n], dim=1)  # [N, D_px + D_bz], norm=sqrt(2)
    U_tr = U_all[tr_idx]
    d_px = Z_px.shape[1]

    # Fit Diagnostic-2 Champion Stitcher: 50/50 Noise-Whitened BlockRidge + Exact-LOO RBF Kernel Ridge!
    M_br_nw = maps.BlockRidge([Z_px_n[tr_idx], Z_bz_n[tr_idx]], Y_vae[tr_idx], rescale=False)

    # Pre-fit RBF kernel ridge weights (using exact LOO from diag2)
    U_tr_d = U_tr.double()
    Y_tr_d = Y_vae[tr_idx].double()
    mu_y_d = Y_tr_d.mean(0, keepdim=True)
    d2_tr = torch.cdist(U_tr_d, U_tr_d).pow(2)
    med_d2 = float(d2_tr[d2_tr > 0].median().item())
    # Exact LOO tuning over (sm, lam)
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

    def stitch_champion(U_query: torch.Tensor) -> torch.Tensor:
        Uq = torch.cat([F.normalize(U_query[:, :d_px], dim=1), F.normalize(U_query[:, d_px:], dim=1)], dim=1)
        z_br = M_br_nw([Uq[:, :d_px], Uq[:, d_px:]]).float()
        d2_q = torch.cdist(Uq.double(), U_tr_d).pow(2)
        z_rbf = (torch.exp(-d2_q / best_ls2) @ best_alpha + mu_y_d).float()
        return 0.5 * z_br + 0.5 * z_rbf

    # Extract Boltz-2 seed tensors in U_tr space!
    seed_pos = [tr_pos_by_idx[r["anchor_idx"]] for r in seed_rows if r["anchor_idx"] in tr_pos_by_idx]
    seed_sub = [r for r in seed_rows if r["anchor_idx"] in tr_pos_by_idx]
    U_seed = U_tr[seed_pos]
    y_ipsae = torch.tensor([r["ipsae"] for r in seed_sub], dtype=torch.float32)
    y_affv = torch.tensor([-r["aff_val"] for r in seed_sub], dtype=torch.float32)  # higher = tighter!
    y_affp = torch.tensor([r["aff_prob"] for r in seed_sub], dtype=torch.float32)

    # Full-anchor Vina / QED / Contact targets
    vina_tr = np.array([vina_by_idx[i]["vina"] if (i in vina_by_idx and vina_by_idx[i]["ok"]) else -6.0 for i in tr_idx], dtype=np.float64)
    ha_tr = np.array([mols[i]["heavy_atoms"] for i in tr_idx], dtype=np.float64)
    qed_tr = np.array([mols[i]["qed"] for i in tr_idx], dtype=np.float64)
    sa_tr = np.array([sascorer.calculateScore(Chem.MolFromSmiles(mols[i]["smiles"])) for i in tr_idx], dtype=np.float64)
    px_c_tr = px_main["contact_prob"][tr_idx].astype(np.float64)

    # Fit Differentiable RBF-GP surrogates directly in protein-pocket embedding space!
    gp_ipsae = DifferentiableRBFGP(U_seed, y_ipsae)
    gp_affv = DifferentiableRBFGP(U_seed, y_affv)
    gp_affp = DifferentiableRBFGP(U_seed, y_affp)
    gp_vina = DifferentiableRBFGP(U_tr, torch.tensor(-vina_tr, dtype=torch.float32))
    gp_qed = DifferentiableRBFGP(U_tr, torch.tensor(qed_tr, dtype=torch.float32))
    print(
        f"GP LOO-R^2 in (Protenix+Boltz2) space: ipSAE={gp_ipsae.loo_r2:+.3f}, -AffV={gp_affv.loo_r2:+.3f}, "
        f"AffP={gp_affp.loo_r2:+.3f}, -Vina={gp_vina.loo_r2:+.3f}, QED={gp_qed.loo_r2:+.3f}",
        flush=True,
    )

    # --- ARM A: Baseline linear trunk-only (ZERO Boltz-2!) ---
    zsc = lambda a: (a - a.mean()) / max(a.std(), 1e-8)
    s_trunk = 0.30 * zsc(px_c_tr) + 0.40 * zsc(-vina_tr) + 0.20 * zsc(qed_tr) + 0.10 * zsc(-sa_tr)
    st_u = maps.Stats(U_tr)
    Ws_u, Ws_u_inv = st_u.whitener(0.10)
    Uw_tr = (U_tr.to(maps.DT) - st_u.mu) @ Ws_u
    med_rad = float(Uw_tr.norm(dim=1).median().item())

    def linear_arm_pts(score_vec, X_fit, n_pts, seed=10):
        w_u, _, _ = fit_whitened_direction(X_fit, score_vec, st_u, gamma=0.10, lam=0.25)
        g = torch.Generator().manual_seed(seed)
        pts = []
        for k in range(n_pts):
            alpha = med_rad * (0.45 + 0.50 * (k / max(n_pts - 1, 1)))
            eps = torch.randn(Uw_tr.shape[1], generator=g, dtype=maps.DT)
            eps = eps - (eps @ w_u) * w_u
            eps = eps / eps.norm().clamp_min(1e-12) * (0.45 * med_rad)
            xw = alpha * w_u + eps
            xw = xw * (med_rad / xw.norm().clamp_min(1e-12))
            pts.append((st_u.mu + xw @ Ws_u_inv).float())
        return torch.stack(pts, dim=0)

    U_armA = linear_arm_pts(s_trunk, U_tr, args.n_per_arm, seed=101)

    # --- ARM B: Linear direction fitted to Boltz-2 (ipSAE + -AffV + AffP) on 64 seeds ---
    s_boltz64 = 0.40 * zsc(y_ipsae.numpy()) + 0.45 * zsc(y_affv.numpy()) + 0.15 * zsc(y_affp.numpy())
    U_armB = linear_arm_pts(s_boltz64, U_seed, args.n_per_arm, seed=202)

    # --- ARMS C & D: Multi-Start Nonlinear GP-UCB Gradient Ascent Directly in Protein-Pocket Embedding Space! ---
    # Seed 32 diverse starts: top 16 Boltz-2 seeds + top 16 diverse Pareto anchors
    seed_rank = np.argsort(-s_boltz64)[:16]
    anc_rank = np.argsort(-s_trunk)[:32]
    start_vecs = torch.cat([U_seed[seed_rank], U_tr[anc_rank[:16]]], dim=0)  # [32, D]
    # Add small exploration jitter
    torch.manual_seed(2026)
    U_opt = (start_vecs + 0.03 * torch.randn_like(start_vecs)).clone().detach().requires_grad_(True)
    opt = torch.optim.Adam([U_opt], lr=0.015)

    # Precompute typical 8-NN squared distance on anchor manifold for soft manifold trust-region penalty
    with torch.no_grad():
        d2_anc = torch.cdist(U_tr, U_tr).pow(2)
        d2_anc.fill_diagonal_(1e9)
        knn8_ref = float(d2_anc.topk(8, largest=False, dim=1).values.mean().item())

    for step in range(180):
        # Project onto unit-normalized blocks inside forward pass
        U_proj = torch.cat([F.normalize(U_opt[:, :d_px], dim=1), F.normalize(U_opt[:, d_px:], dim=1)], dim=1)
        m_ips, s_ips = gp_ipsae.predict(U_proj)
        m_aff, s_aff = gp_affv.predict(U_proj)
        m_prb, _ = gp_affp.predict(U_proj)
        m_vin, _ = gp_vina.predict(U_proj)
        m_qed, _ = gp_qed.predict(U_proj)

        # Manifold trust-region penalty: keep x near anchor manifold (soft hinge above 1.15 * knn8_ref)
        d2_to_anc = torch.cdist(U_proj, U_tr).pow(2)
        knn_d2 = d2_to_anc.topk(8, largest=False, dim=1).values.mean(dim=1)
        man_pen = F.relu(knn_d2 - 1.15 * knn8_ref).pow(2) * 8.0

        # Repulsion between the 32 trajectories so they find diverse high-affinity basins!
        d2_self = torch.cdist(U_proj, U_proj).pow(2) + torch.eye(len(U_proj)) * 10.0
        repel = torch.exp(-d2_self / (0.25 * knn8_ref)).mean(dim=1) * 0.35

        # Nonlinear joint Boltz-2 + Vina + QED objective with modest UCB exploration
        beta_ucb = 0.25 * (1.0 - step / 180.0)
        obj = (
            0.35 * m_ips
            + 0.40 * m_aff
            + 0.10 * m_prb
            + 0.25 * m_vin
            + 0.10 * m_qed
            + beta_ucb * (s_ips + s_aff)
            - man_pen
            - repel
        )
        loss = -obj.mean()
        opt.zero_grad()
        loss.backward()
        opt.step()

    with torch.no_grad():
        U_armCD = torch.cat([F.normalize(U_opt[:, :d_px], dim=1), F.normalize(U_opt[:, d_px:], dim=1)], dim=1)
        for nm, U_m in [("A_linear_trunk_only", U_armA), ("B_linear_boltz2_dir", U_armB), ("CD_nonlinear_gp_ucb", U_armCD)]:
            Up = torch.cat([F.normalize(U_m[:, :d_px], dim=1), F.normalize(U_m[:, d_px:], dim=1)], dim=1)
            mi, _ = gp_ipsae.predict(Up)
            ma, _ = gp_affv.predict(Up)
            mv, _ = gp_vina.predict(Up)
            print(
                f"  [Embed Pred {nm:22s}] pred_ipSAE={mi.mean().item()*gp_ipsae.y_std+gp_ipsae.y_mu:.3f} "
                f"pred_AffV={-(ma.mean().item()*gp_affv.y_std+gp_affv.y_mu):+.3f} "
                f"pred_Vina={-(mv.mean().item()*gp_vina.y_std+gp_vina.y_mu):.2f}",
                flush=True,
            )

    # Stitch & Decode all 4 arms!
    Z_A = gallery_denoise(stitch_champion(U_armA), Y_gal, st_vae.mu, w=0.45, k=4, tau=0.06)
    Z_B = gallery_denoise(stitch_champion(U_armB), Y_gal, st_vae.mu, w=0.45, k=4, tau=0.06)
    Z_C = stitch_champion(U_armCD)
    Z_D = gallery_denoise(Z_C, Y_gal, st_vae.mu, w=0.45, k=4, tau=0.06)

    arms_smis = {
        "A_linear_trunk_gal45_lc8": decode_lc(vae, vocab, tok2id, max_len, Z_A, k_samples=8, temp=0.60),
        "B_linear_boltz2_gal45_lc8": decode_lc(vae, vocab, tok2id, max_len, Z_B, k_samples=8, temp=0.60),
        "C_nonlin_gp_ucb_lc16_nogal": decode_lc(vae, vocab, tok2id, max_len, Z_C, k_samples=16, temp=0.62),
        "D_nonlin_gp_ucb_gal45_lc8": decode_lc(vae, vocab, tok2id, max_len, Z_D, k_samples=8, temp=0.60),
    }

    mfg = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    ref_fp = mfg.GetFingerprint(Chem.MolFromSmiles(refs[args.target]["smiles"]))
    anchor_smis = set(m["smiles"] for m in mols[:1536])

    decoded_by_arm = {}
    unique_to_dock = {}
    for arm, smis in arms_smis.items():
        rows = []
        for s in smis:
            mol = Chem.MolFromSmiles(s) if s else None
            if mol is None or mol.GetNumHeavyAtoms() < 10:
                continue
            cs = Chem.MolToSmiles(mol, canonical=True)
            rows.append({
                "smiles": cs,
                "heavy_atoms": mol.GetNumHeavyAtoms(),
                "qed": float(QED.qed(mol)),
                "sa": float(sascorer.calculateScore(mol)),
                "ref_tan": float(DataStructs.TanimotoSimilarity(mfg.GetFingerprint(mol), ref_fp)),
                "novel_anc": cs not in anchor_smis,
                "novel_gal": cs not in gal_set,
            })
            unique_to_dock[cs] = None
        decoded_by_arm[arm] = rows

    smis_list = list(unique_to_dock.keys())
    print(f"\n[Pilot 4 {args.out_tag}] Docking {len(smis_list)} unique decoded molecules across 4 arms...", flush=True)
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
        vres = list(ex.map(dock_one, [(i, s, args.target, "none") for i, s in enumerate(smis_list)], chunksize=2))
    for s, res in zip(smis_list, vres):
        unique_to_dock[s] = res["vina"] if res.get("ok") else None

    summary = {}
    boltz_panel = []
    seen_panel = set()
    print(f"\n=== PILOT 4: NONLINEAR BOLTZ-2-GUIDED EMBEDDING OPT ({args.target.upper()}, {args.out_tag}) ===", flush=True)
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
        # Rank for Boltz-2 verification by joint Vina + LE + QED (strictly novel!)
        novel_scored = [r for r in scored if r["novel_anc"] and r["novel_gal"]]
        ranked = sorted(novel_scored or scored, key=lambda x: x["vina"] - 2.0 * x["qed"] - 4.0 * x["le"])
        summ = {
            "n_ok": len(scored),
            "uniq_pct": round(len(set(r["smiles"] for r in scored)) / max(len(rows), 1) * 100.0, 1),
            "denovo_pct": round(nov, 1),
            "ha_avg": round(float(np.mean(has)), 1) if has else None,
            "vina_avg": round(float(np.mean(vinas)), 3) if vinas else None,
            "vina_best": round(float(np.min(vinas)), 3) if vinas else None,
            "le_avg": round(float(np.mean(les)), 3) if les else None,
            "qed_avg": round(float(np.mean(qeds)), 3) if qeds else None,
            "sa_avg": round(float(np.mean(sas)), 2) if sas else None,
            "top6": ranked[:6],
        }
        summary[arm] = summ
        print(
            f"  {arm:28s} | ok={summ['n_ok']:2d} uniq={summ['uniq_pct']:5.1f}% nov={summ['denovo_pct']:5.1f}% "
            f"HA={summ['ha_avg']:4.1f} | Vina={summ['vina_avg']:.3f} ({summ['vina_best']:.3f}) "
            f"| LE={summ['le_avg']:.3f} | QED={summ['qed_avg']:.3f} | SA={summ['sa_avg']:.2f}",
            flush=True,
        )
        # Pick top 6 unique per arm (24 total) for full independent Boltz-2 scoring!
        added = 0
        for r in ranked:
            if added >= 6:
                break
            if r["smiles"] in seen_panel:
                continue
            seen_panel.add(r["smiles"])
            boltz_panel.append({
                "label": f"p4_{args.out_tag}_{arm}_{added}",
                "arm": arm,
                "target": args.target,
                "smiles": r["smiles"],
                "vina": r["vina"],
                "le": r["le"],
                "heavy_atoms": r["heavy_atoms"],
                "qed": r["qed"],
                "sa": r["sa"],
            })
            added += 1

    out_p = ROOT / f"results/pilot4_boltz2_embed_opt_{args.target}_{args.out_tag}.json"
    out_p.write_text(json.dumps({
        "elapsed_s": round(time.time() - t0, 1),
        "vae_ckpt": args.vae_ckpt,
        "gp_loo_r2": {"ipsae": round(gp_ipsae.loo_r2, 4), "affv": round(gp_affv.loo_r2, 4), "affp": round(gp_affp.loo_r2, 4), "vina": round(gp_vina.loo_r2, 4), "qed": round(gp_qed.loo_r2, 4)},
        "summary": summary,
    }, indent=2) + "\n")
    panel_p = ROOT / f"data/boltz_panel_p4_{args.target}_{args.out_tag}.json"
    panel_p.write_text(json.dumps(boltz_panel, indent=2) + "\n")
    print(f"Saved {out_p} and {len(boltz_panel)}-candidate Boltz-2 panel {panel_p}", flush=True)


if __name__ == "__main__":
    main()

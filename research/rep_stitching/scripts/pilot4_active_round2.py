"""Direction 3 (Pilot 4 Round 2): Active Closed-Loop Embedding-Space Refinement on BRD4.

Closes the active loop using ONLY the 64 zero-leakage seed anchors + 47 Round-1 Boltz-2 hits (= 111 total
Boltz-2 evaluations) embedded in frozen (Protenix Base + Boltz-2 Trunk) space + 100.00% R@1 ChemMetricSelfiesVAE-v3-Broad:
  1. Projects Round-1 Boltz-2 hits through the exact original anchor PCA + conformer-noise whiteners (zero drift).
  2. Densifies the Champion Stitcher (50/50 Noise-Whitened BlockRidge + Exact-LOO RBF Kernel Ridge) from 1,536 -> 1,583
     anchor pairs right inside the elite BRD4 binder basin.
  3. Upgrades the Differentiable RBF-GP surrogates from 64 -> 111 Boltz-2 embeddings, prioritizing AffV + ipSAE + AffP
     so Vina no longer drowns out AffV gradients.
  4. Adds a Decoded-Latent Boltz-2 GP (fitted on E_vae(x) -> AffV, ipSAE, AffP over the 111 scored hits) to score
     actually decoded molecules (zero oracle calls) and eliminate Round 1's Vina-only pre-ranking bottleneck!

Four controlled Round-2 arms (6 diverse strictly novel candidates/arm = 24 for Boltz-2):
  R2_A_linear_boltz111_gal45  : Whitened linear Boltz-2 direction on 111 seeds -> Gallery45 + LC8
  R2_B_gp_ucb111_nogal_lc16   : ZERO GALLERY! AffV-weighted GP-UCB in U-space (111 seeds) -> LC16
  R2_C_gp_ucb111_gal35_lc12   : AffV-weighted GP-UCB (111 seeds, elite stitcher) -> Gallery35 + LC12 + GP-acq ranking
  R2_D_hybrid_elite_gp_rerank : Elite-basin GP-UCB + linear Boltz-2 boost -> Latent-GP-aware LC16 (w=0.25) + GP-acq ranking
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
from dock_pilot1_vina import dock_one
from pilot1_deep_ablation import gallery_denoise
from pilot1_stitch_eval import pca_project, stats_from_noise_cov
from pilot2_hallucinate_stitch import fit_whitened_direction
from pilot4_boltz2_guided_embed_opt import DifferentiableRBFGP, decode_lc
from train_selfies_vae import SelfiesVAE, tokens_to_smiles

RDLogger.DisableLog("rdApp.*")
ROOT = Path("/work3/s224177/stitching_mol_20261219")


def build_views_with_extra(npz_main, npz_n2, npz_extra, n_mols, tr_idx, ok_mask):
    """Exact same PCA projection as build_views, plus transforming extra Round-1 hits with the frozen bases."""
    def lv(key, arr, n_lim):
        return torch.from_numpy(arr[key][:n_lim].astype(np.float32))

    s_lig = torch.cat([lv(k, npz_main, n_mols) for k in ("s_lig_mean", "s_lig_max", "s_lig_std", "s_lig_cw")], dim=1)
    s_p_raw = lv("s_pocket_flat", npz_main, n_mols)
    s_p, mu_sp, V_sp = pca_project(s_p_raw[tr_idx], s_p_raw, k=256)
    s_p, mu_sp, V_sp = s_p.float(), mu_sp.float(), V_sp.float()
    z_pl_r = torch.cat([lv("z_pocket_lig_mean", npz_main, n_mols), lv("z_pocket_lig_max", npz_main, n_mols)], dim=1)
    z_pl, mu_zpl, V_zpl = pca_project(z_pl_r[tr_idx], z_pl_r, k=256)
    z_pl, mu_zpl, V_zpl = z_pl.float(), mu_zpl.float(), V_zpl.float()
    z_ll = torch.cat([lv("z_lig_self_mean", npz_main, n_mols), lv("z_lig_self_max", npz_main, n_mols)], dim=1)
    X_all = torch.cat([s_lig, s_p, z_pl, z_ll], dim=1)

    n_noise = len(npz_n2["ok"])
    nw_idx = np.where(ok_mask[:n_noise] & npz_n2["ok"])[0]
    s_lig_n2 = torch.cat([lv(k, npz_n2, n_noise) for k in ("s_lig_mean", "s_lig_max", "s_lig_std", "s_lig_cw")], dim=1)
    s_p_n2 = (lv("s_pocket_flat", npz_n2, n_noise) - mu_sp) @ V_sp
    z_pl_n2 = (torch.cat([lv("z_pocket_lig_mean", npz_n2, n_noise), lv("z_pocket_lig_max", npz_n2, n_noise)], dim=1) - mu_zpl) @ V_zpl
    z_ll_n2 = torch.cat([lv("z_lig_self_mean", npz_n2, n_noise), lv("z_lig_self_max", npz_n2, n_noise)], dim=1)
    X_n2 = torch.cat([s_lig_n2, s_p_n2, z_pl_n2, z_ll_n2], dim=1)

    n_ex = len(npz_extra["ok"])
    s_lig_ex = torch.cat([lv(k, npz_extra, n_ex) for k in ("s_lig_mean", "s_lig_max", "s_lig_std", "s_lig_cw")], dim=1)
    s_p_ex = (lv("s_pocket_flat", npz_extra, n_ex) - mu_sp) @ V_sp
    z_pl_ex = (torch.cat([lv("z_pocket_lig_mean", npz_extra, n_ex), lv("z_pocket_lig_max", npz_extra, n_ex)], dim=1) - mu_zpl) @ V_zpl
    z_ll_ex = torch.cat([lv("z_lig_self_mean", npz_extra, n_ex), lv("z_lig_self_max", npz_extra, n_ex)], dim=1)
    X_ex = torch.cat([s_lig_ex, s_p_ex, z_pl_ex, z_ll_ex], dim=1)

    return X_all, X_all[nw_idx], X_n2[nw_idx], X_ex


def decode_lc_latent_gp(vae, vocab, tok2id, max_len, Z, gpZ_affv, gpZ_ipsae, k_samples=16, temp=0.65, gp_bonus=0.22):
    """Latent-Consistency Decoding with mild Boltz-2-latent tie-breaking (zero oracle calls!)."""
    out_smis = []
    for i in range(len(Z)):
        zi = Z[i : i + 1]
        with torch.no_grad():
            sg = tokens_to_smiles(vae.decode_greedy(zi, max_len=max_len + 2)[0].tolist(), vocab)
            ss = vae.decode_greedy(zi.repeat(k_samples, 1), max_len=max_len + 2, temperature=temp)
        cands = []
        if sg:
            mg = Chem.MolFromSmiles(sg)
            if mg is not None and mg.GetNumHeavyAtoms() >= 12:
                cands.append(Chem.MolToSmiles(mg, canonical=True))
        for j in range(k_samples):
            sc = tokens_to_smiles(ss[j].tolist(), vocab)
            mc = Chem.MolFromSmiles(sc) if sc else None
            if mc is not None and mc.GetNumHeavyAtoms() >= 12:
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
            dist = (zc - zi).norm(dim=1)
            dist_n = (dist - dist.mean()) / dist.std().clamp_min(1e-4)
            z_norm = F.normalize(zc, dim=1)
            ma, _ = gpZ_affv.predict(z_norm)
            mi, _ = gpZ_ipsae.predict(z_norm)
            score = dist_n - gp_bonus * (0.60 * ma + 0.40 * mi)
        bi = int(torch.argmin(score).item())
        out_smis.append(vc[bi])
    return out_smis


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", default="brd4")
    ap.add_argument("--vae-ckpt", default="selfies_vae_chem_v3_broad_z192.pt")
    ap.add_argument("--seed-boltz-json", default="results/boltz2_brd4_seed64.json")
    ap.add_argument("--extra-tag", default="p4r1")
    ap.add_argument("--out-tag", default="r2_v3")
    ap.add_argument("--n-per-arm", type=int, default=36)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    t0 = time.time()
    torch.set_num_threads(8)

    mols = json.loads((ROOT / "data/pilot1_molecules.json").read_text())
    refs = json.loads((ROOT / "data/reference_ligands.json").read_text())
    corpus = json.loads((ROOT / "data/vae_corpus_v3_broad.json").read_text())
    vina_rows = json.loads((ROOT / f"data/pilot1_vina_{args.target}.json").read_text())
    vina_by_idx = {r["idx"]: r for r in vina_rows}
    seed_rows = [r for r in json.loads((ROOT / args.seed_boltz_json).read_text()) if r.get("ok") and r.get("ipsae") is not None and r.get("aff_val") is not None]
    extra_mols = json.loads((ROOT / f"data/{args.target}_{args.extra_tag}_extra_mols.json").read_text())

    px_main = np.load(ROOT / f"data/protenix_base_{args.target}_main.npz")
    px_n2 = np.load(ROOT / f"data/protenix_base_{args.target}_noise2.npz")
    px_ex = np.load(ROOT / f"data/protenix_base_{args.target}_{args.extra_tag}.npz")
    bz_main = np.load(ROOT / f"data/boltz2_{args.target}_main.npz")
    bz_n2 = np.load(ROOT / f"data/boltz2_{args.target}_noise2.npz")
    bz_ex = np.load(ROOT / f"data/boltz2_{args.target}_{args.extra_tag}.npz")

    n_mols = len(mols)
    ok_both = px_main["ok"][:n_mols] & bz_main["ok"][:n_mols]
    tr_idx = np.array([i for i in range(1536) if ok_both[i]])
    tr_pos_by_idx = {int(ai): p for p, ai in enumerate(tr_idx)}
    ok_ex = px_ex["ok"] & bz_ex["ok"]
    ex_keep = [i for i in range(len(extra_mols)) if ok_ex[i]]
    print(f"Anchors={len(tr_idx)} | Seed64={len(seed_rows)} | Round-1 extra embedded ok={len(ex_keep)}/{len(extra_mols)}", flush=True)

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

    def encode_smis(smi_list):
        sfs = []
        for s in smi_list:
            try:
                sfs.append(sf.encoder(s))
            except Exception:
                sfs.append("[C]")
        return encode_sfs(sfs)

    Y_vae = encode_sfs([m["selfies"] for m in mols])
    Y_ex = encode_smis([extra_mols[i]["smiles"] for i in ex_keep])
    gal_rows = corpus["train"][:16384]
    Y_gal = encode_sfs([r[1] for r in gal_rows])
    gal_set = set(r[0] for r in gal_rows)
    st_vae = maps.Stats(Y_vae[tr_idx])

    # Project anchors + Round-1 hits into frozen conformer-noise-whitened multi-model space U!
    X_px, X_px1, X_px2, X_px_ex = build_views_with_extra(px_main, px_n2, px_ex, n_mols, tr_idx, ok_both)
    X_bz, X_bz1, X_bz2, X_bz_ex = build_views_with_extra(bz_main, bz_n2, bz_ex, n_mols, tr_idx, ok_both)
    st_px_nw = stats_from_noise_cov(X_px[tr_idx], X_px1, X_px2, eta=0.85)
    st_bz_nw = stats_from_noise_cov(X_bz[tr_idx], X_bz1, X_bz2, eta=1.00)
    W_px, _ = st_px_nw.whitener(0.10)
    W_bz, _ = st_bz_nw.whitener(0.10)

    Z_px = F.normalize(((X_px.to(maps.DT) - st_px_nw.mu) @ W_px).float(), dim=1)
    Z_bz = F.normalize(((X_bz.to(maps.DT) - st_bz_nw.mu) @ W_bz).float(), dim=1)
    Z_px_ex = F.normalize(((X_px_ex[ex_keep].to(maps.DT) - st_px_nw.mu) @ W_px).float(), dim=1)
    Z_bz_ex = F.normalize(((X_bz_ex[ex_keep].to(maps.DT) - st_bz_nw.mu) @ W_bz).float(), dim=1)

    U_all = torch.cat([Z_px, Z_bz], dim=1)
    U_tr = U_all[tr_idx]
    U_ex = torch.cat([Z_px_ex, Z_bz_ex], dim=1)
    d_px = Z_px.shape[1]

    # Elite-densified stitcher (1536 anchors + 47 Round-1 elite hits = 1583 pairs!)
    U_st = torch.cat([U_tr, U_ex], dim=0)
    Y_st = torch.cat([Y_vae[tr_idx], Y_ex], dim=0)
    M_br_nw = maps.BlockRidge([U_st[:, :d_px], U_st[:, d_px:]], Y_st, rescale=False)

    U_st_d = U_st.double()
    Y_st_d = Y_st.double()
    mu_y_d = Y_st_d.mean(0, keepdim=True)
    d2_st = torch.cdist(U_st_d, U_st_d).pow(2)
    med_d2 = float(d2_st[d2_st > 0].median().item())
    best_e, best_alpha, best_ls2 = 1e18, None, None
    for sm in (0.6, 0.8, 1.1, 1.5):
        ls2 = 2.0 * sm * sm * med_d2
        K = torch.exp(-d2_st / ls2)
        ev, Uv = torch.linalg.eigh(K)
        UtY = Uv.T @ (Y_st_d - mu_y_d)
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
        d2_q = torch.cdist(Uq.double(), U_st_d).pow(2)
        z_rbf = (torch.exp(-d2_q / best_ls2) @ best_alpha + mu_y_d).float()
        return 0.5 * z_br + 0.5 * z_rbf

    # Combine Round-0 Seed64 + Round-1 Extra Boltz-2 hits -> N=111 Boltz-2 training bank!
    seed_sub = [r for r in seed_rows if r["anchor_idx"] in tr_pos_by_idx]
    seed_pos = [tr_pos_by_idx[r["anchor_idx"]] for r in seed_sub]
    ex_sub = [extra_mols[i] for i in ex_keep]

    U_b111 = torch.cat([U_tr[seed_pos], U_ex], dim=0)
    Y_b111 = F.normalize(torch.cat([Y_vae[tr_idx[seed_pos]], Y_ex], dim=0), dim=1)
    y_ipsae = torch.tensor([r["ipsae"] for r in seed_sub] + [r["ipsae"] for r in ex_sub], dtype=torch.float32)
    y_affv = torch.tensor([-r["aff_val"] for r in seed_sub] + [-r["aff_val"] for r in ex_sub], dtype=torch.float32)
    y_affp = torch.tensor([r["aff_prob"] for r in seed_sub] + [r["aff_prob"] for r in ex_sub], dtype=torch.float32)

    # Fit Protein-Space GPs (N=111) AND Decoded-Latent GPs (N=111)!
    gp_ipsae = DifferentiableRBFGP(U_b111, y_ipsae)
    gp_affv = DifferentiableRBFGP(U_b111, y_affv)
    gp_affp = DifferentiableRBFGP(U_b111, y_affp)
    gpZ_ipsae = DifferentiableRBFGP(Y_b111, y_ipsae)
    gpZ_affv = DifferentiableRBFGP(Y_b111, y_affv)
    gpZ_affp = DifferentiableRBFGP(Y_b111, y_affp)

    vina_tr = np.array([vina_by_idx[i]["vina"] if (i in vina_by_idx and vina_by_idx[i]["ok"]) else -6.0 for i in tr_idx], dtype=np.float64)
    qed_tr = np.array([mols[i]["qed"] for i in tr_idx], dtype=np.float64)
    gp_vina = DifferentiableRBFGP(U_tr, torch.tensor(-vina_tr, dtype=torch.float32))
    gp_qed = DifferentiableRBFGP(U_tr, torch.tensor(qed_tr, dtype=torch.float32))

    print(
        f"Protein-Space GP LOO-R^2 (N={len(U_b111)}): ipSAE={gp_ipsae.loo_r2:+.3f}, -AffV={gp_affv.loo_r2:+.3f}, "
        f"AffP={gp_affp.loo_r2:+.3f}, -Vina={gp_vina.loo_r2:+.3f}, QED={gp_qed.loo_r2:+.3f}",
        flush=True,
    )
    print(
        f"Decoded-Latent GP LOO-R^2 (N={len(Y_b111)}): ipSAE={gpZ_ipsae.loo_r2:+.3f}, -AffV={gpZ_affv.loo_r2:+.3f}, AffP={gpZ_affp.loo_r2:+.3f}",
        flush=True,
    )

    zsc = lambda a: (a - a.mean()) / max(a.std(), 1e-8)
    s_boltz111 = 0.50 * zsc(y_affv.numpy()) + 0.35 * zsc(y_ipsae.numpy()) + 0.15 * zsc(y_affp.numpy())

    # --- ARM A: Whitened linear Boltz-2 direction on all 111 seeds ---
    st_u = maps.Stats(U_st)
    Ws_u, Ws_u_inv = st_u.whitener(0.10)
    Uw_st = (U_st.to(maps.DT) - st_u.mu) @ Ws_u
    med_rad = float(Uw_st.norm(dim=1).median().item())
    w_boltz111, _, _ = fit_whitened_direction(U_b111, s_boltz111, st_u, gamma=0.10, lam=0.25)

    g = torch.Generator().manual_seed(404)
    pts_A = []
    for k in range(args.n_per_arm):
        alpha = med_rad * (0.45 + 0.55 * (k / max(args.n_per_arm - 1, 1)))
        eps = torch.randn(Uw_st.shape[1], generator=g, dtype=maps.DT)
        eps = eps - (eps @ w_boltz111) * w_boltz111
        eps = eps / eps.norm().clamp_min(1e-12) * (0.42 * med_rad)
        xw = alpha * w_boltz111 + eps
        xw = xw * (med_rad / xw.norm().clamp_min(1e-12))
        pts_A.append((st_u.mu + xw @ Ws_u_inv).float())
    U_armA = torch.stack(pts_A, dim=0)

    # Precompute 8-NN manifold scale
    with torch.no_grad():
        d2_anc = torch.cdist(U_st, U_st).pow(2)
        d2_anc.fill_diagonal_(1e9)
        knn8_ref = float(d2_anc.topk(8, largest=False, dim=1).values.mean().item())

    # --- ARMS B & C: AffV-Prioritized Multi-Start Nonlinear GP-UCB in U-space (N=111) ---
    top_elites = np.argsort(-s_boltz111)[:24]
    top_affv = np.argsort(-y_affv.numpy())[:12]
    start_idx = list(top_elites) + [i for i in top_affv if i not in set(top_elites)][:12]
    while len(start_idx) < args.n_per_arm:
        start_idx.append(int(top_elites[len(start_idx) % len(top_elites)]))
    start_idx = start_idx[: args.n_per_arm]

    torch.manual_seed(2027)
    U_opt_bc = (U_b111[start_idx] + 0.035 * torch.randn_like(U_b111[start_idx])).clone().detach().requires_grad_(True)
    opt_bc = torch.optim.Adam([U_opt_bc], lr=0.014)

    for step in range(200):
        U_proj = torch.cat([F.normalize(U_opt_bc[:, :d_px], dim=1), F.normalize(U_opt_bc[:, d_px:], dim=1)], dim=1)
        m_ips, s_ips = gp_ipsae.predict(U_proj)
        m_aff, s_aff = gp_affv.predict(U_proj)
        m_prb, _ = gp_affp.predict(U_proj)
        m_vin, _ = gp_vina.predict(U_proj)
        m_qed, _ = gp_qed.predict(U_proj)

        d2_to_anc = torch.cdist(U_proj, U_st).pow(2)
        knn_d2 = d2_to_anc.topk(8, largest=False, dim=1).values.mean(dim=1)
        man_pen = F.relu(knn_d2 - 1.15 * knn8_ref).pow(2) * 8.0

        d2_self = torch.cdist(U_proj, U_proj).pow(2) + torch.eye(len(U_proj)) * 10.0
        repel = torch.exp(-d2_self / (0.25 * knn8_ref)).mean(dim=1) * 0.40

        beta_ucb = 0.22 * (1.0 - step / 200.0)
        # AffV-prioritized objective: Boltz-2 gets 0.95 total weight vs 0.08 Vina + 0.08 QED!
        obj = (
            0.50 * m_aff
            + 0.30 * m_ips
            + 0.15 * m_prb
            + 0.08 * m_vin
            + 0.08 * m_qed
            + beta_ucb * (0.60 * s_aff + 0.40 * s_ips)
            - man_pen
            - repel
        )
        opt_bc.zero_grad()
        (-obj.mean()).backward()
        opt_bc.step()

    with torch.no_grad():
        U_armBC = torch.cat([F.normalize(U_opt_bc[:, :d_px], dim=1), F.normalize(U_opt_bc[:, d_px:], dim=1)], dim=1)

    # --- ARM D: Hybrid Elite-Basin GP-UCB + Linear Boltz-2 Direction Boost ---
    # Push slightly along the whitened 111-seed linear Boltz-2 direction, then refine nonlinearly!
    w_lin_unit = F.normalize((w_boltz111 @ Ws_u_inv).float(), dim=0)
    torch.manual_seed(2028)
    U_init_d = U_b111[start_idx] + 0.18 * w_lin_unit.unsqueeze(0) + 0.03 * torch.randn_like(U_b111[start_idx])
    U_opt_d = U_init_d.clone().detach().requires_grad_(True)
    opt_d = torch.optim.Adam([U_opt_d], lr=0.012)
    for step in range(180):
        U_proj = torch.cat([F.normalize(U_opt_d[:, :d_px], dim=1), F.normalize(U_opt_d[:, d_px:], dim=1)], dim=1)
        m_ips, s_ips = gp_ipsae.predict(U_proj)
        m_aff, s_aff = gp_affv.predict(U_proj)
        m_prb, _ = gp_affp.predict(U_proj)
        m_vin, _ = gp_vina.predict(U_proj)
        m_qed, _ = gp_qed.predict(U_proj)
        lin_proj = (U_proj @ w_lin_unit)

        d2_to_anc = torch.cdist(U_proj, U_st).pow(2)
        knn_d2 = d2_to_anc.topk(8, largest=False, dim=1).values.mean(dim=1)
        man_pen = F.relu(knn_d2 - 1.18 * knn8_ref).pow(2) * 8.0
        d2_self = torch.cdist(U_proj, U_proj).pow(2) + torch.eye(len(U_proj)) * 10.0
        repel = torch.exp(-d2_self / (0.28 * knn8_ref)).mean(dim=1) * 0.45

        beta_ucb = 0.18 * (1.0 - step / 180.0)
        obj = (
            0.55 * m_aff
            + 0.30 * m_ips
            + 0.15 * m_prb
            + 0.08 * m_vin
            + 0.08 * m_qed
            + 0.30 * lin_proj
            + beta_ucb * (0.65 * s_aff + 0.35 * s_ips)
            - man_pen
            - repel
        )
        opt_d.zero_grad()
        (-obj.mean()).backward()
        opt_d.step()

    with torch.no_grad():
        U_armD = torch.cat([F.normalize(U_opt_d[:, :d_px], dim=1), F.normalize(U_opt_d[:, d_px:], dim=1)], dim=1)
        for nm, U_m in [("R2_A_linear111", U_armA), ("R2_BC_gp_ucb111", U_armBC), ("R2_D_hybrid_elite", U_armD)]:
            Up = torch.cat([F.normalize(U_m[:, :d_px], dim=1), F.normalize(U_m[:, d_px:], dim=1)], dim=1)
            mi, _ = gp_ipsae.predict(Up)
            ma, _ = gp_affv.predict(Up)
            mp, _ = gp_affp.predict(Up)
            mv, _ = gp_vina.predict(Up)
            print(
                f"  [Embed Pred {nm:20s}] pred_ipSAE={mi.mean().item()*gp_ipsae.y_std+gp_ipsae.y_mu:.3f} "
                f"pred_AffV={-(ma.mean().item()*gp_affv.y_std+gp_affv.y_mu):+.3f} "
                f"pred_AffP={mp.mean().item()*gp_affp.y_std+gp_affp.y_mu:.3f} "
                f"pred_Vina={-(mv.mean().item()*gp_vina.y_std+gp_vina.y_mu):.2f}",
                flush=True,
            )

    # Stitch & Decode all 4 arms with 100.00% R@1 ChemMetricSelfiesVAE-v3-Broad!
    Z_A = gallery_denoise(stitch_champion(U_armA), Y_gal, st_vae.mu, w=0.45, k=4, tau=0.06)
    Z_B = stitch_champion(U_armBC)
    Z_C = gallery_denoise(Z_B, Y_gal, st_vae.mu, w=0.35, k=4, tau=0.06)
    Z_D = gallery_denoise(stitch_champion(U_armD), Y_gal, st_vae.mu, w=0.25, k=4, tau=0.06)

    arms_cfg = [
        ("R2_A_linear_boltz111_gal45", U_armA, decode_lc(vae, vocab, tok2id, max_len, Z_A, k_samples=8, temp=0.60)),
        ("R2_B_gp_ucb111_nogal_lc16", U_armBC, decode_lc(vae, vocab, tok2id, max_len, Z_B, k_samples=16, temp=0.64)),
        ("R2_C_gp_ucb111_gal35_lc12", U_armBC, decode_lc(vae, vocab, tok2id, max_len, Z_C, k_samples=12, temp=0.62)),
        ("R2_D_hybrid_elite_gp_rerank", U_armD, decode_lc_latent_gp(vae, vocab, tok2id, max_len, Z_D, gpZ_affv, gpZ_ipsae, k_samples=16, temp=0.65, gp_bonus=0.22)),
    ]

    mfg = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    ref_fp = mfg.GetFingerprint(Chem.MolFromSmiles(refs[args.target]["smiles"]))
    anchor_smis = set(m["smiles"] for m in mols[:1536])
    prev_r1_smis = set(m["smiles"] for m in extra_mols)

    decoded_by_arm = {}
    unique_to_dock = {}
    for arm, U_src, smis in arms_cfg:
        Up = torch.cat([F.normalize(U_src[:, :d_px], dim=1), F.normalize(U_src[:, d_px:], dim=1)], dim=1)
        with torch.no_grad():
            u_aff, _ = gp_affv.predict(Up)
            u_ips, _ = gp_ipsae.predict(Up)
            u_prb, _ = gp_affp.predict(Up)

        rows = []
        valid_smis, valid_idx = [], []
        for idx_s, s in enumerate(smis):
            mol = Chem.MolFromSmiles(s) if s else None
            if mol is None or mol.GetNumHeavyAtoms() < 12:
                continue
            cs = Chem.MolToSmiles(mol, canonical=True)
            valid_smis.append(cs)
            valid_idx.append(idx_s)
            rows.append({
                "smiles": cs,
                "heavy_atoms": int(mol.GetNumHeavyAtoms()),
                "qed": float(QED.qed(mol)),
                "sa": float(sascorer.calculateScore(mol)),
                "ref_tan": float(DataStructs.TanimotoSimilarity(mfg.GetFingerprint(mol), ref_fp)),
                "novel_anc": cs not in anchor_smis,
                "novel_gal": cs not in gal_set,
                "novel_r1": cs not in prev_r1_smis,
                "u_pred_affv": float(-(u_aff[idx_s].item() * gp_affv.y_std + gp_affv.y_mu)),
                "u_pred_ipsae": float(u_ips[idx_s].item() * gp_ipsae.y_std + gp_ipsae.y_mu),
                "u_pred_affp": float(u_prb[idx_s].item() * gp_affp.y_std + gp_affp.y_mu),
            })
            unique_to_dock[cs] = None

        # Evaluate Decoded-Latent Boltz-2 GP on the ACTUALLY decoded molecules!
        if rows:
            Z_dec = F.normalize(encode_smis([r["smiles"] for r in rows]), dim=1)
            with torch.no_grad():
                za, _ = gpZ_affv.predict(Z_dec)
                zi, _ = gpZ_ipsae.predict(Z_dec)
                zp, _ = gpZ_affp.predict(Z_dec)
            for r, a_i, i_i, p_i in zip(rows, za.tolist(), zi.tolist(), zp.tolist()):
                r["z_pred_affv"] = float(-(a_i * gpZ_affv.y_std + gpZ_affv.y_mu))
                r["z_pred_ipsae"] = float(i_i * gpZ_ipsae.y_std + gpZ_ipsae.y_mu)
                r["z_pred_affp"] = float(p_i * gpZ_affp.y_std + gpZ_affp.y_mu)
        decoded_by_arm[arm] = rows

    smis_list = list(unique_to_dock.keys())
    print(f"\n[Pilot 4 Round 2 {args.out_tag}] Docking {len(smis_list)} unique decoded molecules across 4 arms...", flush=True)
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
        vres = list(ex.map(dock_one, [(i, s, args.target, "none") for i, s in enumerate(smis_list)], chunksize=2))
    for s, res in zip(smis_list, vres):
        unique_to_dock[s] = res["vina"] if res.get("ok") else None

    summary = {}
    boltz_panel = []
    seen_panel = set()
    print(f"\n=== PILOT 4 ROUND 2 ACTIVE CLOSED-LOOP ({args.target.upper()}, N_boltz={len(U_b111)}, {args.out_tag}) ===", flush=True)
    for arm, rows in decoded_by_arm.items():
        scored = []
        for r in rows:
            v = unique_to_dock.get(r["smiles"])
            if v is not None:
                r2 = dict(r)
                r2["vina"] = float(v)
                r2["le"] = float(-v / max(r["heavy_atoms"], 1))
                # Joint Boltz-2 GP Acquisition + Vina + QED ranking (higher = better)!
                pred_affv = 0.55 * r2["z_pred_affv"] + 0.45 * r2["u_pred_affv"]
                pred_ips = 0.55 * r2["z_pred_ipsae"] + 0.45 * r2["u_pred_ipsae"]
                pred_prb = 0.55 * r2["z_pred_affp"] + 0.45 * r2["u_pred_affp"]
                r2["acq_score"] = float(
                    -1.40 * pred_affv
                    + 2.20 * pred_ips
                    + 0.80 * pred_prb
                    - 0.25 * r2["vina"]
                    + 0.75 * r2["qed"]
                    - 0.15 * max(r2["sa"] - 4.5, 0.0)
                )
                scored.append(r2)

        vinas = [r["vina"] for r in scored]
        les = [r["le"] for r in scored]
        has = [r["heavy_atoms"] for r in scored]
        qeds = [r["qed"] for r in scored]
        sas = [r["sa"] for r in scored]
        nov = sum(1 for r in scored if r["novel_anc"] and r["novel_gal"] and r["novel_r1"]) / max(len(scored), 1) * 100.0

        novel_scored = [r for r in scored if r["novel_anc"] and r["novel_gal"] and r["novel_r1"]]
        ranked = sorted(novel_scored or scored, key=lambda x: -x["acq_score"])

        # Pick top 6 unique & diverse (pairwise Tanimoto < 0.72) per arm for full Boltz-2 scoring!
        picked = []
        picked_fps = []
        for r in ranked:
            if len(picked) >= 6:
                break
            if r["smiles"] in seen_panel:
                continue
            fp = mfg.GetFingerprint(Chem.MolFromSmiles(r["smiles"]))
            if any(DataStructs.TanimotoSimilarity(fp, pfp) >= 0.72 for pfp in picked_fps):
                continue
            seen_panel.add(r["smiles"])
            picked_fps.append(fp)
            picked.append(r)
            boltz_panel.append({
                "label": f"p4_{args.out_tag}_{arm}_{len(picked)-1}",
                "arm": arm,
                "target": args.target,
                "smiles": r["smiles"],
                "vina": r["vina"],
                "le": r["le"],
                "heavy_atoms": r["heavy_atoms"],
                "qed": r["qed"],
                "sa": r["sa"],
                "z_pred_affv": round(r["z_pred_affv"], 3),
                "z_pred_ipsae": round(r["z_pred_ipsae"], 3),
            })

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
            "top6": picked,
        }
        summary[arm] = summ
        print(
            f"  {arm:28s} | ok={summ['n_ok']:2d} uniq={summ['uniq_pct']:5.1f}% nov={summ['denovo_pct']:5.1f}% "
            f"HA={summ['ha_avg']:4.1f} | Vina={summ['vina_avg']:.3f} ({summ['vina_best']:.3f}) "
            f"| LE={summ['le_avg']:.3f} | QED={summ['qed_avg']:.3f} | SA={summ['sa_avg']:.2f} "
            f"| top6_zAffV={np.mean([p['z_pred_affv'] for p in picked]):+.3f}",
            flush=True,
        )

    out_p = ROOT / f"results/pilot4_boltz2_embed_opt_{args.target}_{args.out_tag}.json"
    out_p.write_text(json.dumps({
        "elapsed_s": round(time.time() - t0, 1),
        "vae_ckpt": args.vae_ckpt,
        "n_boltz_seeds": len(U_b111),
        "n_stitch_anchors": len(U_st),
        "gp_u_loo_r2": {"ipsae": round(gp_ipsae.loo_r2, 4), "affv": round(gp_affv.loo_r2, 4), "affp": round(gp_affp.loo_r2, 4), "vina": round(gp_vina.loo_r2, 4), "qed": round(gp_qed.loo_r2, 4)},
        "gp_z_loo_r2": {"ipsae": round(gpZ_ipsae.loo_r2, 4), "affv": round(gpZ_affv.loo_r2, 4), "affp": round(gpZ_affp.loo_r2, 4)},
        "summary": summary,
    }, indent=2) + "\n")
    panel_p = ROOT / f"data/boltz_panel_p4_{args.target}_{args.out_tag}.json"
    panel_p.write_text(json.dumps(boltz_panel, indent=2) + "\n")
    print(f"Saved {out_p} and {len(boltz_panel)}-candidate Boltz-2 panel {panel_p}", flush=True)


if __name__ == "__main__":
    main()

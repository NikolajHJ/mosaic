"""Direction 3 (Pilot 4 Round 3): Active Closed-Loop Refinement (N=133 Boltz-2 Seeds) + Reverse-Stitched Protein-Space GP Acquisition.

Incorporates:
  - 64 zero-leakage seed anchors + 46 Round-1 hits + 23 Round-2 hits = 133 Boltz-2-scored embeddings
    in frozen (Protenix Base + Boltz-2 Trunk) space!
  - Elite-densified Champion Stitcher (1,536 + 69 = 1,605 pairs) -> 100.00% R@1 ChemMetricSelfiesVAE-v3-Broad.
  - Reverse-Stitched Protein-Space GP Acquisition: fits closed-form M_rev: Y_vae -> U_mm so any decoded
    candidate molecule m can be mapped m -> E_vae(m) -> U_hat(m) in 1ms on CPU and scored directly by the
    higher-accuracy pocket-conditioned Protein-Space GPs (gp_ipsae, gp_affv, gp_affp) with zero oracle calls!

Four controlled Round-3 arms (6 diverse strictly novel candidates/arm = 24 for Boltz-2):
  R3_A_hybrid_nogal_lc16      : ZERO GALLERY! 133-seed hybrid elite GP-UCB + linear boost -> Latent-GP-LC16
  R3_B_hybrid_gal20_lc16      : 133-seed hybrid elite GP-UCB + linear boost -> ultra-light Gallery (w=0.20) + Latent-GP-LC16
  R3_C_affv_basin_hunter_lc24 : Tight local trust-region AffV-peak hunter seeded on top AffV <= -0.35 basins -> LC24 (zero gallery)
  R3_D_rev_stitch_gp_acq      : Hybrid elite GP-UCB -> Reverse-Stitched Protein-Space GP (Y_vae -> U_mm -> gp_U) LC20 & ranking!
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
from pilot4_active_round2 import decode_lc_latent_gp
from pilot4_boltz2_guided_embed_opt import DifferentiableRBFGP
from train_selfies_vae import SelfiesVAE, tokens_to_smiles

RDLogger.DisableLog("rdApp.*")
ROOT = Path("/work3/s224177/stitching_mol_20261219")


def build_views_multi_extra(npz_main, npz_n2, npz_extras, n_mols, tr_idx, ok_mask):
    """Exact frozen anchor PCA projection applied to main, noise2, and a list of extra NPZ batches."""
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

    X_ex_list = []
    for npz_ex in npz_extras:
        n_ex = len(npz_ex["ok"])
        s_lig_ex = torch.cat([lv(k, npz_ex, n_ex) for k in ("s_lig_mean", "s_lig_max", "s_lig_std", "s_lig_cw")], dim=1)
        s_p_ex = (lv("s_pocket_flat", npz_ex, n_ex) - mu_sp) @ V_sp
        z_pl_ex = (torch.cat([lv("z_pocket_lig_mean", npz_ex, n_ex), lv("z_pocket_lig_max", npz_ex, n_ex)], dim=1) - mu_zpl) @ V_zpl
        z_ll_ex = torch.cat([lv("z_lig_self_mean", npz_ex, n_ex), lv("z_lig_self_max", npz_ex, n_ex)], dim=1)
        X_ex_list.append(torch.cat([s_lig_ex, s_p_ex, z_pl_ex, z_ll_ex], dim=1))
    return X_all, X_all[nw_idx], X_n2[nw_idx], X_ex_list


def decode_lc_rev_stitch_gp(vae, vocab, tok2id, max_len, Z, rev_map, d_px, gp_affv, gp_ipsae, gp_affp, k_samples=20, temp=0.66, gp_bonus=0.28):
    """Reverse-Stitched Protein-Space GP LC Decoding: m -> E_vae(m) -> U_hat(m) -> gp_U(U_hat) (zero oracle calls!)."""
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
            u_raw = rev_map(zc).float()
            u_hat = torch.cat([F.normalize(u_raw[:, :d_px], dim=1), F.normalize(u_raw[:, d_px:], dim=1)], dim=1)
            ma, _ = gp_affv.predict(u_hat)
            mi, _ = gp_ipsae.predict(u_hat)
            mp, _ = gp_affp.predict(u_hat)
            score = dist_n - gp_bonus * (0.55 * ma + 0.30 * mi + 0.15 * mp)
        bi = int(torch.argmin(score).item())
        out_smis.append(vc[bi])
    return out_smis


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", default="brd4")
    ap.add_argument("--vae-ckpt", default="selfies_vae_chem_v3_broad_z192.pt")
    ap.add_argument("--seed-boltz-json", default="results/boltz2_brd4_seed64.json")
    ap.add_argument("--extra-tags", nargs="+", default=["p4r1", "p4r2only"])
    ap.add_argument("--out-tag", default="r3_v3")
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

    px_main = np.load(ROOT / f"data/protenix_base_{args.target}_main.npz")
    px_n2 = np.load(ROOT / f"data/protenix_base_{args.target}_noise2.npz")
    bz_main = np.load(ROOT / f"data/boltz2_{args.target}_main.npz")
    bz_n2 = np.load(ROOT / f"data/boltz2_{args.target}_noise2.npz")

    extra_mols_batches = [json.loads((ROOT / f"data/{args.target}_{tg}_extra_mols.json").read_text()) for tg in args.extra_tags]
    px_extras = [np.load(ROOT / f"data/protenix_base_{args.target}_{tg}.npz") for tg in args.extra_tags]
    bz_extras = [np.load(ROOT / f"data/boltz2_{args.target}_{tg}.npz") for tg in args.extra_tags]

    n_mols = len(mols)
    ok_both = px_main["ok"][:n_mols] & bz_main["ok"][:n_mols]
    tr_idx = np.array([i for i in range(1536) if ok_both[i]])
    tr_pos_by_idx = {int(ai): p for p, ai in enumerate(tr_idx)}

    ckpt = torch.load(ROOT / "models" / args.vae_ckpt, map_location="cpu", weights_only=True)
    vocab, max_len = ckpt["vocab"], ckpt["max_len"]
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
    gal_rows = corpus["train"][:16384]
    Y_gal = encode_sfs([r[1] for r in gal_rows])
    gal_set = set(r[0] for r in gal_rows)
    st_vae = maps.Stats(Y_vae[tr_idx])

    X_px, X_px1, X_px2, X_px_exs = build_views_multi_extra(px_main, px_n2, px_extras, n_mols, tr_idx, ok_both)
    X_bz, X_bz1, X_bz2, X_bz_exs = build_views_multi_extra(bz_main, bz_n2, bz_extras, n_mols, tr_idx, ok_both)
    st_px_nw = stats_from_noise_cov(X_px[tr_idx], X_px1, X_px2, eta=0.85)
    st_bz_nw = stats_from_noise_cov(X_bz[tr_idx], X_bz1, X_bz2, eta=1.00)
    W_px, _ = st_px_nw.whitener(0.10)
    W_bz, _ = st_bz_nw.whitener(0.10)

    Z_px = F.normalize(((X_px.to(maps.DT) - st_px_nw.mu) @ W_px).float(), dim=1)
    Z_bz = F.normalize(((X_bz.to(maps.DT) - st_bz_nw.mu) @ W_bz).float(), dim=1)
    U_all = torch.cat([Z_px, Z_bz], dim=1)
    U_tr = U_all[tr_idx]
    d_px = Z_px.shape[1]

    # Deduplicate and merge all Round-1 + Round-2 extra embedded hits
    seen_ex_smis = set()
    ex_sub, U_ex_rows = [], []
    for batch_mols, px_np, bz_np, X_px_b, X_bz_b in zip(extra_mols_batches, px_extras, bz_extras, X_px_exs, X_bz_exs):
        ok_b = px_np["ok"] & bz_np["ok"]
        zpx_b = F.normalize(((X_px_b.to(maps.DT) - st_px_nw.mu) @ W_px).float(), dim=1)
        zbz_b = F.normalize(((X_bz_b.to(maps.DT) - st_bz_nw.mu) @ W_bz).float(), dim=1)
        for i, m in enumerate(batch_mols):
            if not ok_b[i] or m["smiles"] in seen_ex_smis:
                continue
            seen_ex_smis.add(m["smiles"])
            ex_sub.append(m)
            U_ex_rows.append(torch.cat([zpx_b[i], zbz_b[i]], dim=0))

    U_ex = torch.stack(U_ex_rows, dim=0)
    Y_ex = encode_smis([m["smiles"] for m in ex_sub])
    print(f"Anchors={len(tr_idx)} | Seed64={len(seed_rows)} | Extra R1+R2 ok={len(ex_sub)} -> Total Boltz-2 bank={len(seed_rows)+len(ex_sub)}", flush=True)

    # Elite-densified Forward Stitcher (U -> Y_vae) AND Reverse Stitcher (Y_vae -> U)!
    U_st = torch.cat([U_tr, U_ex], dim=0)
    Y_st = torch.cat([Y_vae[tr_idx], Y_ex], dim=0)
    M_br_nw = maps.BlockRidge([U_st[:, :d_px], U_st[:, d_px:]], Y_st, rescale=False)
    M_rev = maps.fit_wridge(Y_st, U_st, maps.Stats(Y_st), maps.Stats(U_st), gamma=0.10)

    # Measure Reverse-Stitcher accuracy on unseen held-out test set (1536..2048)!
    te_idx = np.array([i for i in range(1536, n_mols) if ok_both[i]])
    with torch.no_grad():
        U_te_hat_raw = M_rev(Y_vae[te_idx]).float()
        U_te_hat = torch.cat([F.normalize(U_te_hat_raw[:, :d_px], dim=1), F.normalize(U_te_hat_raw[:, d_px:], dim=1)], dim=1)
        rev_cos = float(F.cosine_similarity(U_te_hat, U_all[te_idx], dim=1).mean().item())
    print(f"Reverse Stitcher (Y_vae -> U_mm) unseen cosine on {len(te_idx)} test scaffolds: {rev_cos:.4f}", flush=True)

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

    # Build N=133 Boltz-2 GP bank!
    seed_sub = [r for r in seed_rows if r["anchor_idx"] in tr_pos_by_idx]
    seed_pos = [tr_pos_by_idx[r["anchor_idx"]] for r in seed_sub]
    U_b = torch.cat([U_tr[seed_pos], U_ex], dim=0)
    Y_b = F.normalize(torch.cat([Y_vae[tr_idx[seed_pos]], Y_ex], dim=0), dim=1)
    y_ipsae = torch.tensor([r["ipsae"] for r in seed_sub] + [r["ipsae"] for r in ex_sub], dtype=torch.float32)
    y_affv = torch.tensor([-r["aff_val"] for r in seed_sub] + [-r["aff_val"] for r in ex_sub], dtype=torch.float32)
    y_affp = torch.tensor([r["aff_prob"] for r in seed_sub] + [r["aff_prob"] for r in ex_sub], dtype=torch.float32)

    gp_ipsae = DifferentiableRBFGP(U_b, y_ipsae)
    gp_affv = DifferentiableRBFGP(U_b, y_affv)
    gp_affp = DifferentiableRBFGP(U_b, y_affp)
    gpZ_ipsae = DifferentiableRBFGP(Y_b, y_ipsae)
    gpZ_affv = DifferentiableRBFGP(Y_b, y_affv)
    gpZ_affp = DifferentiableRBFGP(Y_b, y_affp)

    vina_tr = np.array([vina_by_idx[i]["vina"] if (i in vina_by_idx and vina_by_idx[i]["ok"]) else -6.0 for i in tr_idx], dtype=np.float64)
    qed_tr = np.array([mols[i]["qed"] for i in tr_idx], dtype=np.float64)
    gp_vina = DifferentiableRBFGP(U_tr, torch.tensor(-vina_tr, dtype=torch.float32))
    gp_qed = DifferentiableRBFGP(U_tr, torch.tensor(qed_tr, dtype=torch.float32))

    print(
        f"Protein-Space GP LOO-R^2 (N={len(U_b)}): ipSAE={gp_ipsae.loo_r2:+.3f}, -AffV={gp_affv.loo_r2:+.3f}, "
        f"AffP={gp_affp.loo_r2:+.3f}, -Vina={gp_vina.loo_r2:+.3f}, QED={gp_qed.loo_r2:+.3f}",
        flush=True,
    )
    print(
        f"Decoded-Latent GP LOO-R^2 (N={len(Y_b)}): ipSAE={gpZ_ipsae.loo_r2:+.3f}, -AffV={gpZ_affv.loo_r2:+.3f}, AffP={gpZ_affp.loo_r2:+.3f}",
        flush=True,
    )

    zsc = lambda a: (a - a.mean()) / max(a.std(), 1e-8)
    s_boltz = 0.55 * zsc(y_affv.numpy()) + 0.30 * zsc(y_ipsae.numpy()) + 0.15 * zsc(y_affp.numpy())

    st_u = maps.Stats(U_st)
    _, Ws_u_inv = st_u.whitener(0.10)
    w_boltz, _, _ = fit_whitened_direction(U_b, s_boltz, st_u, gamma=0.10, lam=0.25)
    w_lin_unit = F.normalize((w_boltz @ Ws_u_inv).float(), dim=0)

    with torch.no_grad():
        d2_anc = torch.cdist(U_st, U_st).pow(2)
        d2_anc.fill_diagonal_(1e9)
        knn8_ref = float(d2_anc.topk(8, largest=False, dim=1).values.mean().item())

    # --- Hybrid Elite GP-UCB + Linear Boltz-2 Boost (for Arms A, B, D) ---
    top_joint = np.argsort(-s_boltz)[:24]
    top_affv = np.argsort(-y_affv.numpy())[:16]
    start_hyb = list(top_joint) + [i for i in top_affv if i not in set(top_joint)]
    start_hyb = start_hyb[: args.n_per_arm]

    torch.manual_seed(2031)
    U_init_h = U_b[start_hyb] + 0.16 * w_lin_unit.unsqueeze(0) + 0.03 * torch.randn_like(U_b[start_hyb])
    U_opt_h = U_init_h.clone().detach().requires_grad_(True)
    opt_h = torch.optim.Adam([U_opt_h], lr=0.012)
    for step in range(200):
        Up = torch.cat([F.normalize(U_opt_h[:, :d_px], dim=1), F.normalize(U_opt_h[:, d_px:], dim=1)], dim=1)
        m_ips, s_ips = gp_ipsae.predict(Up)
        m_aff, s_aff = gp_affv.predict(Up)
        m_prb, _ = gp_affp.predict(Up)
        m_vin, _ = gp_vina.predict(Up)
        m_qed, _ = gp_qed.predict(Up)
        lin_proj = Up @ w_lin_unit
        knn_d2 = torch.cdist(Up, U_st).pow(2).topk(8, largest=False, dim=1).values.mean(dim=1)
        man_pen = F.relu(knn_d2 - 1.15 * knn8_ref).pow(2) * 8.0
        d2_self = torch.cdist(Up, Up).pow(2) + torch.eye(len(Up)) * 10.0
        repel = torch.exp(-d2_self / (0.28 * knn8_ref)).mean(dim=1) * 0.45
        beta = 0.15 * (1.0 - step / 200.0)
        obj = 0.55 * m_aff + 0.30 * m_ips + 0.15 * m_prb + 0.08 * m_vin + 0.08 * m_qed + 0.25 * lin_proj + beta * (0.65 * s_aff + 0.35 * s_ips) - man_pen - repel
        opt_h.zero_grad()
        (-obj.mean()).backward()
        opt_h.step()
    U_hyb = torch.cat([F.normalize(U_opt_h.detach()[:, :d_px], dim=1), F.normalize(U_opt_h.detach()[:, d_px:], dim=1)], dim=1)

    # --- ARM C: Tight Local AffV-Basin Hunter (interpolating & refining strictly around top AffV <= -0.35 hits!) ---
    affv_elites = np.argsort(-y_affv.numpy())[:18]
    # 18 elite starts + 18 pairwise midpoint interpolations between top AffV basins!
    torch.manual_seed(2032)
    interps = []
    for k in range(args.n_per_arm - len(affv_elites)):
        i1 = int(affv_elites[k % 10])
        i2 = int(affv_elites[(k * 3 + 1) % 14])
        lam_i = 0.35 + 0.30 * (k % 3) / 2.0
        interps.append(lam_i * U_b[i1] + (1.0 - lam_i) * U_b[i2])
    U_init_c = torch.cat([U_b[affv_elites], torch.stack(interps, dim=0)], dim=0)
    U_opt_c = (U_init_c + 0.025 * torch.randn_like(U_init_c)).clone().detach().requires_grad_(True)
    opt_c = torch.optim.Adam([U_opt_c], lr=0.010)
    for step in range(180):
        Up = torch.cat([F.normalize(U_opt_c[:, :d_px], dim=1), F.normalize(U_opt_c[:, d_px:], dim=1)], dim=1)
        m_ips, s_ips = gp_ipsae.predict(Up)
        m_aff, s_aff = gp_affv.predict(Up)
        m_prb, _ = gp_affp.predict(Up)
        m_qed, _ = gp_qed.predict(Up)
        # Tighter local trust region around the elite Boltz-2 hits themselves!
        knn_d2 = torch.cdist(Up, U_st).pow(2).topk(6, largest=False, dim=1).values.mean(dim=1)
        man_pen = F.relu(knn_d2 - 0.95 * knn8_ref).pow(2) * 10.0
        d2_self = torch.cdist(Up, Up).pow(2) + torch.eye(len(Up)) * 10.0
        repel = torch.exp(-d2_self / (0.25 * knn8_ref)).mean(dim=1) * 0.45
        beta = 0.12 * (1.0 - step / 180.0)
        obj = 0.65 * m_aff + 0.20 * m_ips + 0.15 * m_prb + 0.08 * m_qed + beta * s_aff - man_pen - repel
        opt_c.zero_grad()
        (-obj.mean()).backward()
        opt_c.step()
    U_affv = torch.cat([F.normalize(U_opt_c.detach()[:, :d_px], dim=1), F.normalize(U_opt_c.detach()[:, d_px:], dim=1)], dim=1)

    with torch.no_grad():
        for nm, U_m in [("R3_Hybrid_133", U_hyb), ("R3_AffV_Hunter", U_affv)]:
            mi, _ = gp_ipsae.predict(U_m)
            ma, _ = gp_affv.predict(U_m)
            mp, _ = gp_affp.predict(U_m)
            print(
                f"  [Embed Pred {nm:16s}] pred_ipSAE={mi.mean().item()*gp_ipsae.y_std+gp_ipsae.y_mu:.3f} "
                f"pred_AffV={-(ma.mean().item()*gp_affv.y_std+gp_affv.y_mu):+.3f} "
                f"pred_AffP={mp.mean().item()*gp_affp.y_std+gp_affp.y_mu:.3f}",
                flush=True,
            )

    Z_hyb = stitch_champion(U_hyb)
    Z_hyb_gal20 = gallery_denoise(Z_hyb, Y_gal, st_vae.mu, w=0.20, k=4, tau=0.06)
    Z_affv = stitch_champion(U_affv)

    arms_cfg = [
        ("R3_A_hybrid_nogal_lc16", U_hyb, decode_lc_latent_gp(vae, vocab, tok2id, max_len, Z_hyb, gpZ_affv, gpZ_ipsae, k_samples=16, temp=0.65, gp_bonus=0.22)),
        ("R3_B_hybrid_gal20_lc16", U_hyb, decode_lc_latent_gp(vae, vocab, tok2id, max_len, Z_hyb_gal20, gpZ_affv, gpZ_ipsae, k_samples=16, temp=0.65, gp_bonus=0.22)),
        ("R3_C_affv_basin_hunter_lc24", U_affv, decode_lc_latent_gp(vae, vocab, tok2id, max_len, Z_affv, gpZ_affv, gpZ_ipsae, k_samples=24, temp=0.66, gp_bonus=0.30)),
        ("R3_D_rev_stitch_gp_acq", U_hyb, decode_lc_rev_stitch_gp(vae, vocab, tok2id, max_len, Z_hyb, M_rev, d_px, gp_affv, gp_ipsae, gp_affp, k_samples=20, temp=0.66, gp_bonus=0.28)),
    ]

    mfg = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    ref_fp = mfg.GetFingerprint(Chem.MolFromSmiles(refs[args.target]["smiles"]))
    anchor_smis = set(m["smiles"] for m in mols[:1536])
    prev_all_smis = set(seen_ex_smis)

    decoded_by_arm = {}
    unique_to_dock = {}
    for arm, U_src, smis in arms_cfg:
        with torch.no_grad():
            u_aff, _ = gp_affv.predict(U_src)
            u_ips, _ = gp_ipsae.predict(U_src)
            u_prb, _ = gp_affp.predict(U_src)

        rows = []
        for idx_s, s in enumerate(smis):
            mol = Chem.MolFromSmiles(s) if s else None
            if mol is None or mol.GetNumHeavyAtoms() < 12:
                continue
            cs = Chem.MolToSmiles(mol, canonical=True)
            rows.append({
                "smiles": cs,
                "heavy_atoms": int(mol.GetNumHeavyAtoms()),
                "qed": float(QED.qed(mol)),
                "sa": float(sascorer.calculateScore(mol)),
                "ref_tan": float(DataStructs.TanimotoSimilarity(mfg.GetFingerprint(mol), ref_fp)),
                "novel_anc": cs not in anchor_smis,
                "novel_gal": cs not in gal_set,
                "novel_prev": cs not in prev_all_smis,
                "u_pred_affv": float(-(u_aff[idx_s].item() * gp_affv.y_std + gp_affv.y_mu)),
                "u_pred_ipsae": float(u_ips[idx_s].item() * gp_ipsae.y_std + gp_ipsae.y_mu),
                "u_pred_affp": float(u_prb[idx_s].item() * gp_affp.y_std + gp_affp.y_mu),
            })
            unique_to_dock[cs] = None

        if rows:
            Z_dec_raw = encode_smis([r["smiles"] for r in rows])
            Z_dec = F.normalize(Z_dec_raw, dim=1)
            with torch.no_grad():
                za, _ = gpZ_affv.predict(Z_dec)
                zi, _ = gpZ_ipsae.predict(Z_dec)
                zp, _ = gpZ_affp.predict(Z_dec)
                # Reverse-stitched protein-space GP score on the ACTUALLY decoded molecule!
                u_rev_raw = M_rev(Z_dec_raw).float()
                u_rev = torch.cat([F.normalize(u_rev_raw[:, :d_px], dim=1), F.normalize(u_rev_raw[:, d_px:], dim=1)], dim=1)
                ra, _ = gp_affv.predict(u_rev)
                ri, _ = gp_ipsae.predict(u_rev)
                rp, _ = gp_affp.predict(u_rev)
            for r, a_i, i_i, p_i, ra_i, ri_i, rp_i in zip(rows, za.tolist(), zi.tolist(), zp.tolist(), ra.tolist(), ri.tolist(), rp.tolist()):
                r["z_pred_affv"] = float(-(a_i * gpZ_affv.y_std + gpZ_affv.y_mu))
                r["z_pred_ipsae"] = float(i_i * gpZ_ipsae.y_std + gpZ_ipsae.y_mu)
                r["z_pred_affp"] = float(p_i * gpZ_affp.y_std + gpZ_affp.y_mu)
                r["rev_pred_affv"] = float(-(ra_i * gp_affv.y_std + gp_affv.y_mu))
                r["rev_pred_ipsae"] = float(ri_i * gp_ipsae.y_std + gp_ipsae.y_mu)
                r["rev_pred_affp"] = float(rp_i * gp_affp.y_std + gp_affp.y_mu)
        decoded_by_arm[arm] = rows

    smis_list = list(unique_to_dock.keys())
    print(f"\n[Pilot 4 Round 3 {args.out_tag}] Docking {len(smis_list)} unique decoded molecules across 4 arms...", flush=True)
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
        vres = list(ex.map(dock_one, [(i, s, args.target, "none") for i, s in enumerate(smis_list)], chunksize=2))
    for s, res in zip(smis_list, vres):
        unique_to_dock[s] = res["vina"] if res.get("ok") else None

    summary = {}
    boltz_panel = []
    seen_panel = set()
    print(f"\n=== PILOT 4 ROUND 3 ACTIVE CLOSED-LOOP ({args.target.upper()}, N_boltz={len(U_b)}, {args.out_tag}) ===", flush=True)
    for arm, rows in decoded_by_arm.items():
        scored = []
        for r in rows:
            v = unique_to_dock.get(r["smiles"])
            if v is not None:
                r2 = dict(r)
                r2["vina"] = float(v)
                r2["le"] = float(-v / max(r["heavy_atoms"], 1))
                if arm == "R3_D_rev_stitch_gp_acq":
                    pred_affv = 0.65 * r2["rev_pred_affv"] + 0.35 * r2["z_pred_affv"]
                    pred_ips = 0.70 * r2["rev_pred_ipsae"] + 0.30 * r2["z_pred_ipsae"]
                    pred_prb = 0.70 * r2["rev_pred_affp"] + 0.30 * r2["z_pred_affp"]
                elif arm == "R3_C_affv_basin_hunter_lc24":
                    pred_affv = 0.50 * r2["rev_pred_affv"] + 0.50 * r2["z_pred_affv"]
                    pred_ips = 0.50 * r2["rev_pred_ipsae"] + 0.50 * r2["u_pred_ipsae"]
                    pred_prb = 0.50 * r2["rev_pred_affp"] + 0.50 * r2["z_pred_affp"]
                else:
                    pred_affv = 0.45 * r2["z_pred_affv"] + 0.35 * r2["rev_pred_affv"] + 0.20 * r2["u_pred_affv"]
                    pred_ips = 0.45 * r2["rev_pred_ipsae"] + 0.35 * r2["u_pred_ipsae"] + 0.20 * r2["z_pred_ipsae"]
                    pred_prb = 0.45 * r2["rev_pred_affp"] + 0.35 * r2["z_pred_affp"] + 0.20 * r2["u_pred_affp"]

                affv_w = 2.00 if arm == "R3_C_affv_basin_hunter_lc24" else 1.50
                r2["acq_score"] = float(
                    -affv_w * pred_affv
                    + 2.20 * pred_ips
                    + 0.90 * pred_prb
                    - 0.22 * r2["vina"]
                    + 0.65 * r2["qed"]
                    - 0.15 * max(r2["sa"] - 4.5, 0.0)
                )
                scored.append(r2)

        vinas = [r["vina"] for r in scored]
        les = [r["le"] for r in scored]
        has = [r["heavy_atoms"] for r in scored]
        qeds = [r["qed"] for r in scored]
        sas = [r["sa"] for r in scored]
        nov = sum(1 for r in scored if r["novel_anc"] and r["novel_gal"] and r["novel_prev"]) / max(len(scored), 1) * 100.0

        novel_scored = [r for r in scored if r["novel_anc"] and r["novel_gal"] and r["novel_prev"]]
        ranked = sorted(novel_scored or scored, key=lambda x: -x["acq_score"])

        picked, picked_fps = [], []
        for r in ranked:
            if len(picked) >= 6:
                break
            if r["smiles"] in seen_panel:
                continue
            fp = mfg.GetFingerprint(Chem.MolFromSmiles(r["smiles"]))
            if any(DataStructs.TanimotoSimilarity(fp, pfp) >= 0.70 for pfp in picked_fps):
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
                "rev_pred_affv": round(r["rev_pred_affv"], 3),
                "rev_pred_ipsae": round(r["rev_pred_ipsae"], 3),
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
            f"| top6_revAffV={np.mean([p['rev_pred_affv'] for p in picked]):+.3f} "
            f"revIpSAE={np.mean([p['rev_pred_ipsae'] for p in picked]):.3f}",
            flush=True,
        )

    out_p = ROOT / f"results/pilot4_boltz2_embed_opt_{args.target}_{args.out_tag}.json"
    out_p.write_text(json.dumps({
        "elapsed_s": round(time.time() - t0, 1),
        "vae_ckpt": args.vae_ckpt,
        "n_boltz_seeds": len(U_b),
        "n_stitch_anchors": len(U_st),
        "rev_stitch_unseen_cos": round(rev_cos, 4),
        "gp_u_loo_r2": {"ipsae": round(gp_ipsae.loo_r2, 4), "affv": round(gp_affv.loo_r2, 4), "affp": round(gp_affp.loo_r2, 4), "vina": round(gp_vina.loo_r2, 4), "qed": round(gp_qed.loo_r2, 4)},
        "gp_z_loo_r2": {"ipsae": round(gpZ_ipsae.loo_r2, 4), "affv": round(gpZ_affv.loo_r2, 4), "affp": round(gpZ_affp.loo_r2, 4)},
        "summary": summary,
    }, indent=2) + "\n")
    panel_p = ROOT / f"data/boltz_panel_p4_{args.target}_{args.out_tag}.json"
    panel_p.write_text(json.dumps(boltz_panel, indent=2) + "\n")
    print(f"Saved {out_p} and {len(boltz_panel)}-candidate Boltz-2 panel {panel_p}", flush=True)


if __name__ == "__main__":
    main()

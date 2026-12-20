"""Pilot 5: Direct Z-Space Pullback Optimization (opt Z -> M_rev -> gp_U), Multi-Temp LC64 & Archive-Repelled Multi-Basin Search on BRD4.

Addresses the two key findings from Pilot 4 Round 3-4 (where R3_A hit AffV=-1.603 zero-gallery and R4 converged):
  1. Forward-stitching variance loss: optimizing u in U-space and projecting z = M_fwd(u) loses (1 - FVE) = 58% of variance.
     Pullback optimization instead optimizes z DIRECTLY on the valid VAE-v3-Broad latent manifold by backpropagating through
     the closed-form differentiable reverse stitcher u_hat(z) = normalize(M_rev(z)) into the pocket-conditioned Protein-Space
     GPs (gp_affv, gp_ipsae, gp_affp; N=168 Boltz-2 seeds: 64 seeds + 104 R1-R4 hits!).
  2. Multi-basin diversity collapse: Round 4 collapsed onto the same tetrahydrocarbazole scaffold. We introduce:
     (a) Multi-Temperature LC48/LC64 decoding across T = [0.55, 0.72, 0.90, 1.08] with strict exclusion of all previously
         scored SMILES; and
     (b) Archive-Repelled Multi-Basin Search enforcing Tanimoto < 0.50 to our previous best scaffold to discover brand-new
         independent sub-nanomolar BRD4 chemotypes!

Four controlled ZERO-GALLERY arms (6 diverse strictly novel candidates/arm = 24 for Boltz-2):
  P5_A_pullback_z_revstitch    : Direct Z-space pullback through M_rev -> gp_U + Multi-Temp LC48 (zero gallery!)
  P5_B_pullback_dual_uz        : Dual Z-space pullback (gp_U(M_rev(z)) + gp_Z(z)) + Multi-Temp LC48 (zero gallery!)
  P5_C_archive_repelled_novel  : Archive-repelled multi-basin search forced to Tanimoto < 0.50 from R3 champion chemotype!
  P5_D_jq1_precision_lc64      : Tight local pullback around top AffV <= -1.0 basins + Multi-Temp LC64 targeting AffV < -1.885!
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
from pilot1_stitch_eval import stats_from_noise_cov
from pilot4_active_round3 import build_views_multi_extra
from pilot4_boltz2_guided_embed_opt import DifferentiableRBFGP
from train_selfies_vae import SelfiesVAE, tokens_to_smiles

RDLogger.DisableLog("rdApp.*")
ROOT = Path("/work3/s224177/stitching_mol_20261219")


def fit_differentiable_rev_bridge(Y_tr: torch.Tensor, U_tr: torch.Tensor, gamma: float = 0.10):
    """Fits closed-form whitened Ridge M_rev: Z_vae -> U_mm as an explicit differentiable linear layer (A, b)."""
    M_rev = maps.fit_wridge(Y_tr, U_tr, maps.Stats(Y_tr), maps.Stats(U_tr), gamma=gamma)
    # Extract exact affine matrix A and intercept b: M_rev(z) = z @ A + b
    with torch.no_grad():
        d_in = Y_tr.shape[1]
        b = M_rev(torch.zeros(1, d_in)).float()  # [1, D_u]
        eye = torch.eye(d_in)
        A = M_rev(eye).float() - b  # [d_in, D_u]
    return A, b


def decode_multitemp_lc(
    vae, vocab, tok2id, max_len, Z, A_rev, b_rev, d_px, gp_affv, gp_ipsae, gp_affp, gpZ_affv,
    exclude_smis: set, temps=(0.55, 0.72, 0.90, 1.08), k_per_temp=12, gp_bonus=0.45,
):
    """Multi-temperature zero-oracle LC decoding with reverse-stitched GP tie-breaking & strict novelty exclusion."""
    out_smis = []
    for i in range(len(Z)):
        zi = Z[i : i + 1]
        cands = []
        with torch.no_grad():
            sg = tokens_to_smiles(vae.decode_greedy(zi, max_len=max_len + 2)[0].tolist(), vocab)
            if sg:
                mg = Chem.MolFromSmiles(sg)
                if mg is not None and mg.GetNumHeavyAtoms() >= 14:
                    cands.append(Chem.MolToSmiles(mg, canonical=True))
            for temp in temps:
                ss = vae.decode_greedy(zi.repeat(k_per_temp, 1), max_len=max_len + 2, temperature=temp)
                for j in range(k_per_temp):
                    sc = tokens_to_smiles(ss[j].tolist(), vocab)
                    mc = Chem.MolFromSmiles(sc) if sc else None
                    if mc is not None and mc.GetNumHeavyAtoms() >= 14:
                        cands.append(Chem.MolToSmiles(mc, canonical=True))
        # Deduplicate and strictly filter previously evaluated SMILES!
        cands = [c for c in dict.fromkeys(cands) if c not in exclude_smis]
        if not cands:
            continue
        enc_sfs, vc = [], []
        for cs in cands:
            try:
                enc_sfs.append(sf.encoder(cs))
                vc.append(cs)
            except Exception:
                pass
        if not enc_sfs:
            continue
        xt = safe_encode_selfies(enc_sfs, tok2id, max_len)
        with torch.no_grad():
            zc, _ = vae.encode(xt.long())
            dist = (zc - zi).norm(dim=1)
            dist_n = (dist - dist.mean()) / dist.std().clamp_min(1e-4)
            u_raw = zc @ A_rev + b_rev
            u_hat = torch.cat([F.normalize(u_raw[:, :d_px], dim=1), F.normalize(u_raw[:, d_px:], dim=1)], dim=1)
            ma, _ = gp_affv.predict(u_hat)
            mi, _ = gp_ipsae.predict(u_hat)
            mp, _ = gp_affp.predict(u_hat)
            mza, _ = gpZ_affv.predict(F.normalize(zc, dim=1))
            # Joint latent-consistency + reverse-stitched Boltz-2 GP score
            score = dist_n - gp_bonus * (0.45 * ma + 0.25 * mza + 0.20 * mi + 0.10 * mp)
        # Return top 2 distinct novel molecules per trajectory to boost diversity!
        order = torch.argsort(score).tolist()
        for bi in order[:2]:
            out_smis.append((vc[bi], float(ma[bi].item()), float(mi[bi].item()), float(mp[bi].item()), float(mza[bi].item())))
    return out_smis


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", default="brd4")
    ap.add_argument("--extra-tags", nargs="+", default=["p4r1", "p4r2only", "p4r3only"])
    ap.add_argument("--out-tag", default="p5_v3")
    ap.add_argument("--vae-ckpt", default="selfies_vae_chem_v3_broad_z192.pt")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    t0 = time.time()
    torch.set_num_threads(8)

    mols = json.loads((ROOT / "data/pilot1_molecules.json").read_text())
    refs = json.loads((ROOT / "data/reference_ligands.json").read_text())
    corpus = json.loads((ROOT / "data/vae_corpus_v3_broad.json").read_text())
    vina_rows = json.loads((ROOT / f"data/pilot1_vina_{args.target}.json").read_text())
    vina_by_idx = {r["idx"]: r for r in vina_rows}
    seed_rows = [r for r in json.loads((ROOT / f"results/boltz2_{args.target}_seed64.json").read_text()) if r.get("ok") and r.get("ipsae") is not None and r.get("aff_val") is not None]

    px_main = np.load(ROOT / f"data/protenix_base_{args.target}_main.npz")
    px_n2 = np.load(ROOT / f"data/protenix_base_{args.target}_noise2.npz")
    bz_main = np.load(ROOT / f"data/boltz2_{args.target}_main.npz")
    bz_n2 = np.load(ROOT / f"data/boltz2_{args.target}_noise2.npz")

    extra_mols_batches = [json.loads((ROOT / f"data/{args.target}_{tg}_extra_mols.json").read_text()) for tg in args.extra_tags]
    px_extras = [np.load(ROOT / f"data/protenix_base_{args.target}_{tg}.npz") for tg in args.extra_tags]
    bz_extras = [np.load(ROOT / f"data/boltz2_{args.target}_{tg}.npz") for tg in args.extra_tags]

    # Also collect all R4 Boltz-2 SMILES into exclude_smis so EVERY Pilot 5 hit is 100% strictly unseen!
    r4_p = ROOT / f"results/boltz2_p4_{args.target}_r4_v3.json"
    r4_smis = set(r["smiles"] for r in json.loads(r4_p.read_text()) if r.get("smiles")) if r4_p.exists() else set()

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
    gal_set = set(r[0] for r in corpus["train"][:16384])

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
    U_st = torch.cat([U_tr, U_ex], dim=0)
    Y_st = torch.cat([Y_vae[tr_idx], Y_ex], dim=0)

    # Fit Differentiable Reverse Bridge A_rev, b_rev: Z_vae -> U_mm!
    A_rev, b_rev = fit_differentiable_rev_bridge(Y_st, U_st, gamma=0.10)

    # Build N=157 Boltz-2 GP bank in BOTH U-space AND Z-space!
    seed_sub = [r for r in seed_rows if r["anchor_idx"] in tr_pos_by_idx]
    seed_pos = [tr_pos_by_idx[r["anchor_idx"]] for r in seed_sub]
    U_b = torch.cat([U_tr[seed_pos], U_ex], dim=0)
    Y_b_raw = torch.cat([Y_vae[tr_idx[seed_pos]], Y_ex], dim=0)
    Y_b = F.normalize(Y_b_raw, dim=1)
    y_ipsae = torch.tensor([r["ipsae"] for r in seed_sub] + [r["ipsae"] for r in ex_sub], dtype=torch.float32)
    y_affv = torch.tensor([-r["aff_val"] for r in seed_sub] + [-r["aff_val"] for r in ex_sub], dtype=torch.float32)
    y_affp = torch.tensor([r["aff_prob"] for r in seed_sub] + [r["aff_prob"] for r in ex_sub], dtype=torch.float32)
    all_b_smis = [mols[r["anchor_idx"]]["smiles"] for r in seed_sub] + [m["smiles"] for m in ex_sub]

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
        f"Pilot 5 BRD4 (N_boltz={len(U_b)}): U-GP ipSAE={gp_ipsae.loo_r2:+.3f}, -AffV={gp_affv.loo_r2:+.3f}, AffP={gp_affp.loo_r2:+.3f} | "
        f"Z-GP -AffV={gpZ_affv.loo_r2:+.3f}, AffP={gpZ_affp.loo_r2:+.3f}",
        flush=True,
    )

    # Precompute Z-manifold 8-NN scale so direct Z-space pullback stays strictly on the valid VAE manifold!
    with torch.no_grad():
        d2_z_anc = torch.cdist(Y_st, Y_st).pow(2)
        d2_z_anc.fill_diagonal_(1e9)
        knn8_z_ref = float(d2_z_anc.topk(8, largest=False, dim=1).values.mean().item())
        z_norm_med = float(Y_st.norm(dim=1).median().item())

    zsc = lambda a: (a - a.mean()) / max(a.std(), 1e-8)
    s_joint = 0.55 * zsc(y_affv.numpy()) + 0.30 * zsc(y_ipsae.numpy()) + 0.15 * zsc(y_affp.numpy())

    mfg = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    # Identify our R3 champion scaffold (AffV=-1.603) so Arm C can explicitly hunt orthogonal chemotypes!
    best_i = int(np.argmax(y_affv.numpy()))
    champ_smi = all_b_smis[best_i]
    champ_fp = mfg.GetFingerprint(Chem.MolFromSmiles(champ_smi))
    print(f"Previous champion (AffV={-y_affv[best_i].item():+.3f}): {champ_smi}", flush=True)

    def pullback_opt(Z_init, steps=220, lr=0.04, w_u_aff=0.55, w_u_ips=0.28, w_u_prb=0.12, w_z_aff=0.0, w_z_ips=0.0,
                     repel_archive_Z=None, repel_w=0.0, trust_mult=1.15, seed=2040):
        torch.manual_seed(seed)
        Z_opt = (Z_init + 0.18 * torch.randn_like(Z_init)).clone().detach().requires_grad_(True)
        opt = torch.optim.Adam([Z_opt], lr=lr)
        for step in range(steps):
            # Differentiable pullback: z -> u_hat = block_normalize(z @ A_rev + b_rev) -> gp_U(u_hat)!
            u_raw = Z_opt @ A_rev + b_rev
            u_hat = torch.cat([F.normalize(u_raw[:, :d_px], dim=1), F.normalize(u_raw[:, d_px:], dim=1)], dim=1)
            ma, sa = gp_affv.predict(u_hat)
            mi, si = gp_ipsae.predict(u_hat)
            mp, _ = gp_affp.predict(u_hat)
            mv, _ = gp_vina.predict(u_hat)
            mq, _ = gp_qed.predict(u_hat)

            obj = w_u_aff * ma + w_u_ips * mi + w_u_prb * mp + 0.06 * mv + 0.08 * mq
            if w_z_aff > 0 or w_z_ips > 0:
                zn = F.normalize(Z_opt, dim=1)
                mza, sza = gpZ_affv.predict(zn)
                mzi, _ = gpZ_ipsae.predict(zn)
                obj = obj + w_z_aff * mza + w_z_ips * mzi

            beta = 0.18 * (1.0 - step / steps)
            obj = obj + beta * (0.65 * sa + 0.35 * si)

            # Stay on the valid VAE-v3-Broad latent manifold!
            knn_z = torch.cdist(Z_opt, Y_st).pow(2).topk(8, largest=False, dim=1).values.mean(dim=1)
            man_pen = F.relu(knn_z - trust_mult * knn8_z_ref).pow(2) * 0.15
            norm_pen = F.relu(Z_opt.norm(dim=1) - 1.25 * z_norm_med).pow(2) * 0.50

            # Inter-trajectory repulsion in Z-space
            d2_self = torch.cdist(Z_opt, Z_opt).pow(2) + torch.eye(len(Z_opt)) * 1e4
            repel = torch.exp(-d2_self / (0.35 * knn8_z_ref)).mean(dim=1) * 0.60

            # Optional Archive Repulsion in Z-space (force discovery of brand-new chemotype basins!)
            if repel_archive_Z is not None and repel_w > 0:
                d2_arch = torch.cdist(Z_opt, repel_archive_Z).pow(2)
                arch_pen = torch.exp(-d2_arch / (0.55 * knn8_z_ref)).max(dim=1).values * repel_w
            else:
                arch_pen = 0.0

            loss = -(obj - man_pen - norm_pen - repel - arch_pen).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        return Z_opt.detach()

    # Diverse elite starts (24 trajectories per arm)
    top_joint = np.argsort(-s_joint)[:24]
    top_affv = np.argsort(-y_affv.numpy())[:12]

    # Arm A: Pure Pullback Z -> M_rev -> gp_U!
    Z_A = pullback_opt(Y_b_raw[top_joint], w_u_aff=0.55, w_u_ips=0.28, w_u_prb=0.12, w_z_aff=0.0, w_z_ips=0.0, seed=501)

    # Arm B: Dual Pullback (gp_U(M_rev(z)) + gp_Z(z))!
    Z_B = pullback_opt(Y_b_raw[top_joint], w_u_aff=0.45, w_u_ips=0.25, w_u_prb=0.10, w_z_aff=0.35, w_z_ips=0.10, seed=502)

    # Arm C: Archive-Repelled Multi-Basin (starts from non-champion-family diverse hits, repelled from champion family!)
    b_fps = [mfg.GetFingerprint(Chem.MolFromSmiles(s)) for s in all_b_smis]
    non_champ_idx = [i for i in np.argsort(-s_joint) if DataStructs.TanimotoSimilarity(b_fps[i], champ_fp) < 0.45][:24]
    champ_family_idx = [i for i in range(len(all_b_smis)) if DataStructs.TanimotoSimilarity(b_fps[i], champ_fp) >= 0.45]
    Z_champ_arch = Y_b_raw[champ_family_idx]
    Z_C = pullback_opt(
        Y_b_raw[non_champ_idx], w_u_aff=0.55, w_u_ips=0.30, w_u_prb=0.15, w_z_aff=0.20,
        repel_archive_Z=Z_champ_arch, repel_w=2.5, trust_mult=1.25, seed=503,
    )

    # Arm D: JQ1-Beating Precision Local Pullback around top 12 AffV <= -1.0 basins + pairwise midpoints!
    interps = []
    for k in range(12):
        i1 = int(top_affv[k % 8])
        i2 = int(top_affv[(k * 3 + 1) % 12])
        interps.append(0.55 * Y_b_raw[i1] + 0.45 * Y_b_raw[i2])
    Z_init_D = torch.cat([Y_b_raw[top_affv], torch.stack(interps, dim=0)], dim=0)
    Z_D = pullback_opt(Z_init_D, steps=160, lr=0.025, w_u_aff=0.65, w_u_ips=0.22, w_u_prb=0.13, w_z_aff=0.35, trust_mult=0.95, seed=504)

    for nm, Zm in [("P5_A_pullback_z", Z_A), ("P5_B_pullback_dual", Z_B), ("P5_C_multibasin", Z_C), ("P5_D_jq1_hunter", Z_D)]:
        with torch.no_grad():
            ur = Zm @ A_rev + b_rev
            uh = torch.cat([F.normalize(ur[:, :d_px], dim=1), F.normalize(ur[:, d_px:], dim=1)], dim=1)
            ma, _ = gp_affv.predict(uh)
            mi, _ = gp_ipsae.predict(uh)
            mp, _ = gp_affp.predict(uh)
            print(
                f"  [Pullback Pred {nm:18s}] pred_AffV={-(ma.mean().item()*gp_affv.y_std+gp_affv.y_mu):+.3f} "
                f"pred_ipSAE={mi.mean().item()*gp_ipsae.y_std+gp_ipsae.y_mu:.3f} "
                f"pred_AffP={mp.mean().item()*gp_affp.y_std+gp_affp.y_mu:.3f}",
                flush=True,
            )

    anchor_smis = set(m["smiles"] for m in mols[:1536])
    exclude_all = anchor_smis | gal_set | seen_ex_smis | r4_smis
    print(f"Strictly excluding {len(exclude_all)} prior SMILES (anchors + gallery + R1-R4) -> 100% novel search!", flush=True)

    arms_raw = {
        "P5_A_pullback_z_revstitch": decode_multitemp_lc(vae, vocab, tok2id, max_len, Z_A, A_rev, b_rev, d_px, gp_affv, gp_ipsae, gp_affp, gpZ_affv, exclude_all, k_per_temp=12),
        "P5_B_pullback_dual_uz": decode_multitemp_lc(vae, vocab, tok2id, max_len, Z_B, A_rev, b_rev, d_px, gp_affv, gp_ipsae, gp_affp, gpZ_affv, exclude_all, k_per_temp=12),
        "P5_C_archive_repelled_novel": decode_multitemp_lc(vae, vocab, tok2id, max_len, Z_C, A_rev, b_rev, d_px, gp_affv, gp_ipsae, gp_affp, gpZ_affv, exclude_all, temps=(0.60, 0.78, 0.96, 1.12), k_per_temp=12),
        "P5_D_jq1_precision_lc64": decode_multitemp_lc(vae, vocab, tok2id, max_len, Z_D, A_rev, b_rev, d_px, gp_affv, gp_ipsae, gp_affp, gpZ_affv, exclude_all, temps=(0.50, 0.66, 0.84, 1.05), k_per_temp=16, gp_bonus=0.55),
    }

    ref_fp = mfg.GetFingerprint(Chem.MolFromSmiles(refs[args.target]["smiles"]))
    decoded_by_arm = {}
    unique_to_dock = {}
    for arm, items in arms_raw.items():
        rows, seen_a = [], set()
        for cs, ma_n, mi_n, mp_n, mza_n in items:
            if cs in seen_a:
                continue
            mol = Chem.MolFromSmiles(cs)
            if mol is None or mol.GetNumHeavyAtoms() < 14:
                continue
            fp = mfg.GetFingerprint(mol)
            sim_champ = float(DataStructs.TanimotoSimilarity(fp, champ_fp))
            if arm == "P5_C_archive_repelled_novel" and sim_champ >= 0.50:
                continue  # Enforce strictly distinct chemotype family!
            seen_a.add(cs)
            rows.append({
                "smiles": cs,
                "heavy_atoms": int(mol.GetNumHeavyAtoms()),
                "qed": float(QED.qed(mol)),
                "sa": float(sascorer.calculateScore(mol)),
                "ref_tan": float(DataStructs.TanimotoSimilarity(fp, ref_fp)),
                "sim_to_r3_champ": round(sim_champ, 3),
                "rev_pred_affv": float(-(ma_n * gp_affv.y_std + gp_affv.y_mu)),
                "rev_pred_ipsae": float(mi_n * gp_ipsae.y_std + gp_ipsae.y_mu),
                "rev_pred_affp": float(mp_n * gp_affp.y_std + gp_affp.y_mu),
                "z_pred_affv": float(-(mza_n * gpZ_affv.y_std + gpZ_affv.y_mu)),
            })
            unique_to_dock[cs] = None
        decoded_by_arm[arm] = rows

    smis_list = list(unique_to_dock.keys())
    print(f"\n[Pilot 5 {args.out_tag}] Docking {len(smis_list)} strictly novel decoded molecules across 4 ZERO-GALLERY arms...", flush=True)
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
        vres = list(ex.map(dock_one, [(i, s, args.target, "none") for i, s in enumerate(smis_list)], chunksize=2))
    for s, res in zip(smis_list, vres):
        unique_to_dock[s] = res["vina"] if res.get("ok") else None

    summary = {}
    boltz_panel = []
    seen_panel = set()
    print(f"\n=== PILOT 5: PULLBACK Z-OPT & MULTI-BASIN ZERO-GALLERY ({args.target.upper()}, N_boltz={len(U_b)}) ===", flush=True)
    for arm, rows in decoded_by_arm.items():
        scored = []
        for r in rows:
            v = unique_to_dock.get(r["smiles"])
            if v is not None:
                r2 = dict(r)
                r2["vina"] = float(v)
                r2["le"] = float(-v / max(r["heavy_atoms"], 1))
                pred_affv = 0.60 * r2["rev_pred_affv"] + 0.40 * r2["z_pred_affv"]
                r2["acq_score"] = float(
                    -1.80 * pred_affv
                    + 2.00 * r2["rev_pred_ipsae"]
                    + 0.90 * r2["rev_pred_affp"]
                    - 0.20 * r2["vina"]
                    + 0.60 * r2["qed"]
                    - 0.15 * max(r2["sa"] - 4.5, 0.0)
                )
                scored.append(r2)
        ranked = sorted(scored, key=lambda x: -x["acq_score"])
        picked, picked_fps = [], []
        sim_thresh = 0.65 if arm == "P5_C_archive_repelled_novel" else 0.72
        for r in ranked:
            if len(picked) >= 6:
                break
            if r["smiles"] in seen_panel:
                continue
            fp = mfg.GetFingerprint(Chem.MolFromSmiles(r["smiles"]))
            if any(DataStructs.TanimotoSimilarity(fp, pfp) >= sim_thresh for pfp in picked_fps):
                continue
            seen_panel.add(r["smiles"])
            picked_fps.append(fp)
            picked.append(r)
            boltz_panel.append({
                "label": f"{args.out_tag}_{arm}_{len(picked)-1}",
                "arm": arm,
                "target": args.target,
                "smiles": r["smiles"],
                "vina": r["vina"],
                "le": r["le"],
                "heavy_atoms": r["heavy_atoms"],
                "qed": r["qed"],
                "sa": r["sa"],
                "sim_to_r3_champ": r["sim_to_r3_champ"],
                "rev_pred_affv": round(r["rev_pred_affv"], 3),
                "rev_pred_ipsae": round(r["rev_pred_ipsae"], 3),
            })

        vinas = [r["vina"] for r in scored]
        qeds = [r["qed"] for r in scored]
        sas = [r["sa"] for r in scored]
        summ = {
            "n_novel_ok": len(scored),
            "vina_avg": round(float(np.mean(vinas)), 3) if vinas else None,
            "vina_best": round(float(np.min(vinas)), 3) if vinas else None,
            "qed_avg": round(float(np.mean(qeds)), 3) if qeds else None,
            "sa_avg": round(float(np.mean(sas)), 2) if sas else None,
            "top6_sim_champ_avg": round(float(np.mean([p["sim_to_r3_champ"] for p in picked])), 3) if picked else None,
            "top6": picked,
        }
        summary[arm] = summ
        print(
            f"  {arm:28s} | novel_ok={summ['n_novel_ok']:2d} | Vina={summ['vina_avg']:.3f} ({summ['vina_best']:.3f}) "
            f"| QED={summ['qed_avg']:.3f} | SA={summ['sa_avg']:.2f} | simR3={summ['top6_sim_champ_avg']:.2f} "
            f"| top6_revAffV={np.mean([p['rev_pred_affv'] for p in picked]):+.3f}",
            flush=True,
        )

    out_p = ROOT / f"results/pilot5_pullback_multibasin_{args.target}_{args.out_tag}.json"
    out_p.write_text(json.dumps({
        "elapsed_s": round(time.time() - t0, 1),
        "n_boltz_seeds": len(U_b),
        "summary": summary,
    }, indent=2) + "\n")
    panel_p = ROOT / f"data/boltz_panel_{args.out_tag}_{args.target}.json"
    panel_p.write_text(json.dumps(boltz_panel, indent=2) + "\n")
    print(f"Saved {out_p} and {len(boltz_panel)}-candidate Boltz-2 panel {panel_p}", flush=True)


if __name__ == "__main__":
    main()

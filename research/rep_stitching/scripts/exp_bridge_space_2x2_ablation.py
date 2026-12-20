"""Unbiased 2x2 Controlled Ablation: Optimization Space (NW vs Raw) x Stitching Bridge (NW-BlockRidge vs Plain Ridge vs RelRep).

Directly tests the overnight review agent's claims inside the FULL closed-loop Pilot 4 protocol
(VAE-v3-Broad, zero-gallery LC16, BRD4 N=157 Boltz-2 seeds & 2P15 N=112 Boltz-2 seeds, n=8 blind-selected
strictly novel candidates per arm -> REAL GPU Boltz-2 + REAL GNINA CNN + REAL Protenix Base evaluation):

  Arm A (NW space  -> NW-BlockRidge)     : irp_keyswap linear baseline
  Arm B (NW space  -> NW-BlockRidge+RBF) : irp_keyswap hybrid champion
  Arm C (Raw space -> NW-BlockRidge)     : Decoupled 2x2 control (Raw GP-UCB pushed through exact NW whitener -> NW-BlockRidge!)
  Arm D (Raw space -> Plain Ridge)       : Exact-LOO Ridge in balanced z-scored Raw space
  Arm E (Raw space -> RelRep + Ridge)    : Moschella et al. (ICLR 2023) Cosine Relative Reps + exact-LOO Ridge

Also logs:
  1. Exact GP LOO-R2 in NW vs Raw space at BOTH N=64 (Round 1) and N=full (157 BRD4 / 112 2P15).
  2. Low-anchor (N=256) vs Full-anchor (N=1,536) unseen scaffold alignment & zero-gallery DecTan for all bridges.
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
from diag2b_anchor_selection_fve_vs_binders import fit_rbf_callable
from dock_pilot1_vina import dock_one
from pilot1_multitarget_v3_eval import eval_greedy_decode
from pilot1_stitch_eval import stats_from_noise_cov
from pilot12_boltz2_multimodel_cpu import eval_pred
from pilot4_boltz2_guided_embed_opt import DifferentiableRBFGP, decode_lc
from pilot5_pullback_multibasin import build_views_multi_extra
from train_selfies_vae import SelfiesVAE

RDLogger.DisableLog("rdApp.*")
ROOT = Path("/work3/s224177/stitching_mol_20261219")


def zscore_fit_apply(X_tr, X_all):
    mu = X_tr.mean(0, keepdim=True)
    sd = X_tr.std(0, keepdim=True).clamp_min(1e-5)
    return (X_all - mu) / sd, mu, sd


def fit_relative_reps(X_tr, Y_tr):
    """Moschella et al. (ICLR 2023) Cosine Relative Representations + exact-LOO Ridge."""
    mu = X_tr.double().mean(0, keepdim=True)
    An = F.normalize(X_tr.double() - mu, dim=1)
    R_tr = An @ An.T
    M = maps.fit_ridge(R_tr, Y_tr.double())

    def fn(Xq):
        Rq = F.normalize(Xq.double() - mu, dim=1) @ An.T
        return M(Rq).float()

    return fn


def run_gp_ucb_full(
    U_tr,
    U_boltz,
    y_ipsae,
    y_affv,
    y_affp,
    vina_tr,
    qed_tr,
    s_trunk,
    block_split,
    n_starts=32,
    steps=180,
):
    """Identical Boltz-2-guided RBF-GP-UCB gradient ascent in any multi-model embedding space."""
    def proj(U):
        return torch.cat([F.normalize(U[:, :block_split], dim=1), F.normalize(U[:, block_split:], dim=1)], dim=1)

    U_tr_p = proj(U_tr.float())
    U_b_p = proj(U_boltz.float())

    gp_ipsae = DifferentiableRBFGP(U_b_p, y_ipsae)
    gp_affv = DifferentiableRBFGP(U_b_p, y_affv)
    gp_affp = DifferentiableRBFGP(U_b_p, y_affp)
    gp_vina = DifferentiableRBFGP(U_tr_p, torch.tensor(-vina_tr, dtype=torch.float32))
    gp_qed = DifferentiableRBFGP(U_tr_p, torch.tensor(qed_tr, dtype=torch.float32))

    zsc = lambda a: (a - a.mean()) / max(a.std(), 1e-8)
    s_boltz = 0.40 * zsc(y_ipsae.numpy()) + 0.45 * zsc(y_affv.numpy()) + 0.15 * zsc(y_affp.numpy())
    n_b_starts = min(20, n_starts // 2 + 4, len(U_b_p))
    n_t_starts = n_starts - n_b_starts
    start_vecs = torch.cat([
        U_b_p[np.argsort(-s_boltz)[:n_b_starts]],
        U_tr_p[np.argsort(-s_trunk)[:n_t_starts]],
    ], dim=0)

    torch.manual_seed(2026)
    U_opt = (start_vecs + 0.03 * torch.randn_like(start_vecs)).clone().detach().requires_grad_(True)
    opt = torch.optim.Adam([U_opt], lr=0.015)

    U_man = torch.cat([U_tr_p, U_b_p], dim=0)
    with torch.no_grad():
        d2_anc = torch.cdist(U_tr_p, U_tr_p).pow(2)
        d2_anc.fill_diagonal_(1e9)
        knn8_ref = float(d2_anc.topk(8, largest=False, dim=1).values.mean().item())

    for step in range(steps):
        U_p = proj(U_opt)
        m_ips, s_ips = gp_ipsae.predict(U_p)
        m_aff, s_aff = gp_affv.predict(U_p)
        m_prb, _ = gp_affp.predict(U_p)
        m_vin, _ = gp_vina.predict(U_p)
        m_qed, _ = gp_qed.predict(U_p)

        d2_to_man = torch.cdist(U_p, U_man).pow(2)
        knn_d2 = d2_to_man.topk(8, largest=False, dim=1).values.mean(dim=1)
        man_pen = F.relu(knn_d2 - 1.15 * knn8_ref).pow(2) * 8.0

        d2_self = torch.cdist(U_p, U_p).pow(2) + torch.eye(len(U_p)) * 10.0
        repel = torch.exp(-d2_self / (0.25 * knn8_ref)).mean(dim=1) * 0.35

        beta_ucb = 0.25 * (1.0 - step / float(steps))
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
        U_final = proj(U_opt)
    return U_final, {
        "gp_loo_ipsae": round(gp_ipsae.loo_r2, 3),
        "gp_loo_affv": round(gp_affv.loo_r2, 3),
        "gp_loo_affp": round(gp_affp.loo_r2, 3),
        "gp_loo_vina": round(gp_vina.loo_r2, 3),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--targets", nargs="+", default=["brd4", "2p15"])
    ap.add_argument("--n-panel-per-arm", type=int, default=8)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    t0 = time.time()
    torch.set_num_threads(8)
    mols = json.loads((ROOT / "data/pilot1_molecules.json").read_text())
    refs = json.loads((ROOT / "data/reference_ligands.json").read_text())
    corpus = json.loads((ROOT / "data/vae_corpus_v3_broad.json").read_text())
    n_mols = len(mols)
    mfg = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)

    ckpt = torch.load(ROOT / "models/selfies_vae_chem_v3_broad_z192.pt", map_location="cpu", weights_only=True)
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

    extra_tags_by_tgt = {
        "brd4": ["p4r1", "p4r2only", "p4r3only"],
        "2p15": ["p4r1", "p4r2only"],
    }

    all_summaries = {}
    for tgt in args.targets:
        print(f"\n==================== 2x2 ABLATION: {tgt.upper()} ====================", flush=True)
        px_main = np.load(ROOT / f"data/protenix_base_{tgt}_main.npz")
        px_n2 = np.load(ROOT / f"data/protenix_base_{tgt}_noise2.npz")
        bz_main = np.load(ROOT / f"data/boltz2_{tgt}_main.npz")
        bz_n2 = np.load(ROOT / f"data/boltz2_{tgt}_noise2.npz")
        vina_rows = json.loads((ROOT / f"data/pilot1_vina_{tgt}.json").read_text())
        vina_by_idx = {r["idx"]: r for r in vina_rows}
        seed_rows = [
            r for r in json.loads((ROOT / f"results/boltz2_{tgt}_seed64.json").read_text())
            if r.get("ok") and r.get("ipsae") is not None and r.get("aff_val") is not None
        ]

        ex_tags = extra_tags_by_tgt.get(tgt, [])
        extra_mols_batches = [json.loads((ROOT / f"data/{tgt}_{tg}_extra_mols.json").read_text()) for tg in ex_tags]
        px_extras = [np.load(ROOT / f"data/protenix_base_{tgt}_{tg}.npz") for tg in ex_tags]
        bz_extras = [np.load(ROOT / f"data/boltz2_{tgt}_{tg}.npz") for tg in ex_tags]

        ok = px_main["ok"][:n_mols] & bz_main["ok"][:n_mols]
        tr_idx = np.array([i for i in range(1536) if ok[i]])
        te_idx = np.array([i for i in range(1536, n_mols) if ok[i]])
        tr_pos_by_idx = {int(ai): p for p, ai in enumerate(tr_idx)}
        gt_te_smis = [mols[i]["smiles"] for i in te_idx]

        # Build exact raw multi-view features for Pilot 1 + all multi-round embedded hits
        X_px, X_px1, X_px2, X_px_exs = build_views_multi_extra(px_main, px_n2, px_extras, n_mols, tr_idx, ok)
        X_bz, X_bz1, X_bz2, X_bz_exs = build_views_multi_extra(bz_main, bz_n2, bz_extras, n_mols, tr_idx, ok)
        d_px = X_px.shape[1]
        d_bz = X_bz.shape[1]

        # 1) Balanced z-scored Raw space (exact match to review agent)
        X_px_z, mu_px_z, sd_px_z = zscore_fit_apply(X_px[tr_idx], X_px)
        X_bz_z, mu_bz_z, sd_bz_z = zscore_fit_apply(X_bz[tr_idx], X_bz)
        X_mm_raw = torch.cat([X_px_z / (d_px ** 0.5), X_bz_z / (d_bz ** 0.5)], dim=1)

        # 2) irp_keyswap Conformer-Noise-Whitened (NW) space
        st_px_nw = stats_from_noise_cov(X_px[tr_idx], X_px1, X_px2, eta=0.85)
        W_px_nw, _ = st_px_nw.whitener(0.10)
        Z_px_nw = F.normalize(((X_px.to(maps.DT) - st_px_nw.mu) @ W_px_nw).float(), dim=1)

        st_bz_nw = stats_from_noise_cov(X_bz[tr_idx], X_bz1, X_bz2, eta=1.00)
        W_bz_nw, _ = st_bz_nw.whitener(0.10)
        Z_bz_nw = F.normalize(((X_bz.to(maps.DT) - st_bz_nw.mu) @ W_bz_nw).float(), dim=1)
        U_mm_nw = torch.cat([Z_px_nw, Z_bz_nw], dim=1)

        # --- PART A: Low-anchor (N=256) vs Full-anchor (N=1,536) Alignment Check ---
        align_bench = {}
        for n_anc in (256, len(tr_idx)):
            sub = tr_idx[:n_anc]
            mu_y = Y_vae[sub].mean(0, keepdim=True)
            # Refit NW on sub? Keep exact sub fit for fair N=256 test
            if n_anc < len(tr_idx):
                sub_px_z, mpx_s, spx_s = zscore_fit_apply(X_px[sub], X_px)
                sub_bz_z, mbz_s, sbz_s = zscore_fit_apply(X_bz[sub], X_bz)
                X_mm_s = torch.cat([sub_px_z / (d_px ** 0.5), sub_bz_z / (d_bz ** 0.5)], dim=1)
                st_p_s = stats_from_noise_cov(X_px[sub], X_px1, X_px2, eta=0.85)
                Wp_s, _ = st_p_s.whitener(0.10)
                Zp_s = F.normalize(((X_px.to(maps.DT) - st_p_s.mu) @ Wp_s).float(), dim=1)
                st_b_s = stats_from_noise_cov(X_bz[sub], X_bz1, X_bz2, eta=1.00)
                Wb_s, _ = st_b_s.whitener(0.10)
                Zb_s = F.normalize(((X_bz.to(maps.DT) - st_b_s.mu) @ Wb_s).float(), dim=1)
                U_nw_s = torch.cat([Zp_s, Zb_s], dim=1)
            else:
                X_mm_s, Zp_s, Zb_s, U_nw_s = X_mm_raw, Z_px_nw, Z_bz_nw, U_mm_nw

            m_br = maps.BlockRidge([Zp_s[sub], Zb_s[sub]], Y_vae[sub], rescale=False)
            fn_rbf = fit_rbf_callable(U_nw_s[sub], Y_vae[sub])
            m_pr = maps.fit_ridge(X_mm_s[sub], Y_vae[sub])
            fn_rr = fit_relative_reps(X_mm_s[sub], Y_vae[sub])

            preds = {
                "nw_blockridge": m_br([Zp_s[te_idx], Zb_s[te_idx]]).float(),
                "nw_br_rbf": 0.5 * m_br([Zp_s[te_idx], Zb_s[te_idx]]).float() + 0.5 * fn_rbf(U_nw_s[te_idx]),
                "plain_ridge": m_pr(X_mm_s[te_idx]).float(),
                "relrep_ridge": fn_rr(X_mm_s[te_idx]),
            }
            align_bench[f"N{n_anc}"] = {}
            for k, yh in preds.items():
                ep = eval_pred(yh, Y_vae[te_idx], mu_y)
                dc = eval_greedy_decode(vae, vocab, max_len, yh, gt_te_smis, mfg)
                align_bench[f"N{n_anc}"][k] = {**ep, **dc}
                print(
                    f"  [Align N={n_anc:4d} | {k:14s}] R@1={ep['r1']:6.2f}% FVE={ep['fve']:+.4f} "
                    f"DecTan={dc['dec_tan_mean']:.4f} Exact={dc['exact_n']}/{len(te_idx)}",
                    flush=True,
                )

        # --- Collect Full Closed-Loop Boltz-2 Seed Bank (N=157 BRD4 / N=112 2P15) in BOTH spaces ---
        seen_ex = set()
        ex_sub, U_ex_nw_rows, X_ex_raw_rows = [], [], []
        for batch_mols, px_np, bz_np, X_px_b, X_bz_b in zip(extra_mols_batches, px_extras, bz_extras, X_px_exs, X_bz_exs):
            ok_b = px_np["ok"] & bz_np["ok"]
            zpx_b = F.normalize(((X_px_b.to(maps.DT) - st_px_nw.mu) @ W_px_nw).float(), dim=1)
            zbz_b = F.normalize(((X_bz_b.to(maps.DT) - st_bz_nw.mu) @ W_bz_nw).float(), dim=1)
            xpx_z_b = (X_px_b - mu_px_z) / sd_px_z / (d_px ** 0.5)
            xbz_z_b = (X_bz_b - mu_bz_z) / sd_bz_z / (d_bz ** 0.5)
            for i, m in enumerate(batch_mols):
                if not ok_b[i] or m["smiles"] in seen_ex:
                    continue
                seen_ex.add(m["smiles"])
                ex_sub.append(m)
                U_ex_nw_rows.append(torch.cat([zpx_b[i], zbz_b[i]], dim=0))
                X_ex_raw_rows.append(torch.cat([xpx_z_b[i], xbz_z_b[i]], dim=0))

        U_ex_nw = torch.stack(U_ex_nw_rows, dim=0)
        X_ex_raw = torch.stack(X_ex_raw_rows, dim=0)
        Y_ex = encode_smis([m["smiles"] for m in ex_sub])

        # Augment stitchers with ALL tr_idx + embedded multi-round hits (identical anchor set for ALL 5 arms!)
        U_st_nw = torch.cat([U_mm_nw[tr_idx], U_ex_nw], dim=0)
        X_st_raw = torch.cat([X_mm_raw[tr_idx], X_ex_raw], dim=0)
        Y_st = torch.cat([Y_vae[tr_idx], Y_ex], dim=0)

        M_nw_br = maps.BlockRidge([U_st_nw[:, :d_px], U_st_nw[:, d_px:]], Y_st, rescale=False)
        fn_nw_rbf = fit_rbf_callable(U_st_nw, Y_st)
        M_raw_ridge = maps.fit_ridge(X_st_raw, Y_st)
        fn_relrep = fit_relative_reps(X_st_raw, Y_st)

        seed_sub = [r for r in seed_rows if r["anchor_idx"] in tr_pos_by_idx]
        seed_pos = [tr_pos_by_idx[r["anchor_idx"]] for r in seed_sub]

        U_b64_nw = U_mm_nw[tr_idx[seed_pos]]
        X_b64_raw = X_mm_raw[tr_idx[seed_pos]]
        y64_ips = torch.tensor([r["ipsae"] for r in seed_sub], dtype=torch.float32)
        y64_affv = torch.tensor([-r["aff_val"] for r in seed_sub], dtype=torch.float32)
        y64_affp = torch.tensor([r["aff_prob"] for r in seed_sub], dtype=torch.float32)

        # Log N=64 GP LOO-R2 diagnostic
        proj_fn = lambda U: torch.cat([F.normalize(U[:, :d_px], dim=1), F.normalize(U[:, d_px:], dim=1)], dim=1)
        gp64_nw = {
            "ipsae": round(DifferentiableRBFGP(proj_fn(U_b64_nw), y64_ips).loo_r2, 3),
            "affv": round(DifferentiableRBFGP(proj_fn(U_b64_nw), y64_affv).loo_r2, 3),
            "affp": round(DifferentiableRBFGP(proj_fn(U_b64_nw), y64_affp).loo_r2, 3),
        }
        gp64_raw = {
            "ipsae": round(DifferentiableRBFGP(proj_fn(X_b64_raw), y64_ips).loo_r2, 3),
            "affv": round(DifferentiableRBFGP(proj_fn(X_b64_raw), y64_affv).loo_r2, 3),
            "affp": round(DifferentiableRBFGP(proj_fn(X_b64_raw), y64_affp).loo_r2, 3),
        }

        U_bfull_nw = torch.cat([U_b64_nw, U_ex_nw], dim=0)
        X_bfull_raw = torch.cat([X_b64_raw, X_ex_raw], dim=0)
        y_ipsae = torch.tensor([r["ipsae"] for r in seed_sub] + [r["ipsae"] for r in ex_sub], dtype=torch.float32)
        y_affv = torch.tensor([-r["aff_val"] for r in seed_sub] + [-r["aff_val"] for r in ex_sub], dtype=torch.float32)
        y_affp = torch.tensor([r["aff_prob"] for r in seed_sub] + [r["aff_prob"] for r in ex_sub], dtype=torch.float32)

        vina_tr = np.array([vina_by_idx[i]["vina"] if (i in vina_by_idx and vina_by_idx[i]["ok"]) else -6.0 for i in tr_idx], dtype=np.float64)
        qed_tr = np.array([mols[i]["qed"] for i in tr_idx], dtype=np.float64)
        sa_tr = np.array([sascorer.calculateScore(Chem.MolFromSmiles(mols[i]["smiles"])) for i in tr_idx], dtype=np.float64)
        px_c_tr = px_main["contact_prob"][tr_idx].astype(np.float64)
        zsc = lambda a: (a - a.mean()) / max(a.std(), 1e-8)
        s_trunk = 0.30 * zsc(px_c_tr) + 0.40 * zsc(-vina_tr) + 0.20 * zsc(qed_tr) + 0.10 * zsc(-sa_tr)

        # --- PART B: Matched GP-UCB in NW space and Raw space (full N=157 / N=112 seeds!) ---
        U_opt_nw, gpfull_nw = run_gp_ucb_full(
            U_mm_nw[tr_idx], U_bfull_nw, y_ipsae, y_affv, y_affp, vina_tr, qed_tr, s_trunk,
            block_split=d_px, n_starts=32, steps=180,
        )
        U_opt_raw_n, gpfull_raw = run_gp_ucb_full(
            X_mm_raw[tr_idx], X_bfull_raw, y_ipsae, y_affv, y_affp, vina_tr, qed_tr, s_trunk,
            block_split=d_px, n_starts=32, steps=180,
        )
        med_px_raw = float(X_mm_raw[tr_idx, :d_px].norm(dim=1).median().item())
        med_bz_raw = float(X_mm_raw[tr_idx, d_px:].norm(dim=1).median().item())
        U_opt_raw = torch.cat([U_opt_raw_n[:, :d_px] * med_px_raw, U_opt_raw_n[:, d_px:] * med_bz_raw], dim=1)

        # Exact closed-form pushforward of Raw-space optima U_opt_raw -> NW space for Arm C (2x2 decoupled control!)
        X_px_from_raw = U_opt_raw[:, :d_px] * (d_px ** 0.5) * sd_px_z + mu_px_z
        X_bz_from_raw = U_opt_raw[:, d_px:] * (d_bz ** 0.5) * sd_bz_z + mu_bz_z
        Z_px_from_raw_nw = F.normalize(((X_px_from_raw.to(maps.DT) - st_px_nw.mu) @ W_px_nw).float(), dim=1)
        Z_bz_from_raw_nw = F.normalize(((X_bz_from_raw.to(maps.DT) - st_bz_nw.mu) @ W_bz_nw).float(), dim=1)

        print(f"  GP LOO-R2 N=64      | NW={gp64_nw} | Raw={gp64_raw}", flush=True)
        print(f"  GP LOO-R2 N={len(U_bfull_nw):3d}     | NW={gpfull_nw} | Raw={gpfull_raw}", flush=True)

        Z_by_arm = {
            "A_nw_space_nw_blockridge": M_nw_br([U_opt_nw[:, :d_px], U_opt_nw[:, d_px:]]).float(),
            "B_nw_space_nw_br_rbf": 0.5 * M_nw_br([U_opt_nw[:, :d_px], U_opt_nw[:, d_px:]]).float() + 0.5 * fn_nw_rbf(U_opt_nw),
            "C_raw_space_nw_blockridge": M_nw_br([Z_px_from_raw_nw, Z_bz_from_raw_nw]).float(),
            "D_raw_space_plain_ridge": M_raw_ridge(U_opt_raw).float(),
            "E_raw_space_relrep_ridge": fn_relrep(U_opt_raw),
        }

        # Strict novelty exclusion: all Pilot 1 anchors + gallery + all prior Boltz-2 seeds/rounds!
        exclude_smis = set(Chem.MolToSmiles(Chem.MolFromSmiles(m["smiles"]), canonical=True) for m in mols) | gal_set
        for m in ex_sub:
            mol_e = Chem.MolFromSmiles(m["smiles"])
            if mol_e:
                exclude_smis.add(Chem.MolToSmiles(mol_e, canonical=True))
        for rfile in [f"boltz2_p4_{tgt}_r3_v3.json", f"boltz2_p4_{tgt}_r4_v3.json"]:
            rp = ROOT / "results" / rfile
            if rp.exists():
                for row in json.loads(rp.read_text()):
                    if row.get("smiles"):
                        mr = Chem.MolFromSmiles(row["smiles"])
                        if mr:
                            exclude_smis.add(Chem.MolToSmiles(mr, canonical=True))

        ref_smi = Chem.MolToSmiles(Chem.MolFromSmiles(refs[tgt]["smiles"]), canonical=True)
        ref_fp = mfg.GetFingerprint(Chem.MolFromSmiles(ref_smi))

        decoded_by_arm = {}
        unique_smis = set()
        arm_decode_stats = {}
        for arm, Z_gen in Z_by_arm.items():
            smis = decode_lc(vae, vocab, tok2id, max_len, Z_gen, k_samples=16, temp=0.62)
            valid_novel, seen = [], set()
            n_oversized, n_valid = 0, 0
            for s in smis:
                mol = Chem.MolFromSmiles(s) if s else None
                if mol is None or mol.GetNumHeavyAtoms() < 10:
                    continue
                if mol.GetNumHeavyAtoms() > 45:
                    n_oversized += 1
                    continue
                n_valid += 1
                cs = Chem.MolToSmiles(mol, canonical=True)
                if cs in exclude_smis or cs in seen:
                    continue
                seen.add(cs)
                valid_novel.append(cs)
                unique_smis.add(cs)
            decoded_by_arm[arm] = valid_novel
            arm_decode_stats[arm] = {
                "n_generated": len(smis),
                "n_drug_sized": n_valid,
                "n_oversized_gt45": n_oversized,
                "n_unique_strictly_novel": len(valid_novel),
            }
            print(
                f"  [{arm:26s}] drug_sized={n_valid:2d}/32 (oversized={n_oversized:2d}), strictly_novel_unique={len(valid_novel):2d}",
                flush=True,
            )

        unique_list = sorted(unique_smis)
        print(f"[{tgt}] Docking {len(unique_list)} unique strictly novel candidates with REAL GNINA (--cnn_scoring rescore)...", flush=True)
        with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
            dock_results = list(ex.map(dock_one, [(i, s, tgt, "rescore") for i, s in enumerate(unique_list)], chunksize=1))
        dock_map = {r["smiles"]: r for r in dock_results}

        panel = []
        arm_dock_summaries = {}
        for arm, smis in decoded_by_arm.items():
            scored = []
            for cs in smis:
                dr = dock_map.get(cs, {})
                if not dr.get("ok") or dr.get("vina") is None:
                    continue
                mol = Chem.MolFromSmiles(cs)
                ha = mol.GetNumHeavyAtoms()
                qv = float(QED.qed(mol))
                sv = float(sascorer.calculateScore(mol))
                vv = float(dr["vina"])
                cs_cnn = float(dr["cnn_score"]) if dr.get("cnn_score") is not None else 0.0
                ca_cnn = float(dr["cnn_aff"]) if dr.get("cnn_aff") is not None else 0.0
                le = -vv / max(ha, 1)
                tan = float(DataStructs.TanimotoSimilarity(mfg.GetFingerprint(mol), ref_fp))
                # Identical blind pre-selection rule (no Boltz-2 peeking!)
                blind_rank = (-vv) + 1.0 * ca_cnn + 3.0 * qv - 0.5 * sv
                scored.append({
                    "arm": arm,
                    "target": tgt,
                    "smiles": cs,
                    "heavy_atoms": ha,
                    "qed": round(qv, 4),
                    "sa": round(sv, 3),
                    "vina": round(vv, 4),
                    "cnn_score": round(cs_cnn, 4),
                    "cnn_aff": round(ca_cnn, 4),
                    "le": round(le, 4),
                    "tan_to_crystal": round(tan, 4),
                    "blind_rank": round(blind_rank, 4),
                })
            scored.sort(key=lambda r: -r["blind_rank"])
            arm_dock_summaries[arm] = {
                **arm_decode_stats[arm],
                "n_dock_ok": len(scored),
                "vina_avg": round(float(np.mean([r["vina"] for r in scored])), 3) if scored else None,
                "vina_best": round(float(np.min([r["vina"] for r in scored])), 3) if scored else None,
                "cnn_score_avg": round(float(np.mean([r["cnn_score"] for r in scored])), 3) if scored else None,
                "cnn_aff_avg": round(float(np.mean([r["cnn_aff"] for r in scored])), 3) if scored else None,
                "qed_avg": round(float(np.mean([r["qed"] for r in scored])), 3) if scored else None,
                "sa_avg": round(float(np.mean([r["sa"] for r in scored])), 2) if scored else None,
            }
            print(
                f"  GNINA+CNN {arm:26s} | ok={len(scored):2d} | Vina={arm_dock_summaries[arm]['vina_avg']} ({arm_dock_summaries[arm]['vina_best']}) "
                f"CNNsc={arm_dock_summaries[arm]['cnn_score_avg']} CNNaff={arm_dock_summaries[arm]['cnn_aff_avg']} "
                f"QED={arm_dock_summaries[arm]['qed_avg']} SA={arm_dock_summaries[arm]['sa_avg']}",
                flush=True,
            )
            for k, row in enumerate(scored[: args.n_panel_per_arm]):
                panel.append({"label": f"{tgt}_b2x2_{arm}_{k}", **row})

        panel_p = ROOT / f"data/boltz_panel_bridge2x2_{tgt}.json"
        panel_p.write_text(json.dumps(panel, indent=2) + "\n")
        all_summaries[tgt] = {
            "n_boltz_seeds": len(U_bfull_nw),
            "gp64_loo_r2": {"nw": gp64_nw, "raw": gp64_raw},
            "gpfull_loo_r2": {"nw": gpfull_nw, "raw": gpfull_raw},
            "alignment_n256_vs_n1536": align_bench,
            "arms_gnina_cnn": arm_dock_summaries,
            "n_panel": len(panel),
        }
        print(f"[{tgt}] Saved {len(panel)}-candidate panel to {panel_p}", flush=True)

    out_p = ROOT / "results/exp_bridge_space_2x2_stage1.json"
    out_p.write_text(json.dumps({"elapsed_s": round(time.time() - t0, 1), "targets": all_summaries}, indent=2) + "\n")
    print(f"Saved {out_p} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()

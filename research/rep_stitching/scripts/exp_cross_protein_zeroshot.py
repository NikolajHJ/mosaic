"""Zero-Shot Cross-Protein Representation Stitching & Leave-One-Protein-Out (LOPO) Universal Stitcher across ALL 8 DBMol Targets.

Tests whether frozen Protenix Base ligand-side representations (s_lig_mean, s_lig_max, s_lig_std, s_lig_cw,
z_lig_self_mean, z_lig_self_max -- fixed 1,792-d across every protein regardless of sequence length or pocket size)
transfer ZERO-SHOT across completely different protein families (BRD4, 2P15, 3ZME, 2IOK, 3A2I, 4ZZN, 2V3D, 5L2M)!

Evaluates on 512 scaffold-disjoint unseen molecules per target -> ChemMetricSelfiesVAE-v3-Broad:
  1. Full 8x8 Pairwise Zero-Shot Transfer Matrix (Train on Protein A -> Test ZERO-SHOT on Protein B, 0 anchors on B).
  2. 8-Fold Leave-One-Protein-Out (LOPO) Universal Stitcher (Train on 7 proteins -> Test on 8th unseen protein):
     - Pure Zero-Shot (0 target anchors, raw transfer)
     - Unsupervised Mean-Shift Alignment (0 paired anchors, centers target embeddings using unlabeled mean)
     - Few-Shot Residual Adaptation with N = 16, 32, 64 target anchors
     - Target-Specific Scratch at N = 32, 64, 1536 (comparing LOPO + 32 anchors vs from-scratch 32 anchors!)
"""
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
from rdkit import RDLogger
from rdkit.Chem import rdFingerprintGenerator

from ks import maps
from diag1_vae_decoder_ceiling import safe_encode_selfies
from pilot1_multitarget_v3_eval import eval_greedy_decode
from pilot1_stitch_eval import stats_from_noise_cov
from pilot12_boltz2_multimodel_cpu import eval_pred
from train_selfies_vae import SelfiesVAE

RDLogger.DisableLog("rdApp.*")
ROOT = Path("/work3/s224177/stitching_mol_20261219")
TARGETS = ["brd4", "2p15", "3zme", "2iok", "3a2i", "4zzn", "2v3d", "5l2m"]


def extract_universal_views(npz, n_lim):
    """Fixed 1,792-d ligand-side + self-pair view with identical dimensionality across every protein."""
    def lv(k):
        return torch.from_numpy(npz[k][:n_lim].astype(np.float32))
    return torch.cat([
        lv("s_lig_mean"),
        lv("s_lig_max"),
        lv("s_lig_std"),
        lv("s_lig_cw"),
        lv("z_lig_self_mean"),
        lv("z_lig_self_max"),
    ], dim=1)


def main():
    t0 = time.time()
    torch.set_num_threads(8)
    mols = json.loads((ROOT / "data/pilot1_molecules.json").read_text())
    n_mols = len(mols)
    mfg = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)

    ckpt = torch.load(ROOT / "models/selfies_vae_chem_v3_broad_z192.pt", map_location="cpu", weights_only=True)
    vocab, max_len = ckpt["vocab"], ckpt["max_len"]
    tok2id = {t: i for i, t in enumerate(vocab)}
    vae = SelfiesVAE(len(vocab), ckpt["emb_dim"], ckpt["hid_dim"], ckpt["z_dim"], max_len).eval()
    vae.load_state_dict(ckpt["state_dict"])

    xt = safe_encode_selfies([m["selfies"] for m in mols], tok2id, max_len)
    zs = []
    with torch.no_grad():
        for i in range(0, len(xt), 512):
            zs.append(vae.encode(xt[i : i + 512].long())[0])
    Y_vae = torch.cat(zs, dim=0)

    # Load universal 1,792-d views + noise2 repeats for ALL 8 targets
    X_by_t, Xn1_by_t, Xn2_by_t, ok_by_t = {}, {}, {}, {}
    ok_all = np.ones(n_mols, dtype=bool)
    for t in TARGETS:
        main_np = np.load(ROOT / f"data/protenix_base_{t}_main.npz")
        n2_np = np.load(ROOT / f"data/protenix_base_{t}_noise2.npz")
        ok = main_np["ok"][:n_mols].astype(bool)
        ok_by_t[t] = ok
        ok_all &= ok
        X = extract_universal_views(main_np, n_mols)
        n_n = len(n2_np["ok"])
        nw_idx = np.where(ok[:n_n] & n2_np["ok"].astype(bool))[0]
        X_n2 = extract_universal_views(n2_np, n_n)
        X_by_t[t] = X
        Xn1_by_t[t] = X[nw_idx]
        Xn2_by_t[t] = X_n2[nw_idx]
    tr_idx = np.array([i for i in range(1536) if ok_all[i]])
    te_idx = np.array([i for i in range(1536, n_mols) if ok_all[i]])
    gt_smis = [mols[i]["smiles"] for i in te_idx]
    mu_y = Y_vae[tr_idx].mean(0, keepdim=True)
    print(f"Loaded all 8 targets (D={X_by_t['brd4'].shape[1]}): shared train={len(tr_idx)}, test={len(te_idx)}", flush=True)

    # Fit per-target single-protein stitchers (noise-whitened Ridge)
    st_y = maps.Stats(Y_vae[tr_idx])
    M_by_t = {}
    for t in TARGETS:
        st_x = stats_from_noise_cov(X_by_t[t][tr_idx], Xn1_by_t[t], Xn2_by_t[t], eta=0.85)
        M_by_t[t] = maps.fit_wridge(X_by_t[t][tr_idx], Y_vae[tr_idx], st_x, st_y, gamma=0.10)

    # 1) Full 8x8 Pairwise Zero-Shot Transfer Matrix (raw zero-shot, 0 target anchors!)
    print("\n=== PART 1: 8x8 PAIRWISE ZERO-SHOT TRANSFER MATRIX (R@1 / FVE on 512 unseen scaffolds) ===", flush=True)
    pw_mat = {}
    diag_r1, off_r1, diag_fve, off_fve = [], [], [], []
    for src in TARGETS:
        pw_mat[src] = {}
        row_str = f"  {src.upper():4s} ->"
        for dst in TARGETS:
            Yh = M_by_t[src](X_by_t[dst][te_idx]).float()
            m = eval_pred(Yh, Y_vae[te_idx], mu_y)
            pw_mat[src][dst] = m
            row_str += f" {dst.upper()}:{m['r1']:5.1f}%"
            if src == dst:
                diag_r1.append(m["r1"])
                diag_fve.append(m["fve"])
            else:
                off_r1.append(m["r1"])
                off_fve.append(m["fve"])
        print(row_str, flush=True)
    print(
        f"  Summary: Same-target avg R@1={np.mean(diag_r1):.2f}% FVE={np.mean(diag_fve):+.4f} | "
        f"Pairwise Zero-Shot avg R@1={np.mean(off_r1):.2f}% FVE={np.mean(off_fve):+.4f}",
        flush=True,
    )

    # 2) 8-Fold Leave-One-Protein-Out (LOPO) Universal Stitcher + Few-Shot Adaptation!
    print("\n=== PART 2: 8-FOLD LEAVE-ONE-PROTEIN-OUT (LOPO) UNIVERSAL STITCHER (0, 16, 32, 64 anchors vs Scratch!) ===", flush=True)
    lopo_res = {}
    rng = np.random.default_rng(2026)
    for held_t in TARGETS:
        src_ts = [t for t in TARGETS if t != held_t]
        # Stack all 7 source proteins (7 * 1536 = 10,752 pairs!) + pooled noise covariance!
        X_pool = torch.cat([X_by_t[t][tr_idx] for t in src_ts], dim=0)
        Y_pool = Y_vae[tr_idx].repeat(len(src_ts), 1)
        Xn1_pool = torch.cat([Xn1_by_t[t] for t in src_ts], dim=0)
        Xn2_pool = torch.cat([Xn2_by_t[t] for t in src_ts], dim=0)

        # Also compute target-centered (unsupervised mean-shift) features: subtract each protein's own mean!
        X_pool_c = torch.cat([X_by_t[t][tr_idx] - X_by_t[t][tr_idx].mean(0, keepdim=True) for t in src_ts], dim=0)
        st_pool = stats_from_noise_cov(X_pool, Xn1_pool, Xn2_pool, eta=0.85)
        st_pool_c = stats_from_noise_cov(X_pool_c, Xn1_pool, Xn2_pool, eta=0.85)
        M_lopo_raw = maps.fit_wridge(X_pool, Y_pool, st_pool, st_y, gamma=0.10)
        M_lopo_cen = maps.fit_wridge(X_pool_c, Y_pool, st_pool_c, st_y, gamma=0.10)

        # Evaluate pure zero-shot (0 anchors on held_t)
        Yh_zs_raw = M_lopo_raw(X_by_t[held_t][te_idx]).float()
        m_zs_raw = eval_pred(Yh_zs_raw, Y_vae[te_idx], mu_y)
        d_zs_raw = eval_greedy_decode(vae, vocab, max_len, Yh_zs_raw, gt_smis, mfg)

        # Evaluate unsupervised mean-centered zero-shot (0 paired anchors, subtracts unlabeled target mean!)
        X_te_c = X_by_t[held_t][te_idx] - X_by_t[held_t][tr_idx].mean(0, keepdim=True)
        Yh_zs_cen = M_lopo_cen(X_te_c).float()
        m_zs_cen = eval_pred(Yh_zs_cen, Y_vae[te_idx], mu_y)
        d_zs_cen = eval_greedy_decode(vae, vocab, max_len, Yh_zs_cen, gt_smis, mfg)

        # In-target full 1536 oracle (universal 1792-d view)
        Yh_full = M_by_t[held_t](X_by_t[held_t][te_idx]).float()
        m_full = eval_pred(Yh_full, Y_vae[te_idx], mu_y)
        d_full = eval_greedy_decode(vae, vocab, max_len, Yh_full, gt_smis, mfg)

        # Few-shot residual adaptation (N = 16, 32, 64 anchors on held_t) vs training from scratch on N anchors!
        fewshot = {}
        Yh_tr_base = M_lopo_raw(X_by_t[held_t][tr_idx]).float()
        for k_anc in (16, 32, 64, 128):
            sub_pos = rng.choice(len(tr_idx), size=k_anc, replace=False)
            sub_idx = tr_idx[sub_pos]
            # Residual delta_Y = Y_true - M_lopo(X_held)
            res_y = Y_vae[sub_idx] - Yh_tr_base[sub_pos]
            st_sub_x = maps.Stats(X_by_t[held_t][sub_idx])
            M_res = maps.fit_wridge(X_by_t[held_t][sub_idx], res_y, st_sub_x, maps.Stats(res_y), gamma=0.25)
            Yh_adapt = Yh_zs_raw + M_res(X_by_t[held_t][te_idx]).float()
            m_adapt = eval_pred(Yh_adapt, Y_vae[te_idx], mu_y)

            # Compare against from-scratch Ridge on the exact same k_anc anchors!
            M_scr = maps.fit_wridge(X_by_t[held_t][sub_idx], Y_vae[sub_idx], st_sub_x, maps.Stats(Y_vae[sub_idx]), gamma=0.25)
            m_scr = eval_pred(M_scr(X_by_t[held_t][te_idx]).float(), Y_vae[te_idx], mu_y)
            fewshot[str(k_anc)] = {"lopo_adapt": m_adapt, "scratch": m_scr}

        lopo_res[held_t] = {
            "zeroshot_raw": {**m_zs_raw, **d_zs_raw},
            "zeroshot_meancenter": {**m_zs_cen, **d_zs_cen},
            "fewshot": fewshot,
            "target_oracle_1536": {**m_full, **d_full},
        }
        print(
            f"  [{held_t.upper():4s}] ZeroShot(0): R@1={m_zs_raw['r1']:6.2f}% FVE={m_zs_raw['fve']:+.3f} DecTan={d_zs_raw['dec_tan_mean']:.3f} Ex={d_zs_raw['exact_n']}/512 "
            f"| MeanCen(0): R@1={m_zs_cen['r1']:6.2f}% FVE={m_zs_cen['fve']:+.3f} DecTan={d_zs_cen['dec_tan_mean']:.3f} Ex={d_zs_cen['exact_n']}/512 "
            f"| Adapt32: {fewshot['32']['lopo_adapt']['r1']:5.1f}% (vs Scratch32: {fewshot['32']['scratch']['r1']:4.1f}%) "
            f"| Oracle1536: {m_full['r1']:5.1f}% FVE={m_full['fve']:+.3f}",
            flush=True,
        )

    agg = {
        "pairwise_same_target_r1_avg": round(float(np.mean(diag_r1)), 2),
        "pairwise_zeroshot_r1_avg": round(float(np.mean(off_r1)), 2),
        "pairwise_same_target_fve_avg": round(float(np.mean(diag_fve)), 4),
        "pairwise_zeroshot_fve_avg": round(float(np.mean(off_fve)), 4),
        "lopo_zeroshot_raw_r1_avg": round(float(np.mean([lopo_res[t]["zeroshot_raw"]["r1"] for t in TARGETS])), 2),
        "lopo_zeroshot_raw_fve_avg": round(float(np.mean([lopo_res[t]["zeroshot_raw"]["fve"] for t in TARGETS])), 4),
        "lopo_zeroshot_raw_dectan_avg": round(float(np.mean([lopo_res[t]["zeroshot_raw"]["dec_tan_mean"] for t in TARGETS])), 4),
        "lopo_zeroshot_mc_r1_avg": round(float(np.mean([lopo_res[t]["zeroshot_meancenter"]["r1"] for t in TARGETS])), 2),
        "lopo_zeroshot_mc_fve_avg": round(float(np.mean([lopo_res[t]["zeroshot_meancenter"]["fve"] for t in TARGETS])), 4),
        "lopo_zeroshot_mc_dectan_avg": round(float(np.mean([lopo_res[t]["zeroshot_meancenter"]["dec_tan_mean"] for t in TARGETS])), 4),
        "lopo_adapt32_r1_avg": round(float(np.mean([lopo_res[t]["fewshot"]["32"]["lopo_adapt"]["r1"] for t in TARGETS])), 2),
        "scratch32_r1_avg": round(float(np.mean([lopo_res[t]["fewshot"]["32"]["scratch"]["r1"] for t in TARGETS])), 2),
        "target_oracle_1536_r1_avg": round(float(np.mean([lopo_res[t]["target_oracle_1536"]["r1"] for t in TARGETS])), 2),
        "target_oracle_1536_fve_avg": round(float(np.mean([lopo_res[t]["target_oracle_1536"]["fve"] for t in TARGETS])), 4),
    }
    print("\n=== AGGREGATE 8-TARGET ZERO-SHOT UNIVERSAL STITCHER SUMMARY ===", flush=True)
    for k, v in agg.items():
        print(f"  {k:34s}: {v}", flush=True)

    out_p = ROOT / "results/exp_cross_protein_zeroshot_8targets.json"
    out_p.write_text(json.dumps({"elapsed_s": round(time.time() - t0, 1), "aggregate": agg, "pairwise_matrix": pw_mat, "lopo": lopo_res}, indent=2) + "\n")
    print(f"Saved {out_p} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()

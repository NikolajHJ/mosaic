"""Neutral, Statistically Backed 8-Protein Stitching Bridge Benchmark (Stage 1: Alignment + De Novo + Real GNINA/CNN).

Runs cleanly per target (supports parallel fan-out across ALL 8 DBMol targets:
  brd4, 2p15, 3zme, 2iok, 3a2i, 4zzn, 2v3d, 5l2m)
using the exact same frozen Protenix Base v1.0.0 multi-view embeddings (main + noise2),
ChemMetricSelfiesVAE-v3-Broad, zero-leakage splits, and zero-gallery LC16 decoding.

Compares 7 bridges with ZERO bias:
  1. NW_Ridge      (irp_keyswap conformer-noise-whitened Ridge)
  2. NW_Ridge_RBF  (irp_keyswap 50/50 NW-Ridge + RBF-KR)
  3. Plain_Ridge   (raw balanced z-scored exact-LOO Ridge)
  4. RelRep_Ridge  (Moschella et al. ICLR 2023 Cosine Relative Reps + exact-LOO Ridge)
  5. Raw_RBF_KR    (raw balanced z-scored exact-LOO RBF Kernel Ridge)
  6. PLS_CV        (Partial Least Squares regression with CV-tuned components)
  7. Procrustes    (Plato's Key orthogonal Procrustes)

Three strictly matched evaluations per target:
  Part 1: Alignment & unseen scaffold reconstruction (512 unseen scaffolds) at N = 128, 256, 1536 anchors.
  Part 2: Matched multi-start RBF-GP-UCB de novo generation (zero Boltz-2 peeking; trunk+Vina+LE+QED-SA)
          in BOTH coupled native space AND decoupled 2x2 shared raw-space optima (Raw_opt -> exact NW whitener -> NW_Ridge / NW_Ridge_RBF),
          scored by REAL GNINA (--cnn_scoring rescore: Vina, LE, CNNscore, CNNaff), QED, SA, and drug-sized stability.
  Part 3: Exports blind-selected top n=6 strictly novel molecules/arm across the 6 core factorial arms
          (36 mols/target -> 288 total across all 8 proteins = 48 molecules per bridge!) for REAL GPU Boltz-2 + Protenix Base.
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
from diag2b_anchor_selection_fve_vs_binders import fit_rbf_callable
from dock_pilot1_vina import dock_one
from pilot1_multitarget_v3_eval import eval_greedy_decode
from pilot1_stitch_eval import stats_from_noise_cov
from pilot12_boltz2_multimodel_cpu import build_views, eval_pred
from pilot4_boltz2_guided_embed_opt import DifferentiableRBFGP, decode_lc
from train_selfies_vae import SelfiesVAE

RDLogger.DisableLog("rdApp.*")
ROOT = Path("/work3/s224177/stitching_mol_20261219")

CORE_GPU_ARMS = [
    "NW_opt__NW_Ridge",
    "NW_opt__NW_Ridge_RBF",
    "Raw_opt__NW_Ridge",
    "Raw_opt__Plain_Ridge",
    "Raw_opt__RelRep_Ridge",
    "Raw_opt__Raw_RBF_KR",
]


def zscore_fit_apply(X_tr, X_all):
    mu = X_tr.mean(0, keepdim=True)
    sd = X_tr.std(0, keepdim=True).clamp_min(1e-5)
    return (X_all - mu) / sd, mu, sd


def fit_relative_reps(X_tr, Y_tr):
    mu = X_tr.double().mean(0, keepdim=True)
    An = F.normalize(X_tr.double() - mu, dim=1)
    R_tr = An @ An.T
    M = maps.fit_ridge(R_tr, Y_tr.double())

    def fn(Xq):
        Rq = F.normalize(Xq.double() - mu, dim=1) @ An.T
        return M(Rq).float()

    return fn


def fit_pls_cv(X_tr, Y_tr, comps=(16, 32, 64, 96, 128)):
    """SIMPLS PLS2 regression with 10% internal validation for number of components."""
    X = X_tr.double()
    Y = Y_tr.double()
    n = X.shape[0]
    cut = max(n - max(n // 10, 16), 32)
    Xf, Yf = X[:cut], Y[:cut]
    Xv, Yv = X[cut:], Y[cut:]

    def simpls_fit(Xa, Ya, max_k):
        mx, my = Xa.mean(0, keepdim=True), Ya.mean(0, keepdim=True)
        Xc, Yc = Xa - mx, Ya - my
        S = Xc.T @ Yc
        dx, dy = Xc.shape[1], Yc.shape[1]
        k = min(max_k, Xa.shape[0] - 2, dx, dy)
        R = torch.zeros(dx, k, dtype=torch.float64)
        Q = torch.zeros(dy, k, dtype=torch.float64)
        V = torch.zeros(dx, k, dtype=torch.float64)
        for a in range(k):
            _, _, vh = torch.linalg.svd(S, full_matrices=False)
            r = S @ vh[0]
            t = Xc @ r
            t = t - t.mean()
            nt = t.norm().clamp_min(1e-12)
            t = t / nt
            r = r / nt
            p = Xc.T @ t
            qv = Yc.T @ t
            v = p.clone()
            if a > 0:
                v = v - V[:, :a] @ (V[:, :a].T @ p)
            v = v / v.norm().clamp_min(1e-12)
            S = S - torch.outer(v, v @ S)
            R[:, a], Q[:, a], V[:, a] = r, qv, v
        return mx, my, R, Q

    max_k = min(max(comps), Xf.shape[0] - 2, Xf.shape[1], Yf.shape[1])
    mx_f, my_f, Rf, Qf = simpls_fit(Xf, Yf, max_k)
    best_k, best_err = min(32, max_k), 1e30
    Xvc = Xv - mx_f
    for k in comps:
        if k > Rf.shape[1]:
            continue
        pred = my_f + Xvc @ (Rf[:, :k] @ Qf[:, :k].T)
        err = float((pred - Yv).pow(2).sum().item())
        if err < best_err:
            best_err, best_k = err, k

    mx, my, R, Q = simpls_fit(X, Y, best_k)
    B = R @ Q.T

    def fn(Xq):
        return (my + (Xq.double() - mx) @ B).float()

    return fn


def run_gp_ucb_trunk(U_tr, vina_tr, le_tr, pxc_tr, qed_tr, sa_tr, n_starts=32, steps=160):
    """Strictly neutral multi-start RBF-GP-UCB optimization in any single-model embedding space U_tr (zero Boltz-2)."""
    U_p = F.normalize(U_tr.float(), dim=1)
    gp_vina = DifferentiableRBFGP(U_p, torch.tensor(-vina_tr, dtype=torch.float32))
    gp_le = DifferentiableRBFGP(U_p, torch.tensor(le_tr, dtype=torch.float32))
    gp_pxc = DifferentiableRBFGP(U_p, torch.tensor(pxc_tr, dtype=torch.float32))
    gp_qed = DifferentiableRBFGP(U_p, torch.tensor(qed_tr, dtype=torch.float32))
    gp_sa = DifferentiableRBFGP(U_p, torch.tensor(-sa_tr, dtype=torch.float32))

    zsc = lambda a: (a - a.mean()) / max(a.std(), 1e-8)
    s_comp = 0.30 * zsc(-vina_tr) + 0.25 * zsc(le_tr) + 0.20 * zsc(pxc_tr) + 0.15 * zsc(qed_tr) + 0.10 * zsc(-sa_tr)
    start_vecs = U_p[np.argsort(-s_comp)[:n_starts]]

    torch.manual_seed(2026)
    U_opt = (start_vecs + 0.03 * torch.randn_like(start_vecs)).clone().detach().requires_grad_(True)
    opt = torch.optim.Adam([U_opt], lr=0.015)

    with torch.no_grad():
        d2_anc = torch.cdist(U_p, U_p).pow(2)
        d2_anc.fill_diagonal_(1e9)
        knn8_ref = float(d2_anc.topk(8, largest=False, dim=1).values.mean().item())

    for step in range(steps):
        Up = F.normalize(U_opt, dim=1)
        m_v, s_v = gp_vina.predict(Up)
        m_l, s_l = gp_le.predict(Up)
        m_c, _ = gp_pxc.predict(Up)
        m_q, _ = gp_qed.predict(Up)
        m_s, _ = gp_sa.predict(Up)

        d2_to_anc = torch.cdist(Up, U_p).pow(2)
        knn_d2 = d2_to_anc.topk(8, largest=False, dim=1).values.mean(dim=1)
        man_pen = F.relu(knn_d2 - 1.15 * knn8_ref).pow(2) * 8.0

        d2_self = torch.cdist(Up, Up).pow(2) + torch.eye(len(Up)) * 10.0
        repel = torch.exp(-d2_self / (0.25 * knn8_ref)).mean(dim=1) * 0.35

        beta = 0.20 * (1.0 - step / float(steps))
        obj = 0.30 * m_v + 0.25 * m_l + 0.20 * m_c + 0.15 * m_q + 0.10 * m_s + beta * (s_v + s_l) - man_pen - repel
        loss = -obj.mean()
        opt.zero_grad()
        loss.backward()
        opt.step()

    with torch.no_grad():
        U_final = F.normalize(U_opt, dim=1)
    return U_final, {
        "gp_loo_vina": round(gp_vina.loo_r2, 3),
        "gp_loo_le": round(gp_le.loo_r2, 3),
        "gp_loo_pxc": round(gp_pxc.loo_r2, 3),
        "gp_loo_qed": round(gp_qed.loo_r2, 3),
    }


def eval_target(tgt, mols, refs, Y_vae, exclude_smis, vae, vocab, tok2id, max_len, mfg, n_panel_per_arm, workers):
    t0 = time.time()
    n_mols = len(mols)
    print(f"\n==================== 8-PROTEIN NEUTRAL BENCHMARK: {tgt.upper()} ====================", flush=True)
    px_main = np.load(ROOT / f"data/protenix_base_{tgt}_main.npz")
    px_n2 = np.load(ROOT / f"data/protenix_base_{tgt}_noise2.npz")
    vina_rows = json.loads((ROOT / f"data/pilot1_vina_{tgt}.json").read_text())
    vina_by_idx = {r["idx"]: r for r in vina_rows}

    ok = px_main["ok"][:n_mols].copy()
    tr_idx = np.array([i for i in range(1536) if ok[i]])
    te_idx = np.array([i for i in range(1536, n_mols) if ok[i]])
    gt_te_smis = [mols[i]["smiles"] for i in te_idx]

    X_px, X_px1, X_px2, _ = build_views(px_main, px_n2, n_mols, tr_idx, ok)
    X_raw_z, mu_raw, sd_raw = zscore_fit_apply(X_px[tr_idx], X_px)

    st_nw = stats_from_noise_cov(X_px[tr_idx], X_px1, X_px2, eta=0.85)
    W_nw, _ = st_nw.whitener(0.10)
    Z_nw = F.normalize(((X_px.to(maps.DT) - st_nw.mu) @ W_nw).float(), dim=1)

    # --- PART 1: Alignment across N = 128, 256, 1536 ---
    align = {}
    for n_anc in (128, 256, len(tr_idx)):
        sub = tr_idx[:n_anc]
        mu_y = Y_vae[sub].mean(0, keepdim=True)
        if n_anc < len(tr_idx):
            Xs, _, _ = zscore_fit_apply(X_px[sub], X_px)
            st_s = stats_from_noise_cov(X_px[sub], X_px1, X_px2, eta=0.85)
            Ws, _ = st_s.whitener(0.10)
            Zs = F.normalize(((X_px.to(maps.DT) - st_s.mu) @ Ws).float(), dim=1)
        else:
            Xs, Zs = X_raw_z, Z_nw

        M_nw = maps.fit_wridge(Zs[sub], Y_vae[sub], maps.Stats(Zs[sub]), maps.Stats(Y_vae[sub]), gamma=0.10)
        fn_nw_rbf = fit_rbf_callable(Zs[sub], Y_vae[sub])
        M_pr = maps.fit_ridge(Xs[sub], Y_vae[sub])
        fn_rr = fit_relative_reps(Xs[sub], Y_vae[sub])
        fn_raw_rbf = fit_rbf_callable(Xs[sub], Y_vae[sub])
        fn_pls = fit_pls_cv(Xs[sub], Y_vae[sub])
        M_proc = maps.fit_procrustes(Xs[sub], Y_vae[sub])

        preds = {
            "NW_Ridge": M_nw(Zs[te_idx]).float(),
            "NW_Ridge_RBF": 0.5 * M_nw(Zs[te_idx]).float() + 0.5 * fn_nw_rbf(Zs[te_idx]),
            "Plain_Ridge": M_pr(Xs[te_idx]).float(),
            "RelRep_Ridge": fn_rr(Xs[te_idx]),
            "Raw_RBF_KR": fn_raw_rbf(Xs[te_idx]),
            "PLS_CV": fn_pls(Xs[te_idx]),
            "Procrustes": M_proc(Xs[te_idx]).float(),
        }
        key_n = f"N{n_anc}"
        align[key_n] = {}
        do_decode = (n_anc in (256, len(tr_idx)))
        for name, yh in preds.items():
            ep = eval_pred(yh, Y_vae[te_idx], mu_y)
            dc = eval_greedy_decode(vae, vocab, max_len, yh, gt_te_smis, mfg) if do_decode else {}
            align[key_n][name] = {**ep, **dc}
            if do_decode:
                print(
                    f"  [P1 {tgt.upper()} N={n_anc:4d} | {name:13s}] R@1={ep['r1']:6.2f}% FVE={ep['fve']:+.4f} "
                    f"DecTan={dc['dec_tan_mean']:.4f} Exact={dc['exact_n']}/{len(te_idx)}",
                    flush=True,
                )
            else:
                print(f"  [P1 {tgt.upper()} N={n_anc:4d} | {name:13s}] R@1={ep['r1']:6.2f}% FVE={ep['fve']:+.4f}", flush=True)

    # Full-anchor bridges (N=1,536) for Part 2 de novo generation
    M_nw = maps.fit_wridge(Z_nw[tr_idx], Y_vae[tr_idx], maps.Stats(Z_nw[tr_idx]), maps.Stats(Y_vae[tr_idx]), gamma=0.10)
    fn_nw_rbf = fit_rbf_callable(Z_nw[tr_idx], Y_vae[tr_idx])
    M_pr = maps.fit_ridge(X_raw_z[tr_idx], Y_vae[tr_idx])
    fn_rr = fit_relative_reps(X_raw_z[tr_idx], Y_vae[tr_idx])
    fn_raw_rbf = fit_rbf_callable(X_raw_z[tr_idx], Y_vae[tr_idx])
    fn_pls = fit_pls_cv(X_raw_z[tr_idx], Y_vae[tr_idx])
    M_proc = maps.fit_procrustes(X_raw_z[tr_idx], Y_vae[tr_idx])

    # --- PART 2: Neutral GP-UCB in NW space & Raw space (zero Boltz-2!) ---
    vina_tr = np.array([vina_by_idx[i]["vina"] if (i in vina_by_idx and vina_by_idx[i]["ok"]) else -6.0 for i in tr_idx], dtype=np.float64)
    ha_tr = np.array([mols[i]["heavy_atoms"] for i in tr_idx], dtype=np.float64)
    le_tr = -vina_tr / np.maximum(ha_tr, 10.0)
    pxc_tr = px_main["contact_prob"][tr_idx].astype(np.float64)
    qed_tr = np.array([mols[i]["qed"] for i in tr_idx], dtype=np.float64)
    sa_tr = np.array([sascorer.calculateScore(Chem.MolFromSmiles(mols[i]["smiles"])) for i in tr_idx], dtype=np.float64)

    U_opt_nw, gp_nw = run_gp_ucb_trunk(Z_nw[tr_idx], vina_tr, le_tr, pxc_tr, qed_tr, sa_tr, n_starts=32, steps=160)
    U_opt_raw_n, gp_raw = run_gp_ucb_trunk(X_raw_z[tr_idx], vina_tr, le_tr, pxc_tr, qed_tr, sa_tr, n_starts=32, steps=160)
    med_raw_norm = float(X_raw_z[tr_idx].norm(dim=1).median().item())
    X_opt_raw = U_opt_raw_n * med_raw_norm

    # Exact closed-form pushforward of Raw-space optima -> NW space (2x2 decoupled control!)
    X_px_from_raw = X_opt_raw * sd_raw + mu_raw
    Z_nw_from_raw = F.normalize(((X_px_from_raw.to(maps.DT) - st_nw.mu) @ W_nw).float(), dim=1)

    print(f"  [GP LOO-R2 {tgt.upper()}] NW={gp_nw} | Raw={gp_raw}", flush=True)

    Z_by_arm = {
        "NW_opt__NW_Ridge": M_nw(U_opt_nw).float(),
        "NW_opt__NW_Ridge_RBF": 0.5 * M_nw(U_opt_nw).float() + 0.5 * fn_nw_rbf(U_opt_nw),
        "Raw_opt__NW_Ridge": M_nw(Z_nw_from_raw).float(),
        "Raw_opt__NW_Ridge_RBF": 0.5 * M_nw(Z_nw_from_raw).float() + 0.5 * fn_nw_rbf(Z_nw_from_raw),
        "Raw_opt__Plain_Ridge": M_pr(X_opt_raw).float(),
        "Raw_opt__RelRep_Ridge": fn_rr(X_opt_raw),
        "Raw_opt__Raw_RBF_KR": fn_raw_rbf(X_opt_raw),
        "Raw_opt__PLS_CV": fn_pls(X_opt_raw),
        "Raw_opt__Procrustes": M_proc(X_opt_raw).float(),
    }

    decoded_by_arm = {}
    unique_smis = set()
    dec_stats = {}
    for arm, Zg in Z_by_arm.items():
        smis = decode_lc(vae, vocab, tok2id, max_len, Zg, k_samples=16, temp=0.62)
        valid_novel, seen = [], set()
        n_valid, n_over = 0, 0
        for s in smis:
            mol = Chem.MolFromSmiles(s) if s else None
            if mol is None or mol.GetNumHeavyAtoms() < 10:
                continue
            if mol.GetNumHeavyAtoms() > 45:
                n_over += 1
                continue
            n_valid += 1
            cs = Chem.MolToSmiles(mol, canonical=True)
            if cs in exclude_smis or cs in seen:
                continue
            seen.add(cs)
            valid_novel.append(cs)
            unique_smis.add(cs)
        decoded_by_arm[arm] = valid_novel
        dec_stats[arm] = {
            "n_generated": len(smis),
            "n_drug_sized": n_valid,
            "n_oversized_gt45": n_over,
            "n_unique_strictly_novel": len(valid_novel),
        }

    unique_list = sorted(unique_smis)
    print(f"[{tgt.upper()}] Docking {len(unique_list)} unique strictly novel candidates with REAL GNINA (--cnn_scoring rescore)...", flush=True)
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as ex:
        dock_res = list(ex.map(dock_one, [(i, s, tgt, "rescore") for i, s in enumerate(unique_list)], chunksize=1))
    dock_map = {r["smiles"]: r for r in dock_res}

    ref_fp = mfg.GetFingerprint(Chem.MolFromSmiles(refs[tgt]["smiles"]))
    arm_summaries = {}
    gpu_panel = []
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
            cs_c = float(dr["cnn_score"]) if dr.get("cnn_score") is not None else 0.0
            ca_c = float(dr["cnn_aff"]) if dr.get("cnn_aff") is not None else 0.0
            le = -vv / max(ha, 1)
            tan = float(DataStructs.TanimotoSimilarity(mfg.GetFingerprint(mol), ref_fp))
            # Identical blind pre-selection score (NO Boltz-2 peeking!)
            blind = (-vv) + 1.0 * ca_c + 3.0 * qv - 0.5 * sv
            scored.append({
                "arm": arm,
                "target": tgt,
                "smiles": cs,
                "heavy_atoms": ha,
                "qed": round(qv, 4),
                "sa": round(sv, 3),
                "vina": round(vv, 4),
                "le": round(le, 4),
                "cnn_score": round(cs_c, 4),
                "cnn_aff": round(ca_c, 4),
                "tan_to_crystal": round(tan, 4),
                "blind_rank": round(blind, 4),
            })
        scored.sort(key=lambda r: -r["blind_rank"])
        arm_summaries[arm] = {
            **dec_stats[arm],
            "n_dock_ok": len(scored),
            "vina_avg": round(float(np.mean([r["vina"] for r in scored])), 3) if scored else None,
            "vina_best": round(float(np.min([r["vina"] for r in scored])), 3) if scored else None,
            "le_avg": round(float(np.mean([r["le"] for r in scored])), 3) if scored else None,
            "cnn_score_avg": round(float(np.mean([r["cnn_score"] for r in scored])), 3) if scored else None,
            "cnn_aff_avg": round(float(np.mean([r["cnn_aff"] for r in scored])), 3) if scored else None,
            "qed_avg": round(float(np.mean([r["qed"] for r in scored])), 3) if scored else None,
            "sa_avg": round(float(np.mean([r["sa"] for r in scored])), 2) if scored else None,
        }
        print(
            f"  [P2 {tgt.upper()} {arm:24s}] ds={dec_stats[arm]['n_drug_sized']:2d}/32 nov={len(scored):2d} "
            f"| Vina={arm_summaries[arm]['vina_avg']} ({arm_summaries[arm]['vina_best']}) "
            f"CNNsc={arm_summaries[arm]['cnn_score_avg']} CNNaff={arm_summaries[arm]['cnn_aff_avg']} "
            f"QED={arm_summaries[arm]['qed_avg']} SA={arm_summaries[arm]['sa_avg']}",
            flush=True,
        )
        if arm in CORE_GPU_ARMS:
            for k, row in enumerate(scored[:n_panel_per_arm]):
                gpu_panel.append({"label": f"b8p_{tgt}_{arm}_{k}", **row})

    out_s1 = ROOT / f"results/bridge8p_stage1_{tgt}.json"
    out_s1.write_text(json.dumps({
        "target": tgt,
        "elapsed_s": round(time.time() - t0, 1),
        "gp_loo_r2": {"nw": gp_nw, "raw": gp_raw},
        "alignment": align,
        "arms_gnina_cnn": arm_summaries,
        "n_gpu_panel": len(gpu_panel),
    }, indent=2) + "\n")

    panel_p = ROOT / f"data/boltz_panel_bridge8p_{tgt}.json"
    panel_p.write_text(json.dumps(gpu_panel, indent=2) + "\n")
    print(f"[{tgt.upper()}] Saved {out_s1} and {len(gpu_panel)}-cand GPU panel {panel_p} in {time.time()-t0:.1f}s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--targets", nargs="+", required=True)
    ap.add_argument("--n-panel-per-arm", type=int, default=6)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    torch.set_num_threads(8)
    mols = json.loads((ROOT / "data/pilot1_molecules.json").read_text())
    refs = json.loads((ROOT / "data/reference_ligands.json").read_text())
    corpus = json.loads((ROOT / "data/vae_corpus_v3_broad.json").read_text())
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
    exclude_smis = set(Chem.MolToSmiles(Chem.MolFromSmiles(m["smiles"]), canonical=True) for m in mols) | set(r[0] for r in corpus["train"][:16384])

    for tgt in args.targets:
        eval_target(tgt, mols, refs, Y_vae, exclude_smis, vae, vocab, tok2id, max_len, mfg, args.n_panel_per_arm, args.workers)


if __name__ == "__main__":
    main()

"""Task-Specific vs Geometric Anchor Selection Ablation at Equal GPU Budget (N = 128, 256, 512)
for 100% Non-VAE Single-Model Stitching (Protenix Base -> Frozen 142M COATI) across all 6 standard-folding targets.

Directly tests the "task-specific parallel points" hypothesis: before running ANY Protenix Base
GPU passes on a brand-new pocket, compare 6 zero-GPU anchor selection strategies from the 1,536 candidate pool:
  1. random          : Uniform random anchor draw (3-seed mean)
  2. coati_fps       : Farthest-Point Sampling (MaxMin) in frozen COATI space (boundary coverage)
  3. coati_kmedoids  : k-Means++ / density-weighted medoids in frozen COATI space
  4. coati_dopt_qr   : D-Optimal / column-pivoted QR leverage selection in frozen COATI space
  5. pocket_top_vina : 100% Task-Specific (top-N anchors by cheap CPU Vina on the target pocket!)
  6. hybrid_50_50    : 50% Pocket-Enriched (top CPU Vina) + 50% COATI D-Optimal global backbone

Evaluates BOTH:
  - Global test fidelity (all 512 unseen test mols: R@1, FVE, cos)
  - Active-Basin Local fidelity (top-64 strongest-Vina unseen test mols: R@1_top64, FVE_top64, cos_top64!)
AND generates matched strictly Zero-Boltz-2, 100% PAINS+Brenk-free de novo Boltz-2 panels at N=256
for `pocket_top_vina` and `hybrid_50_50` on BRD4, 2P15, 3ZME, 4ZZN (directly comparable to the
matched `random` N=256 panels from exp_nonvae_coati_scaling_law.py!).
"""
import json, sys, time, types
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, "/work3/s224177/stitching_mol_20261219")
sys.path.insert(0, "/work3/s224177/stitching_mol_20261219/pydeps")
sys.path.insert(0, "/work3/s224177/stitching_mol_20261219/scripts")
sys.path.insert(0, "/work3/s224177/stitching_mol_20261219/external/coati/COATI")

s3_mod = types.ModuleType("coati.common.s3")
s3_mod.cache_read = lambda path, mode="rb": open(path, mode)
sys.modules["coati.common.s3"] = s3_mod

import numpy as np, torch
import torch.nn.functional as F
from scipy.linalg import qr as scipy_qr
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import Descriptors, QED, rdFingerprintGenerator
from rdkit.Contrib.SA_Score import sascorer

from coati.models.io.coati import load_e3gnn_smiles_clip_e2e
from dock_pilot1_vina import dock_one
from exp_coati_denovo_pilot import optimize_gp_points
from exp_coati_r2_medchem_clean import build_cats, encode_coati_safe
from exp_nonvae_coati_single_6p import decode_coati_lc16_clean
from exp_nonvae_flow_coati import fit_flow_bridge, sample_flow
from ks import maps
from pilot1_multitarget_v3_eval import fit_rbf_pred
from pilot1_stitch_eval import stats_from_noise_cov
from pilot12_boltz2_multimodel_cpu import build_views, eval_pred
from pilot4_boltz2_guided_embed_opt import DifferentiableRBFGP

RDLogger.DisableLog("rdApp.*")
ROOT = Path("/work3/s224177/stitching_mol_20261219")
STD6 = ["brd4", "2p15", "3zme", "4zzn", "2iok", "3a2i"]
GEN4 = ["brd4", "2p15", "3zme", "4zzn"]
NS = [128, 256, 512]


def select_fps(Zn: np.ndarray, k: int, seed: int = 17):
    rng = np.random.RandomState(seed)
    n = len(Zn)
    sel = [int(rng.randint(0, n))]
    min_d = 1.0 - (Zn @ Zn[sel[0]])
    for _ in range(1, k):
        nxt = int(np.argmax(min_d))
        sel.append(nxt)
        d = 1.0 - (Zn @ Zn[nxt])
        min_d = np.minimum(min_d, d)
    return np.sort(np.array(sel, dtype=np.int64))


def select_kmeans_pp_medoids(Zn: np.ndarray, k: int, seed: int = 17):
    # Deterministic density-aware k-means++ seeding + 3 Lloyd medoid refinement steps
    rng = np.random.RandomState(seed)
    n = len(Zn)
    centers = [int(rng.randint(0, n))]
    d2 = np.maximum(1.0 - (Zn @ Zn[centers[0]]), 1e-8) ** 2
    for _ in range(1, k):
        probs = d2 / d2.sum()
        nxt = int(rng.choice(n, p=probs))
        centers.append(nxt)
        d2 = np.minimum(d2, np.maximum(1.0 - (Zn @ Zn[nxt]), 1e-8) ** 2)
    C = Zn[centers].copy()
    for _ in range(3):
        assign = np.argmax(Zn @ C.T, axis=1)
        new_c = []
        for j in range(k):
            mem = np.where(assign == j)[0]
            if len(mem) == 0:
                new_c.append(centers[j])
            else:
                mu = Zn[mem].mean(axis=0)
                mu = mu / (np.linalg.norm(mu) + 1e-8)
                new_c.append(int(mem[np.argmax(Zn[mem] @ mu)]))
        centers = new_c
        C = Zn[centers]
    # Deduplicate if rare collision
    uniq = list(dict.fromkeys(centers))
    if len(uniq) < k:
        rem = [i for i in range(n) if i not in set(uniq)]
        uniq.extend(rem[: k - len(uniq)])
    return np.sort(np.array(uniq[:k], dtype=np.int64))


def select_dopt_qr(Y: np.ndarray, k: int):
    # Column-pivoted QR on centered Y^T (D x N) picks k maximally independent/volume-maximizing anchors!
    Yc = Y - Y.mean(axis=0, keepdims=True)
    # Use top-r SVD subspace (r = min(k, D)) then column-pivoted QR on V_r^T
    U, S, Vt = np.linalg.svd(Yc, full_matrices=False)
    r = min(k, Vt.shape[0])
    # Rank-revealing QR on rows of U[:, :r].T -> shape (r, N)
    _, _, piv = scipy_qr(U[:, :r].T, pivoting=True)
    if k <= len(piv):
        sel = piv[:k]
    else:
        sel = piv
    return np.sort(np.array(sel[:k], dtype=np.int64))


def select_pocket_vina(v_tr: np.ndarray, k: int):
    # Lowest (most negative) Vina scores = strongest predicted pocket binders
    order = np.argsort(v_tr)
    return np.sort(order[:k].astype(np.int64))


def select_hybrid_50_50(Y: np.ndarray, v_tr: np.ndarray, k: int):
    k_v = k // 2
    k_g = k - k_v
    top_v = list(np.argsort(v_tr)[:k_v])
    v_set = set(top_v)
    dopt_all = list(select_dopt_qr(Y, min(len(Y), k * 2)))
    # Re-run QR ordering on remaining pool so we pick k_g maximally diverse global anchors
    rem_idx = np.array([i for i in range(len(Y)) if i not in v_set], dtype=np.int64)
    sub_sel = select_dopt_qr(Y[rem_idx], k_g)
    glob_g = list(rem_idx[sub_sel])
    return np.sort(np.array(top_v + glob_g, dtype=np.int64))


def _dock_vina(t_s):
    target, smi = t_s
    try:
        res = dock_one((0, smi, target))
        return smi, res.get("vina")
    except Exception:
        return smi, None


def eval_on_subset(Yh_full, Y_te_full, sub_mask):
    # Evaluate both R@1 within top-64 AND FVE/cos on top-64 active-basin unseen mols!
    # Also compute R@1 against ALL 512 test mols for the top-64 queries (harder & apples-to-apples!).
    Yhq = F.normalize(Yh_full[sub_mask].float(), dim=1)
    Yte_n = F.normalize(Y_te_full.float(), dim=1)
    sim = Yhq @ Yte_n.T  # (n_sub, n_te)
    top1 = sim.argmax(dim=1).numpy()
    r1_vs_all = 100.0 * float(np.mean(top1 == sub_mask))
    m_sub = eval_pred(Yh_full[sub_mask], Y_te_full[sub_mask])
    return {"r1_vs_all512": round(r1_vs_all, 2), "fve": m_sub["fve"], "cos": m_sub["cos"]}


def main():
    t0 = time.time()
    torch.set_num_threads(8)
    pcat, bcat = build_cats()
    mfg = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)

    mols = json.loads((ROOT / "data/pilot1_molecules.json").read_text())
    all_smis = [Chem.MolToSmiles(Chem.MolFromSmiles(x["smiles"]), canonical=True, isomericSmiles=False) for x in mols]
    n_mols = len(all_smis)

    enc, tok = load_e3gnn_smiles_clip_e2e(str(ROOT / "external/coati/grande_closed.pkl"), device="cpu")
    enc.eval()
    Y_all, valid_coati = encode_coati_safe(enc, tok, all_smis)

    strats = ["random", "coati_fps", "coati_kmedoids", "coati_dopt_qr", "pocket_top_vina", "hybrid_50_50"]
    out = {"targets": {}, "summary_by_N": {}}

    for tgt in STD6:
        px_main = np.load(ROOT / f"data/protenix_base_{tgt}_main.npz")
        px_n2 = np.load(ROOT / f"data/protenix_base_{tgt}_noise2.npz")
        vina_rows = {r["idx"]: r for r in json.loads((ROOT / f"data/pilot1_vina_{tgt}.json").read_text())}
        ok = px_main["ok"][:n_mols].copy() & valid_coati
        full_tr = np.array([i for i in range(1536) if ok[i]])
        te_idx = np.array([i for i in range(1536, n_mols) if ok[i]])
        Y_tr_pool = Y_all[full_tr].numpy()
        Y_tr_pool_n = F.normalize(Y_all[full_tr], dim=1).numpy()
        Y_te = Y_all[te_idx]

        v_all = np.array([float(vina_rows[int(i)]["vina"]) if int(i) in vina_rows and vina_rows[int(i)].get("ok") else -5.0 for i in range(n_mols)])
        v_tr_pool = v_all[full_tr]
        v_te = v_all[te_idx]
        # Top-64 strongest-Vina unseen test molecules = active-basin test set!
        top64_te = np.argsort(v_te)[:64]

        tgt_out = {}
        for N in NS:
            n_out = {}
            for st_name in strats:
                n_draws = 3 if st_name == "random" else 1
                g_list, b_list = [], []
                for d_i in range(n_draws):
                    if st_name == "random":
                        rng = np.random.RandomState(17 + 100 * d_i + N)
                        rel = np.sort(rng.choice(len(full_tr), size=N, replace=False))
                    elif st_name == "coati_fps":
                        rel = select_fps(Y_tr_pool_n, N, seed=17)
                    elif st_name == "coati_kmedoids":
                        rel = select_kmeans_pp_medoids(Y_tr_pool_n, N, seed=17)
                    elif st_name == "coati_dopt_qr":
                        rel = select_dopt_qr(Y_tr_pool, N)
                    elif st_name == "pocket_top_vina":
                        rel = select_pocket_vina(v_tr_pool, N)
                    elif st_name == "hybrid_50_50":
                        rel = select_hybrid_50_50(Y_tr_pool, v_tr_pool, N)
                    tr = full_tr[rel]

                    X_px, X_px1, X_px2, _ = build_views(px_main, px_n2, n_mols, tr, ok)
                    st_px = stats_from_noise_cov(X_px[tr], X_px1, X_px2, eta=0.85)
                    W_px, _ = st_px.whitener(0.10)
                    Z_px = F.normalize(((X_px.to(maps.DT) - st_px.mu) @ W_px).float(), dim=1)
                    U_tr, U_te = Z_px[tr], Z_px[te_idx]
                    Y_tr = Y_all[tr]
                    tn = float(Y_tr.norm(dim=1).mean().item())

                    M_nw = maps.fit_ridge(U_tr, Y_tr)
                    Yh_nw = 0.5 * M_nw(U_te).float() + 0.5 * fit_rbf_pred(U_tr, Y_tr, U_te).float()
                    g_list.append(eval_pred(Yh_nw, Y_te))
                    b_list.append(eval_on_subset(Yh_nw, Y_te, top64_te))

                    # At N=256 on GEN4, generate real de novo Boltz-2 panels for pocket_top_vina & hybrid_50_50!
                    if N == 256 and tgt in GEN4 and st_name in ("pocket_top_vina", "hybrid_50_50"):
                        px_c = np.asarray(px_main["contact_prob"][:n_mols], dtype=np.float64)[tr]
                        v_tr = v_all[tr]
                        q_tr = np.array([float(mols[int(i)]["qed"]) for i in tr])
                        ha_tr = np.array([float(mols[int(i)]["heavy_atoms"]) for i in tr])
                        def zs(a): return (a - a.mean()) / (a.std() + 1e-8)
                        y_zbz = torch.tensor(0.35 * zs(px_c) - 0.70 * zs(v_tr) + 0.25 * zs(q_tr) - 0.25 * np.abs(ha_tr - 27.0) / 6.0, dtype=torch.float32)
                        gp = DifferentiableRBFGP(U_tr, y_zbz)
                        top_idx = torch.topk(y_zbz, 20).indices
                        torch.manual_seed(17)
                        U_opt = optimize_gp_points(U_tr, gp, U_tr[top_idx] + 0.05 * torch.randn_like(U_tr[top_idx]), n_steps=80, lr=0.04, beta=0.45, split_d=None)
                        fm, mu_fm, sd_fm = fit_flow_bridge(U_tr, Y_tr, steps=700, bs=128, lr=1e-3, seed=17)
                        Z_fm_opt = sample_flow(fm, mu_fm, sd_fm, U_opt, n_ode=24, n_avg=1, seed=17, noise_scale=0.85)
                        Z_nw_opt = 0.5 * M_nw(U_opt).float() + 0.5 * fit_rbf_pred(U_tr, Y_tr, U_opt).float()
                        Z_nw_opt = Z_nw_opt * (tn / (Z_nw_opt.norm(dim=1, keepdim=True) + 1e-8))
                        excl = set(all_smis[int(i)] for i in tr)
                        pan = []
                        for sub_arm, Zc in [(f"N256_{st_name}_FM", Z_fm_opt), (f"N256_{st_name}_NW", Z_nw_opt)]:
                            smis_c = decode_coati_lc16_clean(enc, tok, Zc, excl, pcat, bcat, n_stoch=15)
                            dk = {}
                            with ProcessPoolExecutor(max_workers=8) as ex:
                                for s, v in ex.map(_dock_vina, [(tgt, s) for s in smis_c]):
                                    if v is not None: dk[s] = v
                            rows_a = []
                            for s in smis_c:
                                if s not in dk: continue
                                m = Chem.MolFromSmiles(s)
                                q = float(QED.qed(m)); sa = float(sascorer.calculateScore(m)); mw = float(Descriptors.MolWt(m))
                                v = float(dk[s])
                                rows_a.append({
                                    "arm": sub_arm, "anchor_strategy": st_name, "smiles": s,
                                    "vina": round(v, 3), "qed": round(q, 3), "sa": round(sa, 2), "mw": round(mw, 1),
                                    "pains_free": True, "brenk_free": True, "pains_brenk_free": True,
                                    "rank_sc": round(-v + 1.5 * q - 0.35 * sa, 3),
                                })
                            rows_a.sort(key=lambda x: -x["rank_sc"])
                            picked, pfps = [], []
                            for c in rows_a:
                                fp = mfg.GetFingerprint(Chem.MolFromSmiles(c["smiles"]))
                                if all(DataStructs.TanimotoSimilarity(fp, pf) < 0.72 for pf in pfps):
                                    picked.append(c); pfps.append(fp)
                                if len(picked) == 5: break
                            for j, c in enumerate(picked):
                                c["label"] = f"ancsel_{tgt}_{sub_arm}_{j}"
                            pan.extend(picked)
                        p_out_pan = ROOT / f"data/boltz_panel_ancsel_n256_{st_name}_{tgt}.json"
                        p_out_pan.write_text(json.dumps(pan, indent=2) + "\n")
                        print(f"  [ANCSEL N=256 PANEL {tgt.upper()} {st_name}] Saved {p_out_pan} (n={len(pan)}, mean_Vina={np.mean([x['vina'] for x in pan]):.2f})", flush=True)

                n_out[st_name] = {
                    "global_r1": round(float(np.mean([x["r1"] for x in g_list])), 2),
                    "global_fve": round(float(np.mean([x["fve"] for x in g_list])), 4),
                    "global_cos": round(float(np.mean([x["cos"] for x in g_list])), 4),
                    "basin_top64_r1": round(float(np.mean([x["r1_vs_all512"] for x in b_list])), 2),
                    "basin_top64_fve": round(float(np.mean([x["fve"] for x in b_list])), 4),
                    "basin_top64_cos": round(float(np.mean([x["cos"] for x in b_list])), 4),
                }
            tgt_out[str(N)] = n_out
            print(
                f"[{tgt.upper():4s} N={N:3d}] Rand={n_out['random']['global_r1']:4.1f}%/{n_out['random']['basin_top64_r1']:4.1f}% | "
                f"FPS={n_out['coati_fps']['global_r1']:4.1f}%/{n_out['coati_fps']['basin_top64_r1']:4.1f}% | "
                f"kMed={n_out['coati_kmedoids']['global_r1']:4.1f}%/{n_out['coati_kmedoids']['basin_top64_r1']:4.1f}% | "
                f"DOpt={n_out['coati_dopt_qr']['global_r1']:4.1f}%/{n_out['coati_dopt_qr']['basin_top64_r1']:4.1f}% | "
                f"TopVina={n_out['pocket_top_vina']['global_r1']:4.1f}%/{n_out['pocket_top_vina']['basin_top64_r1']:4.1f}% | "
                f"Hyb50={n_out['hybrid_50_50']['global_r1']:4.1f}%/{n_out['hybrid_50_50']['basin_top64_r1']:4.1f}% (Global/BasinTop64 R@1)",
                flush=True,
            )
        out["targets"][tgt] = tgt_out

    for N in NS:
        sN = {}
        for st_name in strats:
            sN[st_name] = {
                k: round(float(np.mean([out["targets"][t][str(N)][st_name][k] for t in STD6])), 4)
                for k in ["global_r1", "global_fve", "global_cos", "basin_top64_r1", "basin_top64_fve", "basin_top64_cos"]
            }
        out["summary_by_N"][str(N)] = sN
        print(f"\n=== 6-TARGET MEAN AT N={N} (Global R@1 / FVE  |  Active-Basin Top-64 R@1 / FVE) ===", flush=True)
        for st_name in strats:
            x = sN[st_name]
            print(f"  {st_name:16s} | Global: R@1={x['global_r1']:5.2f}% FVE={x['global_fve']:+.4f} | Active-Basin Top64: R@1={x['basin_top64_r1']:5.2f}% FVE={x['basin_top64_fve']:+.4f}", flush=True)

    out["elapsed_s"] = round(time.time() - t0, 1)
    p_out = ROOT / "results/exp_anchor_selection_ablation.json"
    p_out.write_text(json.dumps(out, indent=2))
    print(f"SAVED {p_out} in {out['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()

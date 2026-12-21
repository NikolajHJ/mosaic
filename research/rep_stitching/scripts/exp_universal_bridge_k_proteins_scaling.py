"""Geometric Mechanism & Scaling Law of Zero-Shot Cross-Protein Universal Representation Stitching
across ALL 8 DBMol Targets (BRD4, 2P15, 3ZME, 4ZZN, 2IOK, 3A2I, 2V3D, 5L2M -> Frozen 142M COATI):

Directly answers the three fundamental geometric questions raised by our 93.68% 8-protein zero-shot result:
  1. K-Protein Scaling Law (K in {1, 2, 3, 5, 7} source proteins):
     How many training proteins K are needed for a universal Protenix Base -> COATI bridge to generalize
     zero-shot (N_paired = 0) to a brand-new unseen pocket + 512 unseen test molecules?
     (Evaluated over 4 random subsets of K source proteins per held-out target, for all 8 held-out targets!)
  2. Unlabeled Recentering Sample Complexity (k_unlab in {0, 1, 2, 4, 8, 16, 32, 64, 128, 512}):
     How many UNLABELED target-pocket forward passes are actually required to estimate mu_protein and
     eliminate the cross-protein shift? (Does k_unlab = 4 or 8 passes — <20 seconds on 1 GPU! — suffice?)
  3. 8x8 Cross-Protein Bridge Geometry Audit (Translation vs Rotation Decomposition):
     - Pairwise 8x8 cross-protein transfer matrix R@1(train on protein i -> zero-shot on protein j)
       BEFORE vs AFTER unlabeled mean recentering!
     - Cosine similarity between per-protein optimal linear bridge matrices W_i and W_j (Frobenius cos)
       and between per-protein mean shift vectors mu_i - mu_j vs within-protein ligand variance!
"""
import json, sys, time, types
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
from rdkit import Chem, RDLogger

from coati.models.io.coati import load_e3gnn_smiles_clip_e2e
from exp_coati_r2_medchem_clean import encode_coati_safe
from exp_zero_shot_lopo_universal_bridge import fast_primal_ridge
from ks import maps
from pilot1_stitch_eval import stats_from_noise_cov
from pilot12_boltz2_multimodel_cpu import build_views, eval_pred

RDLogger.DisableLog("rdApp.*")
ROOT = Path("/work3/s224177/stitching_mol_20261219")
ALL8 = ["brd4", "2p15", "3zme", "4zzn", "2iok", "3a2i", "2v3d", "5l2m"]
KS = [1, 2, 3, 5, 7]
K_UNLAB = [0, 1, 2, 4, 8, 16, 32, 64, 128, 512]


def fit_primal_ridge_W(X_tr: torch.Tensor, Y_tr: torch.Tensor):
    """Same exact primal Ridge as fast_primal_ridge, returning (predict_fn, W, mu_x, mu_y)."""
    X = X_tr.double(); Y = Y_tr.double()
    n, d = X.shape
    mu_x = X.mean(0, keepdim=True); mu_y = Y.mean(0, keepdim=True)
    Xc = X - mu_x; Yc = Y - mu_y
    evals, V = torch.linalg.eigh(Xc.T @ Xc)
    evals = evals.clamp_min(0.0)
    VtXY = V.T @ (Xc.T @ Yc)
    Y_norm2 = float((Yc ** 2).sum().item())
    best_gcv, best_lam = 1e30, 10.0
    mask = evals > 1e-10
    proj2 = (VtXY[mask] ** 2).sum(dim=1) / evals[mask]
    for lam in np.logspace(-2, 5, 29):
        shrink = evals / (evals + lam)
        rss = max(1e-12, Y_norm2 - float(((2.0 * shrink[mask] - shrink[mask] ** 2) * proj2).sum().item()))
        df = float(shrink.sum().item())
        denom = max(1e-6, 1.0 - df / n)
        gcv = rss / (denom * denom)
        if gcv < best_gcv:
            best_gcv, best_lam = gcv, float(lam)
    W = V @ (VtXY / (evals + best_lam).unsqueeze(1))
    def predict(Xq: torch.Tensor):
        return ((Xq.double() - mu_x) @ W + mu_y).float()
    return predict, W.float(), mu_x.float(), mu_y.float()


def main():
    t0 = time.time()
    torch.set_num_threads(8)
    mols = json.loads((ROOT / "data/pilot1_molecules.json").read_text())
    all_smis = [Chem.MolToSmiles(Chem.MolFromSmiles(x["smiles"]), canonical=True, isomericSmiles=False) for x in mols]
    n_mols = len(all_smis)

    enc, tok = load_e3gnn_smiles_clip_e2e(str(ROOT / "external/coati/grande_closed.pkl"), device="cpu")
    enc.eval()
    Y_all, valid_coati = encode_coati_safe(enc, tok, all_smis)

    data_t = {}
    for tgt in ALL8:
        px_main = np.load(ROOT / f"data/protenix_base_{tgt}_main.npz")
        px_n2 = np.load(ROOT / f"data/protenix_base_{tgt}_noise2.npz")
        ok = px_main["ok"][:n_mols].copy() & valid_coati
        tr = np.array([i for i in range(1536) if ok[i]])
        te = np.array([i for i in range(1536, n_mols) if ok[i]])
        X_px, X_px1, X_px2, _ = build_views(px_main, px_n2, n_mols, tr, ok)
        data_t[tgt] = {
            "tr": tr, "te": te,
            "X": X_px.float(), "X1": X_px1.float(), "X2": X_px2.float(),
            "mu_tr": X_px[tr].float().mean(0, keepdim=True),
        }

    # --- 1. Between-Protein Shift vs Within-Protein Variance Decomposition ---
    mus = torch.cat([data_t[t]["mu_tr"] for t in ALL8], dim=0)  # (8, 1280)
    between_var = float(((mus - mus.mean(0, keepdim=True)) ** 2).sum(dim=1).mean().item())
    within_var = float(np.mean([
        float(((data_t[t]["X"][data_t[t]["tr"]] - data_t[t]["mu_tr"]) ** 2).sum(dim=1).mean().item())
        for t in ALL8
    ]))
    between_frac = between_var / (between_var + within_var)
    print(f"[VARIANCE DECOMP] Between-protein mean shift var={between_var:.3f} ({between_frac*100:.1f}%) | Within-protein ligand var={within_var:.3f} ({(1-between_frac)*100:.1f}%)", flush=True)

    # --- 2. 8x8 Pairwise Transfer Matrix (K=1 single protein -> unseen protein!) & Bridge Weight Cosine ---
    # First compute shared pooled whitener across all 8 proteins for clean weight-space comparison
    X_all_ctr = torch.cat([data_t[t]["X"][data_t[t]["tr"]] - data_t[t]["mu_tr"] for t in ALL8], dim=0)
    X1_all = torch.cat([data_t[t]["X1"] for t in ALL8], dim=0)
    X2_all = torch.cat([data_t[t]["X2"] for t in ALL8], dim=0)
    st_glob = stats_from_noise_cov(X_all_ctr, X1_all, X2_all, eta=0.85)
    W_glob, _ = st_glob.whitener(0.10)

    per_prot_W = {}
    pair_raw = {i: {} for i in ALL8}
    pair_rec = {i: {} for i in ALL8}
    for src in ALL8:
        tr_s = data_t[src]["tr"]
        Xs = data_t[src]["X"][tr_s]
        Ys = Y_all[tr_s]
        # Single-protein raw model & centered-NW model (strictly using src's OWN whitener for zero leakage!)
        m_raw_s, _, _, _ = fit_primal_ridge_W(Xs, Ys)
        st_s = stats_from_noise_cov(Xs - data_t[src]["mu_tr"], data_t[src]["X1"], data_t[src]["X2"], eta=0.85)
        Ws_w, _ = st_s.whitener(0.10)
        Us_tr = F.normalize((((Xs - data_t[src]["mu_tr"]).to(maps.DT) - st_s.mu) @ Ws_w).float(), dim=1)
        m_nw_s, _, _, _ = fit_primal_ridge_W(Us_tr, Ys)

        # For weight-space alignment comparison in common coordinates:
        Us_common = F.normalize((((Xs - data_t[src]["mu_tr"]).to(maps.DT) - st_glob.mu) @ W_glob).float(), dim=1)
        _, W_c, _, _ = fit_primal_ridge_W(Us_common, Ys)
        per_prot_W[src] = W_c.reshape(-1)

        for dst in ALL8:
            te_d = data_t[dst]["te"]; tr_d = data_t[dst]["tr"]
            Xd_te = data_t[dst]["X"][te_d]; Yd_te = Y_all[te_d]
            pair_raw[src][dst] = eval_pred(m_raw_s(Xd_te), Yd_te)["r1"]
            rng = np.random.RandomState(17)
            u32 = tr_d[rng.choice(len(tr_d), size=32, replace=False)]
            mu_u32 = data_t[dst]["X"][u32].mean(0, keepdim=True)
            Ud_te = F.normalize((((Xd_te - mu_u32).to(maps.DT) - st_s.mu) @ Ws_w).float(), dim=1)
            pair_rec[src][dst] = eval_pred(m_nw_s(Ud_te), Yd_te)["r1"]

    off_raw = [pair_raw[i][j] for i in ALL8 for j in ALL8 if i != j]
    off_rec = [pair_rec[i][j] for i in ALL8 for j in ALL8 if i != j]
    diag_rec = [pair_rec[i][i] for i in ALL8]
    w_cos_mat = {i: {} for i in ALL8}
    off_wcos = []
    for i in ALL8:
        for j in ALL8:
            c = float(F.cosine_similarity(per_prot_W[i].unsqueeze(0), per_prot_W[j].unsqueeze(0)).item())
            w_cos_mat[i][j] = round(c, 4)
            if i != j:
                off_wcos.append(c)
    print(f"[8x8 K=1 SINGLE-PROTEIN TRANSFER] Off-diag Raw={np.mean(off_raw):.2f}% -> UnlabRecenter32={np.mean(off_rec):.2f}% (Diag={np.mean(diag_rec):.2f}%) | Bridge Weight Frobenius Cos={np.mean(off_wcos):.4f} (min={min(off_wcos):.4f}, max={max(off_wcos):.4f})", flush=True)

    # --- 3. K-Protein Scaling Law (K in {1, 2, 3, 5, 7}) & Unlabeled k_recenter Sweep (0..512)! ---
    k_prot_res = {str(K): {"raw_r1": [], "raw_fve": [], "rec32_r1": [], "rec32_fve": []} for K in KS}
    k_unlab_res = {str(ku): {"r1": [], "fve": [], "cos": []} for ku in K_UNLAB}

    for held in ALL8:
        others = [t for t in ALL8 if t != held]
        te_h = data_t[held]["te"]; tr_h = data_t[held]["tr"]
        Xh_te = data_t[held]["X"][te_h]; Yh_te = Y_all[te_h]

        for K in KS:
            n_draws = 1 if K == 7 else 4
            for d_i in range(n_draws):
                rng = np.random.RandomState(100 * K + d_i + ALL8.index(held))
                src_list = others if K == 7 else list(rng.choice(others, size=K, replace=False))
                Xp_raw = torch.cat([data_t[s]["X"][data_t[s]["tr"]] for s in src_list], dim=0)
                Xp_ctr = torch.cat([data_t[s]["X"][data_t[s]["tr"]] - data_t[s]["mu_tr"] for s in src_list], dim=0)
                X1p = torch.cat([data_t[s]["X1"] for s in src_list], dim=0)
                X2p = torch.cat([data_t[s]["X2"] for s in src_list], dim=0)
                Yp = torch.cat([Y_all[data_t[s]["tr"]] for s in src_list], dim=0)

                m_raw = fast_primal_ridge(Xp_raw, Yp)
                r_raw = eval_pred(m_raw(Xh_te), Yh_te)

                st_c = stats_from_noise_cov(Xp_ctr, X1p, X2p, eta=0.85)
                Wc, _ = st_c.whitener(0.10)
                Up_ctr = F.normalize(((Xp_ctr.to(maps.DT) - st_c.mu) @ Wc).float(), dim=1)
                m_cnw = fast_primal_ridge(Up_ctr, Yp)

                rng_u = np.random.RandomState(17)
                u32 = tr_h[rng_u.choice(len(tr_h), size=32, replace=False)]
                mu32 = data_t[held]["X"][u32].mean(0, keepdim=True)
                Uh_te32 = F.normalize((((Xh_te - mu32).to(maps.DT) - st_c.mu) @ Wc).float(), dim=1)
                r_rec32 = eval_pred(m_cnw(Uh_te32), Yh_te)

                k_prot_res[str(K)]["raw_r1"].append(r_raw["r1"])
                k_prot_res[str(K)]["raw_fve"].append(r_raw["fve"])
                k_prot_res[str(K)]["rec32_r1"].append(r_rec32["r1"])
                k_prot_res[str(K)]["rec32_fve"].append(r_rec32["fve"])

                # For K=7 (full LOPO universal bridge), sweep unlabeled recentering budget k_unlab = 0..512 (3 draws each)!
                if K == 7:
                    mu_pool_raw = Xp_raw.mean(0, keepdim=True)
                    for ku in K_UNLAB:
                        if ku == 0:
                            # Zero target passes: subtract source pool raw mean only!
                            Uh_0 = F.normalize((((Xh_te - mu_pool_raw).to(maps.DT) - st_c.mu) @ Wc).float(), dim=1)
                            rk = eval_pred(m_cnw(Uh_0), Yh_te)
                            k_unlab_res[str(ku)]["r1"].append(rk["r1"])
                            k_unlab_res[str(ku)]["fve"].append(rk["fve"])
                            k_unlab_res[str(ku)]["cos"].append(rk["cos"])
                        else:
                            sub_r1, sub_fve, sub_cos = [], [], []
                            for u_draw in range(5):
                                rgu = np.random.RandomState(17 + 31 * u_draw + ku)
                                uidx = tr_h[rgu.choice(len(tr_h), size=min(ku, len(tr_h)), replace=False)]
                                mu_k = data_t[held]["X"][uidx].mean(0, keepdim=True)
                                Uh_k = F.normalize((((Xh_te - mu_k).to(maps.DT) - st_c.mu) @ Wc).float(), dim=1)
                                rk = eval_pred(m_cnw(Uh_k), Yh_te)
                                sub_r1.append(rk["r1"]); sub_fve.append(rk["fve"]); sub_cos.append(rk["cos"])
                            k_unlab_res[str(ku)]["r1"].append(float(np.mean(sub_r1)))
                            k_unlab_res[str(ku)]["fve"].append(float(np.mean(sub_fve)))
                            k_unlab_res[str(ku)]["cos"].append(float(np.mean(sub_cos)))

    k_prot_summary = {}
    print("\n=== K-PROTEIN UNIVERSAL BRIDGE SCALING LAW (8 HELD-OUT DBMOL PROTEINS, N_paired=0) ===", flush=True)
    for K in KS:
        d = k_prot_res[str(K)]
        k_prot_summary[str(K)] = {
            "raw_r1_mean": round(float(np.mean(d["raw_r1"])), 2),
            "raw_fve_mean": round(float(np.mean(d["raw_fve"])), 4),
            "rec32_r1_mean": round(float(np.mean(d["rec32_r1"])), 2),
            "rec32_r1_sd": round(float(np.std(d["rec32_r1"])), 2),
            "rec32_fve_mean": round(float(np.mean(d["rec32_fve"])), 4),
        }
        s = k_prot_summary[str(K)]
        print(f"  K={K} source proteins | Raw R@1={s['raw_r1_mean']:5.2f}% (FVE={s['raw_fve_mean']:+.4f}) | UnlabRecenter32 R@1={s['rec32_r1_mean']:5.2f}%±{s['rec32_r1_sd']:.2f}% (FVE={s['rec32_fve_mean']:+.4f})", flush=True)

    k_unlab_summary = {}
    print("\n=== UNLABELED RECENTERING SAMPLE COMPLEXITY (K=7 LOPO UNIVERSAL BRIDGE, 8 HELD-OUT PROTEINS) ===", flush=True)
    for ku in K_UNLAB:
        d = k_unlab_res[str(ku)]
        k_unlab_summary[str(ku)] = {
            "r1_mean": round(float(np.mean(d["r1"])), 2),
            "fve_mean": round(float(np.mean(d["fve"])), 4),
            "cos_mean": round(float(np.mean(d["cos"])), 4),
        }
        s = k_unlab_summary[str(ku)]
        print(f"  k_unlabeled={ku:3d} target passes | R@1={s['r1_mean']:5.2f}% | FVE={s['fve_mean']:+.4f} | Cos={s['cos_mean']:.4f}", flush=True)

    out = {
        "variance_decomposition": {
            "between_protein_mean_var": round(between_var, 4),
            "within_protein_ligand_var": round(within_var, 4),
            "between_protein_var_frac": round(between_frac, 4),
        },
        "pairwise_8x8_k1": {
            "off_diag_raw_r1_mean": round(float(np.mean(off_raw)), 2),
            "off_diag_rec32_r1_mean": round(float(np.mean(off_rec)), 2),
            "diag_same_protein_r1_mean": round(float(np.mean(diag_rec)), 2),
            "bridge_weight_frobenius_cos_mean": round(float(np.mean(off_wcos)), 4),
            "bridge_weight_frobenius_cos_min": round(float(min(off_wcos)), 4),
            "bridge_weight_frobenius_cos_max": round(float(max(off_wcos)), 4),
            "matrix_raw_r1": pair_raw,
            "matrix_rec32_r1": pair_rec,
            "matrix_weight_cos": w_cos_mat,
        },
        "k_protein_scaling_8p": k_prot_summary,
        "k_unlabeled_recenter_curve_8p": k_unlab_summary,
        "elapsed_s": round(time.time() - t0, 1),
    }
    p_out = ROOT / "results/exp_universal_bridge_k_proteins_scaling.json"
    p_out.write_text(json.dumps(out, indent=2))
    print(f"SAVED {p_out} in {out['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()

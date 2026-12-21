"""Sample-Efficiency Scaling Law (N = 64, 128, 256, 512, 1024, 1536) for 100% Non-VAE
Single-Model Stitching (Frozen Protenix Base -> Frozen Published 142M COATI Transformer)
across all 6 standard-folding DBMol targets (BRD4, 2P15, 3ZME, 4ZZN, 2IOK, 3A2I).

Compares 5 bridges at every anchor budget N (3 random anchor draws for N <= 1024):
  1. nw_rbf (ours: Noise-Whitened Ridge + RBF)
  2. flow_matching (ours: Conditional Flow Matching velocity field)
  3. relrep_ridge_hybrid (ours; not published Moschella 2023)
  4. plain_ridge (raw Protenix Base Ridge)
  5. maiorca2024_irp_pinv (true published Maiorca et al. ICLR 2024 IRP without Ridge)

Also generates a strictly Zero-Boltz-2, 100% PAINS+Brenk-free de novo Boltz-2 evaluation panel
at the ultra-low anchor budget N = 256 (~12 min total Protenix Base compute on a new protein!)
for BRD4, 2P15, 3ZME, and 4ZZN to test real held-out Boltz-2 de novo binding at 6x lower anchor cost!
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
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import Descriptors, QED, rdFingerprintGenerator
from rdkit.Contrib.SA_Score import sascorer

from coati.models.io.coati import load_e3gnn_smiles_clip_e2e
from dock_pilot1_vina import dock_one
from exp_coati_denovo_pilot import decode_coati_batch, optimize_gp_points
from exp_coati_r2_medchem_clean import build_cats, encode_coati_safe
from exp_nonvae_coati_single_6p import decode_coati_lc16_clean
from exp_nonvae_flow_coati import fit_flow_bridge, sample_flow
from exp_stitch_ibm_smited import eval_smis
from ks import maps
from pilot1_multitarget_v3_eval import fit_rbf_pred
from pilot1_stitch_eval import stats_from_noise_cov
from pilot12_boltz2_multimodel_cpu import build_views, eval_pred
from pilot4_boltz2_guided_embed_opt import DifferentiableRBFGP

RDLogger.DisableLog("rdApp.*")
ROOT = Path("/work3/s224177/stitching_mol_20261219")
STD6 = ["brd4", "2p15", "3zme", "4zzn", "2iok", "3a2i"]
NS = [64, 128, 256, 512, 1024, 1536]
GEN_TARGETS = ["brd4", "2p15", "3zme", "4zzn"]


def maiorca2024_irp_pinv_pred(X_tr, Y_tr, X_te):
    # True published Maiorca et al. (ICLR 2024) Relative Representation pseudo-inverse (NO Ridge!)
    Xn_tr = F.normalize(X_tr.float(), dim=1)
    Xn_te = F.normalize(X_te.float(), dim=1)
    Yn_tr = F.normalize(Y_tr.float(), dim=1)
    R_te = Xn_te @ Xn_tr.T  # (n_te, N) cosine relative rep
    # Solve R_te ~= Yh_n @ Yn_tr.T via exact Moore-Penrose pseudo-inverse (no Ridge!)
    P = torch.linalg.pinv(Yn_tr.T)  # (N, D_y)
    Yh_n = R_te @ P
    tn = float(Y_tr.norm(dim=1).mean().item())
    return F.normalize(Yh_n, dim=1) * tn


def relrep_ridge_hybrid_pred(X_tr, Y_tr, X_te):
    Xn_tr = F.normalize(X_tr.float(), dim=1)
    Xn_te = F.normalize(X_te.float(), dim=1)
    R_tr = Xn_tr @ Xn_tr.T
    R_te = Xn_te @ Xn_tr.T
    M = maps.fit_ridge(R_tr, Y_tr)
    return M(R_te).float()


def _dock_vina(t_s):
    target, smi = t_s
    try:
        res = dock_one((0, smi, target))
        return smi, res.get("vina")
    except Exception:
        return smi, None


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

    out = {"targets": {}, "summary_by_N": {}}

    for tgt in STD6:
        tt0 = time.time()
        px_main = np.load(ROOT / f"data/protenix_base_{tgt}_main.npz")
        px_n2 = np.load(ROOT / f"data/protenix_base_{tgt}_noise2.npz")
        vina_rows = {r["idx"]: r for r in json.loads((ROOT / f"data/pilot1_vina_{tgt}.json").read_text())}
        ok = px_main["ok"][:n_mols].copy() & valid_coati
        full_tr = np.array([i for i in range(1536) if ok[i]])
        te_idx = np.array([i for i in range(1536, n_mols) if ok[i]])
        Y_te = Y_all[te_idx]
        te_smis = [all_smis[int(i)] for i in te_idx]

        tgt_res = {}
        for N in NS:
            n_draws = 1 if N >= len(full_tr) else 3
            draw_res = {m: [] for m in ["nw_rbf", "flow_matching", "relrep_ridge_hybrid", "plain_ridge", "maiorca2024_irp_pinv"]}
            for d_i in range(n_draws):
                rng = np.random.RandomState(17 + 100 * d_i + N)
                tr = full_tr if N >= len(full_tr) else np.sort(rng.choice(full_tr, size=N, replace=False))
                X_px, X_px1, X_px2, _ = build_views(px_main, px_n2, n_mols, tr, ok)
                st_px = stats_from_noise_cov(X_px[tr], X_px1, X_px2, eta=0.85)
                W_px, _ = st_px.whitener(0.10)
                Z_px = F.normalize(((X_px.to(maps.DT) - st_px.mu) @ W_px).float(), dim=1)
                U_tr, U_te = Z_px[tr], Z_px[te_idx]
                Y_tr = Y_all[tr]
                tn = float(Y_tr.norm(dim=1).mean().item())

                # 1. NW + RBF
                M_nw = maps.fit_ridge(U_tr, Y_tr)
                Yh_nw = 0.5 * M_nw(U_te).float() + 0.5 * fit_rbf_pred(U_tr, Y_tr, U_te).float()
                r_nw = eval_pred(Yh_nw, Y_te)

                # 2. Flow Matching (skip only if N=64? No, fast even at N=64 -> 600 steps!)
                fm, mu_fm, sd_fm = fit_flow_bridge(U_tr, Y_tr, steps=700, bs=min(128, N), lr=1e-3, seed=17 + d_i)
                Yh_fm = sample_flow(fm, mu_fm, sd_fm, U_te, n_ode=20, n_avg=1, seed=17 + d_i, noise_scale=0.85)
                r_fm = eval_pred(Yh_fm, Y_te)

                # 3. RelRep + Ridge hybrid (ours; not published Moschella 2023)
                Yh_rr = relrep_ridge_hybrid_pred(X_px[tr], Y_tr, X_px[te_idx])
                r_rr = eval_pred(Yh_rr, Y_te)

                # 4. Plain Ridge (raw)
                M_pr = maps.fit_ridge(X_px[tr].float(), Y_tr)
                Yh_pr = M_pr(X_px[te_idx].float()).float()
                r_pr = eval_pred(Yh_pr, Y_te)

                # 5. True Published Maiorca-2024 IRP (pinv, NO Ridge)
                Yh_m24 = maiorca2024_irp_pinv_pred(X_px[tr], Y_tr, X_px[te_idx])
                r_m24 = eval_pred(Yh_m24, Y_te)

                # Decode 128 unseen test mols on draw 0 for BRD4/2P15 to also measure zero-gallery DecTan vs N!
                if d_i == 0 and tgt in ("brd4", "2p15"):
                    sub_s = te_smis[:128]
                    for rdict, yh in [(r_nw, Yh_nw), (r_fm, Yh_fm), (r_rr, Yh_rr), (r_pr, Yh_pr), (r_m24, Yh_m24)]:
                        dec = decode_coati_batch(enc, tok, yh[:128].float(), device="cpu", batch_size=32, inv_temp=10.0, k=1, noise_scale=0.0)
                        rdict.update(eval_smis(dec, sub_s, mfg))

                draw_res["nw_rbf"].append(r_nw)
                draw_res["flow_matching"].append(r_fm)
                draw_res["relrep_ridge_hybrid"].append(r_rr)
                draw_res["plain_ridge"].append(r_pr)
                draw_res["maiorca2024_irp_pinv"].append(r_m24)

                # At N = 256 draw 0 for GEN_TARGETS, generate a real Zero-Boltz-2 100% PAINS+Brenk-free de novo panel!
                if N == 256 and d_i == 0 and tgt in GEN_TARGETS:
                    px_c = np.asarray(px_main["contact_prob"][:n_mols], dtype=np.float64)[tr]
                    v_tr = np.array([float(vina_rows[int(i)]["vina"]) if int(i) in vina_rows and vina_rows[int(i)].get("ok") else -6.0 for i in tr])
                    q_tr = np.array([float(mols[int(i)]["qed"]) for i in tr])
                    ha_tr = np.array([float(mols[int(i)]["heavy_atoms"]) for i in tr])
                    def zs(a): return (a - a.mean()) / (a.std() + 1e-8)
                    y_zbz = torch.tensor(0.35 * zs(px_c) - 0.70 * zs(v_tr) + 0.25 * zs(q_tr) - 0.25 * np.abs(ha_tr - 27.0) / 6.0, dtype=torch.float32)
                    gp = DifferentiableRBFGP(U_tr, y_zbz)
                    top_idx = torch.topk(y_zbz, 20).indices
                    torch.manual_seed(17)
                    U_opt = optimize_gp_points(U_tr, gp, U_tr[top_idx] + 0.05 * torch.randn_like(U_tr[top_idx]), n_steps=80, lr=0.04, beta=0.45, split_d=None)
                    Z_fm_opt = sample_flow(fm, mu_fm, sd_fm, U_opt, n_ode=24, n_avg=1, seed=17, noise_scale=0.85)
                    Z_nw_opt = 0.5 * M_nw(U_opt).float() + 0.5 * fit_rbf_pred(U_tr, Y_tr, U_opt).float()
                    Z_nw_opt = Z_nw_opt * (tn / (Z_nw_opt.norm(dim=1, keepdim=True) + 1e-8))
                    excl = set(all_smis[int(i)] for i in tr)
                    panel = []
                    for arm_name, Z_cand in [("COATI_N256_FlowMatching_NonVAE", Z_fm_opt), ("COATI_N256_NW_NormFix_NonVAE", Z_nw_opt)]:
                        smis_c = decode_coati_lc16_clean(enc, tok, Z_cand, excl, pcat, bcat, n_stoch=15)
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
                                "arm": arm_name, "smiles": s, "vina": round(v, 3),
                                "qed": round(q, 3), "sa": round(sa, 2), "mw": round(mw, 1),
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
                            c["label"] = f"n256_{tgt}_{arm_name}_{j}"
                        panel.extend(picked)
                    p_pan = ROOT / f"data/boltz_panel_nonvae_n256_{tgt}.json"
                    p_pan.write_text(json.dumps(panel, indent=2) + "\n")
                    print(f"  [N=256 DE NOVO PANEL {tgt.upper()}] Saved {p_pan} (n={len(panel)})", flush=True)

            # Aggregate draws for this N
            agg = {}
            for m, rlist in draw_res.items():
                agg[m] = {
                    "r1_mean": round(float(np.mean([x["r1"] for x in rlist])), 2),
                    "fve_mean": round(float(np.mean([x["fve"] for x in rlist])), 4),
                    "cos_mean": round(float(np.mean([x["cos"] for x in rlist])), 4),
                }
                if "valid_pct" in rlist[0]:
                    agg[m]["valid_pct_d0"] = rlist[0]["valid_pct"]
                    agg[m]["dec_tan_d0"] = rlist[0]["dec_tan_mean"]
                    agg[m]["exact_n_d0"] = rlist[0]["exact_n"]
            tgt_res[str(N)] = agg
            print(
                f"  [{tgt.upper():4s} N={N:4d}] NW+RBF R@1={agg['nw_rbf']['r1_mean']:5.1f}% FVE={agg['nw_rbf']['fve_mean']:+.3f} | "
                f"FM R@1={agg['flow_matching']['r1_mean']:5.1f}% | RelRep+R R@1={agg['relrep_ridge_hybrid']['r1_mean']:5.1f}% | "
                f"PlainR R@1={agg['plain_ridge']['r1_mean']:5.1f}% | Maiorca24 R@1={agg['maiorca2024_irp_pinv']['r1_mean']:5.1f}%",
                flush=True,
            )
        out["targets"][tgt] = tgt_res

    for N in NS:
        sN = {}
        for m in ["nw_rbf", "flow_matching", "relrep_ridge_hybrid", "plain_ridge", "maiorca2024_irp_pinv"]:
            sN[m] = {
                "r1_6p_mean": round(float(np.mean([out["targets"][t][str(N)][m]["r1_mean"] for t in STD6])), 2),
                "fve_6p_mean": round(float(np.mean([out["targets"][t][str(N)][m]["fve_mean"] for t in STD6])), 4),
                "cos_6p_mean": round(float(np.mean([out["targets"][t][str(N)][m]["cos_mean"] for t in STD6])), 4),
            }
        out["summary_by_N"][str(N)] = sN

    out["elapsed_s"] = round(time.time() - t0, 1)
    p_out = ROOT / "results/exp_nonvae_coati_scaling_law.json"
    p_out.write_text(json.dumps(out, indent=2))
    print(f"SAVED {p_out} in {out['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()

"""6th Decoder Benchmark (Two-Gate Law Direct Sibling Test):
Published IBM SELFIES-TED 2M (ibm-research/materials.selfies-ted2m, autoregressive BART +
4-layer RReLU projector/invprojector, z=128) — IBM's OWN autoregressive SELFIES sibling to
IBM SMI-TED Light 289M (non-autoregressive 1-shot MLP SMILES AE, z=768)!

Measures:
  1. Direct round-trip reconstruction on 512 unseen test mols.
  2. Gate 1 (Latent Chemical Smoothness): Spearman(dist_z, 1 - Morgan Tanimoto).
  3. Gate 2 (Latent Noise Perturbation Curve): Valid%, Exact%, DecTan under relative Gaussian noise
     sigma_rel in [0.0, 0.05, 0.10, 0.15, 0.20, 0.30, 0.50, 0.70] (identical protocol to SMI-TED & COATI!).
  4. Full 8-single + 4-multi zero-gallery stitching (NW+RBF, NormFix, Plain Ridge, Conditional Flow Matching).
"""
import json, sys, time
from pathlib import Path

sys.path.insert(0, "/work3/s224177/stitching_mol_20261219")
sys.path.insert(0, "/work3/s224177/stitching_mol_20261219/pydeps")
sys.path.insert(0, "/work3/s224177/stitching_mol_20261219/scripts")

import numpy as np, torch
import torch.nn.functional as F
from scipy.stats import spearmanr
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator

from exp_nonvae_flow_coati import fit_flow_bridge, sample_flow
from exp_stitch_ibm_smited import eval_smis
from ks import maps
from pilot1_multitarget_v3_eval import fit_rbf_pred
from pilot1_stitch_eval import stats_from_noise_cov
from pilot12_boltz2_multimodel_cpu import build_views, eval_pred
from selfies_ted2m_pure import PureSelfiesTed2M

RDLogger.DisableLog("rdApp.*")
ROOT = Path("/work3/s224177/stitching_mol_20261219")
ALL8 = ["brd4", "2p15", "3zme", "2iok", "3a2i", "4zzn", "2v3d", "5l2m"]
MUL4 = ["brd4", "2p15", "3zme", "4zzn"]


def main():
    t0 = time.time()
    torch.set_num_threads(8)
    mfg = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    mols = json.loads((ROOT / "data/pilot1_molecules.json").read_text())
    smis = [Chem.MolToSmiles(Chem.MolFromSmiles(x["smiles"]), canonical=True, isomericSmiles=False) for x in mols]
    n_mols = len(smis)
    te_smis = smis[1536:n_mols]

    model = PureSelfiesTed2M(proj_act="rrelu", use_pos_offset=2)
    Y_all = model.encode(smis, batch_size=64).float()
    Z_te = Y_all[1536:n_mols]
    rt = eval_smis(model.decode(Z_te, batch_size=64), te_smis, mfg)
    print(f"[IBM SELFIES-TED 2M Round-Trip 512] Valid={rt['valid_pct']:.1f}% Exact={rt['exact_pct']:.1f}% ({rt['exact_n']}/512) DecTan={rt['dec_tan_mean']:.3f} Arom={rt['arom_pct']:.1f}%", flush=True)

    # Gate 1: Smoothness
    fps = [mfg.GetFingerprint(Chem.MolFromSmiles(s)) for s in te_smis]
    Z_te_n = F.normalize(Z_te, dim=1)
    iu = np.triu_indices(len(te_smis), k=1)
    d_tan = np.array([1.0 - DataStructs.TanimotoSimilarity(fps[i], fps[j]) for i, j in zip(iu[0], iu[1])], dtype=np.float32)
    rho_euc = float(spearmanr(torch.cdist(Z_te, Z_te).numpy()[iu], d_tan).statistic)
    rho_cos = float(spearmanr((1.0 - (Z_te_n @ Z_te_n.T)).numpy()[iu], d_tan).statistic)
    print(f"[IBM SELFIES-TED 2M Smoothness] Spearman_Euc={rho_euc:.4f} | Spearman_Cos={rho_cos:.4f}", flush=True)

    # Gate 2: Direct Noise Perturbation Curve (128 unseen mols)
    sub_smis = te_smis[:128]
    Z_sub = Z_te[:128]
    z_std = float(Z_sub.std().item())
    noise_curve = {}
    for sig in [0.0, 0.05, 0.10, 0.15, 0.20, 0.30, 0.50, 0.70]:
        torch.manual_seed(17)
        Zp = Z_sub + sig * z_std * torch.randn_like(Z_sub)
        r = eval_smis(model.decode(Zp, batch_size=64), sub_smis, mfg)
        noise_curve[str(sig)] = r
        print(f"  [NOISE sigma={sig:.2f}*std] SELFIES-TED2M: Valid={r['valid_pct']:5.1f}% Exact={r['exact_pct']:5.1f}% DecTan={r['dec_tan_mean']:.3f} Arom={r['arom_pct']:5.1f}%", flush=True)

    out = {
        "model": "ibm-research/materials.selfies-ted2m (BART 2.2M + RReLU projector/invprojector, z=128, autoregressive SELFIES)",
        "round_trip_512": rt,
        "smoothness_512": {"spearman_euc": round(rho_euc, 4), "spearman_cos": round(rho_cos, 4)},
        "gate2_noise_curve_128": noise_curve,
        "single_8p": {},
        "multi_4p": {},
    }

    for tgt in ALL8:
        px_main = np.load(ROOT / f"data/protenix_base_{tgt}_main.npz")
        px_n2 = np.load(ROOT / f"data/protenix_base_{tgt}_noise2.npz")
        ok = px_main["ok"][:n_mols].copy()
        tr = np.array([i for i in range(1536) if ok[i]])
        te = np.array([i for i in range(1536, n_mols) if ok[i]])
        X_px, X_px1, X_px2, _ = build_views(px_main, px_n2, n_mols, tr, ok)
        st_px = stats_from_noise_cov(X_px[tr], X_px1, X_px2, eta=0.85)
        W_px, _ = st_px.whitener(0.10)
        Z_px = F.normalize(((X_px.to(maps.DT) - st_px.mu) @ W_px).float(), dim=1)
        U_tr, U_te = Z_px[tr], Z_px[te]
        Y_tr, Y_te = Y_all[tr], Y_all[te]
        tn = float(Y_tr.norm(dim=1).mean().item())
        tgt_smis = [smis[int(i)] for i in te]

        M_nw = maps.fit_ridge(U_tr, Y_tr)
        Yh_nw = 0.5 * M_nw(U_te).float() + 0.5 * fit_rbf_pred(U_tr, Y_tr, U_te).float()
        Yh_nr = Yh_nw * (tn / (Yh_nw.norm(dim=1, keepdim=True) + 1e-8))
        M_pr = maps.fit_ridge(X_px[tr].float(), Y_tr)
        Yh_pr = M_pr(X_px[te].float()).float()

        res = {
            "nw_rbf": {**eval_pred(Yh_nw, Y_te), **eval_smis(model.decode(Yh_nw, 64), tgt_smis, mfg)},
            "nw_rbf_normfix": {**eval_pred(Yh_nr, Y_te), **eval_smis(model.decode(Yh_nr, 64), tgt_smis, mfg)},
            "plain_ridge": {**eval_pred(Yh_pr, Y_te), **eval_smis(model.decode(Yh_pr, 64), tgt_smis, mfg)},
        }
        if tgt == "brd4":
            fm, mu_fm, sd_fm = fit_flow_bridge(U_tr, Y_tr, steps=900, bs=128, lr=1e-3, seed=17)
            Yh_fm = sample_flow(fm, mu_fm, sd_fm, U_te, n_ode=24, n_avg=1, seed=17, noise_scale=0.85)
            res["flow_matching"] = {**eval_pred(Yh_fm, Y_te), **eval_smis(model.decode(Yh_fm, 64), tgt_smis, mfg)}
        out["single_8p"][tgt] = res
        r = res["nw_rbf"]
        print(f"  [SINGLE {tgt.upper():4s}] NW+RBF: R@1={r['r1']:5.1f}% FVE={r['fve']:+.3f} Valid={r['valid_pct']:5.1f}% Exact={r['exact_n']} DecTan={r['dec_tan_mean']:.3f} Arom={r['arom_pct']:4.1f}%", flush=True)

    for tgt in MUL4:
        px_main = np.load(ROOT / f"data/protenix_base_{tgt}_main.npz")
        px_n2 = np.load(ROOT / f"data/protenix_base_{tgt}_noise2.npz")
        bz_main = np.load(ROOT / f"data/boltz2_{tgt}_main.npz")
        bz_n2 = np.load(ROOT / f"data/boltz2_{tgt}_noise2.npz")
        ok = px_main["ok"][:n_mols].copy() & bz_main["ok"][:n_mols]
        tr = np.array([i for i in range(1536) if ok[i]])
        te = np.array([i for i in range(1536, n_mols) if ok[i]])
        X_px, X_px1, X_px2, _ = build_views(px_main, px_n2, n_mols, tr, ok)
        X_bz, X_bz1, X_bz2, _ = build_views(bz_main, bz_n2, n_mols, tr, ok)
        st_px = stats_from_noise_cov(X_px[tr], X_px1, X_px2, eta=0.85)
        st_bz = stats_from_noise_cov(X_bz[tr], X_bz1, X_bz2, eta=1.00)
        W_px, _ = st_px.whitener(0.10); W_bz, _ = st_bz.whitener(0.10)
        Z_px = F.normalize(((X_px.to(maps.DT) - st_px.mu) @ W_px).float(), dim=1)
        Z_bz = F.normalize(((X_bz.to(maps.DT) - st_bz.mu) @ W_bz).float(), dim=1)
        U_tr = torch.cat([Z_px[tr], Z_bz[tr]], dim=1)
        U_te = torch.cat([Z_px[te], Z_bz[te]], dim=1)
        Y_tr, Y_te = Y_all[tr], Y_all[te]
        tn = float(Y_tr.norm(dim=1).mean().item())
        tgt_smis = [smis[int(i)] for i in te]

        M_nw = maps.fit_ridge(U_tr, Y_tr)
        Yh_nw = 0.5 * M_nw(U_te).float() + 0.5 * fit_rbf_pred(U_tr, Y_tr, U_te).float()
        Yh_nr = Yh_nw * (tn / (Yh_nw.norm(dim=1, keepdim=True) + 1e-8))
        res = {
            "nw_rbf": {**eval_pred(Yh_nw, Y_te), **eval_smis(model.decode(Yh_nw, 64), tgt_smis, mfg)},
            "nw_rbf_normfix": {**eval_pred(Yh_nr, Y_te), **eval_smis(model.decode(Yh_nr, 64), tgt_smis, mfg)},
        }
        if tgt == "brd4":
            fm, mu_fm, sd_fm = fit_flow_bridge(U_tr, Y_tr, steps=900, bs=128, lr=1e-3, seed=17)
            Yh_fm = sample_flow(fm, mu_fm, sd_fm, U_te, n_ode=24, n_avg=1, seed=17, noise_scale=0.85)
            res["flow_matching"] = {**eval_pred(Yh_fm, Y_te), **eval_smis(model.decode(Yh_fm, 64), tgt_smis, mfg)}
        out["multi_4p"][tgt] = res
        r = res["nw_rbf"]
        print(f"  [MULTI  {tgt.upper():4s}] NW+RBF: R@1={r['r1']:5.1f}% FVE={r['fve']:+.3f} Valid={r['valid_pct']:5.1f}% Exact={r['exact_n']} DecTan={r['dec_tan_mean']:.3f} Arom={r['arom_pct']:4.1f}%", flush=True)

    # Means
    out["single_8p_mean"] = {
        k: round(float(np.mean([out["single_8p"][t]["nw_rbf"][k] for t in ALL8])), 4)
        for k in ["r1", "fve", "valid_pct", "exact_pct", "dec_tan_mean", "arom_pct"]
    }
    out["multi_4p_mean"] = {
        k: round(float(np.mean([out["multi_4p"][t]["nw_rbf"][k] for t in MUL4])), 4)
        for k in ["r1", "fve", "valid_pct", "exact_pct", "dec_tan_mean", "arom_pct"]
    }
    out["elapsed_s"] = round(time.time() - t0, 1)
    p_out = ROOT / "results/exp_stitch_ibm_selfies_ted2m.json"
    p_out.write_text(json.dumps(out, indent=2))
    print(f"SAVED {p_out} in {out['elapsed_s']}s | single_mean={out['single_8p_mean']} | multi_mean={out['multi_4p_mean']}", flush=True)


if __name__ == "__main__":
    main()

"""5th Decoder Benchmark + 2-Gate Mechanistic Diagnosis:
Published Off-the-Shelf IBM SMI-TED Light (289M, 91M PubChem SMILES, z=768, non-autoregressive 1-shot AE)
vs Published COATI 142M (z=256, CLIP-contrastive autoregressive Transformer).

Measures:
  1. Direct round-trip reconstruction (512 unseen test mols).
  2. Latent Chemical Smoothness (Gate 1): Spearman(dist_z, 1 - Morgan Tanimoto).
  3. Latent Noise Perturbation Curve (Gate 2): Valid% and DecTan under relative Gaussian noise
     sigma_rel in [0.0, 0.05, 0.10, 0.15, 0.20, 0.30, 0.50, 0.70] comparing IBM SMI-TED 289M vs COATI 142M!
  4. Full 8-single + 4-multi zero-gallery stitching into IBM SMI-TED 289M (NW+RBF, Plain Ridge, Flow Matching rescue test).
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
from scipy.stats import spearmanr
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator

from coati.generative.coati_purifications import embed_smiles_batch
from coati.models.io.coati import load_e3gnn_smiles_clip_e2e
from exp_coati_denovo_pilot import decode_coati_batch
from exp_nonvae_flow_coati import fit_flow_bridge, sample_flow
from ks import maps
from pilot1_multitarget_v3_eval import fit_rbf_pred
from pilot1_stitch_eval import stats_from_noise_cov
from pilot12_boltz2_multimodel_cpu import build_views, eval_pred
from smi_ted_pure import PureSmiTedLight

RDLogger.DisableLog("rdApp.*")
ROOT = Path("/work3/s224177/stitching_mol_20261219")
ALL8 = ["brd4", "2p15", "3zme", "2iok", "3a2i", "4zzn", "2v3d", "5l2m"]
MUL4 = ["brd4", "2p15", "3zme", "4zzn"]


def eval_smis(pred_smis, true_smis, mfg):
    n = len(true_smis)
    valid, exact, arom = 0, 0, 0
    tans = []
    for p, t in zip(pred_smis, true_smis):
        mt = Chem.MolFromSmiles(t)
        fpt = mfg.GetFingerprint(mt)
        mp = Chem.MolFromSmiles(p) if p else None
        if mp is not None and len(Chem.GetMolFrags(mp)) == 1 and mp.GetNumHeavyAtoms() >= 3:
            valid += 1
            if any(a.GetIsAromatic() for a in mp.GetAtoms()):
                arom += 1
            can_p = Chem.MolToSmiles(mp, canonical=True, isomericSmiles=False)
            if can_p == t:
                exact += 1
            tans.append(float(DataStructs.TanimotoSimilarity(mfg.GetFingerprint(mp), fpt)))
        else:
            tans.append(0.0)
    return {
        "valid_pct": round(100.0 * valid / n, 2),
        "exact_n": int(exact),
        "exact_pct": round(100.0 * exact / n, 2),
        "arom_pct": round(100.0 * arom / max(valid, 1), 2),
        "dec_tan_mean": round(float(np.mean(tans)), 4),
    }


def main():
    t0 = time.time()
    torch.set_num_threads(8)
    mfg = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    mols = json.loads((ROOT / "data/pilot1_molecules.json").read_text())
    smis = [Chem.MolToSmiles(Chem.MolFromSmiles(x["smiles"]), canonical=True, isomericSmiles=False) for x in mols]
    n_mols = len(smis)
    te_smis = smis[1536:n_mols]

    model = PureSmiTedLight()
    Y_all = model.encode(smis, batch_size=64).float()
    rt = eval_smis(model.decode(Y_all[1536:n_mols], batch_size=64), te_smis, mfg)
    print(f"[IBM SMI-TED Round-Trip 512] Valid={rt['valid_pct']:.1f}% Exact={rt['exact_pct']:.1f}% ({rt['exact_n']}/512) Arom={rt['arom_pct']:.1f}%", flush=True)

    # Gate 1: Smoothness
    fps = [mfg.GetFingerprint(Chem.MolFromSmiles(s)) for s in te_smis]
    Z_te = Y_all[1536:n_mols]
    Z_te_n = F.normalize(Z_te, dim=1)
    iu = np.triu_indices(len(te_smis), k=1)
    d_tan = np.array([1.0 - DataStructs.TanimotoSimilarity(fps[i], fps[j]) for i, j in zip(iu[0], iu[1])], dtype=np.float32)
    rho_euc = float(spearmanr(torch.cdist(Z_te, Z_te).numpy()[iu], d_tan).statistic)
    rho_cos = float(spearmanr((1.0 - (Z_te_n @ Z_te_n.T)).numpy()[iu], d_tan).statistic)
    print(f"[IBM SMI-TED Smoothness] Spearman_Euc={rho_euc:.4f} | Spearman_Cos={rho_cos:.4f}", flush=True)

    # Gate 2: Direct Noise Perturbation Curve (128 unseen mols): IBM SMI-TED 289M vs Published COATI 142M!
    sub_smis = te_smis[:128]
    Z_smi_sub = Z_te[:128]
    smi_std = float(Z_smi_sub.std().item())

    enc_c, tok_c = load_e3gnn_smiles_clip_e2e(str(ROOT / "external/coati/grande_closed.pkl"), device="cpu")
    enc_c.eval()
    with torch.no_grad():
        Z_coati_sub = embed_smiles_batch(sub_smis, enc_c, tok_c).float()
    coati_std = float(Z_coati_sub.std().item())

    sigmas = [0.0, 0.05, 0.10, 0.15, 0.20, 0.30, 0.50, 0.70]
    noise_curve = {}
    for sig in sigmas:
        torch.manual_seed(17)
        Z_sp = Z_smi_sub + sig * smi_std * torch.randn_like(Z_smi_sub)
        r_s = eval_smis(model.decode(Z_sp, batch_size=64), sub_smis, mfg)
        torch.manual_seed(17)
        Z_cp = Z_coati_sub + sig * coati_std * torch.randn_like(Z_coati_sub)
        dec_c = decode_coati_batch(enc_c, tok_c, Z_cp, device="cpu", batch_size=32, inv_temp=10.0, k=1, noise_scale=0.0)
        r_c = eval_smis(dec_c, sub_smis, mfg)
        noise_curve[str(sig)] = {"smi_ted": r_s, "coati_142m": r_c}
        print(f"  [NOISE sigma={sig:.2f}*std] SMI-TED: Valid={r_s['valid_pct']:5.1f}% Exact={r_s['exact_pct']:5.1f}% DecTan={r_s['dec_tan_mean']:.3f} | COATI-142M: Valid={r_c['valid_pct']:5.1f}% Exact={r_c['exact_pct']:5.1f}% DecTan={r_c['dec_tan_mean']:.3f}", flush=True)

    out = {
        "model": "ibm-research/materials.smi-ted (smi-ted-Light_40.pt, 289M, z=768, non-autoregressive)",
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
        M_nw = maps.fit_ridge(U_tr, Y_tr)
        Yh_nw = 0.5 * M_nw(U_te).float() + 0.5 * fit_rbf_pred(U_tr, Y_tr, U_te).float()
        Yh_nr = Yh_nw * (tn / (Yh_nw.norm(dim=1, keepdim=True) + 1e-8))
        M_pr = maps.fit_ridge(X_px[tr].float(), Y_tr)
        Yh_pr = M_pr(X_px[te].float()).float()
        e_nw = eval_pred(Yh_nw, Y_te)
        e_pr = eval_pred(Yh_pr, Y_te)
        d_nw = eval_smis(model.decode(Yh_nw, batch_size=64), [smis[i] for i in te], mfg)
        d_nr = eval_smis(model.decode(Yh_nr, batch_size=64), [smis[i] for i in te], mfg)
        out["single_8p"][tgt] = {"nw_br_rbf": {**e_nw, **d_nw}, "nw_br_rbf_normfix": {**eval_pred(Yh_nr, Y_te), **d_nr}, "plain_ridge": e_pr}
        print(f"  [SMI-TED Single {tgt.upper():4s}] NW+RBF: R@1={e_nw['r1']:5.1f}% FVE={e_nw['fve']:+.3f} Valid={d_nw['valid_pct']:5.1f}% DecTan={d_nw['dec_tan_mean']:.4f}", flush=True)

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
        M_br = maps.fit_ridge(U_tr, Y_tr)
        Yh_nw = 0.5 * M_br(U_te).float() + 0.5 * fit_rbf_pred(U_tr, Y_tr, U_te).float()
        Yh_nr = Yh_nw * (tn / (Yh_nw.norm(dim=1, keepdim=True) + 1e-8))
        e_nw = eval_pred(Yh_nw, Y_te)
        d_nw = eval_smis(model.decode(Yh_nw, batch_size=64), [smis[i] for i in te], mfg)
        d_nr = eval_smis(model.decode(Yh_nr, batch_size=64), [smis[i] for i in te], mfg)
        # Also test Conditional Flow Matching on BRD4 multi to check if on-manifold sampling rescues SMI-TED!
        fm_res = None
        if tgt == "brd4":
            fm, mu_fm, sd_fm = fit_flow_bridge(U_tr, Y_tr, steps=900, bs=128, lr=1e-3, seed=17)
            Yh_fm = sample_flow(fm, mu_fm, sd_fm, U_te, n_ode=24, n_avg=1, seed=17, noise_scale=0.85)
            fm_res = {**eval_pred(Yh_fm, Y_te), **eval_smis(model.decode(Yh_fm, batch_size=64), [smis[i] for i in te], mfg)}
            print(f"  [SMI-TED Multi  BRD4 FLOW RESCUE] R@1={fm_res['r1']:5.1f}% FVE={fm_res['fve']:+.3f} Valid={fm_res['valid_pct']:5.1f}% Exact={fm_res['exact_n']} DecTan={fm_res['dec_tan_mean']:.4f}", flush=True)
        out["multi_4p"][tgt] = {"nw_br_rbf": {**e_nw, **d_nw}, "nw_br_rbf_normfix": {**eval_pred(Yh_nr, Y_te), **d_nr}, **({"flow_matching": fm_res} if fm_res else {})}
        print(f"  [SMI-TED Multi  {tgt.upper():4s}] NW+RBF: R@1={e_nw['r1']:5.1f}% FVE={e_nw['fve']:+.3f} Valid={d_nw['valid_pct']:5.1f}% Exact={d_nw['exact_n']} DecTan={d_nw['dec_tan_mean']:.4f}", flush=True)

    out["single_8p_avg"] = {
        "nw_r1": round(float(np.mean([v["nw_br_rbf"]["r1"] for v in out["single_8p"].values()])), 2),
        "nw_fve": round(float(np.mean([v["nw_br_rbf"]["fve"] for v in out["single_8p"].values()])), 4),
        "nw_valid_pct": round(float(np.mean([v["nw_br_rbf"]["valid_pct"] for v in out["single_8p"].values()])), 2),
        "nw_dectan": round(float(np.mean([v["nw_br_rbf"]["dec_tan_mean"] for v in out["single_8p"].values()])), 4),
        "nw_exact_total": int(sum(v["nw_br_rbf"]["exact_n"] for v in out["single_8p"].values())),
        "pr_r1": round(float(np.mean([v["plain_ridge"]["r1"] for v in out["single_8p"].values()])), 2),
    }
    out["multi_4p_avg"] = {
        "nw_r1": round(float(np.mean([v["nw_br_rbf"]["r1"] for v in out["multi_4p"].values()])), 2),
        "nw_fve": round(float(np.mean([v["nw_br_rbf"]["fve"] for v in out["multi_4p"].values()])), 4),
        "nw_valid_pct": round(float(np.mean([v["nw_br_rbf"]["valid_pct"] for v in out["multi_4p"].values()])), 2),
        "nw_dectan": round(float(np.mean([v["nw_br_rbf"]["dec_tan_mean"] for v in out["multi_4p"].values()])), 4),
        "nw_exact_total": int(sum(v["nw_br_rbf"]["exact_n"] for v in out["multi_4p"].values())),
    }
    out["elapsed_s"] = round(time.time() - t0, 1)
    out_p = ROOT / "results/exp_stitch_ibm_smited.json"
    out_p.write_text(json.dumps(out, indent=2) + "\n")
    print(f"SAVED {out_p} in {out['elapsed_s']}s", flush=True)

if __name__ == "__main__":
    main()

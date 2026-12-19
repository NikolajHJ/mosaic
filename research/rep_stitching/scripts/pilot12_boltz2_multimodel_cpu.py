"""Pilot 1 & 2 on Boltz-2 Trunk + Multi-Model (Protenix Base + Boltz-2) Stitching on BRD4.

Tests three key hypotheses on 512 scaffold-disjoint unseen molecules:
  1. Direct Boltz-2 Trunk -> ChemMetricSelfiesVAE-v2 alignment (plain vs conformer noise whitening vs combined eta sweep + pocket-anchor ablation).
  2. Multi-Model Fusion (Protenix Base + Boltz-2) via joint combined-whitened Ridge & BlockRidge -> ChemMetricSelfiesVAE-v2.
  3. Cross-Structure-Model Stitching (Protenix Base <-> Boltz-2) directly in protein-pocket representation space!
  4. Pilot 2 De Novo Design directly in Boltz-2 Trunk space AND in Multi-Model (Protenix Base + Boltz-2) space,
     using Ligand-Efficiency (LE) + Contact + QED - SA steering + Gallery-Denoised Decoding, evaluated by GNINA Vina!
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
from dock_pilot1_vina import dock_one
from pilot1_deep_ablation import gallery_denoise
from pilot1_stitch_eval import pca_project, stats_from_noise_cov
from pilot2_hallucinate_stitch import fit_whitened_direction
from train_selfies_vae import SelfiesVAE, encode_dataset, tokens_to_smiles

RDLogger.DisableLog("rdApp.*")
ROOT = Path("/work3/s224177/stitching_mol_20261219")


def build_views(npz_main, npz_n2, n_mols, tr_idx, ok_mask):
    def lv(key, arr=npz_main, sl=slice(0, n_mols)):
        return torch.from_numpy(arr[key][sl].astype(np.float32))

    s_lig = torch.cat([lv("s_lig_mean"), lv("s_lig_max"), lv("s_lig_std"), lv("s_lig_cw")], dim=1)
    s_p_raw = lv("s_pocket_flat")
    s_p, mu_sp, V_sp = pca_project(s_p_raw[tr_idx], s_p_raw, k=256)
    s_p, mu_sp, V_sp = s_p.float(), mu_sp.float(), V_sp.float()
    z_pl_r = torch.cat([lv("z_pocket_lig_mean"), lv("z_pocket_lig_max")], dim=1)
    z_pl, mu_zpl, V_zpl = pca_project(z_pl_r[tr_idx], z_pl_r, k=256)
    z_pl, mu_zpl, V_zpl = z_pl.float(), mu_zpl.float(), V_zpl.float()
    z_ll = torch.cat([lv("z_lig_self_mean"), lv("z_lig_self_max")], dim=1)
    X_all = torch.cat([s_lig, s_p, z_pl, z_ll], dim=1)

    n_noise = len(npz_n2["ok"])
    nw_idx = np.where(ok_mask[:n_noise] & npz_n2["ok"])[0]
    s_lig_n2 = torch.cat([lv("s_lig_mean", npz_n2, slice(0, n_noise)), lv("s_lig_max", npz_n2, slice(0, n_noise)),
                          lv("s_lig_std", npz_n2, slice(0, n_noise)), lv("s_lig_cw", npz_n2, slice(0, n_noise))], dim=1)
    s_p_n2 = (lv("s_pocket_flat", npz_n2, slice(0, n_noise)) - mu_sp) @ V_sp
    z_pl_n2 = (torch.cat([lv("z_pocket_lig_mean", npz_n2, slice(0, n_noise)), lv("z_pocket_lig_max", npz_n2, slice(0, n_noise))], dim=1) - mu_zpl) @ V_zpl
    z_ll_n2 = torch.cat([lv("z_lig_self_mean", npz_n2, slice(0, n_noise)), lv("z_lig_self_max", npz_n2, slice(0, n_noise))], dim=1)
    X_n2 = torch.cat([s_lig_n2, s_p_n2, z_pl_n2, z_ll_n2], dim=1)

    return X_all, X_all[nw_idx], X_n2[nw_idx], len(nw_idx)


def eval_pred(Yh, Y_te, mu_t=None):
    Yh = Yh.float()
    Yt = Y_te.float()
    if mu_t is None:
        mu_t = Yt.mean(dim=0, keepdim=True)
    else:
        mu_t = mu_t.float()
    cos = float(F.cosine_similarity(Yh - mu_t, Yt - mu_t, dim=1).mean().item())
    fve = 1.0 - ((Yt - Yh) ** 2).sum().item() / max(((Yt - mu_t) ** 2).sum().item(), 1e-12)
    sim = F.normalize(Yh - mu_t, dim=1) @ F.normalize(Yt - mu_t, dim=1).T
    ranks = (sim > sim.diag().unsqueeze(1)).sum(dim=1)
    r1 = float((ranks == 0).float().mean().item()) * 100.0
    r10 = float((ranks < 10).float().mean().item()) * 100.0
    return {"r1": round(r1, 2), "r10": round(r10, 2), "cos": round(cos, 4), "fve": round(fve, 4)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", default="brd4")
    ap.add_argument("--n-per-arm", type=int, default=32)
    ap.add_argument("--workers", type=int, default=24)
    args = ap.parse_args()

    t0 = time.time()
    torch.set_num_threads(8)
    mols = json.loads((ROOT / "data/pilot1_molecules.json").read_text())
    refs = json.loads((ROOT / "data/reference_ligands.json").read_text())
    corpus = json.loads((ROOT / "data/vae_corpus.json").read_text())
    vina_rows = json.loads((ROOT / f"data/pilot1_vina_{args.target}.json").read_text())
    vina_by_idx = {r["idx"]: r for r in vina_rows}

    px_main = np.load(ROOT / f"data/protenix_base_{args.target}_main.npz")
    px_n2 = np.load(ROOT / f"data/protenix_base_{args.target}_noise2.npz")
    bz_main = np.load(ROOT / f"data/boltz2_{args.target}_main.npz")
    bz_n2 = np.load(ROOT / f"data/boltz2_{args.target}_noise2.npz")

    n_mols = len(mols)
    ok_px = px_main["ok"][:n_mols]
    ok_bz = bz_main["ok"][:n_mols]
    ok_both = ok_px & ok_bz
    tr_idx = np.array([i for i in range(1536) if ok_both[i]])
    te_idx = np.array([i for i in range(1536, n_mols) if ok_both[i]])
    print(f"[{args.target}] Shared ok={int(ok_both.sum())}/{n_mols} (train={len(tr_idx)}, test={len(te_idx)})", flush=True)

    ckpt = torch.load(ROOT / "models/selfies_vae_chem_v2_z160.pt", map_location="cpu", weights_only=True)
    vocab = ckpt["vocab"]
    tok2id = {t: i for i, t in enumerate(vocab)}
    vae = SelfiesVAE(len(vocab), ckpt["emb_dim"], ckpt["hid_dim"], ckpt["z_dim"], ckpt["max_len"]).eval()
    vae.load_state_dict(ckpt["state_dict"])

    def encode_rows(rows):
        xt = encode_dataset(rows, tok2id, ckpt["max_len"])
        zs = []
        with torch.no_grad():
            for i in range(0, len(xt), 512):
                zs.append(vae.encode(xt[i : i + 512].long())[0])
        return torch.cat(zs, dim=0)

    Y_vae = encode_rows([(m["smiles"], m["selfies"], m["heavy_atoms"], m["qed"]) for m in mols])
    gal_rows = corpus["train"][:16384]
    Y_gal = encode_rows(gal_rows)
    gal_set = set(r[0] for r in gal_rows)

    X_px, X_px1, X_px2, n_nw_px = build_views(px_main, px_n2, n_mols, tr_idx, ok_both)
    X_bz, X_bz1, X_bz2, n_nw_bz = build_views(bz_main, bz_n2, n_mols, tr_idx, ok_both)

    # Normalize block scales before joint concatenation
    std_px = X_px[tr_idx].std().clamp(min=1e-6)
    std_bz = X_bz[tr_idx].std().clamp(min=1e-6)
    X_px_s = X_px / std_px
    X_bz_s = X_bz / std_bz
    X_joint = torch.cat([X_px_s, X_bz_s], dim=1)

    # Joint noise pairs: align min shared noise count
    n_nw_j = min(len(X_px1), len(X_bz1))
    X_j1 = torch.cat([X_px1[:n_nw_j] / std_px, X_bz1[:n_nw_j] / std_bz], dim=1)
    X_j2 = torch.cat([X_px2[:n_nw_j] / std_px, X_bz2[:n_nw_j] / std_bz], dim=1)

    p1 = {"n_tr": int(len(tr_idx)), "n_te": int(len(te_idx)), "n_nw_px": n_nw_px, "n_nw_bz": n_nw_bz, "runs": {}}

    st_vae = maps.Stats(Y_vae[tr_idx])
    # 1. Pilot 1 eta sweep for Boltz-2 alone, Protenix Base alone, and Joint (Protenix Base + Boltz-2)
    print("\n=== PILOT 1: BOLTZ-2 vs PROTENIX BASE vs MULTI-MODEL (Protenix Base + Boltz-2) ===", flush=True)
    for model_name, Xm, X1m, X2m in [
        ("protenix_base", X_px, X_px1, X_px2),
        ("boltz2_trunk", X_bz, X_bz1, X_bz2),
        ("joint_px_boltz2", X_joint, X_j1, X_j2),
    ]:
        for eta in [0.0, 0.50, 0.75, 1.0]:
            Sx = stats_from_noise_cov(Xm[tr_idx], X1m, X2m, eta=eta) if eta > 0 else maps.Stats(Xm[tr_idx])
            M = maps.fit_wridge(Xm[tr_idx], Y_vae[tr_idx], Sx, st_vae, gamma=0.10, alpha=None)
            m_res = eval_pred(M(Xm[te_idx]), Y_vae[te_idx], st_vae.mu)
            key = f"{model_name}_eta{int(eta*100):03d}"
            p1["runs"][key] = m_res
            print(f"  {key:28s} | R@1={m_res['r1']:5.2f}% | R@10={m_res['r10']:5.2f}% | cos={m_res['cos']:.4f} | FVE={m_res['fve']:+.4f}", flush=True)

    # BlockRidge fusion of Protenix Base + Boltz-2 (unrescaled + rescaled)
    for rsc in (False, True):
        M_br = maps.BlockRidge([X_px_s[tr_idx], X_bz_s[tr_idx]], Y_vae[tr_idx], rescale=rsc)
        br_res = eval_pred(M_br([X_px_s[te_idx], X_bz_s[te_idx]]).float(), Y_vae[te_idx], st_vae.mu)
        k_br = f"blockridge_px_bz_rsc{int(rsc)}"
        p1["runs"][k_br] = br_res
        print(f"  {k_br:28s} | R@1={br_res['r1']:5.2f}% | R@10={br_res['r10']:5.2f}% | cos={br_res['cos']:.4f} | FVE={br_res['fve']:+.4f}", flush=True)

    # 2. Cross-Structure-Model Alignment: Protenix Base <-> Boltz-2 (on 160-d PCA of ligand+pocket representation)
    Y_bz_pca, _, _ = pca_project(X_bz[tr_idx], X_bz, k=160)
    Y_bz_pca = Y_bz_pca.float()
    Y_px_pca, _, _ = pca_project(X_px[tr_idx], X_px, k=160)
    Y_px_pca = Y_px_pca.float()
    Sx_px75 = stats_from_noise_cov(X_px[tr_idx], X_px1, X_px2, eta=0.75)
    Sx_bz75 = stats_from_noise_cov(X_bz[tr_idx], X_bz1, X_bz2, eta=0.75)
    st_bz_pca = maps.Stats(Y_bz_pca[tr_idx])
    st_px_pca = maps.Stats(Y_px_pca[tr_idx])
    M_px2bz = maps.fit_wridge(X_px[tr_idx], Y_bz_pca[tr_idx], Sx_px75, st_bz_pca, gamma=0.10, alpha=None)
    M_bz2px = maps.fit_wridge(X_bz[tr_idx], Y_px_pca[tr_idx], Sx_bz75, st_px_pca, gamma=0.10, alpha=None)
    p1["cross_structure"] = {
        "protenix_to_boltz2_pca160": eval_pred(M_px2bz(X_px[te_idx]), Y_bz_pca[te_idx], st_bz_pca.mu),
        "boltz2_to_protenix_pca160": eval_pred(M_bz2px(X_bz[te_idx]), Y_px_pca[te_idx], st_px_pca.mu),
    }
    print("\n=== CROSS-STRUCTURE-MODEL STITCHING (Protenix Base <-> Boltz-2, 512 unseen scaffolds) ===", flush=True)
    for k, v in p1["cross_structure"].items():
        print(f"  {k:28s} | R@1={v['r1']:5.2f}% | R@10={v['r10']:5.2f}% | cos={v['cos']:.4f} | FVE={v['fve']:+.4f}", flush=True)

    # 3. Pilot 2 De Novo Design directly in Boltz-2 Trunk space AND Joint (Protenix Base + Boltz-2) space!
    vina_tr = np.array([vina_by_idx[i]["vina"] if (i in vina_by_idx and vina_by_idx[i]["ok"]) else -6.0 for i in tr_idx], dtype=np.float64)
    ha_tr = np.array([mols[i]["heavy_atoms"] for i in tr_idx], dtype=np.float64)
    le_tr = -vina_tr / np.maximum(ha_tr, 10.0)
    qed_tr = np.array([mols[i]["qed"] for i in tr_idx], dtype=np.float64)
    sa_tr = np.array([sascorer.calculateScore(Chem.MolFromSmiles(mols[i]["smiles"])) for i in tr_idx], dtype=np.float64)
    px_c_tr = px_main["contact_prob"][tr_idx].astype(np.float64)
    bz_c_tr = bz_main["pocket_contact_mean"][tr_idx].astype(np.float64)

    def zscore(a):
        return (a - a.mean()) / max(a.std(), 1e-8)

    s_bz_only = zscore(bz_c_tr)
    s_bz_le = 0.30 * zscore(bz_c_tr) + 0.25 * zscore(-vina_tr) + 0.25 * zscore(le_tr) + 0.12 * zscore(qed_tr) + 0.08 * zscore(-sa_tr)
    s_j_only = 0.50 * zscore(px_c_tr) + 0.50 * zscore(bz_c_tr)
    s_j_le = 0.20 * zscore(px_c_tr) + 0.20 * zscore(bz_c_tr) + 0.25 * zscore(le_tr) + 0.18 * zscore(-vina_tr) + 0.10 * zscore(qed_tr) + 0.07 * zscore(-sa_tr)

    Sx_j75 = stats_from_noise_cov(X_joint[tr_idx], X_j1, X_j2, eta=0.75)
    M_bz = maps.fit_wridge(X_bz[tr_idx], Y_vae[tr_idx], Sx_bz75, st_vae, gamma=0.10, alpha=None)
    M_joint = maps.fit_wridge(X_joint[tr_idx], Y_vae[tr_idx], Sx_j75, st_vae, gamma=0.10, alpha=None)

    def make_steered(X_tr_m, st_m, M_map, score_vec, n_pts=32, w_gal=0.50, k_gal=4, seed=20261225):
        Ws, Ws_inv = st_m.whitener(0.10)
        Xw = (X_tr_m.to(maps.DT) - st_m.mu) @ Ws
        med_rad = float(Xw.norm(dim=1).median().item())
        w_unit, _, _ = fit_whitened_direction(X_tr_m, score_vec, st_m, gamma=0.10, lam=0.2)
        g = torch.Generator().manual_seed(seed)
        pts = []
        for k_i in range(n_pts):
            alpha = med_rad * (0.40 + 0.50 * (k_i / max(n_pts - 1, 1)))
            eps = torch.randn(Xw.shape[1], generator=g, dtype=maps.DT)
            eps = eps - (eps @ w_unit) * w_unit
            eps = eps / eps.norm().clamp_min(1e-12) * (0.50 * med_rad)
            xw = alpha * w_unit + eps
            xw = xw * (med_rad / xw.norm().clamp_min(1e-12))
            pts.append(st_m.mu + xw @ Ws_inv)
        X_star = torch.stack(pts, dim=0)
        Z = M_map(X_star).float()
        if w_gal > 0:
            Z = gallery_denoise(Z, Y_gal, st_vae.mu, w=w_gal, k=k_gal, tau=0.06)
        return Z

    arms_Z = {
        "boltz2_B1_contact_only_w00": make_steered(X_bz[tr_idx], Sx_bz75, M_bz, s_bz_only, args.n_per_arm, w_gal=0.0, seed=101),
        "boltz2_B1_contact_only_gal50": make_steered(X_bz[tr_idx], Sx_bz75, M_bz, s_bz_only, args.n_per_arm, w_gal=0.50, k_gal=4, seed=102),
        "boltz2_B3_LE_pareto_w00": make_steered(X_bz[tr_idx], Sx_bz75, M_bz, s_bz_le, args.n_per_arm, w_gal=0.0, seed=103),
        "boltz2_B3_LE_pareto_gal50": make_steered(X_bz[tr_idx], Sx_bz75, M_bz, s_bz_le, args.n_per_arm, w_gal=0.50, k_gal=4, seed=104),
        "joint_px_bz_B1_contact_gal50": make_steered(X_joint[tr_idx], Sx_j75, M_joint, s_j_only, args.n_per_arm, w_gal=0.50, k_gal=4, seed=105),
        "joint_px_bz_B3_LE_pareto_gal50": make_steered(X_joint[tr_idx], Sx_j75, M_joint, s_j_le, args.n_per_arm, w_gal=0.50, k_gal=4, seed=106),
    }

    mfg = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    ref_fp = mfg.GetFingerprint(Chem.MolFromSmiles(refs[args.target]["smiles"]))
    anchor_smis = set(m["smiles"] for m in mols[:1536])

    decoded_by_arm = {}
    unique_to_dock = {}
    for arm, Z in arms_Z.items():
        with torch.no_grad():
            toks = vae.decode_greedy(Z)
        smis = [tokens_to_smiles(row, vocab) for row in toks]
        rows = []
        for s in smis:
            mol = Chem.MolFromSmiles(s) if s else None
            if mol is None or mol.GetNumHeavyAtoms() < 8:
                continue
            cs = Chem.MolToSmiles(mol, canonical=True)
            rows.append({
                "smiles": cs,
                "heavy_atoms": mol.GetNumHeavyAtoms(),
                "qed": float(QED.qed(mol)),
                "sa": float(sascorer.calculateScore(mol)),
                "ref_tan": float(DataStructs.TanimotoSimilarity(mfg.GetFingerprint(mol), ref_fp)),
                "novel_anc": cs not in anchor_smis,
                "novel_gal": cs not in gal_set,
            })
            unique_to_dock[cs] = None
        decoded_by_arm[arm] = rows

    print(f"\n[Pilot 2 Boltz-2 / Joint] Decoded {len(unique_to_dock)} unique mols across {len(arms_Z)} arms. Docking...", flush=True)
    smis_list = list(unique_to_dock.keys())
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
        vres = list(ex.map(dock_one, [(i, s, args.target, "none") for i, s in enumerate(smis_list)], chunksize=2))
    for s, res in zip(smis_list, vres):
        unique_to_dock[s] = res["vina"] if res.get("ok") else None

    p2_summary = {}
    print(f"\n=== PILOT 2 BOLTZ-2 & MULTI-MODEL SUMMARY ({args.target.upper()}) ===", flush=True)
    for arm, rows in decoded_by_arm.items():
        scored = []
        for r in rows:
            v = unique_to_dock.get(r["smiles"])
            if v is not None:
                r2 = dict(r)
                r2["vina"] = float(v)
                r2["le"] = float(-v / max(r["heavy_atoms"], 1))
                scored.append(r2)
        uniq_smis = set(r["smiles"] for r in scored)
        vinas = [r["vina"] for r in scored]
        les = [r["le"] for r in scored]
        qeds = [r["qed"] for r in scored]
        sas = [r["sa"] for r in scored]
        has = [r["heavy_atoms"] for r in scored]
        tans = [r["ref_tan"] for r in scored]
        nov = sum(1 for r in scored if r["novel_anc"] and r["novel_gal"]) / max(len(scored), 1) * 100.0
        scored_sorted = sorted(scored, key=lambda x: x["vina"])
        summ = {
            "n_ok": len(scored),
            "uniq_pct": round(len(uniq_smis) / max(len(rows), 1) * 100.0, 1),
            "denovo_pct": round(nov, 1),
            "vina_avg": round(float(np.mean(vinas)), 3) if vinas else None,
            "vina_best": round(float(np.min(vinas)), 3) if vinas else None,
            "le_avg": round(float(np.mean(les)), 3) if les else None,
            "le_best": round(float(np.max(les)), 3) if les else None,
            "ha_avg": round(float(np.mean(has)), 1) if has else None,
            "qed_avg": round(float(np.mean(qeds)), 3) if qeds else None,
            "sa_avg": round(float(np.mean(sas)), 2) if sas else None,
            "ref_tan_best": round(float(np.max(tans)), 3) if tans else None,
            "top5": scored_sorted[:5],
        }
        p2_summary[arm] = summ
        print(
            f"  {arm:30s} | ok={summ['n_ok']:2d} uniq={summ['uniq_pct']:5.1f}% nov={summ['denovo_pct']:5.1f}% "
            f"| Vina={summ['vina_avg']:.3f} ({summ['vina_best']:.3f}) | LE={summ['le_avg']:.3f} ({summ['le_best']:.3f}) "
            f"| HA={summ['ha_avg']:.1f} | QED={summ['qed_avg']:.3f} | SA={summ['sa_avg']:.2f}",
            flush=True,
        )

    out_p = ROOT / f"results/pilot12_boltz2_multimodel_{args.target}.json"
    out_p.write_text(json.dumps({"elapsed_s": round(time.time() - t0, 1), "pilot1": p1, "pilot2": p2_summary}, indent=2) + "\n")
    print(f"Saved to {out_p}", flush=True)


if __name__ == "__main__":
    main()

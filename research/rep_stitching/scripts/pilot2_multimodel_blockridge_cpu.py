"""Pilot 2 v3: Size-Residualized Boltz-2 Trunk & Multi-Model (Protenix Base + Boltz-2) BlockRidge Stitching.

Fixes the small-fragment shrinkage discovered in Pilot 2 Boltz-2 v1 (where raw mean pocket contact biased
molecules to 8-9 heavy atoms) by:
  1. Residualizing Boltz-2 & Protenix pocket contact against heavy-atom count (linear regression residual),
     so pure contact steering (ZERO Vina, ZERO Boltz-2 diffusion!) seeks genuinely better 3D pocket fit
     at drug-like size (20-28 atoms) instead of shrinking!
  2. Using our 99.22% R@1 / FVE +0.382 Multi-Model BlockRidge(Protenix Base + Boltz-2) & noise-whitened
     Joint (eta=1.00) stitchers!
  3. Testing both Zero-Vina (contact-only) and Pareto (Vina + resid-Contact + QED - SA) + Gallery Denoising!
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
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import QED, rdFingerprintGenerator
from rdkit.Contrib.SA_Score import sascorer

from ks import maps
from dock_pilot1_vina import dock_one
from pilot1_deep_ablation import gallery_denoise
from pilot1_stitch_eval import stats_from_noise_cov
from pilot12_boltz2_multimodel_cpu import build_views
from pilot2_hallucinate_stitch import fit_whitened_direction
from train_selfies_vae import SelfiesVAE, encode_dataset, tokens_to_smiles

RDLogger.DisableLog("rdApp.*")
ROOT = Path("/work3/s224177/stitching_mol_20261219")


def residualize(y: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Remove linear trend of y on x (e.g. remove heavy-atom-count bias from contact prob)."""
    xc = x - x.mean()
    slope = np.dot(xc, y - y.mean()) / max(np.dot(xc, xc), 1e-12)
    return y - (y.mean() + slope * xc)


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
    ok_both = px_main["ok"][:n_mols] & bz_main["ok"][:n_mols]
    tr_idx = np.array([i for i in range(1536) if ok_both[i]])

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
    st_vae = maps.Stats(Y_vae[tr_idx])

    X_px, X_px1, X_px2, _ = build_views(px_main, px_n2, n_mols, tr_idx, ok_both)
    X_bz, X_bz1, X_bz2, _ = build_views(bz_main, bz_n2, n_mols, tr_idx, ok_both)
    std_px = X_px[tr_idx].std().clamp(min=1e-6)
    std_bz = X_bz[tr_idx].std().clamp(min=1e-6)
    X_px_s, X_bz_s = X_px / std_px, X_bz / std_bz
    X_joint = torch.cat([X_px_s, X_bz_s], dim=1)
    n_nw = min(len(X_px1), len(X_bz1))
    X_j1 = torch.cat([X_px1[:n_nw] / std_px, X_bz1[:n_nw] / std_bz], dim=1)
    X_j2 = torch.cat([X_px2[:n_nw] / std_px, X_bz2[:n_nw] / std_bz], dim=1)

    Sx_bz = stats_from_noise_cov(X_bz[tr_idx], X_bz1, X_bz2, eta=1.00)
    Sx_j = stats_from_noise_cov(X_joint[tr_idx], X_j1, X_j2, eta=1.00)

    M_bz = maps.fit_wridge(X_bz[tr_idx], Y_vae[tr_idx], Sx_bz, st_vae, gamma=0.10, alpha=None)
    M_j_nw = maps.fit_wridge(X_joint[tr_idx], Y_vae[tr_idx], Sx_j, st_vae, gamma=0.10, alpha=None)
    M_br = maps.BlockRidge([X_px_s[tr_idx], X_bz_s[tr_idx]], Y_vae[tr_idx], rescale=False)
    d_px = X_px_s.shape[1]

    def apply_br(X_j_pts):
        return M_br([X_j_pts[:, :d_px], X_j_pts[:, d_px:]]).float()

    # Anchor properties + SIZE-RESIDUALIZED contact!
    vina_tr = np.array([vina_by_idx[i]["vina"] if (i in vina_by_idx and vina_by_idx[i]["ok"]) else -6.0 for i in tr_idx], dtype=np.float64)
    ha_tr = np.array([mols[i]["heavy_atoms"] for i in tr_idx], dtype=np.float64)
    qed_tr = np.array([mols[i]["qed"] for i in tr_idx], dtype=np.float64)
    sa_tr = np.array([sascorer.calculateScore(Chem.MolFromSmiles(mols[i]["smiles"])) for i in tr_idx], dtype=np.float64)
    px_c_raw = px_main["contact_prob"][tr_idx].astype(np.float64)
    bz_c_raw = bz_main["pocket_contact_mean"][tr_idx].astype(np.float64)

    corr_bz_ha = float(np.corrcoef(bz_c_raw, ha_tr)[0, 1])
    corr_px_ha = float(np.corrcoef(px_c_raw, ha_tr)[0, 1])
    print(f"[{args.target}] Contact vs HeavyAtoms corr: Boltz-2={corr_bz_ha:+.3f}, Protenix={corr_px_ha:+.3f}", flush=True)

    bz_c_res = residualize(bz_c_raw, ha_tr)
    px_c_res = residualize(px_c_raw, ha_tr)
    # Also sweet-spot size reward centered at 24 heavy atoms (Gaussian bell) so molecules stay drug-sized (20-28 HA)
    ha_sweet = -((ha_tr - 24.0) / 6.0) ** 2

    zsc = lambda a: (a - a.mean()) / max(a.std(), 1e-8)
    s_bz_res_only = 0.80 * zsc(bz_c_res) + 0.20 * zsc(ha_sweet)
    s_bz_pareto = 0.30 * zsc(bz_c_res) + 0.45 * zsc(-vina_tr) + 0.15 * zsc(qed_tr) + 0.10 * zsc(-sa_tr)
    s_j_res_only = 0.40 * zsc(px_c_res) + 0.40 * zsc(bz_c_res) + 0.20 * zsc(ha_sweet)
    s_j_pareto = 0.20 * zsc(px_c_res) + 0.20 * zsc(bz_c_res) + 0.40 * zsc(-vina_tr) + 0.12 * zsc(qed_tr) + 0.08 * zsc(-sa_tr)

    def steer(X_tr_m, st_m, mapper_fn, score_vec, n_pts=32, w_gal=0.50, k_gal=4, seed=2026):
        Ws, Ws_inv = st_m.whitener(0.10)
        Xw = (X_tr_m.to(maps.DT) - st_m.mu) @ Ws
        med_rad = float(Xw.norm(dim=1).median().item())
        w_unit, _, _ = fit_whitened_direction(X_tr_m, score_vec, st_m, gamma=0.10, lam=0.2)
        g = torch.Generator().manual_seed(seed)
        pts = []
        for k_i in range(n_pts):
            alpha = med_rad * (0.45 + 0.50 * (k_i / max(n_pts - 1, 1)))
            eps = torch.randn(Xw.shape[1], generator=g, dtype=maps.DT)
            eps = eps - (eps @ w_unit) * w_unit
            eps = eps / eps.norm().clamp_min(1e-12) * (0.50 * med_rad)
            xw = alpha * w_unit + eps
            xw = xw * (med_rad / xw.norm().clamp_min(1e-12))
            pts.append(st_m.mu + xw @ Ws_inv)
        X_star = torch.stack(pts, dim=0)
        Z = mapper_fn(X_star).float()
        if w_gal > 0:
            Z = gallery_denoise(Z, Y_gal, st_vae.mu, w=w_gal, k=k_gal, tau=0.06)
        return Z

    arms_Z = {
        "bz_B1_resContact_gal50": steer(X_bz[tr_idx], Sx_bz, lambda x: M_bz(x), s_bz_res_only, args.n_per_arm, 0.50, 4, 201),
        "bz_B3_pareto_w00": steer(X_bz[tr_idx], Sx_bz, lambda x: M_bz(x), s_bz_pareto, args.n_per_arm, 0.0, 1, 202),
        "bz_B3_pareto_gal50": steer(X_bz[tr_idx], Sx_bz, lambda x: M_bz(x), s_bz_pareto, args.n_per_arm, 0.50, 4, 203),
        "mm_BR_B1_resContact_gal50": steer(X_joint[tr_idx], Sx_j, apply_br, s_j_res_only, args.n_per_arm, 0.50, 4, 204),
        "mm_BR_B3_pareto_w00": steer(X_joint[tr_idx], Sx_j, apply_br, s_j_pareto, args.n_per_arm, 0.0, 1, 205),
        "mm_BR_B3_pareto_gal50": steer(X_joint[tr_idx], Sx_j, apply_br, s_j_pareto, args.n_per_arm, 0.50, 4, 206),
        "mm_JointNW_B3_pareto_gal50": steer(X_joint[tr_idx], Sx_j, lambda x: M_j_nw(x), s_j_pareto, args.n_per_arm, 0.50, 4, 207),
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

    smis_list = list(unique_to_dock.keys())
    print(f"[{args.target}] Decoded {len(smis_list)} unique mols across {len(arms_Z)} arms. Docking...", flush=True)
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
        vres = list(ex.map(dock_one, [(i, s, args.target, "none") for i, s in enumerate(smis_list)], chunksize=2))
    for s, res in zip(smis_list, vres):
        unique_to_dock[s] = res["vina"] if res.get("ok") else None

    summary = {}
    print(f"\n=== SIZE-RESIDUALIZED BOLTZ-2 & MULTI-MODEL BLOCKRIDGE PILOT 2 ({args.target.upper()}) ===", flush=True)
    for arm, rows in decoded_by_arm.items():
        scored = []
        for r in rows:
            v = unique_to_dock.get(r["smiles"])
            if v is not None:
                r2 = dict(r)
                r2["vina"] = float(v)
                r2["le"] = float(-v / max(r["heavy_atoms"], 1))
                scored.append(r2)
        vinas = [r["vina"] for r in scored]
        les = [r["le"] for r in scored]
        has = [r["heavy_atoms"] for r in scored]
        qeds = [r["qed"] for r in scored]
        sas = [r["sa"] for r in scored]
        tans = [r["ref_tan"] for r in scored]
        nov = sum(1 for r in scored if r["novel_anc"] and r["novel_gal"]) / max(len(scored), 1) * 100.0
        summ = {
            "n_ok": len(scored),
            "uniq_pct": round(len(set(r["smiles"] for r in scored)) / max(len(rows), 1) * 100.0, 1),
            "denovo_pct": round(nov, 1),
            "ha_avg": round(float(np.mean(has)), 1) if has else None,
            "vina_avg": round(float(np.mean(vinas)), 3) if vinas else None,
            "vina_best": round(float(np.min(vinas)), 3) if vinas else None,
            "le_avg": round(float(np.mean(les)), 3) if les else None,
            "le_best": round(float(np.max(les)), 3) if les else None,
            "qed_avg": round(float(np.mean(qeds)), 3) if qeds else None,
            "sa_avg": round(float(np.mean(sas)), 2) if sas else None,
            "ref_tan_best": round(float(np.max(tans)), 3) if tans else None,
            "top5": sorted(scored, key=lambda x: x["vina"])[:5],
        }
        summary[arm] = summ
        print(
            f"  {arm:28s} | ok={summ['n_ok']:2d} uniq={summ['uniq_pct']:5.1f}% nov={summ['denovo_pct']:5.1f}% "
            f"HA={summ['ha_avg']:4.1f} | Vina={summ['vina_avg']:.3f} ({summ['vina_best']:.3f}) "
            f"| LE={summ['le_avg']:.3f} ({summ['le_best']:.3f}) | QED={summ['qed_avg']:.3f} | SA={summ['sa_avg']:.2f}",
            flush=True,
        )

    out_p = ROOT / f"results/pilot2_multimodel_blockridge_{args.target}.json"
    out_p.write_text(json.dumps({"elapsed_s": round(time.time() - t0, 1), "corr_bz_ha": corr_bz_ha, "corr_px_ha": corr_px_ha, "summary": summary}, indent=2) + "\n")
    print(f"Saved {out_p}", flush=True)


if __name__ == "__main__":
    main()

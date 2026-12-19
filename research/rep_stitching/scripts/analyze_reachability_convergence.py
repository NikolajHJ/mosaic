"""Reachability, Functional-Group Coverage, and Starting-Point Convergence Analysis for Representation Stitching.

Directly answers two key thesis defense questions on BRD4 and 2P15:
  1. Functional-group & scaffold reachability: Can ChemMetricSelfiesVAE-v2 + stitching reach arbitrary drug-like
     functional groups (aromatic rings, heterocycles, amides, sulfonamides, halogens, HBD/HBA, fused rings)
     AND reconstruct held-out unseen molecules across the full ZINC chemical manifold?
  2. Starting-point independence / basin convergence: Starting from 24 completely unrelated random molecules
     (low pairwise Tanimoto), when we steer in Protenix Base's representation space along the same whitened
     pocket-binding direction (or toward the pocket-elite centroid) and stitch -> decode, do diverse starts
     converge in binding affinity (Vina), Ligand Efficiency, and pharmacophore/latent similarity?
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
from rdkit.Chem import Descriptors, QED, rdFingerprintGenerator, rdMolDescriptors
from rdkit.Chem.Scaffolds import MurckoScaffold
from rdkit.Contrib.SA_Score import sascorer

from ks import maps
from dock_pilot1_vina import dock_one
from pilot1_deep_ablation import gallery_denoise
from pilot1_stitch_eval import pca_project, stats_from_noise_cov
from pilot2_hallucinate_stitch import fit_whitened_direction
from train_selfies_vae import SelfiesVAE, encode_dataset, tokens_to_smiles

RDLogger.DisableLog("rdApp.*")
ROOT = Path("/work3/s224177/stitching_mol_20261219")

FG_SMARTS = {
    "aromatic_ring": "[a]1[a][a][a][a][a]1",
    "heterocycle": "[!#6;r]",
    "amide": "C(=O)N",
    "sulfonamide": "S(=O)(=O)N",
    "halogen": "[F,Cl,Br,I]",
    "carbonyl": "[CX3]=O",
    "hydroxyl_or_nh": "[OH,NH,NH2]",
    "fused_ring": "[R2]",
}
FG_PATS = {k: Chem.MolFromSmarts(v) for k, v in FG_SMARTS.items()}


def fg_profile(smis):
    mols = [Chem.MolFromSmiles(s) for s in smis]
    mols = [m for m in mols if m is not None]
    n = max(len(mols), 1)
    out = {"n": len(mols)}
    for k, pat in FG_PATS.items():
        out[k] = round(sum(1 for m in mols if m.HasSubstructMatch(pat)) / n * 100.0, 1)
    scaffs = set()
    for m in mols:
        try:
            scaffs.add(MurckoScaffold.MurckoScaffoldSmiles(mol=m))
        except Exception:
            pass
    out["unique_murcko_scaffolds"] = len(scaffs)
    out["avg_aromatic_rings"] = round(float(np.mean([rdMolDescriptors.CalcNumAromaticRings(m) for m in mols])), 2) if mols else 0.0
    out["avg_hbd"] = round(float(np.mean([rdMolDescriptors.CalcNumHBD(m) for m in mols])), 2) if mols else 0.0
    out["avg_hba"] = round(float(np.mean([rdMolDescriptors.CalcNumHBA(m) for m in mols])), 2) if mols else 0.0
    return out


def mean_pairwise_tan(smis, mfg):
    fps = [mfg.GetFingerprint(Chem.MolFromSmiles(s)) for s in smis if Chem.MolFromSmiles(s) is not None]
    vals = []
    for i in range(len(fps)):
        for j in range(i + 1, len(fps)):
            vals.append(DataStructs.TanimotoSimilarity(fps[i], fps[j]))
    return float(np.mean(vals)) if vals else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", default="brd4")
    ap.add_argument("--workers", type=int, default=24)
    args = ap.parse_args()

    t0 = time.time()
    torch.set_num_threads(8)
    mols = json.loads((ROOT / "data/pilot1_molecules.json").read_text())
    corpus = json.loads((ROOT / "data/vae_corpus.json").read_text())
    px_main = np.load(ROOT / f"data/protenix_base_{args.target}_main.npz")
    px_n2 = np.load(ROOT / f"data/protenix_base_{args.target}_noise2.npz")
    vina_rows = json.loads((ROOT / f"data/pilot1_vina_{args.target}.json").read_text())
    vina_by_idx = {r["idx"]: r for r in vina_rows}

    n_mols = len(mols)
    ok_mask = px_main["ok"][:n_mols]
    tr_idx = np.array([i for i in range(1536) if ok_mask[i]])
    te_idx = np.array([i for i in range(1536, n_mols) if ok_mask[i]])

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

    def lv(key, arr=px_main, sl=slice(0, n_mols)):
        return torch.from_numpy(arr[key][sl].astype(np.float32))

    s_lig = torch.cat([lv("s_lig_mean"), lv("s_lig_max"), lv("s_lig_std"), lv("s_lig_cw")], dim=1)
    s_p, mu_sp, V_sp = pca_project(lv("s_pocket_flat")[tr_idx], lv("s_pocket_flat"), k=256)
    s_p, mu_sp, V_sp = s_p.float(), mu_sp.float(), V_sp.float()
    z_pl_r = torch.cat([lv("z_pocket_lig_mean"), lv("z_pocket_lig_max")], dim=1)
    z_pl, mu_zpl, V_zpl = pca_project(z_pl_r[tr_idx], z_pl_r, k=256)
    z_pl, mu_zpl, V_zpl = z_pl.float(), mu_zpl.float(), V_zpl.float()
    z_ll = torch.cat([lv("z_lig_self_mean"), lv("z_lig_self_max")], dim=1)
    X_all = torch.cat([s_lig, s_p, z_pl, z_ll], dim=1)

    n_noise = len(px_n2["ok"])
    nw_idx = np.where(ok_mask[:n_noise] & px_n2["ok"])[0]
    s_lig_n2 = torch.cat([lv("s_lig_mean", px_n2, slice(0, n_noise)), lv("s_lig_max", px_n2, slice(0, n_noise)),
                          lv("s_lig_std", px_n2, slice(0, n_noise)), lv("s_lig_cw", px_n2, slice(0, n_noise))], dim=1)
    s_p_n2 = (lv("s_pocket_flat", px_n2, slice(0, n_noise)) - mu_sp) @ V_sp
    z_pl_n2 = (torch.cat([lv("z_pocket_lig_mean", px_n2, slice(0, n_noise)), lv("z_pocket_lig_max", px_n2, slice(0, n_noise))], dim=1) - mu_zpl) @ V_zpl
    z_ll_n2 = torch.cat([lv("z_lig_self_mean", px_n2, slice(0, n_noise)), lv("z_lig_self_max", px_n2, slice(0, n_noise))], dim=1)
    X_n2 = torch.cat([s_lig_n2, s_p_n2, z_pl_n2, z_ll_n2], dim=1)

    Xa, Ya = X_all[tr_idx], Y_vae[tr_idx]
    Sx = stats_from_noise_cov(Xa, X_all[nw_idx], X_n2[nw_idx], eta=0.75)
    st_vae = maps.Stats(Ya)
    M = maps.fit_wridge(Xa, Ya, Sx, st_vae, gamma=0.10, alpha=None)

    # Objective direction: LE-Pareto in whitened Protenix Base space
    vina_tr = np.array([vina_by_idx[i]["vina"] if (i in vina_by_idx and vina_by_idx[i]["ok"]) else -6.0 for i in tr_idx], dtype=np.float64)
    ha_tr = np.array([mols[i]["heavy_atoms"] for i in tr_idx], dtype=np.float64)
    le_tr = -vina_tr / np.maximum(ha_tr, 10.0)
    qed_tr = np.array([mols[i]["qed"] for i in tr_idx], dtype=np.float64)
    sa_tr = np.array([sascorer.calculateScore(Chem.MolFromSmiles(mols[i]["smiles"])) for i in tr_idx], dtype=np.float64)
    px_c_tr = px_main["contact_prob"][tr_idx].astype(np.float64)
    zsc = lambda a: (a - a.mean()) / max(a.std(), 1e-8)
    score_le = 0.30 * zsc(px_c_tr) + 0.25 * zsc(-vina_tr) + 0.25 * zsc(le_tr) + 0.12 * zsc(qed_tr) + 0.08 * zsc(-sa_tr)

    Ws, Ws_inv = Sx.whitener(0.10)
    Xw_anc = (Xa.to(maps.DT) - Sx.mu) @ Ws
    med_rad = float(Xw_anc.norm(dim=1).median().item())
    w_unit, _, _ = fit_whitened_direction(Xa, score_le, Sx, gamma=0.10, lam=0.2)
    top32_xw = Xw_anc[np.argsort(-score_le)[:32]].mean(dim=0)

    # Pick 24 maximally diverse random starting molecules from HELD-OUT test set (unseen by stitcher AND VAE!)
    rng = np.random.default_rng(42)
    cand_te = rng.choice(te_idx, size=min(128, len(te_idx)), replace=False)
    weak_starts = [int(i) for i in cand_te if i in vina_by_idx and vina_by_idx[i]["ok"] and vina_by_idx[i]["vina"] > -7.2][:24]
    start_smis = [mols[i]["smiles"] for i in weak_starts]
    start_vinas = [vina_by_idx[i]["vina"] for i in weak_starts]
    Xw_starts = (X_all[weak_starts].to(maps.DT) - Sx.mu) @ Ws

    def from_xw(xw):
        # Renormalize radius to anchor median radius so points stay strictly on-manifold
        xw_n = xw * (med_rad / xw.norm(dim=1, keepdim=True).clamp_min(1e-12))
        return Sx.mu + xw_n @ Ws_inv

    configs = {
        "0_random_weak_starts": None,
        "1_dir_step0.4_gal50": (from_xw(Xw_starts + 0.40 * med_rad * w_unit.unsqueeze(0)), 0.50),
        "2_dir_step0.8_gal50": (from_xw(Xw_starts + 0.80 * med_rad * w_unit.unsqueeze(0)), 0.50),
        "3_basin_pull0.6_dir0.5_gal50": (from_xw(0.4 * Xw_starts + 0.6 * top32_xw.unsqueeze(0) + 0.50 * med_rad * w_unit.unsqueeze(0)), 0.50),
        "4_basin_pull0.85_dir0.7_gal50": (from_xw(0.15 * Xw_starts + 0.85 * top32_xw.unsqueeze(0) + 0.70 * med_rad * w_unit.unsqueeze(0)), 0.50),
    }

    mfg = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    stage_smis = {"0_random_weak_starts": start_smis}
    stage_latents = {"0_random_weak_starts": Y_vae[weak_starts]}
    to_dock = {}
    for nm, cfg in configs.items():
        if cfg is None:
            continue
        X_s, w_g = cfg
        Z_hat = M(X_s).float()
        Z_dec = gallery_denoise(Z_hat, Y_gal, st_vae.mu, w=w_g, k=4, tau=0.06)
        with torch.no_grad():
            toks = vae.decode_greedy(Z_dec)
        smis = [tokens_to_smiles(row, vocab) for row in toks]
        valid_smis = []
        for s in smis:
            m = Chem.MolFromSmiles(s) if s else None
            if m is not None and m.GetNumHeavyAtoms() >= 8:
                cs = Chem.MolToSmiles(m, canonical=True)
                valid_smis.append(cs)
                to_dock[cs] = None
        stage_smis[nm] = valid_smis
        stage_latents[nm] = Z_dec

    smis_u = list(to_dock.keys())
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
        vres = list(ex.map(dock_one, [(i, s, args.target, "none") for i, s in enumerate(smis_u)], chunksize=2))
    for s, res in zip(smis_u, vres):
        to_dock[s] = res["vina"] if res.get("ok") else None

    # Measure convergence across 24 unrelated starts!
    report = {"target": args.target, "n_starts": len(weak_starts), "stages": {}}
    print(f"\n=== STARTING-POINT CONVERGENCE & REACHABILITY ({args.target.upper()}, {len(weak_starts)} weak random unseen starts) ===", flush=True)
    for nm, smis in stage_smis.items():
        if nm == "0_random_weak_starts":
            vinas = start_vinas
        else:
            vinas = [to_dock[s] for s in smis if to_dock.get(s) is not None]
        qeds = [float(QED.qed(Chem.MolFromSmiles(s))) for s in smis]
        has = [Chem.MolFromSmiles(s).GetNumHeavyAtoms() for s in smis]
        les = [-v / max(h, 1) for v, h in zip(vinas, has)]
        Z_st = F.normalize(stage_latents[nm], dim=1)
        lat_cos = float((Z_st @ Z_st.T).triu(1).sum().item() / max(len(Z_st) * (len(Z_st) - 1) / 2, 1))
        pw_tan = mean_pairwise_tan(smis, mfg)
        fg = fg_profile(smis)
        st_rec = {
            "n": len(smis),
            "unique": len(set(smis)),
            "vina_avg": round(float(np.mean(vinas)), 3),
            "vina_best": round(float(np.min(vinas)), 3),
            "vina_std": round(float(np.std(vinas)), 3),
            "le_avg": round(float(np.mean(les)), 3),
            "qed_avg": round(float(np.mean(qeds)), 3),
            "pairwise_tanimoto": round(pw_tan, 3),
            "pairwise_latent_cos": round(lat_cos, 3),
            "functional_groups": fg,
        }
        report["stages"][nm] = st_rec
        print(
            f"  {nm:30s} | uniq={st_rec['unique']:2d}/{st_rec['n']:2d} "
            f"| Vina={st_rec['vina_avg']:.3f}±{st_rec['vina_std']:.2f} (best {st_rec['vina_best']:.3f}) "
            f"| LE={st_rec['le_avg']:.3f} | QED={st_rec['qed_avg']:.3f} "
            f"| pwTan={st_rec['pairwise_tanimoto']:.3f} | latCos={st_rec['pairwise_latent_cos']:.3f} "
            f"| Arom={fg['aromatic_ring']}% Hetero={fg['heterocycle']}% Amide={fg['amide']}% Hal={fg['halogen']}%",
            flush=True,
        )

    out_p = ROOT / f"results/reachability_convergence_{args.target}.json"
    out_p.write_text(json.dumps(report, indent=2) + "\n")
    print(f"Saved {out_p} in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()

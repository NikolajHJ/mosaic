"""Boltz-2-driven Ligand-Efficiency (LE) + Compactness + Contact + QED - SA steering test in Protenix Base space.

Motivated directly by Wave 1 independent Boltz-2 findings:
  Raw Vina extrapolation pushed molecules large/flexible (hurting Boltz-2 ipSAE despite -10.3 Vina / -0.81 AffV),
  whereas compact, high-ligand-efficiency scaffolds achieved BOTH high ipSAE (0.76-0.88) AND strong Vina/AffV.
Compares raw-Vina Pareto vs LE-Pareto (LE = -Vina / heavy_atoms) across global, LocalWIP (k=64), and gallery denoising!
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
from pilot1_stitch_eval import pca_project, stats_from_noise_cov
from pilot2_hallucinate_stitch import fit_whitened_direction
from train_selfies_vae import SelfiesVAE, encode_dataset, tokens_to_smiles

RDLogger.DisableLog("rdApp.*")
ROOT = Path("/work3/s224177/stitching_mol_20261219")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", default="brd4")
    ap.add_argument("--n-per-arm", type=int, default=32)
    ap.add_argument("--workers", type=int, default=24)
    args = ap.parse_args()

    t0 = time.time()
    torch.set_num_threads(8)
    mols = json.loads((ROOT / "data" / "pilot1_molecules.json").read_text())
    refs = json.loads((ROOT / "data" / "reference_ligands.json").read_text())
    corpus = json.loads((ROOT / "data" / "vae_corpus.json").read_text())
    px_main = np.load(ROOT / "data" / f"protenix_base_{args.target}_main.npz")
    px_n2 = np.load(ROOT / "data" / f"protenix_base_{args.target}_noise2.npz")
    vina_rows = json.loads((ROOT / "data" / f"pilot1_vina_{args.target}.json").read_text())
    vina_by_idx = {r["idx"]: r for r in vina_rows}

    n_mols = len(mols)
    ok_mask = px_main["ok"][:n_mols]
    anchor_idx = np.array([i for i in range(1536) if ok_mask[i]])

    ckpt = torch.load(ROOT / "models" / "selfies_vae_chem_v2_z160.pt", map_location="cpu", weights_only=True)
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

    def lv(key, arr=px_main, sl=slice(0, n_mols)):
        return torch.from_numpy(arr[key][sl].astype(np.float32))

    s_lig = torch.cat([lv("s_lig_mean"), lv("s_lig_max"), lv("s_lig_std"), lv("s_lig_cw")], dim=1)
    s_p_raw = lv("s_pocket_flat")
    s_p, mu_sp, V_sp = pca_project(s_p_raw[anchor_idx], s_p_raw, k=256)
    z_pl_r = torch.cat([lv("z_pocket_lig_mean"), lv("z_pocket_lig_max")], dim=1)
    z_pl, mu_zpl, V_zpl = pca_project(z_pl_r[anchor_idx], z_pl_r, k=256)
    z_ll = torch.cat([lv("z_lig_self_mean"), lv("z_lig_self_max")], dim=1)
    X_all = torch.cat([s_lig, s_p, z_pl, z_ll], dim=1)

    n_noise = len(px_n2["ok"])
    nw_idx = np.where(ok_mask[:n_noise] & px_n2["ok"])[0]
    s_lig_n2 = torch.cat([lv("s_lig_mean", px_n2, slice(0, n_noise)), lv("s_lig_max", px_n2, slice(0, n_noise)),
                          lv("s_lig_std", px_n2, slice(0, n_noise)), lv("s_lig_cw", px_n2, slice(0, n_noise))], dim=1)
    s_p_n2 = ((lv("s_pocket_flat", px_n2, slice(0, n_noise)).double() - mu_sp.double()) @ V_sp).float()
    z_pl_n2 = ((torch.cat([lv("z_pocket_lig_mean", px_n2, slice(0, n_noise)), lv("z_pocket_lig_max", px_n2, slice(0, n_noise))], dim=1).double() - mu_zpl.double()) @ V_zpl).float()
    z_ll_n2 = torch.cat([lv("z_lig_self_mean", px_n2, slice(0, n_noise)), lv("z_lig_self_max", px_n2, slice(0, n_noise))], dim=1)
    X_n2 = torch.cat([s_lig_n2, s_p_n2, z_pl_n2, z_ll_n2], dim=1)

    Xa, Ya = X_all[anchor_idx], Y_vae[anchor_idx]
    st_comb = stats_from_noise_cov(Xa, X_all[nw_idx], X_n2[nw_idx], eta=0.75)
    st_vae = maps.Stats(Ya)

    # Compute Ligand Efficiency (LE = -Vina / heavy_atoms) + Protenix Contact + QED - SA on anchors
    c_anc = px_main["contact_prob"][anchor_idx]
    v_anc = np.array([vina_by_idx[int(i)]["vina"] if (int(i) in vina_by_idx and vina_by_idx[int(i)]["ok"]) else -5.0 for i in anchor_idx])
    ha_anc = np.array([mols[int(i)]["heavy_atoms"] for i in anchor_idx], dtype=np.float64)
    le_anc = (-v_anc) / np.maximum(ha_anc, 10.0)
    q_anc = np.array([mols[int(i)]["qed"] for i in anchor_idx], dtype=np.float64)
    sa_anc = np.array([sascorer.calculateScore(Chem.MolFromSmiles(mols[int(i)]["smiles"])) for i in anchor_idx], dtype=np.float64)

    zscore = lambda a: (a - a.mean()) / max(a.std(), 1e-6)
    c_z, v_z, le_z, q_z, sa_z = zscore(c_anc), zscore(-v_anc), zscore(le_anc), zscore(q_anc), zscore(-sa_anc)

    # LE-Compact Pareto: strong Vina + high Ligand Efficiency + high Contact + high QED + low SA!
    le_pareto = 0.30 * c_z + 0.25 * v_z + 0.25 * le_z + 0.12 * q_z + 0.08 * sa_z

    M_global = maps.fit_wridge(Xa, Ya, st_comb, st_vae, gamma=0.10, alpha=None)
    top512 = np.argsort(-le_pareto)[:512]
    M_pocket = maps.fit_wridge(Xa[top512], Ya[top512], st_comb, st_vae, gamma=0.10, alpha=None)
    M_lwip = maps.LocalWIP(Xa, Ya, st_comb, st_vae, gamma=0.10, alpha=0.1, k=64, mode="source", norm="local")

    g = torch.Generator().manual_seed(20261221)
    Ws, Ws_inv = st_comb.whitener(0.10)
    Xw_anc = (Xa.to(maps.DT) - st_comb.mu) @ Ws
    med_rad = float(Xw_anc.norm(dim=1).median().item())

    w_unit, _, _ = fit_whitened_direction(Xa, le_pareto, st_comb, gamma=0.10, lam=0.2)
    pts = []
    for k in range(args.n_per_arm):
        alpha = med_rad * (0.40 + 0.50 * (k / max(args.n_per_arm - 1, 1)))
        eps = torch.randn(Xw_anc.shape[1], generator=g, dtype=maps.DT)
        eps = eps - (eps @ w_unit) * w_unit
        eps = eps / eps.norm().clamp_min(1e-12) * (0.50 * med_rad)
        xw = alpha * w_unit + eps
        xw = xw * (med_rad / xw.norm().clamp_min(1e-12))
        pts.append(st_comb.mu + xw @ Ws_inv)
    X_le = torch.stack(pts, dim=0)

    arms_z = {
        "LE_global_direct_w00": M_global(X_le).float(),
        "LE_global_gal_w45_k1": gallery_denoise(M_global(X_le), Y_gal, st_vae.mu, w=0.45, k=1, tau=0.06),
        "LE_global_gal_w50_k4": gallery_denoise(M_global(X_le), Y_gal, st_vae.mu, w=0.50, k=4, tau=0.06),
        "LE_pocket_gal_w45_k1": gallery_denoise(M_pocket(X_le), Y_gal, st_vae.mu, w=0.45, k=1, tau=0.06),
        "LE_local_wip_w00": M_lwip(X_le).float(),
        "LE_local_wip_gal_w40_k1": gallery_denoise(M_lwip(X_le), Y_gal, st_vae.mu, w=0.40, k=1, tau=0.06),
    }

    arm_dec = {}
    all_s = set()
    with torch.no_grad():
        for name, zm in arms_z.items():
            seqs = vae.decode_greedy(zm.float())
            smis = [tokens_to_smiles(seqs[j].cpu().tolist(), vocab) for j in range(len(zm))]
            arm_dec[name] = smis
            all_s.update(s for s in smis if s is not None)
    uniq = sorted(all_s)
    print(f"[{args.target}] LE-Compact decoded {len(uniq)} unique mols across {len(arms_z)} arms. Docking...", flush=True)
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
        vres = list(ex.map(dock_one, [(i, s, args.target, "none") for i, s in enumerate(uniq)], chunksize=2))

    fpgen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    anc_set = set(mols[int(i)]["smiles"] for i in anchor_idx)
    anc_fps = [fpgen.GetFingerprint(Chem.MolFromSmiles(mols[int(i)]["smiles"])) for i in anchor_idx]
    ref_fp = fpgen.GetFingerprint(Chem.MolFromSmiles(refs[args.target]["smiles"]))

    smap = {}
    for i, s in enumerate(uniq):
        m = Chem.MolFromSmiles(s)
        ha = m.GetNumHeavyAtoms()
        v = vres[i]["vina"] if vres[i]["ok"] else None
        fp = fpgen.GetFingerprint(m)
        smap[s] = {
            "smiles": s, "vina": v, "heavy_atoms": ha,
            "le": round((-v) / max(ha, 1), 4) if v is not None else None,
            "qed": float(QED.qed(m)), "sa": float(sascorer.calculateScore(m)),
            "in_anchors": s in anc_set, "in_gallery": s in gal_set,
            "max_anc_tan": float(max(DataStructs.BulkTanimotoSimilarity(fp, anc_fps))),
            "ref_tan": float(DataStructs.TanimotoSimilarity(fp, ref_fp)),
        }

    summary = {}
    print(f"\n=== LE-COMPACT PARETO STITCHING ({args.target}) ===", flush=True)
    for name, smis in arm_dec.items():
        val = [s for s in smis if s is not None]
        recs = [smap[s] for s in val]
        vs = [r["vina"] for r in recs if r["vina"] is not None]
        les = [r["le"] for r in recs if r["le"] is not None]
        qs = [r["qed"] for r in recs]
        sas = [r["sa"] for r in recs]
        has = [r["heavy_atoms"] for r in recs]
        dn = sum(1 for r in recs if (not r["in_anchors"] and not r["in_gallery"])) / max(len(recs), 1)
        row = {
            "uniq": round(len(set(val)) / max(len(val), 1), 3),
            "denovo": round(dn, 3),
            "atoms_avg": round(float(np.mean(has)), 1),
            "vina_avg": round(float(np.mean(vs)), 3) if vs else None,
            "vina_best": round(float(np.min(vs)), 3) if vs else None,
            "le_avg": round(float(np.mean(les)), 3) if les else None,
            "le_best": round(float(np.max(les)), 3) if les else None,
            "qed_avg": round(float(np.mean(qs)), 3),
            "sa_avg": round(float(np.mean(sas)), 3),
            "ref_tan_best": round(max(r["ref_tan"] for r in recs), 3),
            "top5": sorted([r for r in recs if r["vina"] is not None], key=lambda x: -(x["le"] + 0.08 * (-x["vina"]) + 0.1 * x["qed"]))[:5],
        }
        summary[name] = row
        print(
            f"  {name:26s} | uniq={row['uniq']:.2f} deNovo={row['denovo']:.2f} HA={row['atoms_avg']:4.1f} "
            f"| Vina {row['vina_avg']} ({row['vina_best']}) | LE {row['le_avg']} ({row['le_best']}) "
            f"| QED {row['qed_avg']} SA {row['sa_avg']} | RefTan {row['ref_tan_best']}",
            flush=True,
        )

    out_p = ROOT / "results" / f"pilot2_le_compact_{args.target}.json"
    out_p.write_text(json.dumps({"target": args.target, "summary": summary, "molecules": smap}, indent=2) + "\n")
    print(f"Saved {out_p} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()

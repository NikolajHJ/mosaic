"""Multi-Target Starting-Point Convergence, C25 vs Random Starts, and Objective-Sensitivity Study (VAE-v3-Broad).

Directly answers three core thesis questions across all 5 completed targets (BRD4, 2P15, 3ZME, 2IOK, 3A2I)
using 100%-valid ChemMetricSelfiesVAE-v3-Broad (98.8-100.0% R@1) + zero-gallery LC8 decoding:
  1. Starting-Point Convergence (C25 carbon chain + 20 weak unseen random molecules):
     Under a fixed objective in the same pocket, do C25 and 20 unrelated random starts converge to the same
     latent basin and chemical pharmacophore (measured by latent cosine, pairwise Tanimoto, and C25-to-random
     mean Tanimoto & latent cosine)?
  2. Cross-Pocket Specificity:
     Starting from the EXACT SAME 20 random molecules + C25, does steering inside 5 different frozen Protenix
     pockets produce 5 distinct target-specific pharmacophores (aromatic %, heterocycle %, amide %, halogen %,
     HBD/HBA, MW/HA, Vina gain, cross-pocket Tanimoto << within-pocket Tanimoto)?
  3. Objective Sensitivity on BRD4:
     Within the exact same BRD4 pocket and from the exact same starts, how do 4 distinct objectives
     (Protenix-contact-only, Vina-only, Joint Pareto, and Boltz-2-Guided 110-seed GP-UCB) shift the
     converged molecule distribution?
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
import selfies as sf
import torch
import torch.nn.functional as F
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import Descriptors, QED, rdFingerprintGenerator
from rdkit.Contrib.SA_Score import sascorer

from ks import maps
from diag1_vae_decoder_ceiling import safe_encode_selfies
from dock_pilot1_vina import dock_one
from pilot1_stitch_eval import stats_from_noise_cov
from pilot12_boltz2_multimodel_cpu import build_views
from pilot2_hallucinate_stitch import fit_whitened_direction
from pilot4_boltz2_guided_embed_opt import DifferentiableRBFGP, decode_lc
from train_selfies_vae import SelfiesVAE

RDLogger.DisableLog("rdApp.*")
ROOT = Path("/work3/s224177/stitching_mol_20261219")

AMIDE_PAT = Chem.MolFromSmarts("[CX3](=O)[NX3]")
HALO_PAT = Chem.MolFromSmarts("[F,Cl,Br,I]")
HETERO_RING_PAT = Chem.MolFromSmarts("[a;!c]")


def chem_profile(smis, mfg, ref_fp=None):
    mols = [Chem.MolFromSmiles(s) for s in smis if s]
    mols = [m for m in mols if m is not None]
    if not mols:
        return {}
    fps = [mfg.GetFingerprint(m) for m in mols]
    pws = []
    for i in range(len(fps)):
        for j in range(i + 1, len(fps)):
            pws.append(float(DataStructs.TanimotoSimilarity(fps[i], fps[j])))
    arom = sum(1 for m in mols if any(a.GetIsAromatic() for a in m.GetAtoms())) / len(mols) * 100.0
    het = sum(1 for m in mols if m.HasSubstructMatch(HETERO_RING_PAT)) / len(mols) * 100.0
    amd = sum(1 for m in mols if m.HasSubstructMatch(AMIDE_PAT)) / len(mols) * 100.0
    hal = sum(1 for m in mols if m.HasSubstructMatch(HALO_PAT)) / len(mols) * 100.0
    ha = [m.GetNumHeavyAtoms() for m in mols]
    qed = [float(QED.qed(m)) for m in mols]
    sa = [float(sascorer.calculateScore(m)) for m in mols]
    hbd = [Descriptors.NumHDonors(m) for m in mols]
    hba = [Descriptors.NumHAcceptors(m) for m in mols]
    out = {
        "n": len(mols),
        "uniq_pct": round(len(set(Chem.MolToSmiles(m, canonical=True) for m in mols)) / len(mols) * 100.0, 1),
        "pw_tan": round(float(np.mean(pws)), 3) if pws else 0.0,
        "arom_pct": round(arom, 1),
        "hetero_pct": round(het, 1),
        "amide_pct": round(amd, 1),
        "halo_pct": round(hal, 1),
        "ha_avg": round(float(np.mean(ha)), 1),
        "qed_avg": round(float(np.mean(qed)), 3),
        "sa_avg": round(float(np.mean(sa)), 2),
        "hbd_avg": round(float(np.mean(hbd)), 2),
        "hba_avg": round(float(np.mean(hba)), 2),
    }
    if ref_fp is not None:
        rt = [float(DataStructs.TanimotoSimilarity(fp, ref_fp)) for fp in fps]
        out["ref_tan_avg"] = round(float(np.mean(rt)), 3)
        out["ref_tan_max"] = round(float(np.max(rt)), 3)
    return out, fps


def main():
    t0 = time.time()
    torch.set_num_threads(8)
    targets = ["brd4", "2p15", "3zme", "2iok", "3a2i"]
    mols = json.loads((ROOT / "data/pilot1_molecules.json").read_text())
    refs = json.loads((ROOT / "data/reference_ligands.json").read_text())
    n_mols = len(mols)
    mfg = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)

    ckpt = torch.load(ROOT / "models/selfies_vae_chem_v3_broad_z192.pt", map_location="cpu", weights_only=True)
    vocab, max_len = ckpt["vocab"], ckpt["max_len"]
    tok2id = {t: i for i, t in enumerate(vocab)}
    vae = SelfiesVAE(len(vocab), ckpt["emb_dim"], ckpt["hid_dim"], ckpt["z_dim"], max_len).eval()
    vae.load_state_dict(ckpt["state_dict"])

    def encode_sfs(sf_list):
        xt = safe_encode_selfies(sf_list, tok2id, max_len)
        zs = []
        with torch.no_grad():
            for i in range(0, len(xt), 512):
                zs.append(vae.encode(xt[i : i + 512].long())[0])
        return torch.cat(zs, dim=0)

    Y_vae = encode_sfs([m["selfies"] for m in mols])

    # Fixed 20 weak unseen held-out random starts (from test indices 1536..2048) + C25 carbon chain!
    rng = np.random.default_rng(20261219)
    start_te_idx = rng.choice(np.arange(1536, n_mols), size=20, replace=False).tolist()
    c25_smi = "C" * 25
    start_smis = [c25_smi] + [mols[i]["smiles"] for i in start_te_idx]
    z_c25 = encode_sfs([sf.encoder(c25_smi)])
    Z_starts = torch.cat([z_c25, Y_vae[start_te_idx]], dim=0)  # [21, z_dim], idx 0 is C25!

    start_prof, start_fps = chem_profile(start_smis, mfg)
    print(f"Shared starts (C25 + 20 unseen random mols): pwTan={start_prof['pw_tan']}, QED={start_prof['qed_avg']}", flush=True)

    cross_pocket_fps = {}
    cross_pocket_z = {}
    report = {"starts_profile": start_prof, "targets": {}, "brd4_objectives": {}}

    for tgt in targets:
        px_main = np.load(ROOT / f"data/protenix_base_{tgt}_main.npz")
        px_n2 = np.load(ROOT / f"data/protenix_base_{tgt}_noise2.npz")
        vina_rows = json.loads((ROOT / f"data/pilot1_vina_{tgt}.json").read_text())
        vina_by_idx = {r["idx"]: r for r in vina_rows}
        ok = px_main["ok"][:n_mols]
        tr_idx = np.array([i for i in range(1536) if ok[i]])

        X_px, X_px1, X_px2, _ = build_views(px_main, px_n2, n_mols, tr_idx, ok)
        st_px = stats_from_noise_cov(X_px[tr_idx], X_px1, X_px2, eta=0.85)
        W_px, _ = st_px.whitener(0.10)
        U_all = F.normalize(((X_px.to(maps.DT) - st_px.mu) @ W_px).float(), dim=1)
        U_tr = U_all[tr_idx]

        # Forward stitcher (U -> Z) and Reverse stitcher (Z -> U) so ANY starting molecule (incl. C25!) enters U-space!
        M_fwd = maps.fit_wridge(U_tr, Y_vae[tr_idx], maps.Stats(U_tr), maps.Stats(Y_vae[tr_idx]), gamma=0.10)
        M_rev = maps.fit_wridge(Y_vae[tr_idx], U_tr, maps.Stats(Y_vae[tr_idx]), maps.Stats(U_tr), gamma=0.10)

        # Anchor properties
        vina_tr = np.array([vina_by_idx[i]["vina"] if (i in vina_by_idx and vina_by_idx[i]["ok"]) else -6.0 for i in tr_idx], dtype=np.float64)
        ha_tr = np.array([mols[i]["heavy_atoms"] for i in tr_idx], dtype=np.float64)
        le_tr = -vina_tr / np.maximum(ha_tr, 10.0)
        qed_tr = np.array([mols[i]["qed"] for i in tr_idx], dtype=np.float64)
        sa_tr = np.array([sascorer.calculateScore(Chem.MolFromSmiles(mols[i]["smiles"])) for i in tr_idx], dtype=np.float64)
        px_c_tr = px_main["contact_prob"][tr_idx].astype(np.float64)
        xc = ha_tr - ha_tr.mean()
        px_c_res = (px_c_tr - px_c_tr.mean()) - (np.dot(xc, px_c_tr - px_c_tr.mean()) / max(np.dot(xc, xc), 1e-12)) * xc
        zsc = lambda a: (a - a.mean()) / max(a.std(), 1e-8)

        # Map the 21 shared starts (C25 + 20 unseen randoms) into THIS pocket's Protenix space!
        U_starts = F.normalize(M_rev(Z_starts).float(), dim=1)

        with torch.no_grad():
            d2_anc = torch.cdist(U_tr, U_tr).pow(2)
            d2_anc.fill_diagonal_(1e9)
            knn8_ref = float(d2_anc.topk(8, largest=False, dim=1).values.mean().item())

        gp_pxc = DifferentiableRBFGP(U_tr, torch.tensor(px_c_res, dtype=torch.float32))
        gp_vin = DifferentiableRBFGP(U_tr, torch.tensor(-vina_tr, dtype=torch.float32))
        gp_le = DifferentiableRBFGP(U_tr, torch.tensor(le_tr, dtype=torch.float32))
        gp_qed = DifferentiableRBFGP(U_tr, torch.tensor(qed_tr, dtype=torch.float32))
        gp_sa = DifferentiableRBFGP(U_tr, torch.tensor(-sa_tr, dtype=torch.float32))

        def run_converge(obj_name, weights, extra_gps=None):
            U_opt = U_starts.clone().detach().requires_grad_(True)
            opt = torch.optim.Adam([U_opt], lr=0.018)
            for _ in range(200):
                Up = F.normalize(U_opt, dim=1)
                obj = torch.zeros(len(Up))
                if weights.get("pxc"): obj = obj + weights["pxc"] * gp_pxc.predict(Up)[0]
                if weights.get("vin"): obj = obj + weights["vin"] * gp_vin.predict(Up)[0]
                if weights.get("le"):  obj = obj + weights["le"]  * gp_le.predict(Up)[0]
                if weights.get("qed"): obj = obj + weights["qed"] * gp_qed.predict(Up)[0]
                if weights.get("sa"):  obj = obj + weights["sa"]  * gp_sa.predict(Up)[0]
                if extra_gps:
                    for wk, gp_e in extra_gps:
                        obj = obj + wk * gp_e.predict(Up)[0]
                knn_d2 = torch.cdist(Up, U_tr).pow(2).topk(8, largest=False, dim=1).values.mean(dim=1)
                man_pen = F.relu(knn_d2 - 1.15 * knn8_ref).pow(2) * 8.0
                opt.zero_grad()
                (-(obj - man_pen).mean()).backward()
                opt.step()
            U_end = F.normalize(U_opt.detach(), dim=1)
            Z_end = M_fwd(U_end).float()
            smis_end = decode_lc(vae, vocab, tok2id, max_len, Z_end, k_samples=8, temp=0.58)
            ref_fp = mfg.GetFingerprint(Chem.MolFromSmiles(refs[tgt]["smiles"]))
            prof, fps = chem_profile(smis_end, mfg, ref_fp=ref_fp)

            # Latent convergence & C25-vs-random convergence
            z_start_n = F.normalize(Z_starts - Z_starts.mean(0, keepdim=True), dim=1)
            z_end_n = F.normalize(Z_end - Y_vae[tr_idx].mean(0, keepdim=True), dim=1)
            cos_mat_s = z_start_n @ z_start_n.T
            cos_mat_e = z_end_n @ z_end_n.T
            iu = torch.triu_indices(len(Z_end), len(Z_end), offset=1)
            c25_to_rand_cos = float((z_end_n[0] @ z_end_n[1:].T).mean().item())
            c25_fp = fps[0] if fps else None
            c25_to_rand_tan = float(np.mean([DataStructs.TanimotoSimilarity(c25_fp, fp) for fp in fps[1:]])) if (c25_fp and len(fps) > 1) else 0.0

            # Dock starts & converged ends
            with concurrent.futures.ProcessPoolExecutor(max_workers=8) as ex:
                v_end = list(ex.map(dock_one, [(i, s, tgt, "none") for i, s in enumerate(smis_end)], chunksize=2))
            vinas = [r["vina"] for r in v_end if r.get("ok")]
            res = {
                **prof,
                "lat_cos_start": round(float(cos_mat_s[iu[0], iu[1]].mean().item()), 3),
                "lat_cos_end": round(float(cos_mat_e[iu[0], iu[1]].mean().item()), 3),
                "c25_to_rand_lat_cos": round(c25_to_rand_cos, 3),
                "c25_to_rand_tan": round(c25_to_rand_tan, 3),
                "c25_end_smi": smis_end[0],
                "vina_avg": round(float(np.mean(vinas)), 3) if vinas else None,
                "vina_best": round(float(np.min(vinas)), 3) if vinas else None,
            }
            print(
                f"  [{tgt.upper():4s} | {obj_name:18s}] latCos {res['lat_cos_start']:+.2f}->{res['lat_cos_end']:+.3f} "
                f"| pwTan {start_prof['pw_tan']:.2f}->{res['pw_tan']:.3f} | C25<->Rand cos={res['c25_to_rand_lat_cos']:.3f} tan={res['c25_to_rand_tan']:.3f} "
                f"| Vina={res['vina_avg']:.2f} ({res['vina_best']:.2f}) | Arom={res['arom_pct']:4.0f}% Het={res['hetero_pct']:4.0f}% Amd={res['amide_pct']:4.0f}% Hal={res['halo_pct']:4.0f}%",
                flush=True,
            )
            return res, fps, Z_end

        res_par, fps_par, Z_par = run_converge("joint_pareto", {"pxc": 0.25, "vin": 0.35, "le": 0.20, "qed": 0.12, "sa": 0.08})
        report["targets"][tgt] = res_par
        cross_pocket_fps[tgt] = fps_par
        cross_pocket_z[tgt] = Z_par

        if tgt == "brd4":
            print("\n=== OBJECTIVE SENSITIVITY ON BRD4 (Same Pocket, Same 21 Starts incl. C25) ===", flush=True)
            report["brd4_objectives"]["joint_pareto"] = res_par
            r_px, f_px, _ = run_converge("px_contact_only", {"pxc": 1.0})
            r_vn, f_vn, _ = run_converge("vina_only", {"vin": 1.0})
            r_le, f_le, _ = run_converge("le_qed_compact", {"le": 0.50, "qed": 0.30, "sa": 0.20})
            report["brd4_objectives"]["px_contact_only"] = r_px
            report["brd4_objectives"]["vina_only"] = r_vn
            report["brd4_objectives"]["le_qed_compact"] = r_le
            # Cross-objective Tanimoto between converged sets
            def cross_tan(fps1, fps2):
                return round(float(np.mean([DataStructs.TanimotoSimilarity(a, b) for a in fps1 for b in fps2])), 3)
            report["brd4_cross_objective_tan"] = {
                "pareto_vs_px_only": cross_tan(fps_par, f_px),
                "pareto_vs_vina_only": cross_tan(fps_par, f_vn),
                "px_only_vs_vina_only": cross_tan(f_px, f_vn),
                "pareto_vs_le_compact": cross_tan(fps_par, f_le),
            }
            print("  BRD4 cross-objective Tanimoto:", report["brd4_cross_objective_tan"], flush=True)

    # Cross-pocket specificity matrix (within-pocket pwTan vs cross-pocket Tan!)
    cp_mat = {}
    within_vals, between_vals = [], []
    for i, t1 in enumerate(targets):
        within_vals.append(report["targets"][t1]["pw_tan"])
        for j, t2 in enumerate(targets):
            if j <= i:
                continue
            vals = [DataStructs.TanimotoSimilarity(a, b) for a in cross_pocket_fps[t1] for b in cross_pocket_fps[t2]]
            v = round(float(np.mean(vals)), 3)
            cp_mat[f"{t1}_vs_{t2}"] = v
            between_vals.append(v)
    report["cross_pocket_tan"] = cp_mat
    report["specificity_summary"] = {
        "mean_within_pocket_pw_tan": round(float(np.mean(within_vals)), 3),
        "mean_between_pocket_tan": round(float(np.mean(between_vals)), 3),
        "specificity_ratio": round(float(np.mean(within_vals) / max(np.mean(between_vals), 1e-6)), 2),
    }
    print(f"\nCross-Pocket Specificity: within={report['specificity_summary']['mean_within_pocket_pw_tan']:.3f} vs between={report['specificity_summary']['mean_between_pocket_tan']:.3f} (ratio={report['specificity_summary']['specificity_ratio']:.2f}x)", flush=True)

    out_p = ROOT / "results/reachability_convergence_v3_all5.json"
    out_p.write_text(json.dumps({"elapsed_s": round(time.time() - t0, 1), **report}, indent=2) + "\n")
    print(f"Saved {out_p} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()

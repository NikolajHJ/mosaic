"""Multi-Start Latent Trajectory Convergence & Disjoint-Anchor Basin Stability
in Frozen Published COATI 142M Space (BRD4, 2P15, 3ZME, 4ZZN).

Directly tests two fundamental scientific questions:
  Part A (Disjoint-Anchor Basin Stability, Strictly Zero-Boltz-2):
    Split the 1,536 neutral anchors into 3 completely disjoint pools of N=512 (0% overlap!).
    Fit 3 independent Protenix-Base -> COATI NW-BlockRidge stitchers and run GP-UCB optimization
    from each disjoint pool. Measure pairwise cosine similarity of the discovered optimal latent
    centroids z_opt^(k) across independent anchor sets (proving the pocket basin is an intrinsic
    property of the protein pocket, not an anchor-subset artifact).

  Part B (Multi-Start Trajectory Convergence from 8 Maximally Diverse Zero-Leakage Starts):
    Encode 8 radically different, non-leaking starting molecules into frozen COATI R^256:
      1. C25 linear alkane (CCCCCCCCCCCCCCCCCCCCCCCCC)
      2. Benzene (c1ccccc1)
      3. Cyclohexane (C1CCCCC1)
      4. Aspirin (CC(=O)Oc1ccccc1C(=O)O)
      5. Simple cyclopropyl-pyridine amide (O=C(Nc1ccncc1)C1CC1)
      6. Aliphatic methyl-piperazine sulfonamide (CS(=O)(=O)N1CCN(C)CC1)
      7. Simple indole-methanol (OCc1c[nH]c2ccccc12)
      8. Random unseen ZINC drug-like molecule (test split idx=1600)
    Run pure local spherical gradient ascent (80 steps Adam in COATI R^256, NO teleporting,
    NO repulsion between starts — each trajectory evolves completely independently!) under:
      - Mode 1: Strictly Zero-Boltz-2 (Protenix-Base NW-stitched Vina+Contact+QED + Anchor MedChem GP)
      - Mode 2: R3 Dual-Kernel (RBF + Matern-5/2 Boltz-2 GP + Anchor MedChem GP)
    Track at steps t in [0, 5, 10, 20, 40, 80]:
      - Mean pairwise cosine similarity cos(z_t^(i), z_t^(j)) across all 28 pairs
      - Decoded molecule validity, PAINS+Brenk-free rate, pairwise Morgan Tanimoto, Murcko scaffold
        overlap, functional-group convergence, Tanimoto to the crystal ligand (incl. JQ1 for BRD4),
      - Real GNINA Vina + CNN score shift from t=0 -> t=80!
"""
import json, math, sys, time, types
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
from rdkit.Chem.Scaffolds import MurckoScaffold
from rdkit.Contrib.SA_Score import sascorer

from coati.models.io.coati import load_e3gnn_smiles_clip_e2e
from dock_pilot1_vina import dock_one
from exp_coati_denovo_pilot import decode_coati_batch, optimize_gp_points
from exp_coati_r2_medchem_clean import build_cats, encode_coati_safe
from exp_coati_r3_medchem_clean import DifferentiableMatern52GP, collect_r3_bank
from ks import maps
from pilot1_stitch_eval import stats_from_noise_cov
from pilot12_boltz2_multimodel_cpu import build_views
from pilot4_boltz2_guided_embed_opt import DifferentiableRBFGP

RDLogger.DisableLog("rdApp.*")
ROOT = Path("/work3/s224177/stitching_mol_20261219")
TARGETS = ["brd4", "2p15", "3zme", "4zzn"]

# Known crystal ligands (for strictly post-hoc similarity measurement ONLY — NEVER used in optimization!)
CRYSTAL_SMIS = {
    "brd4": "Cc1sc2c(c1C)C(c1ccc(Cl)cc1)=N[C@@H](CC(=O)OC(C)(C)C)c1nnc(C)n1-2",  # (+)-JQ1
    "2p15": "Cc1ccc(C(=O)Nc2cccc(C(F)(F)F)c2)cc1Nc1nccc(-c2cccnc2)n1",
    "3zme": "COc1cc2ncnc(Nc3ccc(F)c(Cl)c3)c2cc1OCCCN1CCOCC1",
    "4zzn": "O=C(O)c1ccc(-c2ccc3c(c2)C(=O)c2ccccc2C3=O)cc1",
}


def load_crystal_smi(tgt: str) -> str:
    # Prefer exact crystal_ref SMILES recorded in existing Boltz-2 oracle files
    for pat in [f"pub_part3_oracle_single_{tgt}.json", f"boltz2_{tgt}_seed64.json"]:
        p = ROOT / "results" / pat
        if p.exists():
            data = json.loads(p.read_text())
            rows = data.get("rows", data) if isinstance(data, dict) else data
            for r in rows:
                if r.get("arm") == "crystal_ref" or r.get("method") == "crystal_ref":
                    if r.get("smiles"):
                        return r["smiles"]
    return CRYSTAL_SMIS[tgt]


def pairwise_cos_stats(Z: torch.Tensor):
    Zn = F.normalize(Z.float(), dim=1)
    C = (Zn @ Zn.T).numpy()
    iu = np.triu_indices(len(Z), k=1)
    vals = C[iu]
    return {
        "mean_cos": round(float(vals.mean()), 4),
        "min_cos": round(float(vals.min()), 4),
        "max_cos": round(float(vals.max()), 4),
        "std_cos": round(float(vals.std()), 4),
    }


def decode_and_stats(enc, tok, Z_pts, crys_fp, mfg, pcat, bcat):
    greedy = decode_coati_batch(enc, tok, Z_pts.float(), device="cpu", batch_size=32, inv_temp=10.0, k=1, noise_scale=0.0)
    # Fallback 4 stochastic draws only if greedy invalid
    mols_out, smis_out, fps, scafs = [], [], [], []
    valid_n, clean_n = 0, 0
    qeds, sas, mws, tan_crys = [], [], [], []
    for i, s in enumerate(greedy):
        m = Chem.MolFromSmiles(s) if s else None
        if m is None or len(Chem.GetMolFrags(m)) != 1 or m.GetNumHeavyAtoms() < 3:
            tries = decode_coati_batch(enc, tok, Z_pts[i:i+1].repeat(4, 1).float(), device="cpu", batch_size=4, inv_temp=2.0, k=15, noise_scale=0.04)
            for ts in tries:
                tm = Chem.MolFromSmiles(ts) if ts else None
                if tm is not None and len(Chem.GetMolFrags(tm)) == 1 and tm.GetNumHeavyAtoms() >= 3:
                    m, s = tm, ts
                    break
        if m is not None and len(Chem.GetMolFrags(m)) == 1 and m.GetNumHeavyAtoms() >= 3:
            can = Chem.MolToSmiles(m, canonical=True, isomericSmiles=False)
            valid_n += 1
            if not pcat.HasMatch(m) and not bcat.HasMatch(m):
                clean_n += 1
            fp = mfg.GetFingerprint(m)
            fps.append(fp)
            smis_out.append(can)
            qeds.append(float(QED.qed(m)))
            sas.append(float(sascorer.calculateScore(m)))
            mws.append(float(Descriptors.MolWt(m)))
            tan_crys.append(float(DataStructs.TanimotoSimilarity(fp, crys_fp)))
            try:
                sc = MurckoScaffold.MurckoScaffoldSmiles(mol=m)
                scafs.append(sc)
            except Exception:
                scafs.append("")
        else:
            smis_out.append("")
            scafs.append("")
            tan_crys.append(0.0)
    pw_tan = []
    for i in range(len(fps)):
        for j in range(i + 1, len(fps)):
            pw_tan.append(float(DataStructs.TanimotoSimilarity(fps[i], fps[j])))
    return {
        "smiles": smis_out,
        "valid_n": valid_n,
        "clean_n": clean_n,
        "unique_n": len(set(s for s in smis_out if s)),
        "unique_scaffolds_n": len(set(s for s in scafs if s)),
        "pw_tan_mean": round(float(np.mean(pw_tan)), 4) if pw_tan else 0.0,
        "pw_tan_max": round(float(np.max(pw_tan)), 4) if pw_tan else 0.0,
        "crys_tan_mean": round(float(np.mean(tan_crys)), 4),
        "crys_tan_max": round(float(np.max(tan_crys)), 4),
        "qed_mean": round(float(np.mean(qeds)), 3) if qeds else 0.0,
        "sa_mean": round(float(np.mean(sas)), 2) if sas else 0.0,
        "mw_mean": round(float(np.mean(mws)), 1) if mws else 0.0,
    }


def _dock_rescore(t_s):
    target, smi = t_s
    if not smi:
        return smi, {}
    try:
        return smi, dock_one((0, smi, target, "rescore"))
    except Exception:
        return smi, {}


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

    clean_anc_y = np.zeros(n_mols, dtype=np.float32)
    for i, s in enumerate(all_smis):
        m = Chem.MolFromSmiles(s)
        if m is not None:
            ok_p = not pcat.HasMatch(m)
            ok_b = not bcat.HasMatch(m)
            q = float(QED.qed(m))
            sa = float(sascorer.calculateScore(m))
            mw = float(Descriptors.MolWt(m))
            clean_anc_y[i] = (
                (1.0 if (ok_p and ok_b) else -1.5)
                + 0.8 * (q - 0.55)
                - 0.35 * max(0.0, sa - 3.5)
                - 0.008 * max(0.0, mw - 420.0)
            )

    # 8 maximally diverse, zero-leakage starting molecules
    start_defs = [
        ("c25_alkane", "CCCCCCCCCCCCCCCCCCCCCCCCC"),
        ("benzene", "c1ccccc1"),
        ("cyclohexane", "C1CCCCC1"),
        ("aspirin", "CC(=O)Oc1ccccc1C(=O)O"),
        ("pyridine_amide", "O=C(Nc1ccncc1)C1CC1"),
        ("piperazine_sulfon", "CS(=O)(=O)N1CCN(C)CC1"),
        ("indole_methanol", "OCc1c[nH]c2ccccc12"),
        ("random_zinc_te", all_smis[1600]),
    ]
    start_names = [x[0] for x in start_defs]
    start_smis = [Chem.MolToSmiles(Chem.MolFromSmiles(x[1]), canonical=True, isomericSmiles=False) for x in start_defs]
    Z_starts, ok_st = encode_coati_safe(enc, tok, start_smis)
    assert all(ok_st), f"Some starts failed COATI encoding: {ok_st}"
    print(f"[STARTS] Encoded 8 diverse starts | initial pairwise cos = {pairwise_cos_stats(Z_starts)}", flush=True)

    anc_tr = np.where(valid_coati[:1536])[0]
    Z_anc_n = F.normalize(Y_all[anc_tr], dim=1)
    gp_mc = DifferentiableRBFGP(Z_anc_n, torch.tensor(clean_anc_y[anc_tr], dtype=torch.float32))
    tn_global = float(Y_all[anc_tr].norm(dim=1).mean().item())

    out = {
        "start_molecules": [{"name": n, "smiles": s} for n, s in zip(start_names, start_smis)],
        "initial_start_latent_cos": pairwise_cos_stats(Z_starts),
        "targets": {},
    }

    for tgt in TARGETS:
        tt0 = time.time()
        crys_smi = load_crystal_smi(tgt)
        crys_fp = mfg.GetFingerprint(Chem.MolFromSmiles(crys_smi))

        px_main = np.load(ROOT / f"data/protenix_base_{tgt}_main.npz")
        px_n2 = np.load(ROOT / f"data/protenix_base_{tgt}_noise2.npz")
        vina_rows = {r["idx"]: r for r in json.loads((ROOT / f"data/pilot1_vina_{tgt}.json").read_text())}
        ok = px_main["ok"][:n_mols].copy() & valid_coati
        tr_idx = np.array([i for i in range(1536) if ok[i]])

        X_px, X_px1, X_px2, _ = build_views(px_main, px_n2, n_mols, tr_idx, ok)
        st_px = stats_from_noise_cov(X_px[tr_idx], X_px1, X_px2, eta=0.85)
        W_px, _ = st_px.whitener(0.10)
        Z_px = F.normalize(((X_px.to(maps.DT) - st_px.mu) @ W_px).float(), dim=1)

        px_c = np.asarray(px_main["contact_prob"][:n_mols], dtype=np.float64)
        v_all = np.array([float(vina_rows[int(i)]["vina"]) if int(i) in vina_rows and vina_rows[int(i)].get("ok") else -6.0 for i in range(n_mols)])
        q_all = np.array([float(mols[int(i)]["qed"]) for i in range(n_mols)])
        ha_all = np.array([float(mols[int(i)]["heavy_atoms"]) for i in range(n_mols)])

        def zs(a): return (a - a.mean()) / (a.std() + 1e-8)

        # =========================================================================
        # PART A: 3-Way 0%-Overlap Disjoint-Anchor Basin Stability (Zero-Boltz-2!)
        # =========================================================================
        rng = np.random.RandomState(17)
        perm = rng.permutation(tr_idx)
        splits = np.array_split(perm, 3)
        pool_centroids = []
        pool_top_z = []
        for k_idx, sp in enumerate(splits):
            U_sp = Z_px[sp]
            Y_sp = Y_all[sp]
            y_sp = torch.tensor(
                0.35 * zs(px_c[sp]) - 0.70 * zs(v_all[sp]) + 0.25 * zs(q_all[sp]) - 0.25 * np.abs(ha_all[sp] - 27.0) / 6.0,
                dtype=torch.float32,
            )
            gp_sp = DifferentiableRBFGP(U_sp, y_sp)
            M_sp = maps.fit_ridge(U_sp, Y_sp)
            top_sp = torch.topk(y_sp, 16).indices
            torch.manual_seed(17 + k_idx)
            U_opt_sp = optimize_gp_points(U_sp, gp_sp, U_sp[top_sp] + 0.04 * torch.randn_like(U_sp[top_sp]), n_steps=70, lr=0.04, beta=0.30, split_d=None)
            Z_opt_sp = M_sp(U_opt_sp).float()
            Z_opt_sp = Z_opt_sp * (tn_global / (Z_opt_sp.norm(dim=1, keepdim=True) + 1e-8))
            pool_centroids.append(F.normalize(Z_opt_sp.mean(dim=0, keepdim=True), dim=1))
            pool_top_z.append(Z_opt_sp)
        C_pools = torch.cat(pool_centroids, dim=0)
        pool_cos = pairwise_cos_stats(C_pools)
        # Also measure random baseline centroid cos across 3 random subsets of Y_all
        rand_cent = torch.cat([F.normalize(Y_all[sp].mean(dim=0, keepdim=True), dim=1) for sp in splits], dim=0)
        # Better baseline: cos between 3 random single targets in Z_anc_n
        print(f"[{tgt.upper()} PART A DISJOINT-ANCHOR 0%-OVERLAP] 3x512 optimal basin centroid cos = {pool_cos}", flush=True)

        # =========================================================================
        # PART B1: Multi-Start Independent Trajectory Convergence (Strictly Zero-Boltz-2)
        # =========================================================================
        U_tr = Z_px[tr_idx]
        Y_tr = Y_all[tr_idx]
        y_zbz = torch.tensor(
            0.35 * zs(px_c[tr_idx]) - 0.70 * zs(v_all[tr_idx]) + 0.25 * zs(q_all[tr_idx]) - 0.25 * np.abs(ha_all[tr_idx] - 27.0) / 6.0,
            dtype=torch.float32,
        )
        gp_zbz_u = DifferentiableRBFGP(U_tr, y_zbz)
        M_inv_px = maps.fit_ridge(Y_tr, U_tr)
        mu_s_i, L_i, mu_t_i = M_inv_px.mu_s.float(), M_inv_px.L.float(), M_inv_px.mu_t.float()

        # Also fit a direct Z-space GP on the same Zero-Boltz-2 scores (purely anchor Vina+Protenix-contact+QED)
        Z_tr_n = F.normalize(Y_tr, dim=1)
        gp_zbz_z = DifferentiableRBFGP(Z_tr_n, y_zbz)

        def run_independent_trajectories(mode_name, score_fn, steps=80, lr=0.055):
            # IMPORTANT: Each of the 8 starts is optimized COMPLETELY INDEPENDENTLY (zero inter-start repulsion!)
            # so any convergence in cosine similarity or chemical space comes 100% from the objective basin itself!
            snaps = {0: [], 5: [], 10: [], 20: [], 40: [], 80: []}
            for m_i in range(len(start_names)):
                x = F.normalize(Z_starts[m_i:m_i+1].float(), dim=1).clone().detach().requires_grad_(True)
                opt = torch.optim.Adam([x], lr=lr)
                snaps[0].append((F.normalize(x.detach(), dim=1) * tn_global))
                for step in range(1, steps + 1):
                    opt.zero_grad()
                    zn = F.normalize(x, dim=1)
                    sc = score_fn(zn)
                    # Mild sphere/anchor support penalty so trajectories stay on valid COATI manifold
                    cos_anc = (zn @ Z_anc_n.T).max(dim=1).values
                    tr_pen = F.relu(0.45 - cos_anc).pow(2).sum() * 8.0
                    loss = -sc.sum() + tr_pen
                    loss.backward()
                    opt.step()
                    if step in snaps:
                        snaps[step].append((F.normalize(x.detach(), dim=1) * tn_global))
            traj_summary = {}
            for st_k, z_list in snaps.items():
                Zk = torch.cat(z_list, dim=0)
                entry = {"latent_cos": pairwise_cos_stats(Zk)}
                if st_k in (0, 20, 80):
                    entry["decoded"] = decode_and_stats(enc, tok, Zk, crys_fp, mfg, pcat, bcat)
                traj_summary[str(st_k)] = entry
            # Dock t=0 starts and t=80 converged molecules with real GNINA Vina + CNN!
            smis_0 = traj_summary["0"]["decoded"]["smiles"]
            smis_80 = traj_summary["80"]["decoded"]["smiles"]
            to_dock = list(dict.fromkeys([s for s in (smis_0 + smis_80) if s]))
            dock_map = {}
            with ProcessPoolExecutor(max_workers=8) as ex:
                for smi, res in ex.map(_dock_rescore, [(tgt, s) for s in to_dock]):
                    dock_map[smi] = res
            def _agg_dock(slist):
                vs = [dock_map[s]["vina"] for s in slist if s in dock_map and dock_map[s].get("vina") is not None]
                cs = [dock_map[s]["cnn_score"] for s in slist if s in dock_map and dock_map[s].get("cnn_score") is not None]
                return {
                    "vina_mean": round(float(np.mean(vs)), 3) if vs else None,
                    "vina_best": round(float(np.min(vs)), 3) if vs else None,
                    "cnn_mean": round(float(np.mean(cs)), 3) if cs else None,
                    "cnn_best": round(float(np.max(cs)), 3) if cs else None,
                    "per_start": [
                        {
                            "start": start_names[i],
                            "smiles": slist[i],
                            "vina": dock_map.get(slist[i], {}).get("vina"),
                            "cnn_score": dock_map.get(slist[i], {}).get("cnn_score"),
                        }
                        for i in range(len(start_names))
                    ],
                }
            traj_summary["dock_t0"] = _agg_dock(smis_0)
            traj_summary["dock_t80"] = _agg_dock(smis_80)
            c0 = traj_summary["0"]["latent_cos"]["mean_cos"]
            c80 = traj_summary["80"]["latent_cos"]["mean_cos"]
            t0_p = traj_summary["0"]["decoded"]["pw_tan_mean"]
            t80_p = traj_summary["80"]["decoded"]["pw_tan_mean"]
            v0 = traj_summary["dock_t0"]["vina_mean"]
            v80 = traj_summary["dock_t80"]["vina_mean"]
            cn0 = traj_summary["dock_t0"]["cnn_mean"]
            cn80 = traj_summary["dock_t80"]["cnn_mean"]
            print(
                f"  [{tgt.upper()} {mode_name}] cos: {c0:.3f} -> {c80:.3f} | pwTan: {t0_p:.3f} -> {t80_p:.3f} | "
                f"crysTan(max): {traj_summary['0']['decoded']['crys_tan_max']:.3f} -> {traj_summary['80']['decoded']['crys_tan_max']:.3f} | "
                f"Vina: {v0} -> {v80} | CNN: {cn0} -> {cn80} | Clean={traj_summary['80']['decoded']['clean_n']}/8",
                flush=True,
            )
            return traj_summary

        def score_zbz(zn):
            z_raw = zn * tn_global
            u_h = F.normalize((z_raw - mu_s_i) @ L_i + mu_t_i, dim=1)
            mu_u, _ = gp_zbz_u.predict(u_h)
            mu_z, _ = gp_zbz_z.predict(zn)
            mu_mc, _ = gp_mc.predict(zn)
            return 0.65 * mu_u + 0.65 * mu_z + 0.70 * mu_mc

        traj_zbz = run_independent_trajectories("ZeroBoltz2_ProtenixStitched", score_zbz)

        # =========================================================================
        # PART B2: Multi-Start Independent Trajectory Convergence (R3 Dual-Kernel GP)
        # =========================================================================
        bank = collect_r3_bank(tgt)
        b_smis = [r["smiles"] for r in bank]
        Z_bank, ok_b = encode_coati_safe(enc, tok, b_smis)
        bank = [r for r, o in zip(bank, ok_b) if o]
        Z_bank_n = F.normalize(Z_bank[ok_b], dim=1)
        y_av = torch.tensor([-r["aff_val"] for r in bank], dtype=torch.float32)
        y_ip = torch.tensor([r["ipsae"] for r in bank], dtype=torch.float32)
        y_pb = torch.tensor([r["aff_prob"] for r in bank], dtype=torch.float32)
        gp_av1 = DifferentiableRBFGP(Z_bank_n, y_av)
        gp_av2 = DifferentiableMatern52GP(Z_bank_n, y_av)
        gp_ip1 = DifferentiableRBFGP(Z_bank_n, y_ip)
        gp_pb1 = DifferentiableRBFGP(Z_bank_n, y_pb)

        def score_r3(zn):
            ma1, _ = gp_av1.predict(zn); ma2, _ = gp_av2.predict(zn)
            mi, _ = gp_ip1.predict(zn); mp, _ = gp_pb1.predict(zn)
            mu_mc, _ = gp_mc.predict(zn)
            return 1.5 * 0.5 * (ma1 + ma2) + 0.9 * mi + 0.7 * mp + 0.9 * mu_mc

        traj_r3 = run_independent_trajectories("R3_DualKernel_MedChemClean", score_r3)

        out["targets"][tgt] = {
            "crystal_smiles": crys_smi,
            "partA_disjoint_3x512_basin_cos": pool_cos,
            "partB1_zero_boltz2_multistart": traj_zbz,
            "partB2_r3_dual_multistart": traj_r3,
            "elapsed_s": round(time.time() - tt0, 1),
        }

    out["total_elapsed_s"] = round(time.time() - t0, 1)
    p_out = ROOT / "results/exp_coati_multistart_convergence.json"
    p_out.write_text(json.dumps(out, indent=2))
    print(f"SAVED {p_out} in {out['total_elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()

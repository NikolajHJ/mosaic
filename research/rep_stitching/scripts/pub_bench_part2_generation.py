"""Publication Benchmark Part 2: Unfiltered 32-Molecule Generation (N=1,536) + Real GNINA/CNN + PAINS/Brenk + 225k Corpus Novelty + Blind Top-5 Export.

Runs per target in --mode single (all 8 DBMol targets) or --mode multi (4 targets: brd4, 2p15, 3zme, 4zzn).
Compares ALL 15 methods & controls head-to-head with ZERO Boltz-2 supervision (trunk contact + Vina + LE + QED - SA):
  Our family + ablations (4):
    1. irp_nw_blockridge
    2. irp_nw_br_rbf
    3. raw_space_nw_br         (decoupled space-vs-bridge control: Raw GP-UCB -> exact NW whitener -> NW-BlockRidge)
    4. zca_blockridge          (Standard ZCA BlockRidge, NO conformer noise)
  Published bridges (8):
    5. plain_ridge             (exact-LOO Ridge in balanced z-scored Raw space)
    6. pls_regression          (SIMPLS PLS2 with internal 10%-val component CV)
    7. relrep_ridge            (Moschella et al. ICLR 2023 Cosine Relative Reps + exact-LOO Ridge)
    8. platos_key_procrustes   (orthogonal Procrustes)
    9. uab_bus                 (Universal Activation Bus: GP-UCB in UAB bus space -> bus.decode('vae'))
   10. clip_adapter            (CLIP / InfoNCE contrastive adapter)
   11. flow_matching           (Conditional Flow Matching ODE prior)
   12. residual_mlp            (Trained Residual MLP stitcher)
  Reference baselines & negative controls (3):
   13. top5_best_anchors       (Virtual screening baseline from exact same 1,536 training anchors via identical blind score)
   14. random_vae_prior        (32 draws from N(0, I) decoded through exact same VAE-v3-Broad LC16)
   15. shuffled_anchor_stitcher (NW-BlockRidge fitted on randomly permuted (X, Y) pairs, same GP-UCB + LC16 + blind filter)
"""
import argparse
import concurrent.futures
import json
import pickle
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
from diag1_vae_decoder_ceiling import safe_encode_selfies
from diag2b_anchor_selection_fve_vs_binders import fit_rbf_callable
from dock_pilot1_vina import dock_one
from pilot1_stitch_eval import stats_from_noise_cov
from pilot12_boltz2_multimodel_cpu import build_views
from pilot4_boltz2_guided_embed_opt import decode_lc
from pub_bench_bridges import (
    fit_clip_adapter,
    fit_flow_matching,
    fit_pls_cv,
    fit_relative_reps,
    fit_residual_mlp,
    fit_uab_bus,
    pains_brenk_clean,
    run_gp_ucb_zero_boltz,
    zscore_fit_apply,
)
from train_selfies_vae import SelfiesVAE

RDLogger.DisableLog("rdApp.*")
ROOT = Path("/work3/s224177/stitching_mol_20261219")


def load_or_build_vae225k_fps(corpus_train_rows):
    cache_p = ROOT / "data/vae225k_morgan_r2_fps.pkl"
    if cache_p.exists():
        with open(cache_p, "rb") as f:
            return pickle.load(f)
    print(f"Building 225k VAE training corpus Morgan-r2 fingerprint cache ({len(corpus_train_rows)} mols)...", flush=True)
    t0 = time.time()
    mfg = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    fps = []
    for r in corpus_train_rows:
        m = Chem.MolFromSmiles(r[0])
        if m is not None:
            fps.append(mfg.GetFingerprint(m))
    tmp = cache_p.with_suffix(f".tmp.{time.time_ns()}.pkl")
    with open(tmp, "wb") as f:
        pickle.dump(fps, f, protocol=pickle.HIGHEST_PROTOCOL)
    tmp.replace(cache_p)
    print(f"Cached {len(fps)} fingerprints to {cache_p} in {time.time()-t0:.1f}s", flush=True)
    return fps


def mean_pairwise_diversity(fps):
    n = len(fps)
    if n < 2:
        return None
    tot = 0.0
    cnt = 0
    for i in range(n - 1):
        sims = DataStructs.BulkTanimotoSimilarity(fps[i], fps[i + 1 :])
        tot += sum(sims)
        cnt += len(sims)
    return float(1.0 - tot / max(cnt, 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["single", "multi"], required=True)
    ap.add_argument("--targets", nargs="+", required=True)
    ap.add_argument("--n-panel-per-arm", type=int, default=5)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--build-fp-cache-only", action="store_true")
    args = ap.parse_args()

    corpus = json.loads((ROOT / "data/vae_corpus_v3_broad.json").read_text())
    vae225k_fps = load_or_build_vae225k_fps(corpus["train"])
    if args.build_fp_cache_only:
        return

    torch.set_num_threads(8)
    mols = json.loads((ROOT / "data/pilot1_molecules.json").read_text())
    refs = json.loads((ROOT / "data/reference_ligands.json").read_text())
    n_mols = len(mols)
    mfg = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)

    ckpt = torch.load(ROOT / "models/selfies_vae_chem_v3_broad_z192.pt", map_location="cpu", weights_only=True)
    vocab, max_len = ckpt["vocab"], ckpt["max_len"]
    tok2id = {t: i for i, t in enumerate(vocab)}
    vae = SelfiesVAE(len(vocab), ckpt["emb_dim"], ckpt["hid_dim"], ckpt["z_dim"], max_len).eval()
    vae.load_state_dict(ckpt["state_dict"])

    xt = safe_encode_selfies([m["selfies"] for m in mols], tok2id, max_len)
    zs = []
    with torch.no_grad():
        for i in range(0, len(xt), 512):
            zs.append(vae.encode(xt[i : i + 512].long())[0])
    Y_vae = torch.cat(zs, dim=0)

    for tgt in args.targets:
        t_tgt = time.time()
        print(f"\n================ PUB PART 2 GENERATION [{args.mode.upper()} | {tgt.upper()}] ================", flush=True)
        px_main = np.load(ROOT / f"data/protenix_base_{tgt}_main.npz")
        px_n2 = np.load(ROOT / f"data/protenix_base_{tgt}_noise2.npz")
        vina_rows = json.loads((ROOT / f"data/pilot1_vina_{tgt}.json").read_text())
        vina_by_idx = {r["idx"]: r for r in vina_rows}

        ok = px_main["ok"][:n_mols].copy()
        if args.mode == "multi":
            bz_main = np.load(ROOT / f"data/boltz2_{tgt}_main.npz")
            bz_n2 = np.load(ROOT / f"data/boltz2_{tgt}_noise2.npz")
            ok = ok & bz_main["ok"][:n_mols]

        tr_idx = np.array([i for i in range(1536) if ok[i]])
        anchor_smis = set(Chem.MolToSmiles(Chem.MolFromSmiles(mols[i]["smiles"]), canonical=True) for i in tr_idx)
        ref_smi = Chem.MolToSmiles(Chem.MolFromSmiles(refs[tgt]["smiles"]), canonical=True)
        ref_mol = Chem.MolFromSmiles(ref_smi)
        ref_fp = mfg.GetFingerprint(ref_mol)

        # Uniform ZERO-BOLTZ-2 properties across tr_idx
        vina_tr = np.array([vina_by_idx[i]["vina"] if (i in vina_by_idx and vina_by_idx[i]["ok"]) else -6.0 for i in tr_idx], dtype=np.float64)
        ha_tr = np.array([mols[i]["heavy_atoms"] for i in tr_idx], dtype=np.float64)
        le_tr = -vina_tr / np.maximum(ha_tr, 10.0)
        qed_tr = np.array([mols[i]["qed"] for i in tr_idx], dtype=np.float64)
        sa_tr = np.array([sascorer.calculateScore(Chem.MolFromSmiles(mols[i]["smiles"])) for i in tr_idx], dtype=np.float64)
        pxc_tr = px_main["contact_prob"][tr_idx].astype(np.float64)
        if args.mode == "multi":
            # Residualize Boltz-2 trunk contact on HA and combine equally with Protenix trunk contact (ZERO Boltz-2 diffusion!)
            bzc_tr = bz_main["pocket_contact_mean"][tr_idx].astype(np.float64)
            xc = ha_tr - ha_tr.mean()
            bzc_res = bzc_tr - (bzc_tr.mean() + (np.dot(xc, bzc_tr - bzc_tr.mean()) / max(np.dot(xc, xc), 1e-12)) * xc)
            zsc = lambda a: (a - a.mean()) / max(a.std(), 1e-8)
            trunk_c_tr = 0.5 * zsc(pxc_tr) + 0.5 * zsc(bzc_res)
        else:
            trunk_c_tr = pxc_tr

        # Build representations
        X_px, X_px1, X_px2, _ = build_views(px_main, px_n2, n_mols, tr_idx, ok)
        d_px = X_px.shape[1]
        X_px_z, mu_px_z, sd_px_z = zscore_fit_apply(X_px[tr_idx], X_px)

        st_px_nw = stats_from_noise_cov(X_px[tr_idx], X_px1, X_px2, eta=0.85)
        W_px_nw, _ = st_px_nw.whitener(0.10)
        Z_px_nw = F.normalize(((X_px.to(maps.DT) - st_px_nw.mu) @ W_px_nw).float(), dim=1)

        st_px_zca = maps.Stats(X_px[tr_idx])
        W_px_zca, _ = st_px_zca.whitener(0.10)
        Z_px_zca = F.normalize(((X_px.to(maps.DT) - st_px_zca.mu) @ W_px_zca).float(), dim=1)

        if args.mode == "multi":
            X_bz, X_bz1, X_bz2, _ = build_views(bz_main, bz_n2, n_mols, tr_idx, ok)
            d_bz = X_bz.shape[1]
            X_bz_z, mu_bz_z, sd_bz_z = zscore_fit_apply(X_bz[tr_idx], X_bz)
            X_raw = torch.cat([X_px_z / (d_px ** 0.5), X_bz_z / (d_bz ** 0.5)], dim=1)

            st_bz_nw = stats_from_noise_cov(X_bz[tr_idx], X_bz1, X_bz2, eta=1.00)
            W_bz_nw, _ = st_bz_nw.whitener(0.10)
            Z_bz_nw = F.normalize(((X_bz.to(maps.DT) - st_bz_nw.mu) @ W_bz_nw).float(), dim=1)
            U_nw = torch.cat([Z_px_nw, Z_bz_nw], dim=1)

            st_bz_zca = maps.Stats(X_bz[tr_idx])
            W_bz_zca, _ = st_bz_zca.whitener(0.10)
            Z_bz_zca = F.normalize(((X_bz.to(maps.DT) - st_bz_zca.mu) @ W_bz_zca).float(), dim=1)
            U_zca = torch.cat([Z_px_zca, Z_bz_zca], dim=1)
            bsplit = d_px
        else:
            X_bz = None
            X_raw = X_px_z
            U_nw = Z_px_nw
            U_zca = Z_px_zca
            bsplit = None

        # Fit all bridges & time them cleanly
        fit_times = {}
        t0 = time.time()
        if args.mode == "multi":
            M_nw = maps.BlockRidge([Z_px_nw[tr_idx], Z_bz_nw[tr_idx]], Y_vae[tr_idx], rescale=False)
        else:
            M_nw = maps.fit_wridge(Z_px_nw[tr_idx], Y_vae[tr_idx], maps.Stats(Z_px_nw[tr_idx]), maps.Stats(Y_vae[tr_idx]), gamma=0.10)
        fit_times["irp_nw_blockridge"] = round(time.time() - t0, 3)

        t0 = time.time()
        fn_nw_rbf = fit_rbf_callable(U_nw[tr_idx], Y_vae[tr_idx])
        fit_times["irp_nw_br_rbf"] = round(fit_times["irp_nw_blockridge"] + (time.time() - t0), 3)
        fit_times["raw_space_nw_br"] = fit_times["irp_nw_blockridge"]

        t0 = time.time()
        if args.mode == "multi":
            M_zca = maps.BlockRidge([Z_px_zca[tr_idx], Z_bz_zca[tr_idx]], Y_vae[tr_idx], rescale=False)
        else:
            M_zca = maps.fit_wridge(Z_px_zca[tr_idx], Y_vae[tr_idx], maps.Stats(Z_px_zca[tr_idx]), maps.Stats(Y_vae[tr_idx]), gamma=0.10)
        fit_times["zca_blockridge"] = round(time.time() - t0, 3)

        t0 = time.time()
        M_pr = maps.fit_ridge(X_raw[tr_idx], Y_vae[tr_idx])
        fit_times["plain_ridge"] = round(time.time() - t0, 3)

        t0 = time.time()
        fn_pls = fit_pls_cv(X_raw[tr_idx], Y_vae[tr_idx])
        fit_times["pls_regression"] = round(time.time() - t0, 3)

        t0 = time.time()
        fn_rr = fit_relative_reps(X_raw[tr_idx], Y_vae[tr_idx])
        fit_times["relrep_ridge"] = round(time.time() - t0, 3)

        t0 = time.time()
        M_proc = maps.fit_procrustes(X_raw[tr_idx], Y_vae[tr_idx])
        fit_times["platos_key_procrustes"] = round(time.time() - t0, 3)

        t0 = time.time()
        H_tr = {"px": X_px[tr_idx], "vae": Y_vae[tr_idx]} if args.mode == "single" else {"px": X_px[tr_idx], "bz": X_bz[tr_idx], "vae": Y_vae[tr_idx]}
        _, bus_uab = fit_uab_bus(H_tr, target_key="vae", D=256, steps=500, seed=42)
        fit_times["uab_bus"] = round(time.time() - t0, 3)

        t0 = time.time()
        fn_clip = fit_clip_adapter(X_raw[tr_idx], Y_vae[tr_idx], D=256, steps=500, seed=42)
        fit_times["clip_adapter"] = round(time.time() - t0, 3)

        t0 = time.time()
        fn_cfm = fit_flow_matching(X_raw[tr_idx], Y_vae[tr_idx], hid=384, steps=600, n_ode=20, seed=42)
        fit_times["flow_matching"] = round(time.time() - t0, 3)

        t0 = time.time()
        fn_mlp = fit_residual_mlp(X_raw[tr_idx], Y_vae[tr_idx], hid=384, steps=500, seed=42)
        fit_times["residual_mlp"] = round(time.time() - t0, 3)

        # Shuffled-Anchor negative control (random permutation of Y_vae!)
        t0 = time.time()
        perm_shuf = torch.randperm(len(tr_idx), generator=torch.Generator().manual_seed(999))
        Y_shuf = Y_vae[tr_idx][perm_shuf]
        if args.mode == "multi":
            M_shuf = maps.BlockRidge([Z_px_nw[tr_idx], Z_bz_nw[tr_idx]], Y_shuf, rescale=False)
        else:
            M_shuf = maps.fit_wridge(Z_px_nw[tr_idx], Y_shuf, maps.Stats(Z_px_nw[tr_idx]), maps.Stats(Y_shuf), gamma=0.10)
        fit_times["shuffled_anchor_stitcher"] = round(time.time() - t0, 3)
        fit_times["random_vae_prior"] = 0.0
        fit_times["top5_best_anchors"] = 0.0

        # Run matched ZERO-BOLTZ-2 GP-UCB in NW, ZCA, Raw, and UAB-Bus spaces!
        print(f"[{tgt.upper()}] Running matched zero-Boltz-2 GP-UCB in NW, ZCA, Raw, and UAB-Bus spaces...", flush=True)
        U_opt_nw, gp_nw = run_gp_ucb_zero_boltz(U_nw[tr_idx], vina_tr, le_tr, trunk_c_tr, qed_tr, sa_tr, block_split=bsplit, n_starts=32, steps=160)
        U_opt_zca, gp_zca = run_gp_ucb_zero_boltz(U_zca[tr_idx], vina_tr, le_tr, trunk_c_tr, qed_tr, sa_tr, block_split=bsplit, n_starts=32, steps=160)
        U_opt_raw_n, gp_raw = run_gp_ucb_zero_boltz(X_raw[tr_idx], vina_tr, le_tr, trunk_c_tr, qed_tr, sa_tr, block_split=bsplit, n_starts=32, steps=160)

        if args.mode == "multi":
            med_px = float(X_raw[tr_idx, :d_px].norm(dim=1).median().item())
            med_bz = float(X_raw[tr_idx, d_px:].norm(dim=1).median().item())
            X_opt_raw = torch.cat([U_opt_raw_n[:, :d_px] * med_px, U_opt_raw_n[:, d_px:] * med_bz], dim=1)
            X_px_fr = X_opt_raw[:, :d_px] * (d_px ** 0.5) * sd_px_z + mu_px_z
            X_bz_fr = X_opt_raw[:, d_px:] * (d_bz ** 0.5) * sd_bz_z + mu_bz_z
            Z_px_fr_nw = F.normalize(((X_px_fr.to(maps.DT) - st_px_nw.mu) @ W_px_nw).float(), dim=1)
            Z_bz_fr_nw = F.normalize(((X_bz_fr.to(maps.DT) - st_bz_nw.mu) @ W_bz_nw).float(), dim=1)
        else:
            med_px = float(X_raw[tr_idx].norm(dim=1).median().item())
            X_opt_raw = U_opt_raw_n * med_px
            X_px_fr = X_opt_raw * sd_px_z + mu_px_z
            Z_px_fr_nw = F.normalize(((X_px_fr.to(maps.DT) - st_px_nw.mu) @ W_px_nw).float(), dim=1)

        with torch.no_grad():
            if args.mode == "multi":
                Z_bus_tr = 0.5 * (bus_uab.encode("px", X_px[tr_idx].float()) + bus_uab.encode("bz", X_bz[tr_idx].float()))
            else:
                Z_bus_tr = bus_uab.encode("px", X_px[tr_idx].float())
            med_bus = float(Z_bus_tr.norm(dim=1).median().item())
        U_opt_bus_n, gp_bus = run_gp_ucb_zero_boltz(Z_bus_tr, vina_tr, le_tr, trunk_c_tr, qed_tr, sa_tr, block_split=None, n_starts=32, steps=160)
        with torch.no_grad():
            Z_uab_vae = bus_uab.decode("vae", U_opt_bus_n * med_bus).float()

        print(f"  GP LOO-R2 | NW={gp_nw} | ZCA={gp_zca} | Raw={gp_raw} | UAB={gp_bus}", flush=True)

        # Map all 14 continuous generative methods into VAE-v3-Broad latent space
        g_prior = torch.Generator().manual_seed(2026)
        Z_prior = torch.randn(32, Y_vae.shape[1], generator=g_prior)

        if args.mode == "multi":
            Z_nw_br = M_nw([U_opt_nw[:, :d_px], U_opt_nw[:, d_px:]]).float()
            Z_raw_nw = M_nw([Z_px_fr_nw, Z_bz_fr_nw]).float()
            Z_zca_br = M_zca([U_opt_zca[:, :d_px], U_opt_zca[:, d_px:]]).float()
            Z_shuf = M_shuf([U_opt_nw[:, :d_px], U_opt_nw[:, d_px:]]).float()
        else:
            Z_nw_br = M_nw(U_opt_nw).float()
            Z_raw_nw = M_nw(Z_px_fr_nw).float()
            Z_zca_br = M_zca(U_opt_zca).float()
            Z_shuf = M_shuf(U_opt_nw).float()

        Z_by_arm = {
            "irp_nw_blockridge": Z_nw_br,
            "irp_nw_br_rbf": 0.5 * Z_nw_br + 0.5 * fn_nw_rbf(U_opt_nw),
            "raw_space_nw_br": Z_raw_nw,
            "zca_blockridge": Z_zca_br,
            "plain_ridge": M_pr(X_opt_raw).float(),
            "pls_regression": fn_pls(X_opt_raw),
            "relrep_ridge": fn_rr(X_opt_raw),
            "platos_key_procrustes": M_proc(X_opt_raw).float(),
            "uab_bus": Z_uab_vae,
            "clip_adapter": fn_clip(X_opt_raw),
            "flow_matching": fn_cfm(X_opt_raw),
            "residual_mlp": fn_mlp(X_opt_raw),
            "random_vae_prior": Z_prior,
            "shuffled_anchor_stitcher": Z_shuf,
        }

        # Decode ALL 32 molecules per method with zero-gallery LC16
        raw_decoded_by_arm = {}
        unique_to_dock = {ref_smi}
        for arm, Zg in Z_by_arm.items():
            smis = decode_lc(vae, vocab, tok2id, max_len, Zg, k_samples=16, temp=0.62)
            raw_decoded_by_arm[arm] = smis
            for s in smis:
                m = Chem.MolFromSmiles(s) if s else None
                if m is not None and m.GetNumHeavyAtoms() >= 6:
                    unique_to_dock.add(Chem.MolToSmiles(m, canonical=True))

        # Add Top-32 pre-ranked anchors (by -Vina + 3*QED - 0.5*SA) for real GNINA CNN rescoring -> top5_best_anchors virtual screening baseline!
        anc_pre_score = (-vina_tr) + 3.0 * qed_tr - 0.5 * sa_tr
        top32_anc_pos = np.argsort(-anc_pre_score)[:32]
        top32_anc_smis = [Chem.MolToSmiles(Chem.MolFromSmiles(mols[tr_idx[p]]["smiles"]), canonical=True) for p in top32_anc_pos]
        raw_decoded_by_arm["top5_best_anchors"] = top32_anc_smis
        unique_to_dock.update(top32_anc_smis)

        unique_list = sorted(unique_to_dock)
        print(f"[{tgt.upper()}] Docking {len(unique_list)} unique molecules across all 15 arms + crystal with REAL GNINA (--cnn_scoring rescore)...", flush=True)
        with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
            dock_res = list(ex.map(dock_one, [(i, s, tgt, "rescore") for i, s in enumerate(unique_list)], chunksize=1))
        dock_map = {r["smiles"]: r for r in dock_res}

        # Precompute Morgan-r2 fingerprints + NN-Tanimoto to 225k VAE corpus & crystal ONCE per unique SMILES!
        print(f"[{tgt.upper()}] Computing PAINS/Brenk + 225k VAE corpus NN-Tanimoto for {len(unique_list)} unique molecules...", flush=True)
        chem_cache = {}
        for cs in unique_list:
            m = Chem.MolFromSmiles(cs)
            if m is None:
                continue
            fp = mfg.GetFingerprint(m)
            p_ok, b_ok, pb_ok = pains_brenk_clean(m)
            nn_225k = float(max(DataStructs.BulkTanimotoSimilarity(fp, vae225k_fps))) if vae225k_fps else 0.0
            tan_cryst = float(DataStructs.TanimotoSimilarity(fp, ref_fp))
            chem_cache[cs] = {
                "fp": fp,
                "heavy_atoms": int(m.GetNumHeavyAtoms()),
                "qed": float(QED.qed(m)),
                "sa": float(sascorer.calculateScore(m)),
                "pains_ok": p_ok,
                "brenk_ok": b_ok,
                "pains_brenk_ok": pb_ok,
                "nn_tan_vae225k": nn_225k,
                "tan_crystal": tan_cryst,
                "in_anchors": cs in anchor_smis,
            }

        # Build GPU panel starting with crystal_ref
        rd_ref = dock_map.get(ref_smi, {})
        cr_c = chem_cache[ref_smi]
        gpu_panel = [{
            "label": f"pub_{args.mode}_{tgt}_crystal_ref",
            "arm": "crystal_ref",
            "mode": args.mode,
            "target": tgt,
            "smiles": ref_smi,
            "heavy_atoms": cr_c["heavy_atoms"],
            "qed": round(cr_c["qed"], 4),
            "sa": round(cr_c["sa"], 3),
            "pains_brenk_ok": cr_c["pains_brenk_ok"],
            "vina": round(float(rd_ref["vina"]), 4) if rd_ref.get("ok") and rd_ref.get("vina") is not None else None,
            "cnn_score": round(float(rd_ref["cnn_score"]), 4) if rd_ref.get("ok") and rd_ref.get("cnn_score") is not None else None,
            "cnn_aff": round(float(rd_ref["cnn_aff"]), 4) if rd_ref.get("ok") and rd_ref.get("cnn_aff") is not None else None,
            "le": round(float(-rd_ref["vina"] / max(cr_c["heavy_atoms"], 1)), 4) if rd_ref.get("ok") and rd_ref.get("vina") is not None else None,
            "tan_crystal": 1.0,
            "nn_tan_vae225k": round(cr_c["nn_tan_vae225k"], 4),
            "in_anchors": False,
        }]

        # Summarize ALL 32 unfiltered molecules per method + select Blind Top-5 unique drug-sized molecules (0% anchor mem for non-anchor arms!)
        unfiltered_summaries = {}
        arm_order = [
            "irp_nw_blockridge", "irp_nw_br_rbf", "raw_space_nw_br", "zca_blockridge",
            "plain_ridge", "pls_regression", "relrep_ridge", "platos_key_procrustes",
            "uab_bus", "clip_adapter", "flow_matching", "residual_mlp",
            "top5_best_anchors", "random_vae_prior", "shuffled_anchor_stitcher",
        ]
        for arm in arm_order:
            smis32 = raw_decoded_by_arm[arm]
            all32_rows = []
            uniq_smis_all = []
            seen_u = set()
            n_valid = n_ds = n_over = n_in_anc = 0

            for s in smis32:
                m = Chem.MolFromSmiles(s) if s else None
                if m is None or m.GetNumHeavyAtoms() < 6:
                    continue
                cs = Chem.MolToSmiles(m, canonical=True)
                cc = chem_cache.get(cs)
                if cc is None:
                    continue
                n_valid += 1
                ha = cc["heavy_atoms"]
                if 10 <= ha <= 45:
                    n_ds += 1
                elif ha > 45:
                    n_over += 1
                if cc["in_anchors"]:
                    n_in_anc += 1
                if cs not in seen_u:
                    seen_u.add(cs)
                    uniq_smis_all.append(cs)
                dr = dock_map.get(cs, {})
                vv = float(dr["vina"]) if (dr.get("ok") and dr.get("vina") is not None) else None
                cs_c = float(dr["cnn_score"]) if (dr.get("ok") and dr.get("cnn_score") is not None) else None
                ca_c = float(dr["cnn_aff"]) if (dr.get("ok") and dr.get("cnn_aff") is not None) else None
                all32_rows.append({
                    "smiles": cs,
                    "heavy_atoms": ha,
                    "drug_sized": (10 <= ha <= 45),
                    "qed": cc["qed"],
                    "sa": cc["sa"],
                    "pains_ok": cc["pains_ok"],
                    "brenk_ok": cc["brenk_ok"],
                    "pains_brenk_ok": cc["pains_brenk_ok"],
                    "nn_tan_vae225k": cc["nn_tan_vae225k"],
                    "tan_crystal": cc["tan_crystal"],
                    "in_anchors": cc["in_anchors"],
                    "vina": vv,
                    "le": (-vv / max(ha, 1)) if vv is not None else None,
                    "cnn_score": cs_c,
                    "cnn_aff": ca_c,
                })

            uniq_fps = [chem_cache[cs]["fp"] for cs in uniq_smis_all]
            div_pw = mean_pairwise_diversity(uniq_fps)

            v_list = [r["vina"] for r in all32_rows if r["vina"] is not None]
            le_list = [r["le"] for r in all32_rows if r["le"] is not None]
            cn_list = [r["cnn_score"] for r in all32_rows if r["cnn_score"] is not None]
            ca_list = [r["cnn_aff"] for r in all32_rows if r["cnn_aff"] is not None]
            q_list = [r["qed"] for r in all32_rows]
            s_list = [r["sa"] for r in all32_rows]
            pb_list = [1.0 if r["pains_brenk_ok"] else 0.0 for r in all32_rows]
            p_list = [1.0 if r["pains_ok"] else 0.0 for r in all32_rows]
            b_list = [1.0 if r["brenk_ok"] else 0.0 for r in all32_rows]
            tc_list = [r["tan_crystal"] for r in all32_rows]
            nv_list = [r["nn_tan_vae225k"] for r in all32_rows]

            unfiltered_summaries[arm] = {
                "n_total": len(smis32),
                "n_valid": n_valid,
                "drug_sized_rate": round(n_ds / max(len(smis32), 1), 4),
                "oversized_gt45_rate": round(n_over / max(len(smis32), 1), 4),
                "uniqueness_rate": round(len(uniq_smis_all) / max(n_valid, 1), 4),
                "n_unique": len(uniq_smis_all),
                "in_anchors_rate": round(n_in_anc / max(n_valid, 1), 4),
                "pairwise_diversity": round(div_pw, 4) if div_pw is not None else None,
                "pains_free_rate": round(float(np.mean(p_list)), 4) if p_list else None,
                "brenk_free_rate": round(float(np.mean(b_list)), 4) if b_list else None,
                "pains_brenk_free_rate": round(float(np.mean(pb_list)), 4) if pb_list else None,
                "vina_avg": round(float(np.mean(v_list)), 3) if v_list else None,
                "vina_best": round(float(np.min(v_list)), 3) if v_list else None,
                "le_avg": round(float(np.mean(le_list)), 3) if le_list else None,
                "cnn_score_avg": round(float(np.mean(cn_list)), 3) if cn_list else None,
                "cnn_aff_avg": round(float(np.mean(ca_list)), 3) if ca_list else None,
                "qed_avg": round(float(np.mean(q_list)), 3) if q_list else None,
                "sa_avg": round(float(np.mean(s_list)), 2) if s_list else None,
                "tan_crystal_avg": round(float(np.mean(tc_list)), 4) if tc_list else None,
                "tan_crystal_max": round(float(np.max(tc_list)), 4) if tc_list else None,
                "nn_tan_vae225k_avg": round(float(np.mean(nv_list)), 4) if nv_list else None,
                "nn_tan_vae225k_max": round(float(np.max(nv_list)), 4) if nv_list else None,
                "fit_s": fit_times[arm],
            }

            # Blind Top-5 unique selection (drug-sized 10<=HA<=45; strictly 0% anchor memorization except top5_best_anchors!)
            cand_pool = []
            seen_c = set()
            for r in all32_rows:
                cs = r["smiles"]
                if cs in seen_c or not r["drug_sized"] or r["vina"] is None:
                    continue
                if arm != "top5_best_anchors" and r["in_anchors"]:
                    continue
                seen_c.add(cs)
                ca = r["cnn_aff"] if r["cnn_aff"] is not None else 0.0
                blind = (-r["vina"]) + 1.0 * ca + 3.0 * r["qed"] - 0.5 * r["sa"]
                cand_pool.append({**r, "blind_rank": round(blind, 4)})
            cand_pool.sort(key=lambda x: -x["blind_rank"])
            unfiltered_summaries[arm]["n_blind_eligible"] = len(cand_pool)

            for k, row in enumerate(cand_pool[: args.n_panel_per_arm]):
                gpu_panel.append({
                    "label": f"pub_{args.mode}_{tgt}_{arm}_{k}",
                    "arm": arm,
                    "mode": args.mode,
                    "target": tgt,
                    "smiles": row["smiles"],
                    "heavy_atoms": row["heavy_atoms"],
                    "qed": round(row["qed"], 4),
                    "sa": round(row["sa"], 3),
                    "pains_brenk_ok": row["pains_brenk_ok"],
                    "vina": round(row["vina"], 4),
                    "cnn_score": round(row["cnn_score"], 4) if row["cnn_score"] is not None else None,
                    "cnn_aff": round(row["cnn_aff"], 4) if row["cnn_aff"] is not None else None,
                    "le": round(row["le"], 4),
                    "tan_crystal": round(row["tan_crystal"], 4),
                    "nn_tan_vae225k": round(row["nn_tan_vae225k"], 4),
                    "in_anchors": row["in_anchors"],
                    "blind_rank": row["blind_rank"],
                })

            us = unfiltered_summaries[arm]
            print(
                f"  [{tgt.upper()} {arm:24s}] ds={us['drug_sized_rate']*100:5.1f}% uniq={us['n_unique']:2d} div={us['pairwise_diversity']} "
                f"| Vina={us['vina_avg']} ({us['vina_best']}) CNNsc={us['cnn_score_avg']} QED={us['qed_avg']} SA={us['sa_avg']} "
                f"PB={us['pains_brenk_free_rate']} nn225k={us['nn_tan_vae225k_avg']}",
                flush=True,
            )

        out_p = ROOT / f"results/pub_part2_gen_{args.mode}_{tgt}.json"
        out_p.write_text(json.dumps({
            "mode": args.mode,
            "target": tgt,
            "elapsed_s": round(time.time() - t_tgt, 1),
            "gp_loo_r2": {"nw": gp_nw, "zca": gp_zca, "raw": gp_raw, "uab": gp_bus},
            "unfiltered_32": unfiltered_summaries,
            "n_gpu_panel": len(gpu_panel),
        }, indent=2) + "\n")

        panel_p = ROOT / f"data/pub_panel_{args.mode}_{tgt}.json"
        panel_p.write_text(json.dumps(gpu_panel, indent=2) + "\n")
        print(f"Saved {out_p} and {len(gpu_panel)}-cand GPU panel {panel_p} in {time.time()-t_tgt:.1f}s", flush=True)


if __name__ == "__main__":
    main()

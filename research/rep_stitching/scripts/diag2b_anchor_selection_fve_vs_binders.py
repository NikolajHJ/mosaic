"""Direction 2B Ablation: Anchor Selection Strategy & Does Higher Stitching FVE Actually Improve Generated Binders?

Directly answers Oscar's Direction 2 question across BRD4 and 2P15 with 100%-valid ChemMetricSelfiesVAE-v3-Broad:
  Part A (Anchor Selection at N = 128, 256, 512, 1024):
    Compares 4 anchor selection strategies from the 1,536-molecule zero-leakage pool on 512 unseen scaffolds:
      1. random          : Uniform random subset
      2. maxmin_diverse  : Greedy MaxMin Tanimoto diversity (maximum chemical coverage)
      3. contact_top     : Top-N highest Protenix pocket contact anchors
      4. stratified_vina : Stratified across Vina + contact quartiles (high-signal + contrast anchors)
  Part B (Controlled FVE Ladder -> Downstream De Novo Binder Quality):
    Holds the embedding-space steering vector & VAE-v3-Broad LC16 decoder FIXED while stepping stitcher fidelity
    from low FVE -> peak FVE (+0.28 -> +0.44):
      1. px_plain_ridge      (Protenix Base plain Ridge, eta=0.00)
      2. px_nw_ridge         (Protenix Base noise-whitened Ridge, eta=0.85)
      3. bz_nw_ridge         (Boltz-2 Trunk noise-whitened Ridge, eta=1.00)
      4. mm_blockridge       (Multi-model Protenix+Boltz2 BlockRidge)
      5. mm_champ_br_rbf     (Multi-model 50/50 BlockRidge + Exact-LOO RBF Kernel Ridge)
      6. mm_rbf_only         (Multi-model Exact-LOO RBF Kernel Ridge alone)
    Measures BOTH reconstruction metrics (R@1, FVE, cos, zero-gallery DecTan, Exact%) AND downstream de novo
    generation metrics (GNINA Vina avg/best, LE, QED, SA, uniqueness, and 64-seed Boltz-2 GP predicted ipSAE/AffV)!
"""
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
from diag1_vae_decoder_ceiling import safe_encode_selfies
from dock_pilot1_vina import dock_one
from pilot1_multitarget_v3_eval import eval_greedy_decode, fit_rbf_pred
from pilot1_stitch_eval import stats_from_noise_cov
from pilot12_boltz2_multimodel_cpu import build_views, eval_pred
from pilot2_hallucinate_stitch import fit_whitened_direction
from pilot4_boltz2_guided_embed_opt import DifferentiableRBFGP, decode_lc
from train_selfies_vae import SelfiesVAE

RDLogger.DisableLog("rdApp.*")
ROOT = Path("/work3/s224177/stitching_mol_20261219")


def select_maxmin_diverse(fps, k, seed_idx=0):
    n = len(fps)
    chosen = [seed_idx]
    min_dist = np.array([1.0 - float(DataStructs.TanimotoSimilarity(fps[seed_idx], fp)) for fp in fps])
    for _ in range(1, min(k, n)):
        nxt = int(np.argmax(min_dist))
        chosen.append(nxt)
        d_new = np.array([1.0 - float(DataStructs.TanimotoSimilarity(fps[nxt], fp)) for fp in fps])
        min_dist = np.minimum(min_dist, d_new)
    return np.array(chosen, dtype=int)


def select_stratified(scores, k, n_bins=8, rng=None):
    order = np.argsort(scores)
    bins = np.array_split(order, n_bins)
    per = k // n_bins
    rem = k - per * n_bins
    out = []
    for b_i, b in enumerate(bins):
        take = per + (1 if b_i < rem else 0)
        if take >= len(b):
            out.extend(b.tolist())
        else:
            sel = rng.choice(b, size=take, replace=False)
            out.extend(sel.tolist())
    return np.array(out[:k], dtype=int)


def fit_rbf_callable(U_tr, Y_tr):
    U_tr_d, Y_tr_d = U_tr.double(), Y_tr.double()
    mu_y = Y_tr_d.mean(0, keepdim=True)
    d2_tr = torch.cdist(U_tr_d, U_tr_d).pow(2)
    med_d2 = float(d2_tr[d2_tr > 0].median().item())
    best_e, best_alpha, best_ls2 = 1e18, None, None
    for sm in (0.6, 0.8, 1.1, 1.5):
        ls2 = 2.0 * sm * sm * med_d2
        K = torch.exp(-d2_tr / ls2)
        ev, Uv = torch.linalg.eigh(K)
        UtY = Uv.T @ (Y_tr_d - mu_y)
        for lam in (1e-2, 5e-2, 2e-1):
            idv = 1.0 / (ev.clamp_min(0.0) + lam)
            Kd = (Uv.pow(2) * idv.unsqueeze(0)).sum(dim=1)
            al = Uv @ (idv.unsqueeze(1) * UtY)
            err = float(((al / Kd.unsqueeze(1).clamp_min(1e-12)) ** 2).mean().item())
            if err < best_e:
                best_e, best_alpha, best_ls2 = err, al, ls2

    def fn(Uq):
        d2_q = torch.cdist(Uq.double(), U_tr_d).pow(2)
        return (torch.exp(-d2_q / best_ls2) @ best_alpha + mu_y).float()

    return fn


def main():
    t0 = time.time()
    torch.set_num_threads(8)
    mols = json.loads((ROOT / "data/pilot1_molecules.json").read_text())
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
    fps_all = [mfg.GetFingerprint(Chem.MolFromSmiles(m["smiles"])) for m in mols]

    out_all = {}
    for tgt in ("brd4", "2p15"):
        px_main = np.load(ROOT / f"data/protenix_base_{tgt}_main.npz")
        px_n2 = np.load(ROOT / f"data/protenix_base_{tgt}_noise2.npz")
        bz_main = np.load(ROOT / f"data/boltz2_{tgt}_main.npz")
        bz_n2 = np.load(ROOT / f"data/boltz2_{tgt}_noise2.npz")
        vina_rows = json.loads((ROOT / f"data/pilot1_vina_{tgt}.json").read_text())
        vina_by_idx = {r["idx"]: r for r in vina_rows}
        seed_rows = [r for r in json.loads((ROOT / f"results/boltz2_{tgt}_seed64.json").read_text()) if r.get("ok") and r.get("ipsae") is not None and r.get("aff_val") is not None]

        ok = px_main["ok"][:n_mols] & bz_main["ok"][:n_mols]
        tr_idx = np.array([i for i in range(1536) if ok[i]])
        te_idx = np.array([i for i in range(1536, n_mols) if ok[i]])
        tr_pos_by_idx = {int(ai): p for p, ai in enumerate(tr_idx)}
        gt_smis = [mols[i]["smiles"] for i in te_idx]
        mu_t = Y_vae[tr_idx].mean(0, keepdim=True)

        X_px, X_px1, X_px2, _ = build_views(px_main, px_n2, n_mols, tr_idx, ok)
        X_bz, X_bz1, X_bz2, _ = build_views(bz_main, bz_n2, n_mols, tr_idx, ok)

        # Plain vs Noise-Whitened embeddings
        st_px_pl = maps.Stats(X_px[tr_idx])
        W_px_pl, _ = st_px_pl.whitener(0.10)
        Z_px_pl = F.normalize(((X_px.to(maps.DT) - st_px_pl.mu) @ W_px_pl).float(), dim=1)

        st_px_nw = stats_from_noise_cov(X_px[tr_idx], X_px1, X_px2, eta=0.85)
        W_px_nw, _ = st_px_nw.whitener(0.10)
        Z_px_nw = F.normalize(((X_px.to(maps.DT) - st_px_nw.mu) @ W_px_nw).float(), dim=1)

        st_bz_nw = stats_from_noise_cov(X_bz[tr_idx], X_bz1, X_bz2, eta=1.00)
        W_bz_nw, _ = st_bz_nw.whitener(0.10)
        Z_bz_nw = F.normalize(((X_bz.to(maps.DT) - st_bz_nw.mu) @ W_bz_nw).float(), dim=1)

        U_mm = torch.cat([Z_px_nw, Z_bz_nw], dim=1)
        d_px = Z_px_nw.shape[1]

        # === PART A: Anchor Selection Ablation (N = 128, 256, 512, 1024) ===
        print(f"\n=== [{tgt.upper()}] PART A: ANCHOR SELECTION ABLATION (VAE-v3-Broad, Multi-Model BlockRidge) ===", flush=True)
        tr_fps = [fps_all[i] for i in tr_idx]
        tr_vinas = np.array([vina_by_idx[i]["vina"] if (i in vina_by_idx and vina_by_idx[i]["ok"]) else -6.0 for i in tr_idx])
        tr_pxc = px_main["contact_prob"][tr_idx].astype(np.float64)
        rng = np.random.default_rng(42)

        part_a = {}
        maxmin_full = select_maxmin_diverse(tr_fps, 1024, seed_idx=0)
        for N in (128, 256, 512, 1024):
            sel_map = {
                "random": rng.choice(len(tr_idx), size=N, replace=False),
                "maxmin_diverse": maxmin_full[:N],
                "contact_top": np.argsort(-tr_pxc)[:N],
                "stratified_vina": select_stratified(-tr_vinas, N, n_bins=8, rng=rng),
            }
            part_a[str(N)] = {}
            for sname, pos in sel_map.items():
                sub_idx = tr_idx[pos]
                M_br = maps.BlockRidge([Z_px_nw[sub_idx], Z_bz_nw[sub_idx]], Y_vae[sub_idx], rescale=False)
                Yh = M_br([Z_px_nw[te_idx], Z_bz_nw[te_idx]]).float()
                m = eval_pred(Yh, Y_vae[te_idx], mu_t)
                part_a[str(N)][sname] = m
                print(f"  N={N:4d} | {sname:16s} | R@1={m['r1']:6.2f}% R@10={m['r10']:6.2f}% cos={m['cos']:.4f} FVE={m['fve']:+.4f}", flush=True)

        # === PART B: Controlled FVE Ladder -> Downstream De Novo Binder Quality ===
        print(f"\n=== [{tgt.upper()}] PART B: FVE LADDER -> DOWNSTREAM DE NOVO BINDERS (Fixed Steering + VAE-v3-Broad LC16) ===", flush=True)
        # Fit 64-seed Boltz-2 GP in U_mm space & Latent-space for fast zero-oracle affinity check on decoded mols
        seed_sub = [r for r in seed_rows if r["anchor_idx"] in tr_pos_by_idx]
        seed_pos = [tr_pos_by_idx[r["anchor_idx"]] for r in seed_sub]
        Y_b64 = F.normalize(Y_vae[tr_idx[seed_pos]], dim=1)
        gpZ_affv = DifferentiableRBFGP(Y_b64, torch.tensor([-r["aff_val"] for r in seed_sub], dtype=torch.float32))
        gpZ_ips = DifferentiableRBFGP(Y_b64, torch.tensor([r["ipsae"] for r in seed_sub], dtype=torch.float32))

        # Shared steering objective (Pareto) computed identically on each source space!
        ha_tr = np.array([mols[i]["heavy_atoms"] for i in tr_idx], dtype=np.float64)
        le_tr = -tr_vinas / np.maximum(ha_tr, 10.0)
        qed_tr = np.array([mols[i]["qed"] for i in tr_idx], dtype=np.float64)
        sa_tr = np.array([sascorer.calculateScore(Chem.MolFromSmiles(mols[i]["smiles"])) for i in tr_idx], dtype=np.float64)
        zsc = lambda a: (a - a.mean()) / max(a.std(), 1e-8)
        s_pareto = 0.25 * zsc(tr_pxc) + 0.35 * zsc(-tr_vinas) + 0.20 * zsc(le_tr) + 0.12 * zsc(qed_tr) + 0.08 * zsc(-sa_tr)

        def steer_pts(X_src_tr, n_pts=28):
            st = maps.Stats(X_src_tr)
            Ws, Ws_inv = st.whitener(0.10)
            Xw = (X_src_tr.to(maps.DT) - st.mu) @ Ws
            rad = float(Xw.norm(dim=1).median().item())
            w, _, _ = fit_whitened_direction(X_src_tr, s_pareto, st, gamma=0.10, lam=0.25)
            g = torch.Generator().manual_seed(303)
            pts = []
            for k in range(n_pts):
                alpha = rad * (0.45 + 0.55 * (k / max(n_pts - 1, 1)))
                eps = torch.randn(Xw.shape[1], generator=g, dtype=maps.DT)
                eps = eps - (eps @ w) * w
                eps = eps / eps.norm().clamp_min(1e-12) * (0.45 * rad)
                xw = alpha * w + eps
                xw = xw * (rad / xw.norm().clamp_min(1e-12))
                pts.append((st.mu + xw @ Ws_inv).float())
            return torch.stack(pts, dim=0)

        # Fit 6 stitchers spanning the FVE ladder
        M_px_pl = maps.fit_wridge(Z_px_pl[tr_idx], Y_vae[tr_idx], maps.Stats(Z_px_pl[tr_idx]), maps.Stats(Y_vae[tr_idx]), gamma=0.10)
        M_px_nw = maps.fit_wridge(Z_px_nw[tr_idx], Y_vae[tr_idx], maps.Stats(Z_px_nw[tr_idx]), maps.Stats(Y_vae[tr_idx]), gamma=0.10)
        M_bz_nw = maps.fit_wridge(Z_bz_nw[tr_idx], Y_vae[tr_idx], maps.Stats(Z_bz_nw[tr_idx]), maps.Stats(Y_vae[tr_idx]), gamma=0.10)
        M_mm_br = maps.BlockRidge([Z_px_nw[tr_idx], Z_bz_nw[tr_idx]], Y_vae[tr_idx], rescale=False)
        fn_mm_rbf = fit_rbf_callable(U_mm[tr_idx], Y_vae[tr_idx])

        # Fixed steered points in each space
        P_px_pl = steer_pts(Z_px_pl[tr_idx])
        P_px_nw = steer_pts(Z_px_nw[tr_idx])
        P_bz_nw = steer_pts(Z_bz_nw[tr_idx])
        P_mm = steer_pts(U_mm[tr_idx])
        P_mm_n = torch.cat([F.normalize(P_mm[:, :d_px], dim=1), F.normalize(P_mm[:, d_px:], dim=1)], dim=1)

        ladder = [
            ("1_px_plain_ridge", M_px_pl(Z_px_pl[te_idx]).float(), M_px_pl(F.normalize(P_px_pl, dim=1)).float()),
            ("2_px_nw_ridge", M_px_nw(Z_px_nw[te_idx]).float(), M_px_nw(F.normalize(P_px_nw, dim=1)).float()),
            ("3_bz_nw_ridge", M_bz_nw(Z_bz_nw[te_idx]).float(), M_bz_nw(F.normalize(P_bz_nw, dim=1)).float()),
            ("4_mm_blockridge", M_mm_br([Z_px_nw[te_idx], Z_bz_nw[te_idx]]).float(), M_mm_br([P_mm_n[:, :d_px], P_mm_n[:, d_px:]]).float()),
            ("5_mm_champ_br_rbf", 0.5 * M_mm_br([Z_px_nw[te_idx], Z_bz_nw[te_idx]]).float() + 0.5 * fn_mm_rbf(U_mm[te_idx]), 0.5 * M_mm_br([P_mm_n[:, :d_px], P_mm_n[:, d_px:]]).float() + 0.5 * fn_mm_rbf(P_mm_n)),
            ("6_mm_rbf_only", fn_mm_rbf(U_mm[te_idx]), fn_mm_rbf(P_mm_n)),
        ]

        part_b = {}
        for lname, Yh_te, Z_gen in ladder:
            m_rec = eval_pred(Yh_te, Y_vae[te_idx], mu_t)
            d_rec = eval_greedy_decode(vae, vocab, max_len, Yh_te, gt_smis, mfg)
            smis = decode_lc(vae, vocab, tok2id, max_len, Z_gen, k_samples=16, temp=0.62)
            valid_smis = []
            for s in smis:
                mol = Chem.MolFromSmiles(s) if s else None
                if mol is not None and mol.GetNumHeavyAtoms() >= 10:
                    valid_smis.append(Chem.MolToSmiles(mol, canonical=True))
            with concurrent.futures.ProcessPoolExecutor(max_workers=8) as ex:
                vres = list(ex.map(dock_one, [(i, s, tgt, "none") for i, s in enumerate(valid_smis)], chunksize=2))
            vinas, les, qeds, sas = [], [], [], []
            for s, r in zip(valid_smis, vres):
                if r.get("ok"):
                    mol = Chem.MolFromSmiles(s)
                    vinas.append(float(r["vina"]))
                    les.append(float(-r["vina"] / max(mol.GetNumHeavyAtoms(), 1)))
                    qeds.append(float(QED.qed(mol)))
                    sas.append(float(sascorer.calculateScore(mol)))
            # Predicted Boltz-2 AffV/ipSAE via decoded-latent GP
            import selfies as sf
            enc_sfs = [sf.encoder(s) for s in valid_smis]
            Z_d = F.normalize(vae.encode(safe_encode_selfies(enc_sfs, tok2id, max_len).long())[0].detach(), dim=1)
            with torch.no_grad():
                za, _ = gpZ_affv.predict(Z_d)
                zi, _ = gpZ_ips.predict(Z_d)
            p_affv = float(-(za.mean().item() * gpZ_affv.y_std + gpZ_affv.y_mu))
            p_ips = float(zi.mean().item() * gpZ_ips.y_std + gpZ_ips.y_mu)
            row = {
                **m_rec,
                "dec_tan": d_rec["dec_tan_mean"],
                "exact_pct": d_rec["exact_pct"],
                "n_gen_ok": len(vinas),
                "uniq_pct": round(len(set(valid_smis)) / max(len(valid_smis), 1) * 100.0, 1),
                "vina_avg": round(float(np.mean(vinas)), 3) if vinas else None,
                "vina_best": round(float(np.min(vinas)), 3) if vinas else None,
                "le_avg": round(float(np.mean(les)), 3) if les else None,
                "qed_avg": round(float(np.mean(qeds)), 3) if qeds else None,
                "sa_avg": round(float(np.mean(sas)), 2) if sas else None,
                "pred_affv": round(p_affv, 3),
                "pred_ipsae": round(p_ips, 3),
            }
            part_b[lname] = row
            print(
                f"  {lname:18s} | R@1={row['r1']:6.2f}% FVE={row['fve']:+.4f} DecTan={row['dec_tan']:.3f} Ex={row['exact_pct']:4.2f}% "
                f"| Gen Vina={row['vina_avg']:.3f} ({row['vina_best']:.3f}) LE={row['le_avg']:.3f} QED={row['qed_avg']:.3f} SA={row['sa_avg']:.2f} "
                f"| predAffV={row['pred_affv']:+.3f} predIpSAE={row['pred_ipsae']:.3f}",
                flush=True,
            )

        out_all[tgt] = {"part_a_anchor_selection": part_a, "part_b_fve_ladder_binders": part_b}

    out_p = ROOT / "results/diag2b_anchor_selection_fve_vs_binders.json"
    out_p.write_text(json.dumps({"elapsed_s": round(time.time() - t0, 1), "targets": out_all}, indent=2) + "\n")
    print(f"Saved {out_p} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()

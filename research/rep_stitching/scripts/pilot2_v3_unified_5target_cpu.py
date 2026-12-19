"""Unified 5-Target De Novo Benchmark with ChemMetricSelfiesVAE-v3-Broad (100% R@1) + Champion Stitcher + LC16.

Runs 5 strictly fair, zero-leakage, controlled arms on any completed target (BRD4, 2P15, 3ZME, 2IOK, 3A2I)
using ZERO Boltz-2 diffusion (pure Protenix Base trunk + GNINA Vina anchor bank):
  1. ctrl_vae_prior             : Unconditioned random prior draws from VAE-v3-Broad
  2. B1_px_only_nogal_lc16      : ZERO Vina, ZERO Gallery! Pure Protenix contact steering -> LC16
  3. B2_linear_pareto_nogal_lc16: Whitened linear Pareto (PxContact + Vina + LE + QED - SA), ZERO Gallery -> LC16
  4. B3_gp_ucb_nogal_lc16       : Multi-start Nonlinear RBF-GP-UCB in Protenix space, ZERO Gallery -> LC16
  5. B4_gp_ucb_gal35_lc8        : Multi-start Nonlinear RBF-GP-UCB in Protenix space + light Gallery (w=0.35) -> LC8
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
from diag1_vae_decoder_ceiling import safe_encode_selfies
from dock_pilot1_vina import dock_one
from pilot1_deep_ablation import gallery_denoise
from pilot1_stitch_eval import stats_from_noise_cov
from pilot12_boltz2_multimodel_cpu import build_views
from pilot2_hallucinate_stitch import fit_whitened_direction
from pilot4_boltz2_guided_embed_opt import DifferentiableRBFGP, decode_lc
from train_selfies_vae import SelfiesVAE

RDLogger.DisableLog("rdApp.*")
ROOT = Path("/work3/s224177/stitching_mol_20261219")


def residualize_on_ha(y: np.ndarray, ha: np.ndarray) -> np.ndarray:
    xc = ha - ha.mean()
    yc = y - y.mean()
    beta = float(np.dot(xc, yc) / max(np.dot(xc, xc), 1e-12))
    return yc - beta * xc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", required=True)
    ap.add_argument("--n-per-arm", type=int, default=32)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    t0 = time.time()
    torch.set_num_threads(8)
    tgt = args.target

    mols = json.loads((ROOT / "data/pilot1_molecules.json").read_text())
    refs = json.loads((ROOT / "data/reference_ligands.json").read_text())
    corpus = json.loads((ROOT / "data/vae_corpus_v3_broad.json").read_text())
    vina_rows = json.loads((ROOT / f"data/pilot1_vina_{tgt}.json").read_text())
    vina_by_idx = {r["idx"]: r for r in vina_rows}

    px_main = np.load(ROOT / f"data/protenix_base_{tgt}_main.npz")
    px_n2 = np.load(ROOT / f"data/protenix_base_{tgt}_noise2.npz")
    n_mols = len(mols)
    ok_px = px_main["ok"][:n_mols]
    tr_idx = np.array([i for i in range(1536) if ok_px[i]])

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
    gal_rows = corpus["train"][:16384]
    Y_gal = encode_sfs([r[1] for r in gal_rows])
    gal_set = set(r[0] for r in gal_rows)
    st_vae = maps.Stats(Y_vae[tr_idx])

    # Build conformer-noise-whitened normalized Protenix Base space U_px
    X_px, X_px1, X_px2, _ = build_views(px_main, px_n2, n_mols, tr_idx, ok_px)
    st_px = stats_from_noise_cov(X_px[tr_idx], X_px1, X_px2, eta=0.85)
    W_px, _ = st_px.whitener(0.10)
    U_all = F.normalize(((X_px.to(maps.DT) - st_px.mu) @ W_px).float(), dim=1)
    U_tr = U_all[tr_idx]

    # Fit 50/50 Champion Stitcher (NW-Ridge + Exact-LOO RBF Kernel Ridge) -> VAE-v3-Broad
    M_lin = maps.fit_wridge(U_tr, Y_vae[tr_idx], maps.Stats(U_tr), st_vae, gamma=0.10)
    U_tr_d = U_tr.double()
    Y_tr_d = Y_vae[tr_idx].double()
    mu_y_d = Y_tr_d.mean(0, keepdim=True)
    d2_tr = torch.cdist(U_tr_d, U_tr_d).pow(2)
    med_d2 = float(d2_tr[d2_tr > 0].median().item())
    best_e, best_alpha, best_ls2 = 1e18, None, None
    for sm in (0.6, 0.8, 1.1, 1.5):
        ls2 = 2.0 * sm * sm * med_d2
        K = torch.exp(-d2_tr / ls2)
        ev, Uv = torch.linalg.eigh(K)
        UtY = Uv.T @ (Y_tr_d - mu_y_d)
        for lam in (1e-2, 5e-2, 2e-1):
            idv = 1.0 / (ev.clamp_min(0.0) + lam)
            Kd = (Uv.pow(2) * idv.unsqueeze(0)).sum(dim=1)
            al = Uv @ (idv.unsqueeze(1) * UtY)
            err = float(((al / Kd.unsqueeze(1).clamp_min(1e-12)) ** 2).mean().item())
            if err < best_e:
                best_e, best_alpha, best_ls2 = err, al, ls2

    def stitch_champ(Uq: torch.Tensor) -> torch.Tensor:
        Uq = F.normalize(Uq, dim=1)
        z_l = M_lin(Uq).float()
        d2_q = torch.cdist(Uq.double(), U_tr_d).pow(2)
        z_r = (torch.exp(-d2_q / best_ls2) @ best_alpha + mu_y_d).float()
        return 0.5 * z_l + 0.5 * z_r

    # Anchor property vectors
    vina_tr = np.array([vina_by_idx[i]["vina"] if (i in vina_by_idx and vina_by_idx[i]["ok"]) else -6.0 for i in tr_idx], dtype=np.float64)
    ha_tr = np.array([mols[i]["heavy_atoms"] for i in tr_idx], dtype=np.float64)
    le_tr = -vina_tr / np.maximum(ha_tr, 10.0)
    qed_tr = np.array([mols[i]["qed"] for i in tr_idx], dtype=np.float64)
    sa_tr = np.array([sascorer.calculateScore(Chem.MolFromSmiles(mols[i]["smiles"])) for i in tr_idx], dtype=np.float64)
    px_c_tr = px_main["contact_prob"][tr_idx].astype(np.float64)
    px_c_res = residualize_on_ha(px_c_tr, ha_tr)

    zsc = lambda a: (a - a.mean()) / max(a.std(), 1e-8)
    s_px_only = 0.55 * zsc(px_c_tr) + 0.45 * zsc(px_c_res)
    s_pareto = 0.25 * zsc(px_c_res) + 0.35 * zsc(-vina_tr) + 0.20 * zsc(le_tr) + 0.12 * zsc(qed_tr) + 0.08 * zsc(-sa_tr)

    # Differentiable RBF-GP surrogates in Protenix Base space
    gp_pxc = DifferentiableRBFGP(U_tr, torch.tensor(px_c_res, dtype=torch.float32))
    gp_vin = DifferentiableRBFGP(U_tr, torch.tensor(-vina_tr, dtype=torch.float32))
    gp_le = DifferentiableRBFGP(U_tr, torch.tensor(le_tr, dtype=torch.float32))
    gp_qed = DifferentiableRBFGP(U_tr, torch.tensor(qed_tr, dtype=torch.float32))
    gp_sa = DifferentiableRBFGP(U_tr, torch.tensor(-sa_tr, dtype=torch.float32))
    print(
        f"[{tgt.upper()}] Protenix-space GP LOO-R^2: PxC_res={gp_pxc.loo_r2:+.3f}, -Vina={gp_vin.loo_r2:+.3f}, "
        f"LE={gp_le.loo_r2:+.3f}, QED={gp_qed.loo_r2:+.3f}, -SA={gp_sa.loo_r2:+.3f}",
        flush=True,
    )

    # Linear arms helper
    st_u = maps.Stats(U_tr)
    Ws_u, Ws_u_inv = st_u.whitener(0.10)
    Uw_tr = (U_tr.to(maps.DT) - st_u.mu) @ Ws_u
    med_rad = float(Uw_tr.norm(dim=1).median().item())

    def linear_pts(score_vec, seed):
        w_u, _, _ = fit_whitened_direction(U_tr, score_vec, st_u, gamma=0.10, lam=0.25)
        g = torch.Generator().manual_seed(seed)
        pts = []
        for k in range(args.n_per_arm):
            alpha = med_rad * (0.45 + 0.55 * (k / max(args.n_per_arm - 1, 1)))
            eps = torch.randn(Uw_tr.shape[1], generator=g, dtype=maps.DT)
            eps = eps - (eps @ w_u) * w_u
            eps = eps / eps.norm().clamp_min(1e-12) * (0.45 * med_rad)
            xw = alpha * w_u + eps
            xw = xw * (med_rad / xw.norm().clamp_min(1e-12))
            pts.append((st_u.mu + xw @ Ws_u_inv).float())
        return torch.stack(pts, dim=0)

    U_B1 = linear_pts(s_px_only, seed=101)
    U_B2 = linear_pts(s_pareto, seed=202)

    # Nonlinear GP-UCB gradient ascent directly in Protenix Base space!
    with torch.no_grad():
        d2_anc = torch.cdist(U_tr, U_tr).pow(2)
        d2_anc.fill_diagonal_(1e9)
        knn8_ref = float(d2_anc.topk(8, largest=False, dim=1).values.mean().item())

    start_idx = np.argsort(-s_pareto)[: args.n_per_arm]
    torch.manual_seed(2029)
    U_opt = (U_tr[start_idx] + 0.03 * torch.randn_like(U_tr[start_idx])).clone().detach().requires_grad_(True)
    opt = torch.optim.Adam([U_opt], lr=0.015)
    for step in range(180):
        Up = F.normalize(U_opt, dim=1)
        m_c, s_c = gp_pxc.predict(Up)
        m_v, s_v = gp_vin.predict(Up)
        m_l, _ = gp_le.predict(Up)
        m_q, _ = gp_qed.predict(Up)
        m_s, _ = gp_sa.predict(Up)
        knn_d2 = torch.cdist(Up, U_tr).pow(2).topk(8, largest=False, dim=1).values.mean(dim=1)
        man_pen = F.relu(knn_d2 - 1.15 * knn8_ref).pow(2) * 8.0
        d2_self = torch.cdist(Up, Up).pow(2) + torch.eye(len(Up)) * 10.0
        repel = torch.exp(-d2_self / (0.25 * knn8_ref)).mean(dim=1) * 0.40
        beta = 0.20 * (1.0 - step / 180.0)
        obj = 0.22 * m_c + 0.38 * m_v + 0.22 * m_l + 0.12 * m_q + 0.08 * m_s + beta * (0.5 * s_c + 0.5 * s_v) - man_pen - repel
        opt.zero_grad()
        (-obj.mean()).backward()
        opt.step()
    U_GP = F.normalize(U_opt.detach(), dim=1)

    # Prior control latent draws from VAE-v3-Broad empirical Gaussian
    torch.manual_seed(77)
    mu_z = Y_vae[tr_idx].mean(0, keepdim=True)
    sd_z = Y_vae[tr_idx].std(0, keepdim=True)
    Z_prior = mu_z + sd_z * torch.randn(args.n_per_arm, Y_vae.shape[1])

    Z_B1 = stitch_champ(U_B1)
    Z_B2 = stitch_champ(U_B2)
    Z_B3 = stitch_champ(U_GP)
    Z_B4 = gallery_denoise(Z_B3, Y_gal, st_vae.mu, w=0.35, k=4, tau=0.06)

    arms_smis = {
        "ctrl_vae_prior": decode_lc(vae, vocab, tok2id, max_len, Z_prior, k_samples=8, temp=0.60),
        "B1_px_only_nogal_lc16": decode_lc(vae, vocab, tok2id, max_len, Z_B1, k_samples=16, temp=0.62),
        "B2_linear_pareto_nogal_lc16": decode_lc(vae, vocab, tok2id, max_len, Z_B2, k_samples=16, temp=0.62),
        "B3_gp_ucb_nogal_lc16": decode_lc(vae, vocab, tok2id, max_len, Z_B3, k_samples=16, temp=0.62),
        "B4_gp_ucb_gal35_lc8": decode_lc(vae, vocab, tok2id, max_len, Z_B4, k_samples=8, temp=0.60),
    }

    mfg = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    ref_fp = mfg.GetFingerprint(Chem.MolFromSmiles(refs[tgt]["smiles"]))
    anchor_smis = set(m["smiles"] for m in mols[:1536])

    decoded_by_arm = {}
    unique_to_dock = {}
    for arm, smis in arms_smis.items():
        rows = []
        for s in smis:
            mol = Chem.MolFromSmiles(s) if s else None
            if mol is None or mol.GetNumHeavyAtoms() < 10:
                continue
            cs = Chem.MolToSmiles(mol, canonical=True)
            rows.append({
                "smiles": cs,
                "heavy_atoms": int(mol.GetNumHeavyAtoms()),
                "qed": float(QED.qed(mol)),
                "sa": float(sascorer.calculateScore(mol)),
                "ref_tan": float(DataStructs.TanimotoSimilarity(mfg.GetFingerprint(mol), ref_fp)),
                "novel_anc": cs not in anchor_smis,
                "novel_gal": cs not in gal_set,
            })
            unique_to_dock[cs] = None
        decoded_by_arm[arm] = rows

    smis_list = list(unique_to_dock.keys())
    print(f"[{tgt.upper()}] Docking {len(smis_list)} unique VAE-v3-Broad candidates across 5 arms...", flush=True)
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
        vres = list(ex.map(dock_one, [(i, s, tgt, "none") for i, s in enumerate(smis_list)], chunksize=2))
    for s, res in zip(smis_list, vres):
        unique_to_dock[s] = res["vina"] if res.get("ok") else None

    summary = {}
    print(f"\n=== UNIFIED VAE-v3-BROAD DE NOVO ({tgt.upper()}, ZERO BOLTZ-2) ===", flush=True)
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
        ranked = sorted(scored, key=lambda x: x["vina"] - 1.5 * x["qed"])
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
            "ref_tan_avg": round(float(np.mean(tans)), 3) if tans else None,
            "ref_tan_max": round(float(np.max(tans)), 3) if tans else None,
            "top5": ranked[:5],
        }
        summary[arm] = summ
        print(
            f"  {arm:28s} | ok={summ['n_ok']:2d} uniq={summ['uniq_pct']:5.1f}% nov={summ['denovo_pct']:5.1f}% "
            f"HA={summ['ha_avg']:4.1f} | Vina={summ['vina_avg']:.3f} ({summ['vina_best']:.3f}) "
            f"| LE={summ['le_avg']:.3f} ({summ['le_best']:.3f}) | QED={summ['qed_avg']:.3f} | SA={summ['sa_avg']:.2f}",
            flush=True,
        )

    out_p = ROOT / f"results/pilot2_v3_unified_{tgt}.json"
    out_p.write_text(json.dumps({
        "target": tgt,
        "elapsed_s": round(time.time() - t0, 1),
        "gp_loo_r2": {
            "pxc_res": round(gp_pxc.loo_r2, 4),
            "vina": round(gp_vin.loo_r2, 4),
            "le": round(gp_le.loo_r2, 4),
            "qed": round(gp_qed.loo_r2, 4),
            "sa": round(gp_sa.loo_r2, 4),
        },
        "summary": summary,
    }, indent=2) + "\n")
    print(f"Saved {out_p} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()

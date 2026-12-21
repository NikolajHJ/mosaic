"""Unified 9-Space Representational Geometry, Linear CKA Atlas & Physicochemical/Binding Linear Probing:
Analyzes ALL 9 structural & molecular representation spaces side-by-side on the EXACT SAME 2,048 ligands
(1,536 train / 512 strictly unseen test; BRD4 pocket-conditioned embeddings for folding models):
  1. Protenix_Base_Raw   (unwhitened pocket-conditioned folding trunk)
  2. Protenix_Base_NW    (conformer-noise whitened + L2 unit sphere)
  3. Boltz2_NW           (independent MIT/Recursion folding trunk, NW + L2)
  4. COATI_142M          (published CLIP-E3GNN SMILES foundation model, z=256)
  5. VAE_v3_Broad        (custom metric-isometric SELFIES GRU-VAE, z=192)
  6. IBM_SMITED_289M     (published masked SMILES transformer, z=768)
  7. IBM_SELFIES_TED2M   (published BART SELFIES foundation model, z=128)
  8. Nikolaj_Graph60     (custom 1-shot graph VAE, z=256)
  9. Morgan_FP_2048      (exact 2048-bit ECFP4 topological chemistry ground truth)

Computes on the exact same 512 held-out molecules:
  A. Spectral Geometry: Dim, Effective Rank exp(H), EffRank/D, Participation Ratio (PR),
     Top-1 / Top-5 / Top-10 variance share, Isotropy (mean pairwise cosine).
  B. Complete 9 x 9 Centered Linear CKA Matrix (Kornblith et al. 2019).
  C. Complete 9 x 9 Pairwise Distance Spearman Correlation Matrix (including exact Tanimoto!).
  D. Held-out Ridge Linear Probe R^2 (fit on 1,536 train, tested on 512 unseen) for 10 properties:
     MW, LogP, TPSA, QED, SA, AromRings, HBD, SMILES_Len, BRD4_Vina, BRD4_Protenix_Contact!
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
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, QED, rdFingerprintGenerator
from rdkit.Contrib.SA_Score import sascorer

from coati.models.io.coati import load_e3gnn_smiles_clip_e2e
from diag1_vae_decoder_ceiling import safe_encode_selfies
from exp_coati_r2_medchem_clean import encode_coati_safe
from exp_cross_model_px_bz_alignment import linear_cka
from exp_stitch_nikolaj_graph60_vae import smiles_to_graph60_tensors
from ks import maps
from pilot1_stitch_eval import stats_from_noise_cov
from pilot12_boltz2_multimodel_cpu import build_views
from selfies_ted2m_pure import PureSelfiesTed2M
from smi_ted_pure import PureSmiTedLight
from train_selfies_vae import SelfiesVAE

RDLogger.DisableLog("rdApp.*")
ROOT = Path("/work3/s224177/stitching_mol_20261219")


def spectral_stats(Z: torch.Tensor) -> dict:
    Zc = (Z - Z.mean(0, keepdim=True)).double()
    _, S, _ = torch.linalg.svd(Zc, full_matrices=False)
    ev = (S ** 2).numpy()
    p = ev / (ev.sum() + 1e-12)
    p_nz = p[p > 1e-12]
    eff_rank = float(np.exp(-np.sum(p_nz * np.log(p_nz))))
    pr = float((ev.sum() ** 2) / ((ev ** 2).sum() + 1e-12))
    Zn = F.normalize(Z.float(), dim=1)
    G = Zn @ Zn.T
    n = G.shape[0]
    mean_cos = float((G.sum() - G.diag().sum()).item() / max(1, n * (n - 1)))
    return {
        "dim": int(Z.shape[1]),
        "eff_rank": round(eff_rank, 2),
        "eff_rank_pct": round(100.0 * eff_rank / float(Z.shape[1]), 2),
        "participation_ratio": round(pr, 2),
        "top1_var_pct": round(100.0 * float(p[0]), 2),
        "top5_var_pct": round(100.0 * float(p[: min(5, len(p))].sum()), 2),
        "top10_var_pct": round(100.0 * float(p[: min(10, len(p))].sum()), 2),
        "mean_pairwise_cos": round(mean_cos, 4),
    }


def ridge_probe_r2(X_tr: torch.Tensor, y_tr: np.ndarray, X_te: torch.Tensor, y_te: np.ndarray) -> float:
    ok_tr = np.isfinite(y_tr)
    ok_te = np.isfinite(y_te)
    X1 = X_tr[ok_tr].double()
    y1 = torch.tensor(y_tr[ok_tr], dtype=torch.float64).unsqueeze(1)
    X2 = X_te[ok_te].double()
    y2 = torch.tensor(y_te[ok_te], dtype=torch.float64).unsqueeze(1)
    mu_x = X1.mean(0, keepdim=True)
    # Center only (preserve exact representation geometry; avoid blowing up rare bits / low-variance noise dims!)
    X1c = X1 - mu_x
    X2c = X2 - mu_x
    scale = float(X1c.pow(2).sum(dim=1).mean().sqrt().clamp_min(1e-8).item())
    X1s = X1c / scale
    X2s = X2c / scale
    mu_y = y1.mean(0, keepdim=True)
    y1c = y1 - mu_y
    # Exact LOO-optimal ridge alpha over wide log-grid via SVD
    U, S, Vt = torch.linalg.svd(X1s, full_matrices=False)
    Ut_y = U.T @ y1c
    s2 = S ** 2
    best_a, best_mse = 1.0, float("inf")
    for a in [1e-4, 1e-3, 1e-2, 1e-1, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0, 1000.0, 1e4]:
        filt = s2 / (s2 + a)
        h = (U ** 2) @ filt
        yhat_tr = U @ (filt.unsqueeze(1) * Ut_y)
        loo_err = (y1c - yhat_tr).squeeze(1) / (1.0 - h).clamp_min(1e-4)
        mse = float((loo_err ** 2).mean().item())
        if mse < best_mse:
            best_mse, best_a = mse, a
    w = Vt.T @ ((S / (s2 + best_a)).unsqueeze(1) * Ut_y)
    pred = X2s @ w + mu_y
    ss_res = float(((y2 - pred) ** 2).sum().item())
    ss_tot = float(((y2 - y2.mean()) ** 2).sum().item())
    return round(1.0 - ss_res / (ss_tot + 1e-12), 4)


def main():
    t0 = time.time()
    torch.set_num_threads(8)
    mfg = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)

    mols = json.loads((ROOT / "data/pilot1_molecules.json").read_text())
    rd_mols = [Chem.MolFromSmiles(x["smiles"]) for x in mols]
    all_smis = [Chem.MolToSmiles(m, canonical=True, isomericSmiles=False) for m in rd_mols]
    n_mols = len(all_smis)

    # Load BRD4 Protenix Base + Boltz-2 + Vina + Contact
    px_main = np.load(ROOT / "data/protenix_base_brd4_main.npz")
    px_n2 = np.load(ROOT / "data/protenix_base_brd4_noise2.npz")
    bz_main = np.load(ROOT / "data/boltz2_brd4_main.npz")
    bz_n2 = np.load(ROOT / "data/boltz2_brd4_noise2.npz")

    enc, tok = load_e3gnn_smiles_clip_e2e(str(ROOT / "external/coati/grande_closed.pkl"), device="cpu")
    enc.eval()
    Y_coati, ok_coati = encode_coati_safe(enc, tok, all_smis)
    del enc

    ok = px_main["ok"][:n_mols].copy() & bz_main["ok"][:n_mols].copy() & ok_coati
    tr = np.array([i for i in range(1536) if ok[i]])
    te = np.array([i for i in range(1536, n_mols) if ok[i]])
    print(f"Common valid split: N_tr={len(tr)}, N_te={len(te)}", flush=True)

    X_px, X_px1, X_px2, _ = build_views(px_main, px_n2, n_mols, tr, ok)
    st_px = stats_from_noise_cov(X_px[tr], X_px1, X_px2, eta=0.85)
    W_px, _ = st_px.whitener(0.10)
    U_px = F.normalize(((X_px.to(maps.DT) - st_px.mu) @ W_px).float(), dim=1)

    X_bz, X_bz1, X_bz2, _ = build_views(bz_main, bz_n2, n_mols, tr, ok)
    st_bz = stats_from_noise_cov(X_bz[tr], X_bz1, X_bz2, eta=1.00)
    W_bz, _ = st_bz.whitener(0.10)
    U_bz = F.normalize(((X_bz.to(maps.DT) - st_bz.mu) @ W_bz).float(), dim=1)

    # VAE-v3-Broad
    ckpt = torch.load(ROOT / "models/selfies_vae_chem_v3_broad_z192.pt", map_location="cpu", weights_only=True)
    vocab, max_len = ckpt["vocab"], ckpt["max_len"]
    tok2id = {t: i for i, t in enumerate(vocab)}
    vae = SelfiesVAE(len(vocab), ckpt["emb_dim"], ckpt["hid_dim"], ckpt["z_dim"], max_len).eval()
    vae.load_state_dict(ckpt["state_dict"])
    xt = safe_encode_selfies([m["selfies"] for m in mols], tok2id, max_len)
    with torch.no_grad():
        Y_v3 = vae.encode(xt.long())[0].float()
    del vae

    # Nikolaj Graph60
    g60 = torch.jit.load(str(ROOT / "models/graph60-near-252000.pt"), map_location="cpu").eval()
    As, Cs, Bs = [], [], []
    for m in mols:
        t = smiles_to_graph60_tensors(m["smiles"])
        As.append(t[0]); Cs.append(t[1]); Bs.append(t[2])
    with torch.no_grad():
        Y_g60 = torch.cat([g60.encode(torch.stack(As[i:i+256]), torch.stack(Cs[i:i+256]), torch.stack(Bs[i:i+256]))[0].float() for i in range(0, n_mols, 256)], dim=0)
    del g60

    # IBM SELFIES-TED 2M
    sted = PureSelfiesTed2M(proj_act="rrelu", use_pos_offset=2)
    Y_sted = sted.encode(all_smis, batch_size=64).float()
    del sted

    # IBM SMI-TED 289M
    smit = PureSmiTedLight()
    Y_smit = smit.encode(all_smis, batch_size=64).float()
    del smit

    # Morgan FP 2048
    fps_np = np.stack([mfg.GetFingerprintAsNumPy(m).astype(np.float32) for m in rd_mols], axis=0)
    Y_fp = torch.from_numpy(fps_np)

    spaces = {
        "Protenix_Base_Raw": X_px.float(),
        "Protenix_Base_NW": U_px,
        "Boltz2_NW": U_bz,
        "COATI_142M": Y_coati.float(),
        "VAE_v3_Broad": Y_v3,
        "IBM_SMITED_289M": Y_smit,
        "IBM_SELFIES_TED2M": Y_sted,
        "Nikolaj_Graph60": Y_g60,
        "Morgan_FP_2048": Y_fp,
    }
    names = list(spaces.keys())

    # 1. Spectral geometry on held-out 512 molecules
    spec_out = {}
    print("\n=== SPECTRAL GEOMETRY (512 HELD-OUT MOLECULES) ===", flush=True)
    for nm in names:
        st = spectral_stats(spaces[nm][te])
        spec_out[nm] = st
        print(f"  {nm:20s}: D={st['dim']:4d} | EffRank={st['eff_rank']:6.1f} ({st['eff_rank_pct']:5.1f}%) | PR={st['participation_ratio']:6.1f} | Top1={st['top1_var_pct']:5.1f}% | Top10={st['top10_var_pct']:5.1f}% | MeanCos={st['mean_pairwise_cos']:+.3f}", flush=True)

    # 2. Full 9x9 Centered Linear CKA Matrix on 512 held-out molecules
    cka_mat = {a: {} for a in names}
    for i, a in enumerate(names):
        for j, b in enumerate(names):
            if j < i:
                cka_mat[a][b] = cka_mat[b][a]
            elif i == j:
                cka_mat[a][b] = 1.0
            else:
                cka_mat[a][b] = linear_cka(spaces[a][te], spaces[b][te])
    print("\n=== 9x9 LINEAR CKA MATRIX (512 HELD-OUT MOLECULES) ===", flush=True)
    hdr = " " * 20 + " ".join(f"{nm[:8]:>8s}" for nm in names)
    print(hdr, flush=True)
    for a in names:
        print(f"{a:20s}" + " ".join(f"{cka_mat[a][b]:8.3f}" for b in names), flush=True)

    # 3. Full 9x9 Pairwise Cosine-Distance Spearman Correlation Matrix
    n_te = len(te)
    triu = torch.triu(torch.ones(n_te, n_te, dtype=torch.bool), diagonal=1)
    dvecs = {}
    for nm in names:
        if nm == "Morgan_FP_2048":
            # Exact Tanimoto distance
            B = spaces[nm][te].double()
            inter = B @ B.T
            bits = B.sum(1, keepdim=True)
            tan = inter / (bits + bits.T - inter).clamp_min(1e-8)
            dvecs[nm] = (1.0 - tan)[triu].numpy()
        else:
            Zn = F.normalize(spaces[nm][te].float(), dim=1)
            dvecs[nm] = (1.0 - (Zn @ Zn.T))[triu].numpy()
    rho_mat = {a: {} for a in names}
    for i, a in enumerate(names):
        for j, b in enumerate(names):
            if j < i:
                rho_mat[a][b] = rho_mat[b][a]
            elif i == j:
                rho_mat[a][b] = 1.0
            else:
                rho_mat[a][b] = round(float(spearmanr(dvecs[a], dvecs[b]).statistic), 4)

    # 4. Held-out Linear Probe R^2 on 10 Physicochemical + Pocket-Binding Properties
    vina_rows = {r["idx"]: r for r in json.loads((ROOT / "data/pilot1_vina_brd4.json").read_text())}
    props = {
        "MW": np.array([float(Descriptors.MolWt(m)) for m in rd_mols]),
        "LogP": np.array([float(Descriptors.MolLogP(m)) for m in rd_mols]),
        "TPSA": np.array([float(Descriptors.TPSA(m)) for m in rd_mols]),
        "QED": np.array([float(QED.qed(m)) for m in rd_mols]),
        "SA": np.array([float(sascorer.calculateScore(m)) for m in rd_mols]),
        "AromRings": np.array([float(Descriptors.NumAromaticRings(m)) for m in rd_mols]),
        "HBD": np.array([float(Descriptors.NumHDonors(m)) for m in rd_mols]),
        "SMILES_Len": np.array([float(len(s)) for s in all_smis]),
        "BRD4_Vina": np.array([float(vina_rows[i]["vina"]) if i in vina_rows and vina_rows[i].get("ok") else np.nan for i in range(n_mols)]),
        "BRD4_PX_Contact": np.asarray(px_main["contact_prob"][:n_mols], dtype=np.float64),
    }
    probe_r2 = {nm: {} for nm in names}
    print("\n=== HELD-OUT LINEAR PROBE R^2 (1,536 TRAIN -> 512 UNSEEN TEST) ===", flush=True)
    pnames = list(props.keys())
    print(" " * 20 + " ".join(f"{pn[:7]:>7s}" for pn in pnames), flush=True)
    for nm in names:
        Z = spaces[nm]
        for pn in pnames:
            probe_r2[nm][pn] = ridge_probe_r2(Z[tr], props[pn][tr], Z[te], props[pn][te])
        print(f"{nm:20s}" + " ".join(f"{probe_r2[nm][pn]:7.3f}" for pn in pnames), flush=True)

    out = {
        "n_train": int(len(tr)),
        "n_test": int(len(te)),
        "spaces": names,
        "spectral_geometry": spec_out,
        "linear_cka_9x9": cka_mat,
        "pairwise_dist_spearman_9x9": rho_mat,
        "linear_probe_r2": probe_r2,
        "elapsed_s": round(time.time() - t0, 1),
    }
    p_out = ROOT / "results/exp_cross_space_geometry_cka_9spaces.json"
    p_out.write_text(json.dumps(out, indent=2) + "\n")
    print(f"\nSAVED {p_out} in {out['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()

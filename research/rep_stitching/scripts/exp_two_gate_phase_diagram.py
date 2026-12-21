"""Quantitative Two-Gate Decoder Phase Diagram across ALL 5 Molecular Decoders on Identical Splits:
  1. Published COATI 142M (z=256, autoregressive SMILES CLIP-E3GNN)
  2. ChemMetricSelfiesVAE-v3-Broad (z=192, metric-isometric SELFIES GRU-VAE)
  3. Nikolaj Graph60-near-252000 (z=256, 1-shot graph VAE)
  4. Published IBM SMI-TED Light 289M (z=768, 1-shot MLP SMILES AE)
  5. Published IBM SELFIES-TED 2M (z=128, autoregressive SELFIES BART + RReLU projector)

For every decoder on the EXACT SAME 128 unseen test molecules (and 512 unseen test mols for Gate 1 geometry):
  - Gate 1 (Encoder Geometry):
      * Effective Rank exp(H(lambda)) and normalized EffRank / D
      * Top-1 and Top-10 singular-value variance explained
      * |Pearson r(PC1, SMILES_len)| and |Pearson r(PC1, heavy_atoms)|  <-- mathematically exposes SELFIES-TED [PAD] artifact!
      * Pairwise Tanimoto Spearman rho (Euclidean & Cosine)
      * Actual BRD4 Protenix Base -> Decoder stitched R@1, FVE, and relative residual error norm:
            sigma_stitch = ||Y_hat - Y_te||_F / ||Y_te - mean(Y_te)||_F
  - Gate 2 (Off-Manifold Perturbation Phase Diagram):
      * Sweep relative isotropic Gaussian noise sigma_rel in [0.00, 0.02, 0.05, 0.10, 0.15, 0.20, 0.30, 0.50, 0.70]
        scaled by std(Z) (so sigma_rel = 1.0 corresponds to noise RMS == latent RMS!)
      * Record Valid%, Exact%, DecTan, Aromatic%, and PAINS+Brenk-Free% at every sigma_rel!
      * Compare actual stitched zero-gallery decode against the Gate 2 curve evaluated at sigma_stitch!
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

import numpy as np, selfies as sf, torch
import torch.nn.functional as F
from scipy.stats import pearsonr, spearmanr
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator

from coati.models.io.coati import load_e3gnn_smiles_clip_e2e
from diag1_vae_decoder_ceiling import safe_encode_selfies
from exp_coati_denovo_pilot import decode_coati_batch
from exp_coati_r2_medchem_clean import build_cats, encode_coati_safe
from exp_stitch_ibm_smited import eval_smis
from exp_stitch_nikolaj_graph60_vae import decode_batch_graph60, smiles_to_graph60_tensors
from ks import maps
from pilot1_multitarget_v3_eval import fit_rbf_pred
from pilot1_stitch_eval import stats_from_noise_cov
from pilot12_boltz2_multimodel_cpu import build_views, eval_pred
from selfies_ted2m_pure import PureSelfiesTed2M
from smi_ted_pure import PureSmiTedLight
from train_selfies_vae import SelfiesVAE

RDLogger.DisableLog("rdApp.*")
ROOT = Path("/work3/s224177/stitching_mol_20261219")
SIGMAS = [0.00, 0.02, 0.05, 0.10, 0.15, 0.20, 0.30, 0.50, 0.70]


def gate1_geometry(Z_te: torch.Tensor, smis_te, mfg):
    Zc = (Z_te - Z_te.mean(0, keepdim=True)).double()
    U, S, _ = torch.linalg.svd(Zc, full_matrices=False)
    ev = (S ** 2).numpy()
    p = ev / (ev.sum() + 1e-12)
    p_nz = p[p > 1e-12]
    eff_rank = float(np.exp(-np.sum(p_nz * np.log(p_nz))))
    pc1 = (U[:, 0] * S[0]).numpy()
    slen = np.array([len(s) for s in smis_te], dtype=np.float64)
    ha = np.array([Chem.MolFromSmiles(s).GetNumHeavyAtoms() for s in smis_te], dtype=np.float64)
    r_len = abs(float(pearsonr(pc1, slen).statistic))
    r_ha = abs(float(pearsonr(pc1, ha).statistic))

    fps = [mfg.GetFingerprint(Chem.MolFromSmiles(s)) for s in smis_te]
    n = len(fps)
    d_tan = []
    for i in range(n):
        d_tan.extend([1.0 - s for s in DataStructs.BulkTanimotoSimilarity(fps[i], fps[i + 1 :])])
    d_tan = np.asarray(d_tan, dtype=np.float64)
    d_euc = torch.pdist(Z_te.float(), p=2).numpy()
    zn = F.normalize(Z_te.float(), dim=1)
    d_cos = (1.0 - (zn @ zn.T))[torch.triu(torch.ones(n, n, dtype=torch.bool), diagonal=1)].numpy()
    return {
        "dim": int(Z_te.shape[1]),
        "eff_rank": round(eff_rank, 2),
        "eff_rank_frac": round(eff_rank / float(Z_te.shape[1]), 4),
        "top1_var_frac": round(float(p[0]), 4),
        "top10_var_frac": round(float(p[: min(10, len(p))].sum()), 4),
        "abs_r_pc1_smiles_len": round(r_len, 4),
        "abs_r_pc1_heavy_atoms": round(r_ha, 4),
        "spearman_euc": round(float(spearmanr(d_euc, d_tan).statistic), 4),
        "spearman_cos": round(float(spearmanr(d_cos, d_tan).statistic), 4),
    }


def eval_smis_medchem(pred_smis, gt_smis, mfg, pcat, bcat):
    r = eval_smis(pred_smis, gt_smis, mfg)
    n_valid = 0; n_clean = 0
    for s in pred_smis:
        if not s: continue
        m = Chem.MolFromSmiles(s)
        if m is not None:
            n_valid += 1
            if not pcat.HasMatch(m) and not bcat.HasMatch(m):
                n_clean += 1
    r["pains_brenk_free_of_valid_pct"] = round(100.0 * n_clean / max(1, n_valid), 1)
    return r


def decode_selfies_vae_batch(vae, vocab, Z: torch.Tensor):
    seqs = vae.decode_greedy(Z.float(), bos_id=1, eos_id=2, max_len=vae.max_len, temperature=0.0)
    out = []
    for row in seqs.tolist():
        toks = []
        for tid in row:
            if tid == 2: break
            if tid > 2: toks.append(vocab[tid])
        try:
            smi = sf.decoder("".join(toks))
            m = Chem.MolFromSmiles(smi)
            out.append(Chem.MolToSmiles(m, canonical=True, isomericSmiles=False) if m is not None else "")
        except Exception:
            out.append("")
    return out


def run_decoder(name, Y_all, ok_dec, decode_fn, U_px, px_ok, tr_base, te_base, all_smis, mfg, pcat, bcat):
    tt0 = time.time()
    ok = px_ok & ok_dec
    tr = np.array([i for i in tr_base if ok[i]])
    te = np.array([i for i in te_base if ok[i]])
    te_smis = [all_smis[int(i)] for i in te]
    Z_te = Y_all[te].float()

    # Gate 1 geometry on all 512 unseen test molecules
    g1 = gate1_geometry(Z_te, te_smis, mfg)

    # Actual BRD4 Protenix Base NW+RBF stitch -> measure sigma_stitch!
    M = maps.fit_ridge(U_px[tr], Y_all[tr].float())
    Yh = 0.5 * M(U_px[te]).float() + 0.5 * fit_rbf_pred(U_px[tr], Y_all[tr].float(), U_px[te]).float()
    st_m = eval_pred(Yh, Z_te)
    z_te_c = Z_te - Z_te.mean(0, keepdim=True)
    sigma_stitch = float(torch.linalg.norm(Yh - Z_te) / (torch.linalg.norm(z_te_c) + 1e-8))
    st_m["sigma_stitch_rel"] = round(sigma_stitch, 4)

    # Decode first 128 unseen test molecules under actual stitch + exact noise sweep!
    n_sub = min(128, len(te))
    sub_smis = te_smis[:n_sub]
    Z_sub = Z_te[:n_sub]
    z_std = float(Z_sub.std().item())

    # Stitched decode (raw + norm-restored)
    tn = float(Y_all[tr].float().norm(dim=1).mean().item())
    Yh_nf = Yh[:n_sub] * (tn / (Yh[:n_sub].norm(dim=1, keepdim=True) + 1e-8))
    dec_st_raw = eval_smis_medchem(decode_fn(Yh[:n_sub]), sub_smis, mfg, pcat, bcat)
    dec_st_nf = eval_smis_medchem(decode_fn(Yh_nf), sub_smis, mfg, pcat, bcat)

    noise_curve = {}
    for sig in SIGMAS:
        torch.manual_seed(17)
        Zp = Z_sub if sig == 0.0 else (Z_sub + sig * z_std * torch.randn_like(Z_sub))
        noise_curve[f"{sig:.2f}"] = eval_smis_medchem(decode_fn(Zp), sub_smis, mfg, pcat, bcat)

    print(
        f"[{name:18s}] D={g1['dim']:3d} EffRank={g1['eff_rank']:6.1f}({g1['eff_rank_frac']*100:4.1f}%) "
        f"Top1Var={g1['top1_var_frac']*100:4.1f}% |r(PC1,len)|={g1['abs_r_pc1_smiles_len']:.3f} "
        f"RhoCos={g1['spearman_cos']:.3f} | Stitch: R@1={st_m['r1']:5.1f}% FVE={st_m['fve']:+.3f} "
        f"sigma_st={sigma_stitch:.3f} | Valid(s=0.00/0.05/0.20/0.50)="
        f"{noise_curve['0.00']['valid_pct']:4.0f}/{noise_curve['0.05']['valid_pct']:4.0f}/"
        f"{noise_curve['0.20']['valid_pct']:4.0f}/{noise_curve['0.50']['valid_pct']:4.0f}% | "
        f"StitchedNF: Valid={dec_st_nf['valid_pct']:5.1f}% DecTan={dec_st_nf['dec_tan_mean']:.3f} ({time.time()-tt0:.0f}s)",
        flush=True,
    )
    return {
        "gate1_geometry": g1,
        "brd4_stitch_alignment": st_m,
        "brd4_stitched_decode_raw": dec_st_raw,
        "brd4_stitched_decode_normfix": dec_st_nf,
        "gate2_noise_curve_128": noise_curve,
    }


def main():
    t0 = time.time()
    torch.set_num_threads(8)
    pcat, bcat = build_cats()
    mfg = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)

    mols = json.loads((ROOT / "data/pilot1_molecules.json").read_text())
    all_smis = [Chem.MolToSmiles(Chem.MolFromSmiles(x["smiles"]), canonical=True, isomericSmiles=False) for x in mols]
    n_mols = len(all_smis)

    # Load BRD4 Protenix Base NW features once
    px_main = np.load(ROOT / "data/protenix_base_brd4_main.npz")
    px_n2 = np.load(ROOT / "data/protenix_base_brd4_noise2.npz")
    px_ok = px_main["ok"][:n_mols].copy()
    tr_base = np.array([i for i in range(1536) if px_ok[i]])
    te_base = np.array([i for i in range(1536, n_mols) if px_ok[i]])
    X_px, X_px1, X_px2, _ = build_views(px_main, px_n2, n_mols, tr_base, px_ok)
    st_px = stats_from_noise_cov(X_px[tr_base], X_px1, X_px2, eta=0.85)
    W_px, _ = st_px.whitener(0.10)
    U_px = F.normalize(((X_px.to(maps.DT) - st_px.mu) @ W_px).float(), dim=1)

    out = {"sigmas": SIGMAS, "decoders": {}}

    # 1. VAE-v3-Broad (fast!)
    ckpt = torch.load(ROOT / "models/selfies_vae_chem_v3_broad_z192.pt", map_location="cpu", weights_only=True)
    vocab, max_len = ckpt["vocab"], ckpt["max_len"]
    tok2id = {t: i for i, t in enumerate(vocab)}
    vae = SelfiesVAE(len(vocab), ckpt["emb_dim"], ckpt["hid_dim"], ckpt["z_dim"], max_len).eval()
    vae.load_state_dict(ckpt["state_dict"])
    xt = safe_encode_selfies([m["selfies"] for m in mols], tok2id, max_len)
    with torch.no_grad():
        Y_v3 = vae.encode(xt.long())[0].float()
    out["decoders"]["vae_v3_broad"] = run_decoder(
        "VAE-v3-Broad", Y_v3, np.ones(n_mols, dtype=bool),
        lambda Z: decode_selfies_vae_batch(vae, vocab, Z),
        U_px, px_ok, tr_base, te_base, all_smis, mfg, pcat, bcat,
    )
    del vae

    # 2. Nikolaj Graph60 (fast!)
    g60 = torch.jit.load(str(ROOT / "models/graph60-near-252000.pt"), map_location="cpu").eval()
    As, Cs, Bs = [], [], []
    for m in mols:
        t = smiles_to_graph60_tensors(m["smiles"])
        As.append(t[0]); Cs.append(t[1]); Bs.append(t[2])
    with torch.no_grad():
        Y_g60 = torch.cat([g60.encode(torch.stack(As[i:i+256]), torch.stack(Cs[i:i+256]), torch.stack(Bs[i:i+256]))[0].float() for i in range(0, n_mols, 256)], dim=0)
    out["decoders"]["nikolaj_graph60"] = run_decoder(
        "Nikolaj_Graph60", Y_g60, np.ones(n_mols, dtype=bool),
        lambda Z: decode_batch_graph60(g60, Z)[0],
        U_px, px_ok, tr_base, te_base, all_smis, mfg, pcat, bcat,
    )
    del g60

    # 3. IBM SELFIES-TED 2M
    sted = PureSelfiesTed2M(proj_act="rrelu", use_pos_offset=2)
    Y_sted = sted.encode(all_smis, batch_size=64).float()
    out["decoders"]["ibm_selfies_ted2m"] = run_decoder(
        "IBM_SELFIES_TED2M", Y_sted, np.ones(n_mols, dtype=bool),
        lambda Z: sted.decode(Z, batch_size=64),
        U_px, px_ok, tr_base, te_base, all_smis, mfg, pcat, bcat,
    )
    del sted

    # 4. IBM SMI-TED Light 289M
    smit = PureSmiTedLight()
    Y_smit = smit.encode(all_smis, batch_size=64).float()
    out["decoders"]["ibm_smi_ted_289m"] = run_decoder(
        "IBM_SMITED_289M", Y_smit, np.ones(n_mols, dtype=bool),
        lambda Z: smit.decode(Z, batch_size=64),
        U_px, px_ok, tr_base, te_base, all_smis, mfg, pcat, bcat,
    )
    del smit

    # 5. Published COATI 142M
    enc, tok = load_e3gnn_smiles_clip_e2e(str(ROOT / "external/coati/grande_closed.pkl"), device="cpu")
    enc.eval()
    Y_coati, ok_coati = encode_coati_safe(enc, tok, all_smis)
    out["decoders"]["coati_142m"] = run_decoder(
        "COATI_142M", Y_coati, ok_coati,
        lambda Z: decode_coati_batch(enc, tok, Z, device="cpu", batch_size=32, inv_temp=10.0, k=1, noise_scale=0.0),
        U_px, px_ok, tr_base, te_base, all_smis, mfg, pcat, bcat,
    )

    out["total_elapsed_s"] = round(time.time() - t0, 1)
    p_out = ROOT / "results/exp_two_gate_phase_diagram.json"
    p_out.write_text(json.dumps(out, indent=2))
    print(f"SAVED {p_out} in {out['total_elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()

"""Auto-chained verification of ChemMetricSelfiesVAE-v3-Broad against Diagnostic 1 (16 graph-search hits + 4 refs)
and Diagnostic 2 (512 unseen BRD4 scaffolds with Noise-Whitened BlockRidge + RBF Kernel Ridge + LC16)."""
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
from rdkit.Chem import QED, rdFingerprintGenerator

from ks import maps
from diag1_vae_decoder_ceiling import safe_encode_selfies
from diag2_mapping_fve_norm_ablation import eval_full, fit_kernel_ridge_rbf
from dock_pilot1_vina import dock_one
from pilot1_stitch_eval import stats_from_noise_cov
from pilot12_boltz2_multimodel_cpu import build_views
from pilot4_boltz2_guided_embed_opt import decode_lc
from train_selfies_vae import SelfiesVAE, tokens_to_smiles

RDLogger.DisableLog("rdApp.*")
ROOT = Path("/work3/s224177/stitching_mol_20261219")


def main():
    t0 = time.time()
    torch.set_num_threads(8)
    ckpt = torch.load(ROOT / "models/selfies_vae_chem_v3_broad_z192.pt", map_location="cpu", weights_only=True)
    vocab = ckpt["vocab"]
    max_len = ckpt["max_len"]
    tok2id = {t: i for i, t in enumerate(vocab)}
    vae = SelfiesVAE(len(vocab), ckpt["emb_dim"], ckpt["hid_dim"], ckpt["z_dim"], max_len).eval()
    vae.load_state_dict(ckpt["state_dict"])

    mfg = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)

    # 1. Re-run Diagnostic 1 on all 16 graph-search hits + 4 crystal refs!
    d1_old = json.loads((ROOT / "results/diag1_vae_decoder_ceiling.json").read_text())
    items = d1_old["items"]
    dock_jobs, dock_keys = [], {}

    def reg(s, tgt):
        if not s or tgt not in ("brd4", "2p15", "3zme", "2iok"):
            return
        if (tgt, s) not in dock_keys:
            dock_keys[(tgt, s)] = len(dock_jobs)
            dock_jobs.append((len(dock_jobs), s, tgt, "none"))

    v3_rows = []
    for item in items:
        can = item["can_smi"]
        mol = Chem.MolFromSmiles(can)
        fp = mfg.GetFingerprint(mol)
        sfs = sf.encoder(can)
        xt = safe_encode_selfies([sfs], tok2id, max_len)
        with torch.no_grad():
            zm, _ = vae.encode(xt.long())
            sg = tokens_to_smiles(vae.decode_greedy(zm, max_len=max_len + 2)[0].tolist(), vocab)
        mg = Chem.MolFromSmiles(sg) if sg else None
        cg = Chem.MolToSmiles(mg, canonical=True) if mg else None
        tg = float(DataStructs.TanimotoSimilarity(fp, mfg.GetFingerprint(mg))) if mg else 0.0

        s_lc = decode_lc(vae, vocab, tok2id, max_len, zm, k_samples=32, temp=0.60)[0]
        mlc = Chem.MolFromSmiles(s_lc) if s_lc else None
        clc = Chem.MolToSmiles(mlc, canonical=True) if mlc else None
        tlc = float(DataStructs.TanimotoSimilarity(fp, mfg.GetFingerprint(mlc))) if mlc else 0.0

        reg(cg, item["target"])
        reg(clc, item["target"])
        v3_rows.append({
            "source": item["source"], "target": item["target"], "label": item["label"],
            "orig_vina": item.get("redocked_vina"),
            "v2_g_tan": item["roundtrips"]["chem_v2_z160"]["greedy_tan"],
            "v2_lc_tan": item["roundtrips"]["chem_v2_z160"]["latcons32_tan"],
            "v2_lc_vina": item["roundtrips"]["chem_v2_z160"].get("latcons32_vina"),
            "v3_g_smi": cg, "v3_g_tan": round(tg, 3),
            "v3_lc_smi": clc, "v3_lc_tan": round(tlc, 3),
        })

    with concurrent.futures.ProcessPoolExecutor(max_workers=8) as ex:
        vres = list(ex.map(dock_one, dock_jobs, chunksize=2))
    vmap = {(dock_jobs[i][2], dock_jobs[i][1]): (vres[i]["vina"] if vres[i]["ok"] else None) for i in range(len(dock_jobs))}

    print("=== DIAGNOSTIC 1 RECHECK: ChemMetricSelfiesVAE-v3-Broad vs v2 ===", flush=True)
    for r in v3_rows:
        r["v3_g_vina"] = vmap.get((r["target"], r["v3_g_smi"]))
        r["v3_lc_vina"] = vmap.get((r["target"], r["v3_lc_smi"]))
    for grp in ["stage3c_v32", "stage3b_twotier", "crystal_ref"]:
        sub = [r for r in v3_rows if r["source"] == grp]
        v0 = [r["orig_vina"] for r in sub if r["orig_vina"] is not None]
        v2v = [r["v2_lc_vina"] for r in sub if r["v2_lc_vina"] is not None]
        v3g = [r["v3_g_vina"] for r in sub if r["v3_g_vina"] is not None]
        v3lc = [r["v3_lc_vina"] for r in sub if r["v3_lc_vina"] is not None]
        print(
            f"  [{grp:15s}] RT Tan: v2_G={np.mean([r['v2_g_tan'] for r in sub]):.3f} -> v3_G={np.mean([r['v3_g_tan'] for r in sub]):.3f} "
            f"| v2_LC32={np.mean([r['v2_lc_tan'] for r in sub]):.3f} -> v3_LC32={np.mean([r['v3_lc_tan'] for r in sub]):.3f} "
            f"| Vina: Orig={np.mean(v0):.2f} | v2_LC32={np.mean(v2v):.2f} | v3_G={np.mean(v3g):.2f} | v3_LC32={np.mean(v3lc):.2f}",
            flush=True,
        )

    # 2. Pilot 1 Multi-Model BlockRidge + RBF Kernel Ridge alignment into VAE-v3-Broad on BRD4 (512 unseen)!
    mols = json.loads((ROOT / "data/pilot1_molecules.json").read_text())
    px_main = np.load(ROOT / "data/protenix_base_brd4_main.npz")
    px_n2 = np.load(ROOT / "data/protenix_base_brd4_noise2.npz")
    bz_main = np.load(ROOT / "data/boltz2_brd4_main.npz")
    bz_n2 = np.load(ROOT / "data/boltz2_brd4_noise2.npz")
    n_mols = len(mols)
    ok_both = px_main["ok"][:n_mols] & bz_main["ok"][:n_mols]
    tr_idx = np.array([i for i in range(1536) if ok_both[i]])
    te_idx = np.array([i for i in range(1536, n_mols) if ok_both[i]])

    xt_all = safe_encode_selfies([m["selfies"] for m in mols], tok2id, max_len)
    zs = []
    with torch.no_grad():
        for i in range(0, len(xt_all), 512):
            zs.append(vae.encode(xt_all[i : i + 512].long())[0])
    Y_vae = torch.cat(zs, dim=0)
    Ytr, Yte = Y_vae[tr_idx], Y_vae[te_idx]
    st_vae = maps.Stats(Ytr)
    test_fps = [mfg.GetFingerprint(Chem.MolFromSmiles(mols[i]["smiles"])) for i in te_idx]

    X_px, X_px1, X_px2, _ = build_views(px_main, px_n2, n_mols, tr_idx, ok_both)
    X_bz, X_bz1, X_bz2, _ = build_views(bz_main, bz_n2, n_mols, tr_idx, ok_both)
    st_px_nw = stats_from_noise_cov(X_px[tr_idx], X_px1, X_px2, eta=0.85)
    st_bz_nw = stats_from_noise_cov(X_bz[tr_idx], X_bz1, X_bz2, eta=1.00)
    W_px, _ = st_px_nw.whitener(0.10)
    W_bz, _ = st_bz_nw.whitener(0.10)
    Z_px = ((X_px.to(maps.DT) - st_px_nw.mu) @ W_px).float()
    Z_bz = ((X_bz.to(maps.DT) - st_bz_nw.mu) @ W_bz).float()

    X_px_s = X_px / X_px[tr_idx].std().clamp(min=1e-6)
    X_bz_s = X_bz / X_bz[tr_idx].std().clamp(min=1e-6)

    print("\n=== PILOT 1 ALIGNMENT INTO ChemMetricSelfiesVAE-v3-Broad (BRD4, 512 unseen scaffolds) ===", flush=True)
    p1_v3 = {}
    M_br = maps.BlockRidge([X_px_s[tr_idx], X_bz_s[tr_idx]], Ytr, rescale=False)
    p1_v3["blockridge_raw"] = eval_full("v3_blockridge_raw", M_br([X_px_s[te_idx], X_bz_s[te_idx]]).float(), Yte, st_vae.mu, vae, vocab, test_fps, mfg)
    Z_cat_tr = torch.cat([F.normalize(Z_px[tr_idx], dim=1), F.normalize(Z_bz[tr_idx], dim=1)], dim=1)
    Z_cat_te = torch.cat([F.normalize(Z_px[te_idx], dim=1), F.normalize(Z_bz[te_idx], dim=1)], dim=1)
    pred_rbf, cfg = fit_kernel_ridge_rbf(Z_cat_tr, Ytr, Z_cat_te)
    p1_v3["kernel_rbf_nw_mm"] = eval_full(f"v3_kernel_rbf_nw_mm {cfg}", pred_rbf, Yte, st_vae.mu, vae, vocab, test_fps, mfg)

    out_p = ROOT / "results/diag12_vae_v3_broad_eval.json"
    out_p.write_text(json.dumps({"elapsed_s": round(time.time() - t0, 1), "diag1_v3": v3_rows, "pilot1_v3": p1_v3}, indent=2) + "\n")
    print(f"Saved {out_p} in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()

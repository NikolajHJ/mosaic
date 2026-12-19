"""Anchor-Count Scaling Curve (N in {64, 128, 256, 512, 1024, 1536}) on BRD4:
Protenix Base vs Boltz-2 Trunk vs Multi-Model BlockRidge(Protenix Base + Boltz-2) -> ChemMetricSelfiesVAE-v2.

Measures exactly how few parallel pocket anchors are needed to achieve high-accuracy zero-training stitching
on 512 completely unseen scaffolds, both with plain Ridge and with conformer noise whitening (eta=0.75/1.00).
"""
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

from ks import maps
from pilot1_stitch_eval import stats_from_noise_cov
from pilot12_boltz2_multimodel_cpu import build_views, eval_pred
from train_selfies_vae import SelfiesVAE, encode_dataset

ROOT = Path("/work3/s224177/stitching_mol_20261219")


def main():
    t0 = time.time()
    torch.set_num_threads(8)
    mols = json.loads((ROOT / "data/pilot1_molecules.json").read_text())
    px_main = np.load(ROOT / "data/protenix_base_brd4_main.npz")
    px_n2 = np.load(ROOT / "data/protenix_base_brd4_noise2.npz")
    bz_main = np.load(ROOT / "data/boltz2_brd4_main.npz")
    bz_n2 = np.load(ROOT / "data/boltz2_brd4_noise2.npz")

    n_mols = len(mols)
    ok_both = px_main["ok"][:n_mols] & bz_main["ok"][:n_mols]
    full_tr = np.array([i for i in range(1536) if ok_both[i]])
    te_idx = np.array([i for i in range(1536, n_mols) if ok_both[i]])

    ckpt = torch.load(ROOT / "models/selfies_vae_chem_v2_z160.pt", map_location="cpu", weights_only=True)
    vocab = ckpt["vocab"]
    tok2id = {t: i for i, t in enumerate(vocab)}
    vae = SelfiesVAE(len(vocab), ckpt["emb_dim"], ckpt["hid_dim"], ckpt["z_dim"], ckpt["max_len"]).eval()
    vae.load_state_dict(ckpt["state_dict"])

    xt = encode_dataset([(m["smiles"], m["selfies"], m["heavy_atoms"], m["qed"]) for m in mols], tok2id, ckpt["max_len"])
    zs = []
    with torch.no_grad():
        for i in range(0, len(xt), 512):
            zs.append(vae.encode(xt[i : i + 512].long())[0])
    Y_vae = torch.cat(zs, dim=0)

    X_px, X_px1, X_px2, _ = build_views(px_main, px_n2, n_mols, full_tr, ok_both)
    X_bz, X_bz1, X_bz2, _ = build_views(bz_main, bz_n2, n_mols, full_tr, ok_both)
    std_px = X_px[full_tr].std().clamp(min=1e-6)
    std_bz = X_bz[full_tr].std().clamp(min=1e-6)
    X_px_s, X_bz_s = X_px / std_px, X_bz / std_bz

    rng = np.random.default_rng(2026)
    perm = rng.permutation(len(full_tr))

    rows = []
    print("=== ANCHOR-COUNT SCALING CURVE ON BRD4 (512 unseen scaffolds) ===", flush=True)
    for n_anc in [64, 128, 256, 512, 1024, 1536]:
        sub = full_tr[perm[:n_anc]]
        st_vae = maps.Stats(Y_vae[sub])

        # 1. Protenix Base plain (eta=0) & noise-whitened (eta=0.75 using min(n_anc, 256) noise pairs)
        n_nw_use = min(n_anc, len(X_px1), 256)
        st_px0 = maps.Stats(X_px[sub])
        st_px75 = stats_from_noise_cov(X_px[sub], X_px1[:n_nw_use], X_px2[:n_nw_use], eta=0.75)
        r_px0 = eval_pred(maps.fit_wridge(X_px[sub], Y_vae[sub], st_px0, st_vae, gamma=0.10)(X_px[te_idx]), Y_vae[te_idx], st_vae.mu)
        r_px75 = eval_pred(maps.fit_wridge(X_px[sub], Y_vae[sub], st_px75, st_vae, gamma=0.10)(X_px[te_idx]), Y_vae[te_idx], st_vae.mu)

        # 2. Boltz-2 Trunk noise-whitened (eta=1.00)
        n_nwb = min(n_anc, len(X_bz1), 256)
        st_bz1 = stats_from_noise_cov(X_bz[sub], X_bz1[:n_nwb], X_bz2[:n_nwb], eta=1.00)
        r_bz1 = eval_pred(maps.fit_wridge(X_bz[sub], Y_vae[sub], st_bz1, st_vae, gamma=0.10)(X_bz[te_idx]), Y_vae[te_idx], st_vae.mu)

        # 3. Multi-Model BlockRidge(Protenix Base + Boltz-2, rescale=False)
        M_br = maps.BlockRidge([X_px_s[sub], X_bz_s[sub]], Y_vae[sub], rescale=False)
        r_br = eval_pred(M_br([X_px_s[te_idx], X_bz_s[te_idx]]).float(), Y_vae[te_idx], st_vae.mu)

        rec = {"n_anchors": n_anc, "px_plain": r_px0, "px_nw75": r_px75, "boltz2_nw100": r_bz1, "blockridge_px_bz": r_br}
        rows.append(rec)
        print(
            f"  N={n_anc:4d} | Px plain R@1={r_px0['r1']:5.2f}% FVE={r_px0['fve']:+.3f} "
            f"| Px nw75 R@1={r_px75['r1']:5.2f}% FVE={r_px75['fve']:+.3f} "
            f"| Bz2 nw100 R@1={r_bz1['r1']:5.2f}% FVE={r_bz1['fve']:+.3f} "
            f"| BlockRidge R@1={r_br['r1']:5.2f}% FVE={r_br['fve']:+.3f}",
            flush=True,
        )

    out_p = ROOT / "results/ablation_anchor_scaling_brd4.json"
    out_p.write_text(json.dumps({"elapsed_s": round(time.time() - t0, 1), "rows": rows}, indent=2) + "\n")
    print(f"Saved {out_p} in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()

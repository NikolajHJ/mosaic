"""Pilot 1 Decoder Comparison: DTU CausalVAE (gru-42071) vs Holistic SELFIES VAEs on BRD4 (Protenix Base).

Directly answers WHY holistic chemically aligned VAEs (ChemMetricSelfiesVAE-v2) unlock 96.3% R@1 stitching
while per-step action-spike VAEs (CausalVAE gru-42071) exhibit weak linear alignment to structure models!
Tests BOTH:
  1. CausalVAE sparse action posterior mean `mu` (STEPS x VOCAB flattened -> PCA-160)
  2. CausalVAE GRU live-step pooled hidden state `h_live` (mean + final, 384-d -> PCA-160)
using the exact same 1,536 BRD4 anchors / 512 unseen scaffolds and combined conformer noise whitening (eta=0.75).
"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, "/work3/s224177/stitching_mol_20261219")
sys.path.insert(0, "/work3/s224177/stitching_mol_20261219/scripts")
sys.path.insert(0, "/work3/s224177/stitching_mol_20261219/causalvae_ref")

import numpy as np
import torch
import torch.nn.functional as F

from ks import maps
from pilot1_stitch_eval import pca_project, stats_from_noise_cov
from free_data import END, STEPS, VOCAB, encode as encode_smiles
from free_vae import CausalVAE, labels

ROOT = Path("/work3/s224177/stitching_mol_20261219")


def eval_latent_space(name, X_tr, X_te, Y_tr, Y_te, st_s):
    st_t = maps.Stats(Y_tr)
    if st_s is None:
        st_s = maps.Stats(X_tr)
    M = maps.fit_wridge(X_tr, Y_tr, st_s, st_t, gamma=0.10, alpha=None)
    Yh = M(X_te).float()
    Yt = Y_te.float()
    # Cosine (centered on target mean, matching eval_latent_map)
    mu_t = st_t.mu.float()
    cos = float(F.cosine_similarity(Yh - mu_t, Yt - mu_t, dim=1).mean().item())
    # FVE
    ss_res = ((Yt - Yh) ** 2).sum().item()
    ss_tot = ((Yt - mu_t) ** 2).sum().item()
    fve = 1.0 - ss_res / max(ss_tot, 1e-12)
    # Retrieval R@1, R@10
    Yh_n = F.normalize(Yh - mu_t, dim=1)
    Yt_n = F.normalize(Yt - mu_t, dim=1)
    sim = Yh_n @ Yt_n.T
    ranks = (sim > sim.diag().unsqueeze(1)).sum(dim=1)
    r1 = float((ranks == 0).float().mean().item()) * 100.0
    r10 = float((ranks < 10).float().mean().item()) * 100.0
    return {"name": name, "n_te": int(len(Y_te)), "cos": cos, "fve": fve, "r1": r1, "r10": r10}


def main():
    t0 = time.time()
    mols = json.loads((ROOT / "data/pilot1_molecules.json").read_text())
    px_main = np.load(ROOT / "data/protenix_base_brd4_main.npz")
    px_n2 = np.load(ROOT / "data/protenix_base_brd4_noise2.npz")
    n_mols = len(mols)
    ok_px = px_main["ok"][:n_mols]

    ckpt_cv = torch.load(ROOT / "causalvae_ref/gru_42071_weights.pt", map_location="cpu", weights_only=True)
    model = CausalVAE(width=ckpt_cv["width"], layers=2).eval()
    model.load_state_dict(ckpt_cv["state_dict"])

    actions_list = []
    valid_cv = np.zeros(n_mols, dtype=bool)
    for i, m in enumerate(mols):
        try:
            act = encode_smiles(m["smiles"])
            pad_act = np.zeros((STEPS, 4), dtype=np.int64)
            pad_act[: len(act)] = act
            actions_list.append(pad_act)
            valid_cv[i] = True
        except Exception:
            actions_list.append(None)

    ok_both = ok_px & valid_cv
    tr_idx = np.array([i for i in range(1536) if ok_both[i]])
    te_idx = np.array([i for i in range(1536, n_mols) if ok_both[i]])
    print(f"CausalVAE encodable: {int(valid_cv.sum())}/{n_mols} | train={len(tr_idx)} test={len(te_idx)}", flush=True)

    # Extract CausalVAE representations
    mu_flat_all = np.zeros((n_mols, STEPS * VOCAB), dtype=np.float32)
    h_mean_all = np.zeros((n_mols, model.width), dtype=np.float32)
    h_last_all = np.zeros((n_mols, model.width), dtype=np.float32)

    valid_indices = [i for i in range(n_mols) if valid_cv[i]]
    with torch.no_grad():
        for s in range(0, len(valid_indices), 256):
            batch_idx = valid_indices[s : s + 256]
            acts = torch.tensor(np.stack([actions_list[i] for i in batch_idx], axis=0), dtype=torch.long)
            mu, _ = model.encode(acts)
            x = labels(acts)
            concat = torch.cat(x, -1)
            prev = F.pad(concat[:, :-1], (0, 0, 1, 0))
            h, _ = model.net(model.embed(prev))  # [B, 72, 192]
            live = acts[..., 0].ne(END)
            lengths = live.sum(dim=1).clamp(min=1)
            h_m = (h * live.unsqueeze(-1).float()).sum(dim=1) / lengths.unsqueeze(-1).float()
            h_l = h[torch.arange(len(batch_idx)), (lengths - 1).long()]

            mu_flat_all[batch_idx] = mu.reshape(len(batch_idx), -1).numpy()
            h_mean_all[batch_idx] = h_m.numpy()
            h_last_all[batch_idx] = h_l.numpy()

    # Build Protenix Base multi-view X + combined conformer noise whitening (eta=0.75)
    def lv(key, arr=px_main, sl=slice(0, n_mols)):
        return torch.from_numpy(arr[key][sl].astype(np.float32))

    s_lig = torch.cat([lv("s_lig_mean"), lv("s_lig_max"), lv("s_lig_std"), lv("s_lig_cw")], dim=1)
    s_p, mu_sp, V_sp = pca_project(lv("s_pocket_flat")[tr_idx], lv("s_pocket_flat"), k=256)
    s_p, mu_sp, V_sp = s_p.float(), mu_sp.float(), V_sp.float()
    z_pl_r = torch.cat([lv("z_pocket_lig_mean"), lv("z_pocket_lig_max")], dim=1)
    z_pl, mu_zpl, V_zpl = pca_project(z_pl_r[tr_idx], z_pl_r, k=256)
    z_pl, mu_zpl, V_zpl = z_pl.float(), mu_zpl.float(), V_zpl.float()
    z_ll = torch.cat([lv("z_lig_self_mean"), lv("z_lig_self_max")], dim=1)
    X_all = torch.cat([s_lig, s_p, z_pl, z_ll], dim=1)

    n_noise = len(px_n2["ok"])
    nw_idx = np.where(ok_both[:n_noise] & px_n2["ok"])[0]
    s_lig_n2 = torch.cat([lv("s_lig_mean", px_n2, slice(0, n_noise)), lv("s_lig_max", px_n2, slice(0, n_noise)),
                          lv("s_lig_std", px_n2, slice(0, n_noise)), lv("s_lig_cw", px_n2, slice(0, n_noise))], dim=1)
    s_p_n2 = (lv("s_pocket_flat", px_n2, slice(0, n_noise)) - mu_sp) @ V_sp
    z_pl_n2 = (torch.cat([lv("z_pocket_lig_mean", px_n2, slice(0, n_noise)), lv("z_pocket_lig_max", px_n2, slice(0, n_noise))], dim=1) - mu_zpl) @ V_zpl
    z_ll_n2 = torch.cat([lv("z_lig_self_mean", px_n2, slice(0, n_noise)), lv("z_lig_self_max", px_n2, slice(0, n_noise))], dim=1)
    X_n2 = torch.cat([s_lig_n2, s_p_n2, z_pl_n2, z_ll_n2], dim=1)

    X_tr, X_te = X_all[tr_idx], X_all[te_idx]
    Sx_comb = stats_from_noise_cov(X_tr, X_all[nw_idx], X_n2[nw_idx], eta=0.75)

    results = []
    # 1. CausalVAE sparse action posterior mu (PCA-160 fitted on train)
    Y_mu_t = torch.from_numpy(mu_flat_all)
    Y_mu_pca, _, _ = pca_project(Y_mu_t[tr_idx], Y_mu_t, k=160)
    Y_mu_pca = Y_mu_pca.float()
    results.append(eval_latent_space("CausalVAE_gru42071_mu_pca160", X_tr, X_te, Y_mu_pca[tr_idx], Y_mu_pca[te_idx], Sx_comb))

    # 2. CausalVAE GRU hidden state mean (64-d)
    Y_hm = torch.from_numpy(h_mean_all)
    results.append(eval_latent_space("CausalVAE_gru42071_h_mean", X_tr, X_te, Y_hm[tr_idx], Y_hm[te_idx], Sx_comb))

    # 3. CausalVAE GRU hidden state mean+last (128-d)
    Y_hml = torch.from_numpy(np.concatenate([h_mean_all, h_last_all], axis=1))
    results.append(eval_latent_space("CausalVAE_gru42071_h_mean_last", X_tr, X_te, Y_hml[tr_idx], Y_hml[te_idx], Sx_comb))

    # 4. Also check LOO Ridge without noise whitening for CausalVAE
    for nm, Ym in [("CausalVAE_mu_pca160_plain", Y_mu_pca), ("CausalVAE_h_mean_plain", Y_hm)]:
        results.append(eval_latent_space(nm, X_tr, X_te, Ym[tr_idx], Ym[te_idx], None))

    print("\n=== DECODER ALIGNMENT COMPARISON (Protenix Base -> CausalVAE on BRD4, 512 unseen scaffolds) ===")
    for r in results:
        print(f"  {r['name']:36s} | n={r['n_te']} | R@1={r['r1']:5.1f}% | R@10={r['r10']:5.1f}% | cos={r['cos']:.4f} | FVE={r['fve']:+.4f}")

    out_p = ROOT / "results/pilot1_causalvae_compare_brd4.json"
    out_p.write_text(json.dumps({"elapsed_s": round(time.time() - t0, 1), "results": results}, indent=2) + "\n")
    print(f"Saved to {out_p}", flush=True)


if __name__ == "__main__":
    main()

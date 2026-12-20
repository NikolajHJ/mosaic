"""Mechanistic Follow-Up to 8-Protein Part 3 Discovery (Strictly Zero-Boltz-2 Mode):
Tests whether fixing the TWO diagnosed bottlenecks of NW-BlockRidge+RBF in zero-Boltz-2 mode:
  1. Ridge MSE norm shrinkage (MW 302 vs 350, driving corr(MW, AffV) = -0.661) -> fixed via latent norm restoration (||z_hat|| -> E[||z||])
  2. GP-UCB mode collapse & small-atom contact bias in crisp NW space -> fixed via stronger pairwise trajectory repulsion + Vina-balanced drug-sized objective + anti-collapse multi-start seeds
  3. Upgrading decoder from VAE-v3-Broad -> VAE-v4-MS256 (ridge-shrinkage-denoised, z=256)

Runs across ALL 6 standard-folding DBMol targets (BRD4, 2P15, 3ZME, 3A2I, 2IOK, 4ZZN) in single-model Protenix Base mode
with ZERO Boltz-2 labels (100% blind Vina+QED+SA top-5 selection, 0% anchor memorization).
Exports pub_panel_nwfix_6targets.json (6 targets x 3 arms x 5 mols = 90 mols) for held-out Boltz-2 + 3D check on RTX 4080!
"""
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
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

from diag1_vae_decoder_ceiling import safe_encode_selfies
from dock_pilot1_vina import dock_one
from ks import maps
from pilot1_multitarget_v3_eval import fit_rbf_pred
from pilot1_stitch_eval import stats_from_noise_cov
from pilot12_boltz2_multimodel_cpu import build_views
from pilot4_boltz2_guided_embed_opt import DifferentiableRBFGP
from train_selfies_vae import SelfiesVAE, tokens_to_smiles

RDLogger.DisableLog("rdApp.*")
ROOT = Path("/work3/s224177/stitching_mol_20261219")


def _dock_worker(t_s):
    target, smi = t_s
    try:
        res = dock_one((0, smi, target))
        return smi, res.get("vina")
    except Exception:
        return smi, None


def load_vae(ckpt_name: str, mols):
    ckpt = torch.load(ROOT / "models" / ckpt_name, map_location="cpu", weights_only=True)
    vocab, max_len = ckpt["vocab"], ckpt["max_len"]
    tok2id = {t: i for i, t in enumerate(vocab)}
    vae = SelfiesVAE(len(vocab), ckpt["emb_dim"], ckpt["hid_dim"], ckpt["z_dim"], max_len).eval()
    vae.load_state_dict(ckpt["state_dict"])
    xt = safe_encode_selfies([m["selfies"] for m in mols], tok2id, max_len)
    zs = []
    with torch.no_grad():
        for i in range(0, len(xt), 512):
            zs.append(vae.encode(xt[i : i + 512].long())[0])
    return vae, vocab, tok2id, max_len, torch.cat(zs, dim=0).float()


def optimize_anticollapse_gp(Z_tr: torch.Tensor, gp: DifferentiableRBFGP, y_obj: torch.Tensor,
                             n_pts: int = 32, n_steps: int = 75, lr: float = 0.035, beta: float = 0.5) -> torch.Tensor:
    """Anti-collapse GP-UCB: diverse farthest-point seed selection + strong cosine repulsion (sim < 0.72) + trust region."""
    # Pick 32 diverse high-scoring seeds from top 256 anchors via greedy farthest-point sampling
    top_cand = torch.topk(y_obj, 256).indices.tolist()
    Z_n = F.normalize(Z_tr, dim=1)
    chosen = [top_cand[0]]
    for _ in range(n_pts - 1):
        c_mat = Z_n[chosen]
        sims = (Z_n[top_cand] @ c_mat.T).max(dim=1).values
        # Combine objective rank and novelty
        best_next = top_cand[int(torch.argmin(sims).item())]
        chosen.append(best_next)

    X = (Z_tr[chosen] + 0.05 * torch.randn(n_pts, Z_tr.shape[1])).clone().detach().float().requires_grad_(True)
    opt = torch.optim.Adam([X], lr=lr)
    eye = torch.eye(n_pts, dtype=torch.float32)
    for _ in range(n_steps):
        opt.zero_grad()
        xn = F.normalize(X, dim=1)
        mu, sd = gp.predict(xn)
        ucb = mu + beta * sd
        cos_tr = (xn @ Z_n.T).max(dim=1).values
        tr_pen = F.relu(0.32 - cos_tr).pow(2).sum() * 12.0
        sim_self = xn @ xn.T - eye
        repel = F.relu(sim_self - 0.72).pow(2).sum() * 8.0
        loss = -ucb.sum() + tr_pen + repel
        loss.backward()
        opt.step()
    return F.normalize(X.detach(), dim=1)


def decode_lc16(vae, vocab, tok2id, max_len, Z_targets: torch.Tensor, exclude_smis: set[str]):
    out = []
    for i in range(len(Z_targets)):
        zi = Z_targets[i : i + 1]
        with torch.no_grad():
            sg = tokens_to_smiles(vae.decode_greedy(zi, max_len=max_len + 2)[0].tolist(), vocab)
            ss = vae.decode_greedy(zi.repeat(15, 1), max_len=max_len + 2, temperature=0.70)
        raw = [sg] + [tokens_to_smiles(ss[j].tolist(), vocab) for j in range(15)]
        cands = []
        for s in raw:
            if not s:
                continue
            m = Chem.MolFromSmiles(s)
            if m is None or len(Chem.GetMolFrags(m)) != 1:
                continue
            ha = m.GetNumHeavyAtoms()
            if ha < 18 or ha > 38:
                continue
            can = Chem.MolToSmiles(m, canonical=True, isomericSmiles=False)
            if can in exclude_smis:
                continue
            cands.append(can)
        cands = list(dict.fromkeys(cands))
        if not cands:
            continue
        if len(cands) == 1:
            out.append(cands[0])
        else:
            sfs, vc = [], []
            for cs in cands:
                try:
                    sfs.append(sf.encoder(cs))
                    vc.append(cs)
                except Exception:
                    pass
            if vc:
                xt = safe_encode_selfies(sfs, tok2id, max_len)
                with torch.no_grad():
                    mu_c = vae.encode(xt.long())[0]
                d = torch.cdist(mu_c, zi).squeeze(1)
                out.append(vc[int(torch.argmin(d).item())])
            else:
                out.append(cands[0])
    return list(dict.fromkeys(out))


def main():
    t0 = time.time()
    torch.set_num_threads(8)
    mols = json.loads((ROOT / "data/pilot1_molecules.json").read_text())
    n_mols = len(mols)
    all_smis = [Chem.MolToSmiles(Chem.MolFromSmiles(m["smiles"]), canonical=True, isomericSmiles=False) for m in mols]
    mfg = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)

    vae_v3 = load_vae("selfies_vae_chem_v3_broad_z192.pt", mols)
    vae_v4 = load_vae("selfies_vae_chem_v4_ms256.pt", mols)
    print("Loaded VAE-v3-Broad and VAE-v4-MS256", flush=True)

    targets = ["brd4", "2p15", "3zme", "3a2i", "2iok", "4zzn"]
    panels_by_tgt = {}
    summary = {}

    for tgt in targets:
        px_main = np.load(ROOT / f"data/protenix_base_{tgt}_main.npz")
        px_n2 = np.load(ROOT / f"data/protenix_base_{tgt}_noise2.npz")
        vina_rows = {r["idx"]: r for r in json.loads((ROOT / f"data/pilot1_vina_{tgt}.json").read_text())}
        ok = px_main["ok"][:n_mols].copy()
        tr_idx = np.array([i for i in range(1536) if ok[i]])
        exclude_smis = set(all_smis[i] for i in tr_idx)

        X_px, X_px1, X_px2, _ = build_views(px_main, px_n2, n_mols, tr_idx, ok)
        st_px = stats_from_noise_cov(X_px[tr_idx], X_px1, X_px2, eta=0.85)
        W_px, _ = st_px.whitener(0.10)
        Z_px = F.normalize(((X_px.to(maps.DT) - st_px.mu) @ W_px).float(), dim=1)
        Z_tr = Z_px[tr_idx]

        # Strictly zero-Boltz-2 objective, rebalanced against small-atom contact exploitation!
        px_c = np.asarray(px_main["contact_prob"][:n_mols], dtype=np.float64)[tr_idx]
        v_tr = np.array([float(vina_rows[int(i)]["vina"]) if int(i) in vina_rows and vina_rows[int(i)].get("ok") else -6.0 for i in tr_idx])
        q_tr = np.array([float(mols[int(i)]["qed"]) for i in tr_idx])
        ha_tr = np.array([float(mols[int(i)]["heavy_atoms"]) for i in tr_idx])
        # Weight Vina higher + mild drug-size band (24-30 HA) so contact_prob cannot shrink ligands to 18-atom grease!
        def zs(a): return (a - a.mean()) / (a.std() + 1e-8)
        size_bonus = -np.abs(ha_tr - 27.0) / 6.0
        y_obj = torch.tensor(0.35 * zs(px_c) - 0.65 * zs(v_tr) + 0.25 * zs(q_tr) + 0.25 * zs(size_bonus), dtype=torch.float32)

        gp = DifferentiableRBFGP(Z_tr, y_obj)
        Z_opt = optimize_anticollapse_gp(Z_tr, gp, y_obj, n_pts=32, n_steps=75, lr=0.035, beta=0.5)

        arms_smis = {}
        # Arm 1: NW-BlockRidge+RBF (v3-Broad) + Anti-Collapse GP + Latent Norm Restoration
        v3, voc3, t2i3, ml3, Y3 = vae_v3
        M3 = maps.fit_ridge(Z_tr, Y3[tr_idx])
        Yh3 = 0.5 * M3(Z_opt).float() + 0.5 * fit_rbf_pred(Z_tr, Y3[tr_idx], Z_opt).float()
        tn3 = float(Y3[tr_idx].norm(dim=1).mean().item())
        Yh3_rn = Yh3 * (tn3 / (Yh3.norm(dim=1, keepdim=True) + 1e-8))
        arms_smis["nw_br_rbf_v3_normfix"] = decode_lc16(v3, voc3, t2i3, ml3, Yh3_rn, exclude_smis)

        # Arm 2: NW-BlockRidge+RBF (v4-MS256) + Anti-Collapse GP (raw Ridge norm — v4 was shrinkage-denoised!)
        v4, voc4, t2i4, ml4, Y4 = vae_v4
        M4 = maps.fit_ridge(Z_tr, Y4[tr_idx])
        Yh4 = 0.5 * M4(Z_opt).float() + 0.5 * fit_rbf_pred(Z_tr, Y4[tr_idx], Z_opt).float()
        arms_smis["nw_br_rbf_v4_anticollapse"] = decode_lc16(v4, voc4, t2i4, ml4, Yh4, exclude_smis)

        # Arm 3: NW-BlockRidge+RBF (v4-MS256) + Anti-Collapse GP + Latent Norm Restoration
        tn4 = float(Y4[tr_idx].norm(dim=1).mean().item())
        Yh4_rn = Yh4 * (tn4 / (Yh4.norm(dim=1, keepdim=True) + 1e-8))
        arms_smis["nw_br_rbf_v4_normfix"] = decode_lc16(v4, voc4, t2i4, ml4, Yh4_rn, exclude_smis)

        all_u = list(dict.fromkeys(s for sl in arms_smis.values() for s in sl))
        vina_map = {}
        with ProcessPoolExecutor(max_workers=8) as ex:
            for smi, val in ex.map(_dock_worker, [(tgt, s) for s in all_u]):
                if val is not None:
                    vina_map[smi] = float(val)

        tgt_panel = []
        tgt_sum = {}
        for arm, sl in arms_smis.items():
            scored = []
            for s in sl:
                if s not in vina_map:
                    continue
                m = Chem.MolFromSmiles(s)
                q = float(QED.qed(m))
                sa = float(sascorer.calculateScore(m))
                ha = m.GetNumHeavyAtoms()
                mw = float(Descriptors.MolWt(m))
                v = vina_map[s]
                # Blind top-5 selection (zero Boltz-2 peek)
                rank_sc = -v + 1.8 * q - 0.5 * sa
                scored.append({"arm": arm, "smiles": s, "vina": round(v, 3), "qed": round(q, 3), "sa": round(sa, 3), "heavy_atoms": ha, "mw": round(mw, 1), "rank_sc": rank_sc})
            scored.sort(key=lambda x: -x["rank_sc"])
            picked, pfps = [], []
            for c in scored:
                fp = mfg.GetFingerprint(Chem.MolFromSmiles(c["smiles"]))
                if all(DataStructs.TanimotoSimilarity(fp, pf) < 0.70 for pf in pfps):
                    picked.append(c); pfps.append(fp)
                if len(picked) == 5:
                    break
            for j, c in enumerate(picked):
                c["label"] = f"nwfix_{tgt}_{arm}_{j}"
                tgt_panel.append(c)
            tgt_sum[arm] = {
                "n_uniq": len(sl),
                "top5_vina": round(float(np.mean([c["vina"] for c in picked])), 2) if picked else None,
                "top5_mw": round(float(np.mean([c["mw"] for c in picked])), 0) if picked else None,
                "top5_ha": round(float(np.mean([c["heavy_atoms"] for c in picked])), 1) if picked else None,
                "top5_qed": round(float(np.mean([c["qed"] for c in picked])), 3) if picked else None,
            }
            print(f"[{tgt.upper():4s} | {arm:26s}] uniq={len(sl):2d} | Vina={tgt_sum[arm]['top5_vina']} | MW={tgt_sum[arm]['top5_mw']} HA={tgt_sum[arm]['top5_ha']} QED={tgt_sum[arm]['top5_qed']}", flush=True)

        panels_by_tgt[tgt] = tgt_panel
        (ROOT / f"data/pub_panel_nwfix_{tgt}.json").write_text(json.dumps(tgt_panel, indent=2) + "\n")
        summary[tgt] = tgt_sum

    (ROOT / "results/exp_nw_normrestore_anticollapse_cpu.json").write_text(json.dumps({"elapsed_s": round(time.time() - t0, 1), "summary": summary}, indent=2) + "\n")
    print(f"Done all 6 targets in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()

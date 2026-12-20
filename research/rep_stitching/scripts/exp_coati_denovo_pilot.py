"""Zero-Training Foundation-to-Foundation De Novo Ligand Design:
Frozen Protenix Base + Boltz-2 Trunk -> Frozen Published Terray Therapeutics COATI (142M mols, z=256).

ZERO custom VAE training! Pure closed-form NW-BlockRidge + RBF stitching + zero-gallery COATI LC16 decoding.
Runs on BRD4 and 2P15 with 3 clean arms (6 unique novel molecules/arm = 18 mols/protein):
  1. COATI_ZeroBoltz2_Uopt: Strictly zero-Boltz-2 GP-UCB in whitened Protenix+Boltz2 space (trunk contact + Vina + QED - SA).
  2. COATI_BoltzGuided_Uopt: Closed-loop GP-UCB using seed64 Boltz-2 labels (ipSAE - AffV + pBind + Vina + QED - SA).
  3. COATI_BoltzGuided_Zpullback: Pilot 5 Z-space pullback directly in COATI's 142M-molecule R^256 manifold via inverse stitcher!

Exports boltz_panel_coati_denovo_{tgt}.json ready for real held-out Boltz-2 scoring on RTX 4080 / HPC.
"""
import argparse
import json
import sys
import time
import types
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, "/work3/s224177/stitching_mol_20261219")
sys.path.insert(0, "/work3/s224177/stitching_mol_20261219/pydeps")
sys.path.insert(0, "/work3/s224177/stitching_mol_20261219/scripts")
sys.path.insert(0, "/work3/s224177/stitching_mol_20261219/external/coati/COATI")

s3_mod = types.ModuleType("coati.common.s3")
s3_mod.cache_read = lambda path, mode="rb": open(path, mode)
sys.modules["coati.common.s3"] = s3_mod

import numpy as np
import torch
import torch.nn.functional as F
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import QED, rdFingerprintGenerator
from rdkit.Contrib.SA_Score import sascorer

from coati.generative.coati_purifications import embed_smiles_batch
from coati.models.io.coati import load_e3gnn_smiles_clip_e2e
from dock_pilot1_vina import dock_one
from exp_stitch_coati_pretrained import decode_coati_batch
from ks import maps
from pilot1_multitarget_v3_eval import fit_rbf_pred
from pilot1_stitch_eval import stats_from_noise_cov
from pilot12_boltz2_multimodel_cpu import build_views
from pilot4_boltz2_guided_embed_opt import DifferentiableRBFGP

RDLogger.DisableLog("rdApp.*")
ROOT = Path("/work3/s224177/stitching_mol_20261219")


def _dock_worker(args_tuple):
    target, smi = args_tuple
    try:
        res = dock_one((0, smi, target))
        return smi, res.get("vina")
    except Exception:
        return smi, None


def optimize_gp_points(U_tr: torch.Tensor, gp: DifferentiableRBFGP, init_pts: torch.Tensor,
                       n_steps: int = 80, lr: float = 0.04, beta: float = 0.5,
                       trust_cos: float = 0.30, unit_norm_target: float = 1.0,
                       split_d: int | None = None) -> torch.Tensor:
    """Differentiable Adam ascent on GP-UCB inside a cosine trust region around anchor manifold."""
    X = init_pts.clone().detach().float().requires_grad_(True)
    opt = torch.optim.Adam([X], lr=lr)
    U_ref = U_tr.float()
    U_ref_n = F.normalize(U_ref, dim=1)
    for _ in range(n_steps):
        opt.zero_grad()
        if split_d is not None:
            xn = torch.cat([F.normalize(X[:, :split_d], dim=1), F.normalize(X[:, split_d:], dim=1)], dim=1)
        else:
            xn = F.normalize(X, dim=1) * unit_norm_target
        mu, std = gp.predict(xn)
        ucb = mu + beta * std
        # Keep inside anchor support + repel duplicate trajectories
        cos_tr = (F.normalize(xn, dim=1) @ U_ref_n.T).max(dim=1).values
        tr_pen = F.relu(trust_cos - cos_tr).pow(2).sum() * 10.0
        sim_self = F.normalize(xn, dim=1) @ F.normalize(xn, dim=1).T
        repel = F.relu(sim_self - torch.eye(len(X), dtype=torch.float32) - 0.85).pow(2).sum() * 2.0
        loss = -ucb.sum() + tr_pen + repel
        loss.backward()
        opt.step()
    with torch.no_grad():
        if split_d is not None:
            return torch.cat([F.normalize(X[:, :split_d], dim=1), F.normalize(X[:, split_d:], dim=1)], dim=1).float()
        return (F.normalize(X, dim=1) * unit_norm_target).float()


def decode_coati_lc16(enc, tok, Z_targets: torch.Tensor, exclude_smis: set[str], n_stoch: int = 15):
    """Zero-gallery COATI LC16 decoding: 1 greedy + 15 stochastic draws -> re-encode -> pick closest valid novel SMILES."""
    Z_t = Z_targets.float()
    greedy = decode_coati_batch(enc, tok, Z_t, device="cpu", batch_size=32, inv_temp=10.0, k=1, noise_scale=0.0)
    Z_rep = Z_t.repeat_interleave(n_stoch, dim=0)
    stoch = decode_coati_batch(enc, tok, Z_rep, device="cpu", batch_size=64, inv_temp=1.6, k=25, noise_scale=0.08)

    out_smis = []
    for i in range(len(Z_t)):
        raw = [greedy[i]] + stoch[i * n_stoch : (i + 1) * n_stoch]
        cands = []
        for s in raw:
            if not s:
                continue
            m = Chem.MolFromSmiles(s)
            if m is None or len(Chem.GetMolFrags(m)) != 1:
                continue
            ha = m.GetNumHeavyAtoms()
            if ha < 14 or ha > 38:
                continue
            can = Chem.MolToSmiles(m, canonical=True, isomericSmiles=False)
            if can in exclude_smis:
                continue
            cands.append(can)
        cands = list(dict.fromkeys(cands))
        if not cands:
            continue
        if len(cands) == 1:
            out_smis.append(cands[0])
        else:
            try:
                with torch.no_grad():
                    vc = embed_smiles_batch(cands, enc, tok).float()
                d = torch.cdist(vc, Z_t[i : i + 1]).squeeze(1)
                out_smis.append(cands[int(torch.argmin(d).item())])
            except Exception:
                out_smis.append(cands[0])
    return list(dict.fromkeys(out_smis))


def run_target(target: str, enc, tok, mols, Y_coati: torch.Tensor, valid_coati: np.ndarray, all_smis: list[str], workers: int = 8):
    t0 = time.time()
    n_mols = len(mols)
    mfg = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    refs = json.loads((ROOT / "data/reference_ligands.json").read_text())
    crys_smi = refs[target]["smiles"]
    crys_fp = mfg.GetFingerprint(Chem.MolFromSmiles(crys_smi))

    vina_rows = json.loads((ROOT / f"data/pilot1_vina_{target}.json").read_text())
    vina_by_idx = {r["idx"]: r for r in vina_rows}
    seed_rows = [r for r in json.loads((ROOT / f"results/boltz2_{target}_seed64.json").read_text())
                 if r.get("ok") and r.get("ipsae") is not None and r.get("aff_val") is not None]

    px_main = np.load(ROOT / f"data/protenix_base_{target}_main.npz")
    px_n2 = np.load(ROOT / f"data/protenix_base_{target}_noise2.npz")
    bz_main = np.load(ROOT / f"data/boltz2_{target}_main.npz")
    bz_n2 = np.load(ROOT / f"data/boltz2_{target}_noise2.npz")

    ok = px_main["ok"][:n_mols].copy() & bz_main["ok"][:n_mols] & valid_coati
    tr_idx = np.array([i for i in range(1536) if ok[i]])
    tr_pos = {int(ai): p for p, ai in enumerate(tr_idx)}
    exclude_smis = set(all_smis[i] for i in tr_idx)

    X_px, X_px1, X_px2, _ = build_views(px_main, px_n2, n_mols, tr_idx, ok)
    X_bz, X_bz1, X_bz2, _ = build_views(bz_main, bz_n2, n_mols, tr_idx, ok)
    st_px = stats_from_noise_cov(X_px[tr_idx], X_px1, X_px2, eta=0.85)
    st_bz = stats_from_noise_cov(X_bz[tr_idx], X_bz1, X_bz2, eta=1.00)
    W_px, _ = st_px.whitener(0.10)
    W_bz, _ = st_bz.whitener(0.10)
    Z_px = F.normalize(((X_px.to(maps.DT) - st_px.mu) @ W_px).float(), dim=1)
    Z_bz = F.normalize(((X_bz.to(maps.DT) - st_bz.mu) @ W_bz).float(), dim=1)
    U_all = torch.cat([Z_px, Z_bz], dim=1)
    U_tr = U_all[tr_idx]
    Y_tr = Y_coati[tr_idx]
    d_px = Z_px.shape[1]
    target_norm = float(Y_tr.norm(dim=1).mean().item())

    # Forward stitcher: 50/50 NW-BlockRidge + exact-LOO RBF -> COATI z (with norm restoration!)
    M_br = maps.BlockRidge([Z_px[tr_idx], Z_bz[tr_idx]], Y_tr, rescale=False)

    def stitch_u_to_coati(U_q: torch.Tensor) -> torch.Tensor:
        y_lin = M_br([U_q[:, :d_px], U_q[:, d_px:]]).float()
        y_rbf = fit_rbf_pred(U_tr, Y_tr, U_q).float()
        yh = 0.5 * y_lin + 0.5 * y_rbf
        return yh * (target_norm / (yh.norm(dim=1, keepdim=True) + 1e-8))

    # Build Zero-Boltz-2 composite score on all training anchors (trunk contact + Vina + QED - SA)
    px_c = np.asarray(px_main["contact_prob"][:n_mols], dtype=np.float64)[tr_idx]
    bz_c = np.asarray(bz_main["pocket_contact_mean"][:n_mols], dtype=np.float64)[tr_idx]
    v_tr = np.array([float(vina_by_idx[int(i)]["vina"]) if int(i) in vina_by_idx and vina_by_idx[int(i)].get("vina") is not None else -6.0 for i in tr_idx])
    q_tr, sa_tr = [], []
    for i in tr_idx:
        m = Chem.MolFromSmiles(all_smis[int(i)])
        q_tr.append(float(QED.qed(m)))
        sa_tr.append(float(sascorer.calculateScore(m)))
    q_tr, sa_tr = np.asarray(q_tr), np.asarray(sa_tr)

    def zscore(a):
        return (a - a.mean()) / (a.std() + 1e-8)

    y_zbz = torch.tensor(0.35 * zscore(px_c) + 0.35 * zscore(bz_c) - 0.50 * zscore(v_tr) + 0.25 * zscore(q_tr) - 0.20 * zscore(sa_tr), dtype=torch.float32)
    gp_zbz = DifferentiableRBFGP(U_tr, y_zbz)
    print(f"[{target.upper()} COATI] Zero-Boltz2 GP LOO R2={gp_zbz.loo_r2:.3f}", flush=True)

    # Seed64 Boltz-2 GP (both in U-space and Z-pullback space!)
    s_pos, s_obj = [], []
    for r in seed_rows:
        ai = r.get("anchor_idx")
        if ai is not None and int(ai) in tr_pos:
            p = tr_pos[int(ai)]
            s_pos.append(p)
            # Composite Boltz-2 target: maximize ipSAE & pBind, minimize AffV, maintain Vina & drug-likeness
            s_obj.append(1.5 * float(r["ipsae"]) - 1.2 * float(r["aff_val"]) + 0.8 * float(r.get("aff_prob", 0.0)) - 0.15 * float(v_tr[p]) + 0.4 * float(q_tr[p]) - 0.15 * float(sa_tr[p]))
    s_pos = np.asarray(s_pos)
    y_bz_seed = torch.tensor(s_obj, dtype=torch.float32)
    gp_bz_u = DifferentiableRBFGP(U_tr[s_pos], y_bz_seed)
    gp_bz_z = DifferentiableRBFGP(Y_tr[s_pos], y_bz_seed)
    print(f"[{target.upper()} COATI] Seed64 Boltz2 GP LOO R2: U-space={gp_bz_u.loo_r2:.3f}, Z-space={gp_bz_z.loo_r2:.3f} (n={len(s_pos)})", flush=True)

    # Arm 1: COATI_ZeroBoltz2_Uopt
    top_zbz = torch.topk(y_zbz, 24).indices
    U_init_1 = U_tr[top_zbz] + 0.04 * torch.randn_like(U_tr[top_zbz])
    U_opt_1 = optimize_gp_points(U_tr, gp_zbz, U_init_1, n_steps=80, lr=0.04, beta=0.4, split_d=d_px)
    Z_opt_1 = stitch_u_to_coati(U_opt_1)
    smis_1 = decode_coati_lc16(enc, tok, Z_opt_1, exclude_smis, n_stoch=15)

    # Arm 2: COATI_BoltzGuided_Uopt
    top_bz = torch.topk(y_bz_seed, min(24, len(s_pos))).indices
    U_init_2 = U_tr[s_pos[top_bz]] + 0.05 * torch.randn_like(U_tr[s_pos[top_bz]])
    U_opt_2 = optimize_gp_points(U_tr, gp_bz_u, U_init_2, n_steps=80, lr=0.04, beta=0.5, split_d=d_px)
    Z_opt_2 = stitch_u_to_coati(U_opt_2)
    smis_2 = decode_coati_lc16(enc, tok, Z_opt_2, exclude_smis, n_stoch=15)

    # Arm 3: COATI_BoltzGuided_Zpullback (optimize directly in COATI z-space via combined Z-GP + pulled-back U-GP!)
    # Inverse stitcher: COATI z -> Protenix+Boltz2 u
    M_inv = maps.fit_ridge(Y_tr, U_tr)
    Z_init_3 = Y_tr[s_pos[top_bz]].clone().detach().float()
    Z_init_3 = (Z_init_3 + 0.15 * torch.randn_like(Z_init_3)).requires_grad_(True)
    opt3 = torch.optim.Adam([Z_init_3], lr=0.06)
    Y_ref_n = F.normalize(Y_tr.float(), dim=1)
    mu_s_inv = M_inv.mu_s.float()
    L_inv = M_inv.L.float()
    mu_t_inv = M_inv.mu_t.float()
    for _ in range(80):
        opt3.zero_grad()
        zn = F.normalize(Z_init_3, dim=1) * target_norm
        mu_z, sd_z = gp_bz_z.predict(zn)
        u_hat = (zn - mu_s_inv) @ L_inv + mu_t_inv
        u_hat_n = torch.cat([F.normalize(u_hat[:, :d_px], dim=1), F.normalize(u_hat[:, d_px:], dim=1)], dim=1)
        mu_u, sd_u = gp_bz_u.predict(u_hat_n)
        mu_zbz, _ = gp_zbz.predict(u_hat_n)
        obj = 0.5 * (mu_z + 0.4 * sd_z) + 0.5 * (mu_u + 0.4 * sd_u) + 0.25 * mu_zbz
        cos_tr = (F.normalize(zn, dim=1) @ Y_ref_n.T).max(dim=1).values
        tr_pen = F.relu(0.45 - cos_tr).pow(2).sum() * 10.0
        sim_s = F.normalize(zn, dim=1) @ F.normalize(zn, dim=1).T
        repel = F.relu(sim_s - torch.eye(len(zn), dtype=torch.float32) - 0.85).pow(2).sum() * 2.0
        loss = -obj.sum() + tr_pen + repel
        loss.backward()
        opt3.step()
    with torch.no_grad():
        Z_opt_3 = (F.normalize(Z_init_3, dim=1) * target_norm).float()
    smis_3 = decode_coati_lc16(enc, tok, Z_opt_3, exclude_smis, n_stoch=15)

    arms = {
        "COATI_ZeroBoltz2_Uopt": smis_1,
        "COATI_BoltzGuided_Uopt": smis_2,
        "COATI_BoltzGuided_Zpullback": smis_3,
    }
    all_unique = list(dict.fromkeys(s for sl in arms.values() for s in sl))
    print(f"[{target.upper()} COATI] Decoded unique novel mols: { {k: len(v) for k, v in arms.items()} } -> docking {len(all_unique)} with Vina...", flush=True)

    vina_map = {}
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for smi, val in ex.map(_dock_worker, [(target, s) for s in all_unique]):
            if val is not None:
                vina_map[smi] = float(val)

    panel = []
    summary = {}
    for arm_name, sl in arms.items():
        scored = []
        for s in sl:
            if s not in vina_map:
                continue
            m = Chem.MolFromSmiles(s)
            q = float(QED.qed(m))
            sa = float(sascorer.calculateScore(m))
            v = vina_map[s]
            ha = m.GetNumHeavyAtoms()
            sim_c = float(DataStructs.TanimotoSimilarity(mfg.GetFingerprint(m), crys_fp))
            # Blind ranking: Vina + QED - SA (zero Boltz-2 peek!)
            rank_sc = -v + 2.0 * q - 0.5 * sa
            scored.append({
                "arm": arm_name,
                "smiles": s,
                "vina": round(v, 3),
                "qed": round(q, 3),
                "sa": round(sa, 3),
                "heavy_atoms": ha,
                "sim_crys": round(sim_c, 3),
                "rank_score": round(rank_sc, 3),
            })
        scored.sort(key=lambda x: -x["rank_score"])
        # Pick top 6 chemically diverse (pairwise Tanimoto < 0.70)
        picked, picked_fps = [], []
        for c in scored:
            fp = mfg.GetFingerprint(Chem.MolFromSmiles(c["smiles"]))
            if all(DataStructs.TanimotoSimilarity(fp, pfp) < 0.70 for pfp in picked_fps):
                picked.append(c)
                picked_fps.append(fp)
            if len(picked) == 6:
                break
        for j, c in enumerate(picked):
            c["label"] = f"coati_{target}_{arm_name}_{j}"
            panel.append(c)
        summary[arm_name] = {
            "n_decoded": len(sl),
            "n_docked": len(scored),
            "top6_vina_mean": round(float(np.mean([c["vina"] for c in picked])), 2) if picked else None,
            "top6_vina_best": round(float(min([c["vina"] for c in picked])), 2) if picked else None,
            "top6_qed_mean": round(float(np.mean([c["qed"] for c in picked])), 3) if picked else None,
            "top6_ha_mean": round(float(np.mean([c["heavy_atoms"] for c in picked])), 1) if picked else None,
        }
        print(f"  [{target.upper()} | {arm_name:28s}] n={len(picked)} | Vina={summary[arm_name]['top6_vina_mean']} ({summary[arm_name]['top6_vina_best']}) | QED={summary[arm_name]['top6_qed_mean']} | HA={summary[arm_name]['top6_ha_mean']}", flush=True)

    panel_p = ROOT / f"data/boltz_panel_coati_denovo_{target}.json"
    panel_p.write_text(json.dumps(panel, indent=2) + "\n")
    res_p = ROOT / f"results/coati_denovo_cpu_{target}.json"
    res_p.write_text(json.dumps({"target": target, "elapsed_s": round(time.time() - t0, 1), "summary": summary, "panel": panel}, indent=2) + "\n")
    print(f"Saved {panel_p} ({len(panel)} mols) in {time.time()-t0:.1f}s", flush=True)


def main():
    torch.set_num_threads(8)
    mols = json.loads((ROOT / "data/pilot1_molecules.json").read_text())
    all_smis = [Chem.MolToSmiles(Chem.MolFromSmiles(m["smiles"]), canonical=True, isomericSmiles=False) for m in mols]
    enc, tok = load_e3gnn_smiles_clip_e2e(str(ROOT / "external/coati/grande_closed.pkl"), device="cpu")
    enc.eval()

    Y_list = []
    valid_mask = np.ones(len(mols), dtype=bool)
    with torch.no_grad():
        for i in range(0, len(mols), 128):
            chunk = all_smis[i : i + 128]
            try:
                Y_list.append(embed_smiles_batch(chunk, enc, tok).float())
            except Exception:
                sub = []
                for j, s in enumerate(chunk):
                    try:
                        sub.append(embed_smiles_batch([s], enc, tok).float())
                    except Exception:
                        valid_mask[i + j] = False
                        sub.append(torch.zeros(1, enc.embed_dim))
                Y_list.append(torch.cat(sub, dim=0))
    Y_coati = torch.cat(Y_list, dim=0)

    for tgt in ["brd4", "2p15"]:
        run_target(tgt, enc, tok, mols, Y_coati, valid_mask, all_smis, workers=8)


if __name__ == "__main__":
    main()

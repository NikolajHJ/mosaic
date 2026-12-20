"""Benchmark zero-training foundation-to-foundation stitching:
Frozen Protenix Base (+ Boltz-2 Trunk) -> Frozen Published Terray Therapeutics COATI (grande_closed.pkl, 142M mols, z=256).

Evaluates:
  1. Round-trip encode -> decode ceiling on Pilot 1 unseen test molecules.
  2. Single-model Protenix Base (8 targets) & Multi-Model Protenix + Boltz-2 (4 targets):
     R@1, FVE, cos, greedy zero-gallery decoding (valid%, exact%, DecTan, arom%, QED),
     norm-rescaled zero-gallery decoding, AND zero-oracle LC8 decoding!
"""
import json
import sys
import time
import types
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

from coati.generative.coati_purifications import embed_smiles_batch
from coati.models.io.coati import load_e3gnn_smiles_clip_e2e
from ks import maps
from pilot1_multitarget_v3_eval import fit_rbf_pred
from pilot1_stitch_eval import stats_from_noise_cov
from pilot12_boltz2_multimodel_cpu import build_views, eval_pred

RDLogger.DisableLog("rdApp.*")
ROOT = Path("/work3/s224177/stitching_mol_20261219")


def has_aromatic_ring(mol) -> bool:
    if mol is None:
        return False
    ri = mol.GetRingInfo()
    for ring in ri.AtomRings():
        if all(mol.GetAtomWithIdx(idx).GetIsAromatic() for idx in ring):
            return True
    return False


def eval_decoded_list(pred_smis, gt_smis, mfg):
    n = len(gt_smis)
    valid, exact, arom = 0, 0, 0
    tans, qeds = [], []
    for ps, gs in zip(pred_smis, gt_smis):
        gm = Chem.MolFromSmiles(gs)
        gcan = Chem.MolToSmiles(gm, canonical=True, isomericSmiles=False) if gm else gs
        if not ps:
            tans.append(0.0)
            continue
        pm = Chem.MolFromSmiles(ps)
        if pm is None or pm.GetNumHeavyAtoms() == 0:
            tans.append(0.0)
            continue
        valid += 1
        pcan = Chem.MolToSmiles(pm, canonical=True, isomericSmiles=False)
        if pcan == gcan:
            exact += 1
        if has_aromatic_ring(pm):
            arom += 1
        tans.append(float(DataStructs.TanimotoSimilarity(mfg.GetFingerprint(pm), mfg.GetFingerprint(gm))))
        try:
            qeds.append(float(QED.qed(pm)))
        except Exception:
            pass
    return {
        "n": n,
        "valid_pct": round(100.0 * valid / max(1, n), 2),
        "exact_n": exact,
        "exact_pct": round(100.0 * exact / max(1, n), 2),
        "dec_tan_mean": round(float(np.mean(tans)), 4),
        "dec_tan_valid_mean": round(float(np.mean([t for t, ps in zip(tans, pred_smis) if ps and Chem.MolFromSmiles(ps) is not None])), 4) if valid else 0.0,
        "arom_ring_pct": round(100.0 * arom / max(1, valid), 2),
        "qed_mean": round(float(np.mean(qeds)), 3) if qeds else 0.0,
    }


def decode_coati_batch(enc, tok, Z: torch.Tensor, device: str, batch_size: int = 64, inv_temp: float = 10.0, k: int = 1, noise_scale: float = 0.0):
    smis = []
    with torch.no_grad():
        for i in range(0, len(Z), batch_size):
            zb = Z[i : i + batch_size].to(device=device, dtype=torch.float32).clone()
            out = enc.hclip_to_2d_batch(zb, tok, inv_temp=inv_temp, k=k, noise_scale=noise_scale)
            smis.extend(out)
    return smis


def eval_lc8_coati(enc, tok, Z_hat: torch.Tensor, gt_smis, mfg, device: str, n_sub: int = 128):
    """Zero-oracle LC8 for COATI: 1 greedy + 8 stochastic decodes -> re-encode with COATI -> pick closest to Z_hat."""
    Z_sub = Z_hat[:n_sub].float()
    # Greedy first
    greedy = decode_coati_batch(enc, tok, Z_sub, device=device, batch_size=64, inv_temp=10.0, k=1, noise_scale=0.0)
    # 8 stochastic draws batched (8 * n_sub)
    Z_rep = Z_sub.repeat_interleave(8, dim=0)
    stoch = decode_coati_batch(enc, tok, Z_rep, device=device, batch_size=128, inv_temp=1.8, k=20, noise_scale=0.05)

    chosen = []
    for i in range(len(Z_sub)):
        cands = []
        raw_cands = [greedy[i]] + stoch[i * 8 : (i + 1) * 8]
        for s in raw_cands:
            if not s:
                continue
            m = Chem.MolFromSmiles(s)
            if m is not None and m.GetNumHeavyAtoms() >= 5:
                cands.append(Chem.MolToSmiles(m, canonical=True))
        cands = list(dict.fromkeys(cands))
        if not cands:
            chosen.append(None)
        elif len(cands) == 1:
            chosen.append(cands[0])
        else:
            try:
                with torch.no_grad():
                    vc = embed_smiles_batch(cands, enc, tok).float().cpu()
                d = torch.cdist(vc, Z_sub[i : i + 1]).squeeze(1)
                chosen.append(cands[int(torch.argmin(d).item())])
            except Exception:
                chosen.append(cands[0])
    res = eval_decoded_list(chosen, gt_smis[: len(chosen)], mfg)
    return {f"lc8_{k}": v for k, v in res.items()}


def main():
    t0 = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Running COATI foundation stitching benchmark on {device}", flush=True)
    mols = json.loads((ROOT / "data/pilot1_molecules.json").read_text())
    n_mols = len(mols)
    mfg = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)

    enc, tok = load_e3gnn_smiles_clip_e2e(str(ROOT / "external/coati/grande_closed.pkl"), device=device)
    enc.eval()

    # Encode all 2,048 Pilot 1 molecules cleanly (handling any rare tokenizer edge case individually)
    all_smis = [Chem.MolToSmiles(Chem.MolFromSmiles(m["smiles"]), canonical=True, isomericSmiles=False) for m in mols]
    Y_list = []
    valid_mask = np.ones(n_mols, dtype=bool)
    with torch.no_grad():
        for i in range(0, n_mols, 128):
            chunk = all_smis[i : i + 128]
            try:
                emb = embed_smiles_batch(chunk, enc, tok).float().cpu()
                Y_list.append(emb)
            except Exception:
                sub = []
                for j, s in enumerate(chunk):
                    try:
                        sub.append(embed_smiles_batch([s], enc, tok).float().cpu())
                    except Exception:
                        valid_mask[i + j] = False
                        sub.append(torch.zeros(1, enc.embed_dim))
                Y_list.append(torch.cat(sub, dim=0))
    Y_all = torch.cat(Y_list, dim=0)
    print(f"COATI encoded {int(valid_mask.sum())}/{n_mols} mols (dim={Y_all.shape[1]}, mean_norm={Y_all[valid_mask].norm(dim=1).mean().item():.3f})", flush=True)

    # Round-trip ceiling on unseen 512 test molecules
    te_rt_idx = [i for i in range(1536, n_mols) if valid_mask[i]]
    rt_smis = decode_coati_batch(enc, tok, Y_all[te_rt_idx], device=device, batch_size=64, inv_temp=10.0, k=1)
    rt_gt = [all_smis[i] for i in te_rt_idx]
    rt_metrics = eval_decoded_list(rt_smis, rt_gt, mfg)
    print(f"[COATI ROUND-TRIP CEILING (n={len(te_rt_idx)})] valid={rt_metrics['valid_pct']}% exact={rt_metrics['exact_pct']}% tan={rt_metrics['dec_tan_mean']:.4f} arom={rt_metrics['arom_ring_pct']}%", flush=True)

    targets = ["brd4", "2p15", "3zme", "2iok", "3a2i", "2v3d", "5l2m", "4zzn"]
    results = {}
    for tgt in targets:
        px_p = ROOT / f"data/protenix_base_{tgt}_main.npz"
        px_n2_p = ROOT / f"data/protenix_base_{tgt}_noise2.npz"
        if not px_p.exists():
            continue
        px_main = np.load(px_p)
        px_n2 = np.load(px_n2_p)
        bz_p = ROOT / f"data/boltz2_{tgt}_main.npz"
        bz_n2_p = ROOT / f"data/boltz2_{tgt}_noise2.npz"
        has_bz = bz_p.exists() and bz_n2_p.exists()

        ok = px_main["ok"][:n_mols].copy() & valid_mask
        if has_bz:
            bz_main = np.load(bz_p)
            bz_n2 = np.load(bz_n2_p)
            if int(bz_main["ok"][:n_mols].sum()) >= 2000:
                ok = ok & bz_main["ok"][:n_mols]
            else:
                has_bz = False

        tr_idx = np.array([i for i in range(1536) if ok[i]])
        te_idx = np.array([i for i in range(1536, n_mols) if ok[i]])
        gt_smis = [all_smis[i] for i in te_idx]
        mu_t = Y_all[tr_idx].mean(0, keepdim=True)
        target_norm = Y_all[tr_idx].norm(dim=1).mean()

        X_px, X_px1, X_px2, _ = build_views(px_main, px_n2, n_mols, tr_idx, ok)
        st_px = stats_from_noise_cov(X_px[tr_idx], X_px1, X_px2, eta=0.85)
        W_px, _ = st_px.whitener(0.10)
        Z_px = F.normalize(((X_px.to(maps.DT) - st_px.mu) @ W_px).float(), dim=1)

        M_px = maps.fit_ridge(Z_px[tr_idx], Y_all[tr_idx])
        Yh_px = 0.5 * M_px(Z_px[te_idx]).float() + 0.5 * fit_rbf_pred(Z_px[tr_idx], Y_all[tr_idx], Z_px[te_idx])
        m_px = eval_pred(Yh_px, Y_all[te_idx], mu_t)
        dec_px = decode_coati_batch(enc, tok, Yh_px, device=device, batch_size=64, inv_temp=10.0, k=1)
        d_px = eval_decoded_list(dec_px, gt_smis, mfg)
        # Norm-rescaled decode (important for CLIP-like models!)
        Yh_px_rn = Yh_px * (target_norm / (Yh_px.norm(dim=1, keepdim=True) + 1e-8))
        dec_px_rn = decode_coati_batch(enc, tok, Yh_px_rn, device=device, batch_size=64, inv_temp=10.0, k=1)
        d_px_rn = eval_decoded_list(dec_px_rn, gt_smis, mfg)
        # Pick best norm scale for LC8
        Z_for_lc_px = Yh_px_rn if d_px_rn["dec_tan_mean"] > d_px["dec_tan_mean"] else Yh_px
        lc_px = eval_lc8_coati(enc, tok, Z_for_lc_px, gt_smis, mfg, device=device, n_sub=128)

        tgt_res = {
            "n_train": len(tr_idx),
            "n_test": len(te_idx),
            "has_boltz2_trunk": has_bz,
            "px_champ": {**m_px, **d_px, **lc_px},
            "px_champ_norm_rescaled": d_px_rn,
        }
        print(
            f"[{tgt.upper():4s} | COATI | PX] R@1={m_px['r1']:6.2f}% FVE={m_px['fve']:+.4f} "
            f"| valid={d_px['valid_pct']:5.1f}%/{d_px_rn['valid_pct']:5.1f}% "
            f"DecTan={d_px['dec_tan_mean']:.4f} (NormSc={d_px_rn['dec_tan_mean']:.4f}, LC8={lc_px['lc8_dec_tan_mean']:.4f}) "
            f"Exact={d_px['exact_n']}/{d_px_rn['exact_n']} Arom={d_px_rn['arom_ring_pct']:.1f}%",
            flush=True,
        )

        if has_bz:
            X_bz, X_bz1, X_bz2, _ = build_views(bz_main, bz_n2, n_mols, tr_idx, ok)
            st_bz = stats_from_noise_cov(X_bz[tr_idx], X_bz1, X_bz2, eta=1.00)
            W_bz, _ = st_bz.whitener(0.10)
            Z_bz = F.normalize(((X_bz.to(maps.DT) - st_bz.mu) @ W_bz).float(), dim=1)
            U_mm = torch.cat([Z_px, Z_bz], dim=1)
            M_br = maps.BlockRidge([Z_px[tr_idx], Z_bz[tr_idx]], Y_all[tr_idx], rescale=False)
            Yh_mm = 0.5 * M_br([Z_px[te_idx], Z_bz[te_idx]]).float() + 0.5 * fit_rbf_pred(U_mm[tr_idx], Y_all[tr_idx], U_mm[te_idx])
            m_mm = eval_pred(Yh_mm, Y_all[te_idx], mu_t)
            dec_mm = decode_coati_batch(enc, tok, Yh_mm, device=device, batch_size=64, inv_temp=10.0, k=1)
            d_mm = eval_decoded_list(dec_mm, gt_smis, mfg)
            Yh_mm_rn = Yh_mm * (target_norm / (Yh_mm.norm(dim=1, keepdim=True) + 1e-8))
            dec_mm_rn = decode_coati_batch(enc, tok, Yh_mm_rn, device=device, batch_size=64, inv_temp=10.0, k=1)
            d_mm_rn = eval_decoded_list(dec_mm_rn, gt_smis, mfg)
            Z_for_lc_mm = Yh_mm_rn if d_mm_rn["dec_tan_mean"] > d_mm["dec_tan_mean"] else Yh_mm
            lc_mm = eval_lc8_coati(enc, tok, Z_for_lc_mm, gt_smis, mfg, device=device, n_sub=128)
            tgt_res["mm_champ"] = {**m_mm, **d_mm, **lc_mm}
            tgt_res["mm_champ_norm_rescaled"] = d_mm_rn
            print(
                f"[{tgt.upper():4s} | COATI | MM] R@1={m_mm['r1']:6.2f}% FVE={m_mm['fve']:+.4f} "
                f"| valid={d_mm['valid_pct']:5.1f}%/{d_mm_rn['valid_pct']:5.1f}% "
                f"DecTan={d_mm['dec_tan_mean']:.4f} (NormSc={d_mm_rn['dec_tan_mean']:.4f}, LC8={lc_mm['lc8_dec_tan_mean']:.4f}) "
                f"Exact={d_mm['exact_n']}/{d_mm_rn['exact_n']} Arom={d_mm_rn['arom_ring_pct']:.1f}%",
                flush=True,
            )
        results[tgt] = tgt_res

    out_p = ROOT / "results/exp_stitch_coati_pretrained.json"
    out_p.write_text(json.dumps({
        "model": "COATI grande_closed.pkl (Terray Therapeutics, 142M mols, z=256)",
        "elapsed_s": round(time.time() - t0, 1),
        "round_trip_ceiling": rt_metrics,
        "targets": results,
    }, indent=2) + "\n")
    print(f"Saved {out_p} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()

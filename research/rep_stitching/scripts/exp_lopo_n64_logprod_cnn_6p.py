"""Upgrade 3 (Strictly Zero-Boltz-2 LOPO N=64 Log-Product [Protenix Contact + Vina + GNINA CNNscore]
+ Strict Hygiene Gate across ALL 6 Well-Folded DBMol Targets):

Directly tests whether adopting the Graph Search calibration findings (GNINA CNNscore as #1
non-Boltz-2 crystal ranker + Log-Product multi-objective combination + strict hygiene gate)
supercharges our 24x-cheaper Universal LOPO Stitching (N=64 target passes, ZERO Boltz-2 calls!)
head-to-head against our existing LOPO_UnivPlusRes64_N64GP (boltz2_lopo_zeroshot_{t}.json)
on the EXACT SAME 64 target anchor indices (rng=RandomState(17))!

Strict Zero-Boltz-2 Boundary:
  - Bridge: 5-protein Universal NW Bridge + tiny N=64 residual (ZERO target Boltz-2!)
  - GP Objective on N=64 anchors: Log-Product of Protenix Contact, GNINA Vina, GNINA CNNscore, and QED!
  - Decoding: COATI 142M LC16 with strict hygiene gate (PAINS+Brenk-free, strain-free, no hypervalent-S, SA<=3.60)
  - Blind selection (top 5 unique, Tanimoto < 0.72): Log-Product of GNINA Vina, GNINA CNNscore, QED, SA!

Emits 6 clean 5-molecule panels (`data/boltz_panel_lopo64_logprod_cnn_{t}.json`, 30 total) for mypc Boltz-2!
"""
import argparse, json, math, sys, time, types
from concurrent.futures import ProcessPoolExecutor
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
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import Descriptors, QED, rdFingerprintGenerator
from rdkit.Contrib.SA_Score import sascorer

from coati.models.io.coati import load_e3gnn_smiles_clip_e2e
from dock_pilot1_vina import dock_one
from exp_coati_denovo_pilot import decode_coati_batch, optimize_gp_points
from exp_coati_r2_medchem_clean import build_cats, encode_coati_safe
from exp_coati_r6_logprod_6p import is_hygiene_clean
from exp_zero_shot_lopo_universal_bridge import fast_primal_ridge
from ks import maps
from pilot1_stitch_eval import stats_from_noise_cov
from pilot12_boltz2_multimodel_cpu import build_views
from pilot4_boltz2_guided_embed_opt import DifferentiableRBFGP

RDLogger.DisableLog("rdApp.*")
ROOT = Path("/work3/s224177/stitching_mol_20261219")
STD6 = ["brd4", "2p15", "3zme", "4zzn", "2iok", "3a2i"]


def _dock_cnn(args):
    tgt, smi = args
    try:
        r = dock_one((0, smi, tgt, "rescore"))
        if r and r.get("ok") and r.get("vina") is not None:
            return smi, float(r["vina"]), float(r["cnn_score"]) if r.get("cnn_score") is not None else 0.5
    except Exception:
        pass
    return smi, None, None


def sig_np(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -20.0, 20.0)))


def logprod_zbz(px_c, vina, cnn, qed, sa):
    # All calibrated to smooth (0,1) probabilities before log-product!
    p_px = np.clip(px_c / 0.25, 0.05, 0.995)
    p_v = np.clip(sig_np((-vina - 7.5) / 1.5), 0.05, 0.995)
    p_cnn = np.clip(cnn, 0.05, 0.995)
    p_q = np.clip(qed, 0.10, 0.995)
    p_sa = np.clip(sig_np((3.5 - sa) / 0.6), 0.10, 0.995)
    return 0.75 * np.log(p_px) + 1.15 * np.log(p_v) + 1.35 * np.log(p_cnn) + 0.50 * np.log(p_q) + 0.35 * np.log(p_sa)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--targets", nargs="+", default=STD6)
    args = ap.parse_args()
    t0 = time.time()
    torch.set_num_threads(8)
    pcat, bcat = build_cats()
    mfg = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)

    mols = json.loads((ROOT / "data/pilot1_molecules.json").read_text())
    all_smis = [Chem.MolToSmiles(Chem.MolFromSmiles(x["smiles"]), canonical=True, isomericSmiles=False) for x in mols]
    n_mols = len(all_smis)

    enc, tok = load_e3gnn_smiles_clip_e2e(str(ROOT / "external/coati/grande_closed.pkl"), device="cpu")
    enc.eval()
    Y_all, ok_coati = encode_coati_safe(enc, tok, all_smis)
    tn = float(Y_all[ok_coati].norm(dim=1).mean().item())

    px_data = {}
    for tgt in STD6:
        pm = np.load(ROOT / f"data/protenix_base_{tgt}_main.npz")
        pn = np.load(ROOT / f"data/protenix_base_{tgt}_noise2.npz")
        ok = pm["ok"][:n_mols].copy() & ok_coati
        tr = np.array([i for i in range(1536) if ok[i]])
        X, X1, X2, _ = build_views(pm, pn, n_mols, tr, ok)
        px_data[tgt] = {"ok": ok, "tr": tr, "X": X.float(), "X1": X1.float(), "X2": X2.float(), "px_c": np.asarray(pm["contact_prob"][:n_mols], dtype=np.float64)}

    for tgt in args.targets:
        tt0 = time.time()
        others = [o for o in STD6 if o != tgt]
        Xp_ctr = torch.cat([px_data[o]["X"][px_data[o]["tr"]] - px_data[o]["X"][px_data[o]["tr"]].mean(0, keepdim=True) for o in others], dim=0)
        X1p = torch.cat([px_data[o]["X1"] for o in others], dim=0)
        X2p = torch.cat([px_data[o]["X2"] for o in others], dim=0)
        Yp = torch.cat([Y_all[px_data[o]["tr"]] for o in others], dim=0)
        st_u = stats_from_noise_cov(Xp_ctr, X1p, X2p, eta=0.85)
        W_u, _ = st_u.whitener(0.10)
        M_univ = fast_primal_ridge(F.normalize(((Xp_ctr.to(maps.DT) - st_u.mu) @ W_u).float(), dim=1), Yp)

        tr_h = px_data[tgt]["tr"]
        rng = np.random.RandomState(17)
        sub64 = np.sort(rng.choice(tr_h, size=64, replace=False))
        sub64_smis = [all_smis[int(i)] for i in sub64]

        # Compute GNINA Vina + CNNscore strictly on the 64 target anchors!
        anc_dk = {}
        with ProcessPoolExecutor(max_workers=8) as ex:
            for s, v, c in ex.map(_dock_cnn, [(tgt, s) for s in sub64_smis]):
                if v is not None:
                    anc_dk[s] = (v, c)

        v64 = np.array([anc_dk.get(s, (-6.5, 0.35))[0] for s in sub64_smis], dtype=np.float64)
        c64 = np.array([anc_dk.get(s, (-6.5, 0.35))[1] for s in sub64_smis], dtype=np.float64)
        p64 = px_data[tgt]["px_c"][sub64]
        q64 = np.array([float(QED.qed(Chem.MolFromSmiles(s))) for s in sub64_smis], dtype=np.float64)
        sa64 = np.array([float(sascorer.calculateScore(Chem.MolFromSmiles(s))) for s in sub64_smis], dtype=np.float64)

        y64_raw = logprod_zbz(p64, v64, c64, q64, sa64)
        y64 = torch.tensor((y64_raw - y64_raw.mean()) / (y64_raw.std() + 1e-8), dtype=torch.float32)

        Xs = px_data[tgt]["X"][sub64]
        Us = F.normalize((((Xs - Xs.mean(0, keepdim=True)).to(maps.DT) - st_u.mu) @ W_u).float(), dim=1)
        gp64 = DifferentiableRBFGP(Us, y64)
        top16 = torch.topk(y64, 16).indices
        torch.manual_seed(17)
        U_opt = optimize_gp_points(Us, gp64, Us[top16] + 0.05 * torch.randn_like(Us[top16]), n_steps=80, lr=0.04, beta=0.45, split_d=None)
        M_res = maps.fit_ridge(Us, Y_all[sub64] - M_univ(Us).float())
        Z_hat = M_univ(U_opt).float() + M_res(U_opt).float()
        Z_hat = Z_hat * (tn / (Z_hat.norm(dim=1, keepdim=True) + 1e-8))

        excl = set(sub64_smis)
        z_std = float(Y_all[sub64].std().item())
        torch.manual_seed(42)
        batches = [Z_hat]
        for sig, reps in [(0.15, 4), (0.30, 6), (0.45, 6)]:
            for _ in range(reps):
                Zp = Z_hat + sig * z_std * torch.randn_like(Z_hat)
                Zp = Zp * (tn / (Zp.norm(dim=1, keepdim=True) + 1e-8))
                batches.append(Zp)
        raw_dec = decode_coati_batch(enc, tok, torch.cat(batches, dim=0), device="cpu", batch_size=64, inv_temp=1.8, k=1, noise_scale=0.0)
        seen, clean_cands = set(), []
        for s in raw_dec:
            if not s: continue
            m = Chem.MolFromSmiles(s)
            if m is None: continue
            can = Chem.MolToSmiles(m, canonical=True, isomericSmiles=False)
            if can in excl or can in seen: continue
            if not is_hygiene_clean(m, pcat, bcat): continue
            seen.add(can); clean_cands.append(can)
            if len(clean_cands) >= 60: break

        cand_dk = {}
        with ProcessPoolExecutor(max_workers=8) as ex:
            for s, v, c in ex.map(_dock_cnn, [(tgt, s) for s in clean_cands]):
                if v is not None:
                    cand_dk[s] = (v, c)

        scored = []
        for s in clean_cands:
            if s not in cand_dk: continue
            v, c = cand_dk[s]
            m = Chem.MolFromSmiles(s)
            q = float(QED.qed(m)); sa = float(sascorer.calculateScore(m)); mw = float(Descriptors.MolWt(m))
            p_v = float(sig_np((-v - 7.5) / 1.5))
            p_c = max(0.05, min(0.995, c))
            p_q = max(0.10, min(0.995, q))
            p_sa = float(sig_np((3.5 - sa) / 0.6))
            lp_sc = 1.15 * math.log(p_v) + 1.40 * math.log(p_c) + 0.50 * math.log(p_q) + 0.35 * math.log(p_sa)
            scored.append({
                "arm": "LOPO_N64_LogProd_PX_Vina_CNN", "smiles": s,
                "vina": round(v, 3), "cnn_score": round(c, 3),
                "qed": round(q, 3), "sa": round(sa, 2), "mw": round(mw, 1),
                "pains_free": True, "brenk_free": True, "pains_brenk_free": True, "hygiene_strict": True,
                "rank_sc": round(lp_sc, 3),
            })
        scored.sort(key=lambda x: -x["rank_sc"])
        picked, pfps = [], []
        for r in scored:
            fp = mfg.GetFingerprint(Chem.MolFromSmiles(r["smiles"]))
            if all(DataStructs.TanimotoSimilarity(fp, pf) < 0.72 for pf in pfps):
                picked.append(r); pfps.append(fp)
            if len(picked) == 5: break
        for j, r in enumerate(picked):
            r["label"] = f"lopo64lpcnn_{tgt}_{j}"
        p_out = ROOT / f"data/boltz_panel_lopo64_logprod_cnn_{tgt}.json"
        p_out.write_text(json.dumps(picked, indent=2) + "\n")
        print(f"[{tgt.upper():4s} LOPO64-LogProd-CNN] anc_CNN={c64.mean():.3f} | pool={len(clean_cands)} -> top5 Vina={np.mean([r['vina'] for r in picked]):+.2f} CNN={np.mean([r['cnn_score'] for r in picked]):.3f} QED={np.mean([r['qed'] for r in picked]):.3f} SA={np.mean([r['sa'] for r in picked]):.2f} ({time.time()-tt0:.0f}s)", flush=True)

    print(f"ALL 6 TARGETS DONE in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()

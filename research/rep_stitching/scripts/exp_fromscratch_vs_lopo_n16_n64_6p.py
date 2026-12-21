"""Phase 10U — Strictly Matched-Budget Causal Transfer Ablation on Real Boltz-2 (6 DBMol Targets):
Directly isolates the REAL 3D binding benefit of our Cross-Protein Universal LOPO Bridge at
ultra-low target compute (N=16 ~ 35s GPU and N=64 ~ 2.5 min GPU) by running the EXACT MATCHED
From-Scratch (No-LOPO) controls on the EXACT SAME 16 and 64 target anchors across all 6 targets:
  - FromScratch_N16_NoLOPO  vs already-scored LOPO_UltraLow_N16_96xCheaper (boltz2_causal_factorial_{t}.json)
  - FromScratch_N64_NoLOPO  vs already-scored LOPO_UnivPlusRes64_N64GP    (boltz2_lopo_zeroshot_{t}.json)

Identical anchor indices (rng=RandomState(17)), identical GP-UCB target objective, identical
COATI 142M LC16 PAINS+Brenk-free decoding, identical blind Vina+QED-SA candidate selection!
The ONLY variable changed is removing the 5-protein Universal LOPO Bridge!
Also logs exact CPU R@1 / FVE on the 512 unseen test mols for From-Scratch vs Universal LOPO at N=16 and N=64.
"""
import json, sys, time, types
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
from exp_coati_r2_medchem_clean import build_cats, encode_coati_safe
from exp_folding_vs_vina_causal_ablation_6p import _dock_vina
from exp_nonvae_coati_single_6p import decode_coati_lc16_clean
from exp_zero_shot_lopo_universal_bridge import fast_primal_ridge
from ks import maps
from pilot12_boltz2_multimodel_cpu import build_views, eval_pred
from exp_coati_denovo_pilot import optimize_gp_points
from pilot4_boltz2_guided_embed_opt import DifferentiableRBFGP

RDLogger.DisableLog("rdApp.*")
ROOT = Path("/work3/s224177/stitching_mol_20261219")
STD6 = ["brd4", "2p15", "3zme", "4zzn", "2iok", "3a2i"]


def zs(a):
    a = np.asarray(a, dtype=np.float64)
    return (a - a.mean()) / (a.std() + 1e-8)


def main():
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

    cpu_summary = {}
    for tgt in STD6:
        pm = np.load(ROOT / f"data/protenix_base_{tgt}_main.npz")
        pn = np.load(ROOT / f"data/protenix_base_{tgt}_noise2.npz")
        ok = pm["ok"][:n_mols].copy() & ok_coati
        tr = np.array([i for i in range(1536) if ok[i]])
        te = np.array([i for i in range(1536, n_mols) if ok[i]])
        X, _, _, _ = build_views(pm, pn, n_mols, tr, ok)
        X = X.float()
        px_c = np.asarray(pm["contact_prob"][:n_mols], dtype=np.float64)
        vina_rows = {r["idx"]: r for r in json.loads((ROOT / f"data/pilot1_vina_{tgt}.json").read_text())}
        vina = np.array([float(vina_rows[i]["vina"]) if i in vina_rows and vina_rows[i].get("ok") else 0.0 for i in range(n_mols)])

        panel = []
        cpu_summary[tgt] = {}
        for n_anc, arm_lbl in [(16, "FromScratch_N16_NoLOPO"), (64, "FromScratch_N64_NoLOPO")]:
            rng = np.random.RandomState(17)
            sub = np.sort(rng.choice(tr, size=n_anc, replace=False))
            Xs = X[sub]
            mu_s = Xs.mean(0, keepdim=True)
            # From-scratch centered + L2 normalized representation (ZERO cross-protein whitener or bridge!)
            Us = F.normalize(Xs - mu_s, dim=1)
            U_te = F.normalize(X[te] - mu_s, dim=1)
            M_fs = maps.fit_ridge(Us, Y_all[sub])
            ev = eval_pred(M_fs(U_te).float(), Y_all[te])
            cpu_summary[tgt][arm_lbl] = {"r1": round(ev["r1"], 2), "fve": round(ev["fve"], 4)}

            y_sub = torch.tensor(
                0.35 * zs(px_c[sub]) - 0.70 * zs(vina[sub])
                + 0.25 * zs([float(mols[int(i)]["qed"]) for i in sub])
                - 0.25 * np.abs(np.array([float(mols[int(i)]["heavy_atoms"]) for i in sub]) - 27.0) / 6.0,
                dtype=torch.float32,
            )
            gp = DifferentiableRBFGP(Us, y_sub)
            top_k = torch.topk(y_sub, min(16, n_anc)).indices
            torch.manual_seed(17)
            U_opt = optimize_gp_points(Us, gp, Us[top_k] + 0.05 * torch.randn_like(Us[top_k]), n_steps=80, lr=0.04, beta=0.45, split_d=None)
            Z_hat = M_fs(U_opt).float()
            Z_hat = Z_hat * (tn / (Z_hat.norm(dim=1, keepdim=True) + 1e-8))

            excl = set(all_smis[int(i)] for i in sub)
            smis_c = decode_coati_lc16_clean(enc, tok, Z_hat, excl, pcat, bcat, n_stoch=16)
            dk = {}
            with ProcessPoolExecutor(max_workers=8) as ex:
                for s, v in ex.map(_dock_vina, [(tgt, s) for s in smis_c]):
                    if v is not None: dk[s] = v
            rows_a = []
            for s in smis_c:
                if s not in dk: continue
                m = Chem.MolFromSmiles(s)
                q = float(QED.qed(m)); sa = float(sascorer.calculateScore(m)); mw = float(Descriptors.MolWt(m))
                v = float(dk[s])
                rows_a.append({
                    "arm": arm_lbl, "smiles": s, "vina": round(v, 3),
                    "qed": round(q, 3), "sa": round(sa, 2), "mw": round(mw, 1),
                    "pains_free": True, "brenk_free": True, "pains_brenk_free": True,
                    "rank_sc": round(-v + 1.5 * q - 0.35 * sa, 3),
                })
            rows_a.sort(key=lambda x: -x["rank_sc"])
            picked, pfps = [], []
            for r in rows_a:
                fp = mfg.GetFingerprint(Chem.MolFromSmiles(r["smiles"]))
                if all(DataStructs.TanimotoSimilarity(fp, pf) < 0.72 for pf in pfps):
                    picked.append(r); pfps.append(fp)
                if len(picked) == 5: break
            for j, r in enumerate(picked):
                r["label"] = f"fs_{tgt}_n{n_anc}_{j}"
            panel.extend(picked)
            print(f"[{tgt.upper():4s} {arm_lbl:22s}] R@1={ev['r1']:5.1f}% FVE={ev['fve']:+.3f} | decoded={len(smis_c):3d} -> top5 Vina={np.mean([r['vina'] for r in picked]):+.2f}", flush=True)

        p_out = ROOT / f"data/boltz_panel_fromscratch_n16_n64_{tgt}.json"
        p_out.write_text(json.dumps(panel, indent=2) + "\n")

    res_out = ROOT / "results/exp_fromscratch_vs_lopo_n16_n64_cpu.json"
    res_out.write_text(json.dumps({"per_target": cpu_summary, "elapsed_s": round(time.time() - t0, 1)}, indent=2) + "\n")
    print(f"DONE all 6 targets in {time.time()-t0:.1f}s -> {res_out}", flush=True)


if __name__ == "__main__":
    main()

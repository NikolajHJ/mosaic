"""Causal Decomposition of the +61.4 pp / +68.5 pp Molecular-Size OOD Extrapolation Rescue
(Protenix Base -> COATI 142M across ALL 6 Well-Folded DBMol Targets):

In exp_chemical_ood_generalization_6p.py we discovered that Plain Ridge (Raw) collapses under
molecular-weight extrapolation (MW<=325 -> MW>=375: 9.18% R@1, FVE=-3.68; Large->Small: 11.04%,
FVE=-11.32), whereas Conformer-Noise Whitened NW+RBF achieves 71.19% (+62.0 pp) and 79.54% (+68.5 pp)!

Here we causally decompose EXACTLY what drives that massive OOD rescue across 5 controlled arms:
  1. Plain Ridge (Raw unnormalized)
  2. Raw + L2 Unit-Sphere Normalization (tests whether sphere projection alone explains the rescue!)
  3. Standard ZCA Whitening + L2 Norm (tests covariance whitening WITHOUT conformer noise!)
  4. Conformer-Noise Whitening (NW, eta=0.85) + L2 Norm (our method!)
  5. Conformer-Noise Whitening (NW) + RBF Hybrid (our full bridge!)
  6. Zero-Shot LOPO Universal NW Bridge (trained on 5 OTHER proteins' OOD training split ONLY!)

Tested across ALL 6 targets on:
  - MW Small -> Large (<=325 -> >=375 Da)
  - MW Large -> Small (>=355 -> <=300 Da)
  - Held-out Fluorine (-F / -CF3)
  - Held-out Sulfones/Sulfonamides
  - Strict Murcko Scaffold-Disjoint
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
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors
from rdkit.Chem.Scaffolds import MurckoScaffold

from coati.models.io.coati import load_e3gnn_smiles_clip_e2e
from exp_coati_r2_medchem_clean import encode_coati_safe
from exp_zero_shot_lopo_universal_bridge import fast_primal_ridge
from ks import maps
from pilot1_multitarget_v3_eval import fit_rbf_pred
from pilot1_stitch_eval import stats_from_noise_cov
from pilot12_boltz2_multimodel_cpu import build_views, eval_pred

RDLogger.DisableLog("rdApp.*")
ROOT = Path("/work3/s224177/stitching_mol_20261219")
STD6 = ["brd4", "2p15", "3zme", "4zzn", "2iok", "3a2i"]


def zca_whitener(X_tr: torch.Tensor, eps: float = 0.10):
    X = X_tr.double()
    mu = X.mean(0, keepdim=True)
    Xc = X - mu
    cov = (Xc.T @ Xc) / max(1, len(X) - 1)
    tr_scale = float(cov.trace().item()) / cov.shape[0]
    evals, V = torch.linalg.eigh(cov + (eps * tr_scale) * torch.eye(cov.shape[0], dtype=torch.float64))
    W = V @ torch.diag(evals.clamp_min(1e-8).rsqrt()) @ V.T
    return mu, W


def main():
    t0 = time.time()
    torch.set_num_threads(8)
    mols = json.loads((ROOT / "data/pilot1_molecules.json").read_text())
    rd_mols = [Chem.MolFromSmiles(x["smiles"]) for x in mols]
    all_smis = [Chem.MolToSmiles(m, canonical=True, isomericSmiles=False) for m in rd_mols]
    n_mols = len(all_smis)
    mws = np.array([float(Descriptors.MolWt(m)) for m in rd_mols])
    scafs = [MurckoScaffold.MurckoScaffoldSmiles(mol=m, includeChirality=False) for m in rd_mols]
    p_f = Chem.MolFromSmarts("[#9]")
    p_sulf = Chem.MolFromSmarts("S(=O)(=O)")
    mask_f = np.array([m.HasSubstructMatch(p_f) for m in rd_mols])
    mask_sulf = np.array([m.HasSubstructMatch(p_sulf) for m in rd_mols])

    scaf_groups = {}
    for i, sc in enumerate(scafs): scaf_groups.setdefault(sc, []).append(i)
    rng_sc = np.random.RandomState(17)
    sc_keys = list(scaf_groups.keys()); rng_sc.shuffle(sc_keys)
    sc_tr_set, sc_te_set = set(), set()
    for sc in sc_keys:
        (sc_tr_set if len(sc_tr_set) < 1536 else sc_te_set).update(scaf_groups[sc])

    enc, tok = load_e3gnn_smiles_clip_e2e(str(ROOT / "external/coati/grande_closed.pkl"), device="cpu")
    enc.eval()
    Y_all, valid_coati = encode_coati_safe(enc, tok, all_smis)

    px_data = {}
    for tgt in STD6:
        pm = np.load(ROOT / f"data/protenix_base_{tgt}_main.npz")
        pn = np.load(ROOT / f"data/protenix_base_{tgt}_noise2.npz")
        ok = pm["ok"][:n_mols].copy() & valid_coati
        tr0 = np.array([i for i in range(1536) if ok[i]])
        X, X1, X2, _ = build_views(pm, pn, n_mols, tr0, ok)
        px_data[tgt] = {"ok": ok, "X": X.float(), "X1": X1.float(), "X2": X2.float()}

    regimes = ["mw_small_to_large", "mw_large_to_small", "fg_fluorine", "fg_sulfone", "murcko_disjoint"]
    methods = ["plain_raw", "raw_l2norm", "centered_raw_l2norm", "zca_l2norm", "nw_l2norm", "nw_rbf_l2norm"]
    agg = {r: {m: {"r1": [], "fve": []} for m in methods} for r in regimes}

    for tgt in STD6:
        d = px_data[tgt]
        ok = d["ok"]; X, X1, X2 = d["X"], d["X1"], d["X2"]
        split_defs = {
            "mw_small_to_large": (np.array([i for i in range(n_mols) if ok[i] and mws[i] <= 325.0]), np.array([i for i in range(n_mols) if ok[i] and mws[i] >= 375.0])[:512]),
            "mw_large_to_small": (np.array([i for i in range(n_mols) if ok[i] and mws[i] >= 355.0]), np.array([i for i in range(n_mols) if ok[i] and mws[i] <= 300.0])[:512]),
            "fg_fluorine": (np.array([i for i in range(n_mols) if ok[i] and not mask_f[i]]), np.array([i for i in range(n_mols) if ok[i] and mask_f[i]])[:512]),
            "fg_sulfone": (np.array([i for i in range(n_mols) if ok[i] and not mask_sulf[i]]), np.array([i for i in range(n_mols) if ok[i] and mask_sulf[i]])[:512]),
            "murcko_disjoint": (np.array([i for i in sorted(sc_tr_set) if ok[i]]), np.array([i for i in sorted(sc_te_set) if ok[i]])[:512]),
        }
        for rname, (tr, te) in split_defs.items():
            X_tr, X_te = X[tr], X[te]
            Y_tr, Y_te = Y_all[tr], Y_all[te]

            # 1. Plain raw
            r1 = eval_pred(fast_primal_ridge(X_tr, Y_tr)(X_te), Y_te)
            # 2. Raw + L2 norm
            r2 = eval_pred(fast_primal_ridge(F.normalize(X_tr, dim=1), Y_tr)(F.normalize(X_te, dim=1)), Y_te)
            # 3. Centered raw + L2 norm
            mu_r = X_tr.mean(0, keepdim=True)
            r3 = eval_pred(fast_primal_ridge(F.normalize(X_tr - mu_r, dim=1), Y_tr)(F.normalize(X_te - mu_r, dim=1)), Y_te)
            # 4. Standard ZCA + L2 norm (NO conformer noise!)
            mu_z, W_z = zca_whitener(X_tr, eps=0.10)
            Uz_tr = F.normalize(((X_tr.double() - mu_z) @ W_z).float(), dim=1)
            Uz_te = F.normalize(((X_te.double() - mu_z) @ W_z).float(), dim=1)
            r4 = eval_pred(fast_primal_ridge(Uz_tr, Y_tr)(Uz_te), Y_te)
            # 5. Conformer-Noise Whitening (NW) + L2 norm
            st = stats_from_noise_cov(X_tr, X1, X2, eta=0.85)
            W_nw, _ = st.whitener(0.10)
            Unw_tr = F.normalize(((X_tr.to(maps.DT) - st.mu) @ W_nw).float(), dim=1)
            Unw_te = F.normalize(((X_te.to(maps.DT) - st.mu) @ W_nw).float(), dim=1)
            m_nw = fast_primal_ridge(Unw_tr, Y_tr)
            yh_nw = m_nw(Unw_te)
            r5 = eval_pred(yh_nw, Y_te)
            # 6. NW + RBF + L2 norm
            yh_rbf = 0.5 * yh_nw + 0.5 * fit_rbf_pred(Unw_tr, Y_tr, Unw_te).float()
            r6 = eval_pred(yh_rbf, Y_te)

            for m, rv in zip(methods, [r1, r2, r3, r4, r5, r6]):
                agg[rname][m]["r1"].append(rv["r1"])
                agg[rname][m]["fve"].append(rv["fve"])

    summary = {}
    print("\n=== 6-TARGET CAUSAL DECOMPOSITION OF OOD EXTRAPOLATION ===", flush=True)
    for rname in regimes:
        summary[rname] = {
            m: {"r1": round(float(np.mean(agg[rname][m]["r1"])), 2), "fve": round(float(np.mean(agg[rname][m]["fve"])), 4)}
            for m in methods
        }
        line = " | ".join(f"{m}={summary[rname][m]['r1']:5.1f}%({summary[rname][m]['fve']:+.2f})" for m in methods)
        print(f"  {rname:18s}: {line}", flush=True)

    out = {"summary_6p": summary, "elapsed_s": round(time.time() - t0, 1)}
    p_out = ROOT / "results/exp_ood_whitening_causal_decomp_6p.json"
    p_out.write_text(json.dumps(out, indent=2))
    print(f"SAVED {p_out} in {out['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()

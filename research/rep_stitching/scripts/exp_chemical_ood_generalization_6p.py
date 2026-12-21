"""Frontier J — Extreme Out-of-Distribution (OOD) Chemical Extrapolation & Functional-Group Generalization
across ALL 6 Well-Folded DBMol Targets (BRD4, 2P15, 3ZME, 4ZZN, 2IOK, 3A2I; Protenix Base -> COATI 142M):

Directly answers the critical generalization question:
  "Does representation stitching only interpolate between chemically similar anchors, or does it
   extrapolate cleanly to completely unseen Bemis-Murcko scaffolds, extreme low-Tanimoto (<0.20)
   molecules, unseen molecular-weight regimes, AND completely held-out functional groups?"

Evaluates 5 bridges head-to-head across 4 strict OOD chemical regimes (6-target means):
  Bridges:
    1. Plain Ridge (Raw Protenix)
    2. NW-BlockRidge (Linear, Conformer Noise-Whitened)
    3. NW-BlockRidge + RBF (Linear + Local Kernel Hybrid)
    4. Residual MLP (Nonlinear Neural Bridge)
    5. Zero-Shot LOPO Universal Bridge (NW Linear trained on 5 OTHER proteins + k=32 recentering!)

  OOD Regimes:
    A. Tanimoto-Dissimilarity Stratified Unseen Test (512 test mols binned by max Morgan Tanimoto to 1,536 train):
       bins: <0.22 (extreme OOD!), 0.22-0.28, 0.28-0.35, >=0.35
    B. Strict Bemis-Murcko Scaffold-Disjoint Split (0% shared scaffolds between train & test!)
    C. Molecular-Weight Extrapolation Split:
       - Small -> Large: Train ONLY on fragments/small mols (MW <= 325 Da), test strictly on MW >= 375 Da!
       - Large -> Small: Train ONLY on large ligands (MW >= 355 Da), test strictly on MW <= 300 Da!
    D. Unseen Functional-Group Extrapolation (hold out ALL molecules carrying that functional group from training!):
       - Held-out Fluorinated molecules (organic -F / -CF3)
       - Held-out Sulfonamides / Sulfones (S(=O)=O)
       - Held-out Bicyclic Heteroaromatics (Indole / Quinoline / Benzimidazole SMARTS)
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
import torch.nn as nn
import torch.nn.functional as F
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import Descriptors, rdFingerprintGenerator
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


def fit_res_mlp(X_tr, Y_tr, X_te, epochs=180, lr=2e-3):
    torch.manual_seed(17)
    d_in, d_out = X_tr.shape[1], Y_tr.shape[1]
    mu_y = Y_tr.mean(0, keepdim=True)
    Yc = Y_tr - mu_y
    net = nn.Sequential(
        nn.Linear(d_in, 512), nn.LayerNorm(512), nn.GELU(), nn.Dropout(0.15),
        nn.Linear(512, 512), nn.LayerNorm(512), nn.GELU(), nn.Dropout(0.15),
        nn.Linear(512, d_out),
    )
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-2)
    net.train()
    n = len(X_tr)
    bs = min(256, n)
    for _ in range(epochs):
        perm = torch.randperm(n)
        for i in range(0, n, bs):
            idx = perm[i:i+bs]
            loss = F.mse_loss(net(X_tr[idx]), Yc[idx])
            opt.zero_grad(); loss.backward(); opt.step()
    net.eval()
    with torch.no_grad():
        return (net(X_te) + mu_y).float()


def eval_split(X_raw, X1, X2, Y, tr_idx, te_idx, lopo_fn=None):
    # Strictly fit whitener on tr_idx only!
    st = stats_from_noise_cov(X_raw[tr_idx], X1, X2, eta=0.85)
    W, _ = st.whitener(0.10)
    U_tr = F.normalize(((X_raw[tr_idx].to(maps.DT) - st.mu) @ W).float(), dim=1)
    U_te = F.normalize(((X_raw[te_idx].to(maps.DT) - st.mu) @ W).float(), dim=1)
    Y_tr, Y_te = Y[tr_idx], Y[te_idx]

    yh_raw = fast_primal_ridge(X_raw[tr_idx], Y_tr)(X_raw[te_idx])
    m_nw = fast_primal_ridge(U_tr, Y_tr)
    yh_nw = m_nw(U_te)
    yh_rbf = 0.5 * yh_nw + 0.5 * fit_rbf_pred(U_tr, Y_tr, U_te).float()
    yh_mlp = fit_res_mlp(U_tr, Y_tr, U_te)

    res = {
        "n_tr": int(len(tr_idx)), "n_te": int(len(te_idx)),
        "plain_ridge_raw": eval_pred(yh_raw, Y_te),
        "nw_linear": eval_pred(yh_nw, Y_te),
        "nw_plus_rbf": eval_pred(yh_rbf, Y_te),
        "residual_mlp": eval_pred(yh_mlp, Y_te),
    }
    if lopo_fn is not None:
        res["lopo_zeroshot_nw"] = eval_pred(lopo_fn(X_raw[te_idx], X_raw[tr_idx]), Y_te)
    return res, yh_raw, yh_nw, yh_rbf, yh_mlp


def main():
    t0 = time.time()
    torch.set_num_threads(8)
    mfg = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)

    mols = json.loads((ROOT / "data/pilot1_molecules.json").read_text())
    rd_mols = [Chem.MolFromSmiles(x["smiles"]) for x in mols]
    all_smis = [Chem.MolToSmiles(m, canonical=True, isomericSmiles=False) for m in rd_mols]
    n_mols = len(all_smis)
    fps = [mfg.GetFingerprint(m) for m in rd_mols]
    mws = np.array([float(Descriptors.MolWt(m)) for m in rd_mols])
    scafs = [MurckoScaffold.MurckoScaffoldSmiles(mol=m, includeChirality=False) for m in rd_mols]

    # Functional-group masks across all 2,048 molecules
    p_f = Chem.MolFromSmarts("[#9]")
    p_sulf = Chem.MolFromSmarts("S(=O)(=O)")
    p_bicyc = Chem.MolFromSmarts("[a]1:[a]:[a]2:[a](:[a]:[a]:1):[n,o,s,a]:[a]:[a]:2")
    fg_masks = {
        "fluorine": np.array([m.HasSubstructMatch(p_f) for m in rd_mols]),
        "sulfone_sulfonamide": np.array([m.HasSubstructMatch(p_sulf) for m in rd_mols]),
        "fused_heteroaromatic": np.array([m.HasSubstructMatch(p_bicyc) for m in rd_mols]),
    }
    print("FG counts in 2,048 mols:", {k: int(v.sum()) for k, v in fg_masks.items()}, flush=True)
    print(f"MW distribution: <=325: {int((mws<=325).sum())}, >=375: {int((mws>=375).sum())}, >=355: {int((mws>=355).sum())}, <=300: {int((mws<=300).sum())}", flush=True)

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
        px_data[tgt] = {"ok": ok, "tr0": tr0, "X": X.float(), "X1": X1.float(), "X2": X2.float()}

    # Precompute Tanimoto distance of each test mol (1536..2047) to train (0..1535)
    tr_fps = fps[:1536]
    te_max_tan = np.array([max(DataStructs.BulkTanimotoSimilarity(fps[i], tr_fps)) for i in range(1536, n_mols)])
    print("Test512 max-Tan to Train1536 quantiles:", np.round(np.quantile(te_max_tan, [0.05, 0.25, 0.5, 0.75, 0.95]), 3).tolist(), flush=True)

    # Precompute strict Murcko scaffold-disjoint split (~1536 train / ~512 test with 0% shared scaffolds)
    scaf_groups = {}
    for i, sc in enumerate(scafs):
        scaf_groups.setdefault(sc, []).append(i)
    rng_sc = np.random.RandomState(17)
    sc_keys = list(scaf_groups.keys())
    rng_sc.shuffle(sc_keys)
    sc_tr_set, sc_te_set = set(), set()
    for sc in sc_keys:
        if len(sc_tr_set) < 1536:
            sc_tr_set.update(scaf_groups[sc])
        else:
            sc_te_set.update(scaf_groups[sc])

    out = {"targets": {}, "summary_6p": {}}
    regimes = ["murcko_disjoint", "mw_small_to_large", "mw_large_to_small", "fg_fluorine", "fg_sulfone_sulfonamide", "fg_fused_heteroaromatic"]
    tan_bins = [("<0.22", 0.0, 0.22), ("0.22-0.28", 0.22, 0.28), ("0.28-0.35", 0.28, 0.35), (">=0.35", 0.35, 1.01)]

    for tgt in STD6:
        d = px_data[tgt]
        ok = d["ok"]
        X, X1, X2 = d["X"], d["X1"], d["X2"]

        # Build 5-protein LOPO universal bridge (strictly on 5 OTHER proteins, mols 0..1535!)
        others = [o for o in STD6 if o != tgt]
        Xp_c = torch.cat([px_data[o]["X"][px_data[o]["tr0"]] - px_data[o]["X"][px_data[o]["tr0"]].mean(0, keepdim=True) for o in others], dim=0)
        X1p = torch.cat([px_data[o]["X1"] for o in others], dim=0)
        X2p = torch.cat([px_data[o]["X2"] for o in others], dim=0)
        Yp = torch.cat([Y_all[px_data[o]["tr0"]] for o in others], dim=0)
        st_u = stats_from_noise_cov(Xp_c, X1p, X2p, eta=0.85)
        Wu, _ = st_u.whitener(0.10)
        M_univ = fast_primal_ridge(F.normalize(((Xp_c.to(maps.DT) - st_u.mu) @ Wu).float(), dim=1), Yp)
        def lopo_pred(X_te_q, X_tr_ref):
            mu_r = X_tr_ref[:32].mean(0, keepdim=True)
            return M_univ(F.normalize((((X_te_q - mu_r).to(maps.DT) - st_u.mu) @ Wu).float(), dim=1)).float()

        t_res = {"tan_stratified": {}, "regimes": {}}

        # A. Tanimoto-Stratified OOD on standard 1536/512 split (retrieval within full 512 gallery!)
        tr_std = np.array([i for i in range(1536) if ok[i]])
        te_std = np.array([i for i in range(1536, n_mols) if ok[i]])
        _, yh_raw, yh_nw, yh_rbf, yh_mlp = eval_split(X, X1, X2, Y_all, tr_std, te_std, lopo_pred)
        yh_lopo = lopo_pred(X[te_std], X[tr_std])
        Y_te_std = Y_all[te_std]
        Y_te_n = F.normalize(Y_te_std, dim=1)
        te_tan_ok = np.array([te_max_tan[i - 1536] for i in te_std])
        for bname, lo, hi in tan_bins:
            mask = (te_tan_ok >= lo) & (te_tan_ok < hi)
            idx_b = np.where(mask)[0]
            b_ent = {"n": int(len(idx_b))}
            for mname, Yh in [("plain_ridge_raw", yh_raw), ("nw_linear", yh_nw), ("nw_plus_rbf", yh_rbf), ("residual_mlp", yh_mlp), ("lopo_zeroshot_nw", yh_lopo)]:
                # Exact top-1 retrieval against FULL 512-molecule gallery (harder than within-bin!)
                sim = F.normalize(Yh[idx_b], dim=1) @ Y_te_n.T
                top1 = sim.argmax(dim=1).numpy()
                r1 = 100.0 * float(np.mean(top1 == idx_b))
                cos = float(F.cosine_similarity(Yh[idx_b], Y_te_std[idx_b], dim=1).mean().item())
                b_ent[mname] = {"r1_vs_512": round(r1, 2), "cos": round(cos, 4)}
            t_res["tan_stratified"][bname] = b_ent

        # B, C, D: Strict OOD splits
        split_defs = {
            "murcko_disjoint": (np.array([i for i in sorted(sc_tr_set) if ok[i]]), np.array([i for i in sorted(sc_te_set) if ok[i]])),
            "mw_small_to_large": (np.array([i for i in range(n_mols) if ok[i] and mws[i] <= 325.0]), np.array([i for i in range(n_mols) if ok[i] and mws[i] >= 375.0])),
            "mw_large_to_small": (np.array([i for i in range(n_mols) if ok[i] and mws[i] >= 355.0]), np.array([i for i in range(n_mols) if ok[i] and mws[i] <= 300.0])),
            "fg_fluorine": (np.array([i for i in range(n_mols) if ok[i] and not fg_masks["fluorine"][i]]), np.array([i for i in range(n_mols) if ok[i] and fg_masks["fluorine"][i]])),
            "fg_sulfone_sulfonamide": (np.array([i for i in range(n_mols) if ok[i] and not fg_masks["sulfone_sulfonamide"][i]]), np.array([i for i in range(n_mols) if ok[i] and fg_masks["sulfone_sulfonamide"][i]])),
            "fg_fused_heteroaromatic": (np.array([i for i in range(n_mols) if ok[i] and not fg_masks["fused_heteroaromatic"][i]]), np.array([i for i in range(n_mols) if ok[i] and fg_masks["fused_heteroaromatic"][i]])),
        }
        for rname, (itr, ite) in split_defs.items():
            # Cap test set at 512 for apples-to-apples R@1 gallery size across all OOD splits!
            if len(ite) > 512:
                ite = ite[:512]
            res_r, *_ = eval_split(X, X1, X2, Y_all, itr, ite, lopo_fn=None)
            t_res["regimes"][rname] = res_r

        out["targets"][tgt] = t_res
        print(
            f"[OOD {tgt.upper():4s}] Tan<0.22(n={t_res['tan_stratified']['<0.22']['n']}): NW={t_res['tan_stratified']['<0.22']['nw_linear']['r1_vs_512']:.1f}% RBF={t_res['tan_stratified']['<0.22']['nw_plus_rbf']['r1_vs_512']:.1f}% MLP={t_res['tan_stratified']['<0.22']['residual_mlp']['r1_vs_512']:.1f}% LOPO={t_res['tan_stratified']['<0.22']['lopo_zeroshot_nw']['r1_vs_512']:.1f}% | "
            f"MW S->L: NW={t_res['regimes']['mw_small_to_large']['nw_linear']['r1']:.1f}% RBF={t_res['regimes']['mw_small_to_large']['nw_plus_rbf']['r1']:.1f}% MLP={t_res['regimes']['mw_small_to_large']['residual_mlp']['r1']:.1f}% | "
            f"HeldOut -F: NW={t_res['regimes']['fg_fluorine']['nw_linear']['r1']:.1f}% | Sulf: NW={t_res['regimes']['fg_sulfone_sulfonamide']['nw_linear']['r1']:.1f}%",
            flush=True,
        )

    # 6-Target Summary
    out["summary_6p"]["tan_stratified"] = {}
    for bname, _, _ in tan_bins:
        out["summary_6p"]["tan_stratified"][bname] = {
            m: round(float(np.mean([out["targets"][t]["tan_stratified"][bname][m]["r1_vs_512"] for t in STD6])), 2)
            for m in ["plain_ridge_raw", "nw_linear", "nw_plus_rbf", "residual_mlp", "lopo_zeroshot_nw"]
        }
    out["summary_6p"]["regimes"] = {}
    for rname in regimes:
        out["summary_6p"]["regimes"][rname] = {
            m: {
                "r1": round(float(np.mean([out["targets"][t]["regimes"][rname][m]["r1"] for t in STD6])), 2),
                "fve": round(float(np.mean([out["targets"][t]["regimes"][rname][m]["fve"] for t in STD6])), 4),
            }
            for m in ["plain_ridge_raw", "nw_linear", "nw_plus_rbf", "residual_mlp"]
        }
    out["elapsed_s"] = round(time.time() - t0, 1)
    p_out = ROOT / "results/exp_chemical_ood_generalization_6p.json"
    p_out.write_text(json.dumps(out, indent=2))
    print("\n=== 6-TARGET EXTREME CHEMICAL OOD EXTRAPOLATION SUMMARY ===", flush=True)
    print(json.dumps(out["summary_6p"], indent=2), flush=True)
    print(f"SAVED {p_out} in {out['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()

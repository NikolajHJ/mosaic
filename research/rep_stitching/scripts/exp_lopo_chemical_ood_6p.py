"""Frontier K — Simultaneous Double-OOD Generalization (Zero-Shot LOPO Unseen Protein
x Extreme Chemical OOD Extrapolation across ALL 6 Well-Folded DBMol Targets):

Tests whether our Universal Conformer-Noise-Whitened Bridge transfers ZERO-SHOT (N_paired = 0
on the held-out target protein!) while SIMULTANEOUSLY extrapolating to an unseen chemical regime:
  1. MW Small -> Large (train <= 325 Da on 5 OTHER proteins -> test >= 375 Da on 6th UNSEEN protein)
  2. MW Large -> Small (train >= 355 Da on 5 OTHER proteins -> test <= 300 Da on 6th UNSEEN protein)
  3. Held-out Fluorine (-F / -CF3 absent from all 5 training proteins -> test fluorinated on 6th)
  4. Held-out Sulfones/Sulfonamides (absent from all 5 training proteins -> test sulfonyl on 6th)
  5. Strict Murcko Scaffold-Disjoint (disjoint scaffolds on 5 training proteins -> unseen scaffolds on 6th)

Strict zero-leakage protocol:
  - Target-protein unlabeled recentering (`k = 32` passes) uses ONLY molecules from the TRAINING
    chemical regime (`tr_tgt`) — NEVER touching any test-regime OOD molecule!
  - Compares:
      * lopo_plain_raw            : 5-protein LOPO Plain Ridge (raw, k=0)
      * lopo_centered_raw_l2_r32  : 5-protein LOPO Centered Raw + L2 (UnlabRecenter32, no whitening)
      * lopo_zca_l2_r32           : 5-protein LOPO Standard ZCA + L2 (UnlabRecenter32, NO conformer noise)
      * lopo_nw_l2_k0             : 5-protein LOPO NW + L2 (ZERO target passes, k=0)
      * lopo_nw_l2_r32            : 5-protein LOPO NW + L2 (UnlabRecenter32, 32 unlabeled target passes)
      * lopo_nw_rbf_r32           : 5-protein LOPO NW + RBF + L2 (UnlabRecenter32)
      * in_protein_nw_rbf         : Same-protein NW + RBF ceiling (full N_tr paired on target protein)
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
from exp_ood_whitening_causal_decomp_6p import zca_whitener
from exp_zero_shot_lopo_universal_bridge import fast_primal_ridge
from ks import maps
from pilot1_multitarget_v3_eval import fit_rbf_pred
from pilot1_stitch_eval import stats_from_noise_cov
from pilot12_boltz2_multimodel_cpu import build_views, eval_pred

RDLogger.DisableLog("rdApp.*")
ROOT = Path("/work3/s224177/stitching_mol_20261219")
STD6 = ["brd4", "2p15", "3zme", "4zzn", "2iok", "3a2i"]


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
    for i, sc in enumerate(scafs):
        scaf_groups.setdefault(sc, []).append(i)
    rng_sc = np.random.RandomState(17)
    sc_keys = list(scaf_groups.keys())
    rng_sc.shuffle(sc_keys)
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

    # Global chemical regime index masks (identical across all proteins!)
    regime_masks = {
        "mw_small_to_large": (mws <= 325.0, mws >= 375.0),
        "mw_large_to_small": (mws >= 355.0, mws <= 300.0),
        "fg_fluorine": (~mask_f, mask_f),
        "fg_sulfone": (~mask_sulf, mask_sulf),
        "murcko_disjoint": (
            np.array([i in sc_tr_set for i in range(n_mols)]),
            np.array([i in sc_te_set for i in range(n_mols)]),
        ),
    }

    regimes = list(regime_masks.keys())
    methods = [
        "lopo_plain_raw",
        "lopo_centered_raw_l2_r32",
        "lopo_zca_l2_r32",
        "lopo_nw_l2_k0",
        "lopo_nw_l2_r32",
        "lopo_nw_rbf_r32",
        "in_protein_nw_rbf",
    ]
    per_target = {r: {t: {} for t in STD6} for r in regimes}
    agg = {r: {m: {"r1": [], "fve": []} for m in methods} for r in regimes}

    for rname in regimes:
        m_tr, m_te = regime_masks[rname]
        print(f"\n--- Regime: {rname} ---", flush=True)
        for tgt in STD6:
            srcs = [s for s in STD6 if s != tgt]
            ok_t = px_data[tgt]["ok"]
            tr_t = np.array([i for i in range(n_mols) if ok_t[i] and m_tr[i]])
            te_t = np.array([i for i in range(n_mols) if ok_t[i] and m_te[i]])[:512]
            # Strictly leak-free 32 unlabeled target molecules drawn ONLY from training chemical regime!
            rng_u = np.random.RandomState(42)
            unlab_idx = rng_u.choice(tr_t, size=min(32, len(tr_t)), replace=False)

            X_t_tr = px_data[tgt]["X"][tr_t]
            X_t_te = px_data[tgt]["X"][te_t]
            X_t_u32 = px_data[tgt]["X"][unlab_idx]
            Y_t_tr = Y_all[tr_t]
            Y_t_te = Y_all[te_t]

            # Build pooled 5-source-protein training matrices (STRICTLY training chemical regime only!)
            # Average across the 5 source proteins per molecule so bridge learns pocket-invariant chemistry cleanly
            # AND stack individual protein embeddings so whitening captures cross-protein + conformer structure!
            X_src_raw_list, X_src_cent_list, Y_src_list = [], [], []
            X1_src_list, X2_src_list = [], []
            for s in srcs:
                ok_s = px_data[s]["ok"]
                tr_s = np.array([i for i in range(n_mols) if ok_s[i] and m_tr[i]])
                Xs = px_data[s]["X"][tr_s]
                mu_s = Xs.mean(0, keepdim=True)
                X_src_raw_list.append(Xs)
                X_src_cent_list.append(Xs - mu_s)
                Y_src_list.append(Y_all[tr_s])
                # Conformer noise pairs from source protein
                X1_src_list.append(px_data[s]["X1"])
                X2_src_list.append(px_data[s]["X2"])

            # For fast, balanced LOPO bridge fitting (and RBF kernel size), build per-source-protein centered embeddings
            # and also the 5-protein molecule-mean representation (for clean RBF anchor support!)
            common_tr = np.array([i for i in range(n_mols) if m_tr[i] and all(px_data[s]["ok"][i] for s in srcs)])
            X_src_stack = torch.cat(X_src_raw_list, dim=0)
            X_src_cstack = torch.cat(X_src_cent_list, dim=0)
            Y_src_stack = torch.cat(Y_src_list, dim=0)
            X1_pool = torch.cat(X1_src_list, dim=0)
            X2_pool = torch.cat(X2_src_list, dim=0)

            # 1. LOPO Plain Raw (k=0)
            m1 = fast_primal_ridge(X_src_stack, Y_src_stack)
            r1 = eval_pred(m1(X_t_te), Y_t_te)

            # 2. LOPO Centered Raw + L2 (UnlabRecenter32)
            mu_u32 = X_t_u32.mean(0, keepdim=True)
            U2_tr = F.normalize(X_src_cstack, dim=1)
            U2_te = F.normalize(X_t_te - mu_u32, dim=1)
            r2 = eval_pred(fast_primal_ridge(U2_tr, Y_src_stack)(U2_te), Y_t_te)

            # 3. LOPO Standard ZCA + L2 (UnlabRecenter32, NO conformer noise!)
            _, W_z = zca_whitener(X_src_cstack, eps=0.10)
            U3_tr = F.normalize((X_src_cstack.double() @ W_z).float(), dim=1)
            U3_te = F.normalize(((X_t_te - mu_u32).double() @ W_z).float(), dim=1)
            r3 = eval_pred(fast_primal_ridge(U3_tr, Y_src_stack)(U3_te), Y_t_te)

            # 4 & 5. LOPO Conformer-Noise Whitening (NW) + L2: k=0 vs UnlabRecenter32
            st_pool = stats_from_noise_cov(X_src_cstack, X1_pool, X2_pool, eta=0.85)
            W_nw_pool, _ = st_pool.whitener(0.10)
            # For k=0, subtract global source mean (no target protein passes!)
            mu_src_global = X_src_stack.mean(0, keepdim=True)
            U4_tr_raw = F.normalize(((X_src_stack.to(maps.DT) - mu_src_global.to(maps.DT)) @ W_nw_pool).float(), dim=1)
            U4_te_k0 = F.normalize(((X_t_te.to(maps.DT) - mu_src_global.to(maps.DT)) @ W_nw_pool).float(), dim=1)
            r4 = eval_pred(fast_primal_ridge(U4_tr_raw, Y_src_stack)(U4_te_k0), Y_t_te)

            # UnlabRecenter32: each source protein centered by its own mean; target centered by 32 train-regime passes!
            U5_tr = F.normalize((X_src_cstack.to(maps.DT) @ W_nw_pool).float(), dim=1)
            U5_te = F.normalize(((X_t_te - mu_u32).to(maps.DT) @ W_nw_pool).float(), dim=1)
            m5 = fast_primal_ridge(U5_tr, Y_src_stack)
            yh5 = m5(U5_te)
            r5 = eval_pred(yh5, Y_t_te)

            # 6. LOPO NW + RBF + L2 (UnlabRecenter32) — fit RBF on 5-protein averaged embeddings of common_tr (~1000 mols)
            U_mean_list = []
            for s in srcs:
                Xs_c = px_data[s]["X"][common_tr] - px_data[s]["X"][common_tr].mean(0, keepdim=True)
                U_mean_list.append(F.normalize((Xs_c.to(maps.DT) @ W_nw_pool).float(), dim=1))
            U_mean_tr = F.normalize(torch.stack(U_mean_list, dim=0).mean(dim=0), dim=1)
            yh6 = 0.5 * yh5 + 0.5 * fit_rbf_pred(U_mean_tr, Y_all[common_tr], U5_te).float()
            r6 = eval_pred(yh6, Y_t_te)

            # 7. Same-protein in-protein NW + RBF ceiling (paired anchors on target protein!)
            st_in = stats_from_noise_cov(X_t_tr, px_data[tgt]["X1"], px_data[tgt]["X2"], eta=0.85)
            W_in, _ = st_in.whitener(0.10)
            Uin_tr = F.normalize(((X_t_tr.to(maps.DT) - st_in.mu) @ W_in).float(), dim=1)
            Uin_te = F.normalize(((X_t_te.to(maps.DT) - st_in.mu) @ W_in).float(), dim=1)
            yh_in = 0.5 * fast_primal_ridge(Uin_tr, Y_t_tr)(Uin_te) + 0.5 * fit_rbf_pred(Uin_tr, Y_t_tr, Uin_te).float()
            r7 = eval_pred(yh_in, Y_t_te)

            res_list = [r1, r2, r3, r4, r5, r6, r7]
            for m, rv in zip(methods, res_list):
                agg[rname][m]["r1"].append(rv["r1"])
                agg[rname][m]["fve"].append(rv["fve"])
                per_target[rname][tgt][m] = {"r1": round(rv["r1"], 2), "fve": round(rv["fve"], 4)}
            print(
                f"  {tgt:4s} (Ntr={len(tr_t)}, Nte={len(te_t)}): "
                f"raw={r1['r1']:5.1f}% | cent={r2['r1']:5.1f}% | zca={r3['r1']:5.1f}% | "
                f"nw_k0={r4['r1']:5.1f}% | nw_r32={r5['r1']:5.1f}% | nw_rbf_r32={r6['r1']:5.1f}% | in_prot={r7['r1']:5.1f}%",
                flush=True,
            )

    summary = {}
    print("\n=== 6-TARGET SIMULTANEOUS DOUBLE-OOD SUMMARY (UNSEEN PROTEIN x UNSEEN CHEMISTRY) ===", flush=True)
    for rname in regimes:
        summary[rname] = {}
        for m in methods:
            r1s = agg[rname][m]["r1"]
            fves = agg[rname][m]["fve"]
            summary[rname][m] = {
                "r1_mean": round(float(np.mean(r1s)), 2),
                "r1_sd": round(float(np.std(r1s)), 2),
                "fve_mean": round(float(np.mean(fves)), 4),
            }
        in_r1 = summary[rname]["in_protein_nw_rbf"]["r1_mean"]
        lopo_r1 = summary[rname]["lopo_nw_rbf_r32"]["r1_mean"]
        summary[rname]["double_ood_retention_pct"] = round(100.0 * lopo_r1 / max(1e-6, in_r1), 1)
        print(
            f"  {rname:18s}: raw={summary[rname]['lopo_plain_raw']['r1_mean']:5.1f}% | "
            f"cent_r32={summary[rname]['lopo_centered_raw_l2_r32']['r1_mean']:5.1f}% | "
            f"zca_r32={summary[rname]['lopo_zca_l2_r32']['r1_mean']:5.1f}% | "
            f"nw_k0={summary[rname]['lopo_nw_l2_k0']['r1_mean']:5.1f}% | "
            f"nw_r32={summary[rname]['lopo_nw_l2_r32']['r1_mean']:5.1f}% | "
            f"nw_rbf_r32={lopo_r1:5.1f}% (ret {summary[rname]['double_ood_retention_pct']:.1f}% of in-prot {in_r1:5.1f}%)",
            flush=True,
        )

    out = {"summary_6p": summary, "per_target": per_target, "elapsed_s": round(time.time() - t0, 1)}
    p_out = ROOT / "results/exp_lopo_chemical_ood_6p.json"
    p_out.write_text(json.dumps(out, indent=2))
    print(f"SAVED {p_out} in {out['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()

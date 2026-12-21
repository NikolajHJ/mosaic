"""6-Protein Strictly Zero-Boltz-2, 100% Non-VAE, 100% PAINS+Brenk-Free Single-Model Benchmark:
Frozen Protenix Base (ONLY — ZERO Boltz-2 trunk, ZERO Boltz-2 oracle!)
  -> Conditional Flow Matching vs NW-BlockRidge+RBF (NormFix) vs 50/50 Flow+NW Hybrid
  -> Frozen Published 142M COATI Transformer (ZERO custom VAE training!)
  -> Zero-cost PAINS+Brenk-free LC16 decoding + GNINA Vina/QED/SA blind selection (0% anchor memorization).

Directly apples-to-apples comparable to NF4 (custom VAE-v3-Broad) and the 17-bridge single-model benchmark
across all 6 standard-folding DBMol targets (BRD4, 2P15, 3ZME, 4ZZN, 2IOK, 3A2I)!
"""
import argparse, json, sys, time, types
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
from rdkit.Chem import Descriptors, FilterCatalog, QED, rdFingerprintGenerator
from rdkit.Contrib.SA_Score import sascorer

from coati.generative.coati_purifications import embed_smiles_batch
from coati.models.io.coati import load_e3gnn_smiles_clip_e2e
from dock_pilot1_vina import dock_one
from exp_coati_denovo_pilot import decode_coati_batch, optimize_gp_points
from exp_nonvae_flow_coati import fit_flow_bridge, sample_flow
from ks import maps
from pilot1_multitarget_v3_eval import fit_rbf_pred
from pilot1_stitch_eval import stats_from_noise_cov
from pilot12_boltz2_multimodel_cpu import build_views, eval_pred
from pilot4_boltz2_guided_embed_opt import DifferentiableRBFGP

RDLogger.DisableLog("rdApp.*")
ROOT = Path("/work3/s224177/stitching_mol_20261219")


def build_cats():
    p = FilterCatalog.FilterCatalogParams(); p.AddCatalog(FilterCatalog.FilterCatalogParams.FilterCatalogs.PAINS)
    b = FilterCatalog.FilterCatalogParams(); b.AddCatalog(FilterCatalog.FilterCatalogParams.FilterCatalogs.BRENK)
    return FilterCatalog.FilterCatalog(p), FilterCatalog.FilterCatalog(b)


def decode_coati_lc16_clean(enc, tok, Z_targets, exclude_smis, pcat, bcat, n_stoch=15):
    Z_t = Z_targets.float()
    greedy = decode_coati_batch(enc, tok, Z_t, device="cpu", batch_size=32, inv_temp=10.0, k=1, noise_scale=0.0)
    Z_rep = Z_t.repeat_interleave(n_stoch, dim=0)
    stoch = decode_coati_batch(enc, tok, Z_rep, device="cpu", batch_size=64, inv_temp=1.6, k=25, noise_scale=0.08)
    out = []
    seen = set(exclude_smis)
    for i in range(len(Z_t)):
        raw = [greedy[i]] + stoch[i * n_stoch : (i + 1) * n_stoch]
        cands = []
        for s in raw:
            if not s: continue
            m = Chem.MolFromSmiles(s)
            if m is None or len(Chem.GetMolFrags(m)) != 1: continue
            ha = m.GetNumHeavyAtoms()
            if not (16 <= ha <= 35): continue
            if pcat.HasMatch(m) or bcat.HasMatch(m): continue
            can = Chem.MolToSmiles(m, canonical=True, isomericSmiles=False)
            if can in seen: continue
            cands.append(can)
        cands = list(dict.fromkeys(cands))
        if not cands: continue
        if len(cands) == 1:
            best = cands[0]
        else:
            try:
                with torch.no_grad():
                    vc = embed_smiles_batch(cands, enc, tok).float()
                best = cands[int(torch.argmin(torch.cdist(vc, Z_t[i : i + 1]).squeeze(1)).item())]
            except Exception:
                best = cands[0]
        out.append(best); seen.add(best)
    return list(dict.fromkeys(out))


def _dock_vina(t_s):
    target, smi = t_s
    try:
        res = dock_one((0, smi, target))
        return smi, res.get("vina")
    except Exception:
        return smi, None


def run_target(tgt, enc, tok, mols, Y_all, valid_coati, all_smis, pcat, bcat):
    t0 = time.time()
    n_mols = len(mols)
    mfg = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)

    px_main = np.load(ROOT / f"data/protenix_base_{tgt}_main.npz")
    px_n2 = np.load(ROOT / f"data/protenix_base_{tgt}_noise2.npz")
    vina_rows = {r["idx"]: r for r in json.loads((ROOT / f"data/pilot1_vina_{tgt}.json").read_text())}
    ok = px_main["ok"][:n_mols].copy() & valid_coati
    tr_idx = np.array([i for i in range(1536) if ok[i]])
    te_idx = np.array([i for i in range(1536, n_mols) if ok[i]])

    X_px, X_px1, X_px2, _ = build_views(px_main, px_n2, n_mols, tr_idx, ok)
    st_px = stats_from_noise_cov(X_px[tr_idx], X_px1, X_px2, eta=0.85)
    W_px, _ = st_px.whitener(0.10)
    Z_px = F.normalize(((X_px.to(maps.DT) - st_px.mu) @ W_px).float(), dim=1)
    U_tr, U_te = Z_px[tr_idx], Z_px[te_idx]
    Y_tr, Y_te = Y_all[tr_idx], Y_all[te_idx]
    tn = float(Y_tr.norm(dim=1).mean().item())

    # 1. Closed-form NW-Ridge + RBF
    M_nw = maps.fit_ridge(U_tr, Y_tr)
    Yh_nw = 0.5 * M_nw(U_te).float() + 0.5 * fit_rbf_pred(U_tr, Y_tr, U_te).float()
    Yh_nw_nr = Yh_nw * (tn / (Yh_nw.norm(dim=1, keepdim=True) + 1e-8))
    m_nw = eval_pred(Yh_nw, Y_te)
    m_nw_nr = eval_pred(Yh_nw_nr, Y_te)

    # 2. Conditional Flow Matching (100% Non-VAE generative velocity field)
    fm, mu_fm, sd_fm = fit_flow_bridge(U_tr, Y_tr, steps=900, bs=128, lr=1e-3, seed=17)
    Yh_fm = sample_flow(fm, mu_fm, sd_fm, U_te, n_ode=24, n_avg=1, seed=17, noise_scale=0.85)
    Yh_hyb = 0.5 * Yh_nw_nr + 0.5 * Yh_fm
    Yh_hyb = Yh_hyb * (tn / (Yh_hyb.norm(dim=1, keepdim=True) + 1e-8))
    m_fm = eval_pred(Yh_fm, Y_te)
    m_hyb = eval_pred(Yh_hyb, Y_te)
    print(f"[{tgt.upper()} SINGLE-COATI ALIGN] NW(raw): R@1={m_nw['r1']:.1f}% FVE={m_nw['fve']:+.3f} | FM: R@1={m_fm['r1']:.1f}% FVE={m_fm['fve']:+.3f} norm={Yh_fm.norm(dim=1).mean()/tn:.2f} | Hybrid: R@1={m_hyb['r1']:.1f}% FVE={m_hyb['fve']:+.3f}", flush=True)

    # 3. Strictly Zero-Boltz-2 Protenix Base U-space GP-UCB optimization
    px_c = np.asarray(px_main["contact_prob"][:n_mols], dtype=np.float64)[tr_idx]
    v_tr = np.array([float(vina_rows[int(i)]["vina"]) if int(i) in vina_rows and vina_rows[int(i)].get("ok") else -6.0 for i in tr_idx])
    q_tr = np.array([float(mols[int(i)]["qed"]) for i in tr_idx])
    ha_tr = np.array([float(mols[int(i)]["heavy_atoms"]) for i in tr_idx])
    def zs(a): return (a - a.mean()) / (a.std() + 1e-8)
    y_zbz = torch.tensor(0.35 * zs(px_c) - 0.70 * zs(v_tr) + 0.25 * zs(q_tr) - 0.25 * np.abs(ha_tr - 27.0) / 6.0, dtype=torch.float32)
    gp = DifferentiableRBFGP(U_tr, y_zbz)
    top_idx = torch.topk(y_zbz, 24).indices
    torch.manual_seed(17)
    U_opt = optimize_gp_points(U_tr, gp, U_tr[top_idx] + 0.05 * torch.randn_like(U_tr[top_idx]), n_steps=80, lr=0.04, beta=0.45, split_d=None)

    Z_nw_o = 0.5 * M_nw(U_opt).float() + 0.5 * fit_rbf_pred(U_tr, Y_tr, U_opt).float()
    Z_nw_o = Z_nw_o * (tn / (Z_nw_o.norm(dim=1, keepdim=True) + 1e-8))
    Z_fm_o = sample_flow(fm, mu_fm, sd_fm, U_opt, n_ode=24, n_avg=1, seed=42, noise_scale=0.85)
    Z_hyb_o = 0.5 * Z_nw_o + 0.5 * Z_fm_o
    Z_hyb_o = Z_hyb_o * (tn / (Z_hyb_o.norm(dim=1, keepdim=True) + 1e-8))

    exclude_smis = set(all_smis[i] for i in tr_idx)
    arms_smis = {
        "COATI_Single_NW_NormFix_NonVAE": decode_coati_lc16_clean(enc, tok, Z_nw_o, exclude_smis, pcat, bcat, n_stoch=15),
        "COATI_Single_FlowMatching_NonVAE": decode_coati_lc16_clean(enc, tok, Z_fm_o, exclude_smis, pcat, bcat, n_stoch=15),
        "COATI_Single_Hybrid_FlowNW_NonVAE": decode_coati_lc16_clean(enc, tok, Z_hyb_o, exclude_smis, pcat, bcat, n_stoch=15),
    }
    all_u = list(dict.fromkeys(s for sl in arms_smis.values() for s in sl))
    print(f"[{tgt.upper()} SINGLE-COATI] Decoded clean PAINS+Brenk-free mols: { {k: len(v) for k, v in arms_smis.items()} } -> Vina docking {len(all_u)}...", flush=True)
    vina_map = {}
    with ProcessPoolExecutor(max_workers=8) as ex:
        for smi, val in ex.map(_dock_vina, [(tgt, s) for s in all_u]):
            if val is not None: vina_map[smi] = float(val)

    panel = []
    for arm, sl in arms_smis.items():
        scored = []
        for s in sl:
            if s not in vina_map: continue
            m = Chem.MolFromSmiles(s)
            if m is None: continue
            q = float(QED.qed(m)); sa = float(sascorer.calculateScore(m)); mw = float(Descriptors.MolWt(m)); v = vina_map[s]
            scored.append({"arm": arm, "smiles": s, "vina": round(v, 3), "qed": round(q, 3), "sa": round(sa, 2), "mw": round(mw, 1),
                           "pains_free": True, "brenk_free": True, "pains_brenk_free": True, "rank_sc": round(-v + 2.0 * q - 0.5 * sa, 3)})
        scored.sort(key=lambda x: -x["rank_sc"])
        picked, pfps = [], []
        for c in scored:
            fp = mfg.GetFingerprint(Chem.MolFromSmiles(c["smiles"]))
            if all(DataStructs.TanimotoSimilarity(fp, pf) < 0.70 for pf in pfps):
                picked.append(c); pfps.append(fp)
            if len(picked) == 5: break
        for j, c in enumerate(picked):
            c["label"] = f"nv6_{tgt}_{arm}_{j}"
            panel.append(c)
        if picked:
            print(f"  [{tgt.upper()} | {arm:34s}] n={len(picked)} Vina={np.mean([c['vina'] for c in picked]):.2f} QED={np.mean([c['qed'] for c in picked]):.3f} MW={np.mean([c['mw'] for c in picked]):.0f}", flush=True)

    (ROOT / f"data/boltz_panel_nonvae_single6_{tgt}.json").write_text(json.dumps(panel, indent=2) + "\n")
    (ROOT / f"results/exp_nonvae_single6_align_{tgt}.json").write_text(json.dumps({
        "target": tgt, "elapsed_s": round(time.time() - t0, 1),
        "align_nw_raw": m_nw, "align_nw_normfix": m_nw_nr, "align_fm": m_fm, "align_hybrid": m_hyb,
        "gp_loo_r2": round(float(gp.loo_r2), 4),
    }, indent=2) + "\n")
    print(f"[{tgt.upper()} DONE] Saved panel ({len(panel)} mols) in {time.time()-t0:.1f}s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--targets", required=True)
    args = ap.parse_args()
    torch.set_num_threads(8)
    pcat, bcat = build_cats()
    mols = json.loads((ROOT / "data/pilot1_molecules.json").read_text())
    all_smis = [Chem.MolToSmiles(Chem.MolFromSmiles(m["smiles"]), canonical=True, isomericSmiles=False) for m in mols]
    enc, tok = load_e3gnn_smiles_clip_e2e(str(ROOT / "external/coati/grande_closed.pkl"), device="cpu")
    enc.eval()
    Y_list, ok_c = [], np.ones(len(all_smis), dtype=bool)
    with torch.no_grad():
        for i in range(0, len(all_smis), 128):
            chunk = all_smis[i : i + 128]
            try:
                Y_list.append(embed_smiles_batch(chunk, enc, tok).float())
            except Exception:
                sub = []
                for j, s in enumerate(chunk):
                    try: sub.append(embed_smiles_batch([s], enc, tok).float())
                    except Exception: ok_c[i + j] = False; sub.append(torch.zeros(1, enc.embed_dim))
                Y_list.append(torch.cat(sub, dim=0))
    Y_all = torch.cat(Y_list, dim=0)
    for t in args.targets.split(","):
        run_target(t.strip(), enc, tok, mols, Y_all, ok_c, all_smis, pcat, bcat)

if __name__ == "__main__":
    main()

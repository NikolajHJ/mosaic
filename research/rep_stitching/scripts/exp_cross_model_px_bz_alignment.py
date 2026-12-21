"""Frontier C — Cross-Model Protein-to-Protein Representation Alignment (Protenix Base <-> Boltz-2):
Are two completely independent biomolecular folding models (ByteDance Protenix Base vs MIT/Recursion Boltz-2)
linearly/isometrically aligned in their pocket-conditioned ligand trunk representations?

Measures across all 4 shared targets (BRD4, 2P15, 3ZME, 4ZZN; 1,536 train / 512 strictly unseen test mols):
  1. Within-Protein Bidirectional Alignment:
       - Protenix Base -> Boltz-2 (Raw Ridge, NW Ridge, NW+RBF)
       - Boltz-2 -> Protenix Base (Raw Ridge, NW Ridge, NW+RBF)
       - Linear CKA + Conformer-Noise-Whitened CKA between Protenix Base and Boltz-2!
  2. ZERO-SHOT Leave-One-Protein-Out (LOPO) Cross-Model Translation (N_target = 0!):
       - Train ONE universal Protenix Base -> Boltz-2 translator on 3 OTHER proteins,
         apply ZERO-SHOT (and with k=32 unlabeled recentering) to the 4th unseen protein + 512 unseen mols!
  3. Orthogonal Affinity Subspace Decomposition (Key Mechanistic Proof!):
       - Split real Boltz-2 trunk U_bz into:
           U_bz_shared = Pred(U_bz | U_px)          (the subspace linearly predictable from Protenix Base)
           U_bz_ortho  = U_bz - U_bz_shared         (the Boltz-2-unique orthogonal subspace!)
       - Using exact LOO GP R^2 on ALL real Boltz-2 scored molecules (ipSAE, -AffVal, pBind) from our banks,
         decompose how much held-out affinity/interface signal lives in:
           (a) Protenix Base alone (U_px),
           (b) Boltz-2 shared subspace (U_bz_shared),
           (c) Boltz-2 orthogonal unique subspace (U_bz_ortho),
           (d) Full Boltz-2 trunk (U_bz),
           (e) Multi-model concat [U_px, U_bz]!
  4. Zero-Boltz-2 Virtual Trunk Cascade Check (Data Processing Inequality empirical test):
       - Does [U_px, U_bz_virtual_from_LOPO_px] improve Protenix Base -> COATI stitching or GP R^2?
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

from coati.models.io.coati import load_e3gnn_smiles_clip_e2e
from exp_coati_r2_medchem_clean import encode_coati_safe
from exp_zero_shot_lopo_universal_bridge import fast_primal_ridge
from ks import maps
from pilot1_multitarget_v3_eval import fit_rbf_pred
from pilot1_stitch_eval import stats_from_noise_cov
from pilot12_boltz2_multimodel_cpu import build_views, eval_pred
from pilot4_boltz2_guided_embed_opt import DifferentiableRBFGP

RDLogger.DisableLog("rdApp.*")
ROOT = Path("/work3/s224177/stitching_mol_20261219")
TARGETS = ["brd4", "2p15", "3zme", "4zzn"]


def linear_cka(X: torch.Tensor, Y: torch.Tensor) -> float:
    Xc = (X - X.mean(0, keepdim=True)).double()
    Yc = (Y - Y.mean(0, keepdim=True)).double()
    hsic_xy = float(((Xc.T @ Yc) ** 2).sum().item())
    hsic_xx = float(((Xc.T @ Xc) ** 2).sum().item())
    hsic_yy = float(((Yc.T @ Yc) ** 2).sum().item())
    return round(hsic_xy / (np.sqrt(hsic_xx * hsic_yy) + 1e-12), 4)


def load_real_boltz2_anchor_scores(target: str, smi_to_idx: dict):
    """Gather all molecules from the 2,048 anchor set that have real Boltz-2 oracle evaluations (ipSAE, AffVal, pBind)."""
    RES = ROOT / "results"
    # Check seed64, anchor panels, and all boltz2 results for exact matches to the 2048 molecules
    found = {}
    for p in sorted(RES.glob(f"*{target}*.json")):
        try:
            d = json.loads(p.read_text())
        except Exception:
            continue
        rows = d.get("rows", d.get("results", [])) if isinstance(d, dict) else (d if isinstance(d, list) else [])
        if not isinstance(rows, list):
            continue
        for r in rows:
            if not isinstance(r, dict):
                continue
            if not (r.get("boltz_ok") or r.get("ok")):
                continue
            if r.get("aff_val") is None or r.get("ipsae") is None:
                continue
            s = r.get("smiles")
            if not s:
                continue
            m = Chem.MolFromSmiles(s)
            if m is None:
                continue
            can = Chem.MolToSmiles(m, canonical=True, isomericSmiles=False)
            if can in smi_to_idx and smi_to_idx[can] not in found:
                found[smi_to_idx[can]] = {
                    "ipsae": float(r["ipsae"]),
                    "aff_val": float(r["aff_val"]),
                    "aff_prob": float(r.get("aff_prob", 0.0)),
                }
    return found


def main():
    t0 = time.time()
    torch.set_num_threads(8)
    mols = json.loads((ROOT / "data/pilot1_molecules.json").read_text())
    all_smis = [Chem.MolToSmiles(Chem.MolFromSmiles(x["smiles"]), canonical=True, isomericSmiles=False) for x in mols]
    smi_to_idx = {s: i for i, s in enumerate(all_smis)}
    n_mols = len(all_smis)

    enc, tok = load_e3gnn_smiles_clip_e2e(str(ROOT / "external/coati/grande_closed.pkl"), device="cpu")
    enc.eval()
    Y_coati, valid_coati = encode_coati_safe(enc, tok, all_smis)

    data_t = {}
    for tgt in TARGETS:
        px_main = np.load(ROOT / f"data/protenix_base_{tgt}_main.npz")
        px_n2 = np.load(ROOT / f"data/protenix_base_{tgt}_noise2.npz")
        bz_main = np.load(ROOT / f"data/boltz2_{tgt}_main.npz")
        bz_n2 = np.load(ROOT / f"data/boltz2_{tgt}_noise2.npz")
        ok = px_main["ok"][:n_mols].copy() & bz_main["ok"][:n_mols].copy() & valid_coati
        tr_idx = np.array([i for i in range(1536) if ok[i]])
        te_idx = np.array([i for i in range(1536, n_mols) if ok[i]])

        X_px, X_px1, X_px2, _ = build_views(px_main, px_n2, n_mols, tr_idx, ok)
        X_bz, X_bz1, X_bz2, _ = build_views(bz_main, bz_n2, n_mols, tr_idx, ok)

        st_px = stats_from_noise_cov(X_px[tr_idx], X_px1, X_px2, eta=0.85)
        W_px, _ = st_px.whitener(0.10)
        U_px = F.normalize(((X_px.to(maps.DT) - st_px.mu) @ W_px).float(), dim=1)

        st_bz = stats_from_noise_cov(X_bz[tr_idx], X_bz1, X_bz2, eta=1.00)
        W_bz, _ = st_bz.whitener(0.10)
        U_bz = F.normalize(((X_bz.to(maps.DT) - st_bz.mu) @ W_bz).float(), dim=1)

        vina_rows = {r["idx"]: r for r in json.loads((ROOT / f"data/pilot1_vina_{tgt}.json").read_text())}
        vina_all = np.array([float(vina_rows[i]["vina"]) if i in vina_rows and vina_rows[i].get("ok") else np.nan for i in range(n_mols)])
        px_c = np.asarray(px_main["contact_prob"][:n_mols], dtype=np.float64)
        bz_c = np.asarray(bz_main["contact_prob"][:n_mols], dtype=np.float64) if "contact_prob" in bz_main.files else np.full(n_mols, np.nan)

        data_t[tgt] = {
            "ok": ok, "tr_idx": tr_idx, "te_idx": te_idx,
            "X_px": X_px.float(), "X_px1": X_px1.float(), "X_px2": X_px2.float(), "U_px": U_px,
            "X_bz": X_bz.float(), "X_bz1": X_bz1.float(), "X_bz2": X_bz2.float(), "U_bz": U_bz,
            "vina": vina_all, "px_c": px_c, "bz_c": bz_c,
            "bz_scores": load_real_boltz2_anchor_scores(tgt, smi_to_idx),
        }

    out = {"targets": {}, "summary_4p": {}}

    for tgt in TARGETS:
        d = data_t[tgt]
        tr, te = d["tr_idx"], d["te_idx"]
        Xpx_tr, Xpx_te = d["X_px"][tr], d["X_px"][te]
        Xbz_tr, Xbz_te = d["X_bz"][tr], d["X_bz"][te]
        Upx_tr, Upx_te = d["U_px"][tr], d["U_px"][te]
        Ubz_tr, Ubz_te = d["U_bz"][tr], d["U_bz"][te]

        # 1. Within-Protein Bidirectional Alignment (Protenix Base <-> Boltz-2)
        cka_raw = linear_cka(Xpx_te, Xbz_te)
        cka_nw = linear_cka(Upx_te, Ubz_te)

        m_p2b_raw = fast_primal_ridge(Xpx_tr, Xbz_tr)
        r_p2b_raw = eval_pred(m_p2b_raw(Xpx_te), Xbz_te)

        m_p2b_nw = fast_primal_ridge(Upx_tr, Ubz_tr)
        Ubz_hat_nw_te = m_p2b_nw(Upx_te)
        r_p2b_nw = eval_pred(Ubz_hat_nw_te, Ubz_te)

        Ubz_hat_rbf_te = 0.5 * Ubz_hat_nw_te + 0.5 * fit_rbf_pred(Upx_tr, Ubz_tr, Upx_te).float()
        r_p2b_nwrbf = eval_pred(Ubz_hat_rbf_te, Ubz_te)

        m_b2p_raw = fast_primal_ridge(Xbz_tr, Xpx_tr)
        r_b2p_raw = eval_pred(m_b2p_raw(Xbz_te), Xpx_te)

        m_b2p_nw = fast_primal_ridge(Ubz_tr, Upx_tr)
        Upx_hat_nw_te = m_b2p_nw(Ubz_te)
        r_b2p_nw = eval_pred(Upx_hat_nw_te, Upx_te)

        Upx_hat_rbf_te = 0.5 * Upx_hat_nw_te + 0.5 * fit_rbf_pred(Ubz_tr, Upx_tr, Ubz_te).float()
        r_b2p_nwrbf = eval_pred(Upx_hat_rbf_te, Upx_te)

        # 2. ZERO-SHOT Leave-One-Protein-Out (LOPO) Protenix Base -> Boltz-2 (trained on 3 OTHER proteins!)
        others = [o for o in TARGETS if o != tgt]
        Xp_pool = torch.cat([data_t[o]["X_px"][data_t[o]["tr_idx"]] for o in others], dim=0)
        Xb_pool = torch.cat([data_t[o]["X_bz"][data_t[o]["tr_idx"]] for o in others], dim=0)
        Xp_pool_c = torch.cat([data_t[o]["X_px"][data_t[o]["tr_idx"]] - data_t[o]["X_px"][data_t[o]["tr_idx"]].mean(0, keepdim=True) for o in others], dim=0)
        Xb_pool_c = torch.cat([data_t[o]["X_bz"][data_t[o]["tr_idx"]] - data_t[o]["X_bz"][data_t[o]["tr_idx"]].mean(0, keepdim=True) for o in others], dim=0)

        m_lopo_raw = fast_primal_ridge(Xp_pool, Xb_pool)
        r_lopo_raw = eval_pred(m_lopo_raw(Xpx_te), Xbz_te)

        # Pooled NW + unlabeled k=32 recentering on held-out protein!
        Xp1_pool = torch.cat([data_t[o]["X_px1"] for o in others], dim=0)
        Xp2_pool = torch.cat([data_t[o]["X_px2"] for o in others], dim=0)
        Xb1_pool = torch.cat([data_t[o]["X_bz1"] for o in others], dim=0)
        Xb2_pool = torch.cat([data_t[o]["X_bz2"] for o in others], dim=0)
        stp_c = stats_from_noise_cov(Xp_pool_c, Xp1_pool, Xp2_pool, eta=0.85)
        Wp_c, _ = stp_c.whitener(0.10)
        stb_c = stats_from_noise_cov(Xb_pool_c, Xb1_pool, Xb2_pool, eta=1.00)
        Wb_c, _ = stb_c.whitener(0.10)

        Up_pool_c = F.normalize(((Xp_pool_c.to(maps.DT) - stp_c.mu) @ Wp_c).float(), dim=1)
        Ub_pool_c = F.normalize(((Xb_pool_c.to(maps.DT) - stb_c.mu) @ Wb_c).float(), dim=1)
        m_lopo_nw = fast_primal_ridge(Up_pool_c, Ub_pool_c)

        rng = np.random.RandomState(17)
        u32 = tr[rng.choice(len(tr), size=32, replace=False)]
        Up_te_u32 = F.normalize((((Xpx_te - d["X_px"][u32].mean(0, keepdim=True)).to(maps.DT) - stp_c.mu) @ Wp_c).float(), dim=1)
        Ub_te_u32 = F.normalize((((Xbz_te - d["X_bz"][u32].mean(0, keepdim=True)).to(maps.DT) - stb_c.mu) @ Wb_c).float(), dim=1)
        Ub_hat_lopo_te = m_lopo_nw(Up_te_u32)
        r_lopo_u32_nw = eval_pred(Ub_hat_lopo_te, Ub_te_u32)

        # 3. Orthogonal Information Decomposition on held-out test set & real Boltz-2 scored molecules!
        # Decompose U_bz into Protenix-predictable (shared) + Boltz-2-unique (orthogonal residual)
        # Fit linear predictor on tr_idx -> predict on ALL ok molecules
        Ubz_pred_all = m_p2b_nw(d["U_px"])
        Ubz_shared_all = F.normalize(Ubz_pred_all, dim=1)
        Ubz_ortho_raw = d["U_bz"] - Ubz_pred_all
        ortho_var_frac = float((Ubz_ortho_raw[te] ** 2).sum().item() / ((d["U_bz"][te] - d["U_bz"][te].mean(0, keepdim=True)) ** 2).sum().item())
        Ubz_ortho_all = F.normalize(Ubz_ortho_raw, dim=1)
        U_multi_all = torch.cat([d["U_px"], d["U_bz"]], dim=1)

        # Check GP LOO R^2 on: (a) Vina (on 512 unseen test mols), (b) Protenix contact, (c) Boltz-2 contact, (d) Real Boltz-2 ipSAE/-AffVal/pBind!
        subspace_r2 = {}
        spaces = {
            "U_px_only": d["U_px"],
            "U_bz_shared_from_px": Ubz_shared_all,
            "U_bz_ortho_unique": Ubz_ortho_all,
            "U_bz_full": d["U_bz"],
            "U_multi_px_plus_bz": U_multi_all,
        }
        # Evaluate on test mols with valid Vina (N~510)
        te_v = [i for i in te if np.isfinite(d["vina"][i])]
        y_vina = torch.tensor([-d["vina"][i] for i in te_v], dtype=torch.float32)
        y_pxc = torch.tensor([d["px_c"][i] for i in te_v], dtype=torch.float32)
        has_bzc = all(np.isfinite(d["bz_c"][i]) for i in te_v[:20])
        y_bzc = torch.tensor([d["bz_c"][i] for i in te_v], dtype=torch.float32) if has_bzc else None

        # Real Boltz-2 scored anchor subset (N~60-120 per target)
        bz_idxs = sorted([i for i in d["bz_scores"].keys() if d["ok"][i]])
        subspace_r2["n_real_boltz2_mols"] = len(bz_idxs)
        for sp_name, Z_sp in spaces.items():
            entry = {
                "vina_loo_r2": round(DifferentiableRBFGP(Z_sp[te_v], y_vina).loo_r2, 4),
                "px_contact_loo_r2": round(DifferentiableRBFGP(Z_sp[te_v], y_pxc).loo_r2, 4),
            }
            if has_bzc and np.isfinite(y_bzc.numpy()).all():
                entry["bz_contact_loo_r2"] = round(DifferentiableRBFGP(Z_sp[te_v], y_bzc).loo_r2, 4)
            if len(bz_idxs) >= 20:
                y_ip = torch.tensor([d["bz_scores"][i]["ipsae"] for i in bz_idxs], dtype=torch.float32)
                y_av = torch.tensor([-d["bz_scores"][i]["aff_val"] for i in bz_idxs], dtype=torch.float32)
                y_pb = torch.tensor([d["bz_scores"][i]["aff_prob"] for i in bz_idxs], dtype=torch.float32)
                entry["boltz2_ipsae_loo_r2"] = round(DifferentiableRBFGP(Z_sp[bz_idxs], y_ip).loo_r2, 4)
                entry["boltz2_neg_affv_loo_r2"] = round(DifferentiableRBFGP(Z_sp[bz_idxs], y_av).loo_r2, 4)
                entry["boltz2_pbind_loo_r2"] = round(DifferentiableRBFGP(Z_sp[bz_idxs], y_pb).loo_r2, 4)
            subspace_r2[sp_name] = entry

        # 4. Virtual-Boltz-2 Cascade Test (Data Processing Inequality check on Protenix -> COATI!)
        # Single Protenix NW+RBF -> COATI vs [U_px, Virtual_Ubz_from_LOPO] -> COATI vs Real Multi [U_px, U_bz] -> COATI
        Y_tr, Y_te = Y_coati[tr], Y_coati[te]
        m_px_c = fast_primal_ridge(Upx_tr, Y_tr)
        r_px_coati = eval_pred(0.5 * m_px_c(Upx_te) + 0.5 * fit_rbf_pred(Upx_tr, Y_tr, Upx_te).float(), Y_te)

        # Virtual Boltz-2 trunk predicted strictly from LOPO 3-protein translator (zero Boltz-2 calls on target!)
        Up_tr_u32 = F.normalize((((Xpx_tr - d["X_px"][u32].mean(0, keepdim=True)).to(maps.DT) - stp_c.mu) @ Wp_c).float(), dim=1)
        U_virt_tr = torch.cat([Upx_tr, F.normalize(m_lopo_nw(Up_tr_u32), dim=1)], dim=1)
        U_virt_te = torch.cat([Upx_te, F.normalize(Ub_hat_lopo_te, dim=1)], dim=1)
        m_virt_c = fast_primal_ridge(U_virt_tr, Y_tr)
        r_virt_coati = eval_pred(0.5 * m_virt_c(U_virt_te) + 0.5 * fit_rbf_pred(U_virt_tr, Y_tr, U_virt_te).float(), Y_te)

        U_real_tr = torch.cat([Upx_tr, Ubz_tr], dim=1)
        U_real_te = torch.cat([Upx_te, Ubz_te], dim=1)
        m_real_c = fast_primal_ridge(U_real_tr, Y_tr)
        r_real_coati = eval_pred(0.5 * m_real_c(U_real_te) + 0.5 * fit_rbf_pred(U_real_tr, Y_tr, U_real_te).float(), Y_te)

        print(
            f"[{tgt.upper()}] CKA(raw={cka_raw:.3f}, NW={cka_nw:.3f}) | "
            f"PX->BZ: Raw={r_p2b_raw['r1']:5.1f}% NW={r_p2b_nw['r1']:5.1f}% NW+RBF={r_p2b_nwrbf['r1']:5.1f}%(FVE={r_p2b_nwrbf['fve']:+.3f}) | "
            f"BZ->PX: NW+RBF={r_b2p_nwrbf['r1']:5.1f}%(FVE={r_b2p_nwrbf['fve']:+.3f}) | "
            f"LOPO-ZeroShot PX->BZ: Raw={r_lopo_raw['r1']:5.1f}% U32-NW={r_lopo_u32_nw['r1']:5.1f}% | "
            f"OrthoVar={ortho_var_frac:.3f} | "
            f"COATI(PX={r_px_coati['r1']:.1f}% VirtBZ={r_virt_coati['r1']:.1f}% RealMulti={r_real_coati['r1']:.1f}%)",
            flush=True,
        )
        if len(bz_idxs) >= 20:
            print(
                f"       Boltz-2 -AffV LOO R^2 (n={len(bz_idxs)}): "
                f"PX={subspace_r2['U_px_only']['boltz2_neg_affv_loo_r2']:+.3f} | "
                f"BZ_shared={subspace_r2['U_bz_shared_from_px']['boltz2_neg_affv_loo_r2']:+.3f} | "
                f"BZ_ORTHO={subspace_r2['U_bz_ortho_unique']['boltz2_neg_affv_loo_r2']:+.3f} | "
                f"BZ_full={subspace_r2['U_bz_full']['boltz2_neg_affv_loo_r2']:+.3f} | "
                f"Multi={subspace_r2['U_multi_px_plus_bz']['boltz2_neg_affv_loo_r2']:+.3f}",
                flush=True,
            )

        out["targets"][tgt] = {
            "cka_raw": cka_raw, "cka_nw": cka_nw,
            "px_to_bz_raw": r_p2b_raw, "px_to_bz_nw": r_p2b_nw, "px_to_bz_nwrbf": r_p2b_nwrbf,
            "bz_to_px_raw": r_b2p_raw, "bz_to_px_nw": r_b2p_nw, "bz_to_px_nwrbf": r_b2p_nwrbf,
            "lopo_zeroshot_px_to_bz_raw": r_lopo_raw, "lopo_u32_px_to_bz_nw": r_lopo_u32_nw,
            "bz_ortho_residual_var_frac": round(ortho_var_frac, 4),
            "subspace_gp_loo_r2": subspace_r2,
            "coati_cascade_dpi_test": {
                "single_px_nwrbf": r_px_coati,
                "px_plus_virtual_lopo_bz": r_virt_coati,
                "real_multi_px_plus_bz": r_real_coati,
            },
        }

    # 4-Target Summary
    def avg_k(path):
        vals = []
        for t in TARGETS:
            cur = out["targets"][t]
            for p in path:
                cur = cur[p]
            vals.append(float(cur))
        return round(float(np.mean(vals)), 4)

    out["summary_4p"] = {
        "cka_raw": avg_k(["cka_raw"]), "cka_nw": avg_k(["cka_nw"]),
        "px_to_bz_raw_r1": avg_k(["px_to_bz_raw", "r1"]),
        "px_to_bz_nw_r1": avg_k(["px_to_bz_nw", "r1"]),
        "px_to_bz_nwrbf_r1": avg_k(["px_to_bz_nwrbf", "r1"]),
        "px_to_bz_nwrbf_fve": avg_k(["px_to_bz_nwrbf", "fve"]),
        "bz_to_px_nwrbf_r1": avg_k(["bz_to_px_nwrbf", "r1"]),
        "bz_to_px_nwrbf_fve": avg_k(["bz_to_px_nwrbf", "fve"]),
        "lopo_zeroshot_px_to_bz_raw_r1": avg_k(["lopo_zeroshot_px_to_bz_raw", "r1"]),
        "lopo_u32_px_to_bz_nw_r1": avg_k(["lopo_u32_px_to_bz_nw", "r1"]),
        "bz_ortho_residual_var_frac": avg_k(["bz_ortho_residual_var_frac"]),
        "subspace_mean_vina_r2": {sp: avg_k(["subspace_gp_loo_r2", sp, "vina_loo_r2"]) for sp in ["U_px_only", "U_bz_shared_from_px", "U_bz_ortho_unique", "U_bz_full", "U_multi_px_plus_bz"]},
        "subspace_mean_boltz2_neg_affv_r2": {sp: avg_k(["subspace_gp_loo_r2", sp, "boltz2_neg_affv_loo_r2"]) for sp in ["U_px_only", "U_bz_shared_from_px", "U_bz_ortho_unique", "U_bz_full", "U_multi_px_plus_bz"]},
        "subspace_mean_boltz2_ipsae_r2": {sp: avg_k(["subspace_gp_loo_r2", sp, "boltz2_ipsae_loo_r2"]) for sp in ["U_px_only", "U_bz_shared_from_px", "U_bz_ortho_unique", "U_bz_full", "U_multi_px_plus_bz"]},
        "coati_cascade_r1": {
            "single_px": avg_k(["coati_cascade_dpi_test", "single_px_nwrbf", "r1"]),
            "px_plus_virtual_bz": avg_k(["coati_cascade_dpi_test", "px_plus_virtual_lopo_bz", "r1"]),
            "real_multi": avg_k(["coati_cascade_dpi_test", "real_multi_px_plus_bz", "r1"]),
        },
        "elapsed_s": round(time.time() - t0, 1),
    }
    p_out = ROOT / "results/exp_cross_model_px_bz_alignment.json"
    p_out.write_text(json.dumps(out, indent=2))
    print("\n=== 4-TARGET PROTENIX BASE <-> BOLTZ-2 CROSS-MODEL ALIGNMENT SUMMARY ===", flush=True)
    print(json.dumps(out["summary_4p"], indent=2), flush=True)


if __name__ == "__main__":
    main()

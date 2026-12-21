"""Frontier D — Two High-Impact Follow-Ups Born Directly From Our Data:
  Part 1: Zero-Shot LOPO Cross-Model Subspace Denoising (Protenix Base -> Virtual Boltz-2 Space):
    In exp_cross_model_px_bz_alignment.py we discovered that projecting Protenix Base into the
    Boltz-2-shared subspace boosted GP LOO R^2 on Vina (0.565 -> 0.640) and on real held-out
    Boltz-2 -AffVal (0.042 -> 0.111, 2.6x) and ipSAE (0.042 -> 0.109, 2.6x)!
    Here we test the STRICTLY ZERO-BOLTZ-2-ON-TARGET version:
      - Train a universal Protenix Base -> Boltz-2 translator ONLY on the 3 OTHER proteins (LOPO!).
      - On the 4th COMPLETELY UNSEEN protein P_k (ZERO Boltz-2 trunk calls, ZERO Boltz-2 labels!),
        recenter Protenix Base with unlabeled mean and project into Virtual Boltz-2 Space `U_virt_bz`.
      - Measure GP LOO R^2 on Vina, Protenix contact, and real held-out Boltz-2 (-AffVal, ipSAE, pBind):
          U_px_only  vs  U_virt_bz_lopo  vs  [U_px, U_virt_bz_lopo]  vs  U_bz_real (oracle ceiling)!
      - Generate strictly Zero-Boltz-2, 100% PAINS+Brenk-free COATI 142M de novo panels comparing:
          Arm 1: PX_Native_GP_COATI        (GP steered in native U_px)
          Arm 2: PX_VirtBZ_Denoised_COATI  (GP steered in LOPO-projected U_virt_bz -> mapped back to COATI!)
        Emits data/boltz_panel_virt_bz_denoised_{brd4,2p15,3zme,4zzn}.json (10 mols/target) for real Boltz-2!

  Part 2: Complete 8-Protein Zero-Shot LOPO Universal Bridge Coverage (Adding 2V3D & 5L2M!):
    Evaluates the 6-protein Universal Protenix Base -> COATI 142M bridge ZERO-SHOT (N_paired = 0)
    on the remaining 2 DBMol targets (2V3D & 5L2M) with Raw, PoolNW, UnlabRecenter32, Few-Shot N=16..128,
    and Full N=1,536 ceiling so our LOPO universal transfer study spans ALL 8/8 DBMol proteins!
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
from dock_pilot1_vina import dock_one
from exp_coati_denovo_pilot import decode_coati_batch, optimize_gp_points
from exp_coati_r2_medchem_clean import build_cats, encode_coati_safe
from exp_cross_model_px_bz_alignment import load_real_boltz2_anchor_scores
from exp_nonvae_coati_single_6p import decode_coati_lc16_clean
from exp_stitch_ibm_smited import eval_smis
from exp_zero_shot_lopo_universal_bridge import fast_primal_ridge
from ks import maps
from pilot1_multitarget_v3_eval import fit_rbf_pred
from pilot1_stitch_eval import stats_from_noise_cov
from pilot12_boltz2_multimodel_cpu import build_views, eval_pred
from pilot4_boltz2_guided_embed_opt import DifferentiableRBFGP

RDLogger.DisableLog("rdApp.*")
ROOT = Path("/work3/s224177/stitching_mol_20261219")
MUL4 = ["brd4", "2p15", "3zme", "4zzn"]
STD6 = ["brd4", "2p15", "3zme", "4zzn", "2iok", "3a2i"]
EXTRA2 = ["2v3d", "5l2m"]


def _dock_vina(t_s):
    target, smi = t_s
    try:
        res = dock_one((0, smi, target))
        return smi, res.get("vina")
    except Exception:
        return smi, None


def main():
    t0 = time.time()
    torch.set_num_threads(8)
    pcat, bcat = build_cats()
    mfg = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)

    mols = json.loads((ROOT / "data/pilot1_molecules.json").read_text())
    all_smis = [Chem.MolToSmiles(Chem.MolFromSmiles(x["smiles"]), canonical=True, isomericSmiles=False) for x in mols]
    smi_to_idx = {s: i for i, s in enumerate(all_smis)}
    n_mols = len(all_smis)

    enc, tok = load_e3gnn_smiles_clip_e2e(str(ROOT / "external/coati/grande_closed.pkl"), device="cpu")
    enc.eval()
    Y_coati, valid_coati = encode_coati_safe(enc, tok, all_smis)
    tn_coati = float(Y_coati[valid_coati].norm(dim=1).mean().item())

    # Load all 8 targets' Protenix Base + 4 targets' Boltz-2
    px_data, bz_data = {}, {}
    for tgt in STD6 + EXTRA2:
        px_main = np.load(ROOT / f"data/protenix_base_{tgt}_main.npz")
        px_n2 = np.load(ROOT / f"data/protenix_base_{tgt}_noise2.npz")
        ok = px_main["ok"][:n_mols].copy() & valid_coati
        tr = np.array([i for i in range(1536) if ok[i]])
        te = np.array([i for i in range(1536, n_mols) if ok[i]])
        X_px, X_px1, X_px2, _ = build_views(px_main, px_n2, n_mols, tr, ok)
        st_px = stats_from_noise_cov(X_px[tr], X_px1, X_px2, eta=0.85)
        W_px, _ = st_px.whitener(0.10)
        U_px = F.normalize(((X_px.to(maps.DT) - st_px.mu) @ W_px).float(), dim=1)
        vina_rows = {r["idx"]: r for r in json.loads((ROOT / f"data/pilot1_vina_{tgt}.json").read_text())}
        vina_arr = np.array([float(vina_rows[i]["vina"]) if i in vina_rows and vina_rows[i].get("ok") else np.nan for i in range(n_mols)])
        px_data[tgt] = {
            "ok": ok, "tr": tr, "te": te,
            "X": X_px.float(), "X1": X_px1.float(), "X2": X_px2.float(), "U": U_px,
            "px_c": np.asarray(px_main["contact_prob"][:n_mols], dtype=np.float64),
            "vina": vina_arr,
        }
        if tgt in MUL4:
            bz_main = np.load(ROOT / f"data/boltz2_{tgt}_main.npz")
            bz_n2 = np.load(ROOT / f"data/boltz2_{tgt}_noise2.npz")
            ok_b = ok & bz_main["ok"][:n_mols].copy()
            tr_b = np.array([i for i in range(1536) if ok_b[i]])
            te_b = np.array([i for i in range(1536, n_mols) if ok_b[i]])
            X_bz, X_bz1, X_bz2, _ = build_views(bz_main, bz_n2, n_mols, tr_b, ok_b)
            st_bz = stats_from_noise_cov(X_bz[tr_b], X_bz1, X_bz2, eta=1.00)
            W_bz, _ = st_bz.whitener(0.10)
            U_bz = F.normalize(((X_bz.to(maps.DT) - st_bz.mu) @ W_bz).float(), dim=1)
            bz_data[tgt] = {
                "ok": ok_b, "tr": tr_b, "te": te_b,
                "X": X_bz.float(), "X1": X_bz1.float(), "X2": X_bz2.float(), "U": U_bz,
                "bz_scores": load_real_boltz2_anchor_scores(tgt, smi_to_idx),
            }

    out = {"part1_lopo_virtual_bz_denoiser": {}, "part2_extra2_zeroshot_8p": {}}

    # ==================== PART 1: LOPO VIRTUAL-BOLTZ-2 SUBSPACE DENOISER ====================
    print("=== PART 1: LOPO ZERO-SHOT VIRTUAL-BOLTZ-2 SUBSPACE DENOISER ===", flush=True)
    for held in MUL4:
        tt0 = time.time()
        others = [t for t in MUL4 if t != held]
        # Train universal Protenix -> Boltz-2 translator strictly on the 3 OTHER proteins!
        Xp_pool_c = torch.cat([px_data[t]["X"][bz_data[t]["tr"]] - px_data[t]["X"][bz_data[t]["tr"]].mean(0, keepdim=True) for t in others], dim=0)
        Xb_pool_c = torch.cat([bz_data[t]["X"][bz_data[t]["tr"]] - bz_data[t]["X"][bz_data[t]["tr"]].mean(0, keepdim=True) for t in others], dim=0)
        Xp1_p = torch.cat([px_data[t]["X1"] for t in others], dim=0)
        Xp2_p = torch.cat([px_data[t]["X2"] for t in others], dim=0)
        Xb1_p = torch.cat([bz_data[t]["X1"] for t in others], dim=0)
        Xb2_p = torch.cat([bz_data[t]["X2"] for t in others], dim=0)

        stp = stats_from_noise_cov(Xp_pool_c, Xp1_p, Xp2_p, eta=0.85)
        Wp, _ = stp.whitener(0.10)
        stb = stats_from_noise_cov(Xb_pool_c, Xb1_p, Xb2_p, eta=1.00)
        Wb, _ = stb.whitener(0.10)

        Up_p = F.normalize(((Xp_pool_c.to(maps.DT) - stp.mu) @ Wp).float(), dim=1)
        Ub_p = F.normalize(((Xb_pool_c.to(maps.DT) - stb.mu) @ Wb).float(), dim=1)
        M_px2bz_lopo = fast_primal_ridge(Up_p, Ub_p)

        # Apply ZERO-BOLTZ-2 on `held`: recenter with held's Protenix train mean ONLY -> project to Virtual Boltz-2!
        tr = bz_data[held]["tr"]; te = bz_data[held]["te"]
        mu_px_h = px_data[held]["X"][tr].mean(0, keepdim=True)
        Up_h_all = F.normalize((((px_data[held]["X"] - mu_px_h).to(maps.DT) - stp.mu) @ Wp).float(), dim=1)
        U_virt_bz = F.normalize(M_px2bz_lopo(Up_h_all).float(), dim=1)
        U_px_nat = px_data[held]["U"]
        U_bz_real = bz_data[held]["U"]
        U_cat_virt = torch.cat([U_px_nat, U_virt_bz], dim=1)

        # Evaluate GP LOO R^2 on Vina (512 unseen test) AND real held-out Boltz-2 (-AffVal, ipSAE, pBind)!
        te_v = [i for i in te if np.isfinite(px_data[held]["vina"][i])]
        y_vina = torch.tensor([-px_data[held]["vina"][i] for i in te_v], dtype=torch.float32)
        bz_sc = bz_data[held]["bz_scores"]
        bz_idx = sorted([i for i in bz_sc.keys() if bz_data[held]["ok"][i]])

        r2_tbl = {}
        for sp_name, Zsp in [
            ("U_px_native", U_px_nat),
            ("U_virt_bz_lopo", U_virt_bz),
            ("U_px_plus_virt_bz_lopo", U_cat_virt),
            ("U_bz_real_oracle", U_bz_real),
        ]:
            ent = {"vina_loo_r2": round(DifferentiableRBFGP(Zsp[te_v], y_vina).loo_r2, 4)}
            if len(bz_idx) >= 20:
                ent["boltz2_neg_affv_loo_r2"] = round(DifferentiableRBFGP(Zsp[bz_idx], torch.tensor([-bz_sc[i]["aff_val"] for i in bz_idx], dtype=torch.float32)).loo_r2, 4)
                ent["boltz2_ipsae_loo_r2"] = round(DifferentiableRBFGP(Zsp[bz_idx], torch.tensor([bz_sc[i]["ipsae"] for i in bz_idx], dtype=torch.float32)).loo_r2, 4)
                ent["boltz2_pbind_loo_r2"] = round(DifferentiableRBFGP(Zsp[bz_idx], torch.tensor([bz_sc[i]["aff_prob"] for i in bz_idx], dtype=torch.float32)).loo_r2, 4)
            r2_tbl[sp_name] = ent

        # Strictly Zero-Boltz-2 de novo panel comparing GP steered in U_virt_bz_lopo vs [U_px, U_virt_bz_lopo]!
        # Both map to COATI 142M using target's 1,536 anchors (zero Boltz-2 anywhere on target!)
        px_c_tr = px_data[held]["px_c"][tr]
        v_tr = np.where(np.isfinite(px_data[held]["vina"][tr]), px_data[held]["vina"][tr], -6.0)
        q_tr = np.array([float(mols[int(i)]["qed"]) for i in tr])
        ha_tr = np.array([float(mols[int(i)]["heavy_atoms"]) for i in tr])
        def zs(a): return (a - a.mean()) / (a.std() + 1e-8)
        y_zbz = torch.tensor(0.35 * zs(px_c_tr) - 0.70 * zs(v_tr) + 0.25 * zs(q_tr) - 0.25 * np.abs(ha_tr - 27.0) / 6.0, dtype=torch.float32)

        excl = set(all_smis[int(i)] for i in tr)
        panel = []
        for arm_lbl, Zsp, split_d in [
            ("VirtBZ_LOPO_Denoised_COATI", U_virt_bz, None),
            ("PX_Plus_VirtBZ_LOPO_COATI", U_cat_virt, U_px_nat.shape[1]),
        ]:
            gp = DifferentiableRBFGP(Zsp[tr], y_zbz)
            top_i = torch.topk(y_zbz, 16).indices
            torch.manual_seed(17)
            U_opt = optimize_gp_points(Zsp[tr], gp, Zsp[tr][top_i] + 0.05 * torch.randn_like(Zsp[tr][top_i]), n_steps=80, lr=0.04, beta=0.45, split_d=split_d)
            M_c = fast_primal_ridge(Zsp[tr], Y_coati[tr])
            Zc = 0.5 * M_c(U_opt).float() + 0.5 * fit_rbf_pred(Zsp[tr], Y_coati[tr], U_opt).float()
            Zc = Zc * (tn_coati / (Zc.norm(dim=1, keepdim=True) + 1e-8))
            smis_c = decode_coati_lc16_clean(enc, tok, Zc, excl, pcat, bcat, n_stoch=16)
            dk = {}
            with ProcessPoolExecutor(max_workers=8) as ex:
                for s, v in ex.map(_dock_vina, [(held, s) for s in smis_c]):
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
            for c in rows_a:
                fp = mfg.GetFingerprint(Chem.MolFromSmiles(c["smiles"]))
                if all(DataStructs.TanimotoSimilarity(fp, pf) < 0.72 for pf in pfps):
                    picked.append(c); pfps.append(fp)
                if len(picked) == 5: break
            for j, c in enumerate(picked):
                c["label"] = f"vbz_{held}_{arm_lbl}_{j}"
            panel.extend(picked)

        p_pan = ROOT / f"data/boltz_panel_virt_bz_denoised_{held}.json"
        p_pan.write_text(json.dumps(panel, indent=2) + "\n")
        print(
            f"[VIRT-BZ LOPO {held.upper()}] Vina R2: PX={r2_tbl['U_px_native']['vina_loo_r2']:+.3f} -> VirtBZ={r2_tbl['U_virt_bz_lopo']['vina_loo_r2']:+.3f} (Cat={r2_tbl['U_px_plus_virt_bz_lopo']['vina_loo_r2']:+.3f}, RealBZ={r2_tbl['U_bz_real_oracle']['vina_loo_r2']:+.3f}) | "
            f"-AffV R2: PX={r2_tbl['U_px_native'].get('boltz2_neg_affv_loo_r2',0):+.3f} -> VirtBZ={r2_tbl['U_virt_bz_lopo'].get('boltz2_neg_affv_loo_r2',0):+.3f} (RealBZ={r2_tbl['U_bz_real_oracle'].get('boltz2_neg_affv_loo_r2',0):+.3f}) | "
            f"Panel n={len(panel)} meanVina={np.mean([x['vina'] for x in panel]):.2f} ({time.time()-tt0:.0f}s)",
            flush=True,
        )
        out["part1_lopo_virtual_bz_denoiser"][held] = {"r2_table": r2_tbl, "panel_n": len(panel), "n_bz": len(bz_idx)}

    # ==================== PART 2: COMPLETE 8/8 DBMOL ZERO-SHOT LOPO (2V3D & 5L2M) ====================
    print("\n=== PART 2: 6-PROTEIN UNIVERSAL BRIDGE ZERO-SHOT ON 2V3D & 5L2M ===", flush=True)
    X_pool_raw = torch.cat([px_data[t]["X"][px_data[t]["tr"]] for t in STD6], dim=0)
    X_pool_ctr = torch.cat([px_data[t]["X"][px_data[t]["tr"]] - px_data[t]["X"][px_data[t]["tr"]].mean(0, keepdim=True) for t in STD6], dim=0)
    X1_pool = torch.cat([px_data[t]["X1"] for t in STD6], dim=0)
    X2_pool = torch.cat([px_data[t]["X2"] for t in STD6], dim=0)
    Y_pool = torch.cat([Y_coati[px_data[t]["tr"]] for t in STD6], dim=0)

    M_raw6 = fast_primal_ridge(X_pool_raw, Y_pool)
    st_p6 = stats_from_noise_cov(X_pool_raw, X1_pool, X2_pool, eta=0.85)
    Wp6, _ = st_p6.whitener(0.10)
    M_nw6 = fast_primal_ridge(F.normalize(((X_pool_raw.to(maps.DT) - st_p6.mu) @ Wp6).float(), dim=1), Y_pool)

    st_c6 = stats_from_noise_cov(X_pool_ctr, X1_pool, X2_pool, eta=0.85)
    Wc6, _ = st_c6.whitener(0.10)
    M_cnw6 = fast_primal_ridge(F.normalize(((X_pool_ctr.to(maps.DT) - st_c6.mu) @ Wc6).float(), dim=1), Y_pool)

    for held in EXTRA2:
        tr = px_data[held]["tr"]; te = px_data[held]["te"]
        X_te = px_data[held]["X"][te]; Y_te = Y_coati[te]
        te_smis = [all_smis[int(i)] for i in te]
        sub_s = te_smis[:128]
        def ev(Yh):
            r = eval_pred(Yh, Y_te)
            dec = decode_coati_batch(enc, tok, Yh[:128].float(), device="cpu", batch_size=32, inv_temp=10.0, k=1, noise_scale=0.0)
            r.update(eval_smis(dec, sub_s, mfg))
            return r
        r_raw = ev(M_raw6(X_te).float())
        r_nw = ev(M_nw6(F.normalize(((X_te.to(maps.DT) - st_p6.mu) @ Wp6).float(), dim=1)).float())
        rng0 = np.random.RandomState(17)
        u32 = tr[rng0.choice(len(tr), size=32, replace=False)]
        mu32 = px_data[held]["X"][u32].mean(0, keepdim=True)
        r_u32 = ev(M_cnw6(F.normalize((((X_te - mu32).to(maps.DT) - st_c6.mu) @ Wc6).float(), dim=1)).float())
        M_ub = fast_primal_ridge(px_data[held]["U"][tr], Y_coati[tr])
        Yh_ub = 0.5 * M_ub(px_data[held]["U"][te]).float() + 0.5 * fit_rbf_pred(px_data[held]["U"][tr], Y_coati[tr], px_data[held]["U"][te]).float()
        r_ub = ev(Yh_ub)

        few = {}
        for N in [16, 32, 64, 128]:
            u_l, s_l = [], []
            for d_i in range(3):
                rng = np.random.RandomState(17 + 100 * d_i + N)
                sub = np.sort(rng.choice(tr, size=N, replace=False))
                Xs, Ys = px_data[held]["X"][sub], Y_coati[sub]
                mus = Xs.mean(0, keepdim=True)
                Usc = F.normalize((((Xs - mus).to(maps.DT) - st_c6.mu) @ Wc6).float(), dim=1)
                Utec = F.normalize((((X_te - mus).to(maps.DT) - st_c6.mu) @ Wc6).float(), dim=1)
                Mres = maps.fit_ridge(Usc, Ys - M_cnw6(Usc).float())
                u_l.append(eval_pred(M_cnw6(Utec).float() + Mres(Utec).float(), Y_te))
                s_l.append(eval_pred(maps.fit_ridge(Xs, Ys)(X_te).float(), Y_te))
            few[str(N)] = {
                "universal_plus_res": {"r1": round(float(np.mean([x["r1"] for x in u_l])), 2), "fve": round(float(np.mean([x["fve"] for x in u_l])), 4)},
                "from_scratch": {"r1": round(float(np.mean([x["r1"] for x in s_l])), 2), "fve": round(float(np.mean([x["fve"] for x in s_l])), 4)},
            }
        print(
            f"[LOPO HELD={held.upper():4s}] ZERO-SHOT(N=0): Raw={r_raw['r1']:5.1f}% | PoolNW={r_nw['r1']:5.1f}% | "
            f"UnlabRecenter32={r_u32['r1']:5.1f}%(FVE={r_u32['fve']:+.3f},DecTan={r_u32['dec_tan_mean']:.3f}) | "
            f"N=32(Univ+Res={few['32']['universal_plus_res']['r1']:5.1f}% vs Scratch={few['32']['from_scratch']['r1']:5.1f}%) | Full1536={r_ub['r1']:5.1f}%",
            flush=True,
        )
        out["part2_extra2_zeroshot_8p"][held] = {
            "zero_shot_raw_universal": r_raw, "zero_shot_pooled_nw_universal": r_nw,
            "unlabeled_recenter_k32": r_u32, "upper_bound_full1536": r_ub, "few_shot": few,
        }

    out["total_elapsed_s"] = round(time.time() - t0, 1)
    p_out = ROOT / "results/exp_lopo_virtual_bz_denoiser_and_8p_zeroshot.json"
    p_out.write_text(json.dumps(out, indent=2))
    print(f"SAVED {p_out} in {out['total_elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()

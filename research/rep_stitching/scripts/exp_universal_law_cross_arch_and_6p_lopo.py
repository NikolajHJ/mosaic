"""Frontier E — Cross-Architecture Universality Law of Zero-Shot Cross-Protein Stitching
AND Completing the 6/6 Statistically Powered N=64 LOPO De Novo Benchmark (adding 2IOK & 3A2I):

Part 1 — Cross-Architecture Universality Proof (2 Protein Encoders x 2 Molecular Decoders = 4 Pairs!):
  Tests whether Zero-Shot Cross-Protein Universal Representation Stitching (N_paired = 0 + k_unlab=32
  recentering, plus K=1->2->3->... phase transition) is a GENERAL GEOMETRIC LAW across:
    Pair 1: Protenix Base -> COATI 142M      (8/8 DBMol targets; K in {1,2,3,5,7})
    Pair 2: Protenix Base -> VAE-v3-Broad    (8/8 DBMol targets; K in {1,2,3,5,7} + k_unlab sweep!)
    Pair 3: Boltz-2 Trunk -> COATI 142M      (4/4 targets: BRD4, 2P15, 3ZME, 4ZZN; K in {1,2,3} + k_unlab sweep!)
    Pair 4: Boltz-2 Trunk -> VAE-v3-Broad    (4/4 targets: BRD4, 2P15, 3ZME, 4ZZN; K in {1,2,3} + k_unlab sweep!)

Part 2 — Complete 6/6 Well-Folded Target Real Boltz-2 N=64 LOPO Panels (Adding 2IOK & 3A2I!):
  Generates strictly Zero-Boltz-2, 100% PAINS+Brenk-free, 100% Non-VAE (COATI 142M) N=64 LOPO panels
  (matching our exact BRD4/2P15/3ZME/4ZZN protocol!) for 2IOK and 3A2I:
    - boltz_panel_lopo_zeroshot_{2iok,3a2i}.json  (LOPO_ZeroShotBridge_N64GP + LOPO_UnivPlusRes64_N64GP)
    - boltz_panel_lopo_topvina64_{2iok,3a2i}.json (LOPO_ZeroShot_TopVina64 + LOPO_UnivRes64_TopVina64)
  Enables an exact 6/6 paired Wilcoxon statistical test (p = 0.0312 attainable!) for 24x-cheaper N=64 LOPO!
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
from diag1_vae_decoder_ceiling import safe_encode_selfies
from dock_pilot1_vina import dock_one
from exp_coati_denovo_pilot import optimize_gp_points
from exp_coati_r2_medchem_clean import build_cats, encode_coati_safe
from exp_nonvae_coati_single_6p import decode_coati_lc16_clean
from exp_zero_shot_lopo_universal_bridge import fast_primal_ridge
from ks import maps
from pilot1_stitch_eval import stats_from_noise_cov
from pilot12_boltz2_multimodel_cpu import build_views, eval_pred
from pilot4_boltz2_guided_embed_opt import DifferentiableRBFGP
from train_selfies_vae import SelfiesVAE

RDLogger.DisableLog("rdApp.*")
ROOT = Path("/work3/s224177/stitching_mol_20261219")
ALL8 = ["brd4", "2p15", "3zme", "4zzn", "2iok", "3a2i", "2v3d", "5l2m"]
STD6 = ["brd4", "2p15", "3zme", "4zzn", "2iok", "3a2i"]
MUL4 = ["brd4", "2p15", "3zme", "4zzn"]
EXTRA_GEN2 = ["2iok", "3a2i"]


def _dock_vina(t_s):
    target, smi = t_s
    try:
        res = dock_one((0, smi, target))
        return smi, res.get("vina")
    except Exception:
        return smi, None


def eval_pair_universality(pair_name, targets, src_data, Y_all, ok_y, eta, ks_list):
    """Run exact K-protein scaling, k_unlabeled recentering curve, and Full-1536 ceiling for any (ProteinEnc, MolDec) pair."""
    k_res = {str(K): {"raw_r1": [], "rec32_r1": [], "rec32_fve": []} for K in ks_list}
    ku_list = [0, 4, 8, 16, 32, 64, 128]
    ku_res = {str(ku): {"r1": [], "fve": []} for ku in ku_list}
    ub_r1, ub_fve = [], []
    per_tgt = {}

    for held in targets:
        others = [t for t in targets if t != held]
        ok_h = src_data[held]["ok"] & ok_y
        tr_h = np.array([i for i in range(1536) if ok_h[i]])
        te_h = np.array([i for i in range(1536, len(ok_h)) if ok_h[i]])
        Xh_te = src_data[held]["X"][te_h]; Yh_te = Y_all[te_h]

        # Upper bound N=1,536 on held target
        st_h = stats_from_noise_cov(src_data[held]["X"][tr_h], src_data[held]["X1"], src_data[held]["X2"], eta=eta)
        Wh, _ = st_h.whitener(0.10)
        Uh_tr = F.normalize(((src_data[held]["X"][tr_h].to(maps.DT) - st_h.mu) @ Wh).float(), dim=1)
        Uh_te = F.normalize(((Xh_te.to(maps.DT) - st_h.mu) @ Wh).float(), dim=1)
        r_ub = eval_pred(fast_primal_ridge(Uh_tr, Y_all[tr_h])(Uh_te), Yh_te)
        ub_r1.append(r_ub["r1"]); ub_fve.append(r_ub["fve"])

        max_K = max(ks_list)
        for K in ks_list:
            n_draws = 1 if K == len(others) else min(3, len(others))
            for d_i in range(n_draws):
                rng = np.random.RandomState(50 * K + d_i + targets.index(held))
                src_list = others if K == len(others) else list(rng.choice(others, size=K, replace=False))
                Xp_raw, Xp_ctr, X1p, X2p, Yp = [], [], [], [], []
                for s in src_list:
                    oks = src_data[s]["ok"] & ok_y
                    trs = np.array([i for i in range(1536) if oks[i]])
                    Xs = src_data[s]["X"][trs]
                    Xp_raw.append(Xs)
                    Xp_ctr.append(Xs - Xs.mean(0, keepdim=True))
                    X1p.append(src_data[s]["X1"]); X2p.append(src_data[s]["X2"])
                    Yp.append(Y_all[trs])
                Xp_raw = torch.cat(Xp_raw, dim=0); Xp_ctr = torch.cat(Xp_ctr, dim=0)
                X1p = torch.cat(X1p, dim=0); X2p = torch.cat(X2p, dim=0); Yp = torch.cat(Yp, dim=0)

                r_raw = eval_pred(fast_primal_ridge(Xp_raw, Yp)(Xh_te), Yh_te)
                st_c = stats_from_noise_cov(Xp_ctr, X1p, X2p, eta=eta)
                Wc, _ = st_c.whitener(0.10)
                Up_ctr = F.normalize(((Xp_ctr.to(maps.DT) - st_c.mu) @ Wc).float(), dim=1)
                m_cnw = fast_primal_ridge(Up_ctr, Yp)

                rng_u = np.random.RandomState(17)
                u32 = tr_h[rng_u.choice(len(tr_h), size=32, replace=False)]
                mu32 = src_data[held]["X"][u32].mean(0, keepdim=True)
                Uh_32 = F.normalize((((Xh_te - mu32).to(maps.DT) - st_c.mu) @ Wc).float(), dim=1)
                r_rec32 = eval_pred(m_cnw(Uh_32), Yh_te)

                k_res[str(K)]["raw_r1"].append(r_raw["r1"])
                k_res[str(K)]["rec32_r1"].append(r_rec32["r1"])
                k_res[str(K)]["rec32_fve"].append(r_rec32["fve"])

                if K == max_K:
                    per_tgt[held] = {"raw_r1": r_raw["r1"], "rec32_r1": r_rec32["r1"], "rec32_fve": r_rec32["fve"], "ub1536_r1": r_ub["r1"]}
                    mu_pool = Xp_raw.mean(0, keepdim=True)
                    for ku in ku_list:
                        if ku == 0:
                            Uh_k = F.normalize((((Xh_te - mu_pool).to(maps.DT) - st_c.mu) @ Wc).float(), dim=1)
                            rk = eval_pred(m_cnw(Uh_k), Yh_te)
                            ku_res[str(ku)]["r1"].append(rk["r1"]); ku_res[str(ku)]["fve"].append(rk["fve"])
                        else:
                            sr1, sfv = [], []
                            for ud in range(3):
                                rgu = np.random.RandomState(17 + 29 * ud + ku)
                                uidx = tr_h[rgu.choice(len(tr_h), size=min(ku, len(tr_h)), replace=False)]
                                muk = src_data[held]["X"][uidx].mean(0, keepdim=True)
                                Uh_k = F.normalize((((Xh_te - muk).to(maps.DT) - st_c.mu) @ Wc).float(), dim=1)
                                rk = eval_pred(m_cnw(Uh_k), Yh_te)
                                sr1.append(rk["r1"]); sfv.append(rk["fve"])
                            ku_res[str(ku)]["r1"].append(float(np.mean(sr1))); ku_res[str(ku)]["fve"].append(float(np.mean(sfv)))

    summary = {
        "k_scaling": {
            str(K): {
                "raw_r1": round(float(np.mean(k_res[str(K)]["raw_r1"])), 2),
                "rec32_r1": round(float(np.mean(k_res[str(K)]["rec32_r1"])), 2),
                "rec32_fve": round(float(np.mean(k_res[str(K)]["rec32_fve"])), 4),
            }
            for K in ks_list
        },
        "k_unlab_curve": {
            str(ku): {
                "r1": round(float(np.mean(ku_res[str(ku)]["r1"])), 2),
                "fve": round(float(np.mean(ku_res[str(ku)]["fve"])), 4),
            }
            for ku in ku_list
        },
        "upper_bound_1536": {"r1": round(float(np.mean(ub_r1)), 2), "fve": round(float(np.mean(ub_fve)), 4)},
        "per_target": per_tgt,
    }
    max_s = summary["k_scaling"][str(max(ks_list))]
    k1_s = summary["k_scaling"]["1"]
    print(
        f"[{pair_name:28s}] K=1 Rec32={k1_s['rec32_r1']:5.2f}% -> K={max(ks_list)} Raw={max_s['raw_r1']:5.2f}% | "
        f"UnlabRec32={max_s['rec32_r1']:5.2f}%(FVE={max_s['rec32_fve']:+.4f}) vs Full1536={summary['upper_bound_1536']['r1']:5.2f}% "
        f"(recovers {100*max_s['rec32_r1']/max(1e-6, summary['upper_bound_1536']['r1']):.1f}%!) | "
        f"k_unlab(0/4/16/32/128)={summary['k_unlab_curve']['0']['r1']:.1f}/{summary['k_unlab_curve']['4']['r1']:.1f}/"
        f"{summary['k_unlab_curve']['16']['r1']:.1f}/{summary['k_unlab_curve']['32']['r1']:.1f}/{summary['k_unlab_curve']['128']['r1']:.1f}%",
        flush=True,
    )
    return summary


def main():
    t0 = time.time()
    torch.set_num_threads(8)
    pcat, bcat = build_cats()
    mfg = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)

    mols = json.loads((ROOT / "data/pilot1_molecules.json").read_text())
    all_smis = [Chem.MolToSmiles(Chem.MolFromSmiles(x["smiles"]), canonical=True, isomericSmiles=False) for x in mols]
    n_mols = len(all_smis)

    # Encode both molecular decoders: VAE-v3-Broad & COATI 142M
    ckpt = torch.load(ROOT / "models/selfies_vae_chem_v3_broad_z192.pt", map_location="cpu", weights_only=True)
    vocab, max_len = ckpt["vocab"], ckpt["max_len"]
    tok2id = {t: i for i, t in enumerate(vocab)}
    vae = SelfiesVAE(len(vocab), ckpt["emb_dim"], ckpt["hid_dim"], ckpt["z_dim"], max_len).eval()
    vae.load_state_dict(ckpt["state_dict"])
    xt = safe_encode_selfies([m["selfies"] for m in mols], tok2id, max_len)
    with torch.no_grad():
        Y_v3 = vae.encode(xt.long())[0].float()
    ok_v3 = np.ones(n_mols, dtype=bool)
    del vae

    enc, tok = load_e3gnn_smiles_clip_e2e(str(ROOT / "external/coati/grande_closed.pkl"), device="cpu")
    enc.eval()
    Y_coati, ok_coati = encode_coati_safe(enc, tok, all_smis)

    # Load all 8 Protenix Base & 4 Boltz-2 trunks
    px_data, bz_data = {}, {}
    for tgt in ALL8:
        pm = np.load(ROOT / f"data/protenix_base_{tgt}_main.npz")
        pn = np.load(ROOT / f"data/protenix_base_{tgt}_noise2.npz")
        ok = pm["ok"][:n_mols].copy()
        tr = np.array([i for i in range(1536) if ok[i]])
        X, X1, X2, _ = build_views(pm, pn, n_mols, tr, ok)
        vina_rows = {r["idx"]: r for r in json.loads((ROOT / f"data/pilot1_vina_{tgt}.json").read_text())}
        vina_arr = np.array([float(vina_rows[i]["vina"]) if i in vina_rows and vina_rows[i].get("ok") else 0.0 for i in range(n_mols)])
        px_data[tgt] = {"ok": ok, "X": X.float(), "X1": X1.float(), "X2": X2.float(), "px_c": np.asarray(pm["contact_prob"][:n_mols], dtype=np.float64), "vina": vina_arr}
        if tgt in MUL4:
            bm = np.load(ROOT / f"data/boltz2_{tgt}_main.npz")
            bn = np.load(ROOT / f"data/boltz2_{tgt}_noise2.npz")
            okb = bm["ok"][:n_mols].copy()
            trb = np.array([i for i in range(1536) if okb[i]])
            Xb, Xb1, Xb2, _ = build_views(bm, bn, n_mols, trb, okb)
            bz_data[tgt] = {"ok": okb, "X": Xb.float(), "X1": Xb1.float(), "X2": Xb2.float()}

    print("=== PART 1: 4-PAIR CROSS-ARCHITECTURE ZERO-SHOT UNIVERSALITY LAW ===", flush=True)
    univ_law = {
        "protenix_to_coati_8p": eval_pair_universality("ProtenixBase -> COATI142M", ALL8, px_data, Y_coati, ok_coati, eta=0.85, ks_list=[1, 2, 3, 5, 7]),
        "protenix_to_vaev3_8p": eval_pair_universality("ProtenixBase -> VAE-v3", ALL8, px_data, Y_v3, ok_v3, eta=0.85, ks_list=[1, 2, 3, 5, 7]),
        "boltz2_to_coati_4p": eval_pair_universality("Boltz2Trunk  -> COATI142M", MUL4, bz_data, Y_coati, ok_coati, eta=1.00, ks_list=[1, 2, 3]),
        "boltz2_to_vaev3_4p": eval_pair_universality("Boltz2Trunk  -> VAE-v3", MUL4, bz_data, Y_v3, ok_v3, eta=1.00, ks_list=[1, 2, 3]),
    }

    # ==================== PART 2: GENERATE 2IOK & 3A2I N=64 LOPO PANELS FOR 6/6 WILCOXON! ====================
    print("\n=== PART 2: GENERATING 2IOK & 3A2I N=64 LOPO PANELS (COMPLETING 6/6 WELL-FOLDED BENCHMARK) ===", flush=True)
    panel_stats = {}
    for held in EXTRA_GEN2:
        others = [t for t in STD6 if t != held]
        Xp_ctr = torch.cat([px_data[t]["X"][np.array([i for i in range(1536) if (px_data[t]["ok"] & ok_coati)[i]])] - px_data[t]["X"][np.array([i for i in range(1536) if (px_data[t]["ok"] & ok_coati)[i]])].mean(0, keepdim=True) for t in others], dim=0)
        X1p = torch.cat([px_data[t]["X1"] for t in others], dim=0)
        X2p = torch.cat([px_data[t]["X2"] for t in others], dim=0)
        Yp = torch.cat([Y_coati[np.array([i for i in range(1536) if (px_data[t]["ok"] & ok_coati)[i]])] for t in others], dim=0)
        tn = float(Yp.norm(dim=1).mean().item())
        st_c = stats_from_noise_cov(Xp_ctr, X1p, X2p, eta=0.85)
        Wc, _ = st_c.whitener(0.10)
        Up_ctr = F.normalize(((Xp_ctr.to(maps.DT) - st_c.mu) @ Wc).float(), dim=1)
        M_univ = fast_primal_ridge(Up_ctr, Yp)

        ok_h = px_data[held]["ok"] & ok_coati
        tr_h = np.array([i for i in range(1536) if ok_h[i]])
        vina_h = px_data[held]["vina"]
        px_c_h = px_data[held]["px_c"]

        # Mode A: Random N=64 (matching boltz_panel_lopo_zeroshot_*)
        rng_r = np.random.RandomState(17)
        sub64_rand = np.sort(rng_r.choice(tr_h, size=64, replace=False))
        # Mode B: TopVina N=64 (48 top Vina + 16 diverse, matching boltz_panel_lopo_topvina64_*)
        ord_v = tr_h[np.argsort(vina_h[tr_h])]
        sub64_tv = np.sort(np.concatenate([ord_v[:48], np.random.RandomState(17).choice(ord_v[48:], size=16, replace=False)]))

        for mode_tag, sub64, arm_zs, arm_res, prefix in [
            ("zeroshot", sub64_rand, "LOPO_ZeroShotBridge_N64GP", "LOPO_UnivPlusRes64_N64GP", "lopo"),
            ("topvina64", sub64_tv, "LOPO_ZeroShot_TopVina64", "LOPO_UnivRes64_TopVina64", "lopotv64"),
        ]:
            Xs = px_data[held]["X"][sub64]
            mus = Xs.mean(0, keepdim=True)
            Us = F.normalize((((Xs - mus).to(maps.DT) - st_c.mu) @ Wc).float(), dim=1)
            def zs(a): return (a - a.mean()) / (a.std() + 1e-8)
            y64 = torch.tensor(
                0.35 * zs(px_c_h[sub64]) - 0.70 * zs(vina_h[sub64])
                + 0.25 * zs(np.array([float(mols[int(i)]["qed"]) for i in sub64]))
                - 0.25 * np.abs(np.array([float(mols[int(i)]["heavy_atoms"]) for i in sub64]) - 27.0) / 6.0,
                dtype=torch.float32,
            )
            gp64 = DifferentiableRBFGP(Us, y64)
            top_i = torch.topk(y64, 16).indices
            torch.manual_seed(17)
            U_opt = optimize_gp_points(Us, gp64, Us[top_i] + 0.05 * torch.randn_like(Us[top_i]), n_steps=80, lr=0.04, beta=0.45, split_d=None)
            Z_zs = M_univ(U_opt).float()
            Z_zs = Z_zs * (tn / (Z_zs.norm(dim=1, keepdim=True) + 1e-8))
            M_res = maps.fit_ridge(Us, Y_coati[sub64] - M_univ(Us).float())
            Z_res = M_univ(U_opt).float() + M_res(U_opt).float()
            Z_res = Z_res * (tn / (Z_res.norm(dim=1, keepdim=True) + 1e-8))

            excl = set(all_smis[int(i)] for i in sub64)
            panel = []
            for arm_lbl, Zc in [(arm_zs, Z_zs), (arm_res, Z_res)]:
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
                    c["label"] = f"{prefix}_{held}_{arm_lbl}_{j}"
                panel.extend(picked)
            p_pan = ROOT / f"data/boltz_panel_lopo_{mode_tag}_{held}.json"
            p_pan.write_text(json.dumps(panel, indent=2) + "\n")
            mv = round(float(np.mean([x["vina"] for x in panel])), 3) if panel else None
            print(f"  SAVED {p_pan} (n={len(panel)}, meanVina={mv})", flush=True)
            panel_stats[f"{held}_{mode_tag}"] = {"n": len(panel), "mean_vina": mv}

    out = {"part1_cross_arch_universality_law": univ_law, "part2_extra_gen2_panels": panel_stats, "elapsed_s": round(time.time() - t0, 1)}
    p_out = ROOT / "results/exp_universal_law_cross_arch_and_6p_lopo.json"
    p_out.write_text(json.dumps(out, indent=2))
    print(f"SAVED {p_out} in {out['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()

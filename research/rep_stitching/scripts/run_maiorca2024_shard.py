import argparse, json, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
sys.path.insert(0, "/work3/s224177/stitching_mol_20261219/scripts")
import exp_maiorca2024_irp_benchmark as mb
import numpy as np, torch, torch.nn.functional as F
from rdkit import Chem, DataStructs
from rdkit.Chem import Descriptors, QED, rdFingerprintGenerator
from rdkit.Contrib.SA_Score import sascorer
from pilot12_boltz2_multimodel_cpu import build_views
from pilot4_boltz2_guided_embed_opt import DifferentiableRBFGP

ROOT = mb.ROOT

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", nargs="+", required=True, help="mode:target pairs e.g. single:2p15 multi:brd4")
    args = ap.parse_args()
    t0 = time.time()
    torch.set_num_threads(8)
    mols = json.loads((ROOT / "data/pilot1_molecules.json").read_text())
    n_mols = len(mols)
    all_smis = [Chem.MolToSmiles(Chem.MolFromSmiles(m["smiles"]), canonical=True, isomericSmiles=False) for m in mols]
    mfg = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    pains_cat, brenk_cat = mb.build_filters()
    vae, vocab, tok2id, max_len, Y_all = mb.load_vae("selfies_vae_chem_v3_broad_z192.pt", mols)

    for pair in args.pairs:
        mode, tgt = pair.split(":")
        px_main = np.load(ROOT / f"data/protenix_base_{tgt}_main.npz")
        px_n2 = np.load(ROOT / f"data/protenix_base_{tgt}_noise2.npz")
        ok = px_main["ok"][:n_mols].copy()
        if mode == "multi":
            bz_main = np.load(ROOT / f"data/boltz2_{tgt}_main.npz")
            bz_n2 = np.load(ROOT / f"data/boltz2_{tgt}_noise2.npz")
            ok = ok & bz_main["ok"][:n_mols]
        tr_idx = np.array([i for i in range(1536) if ok[i]])
        te_idx = np.array([i for i in range(1536, n_mols) if ok[i]])
        gt_smis = [all_smis[i] for i in te_idx]
        exclude_smis = set(all_smis[i] for i in tr_idx)

        X_px, _, _, _ = build_views(px_main, px_n2, n_mols, tr_idx, ok)
        if mode == "multi":
            X_bz, _, _, _ = build_views(bz_main, bz_n2, n_mols, tr_idx, ok)
            X_all = torch.cat([X_px, X_bz], dim=1)
        else:
            X_all = X_px

        p1, Xs, fitted = mb.eval_scaling_and_full(X_all, Y_all, tr_idx, te_idx, gt_smis, vae, vocab, max_len, mfg)
        for mn in ("maiorca2024_irp_pinv_raw", "maiorca2024_irp_pinv", "maiorca2024_irp_cosmatch", "relrep_ridge_hybrid"):
            r = p1["full_1536"][mn]
            print(f"[{mode:6s} {tgt.upper():4s} | {mn:24s}] R@1={r['r1']:6.2f}% FVE={r['fve']:+.4f} cos={r['cos']:.3f} norm={r['norm_ratio']:.2f} DecTan={r['dec_tan_mean']:.4f} Exact={r['exact_n']}", flush=True)

        vina_rows = {r["idx"]: r for r in json.loads((ROOT / f"data/pilot1_vina_{tgt}.json").read_text())}
        px_c = np.asarray(px_main["contact_prob"][:n_mols], dtype=np.float64)[tr_idx]
        v_tr = np.array([float(vina_rows[int(i)]["vina"]) if int(i) in vina_rows and vina_rows[int(i)].get("ok") else -6.0 for i in tr_idx])
        q_tr = np.array([float(mols[int(i)]["qed"]) for i in tr_idx])
        def zs(a): return (a - a.mean()) / (a.std() + 1e-8)
        if mode == "multi":
            bz_c = np.asarray(bz_main["pocket_contact_mean"][:n_mols], dtype=np.float64)[tr_idx]
            y_obj = torch.tensor(0.30 * zs(px_c) + 0.30 * zs(bz_c) - 0.50 * zs(v_tr) + 0.25 * zs(q_tr), dtype=torch.float32)
        else:
            y_obj = torch.tensor(0.50 * zs(px_c) - 0.50 * zs(v_tr) + 0.25 * zs(q_tr), dtype=torch.float32)

        X_tr_n = F.normalize(Xs[tr_idx], dim=1)
        gp = DifferentiableRBFGP(X_tr_n, y_obj)
        torch.manual_seed(17)
        U_opt = mb.optimize_anticollapse_gp(X_tr_n, gp, y_obj, n_pts=32, n_steps=75, lr=0.035, beta=0.5)
        U_opt_s = U_opt * float(Xs[tr_idx].norm(dim=1).mean().item())

        arms_smis = {mn: mb.decode_lc16(vae, vocab, tok2id, max_len, fitted[mn](U_opt_s), exclude_smis) for mn in ("maiorca2024_irp_pinv", "maiorca2024_irp_cosmatch")}
        all_u = list(dict.fromkeys(s for sl in arms_smis.values() for s in sl))
        dock_map = {}
        with ProcessPoolExecutor(max_workers=8) as ex:
            for smi, dres in ex.map(mb._dock_cnn_worker, [(tgt, s) for s in all_u]):
                if dres.get("ok"):
                    dock_map[smi] = dres

        panel, gen_stats = [], {}
        for mn, sl in arms_smis.items():
            scored, p_c, b_c, pb_c = [], 0, 0, 0
            for s in sl:
                m = Chem.MolFromSmiles(s)
                if m is None: continue
                hp, hb = pains_cat.HasMatch(m), brenk_cat.HasMatch(m)
                if not hp: p_c += 1
                if not hb: b_c += 1
                if (not hp) and (not hb): pb_c += 1
                if s not in dock_map: continue
                dr = dock_map[s]
                q, sa, mw = float(QED.qed(m)), float(sascorer.calculateScore(m)), float(Descriptors.MolWt(m))
                scored.append({
                    "arm": mn, "smiles": s, "vina": round(float(dr["vina"]), 3),
                    "cnn_score": round(float(dr["cnn_score"]), 4) if dr.get("cnn_score") is not None else None,
                    "cnn_aff": round(float(dr["cnn_aff"]), 3) if dr.get("cnn_aff") is not None else None,
                    "qed": round(q, 3), "sa": round(sa, 3), "mw": round(mw, 1),
                    "pains_free": not hp, "brenk_free": not hb,
                    "rank_sc": -float(dr["vina"]) + 1.8 * q - 0.5 * sa,
                })
            scored.sort(key=lambda x: -x["rank_sc"])
            picked, pfps = [], []
            for c in scored:
                fp = mfg.GetFingerprint(Chem.MolFromSmiles(c["smiles"]))
                if all(DataStructs.TanimotoSimilarity(fp, pf) < 0.70 for pf in pfps):
                    picked.append(c); pfps.append(fp)
                if len(picked) == 5: break
            for j, c in enumerate(picked):
                c["label"] = f"m24_{mode}_{tgt}_{mn}_{j}"
                panel.append(c)
            ns = max(1, len(sl))
            gen_stats[mn] = {
                "n_uniq": len(sl), "pains_free_pct": round(100.0 * p_c / ns, 1),
                "brenk_free_pct": round(100.0 * b_c / ns, 1), "pains_brenk_free_pct": round(100.0 * pb_c / ns, 1),
                "unfilt_vina_mean": round(float(np.mean([c["vina"] for c in scored])), 2) if scored else None,
                "unfilt_cnn_mean": round(float(np.mean([c["cnn_score"] for c in scored if c["cnn_score"] is not None])), 3) if scored else None,
                "top5_vina_mean": round(float(np.mean([c["vina"] for c in picked])), 2) if picked else None,
                "top5_cnn_mean": round(float(np.mean([c["cnn_score"] for c in picked if c["cnn_score"] is not None])), 3) if picked else None,
            }
        (ROOT / f"data/pub_panel_maiorca2024_{mode}_{tgt}.json").write_text(json.dumps(panel, indent=2) + "\n")
        (ROOT / f"results/exp_maiorca2024_{mode}_{tgt}.json").write_text(json.dumps({"mode": mode, "target": tgt, "part1": p1, "part2_gen": gen_stats}, indent=2) + "\n")
        print(f"Saved shard {mode}:{tgt} ({len(panel)} panel mols) at {time.time()-t0:.1f}s", flush=True)

if __name__ == "__main__":
    main()

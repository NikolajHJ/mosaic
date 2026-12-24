"""Phase 12B Compute-Matched Classical Baseline: Vina-500 -> Top-108 (v4.10 Dual-MSA, 216 co-folds).

Eliminates the 3.6x compute & MSA confound present when comparing Phase 3/6 `Vina-500 -> Top-60`
(60 single-sequence Boltz-2 calls) against `v4.8/v4.9/v4.10` Dual-MSA (108 Boltz-2 MSA + 108
Protenix-Base MSA = 216 co-folds). Uses the exact cached Vina-500 screen (`seed=20261222`) from
`shared_cache/vina_search_cache`, selects the top 108 Vina-docked ZINC-10k ligands per target,
scores ALL 108 with the exact `v4.10` Dual-MSA oracle (`gate_floor=0.15`), selects the top-3
diverse elites (`max_tan=0.65`), and evaluates them under the exact `v4.10` held-out 3-oracle
(2-seed BZ_std, 2-seed BZ_MSA with official 0.75x PoseBusters & MMFF94 strain, PX_MSA, 2-seed GNINA).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import statistics
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from rdkit import Chem, DataStructs, rdBase
from rdkit.Chem import AllChem

rdBase.DisableLog("rdApp.*")

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
import chem_v4 as cv4
import oracles_v4 as orc
import run_phase2_benchmark as p2
import run_phase4_v43 as p4


def load_vina500_top_n(
    zinc_path: Path,
    vina_cache: Path,
    targets: list[str],
    *,
    n_screen: int = 500,
    top_n: int = 108,
) -> dict[str, list[dict]]:
    lib_smis = [ln.strip() for ln in zinc_path.read_text().splitlines() if ln.strip()]
    rng = random.Random(20261222)
    sample_smis = rng.sample(lib_smis, min(n_screen, len(lib_smis)))
    out: dict[str, list[dict]] = {}
    for t in targets:
        rows = []
        for smi in sample_smis:
            cid = f"{t}_{hashlib.sha256(f'vina_search:{t}:{smi}'.encode()).hexdigest()[:16]}"
            rp = vina_cache / cid / "result.json"
            if not rp.exists():
                continue
            d = json.loads(rp.read_text())
            if d.get("status") == "ok" and d.get("vina") is not None:
                rows.append({"smi": smi, "vina": float(d["vina"])})
        rows.sort(key=lambda x: x["vina"])
        out[t] = rows[:top_n]
        print(
            f"  [VINA-500 CACHE {t}] loaded {len(rows)}/{len(sample_smis)} -> top {len(out[t])} "
            f"(best={out[t][0]['vina']:+.2f}, #{len(out[t])}={out[t][-1]['vina']:+.2f})",
            flush=True,
        )
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["score_gpu", "eval_gnina", "finalize"], required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--shared-cache", type=Path, required=True)
    ap.add_argument("--zinc", type=Path, required=True)
    ap.add_argument("--fix-dirs", type=str, required=True)
    ap.add_argument("--msa-dir", type=Path, required=True)
    ap.add_argument("--targets", type=str, default="36en,9o0z")
    ap.add_argument("--top-n", type=int, default=108)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    t_list = [x.strip() for x in args.targets.split(",") if x.strip()]
    args.out_dir.mkdir(exist_ok=True, parents=True)
    assets = p4.load_assets(args.fix_dirs, t_list)

    bz_msa_cache = args.shared_cache / "boltz_msa_search_cache"
    pxb_msa_cache = args.shared_cache / "protenix_base_msa_search_cache"
    ho_bz = args.shared_cache / "heldout_blind_hf_cache_v410"
    ho_px_msa = args.shared_cache / "heldout_protenix_base_msa_v47_cache"
    ho_gn = args.shared_cache / "heldout_gnina_2s_cache"
    scored_p = args.out_dir / "vina500_top108_dual_v410_scored.json"

    if args.mode == "score_gpu":
        top_map = load_vina500_top_n(args.zinc, args.shared_cache / "vina_search_cache", t_list, top_n=args.top_n)
        bz_items, px_items = [], []
        for t in t_list:
            for row in top_map[t]:
                smi = row["smi"]
                bz_items.append((t, smi, False, False))
                pk = f"{t}_{hashlib.sha256(smi.encode()).hexdigest()[:12]}"
                px_items.append((pk, t, smi))

        print(f"[VINA-DUAL GPU] Scoring {len(bz_items)} Boltz-2 MSA + {len(px_items)} Protenix-Base MSA (gate_floor=0.15)...", flush=True)
        bz_res = orc.score_boltz_mixed_batch(
            list(dict.fromkeys(bz_items)), assets, bz_msa_cache, args.out_dir / "search_bz_msa",
            "vina108_v410", recycles=1, steps=20, seed=29, write_pae=True,
            msa_dir=args.msa_dir, struct_gate=True, strict_ipsae_gate=True, ipsae_ramp=0.50,
        )
        px_res = {}
        uniq_px = list({k: (k, t, s) for k, t, s in px_items}.values())
        for ci in range(0, len(uniq_px), 48):
            chunk = orc.score_protenix_batch(
                uniq_px[ci:ci + 48], assets, args.out_dir / f"search_px_msa_c{ci}",
                model_name="protenix_base_default_v1.0.0", cycles=2, steps=15, seed=17,
                cache_dir=pxb_msa_cache, msa_dir=args.msa_dir,
            )
            px_res.update(chunk)

        scored: dict[str, list[dict]] = {}
        eval_items: list[dict] = []
        for t in t_list:
            std_tpl = (t in ("9tht", "9o0z", "3zmefull"))
            rows_t = []
            for row in top_map[t]:
                smi = row["smi"]
                pk = f"{t}_{hashlib.sha256(smi.encode()).hexdigest()[:12]}"
                bz = bz_res.get((t, smi, False, False), {"status": "failed", "fold_score": 0.0})
                bz_fs = float(bz.get("fold_score", 0.0))
                pxd = px_res.get(pk, {"px_status": "failed"})
                px_fs = orc.compute_protenix_fold_score(pxd)
                px_gate = 0.15 + 0.85 * min(1.0, max(0.0, px_fs / 0.65))
                fs = round(float(bz_fs * px_gate), 5)
                tot, mc, prof = orc.compute_total_objective(fs, smi)
                rows_t.append({
                    "smi": smi, "vina_screen": row["vina"],
                    "bz_fold_score": bz_fs, "pxt_fold_score": px_fs,
                    "fold_score": fs, "m_chem": mc, "total_score": tot,
                    "pocket_ipsae": bz.get("pocket_ipsae"), "aff_prob": bz.get("aff_prob", 0.0),
                    "in_pocket_atom_frac": bz.get("in_pocket_atom_frac", 0.0),
                    "px_in_pkt": pxd.get("px_in_pocket_frac"),
                    "qed": prof.get("qed"), "ertl_sa": prof.get("ertl_sa"),
                })
            rows_t.sort(key=lambda x: x["total_score"], reverse=True)
            scored[t] = rows_t
            elites = p2.select_top_k_diverse(rows_t, k=3, max_tan=0.65)
            for rk, ent in enumerate(elites, 1):
                eval_items.append({
                    "key": f"{t}_vina500_dual_v410_N108_top{rk}", "target": t,
                    "arm": "vina500_dual_v410_N108", "budget": args.top_n, "rank": rk,
                    "smi": ent["smi"], "std_tpl": std_tpl, "vina_screen": ent["vina_screen"],
                })
            print(f"  [VINA-DUAL {t}] top1={rows_t[0]['total_score']:.3f} (vina={rows_t[0]['vina_screen']:+.2f}, pktIP={rows_t[0]['pocket_ipsae']}, pxInP={rows_t[0]['px_in_pkt']})", flush=True)

        scored_p.write_text(json.dumps({"targets": t_list, "eval_items": eval_items, "scored": scored}, indent=2))

        # Held-out 3-oracle GPU eval (identical to Phase 12B v4.10!)
        bz_std = list(dict.fromkeys((it["target"], it["smi"], False, it["std_tpl"]) for it in eval_items))
        bz_msa = list(dict.fromkeys((it["target"], it["smi"], False, False) for it in eval_items))
        for sd in (42, 101):
            orc.score_boltz_mixed_batch(bz_std, assets, ho_bz, args.out_dir / "ho_bz_std", f"vd_std_s{sd}", recycles=3, steps=50, seed=sd, write_pae=True)
            orc.score_boltz_mixed_batch(bz_msa, assets, ho_bz, args.out_dir / "ho_bz_msa", f"vd_msa_s{sd}", recycles=3, steps=50, seed=sd, write_pae=True, msa_dir=args.msa_dir)
        px_ho = orc.score_protenix_batch(
            [(it["key"], it["target"], it["smi"]) for it in eval_items], assets, args.out_dir / "ho_px_msa",
            model_name="protenix_base_default_v1.0.0", cycles=4, steps=25, seed=17,
            cache_dir=ho_px_msa, msa_dir=args.msa_dir,
        )
        (args.out_dir / "eval_protenix_msa_vina_dual.json").write_text(json.dumps(px_ho, indent=2))
        print(f"[VINA-DUAL GPU] COMPLETE ({len(eval_items)} held-out elites)", flush=True)

    elif args.mode == "eval_gnina":
        items = json.loads(scored_p.read_text())["eval_items"]
        tasks = [(it["key"], it["target"], it["smi"], assets[it["target"]]["pdb"], assets[it["target"]]["sdf"], str(ho_gn), str(orc.GNINA_BIN)) for it in items]
        out = {}
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            for k, res in ex.map(p2._dock_one_gnina_2seed, tasks):
                out[k] = res
        (args.out_dir / "eval_gnina_vina_dual.json").write_text(json.dumps(out, indent=2))
        print(f"[VINA-DUAL GNINA] DONE {len(out)} complexes", flush=True)

    elif args.mode == "finalize":
        items = json.loads(scored_p.read_text())["eval_items"]
        px_map = json.loads((args.out_dir / "eval_protenix_msa_vina_dual.json").read_text())
        gn_map = json.loads((args.out_dir / "eval_gnina_vina_dual.json").read_text())
        zinc_set = set(Path(args.zinc).read_text().splitlines())

        def _read_bz(t: str, smi: str, tpl: bool, msa: bool) -> dict:
            ms, tp = ("msa_" if msa else ""), ("tpl_" if tpl else "")
            vals = []
            for sd in (42, 101):
                mt = f"{ms}{tp}blind_r3_s50_sd{sd}"
                cid = f"{t}_{'m' if msa else ''}{'t' if tpl else ''}b_{hashlib.sha256(f'{mt}:{t}:{smi}'.encode()).hexdigest()[:16]}"
                rp = ho_bz / cid / "result.json"
                if rp.exists():
                    d = json.loads(rp.read_text())
                    if d.get("status") == "ok":
                        vals.append(d)
            if not vals:
                return {}
            strains = [float(v["mmff_strain_kcal"]) for v in vals if v.get("mmff_strain_kcal") is not None]
            return {
                "ipsae": round(statistics.mean(v["pocket_ipsae"] for v in vals if v.get("pocket_ipsae") is not None), 4),
                "aff_prob": round(statistics.mean(v["aff_prob"] for v in vals), 4),
                "aff_val": round(statistics.mean(v["aff_val"] for v in vals), 3),
                "in_pkt": round(statistics.mean(v["in_pocket_atom_frac"] for v in vals), 3),
                "pb": round(statistics.mean(1.0 if v.get("geom_pb_pass") else 0.0 for v in vals), 2),
                "strain": round(statistics.mean(strains), 2) if strains else None,
            }

        evals = []
        for it in items:
            t, smi, k = it["target"], it["smi"], it["key"]
            b_std = _read_bz(t, smi, it["std_tpl"], False)
            b_msa = _read_bz(t, smi, False, True)
            px = px_map.get(k, {})
            gn = gn_map.get(k, {})
            prof = cv4.medchem_profile(smi)
            fp = AllChem.GetMorganFingerprintAsBitVect(Chem.MolFromSmiles(smi), 2, nBits=2048)
            sim_cryst = round(float(DataStructs.TanimotoSimilarity(fp, assets[t]["ref_fp"])), 3)
            evals.append({
                **it,
                "novel_vs_zinc": smi not in zinc_set,
                "tanimoto_to_crystal": sim_cryst,
                "blind_ipsae": b_std.get("ipsae"), "blind_aff_prob": b_std.get("aff_prob"),
                "blind_aff_val": b_std.get("aff_val"), "in_pocket_atom_frac": b_std.get("in_pkt"),
                "pb_pass_rate": b_std.get("pb"),
                "msa_bz_ipsae": b_msa.get("ipsae"), "msa_bz_aff_prob": b_msa.get("aff_prob"),
                "msa_bz_aff_val": b_msa.get("aff_val"), "msa_bz_in_pkt": b_msa.get("in_pkt"),
                "msa_bz_pb": b_msa.get("pb"), "msa_bz_mmff_strain": b_msa.get("strain"),
                "px_msa_plddt": px.get("px_plddt"), "px_msa_iptm": px.get("px_iptm"),
                "px_msa_pkt_ipsae": px.get("px_pocket_ipsae"), "px_msa_contact_prob": px.get("px_contact_prob"),
                "px_msa_in_pkt": px.get("px_in_pocket_frac"),
                "vina_2s_mean": gn.get("vina_2s_mean"), "cnn_score_2s": gn.get("cnn_score_2s"),
                "qed": prof.get("qed"), "ertl_sa": prof.get("ertl_sa"),
                "logp": prof.get("logp"), "unspec_chiral": prof.get("unspec_chiral"),
                "pains_alerts": prof.get("pains_n"), "brenk_alerts": prof.get("brenk_n"),
            })
        out_p = args.out_dir / "phase12b_vina_dual_v410_final.json"
        out_p.write_text(json.dumps({"targets": t_list, "evaluations": evals}, indent=2))
        print(f"Saved {len(evals)} Vina-500->Top108 Dual-MSA evaluations -> {out_p}")
        for t in t_list:
            rs = [r for r in evals if r["target"] == t]
            def m(key):
                vs = [x[key] for x in rs if x.get(key) is not None]
                return statistics.mean(vs) if vs else float("nan")
            print(f"  {t:6s} vina500_dual_v410 | BZ_std={m('blind_ipsae'):.3f} | BZ_MSA={m('msa_bz_ipsae'):.3f} AffP={m('msa_bz_aff_prob'):.3f} PB={m('msa_bz_pb'):.2f} strain={m('msa_bz_mmff_strain'):.1f} | PX_MSA={m('px_msa_pkt_ipsae'):.3f} inP={m('px_msa_in_pkt'):.2f} | Vina={m('vina_2s_mean'):+.2f} CNN={m('cnn_score_2s'):.3f} | QED={m('qed'):.2f} SA={m('ertl_sa'):.2f}")


if __name__ == "__main__":
    main()

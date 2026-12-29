"""Phase 29 Audit: Clean-v5 Radical Simplification & Complete 1-AF3 -> 2-AF3 -> 3-AF3 Goodhart Frontier.

Compares across the exact same n = 8 (4 post-cutoff targets x 2 seeds: 36en, 9o0z, 21er, 9tht x S0, S1):
  1. Simplification & strain-disentanglement proof:
       Clean-v5 3-AF3 N108 (324f, zero custom SMARTS, zero strain guard, 3-eq scoring, binary Tanimoto REML GP)
       vs Legacy v4.17 3-AF3+strain N108 (324f)
  2. Complete 1-AF3 -> 2-AF3 -> 3-AF3 Goodhart frontier at BOTH molecule-matched (N=108) AND compute-matched (216f, ~324-336f):
       Clean-v5 1-AF3 N108 (108f) -> N216 (216f) -> N324 (324f)
       Legacy 2-AF3 N108 (216f) -> N168 (336f)
       Clean-v5 3-AF3 N108 (324f) & Legacy v4.17 3-AF3 N108 (324f)
"""
from __future__ import annotations

import json
import statistics
from pathlib import Path

from audit_multiseed_scaling import exact_wilcoxon_with_ties, holm_bonferroni
from audit_phase28_compute_matched import SLOTS, _summarize_file

RES = Path(__file__).resolve().parent / "results"


def main() -> None:
    p21a = {}
    if (RES / "phase21a_of3_judges/phase21a_of3_judges_all7.json").exists():
        for rec in json.loads((RES / "phase21a_of3_judges/phase21a_of3_judges_all7.json").read_text())["records"]:
            if isinstance(rec.get("openfold3"), dict):
                p21a[(rec["target"], rec["smi"])] = rec
    p21b = {}
    if (RES / "phase21b_chai1_judges/phase21b_chai1_judges_all7.json").exists():
        for rec in json.loads((RES / "phase21b_chai1_judges/phase21b_chai1_judges_all7.json").read_text())["records"]:
            if isinstance(rec.get("chai1"), dict):
                p21b[(rec["target"], rec["smi"])] = rec

    brics1x_map = {
        ("36en", 0): ("phase19c_v414_36en_s0/phase9_v47_oracle_scaling_final.json", "v414_medchem_brics_N108_1s"),
        ("9o0z", 0): ("phase19d_v414_9o0z_s0/phase9_v47_oracle_scaling_final.json", "v414_medchem_brics_N108_1s"),
        ("21er", 0): ("phase16b_v413_21er/phase9_v47_oracle_scaling_final.json", "v413_medchem_brics_N108_1s"),
        ("9tht", 0): ("phase16d_v413_9tht/phase9_v47_oracle_scaling_final.json", "v413_medchem_brics_N108_1s"),
        ("36en", 1): ("phase16a_v413_36en/phase9_v47_oracle_scaling_final.json", "v413_medchem_brics_N108_1s"),
        ("9o0z", 1): ("phase16c_v413_9o0z/phase9_v47_oracle_scaling_final.json", "v413_medchem_brics_N108_1s"),
        ("21er", 1): ("phase19e_v414_21er_s1/phase9_v47_oracle_scaling_final.json", "v414_medchem_brics_N108_1s"),
        ("9tht", 1): ("phase19b_v414_9tht_s1/phase9_v47_oracle_scaling_final.json", "v414_medchem_brics_N108_1s"),
    }
    v417_1x_map = {
        (t, 0): (f"phase24_{t}_v417_mult3_strain/phase22_v415_final.json", "v417_mult3_strain")
        for t in ("36en", "9o0z", "21er", "9tht")
    }
    v417_1x_map.update({
        (t, 1): (f"phase26_{t}_v417_s1/phase22_v415_final.json", "v417_mult3_strain")
        for t in ("36en", "9o0z", "21er", "9tht")
    })

    arms_cfg = [
        ("1af3_v5_N108", "Clean-v5 1-AF3 N108 (108f)", 108, lambda t, s: (f"phase29b_{t}_v5_1af3_s{s}_N108.json", "v50_clean_1af3")),
        ("1af3_v5_N216", "Clean-v5 1-AF3 N216 (216f)", 216, lambda t, s: (f"phase29b_{t}_v5_1af3_s{s}_N216.json", "v50_clean_1af3")),
        ("1af3_v5_N324", "Clean-v5 1-AF3 N324 (324f)", 324, lambda t, s: (f"phase29b_{t}_v5_1af3_s{s}_N324.json", "v50_clean_1af3")),
        ("2af3_N108",    "Legacy 2-AF3 N108 (216f)",   216, lambda t, s: brics1x_map[(t, s)]),
        ("2af3_N168",    "Legacy 2-AF3 N168 (336f)",   336, lambda t, s: (f"phase28_scale_{t}_2af3_s{s}_N168.json", "v415_bz_px")),
        ("3af3_v417",     "Legacy v4.17 3-AF3 (324f)",   324, lambda t, s: v417_1x_map[(t, s)]),
        ("3af3_v5_N108",  "Clean-v5.0 3-AF3 N108 (324f)", 324, lambda t, s: (f"phase29a_{t}_v5_3af3_s{s}_N108.json", "v50_clean_3af3")),
        ("3af3_v51_N108", "Clean-v5.1 3-AF3 N108 (324f)", 324, lambda t, s: (f"phase29c_{t}_v51_3af3_s{s}_N108.json", "v51_clean_3af3")),
        ("3af3_v52_N108", "Clean-v5.2 3-AF3 N108 (324f)", 324, lambda t, s: (f"phase29d_{t}_v52_3af3_s{s}_N108.json", "v52_clean_3af3")),
        ("3af3_v53_N108", "Clean-v5.3 3-AF3 N108 (324f)", 324, lambda t, s: (f"phase29e_{t}_v53_3af3_s{s}_N108.json", "v53_clean_3af3")),
    ]

    by_arm: dict[str, dict[tuple[str, int], dict]] = {}
    mol_rmsds: dict[str, dict[str, list[float]]] = {}
    avail_arms = []
    for ak, lbl, cf, fn in arms_cfg:
        missing = [f"{t}_s{s}" for t, s in SLOTS if not (RES / fn(t, s)[0]).exists()]
        if missing:
            print(f"[SKIP {ak}] missing {len(missing)}/8 files: {missing[:4]}")
            continue
        avail_arms.append((ak, lbl, cf))
        by_arm[ak] = {}
        mol_rmsds[ak] = {"bo": [], "cal_bc": []}
        for t, s in SLOTS:
            rel, arm_name = fn(t, s)
            d, r_bo, r_bc = _summarize_file(RES / rel, t, arm_name, p21a, p21b)
            by_arm[ak][(t, s)] = d
            mol_rmsds[ak]["bo"].extend(r_bo)
            mol_rmsds[ak]["cal_bc"].extend(r_bc)

    print("\n=== PHASE 29 FRONTIER: CLEAN-V5 SIMPLIFICATION & 1-AF3 -> 2-AF3 -> 3-AF3 (n = 8) ===")
    frontier_out = {}
    for ak, lbl, cf in avail_arms:
        sub = [by_arm[ak][slot] for slot in SLOTS]
        def _am(k, fmt=".3f"):
            vs = [x[k] for x in sub if x.get(k) is not None]
            return format(statistics.mean(vs), fmt) if vs else "–"
        bo_med = statistics.median(mol_rmsds[ak]["bo"]) if mol_rmsds[ak]["bo"] else None
        bc_med = statistics.median(mol_rmsds[ak]["cal_bc"]) if mol_rmsds[ak]["cal_bc"] else None
        print(
            f"  {lbl:28s}: BZ={_am('bz')} AffP={_am('affp')} PX={_am('px')} OF3={_am('of3')} "
            f"calChai={_am('cal_ch')} (all={_am('ch')}) | PB={_am('pb','.2f')} dE={_am('strain','.1f')} "
            f"Vina={_am('vina','+.2f')} CNN={_am('cnn')} cfCNN={_am('cf_cnn')} QED={_am('qed','.2f')} SA={_am('sa','.2f')} | "
            f"BZ↔OF3={_am('rmsd_bz_of3','.2f')}Å(med {bo_med:.2f}Å) calBZ↔Ch={_am('cal_rmsd_bz_ch','.2f')}Å(med {bc_med:.2f}Å)"
        )
        frontier_out[ak] = {
            "label": lbl,
            "cofolds": cf,
            "means": {k: (statistics.mean(vs) if (vs := [x[k] for x in sub if x.get(k) is not None]) else None) for k in sub[0]},
            "rmsd_bz_of3_med": round(bo_med, 3) if bo_med is not None else None,
            "n_mol_bz_of3": len(mol_rmsds[ak]["bo"]),
            "cal_rmsd_bz_ch_med": round(bc_med, 3) if bc_med is not None else None,
            "n_mol_cal_bz_ch": len(mol_rmsds[ak]["cal_bc"]),
            "per_slot": {f"{t}_s{s}": by_arm[ak][(t, s)] for t, s in SLOTS},
        }

    metrics = [
        ("bz", True), ("affp", True), ("px", True), ("of3", True),
        ("cal_ch", True), ("pb", True), ("strain", False),
        ("vina", False), ("cnn", True), ("cf_cnn", True),
        ("qed", True), ("sa", False),
        ("rmsd_bz_of3", False), ("cal_rmsd_bz_ch", False),
    ]
    comparisons = [
        ("3af3_v53_vs_v417",       "3af3_v53_N108", "3af3_v417"),
        ("3af3_v53_vs_v52",        "3af3_v53_N108", "3af3_v52_N108"),
        ("3af3_v53_vs_v50",        "3af3_v53_N108", "3af3_v5_N108"),
        ("3af3_v53_vs_1af3_N324",  "3af3_v53_N108", "1af3_v5_N324"),
        ("3af3_v53_vs_2af3_N168",  "3af3_v53_N108", "2af3_N168"),
        ("3af3_v52_vs_v417",       "3af3_v52_N108", "3af3_v417"),
        ("3af3_v52_vs_v50",        "3af3_v52_N108", "3af3_v5_N108"),
        ("3af3_v52_vs_v51",        "3af3_v52_N108", "3af3_v51_N108"),
        ("3af3_v52_vs_1af3_N324",  "3af3_v52_N108", "1af3_v5_N324"),
        ("3af3_v52_vs_2af3_N168",  "3af3_v52_N108", "2af3_N168"),
        ("3af3_v5_vs_v417",        "3af3_v5_N108",  "3af3_v417"),
        ("3af3_v51_vs_v417",       "3af3_v51_N108", "3af3_v417"),
        ("3af3_v51_vs_v50",        "3af3_v51_N108", "3af3_v5_N108"),
        ("3af3_v51_vs_1af3_N324",  "3af3_v51_N108", "1af3_v5_N324"),
        ("3af3_v51_vs_2af3_N168",  "3af3_v51_N108", "2af3_N168"),
        ("3af3_v5_vs_1af3_N324",   "3af3_v5_N108",  "1af3_v5_N324"),
        ("3af3_v5_vs_1af3_N108",   "3af3_v5_N108",  "1af3_v5_N108"),
        ("1af3_N324_vs_N108",      "1af3_v5_N324",  "1af3_v5_N108"),
        ("3af3_v5_vs_2af3_N168",   "3af3_v5_N108",  "2af3_N168"),
        ("2af3_N108_vs_1af3_N216", "2af3_N108",     "1af3_v5_N216"),
    ]
    wilcoxon_out = {}
    for ck, a_hi, a_lo in comparisons:
        if a_hi not in by_arm or a_lo not in by_arm:
            continue
        raw_res = {}
        p_raws = {}
        for mk, hb in metrics:
            xs, ys = [], []
            for slot in SLOTS:
                vx, vy = by_arm[a_hi][slot].get(mk), by_arm[a_lo][slot].get(mk)
                if vx is not None and vy is not None:
                    xs.append(vx)
                    ys.append(vy)
            if not xs:
                continue
            st = exact_wilcoxon_with_ties(xs, ys, higher_better=hb)
            raw_res[mk] = {**st, "delta": round(statistics.mean(xs) - statistics.mean(ys), 4)}
            p_raws[mk] = st["p_raw"]
        p_keys = list(p_raws.keys())
        p_holm_list = holm_bonferroni([p_raws[mk] for mk in p_keys])
        for mk, ph in zip(p_keys, p_holm_list):
            raw_res[mk]["p_holm"] = ph
        wilcoxon_out[ck] = raw_res
        print(f"\n--- Exact Paired Wilcoxon: {ck} ({a_hi} vs {a_lo}) ---")
        for mk, _ in metrics:
            if mk in raw_res:
                r = raw_res[mk]
                print(f"  {mk:16s}: delta={r['delta']:+.4f} ({r['wins']}W/{r['ties']}T/{r['losses']}L, n={r['wins']+r['ties']+r['losses']}) p={r['p_raw']:.4f} p_holm={r['p_holm']:.4f}")

    out_p = RES / "phase29_clean_v5_summary.json"
    out_p.write_text(json.dumps({"frontier": frontier_out, "wilcoxon": wilcoxon_out}, indent=2))
    print(f"\nSaved -> {out_p}")


if __name__ == "__main__":
    main()

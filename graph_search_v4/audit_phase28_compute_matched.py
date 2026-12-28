"""Compute-Matched & Molecule-Matched Scaling Audit: 3-AF3 (v4.17) vs 2-AF3 (v415_bz_px / MedChem-BRICS).

Compares across the exact same n = 8 (4 post-cutoff targets x 2 seeds: 36en, 9o0z, 21er, 9tht x S0, S1):
  - 2-AF3 scaling curve: N108 (216 folds) -> N168 (336 folds) -> N216 (432 folds)
  - 3-AF3 scaling curve: N108 (324 folds) -> N216 (648 folds)
  - Exact compute-matched test (~330 co-folds): 3-AF3 N108 (324f) vs 2-AF3 N168 (336f)
  - 1.33x compute-advantage test: 3-AF3 N108 (324f) vs 2-AF3 N216 (432f)
  - Exact molecule-matched 2x test (N = 216): 3-AF3 N216 (648f) vs 2-AF3 N216 (432f)
Reports both means and molecule-level medians (for 3D RMSD), crystal-calibrated Chai-1 / BZ<->Chai (excl. 36en),
per-target trajectories, exact two-sided paired Wilcoxon with explicit W/T/L, and Holm-Bonferroni p_holm.
"""
from __future__ import annotations

import json
import statistics
from pathlib import Path

from audit_multiseed_scaling import exact_wilcoxon_with_ties, holm_bonferroni

RES = Path(__file__).resolve().parent / "results"
SLOTS = [(t, s) for t in ("36en", "9o0z", "21er", "9tht") for s in (0, 1)]


def _rmsd_val(rec: dict, key: str) -> float | None:
    v = rec.get(key)
    if isinstance(v, dict):
        return float(v["lig_rmsd_A"]) if v.get("rmsd_ok") and v.get("lig_rmsd_A") is not None else None
    return float(v) if v is not None else None


def _summarize_file(
    fp: Path,
    target: str,
    arm: str,
    p21a: dict,
    p21b: dict,
) -> tuple[dict, list[float], list[float]]:
    evs = [r for r in json.loads(fp.read_text()).get("evaluations", []) if r["target"] == target and r["arm"] == arm]
    if not evs:
        raise ValueError(f"No rows for ({target}, {arm}) in {fp}")

    def _m(k: str) -> float | None:
        vs = [float(r[k]) for r in evs if r.get(k) is not None]
        return statistics.mean(vs) if vs else None

    of3_vs, ch_vs, r_bp, r_bo, r_op, r_bc, cf_cnn = [], [], [], [], [], [], []
    for r in evs:
        t, smi = r["target"], r["smi"]
        vo = r.get("of3_pkt_ipsae")
        if vo is None and (t, smi) in p21a:
            vo = p21a[(t, smi)]["openfold3"].get("of3_pocket_ipsae")
        if vo is not None:
            of3_vs.append(float(vo))

        vc = r.get("chai_pkt_ipsae")
        if vc is None and (t, smi) in p21b:
            vc = p21b[(t, smi)]["chai1"].get("chai_pocket_ipsae")
        if vc is not None:
            ch_vs.append(float(vc))

        rm = r.get("cross_model_rmsd_A") or {}
        if rm.get("bz_vs_px") is not None: r_bp.append(float(rm["bz_vs_px"]))
        if rm.get("bz_vs_of3") is not None: r_bo.append(float(rm["bz_vs_of3"]))
        elif (t, smi) in p21a and _rmsd_val(p21a[(t, smi)], "rmsd_vs_bz_msa") is not None:
            r_bo.append(_rmsd_val(p21a[(t, smi)], "rmsd_vs_bz_msa"))
        if rm.get("of3_vs_px") is not None: r_op.append(float(rm["of3_vs_px"]))
        elif (t, smi) in p21a and _rmsd_val(p21a[(t, smi)], "rmsd_vs_px_msa") is not None:
            r_op.append(_rmsd_val(p21a[(t, smi)], "rmsd_vs_px_msa"))
        if rm.get("bz_vs_ch") is not None: r_bc.append(float(rm["bz_vs_ch"]))
        elif (t, smi) in p21b and _rmsd_val(p21b[(t, smi)], "rmsd_vs_bz_msa") is not None:
            r_bc.append(_rmsd_val(p21b[(t, smi)], "rmsd_vs_bz_msa"))
        if isinstance(r.get("bz_cofold_gnina"), dict) and r["bz_cofold_gnina"].get("min_cnn_score") is not None:
            cf_cnn.append(float(r["bz_cofold_gnina"]["min_cnn_score"]))

    is_cal = (target != "36en")
    ch_m = statistics.mean(ch_vs) if ch_vs else None
    bc_m = statistics.mean(r_bc) if r_bc else None
    summary = {
        "bz": _m("msa_bz_ipsae"),
        "affp": _m("msa_bz_aff_prob"),
        "px": _m("px_msa_pkt_ipsae"),
        "of3": statistics.mean(of3_vs) if of3_vs else None,
        "ch": ch_m,
        "cal_ch": ch_m if is_cal else None,
        "pb": _m("msa_bz_pb"),
        "strain": _m("msa_bz_mmff_strain"),
        "vina": _m("vina_2s_mean"),
        "cnn": _m("cnn_score_2s"),
        "cf_cnn": statistics.mean(cf_cnn) if cf_cnn else None,
        "qed": _m("qed"),
        "sa": _m("ertl_sa"),
        "unspec_chiral": _m("unspec_chiral"),
        "chai_pb": _m("chai_pb75"),
        "chai_strain": _m("chai_strain"),
        "rmsd_bz_px": statistics.mean(r_bp) if r_bp else None,
        "rmsd_bz_of3": statistics.mean(r_bo) if r_bo else None,
        "rmsd_of3_px": statistics.mean(r_op) if r_op else None,
        "rmsd_bz_ch": bc_m,
        "cal_rmsd_bz_ch": bc_m if is_cal else None,
    }
    return summary, r_bo, (r_bc if is_cal else [])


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
        ("2af3_N108", "2-AF3 N108 (216f)", 216, lambda t, s: brics1x_map[(t, s)]),
        ("3af3_N108", "3-AF3 N108 (324f)", 324, lambda t, s: v417_1x_map[(t, s)]),
        ("2af3_N168", "2-AF3 N168 (336f)", 336, lambda t, s: (f"phase28_scale_{t}_2af3_s{s}_N168.json", "v415_bz_px")),
        ("2af3_N216", "2-AF3 N216 (432f)", 432, lambda t, s: (f"phase28_scale_{t}_2af3_s{s}_N216.json", "v415_bz_px")),
        ("3af3_N216", "3-AF3 N216 (648f)", 648, lambda t, s: (f"phase28_scale_{t}_v417_s{s}_N216.json", "v417_mult3_strain")),
    ]

    by_arm: dict[str, dict[tuple[str, int], dict]] = {}
    mol_rmsds: dict[str, dict[str, list[float]]] = {}
    for ak, _, _, fn in arms_cfg:
        by_arm[ak] = {}
        mol_rmsds[ak] = {"bo": [], "cal_bc": []}
        for t, s in SLOTS:
            rel, arm_name = fn(t, s)
            d, r_bo, r_bc = _summarize_file(RES / rel, t, arm_name, p21a, p21b)
            by_arm[ak][(t, s)] = d
            mol_rmsds[ak]["bo"].extend(r_bo)
            mol_rmsds[ak]["cal_bc"].extend(r_bc)

    print("=== COMPUTE-MATCHED & SCALING FRONTIER (n = 8, 4 Post-Cutoff Targets x 2 Seeds) ===")
    frontier_out = {}
    for ak, lbl, cf, _ in arms_cfg:
        sub = [by_arm[ak][slot] for slot in SLOTS]
        def _am(k, fmt=".3f"):
            vs = [x[k] for x in sub if x.get(k) is not None]
            return format(statistics.mean(vs), fmt) if vs else "–"
        bo_med = statistics.median(mol_rmsds[ak]["bo"]) if mol_rmsds[ak]["bo"] else None
        bc_med = statistics.median(mol_rmsds[ak]["cal_bc"]) if mol_rmsds[ak]["cal_bc"] else None
        print(
            f"  {lbl:18s}: BZ={_am('bz')} AffP={_am('affp')} PX={_am('px')} OF3={_am('of3')} "
            f"calChai={_am('cal_ch')} (all={_am('ch')}) | PB={_am('pb','.2f')} dE={_am('strain','.1f')} "
            f"Vina={_am('vina','+.2f')} CNN={_am('cnn')} SA={_am('sa','.2f')} | "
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

    print("\n=== PER-TARGET BREAKDOWN (Compute-Matched: 3-AF3 N108 [324f] vs 2-AF3 N168 [336f] & 2-AF3 N216 [432f]) ===")
    for t in ("36en", "9o0z", "21er", "9tht"):
        print(f"  Target {t.upper()}:")
        for ak, lbl, _, _ in arms_cfg:
            sub = [by_arm[ak][(t, s)] for s in (0, 1)]
            def _tm(k, fmt=".3f"):
                vs = [x[k] for x in sub if x.get(k) is not None]
                return format(statistics.mean(vs), fmt) if vs else "–"
            print(
                f"    {lbl:18s}: BZ={_tm('bz')} AffP={_tm('affp')} PX={_tm('px')} OF3={_tm('of3')} "
                f"Chai={_tm('ch')} | Vina={_tm('vina','+.2f')} CNN={_tm('cnn')} dE={_tm('strain','.1f')} "
                f"BO={_tm('rmsd_bz_of3','.2f')}Å BC={_tm('rmsd_bz_ch','.2f')}Å"
            )

    comparisons = [
        ("2af3_N168_vs_2af3_N108", "2-AF3 N168 (336f) vs 2-AF3 N108 (216f)", "2af3_N168", "2af3_N108"),
        ("2af3_N216_vs_2af3_N108", "2-AF3 N216 (432f) vs 2-AF3 N108 (216f)", "2af3_N216", "2af3_N108"),
        ("2af3_N216_vs_2af3_N168", "2-AF3 N216 (432f) vs 2-AF3 N168 (336f)", "2af3_N216", "2af3_N168"),
        ("3af3_N108_vs_2af3_N168", "COMPUTE-MATCHED: 3-AF3 N108 (324f) vs 2-AF3 N168 (336f)", "3af3_N108", "2af3_N168"),
        ("3af3_N108_vs_2af3_N216", "1.33x-BUDGET-ADV: 3-AF3 N108 (324f) vs 2-AF3 N216 (432f)", "3af3_N108", "2af3_N216"),
        ("3af3_N216_vs_2af3_N216", "MOL-MATCHED 2x: 3-AF3 N216 (648f) vs 2-AF3 N216 (432f)", "3af3_N216", "2af3_N216"),
    ]
    metrics = [
        ("bz", "BZ", True), ("affp", "AffP", True), ("px", "PX", True), ("of3", "OF3", True),
        ("ch", "allChai", True), ("cal_ch", "calChai", True), ("cnn", "CNN", True), ("cf_cnn", "cfCNN", True),
        ("vina", "Vina", False), ("strain", "dE", False), ("qed", "QED", True),
        ("rmsd_bz_of3", "BZ↔OF3", False), ("cal_rmsd_bz_ch", "calBZ↔Ch", False),
    ]
    print("\n=== EXACT PAIRED WILCOXON TESTS (W/T/L + Holm-Bonferroni) ===")
    wilc_out = {}
    for ck, clbl, a1, a2 in comparisons:
        tested = []
        for mk, mlbl, hb in metrics:
            ps = [
                (by_arm[a1][sl][mk], by_arm[a2][sl][mk])
                for sl in SLOTS
                if by_arm[a1][sl].get(mk) is not None and by_arm[a2][sl].get(mk) is not None
            ]
            if len(ps) < 4:
                continue
            st = exact_wilcoxon_with_ties([p[0] for p in ps], [p[1] for p in ps], hb)
            tested.append((mk, mlbl, st))
        p_adj = holm_bonferroni([t[2]["p_raw"] for t in tested])
        print(f"\n  [{clbl}]")
        entry = {}
        for (mk, mlbl, st), ph in zip(tested, p_adj):
            st["p_holm"] = round(ph, 4)
            entry[mk] = st
            print(f"    {mlbl:9s}: {st['delta']:+.3f} ({st['wins']}W/{st['ties']}T/{st['losses']}L, p={st['p_raw']:.4f}, p_H={st['p_holm']:.4f})")
        wilc_out[ck] = entry

    out_p = RES / "phase28_compute_matched_summary.json"
    out_p.write_text(json.dumps({"slots": [f"{t}_s{s}" for t, s in SLOTS], "frontier": frontier_out, "wilcoxon": wilc_out}, indent=2))
    print(f"\nSaved -> {out_p}")


if __name__ == "__main__":
    main()

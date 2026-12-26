"""Exact Paired n=12 (4 Post-Cutoff Targets x 3 Seeds) + Unseen 4ZZN Audit of Phase 26 v4.17 (3-AF3) vs 2-AF3 & Baselines.

Pairs `v4.17` (`v417_mult3_strain`: Boltz-2 + Protenix-Base + OpenFold3 + MMFF94 strain guard)
seed-for-seed (`S0, S1, S2`) and target-for-target (`36en, 9o0z, 21er, 9tht`, plus unseen `4zzn` S0)
against `MedChem-BRICS` (`2-AF3`), `v410_1gp_dual`, `Graph-GA`, and `MolPAL-GP` across all 4 AF3
models (`BZ_MSA`, `AffP`, `PX_MSA`, `OF3`, strictly unseen `Chai-1`), 3D quality (`PB75`, `MMFF94 ΔE`,
cross-model 3D RMSD), and unseen rigid + co-folded `GNINA`.
"""
from __future__ import annotations

import json
import statistics
from pathlib import Path

RES = Path(__file__).resolve().parent / "results"


def exact_wilcoxon(a: list[float], b: list[float]) -> tuple[float, int, int]:
    diffs = [x - y for x, y in zip(a, b) if abs(x - y) > 1e-12]
    n = len(diffs)
    if n == 0:
        return 1.0, 0, 0
    order = sorted(range(n), key=lambda i: abs(diffs[i]))
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and abs(abs(diffs[order[j + 1]]) - abs(diffs[order[i]])) < 1e-12:
            j += 1
        avg_r = 0.5 * (i + j) + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg_r
        i = j + 1
    w_pos = sum(ranks[idx] for idx, d in enumerate(diffs) if d > 0)
    w_neg = sum(ranks[idx] for idx, d in enumerate(diffs) if d < 0)
    w_obs = min(w_pos, w_neg)
    extreme = 0
    total = 1 << n
    for mask in range(total):
        wp = sum(ranks[idx] for idx in range(n) if (mask >> idx) & 1)
        if min(wp, sum(ranks) - wp) <= w_obs + 1e-12:
            extreme += 1
    return extreme / total, sum(1 for d in diffs if d > 0), n


def _mean_or_none(rs: list[dict], key: str) -> float | None:
    vs = [float(r[key]) for r in rs if r.get(key) is not None]
    return statistics.mean(vs) if vs else None


def main() -> None:
    # Load unseen OF3 & Chai-1 lookups from Phase 21A / 21B for 2-AF3 & baselines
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

    def _enrich_evals(evs: list[dict], target: str, arm_key: str) -> dict | None:
        rs = [r for r in evs if r["target"] == target and r["arm"] == arm_key]
        if not rs:
            return None
        of3_vs, ch_vs, ch_inp_vs, r_bz_of3, r_of3_px, r_bz_px, r_bz_ch, cf_cnn = [], [], [], [], [], [], [], []
        for r in rs:
            t, smi = r["target"], r["smi"]
            v_o = r.get("of3_pkt_ipsae")
            if v_o is None and (t, smi) in p21a:
                v_o = p21a[(t, smi)]["openfold3"].get("of3_pocket_ipsae")
            if v_o is not None:
                of3_vs.append(float(v_o))

            v_c = r.get("chai_pkt_ipsae")
            v_ci = r.get("chai_in_pkt")
            if v_c is None and (t, smi) in p21b:
                v_c = p21b[(t, smi)]["chai1"].get("chai_pocket_ipsae")
                v_ci = p21b[(t, smi)]["chai1"].get("in_pocket_atom_frac")
            if v_c is not None:
                ch_vs.append(float(v_c))
            if v_ci is not None:
                ch_inp_vs.append(float(v_ci))

            def _rmsd_val(rec_p21, key):
                v = rec_p21.get(key)
                if isinstance(v, dict):
                    return float(v["lig_rmsd_A"]) if v.get("rmsd_ok") and v.get("lig_rmsd_A") is not None else None
                return float(v) if v is not None else None

            rm = r.get("cross_model_rmsd_A") or {}
            if rm.get("bz_vs_px") is not None: r_bz_px.append(float(rm["bz_vs_px"]))
            if rm.get("bz_vs_of3") is not None: r_bz_of3.append(float(rm["bz_vs_of3"]))
            elif (t, smi) in p21a and _rmsd_val(p21a[(t, smi)], "rmsd_vs_bz_msa") is not None:
                r_bz_of3.append(_rmsd_val(p21a[(t, smi)], "rmsd_vs_bz_msa"))
            if rm.get("of3_vs_px") is not None: r_of3_px.append(float(rm["of3_vs_px"]))
            elif (t, smi) in p21a and _rmsd_val(p21a[(t, smi)], "rmsd_vs_px_msa") is not None:
                r_of3_px.append(_rmsd_val(p21a[(t, smi)], "rmsd_vs_px_msa"))
            if rm.get("bz_vs_ch") is not None: r_bz_ch.append(float(rm["bz_vs_ch"]))
            elif (t, smi) in p21b and _rmsd_val(p21b[(t, smi)], "rmsd_vs_bz_msa") is not None:
                r_bz_ch.append(_rmsd_val(p21b[(t, smi)], "rmsd_vs_bz_msa"))
            if isinstance(r.get("bz_cofold_gnina"), dict) and r["bz_cofold_gnina"].get("min_cnn_score") is not None:
                cf_cnn.append(float(r["bz_cofold_gnina"]["min_cnn_score"]))

        return {
            "bz": _mean_or_none(rs, "msa_bz_ipsae"),
            "affp": _mean_or_none(rs, "msa_bz_aff_prob"),
            "affv": _mean_or_none(rs, "msa_bz_aff_val"),
            "bz_inp": _mean_or_none(rs, "msa_bz_in_pkt"),
            "px": _mean_or_none(rs, "px_msa_pkt_ipsae"),
            "of3": statistics.mean(of3_vs) if of3_vs else None,
            "ch": statistics.mean(ch_vs) if ch_vs else None,
            "ch_inp": statistics.mean(ch_inp_vs) if ch_inp_vs else None,
            "pb": _mean_or_none(rs, "msa_bz_pb"),
            "strain": _mean_or_none(rs, "msa_bz_mmff_strain"),
            "vina": _mean_or_none(rs, "vina_2s_mean"),
            "cnn": _mean_or_none(rs, "cnn_score_2s"),
            "cf_cnn": statistics.mean(cf_cnn) if cf_cnn else None,
            "qed": _mean_or_none(rs, "qed"),
            "sa": _mean_or_none(rs, "ertl_sa"),
            "rmsd_bz_px": statistics.mean(r_bz_px) if r_bz_px else None,
            "rmsd_bz_of3": statistics.mean(r_bz_of3) if r_bz_of3 else None,
            "rmsd_of3_px": statistics.mean(r_of3_px) if r_of3_px else None,
            "rmsd_bz_ch": statistics.mean(r_bz_ch) if r_bz_ch else None,
        }

    # Exact 13 paired slots: (target, seed) -> file paths for v4.17, 2-AF3 MedChem-BRICS, and Phase 12/15/17/20A baselines
    slots = [
        # (target, seed, v417_file, brics2_file, brics2_arm, base_file)
        ("36en", 0, "phase24_36en_v417_mult3_strain/phase22_v415_final.json", "phase19c_v414_36en_s0/phase9_v47_oracle_scaling_final.json", "v414_medchem_brics_N108_1s", "phase12b_v410_36en/phase9_v47_oracle_scaling_final.json"),
        ("9o0z", 0, "phase24_9o0z_v417_mult3_strain/phase22_v415_final.json", "phase19d_v414_9o0z_s0/phase9_v47_oracle_scaling_final.json", "v414_medchem_brics_N108_1s", "phase12b_v410_9o0z/phase9_v47_oracle_scaling_final.json"),
        ("21er", 0, "phase24_21er_v417_mult3_strain/phase22_v415_final.json", "phase16b_v413_21er/phase9_v47_oracle_scaling_final.json", "v413_medchem_brics_N108_1s", "phase13b_v411_21er/phase9_v47_oracle_scaling_final.json"),
        ("9tht", 0, "phase24_9tht_v417_mult3_strain/phase22_v415_final.json", "phase16d_v413_9tht/phase9_v47_oracle_scaling_final.json", "v413_medchem_brics_N108_1s", "phase14_v412_9tht/phase9_v47_oracle_scaling_final.json"),
        ("36en", 1, "phase26_36en_v417_s1/phase22_v415_final.json", "phase16a_v413_36en/phase9_v47_oracle_scaling_final.json", "v413_medchem_brics_N108_1s", "phase15a_s1_36en/phase9_v47_oracle_scaling_final.json"),
        ("9o0z", 1, "phase26_9o0z_v417_s1/phase22_v415_final.json", "phase16c_v413_9o0z/phase9_v47_oracle_scaling_final.json", "v413_medchem_brics_N108_1s", "phase15b_s1_9o0z/phase9_v47_oracle_scaling_final.json"),
        ("21er", 1, "phase26_21er_v417_s1/phase22_v415_final.json", "phase19e_v414_21er_s1/phase9_v47_oracle_scaling_final.json", "v414_medchem_brics_N108_1s", "phase15c_s1_21er/phase9_v47_oracle_scaling_final.json"),
        ("9tht", 1, "phase26_9tht_v417_s1/phase22_v415_final.json", "phase19b_v414_9tht_s1/phase9_v47_oracle_scaling_final.json", "v414_medchem_brics_N108_1s", "phase15d_s1_9tht/phase9_v47_oracle_scaling_final.json"),
        ("36en", 2, "phase26_36en_v417_s2/phase22_v415_final.json", "phase19a_v414_36en_s2/phase9_v47_oracle_scaling_final.json", "v414_medchem_brics_N108_1s", "phase17a_s2_36en/phase9_v47_oracle_scaling_final.json"),
        ("9o0z", 2, "phase26_9o0z_v417_s2/phase22_v415_final.json", "phase17b_s2_9o0z/phase9_v47_oracle_scaling_final.json", "v413_medchem_brics_N108_1s", "phase17b_s2_9o0z/phase9_v47_oracle_scaling_final.json"),
        ("21er", 2, "phase26_21er_v417_s2/phase22_v415_final.json", "phase17c_s2_21er/phase9_v47_oracle_scaling_final.json", "v413_medchem_brics_N108_1s", "phase17c_s2_21er/phase9_v47_oracle_scaling_final.json"),
        ("9tht", 2, "phase26_9tht_v417_s2/phase22_v415_final.json", "phase17d_s2_9tht/phase9_v47_oracle_scaling_final.json", "v413_medchem_brics_N108_1s", "phase17d_s2_9tht/phase9_v47_oracle_scaling_final.json"),
        ("4zzn", 0, "phase26_4zzn_v417_s0/phase22_v415_final.json", "phase20a_v414_4zzn_ext/phase9_v47_oracle_scaling_final.json", "v414_medchem_brics_N108_1s", "phase20a_v414_4zzn_ext/phase9_v47_oracle_scaling_final.json"),
    ]

    rows = []
    print("=== PER-TRIAL PHASE 26 v4.17 (3-AF3) vs 2-AF3 MedChem-BRICS ===")
    for t, sd, f417, fbr, abr, fbase in slots:
        p417 = RES / f417
        if not p417.exists():
            print(f"  [MISSING] {f417}")
            continue
        ev417 = json.loads(p417.read_text())["evaluations"]
        evbr = json.loads((RES / fbr).read_text())["evaluations"]
        evbs = json.loads((RES / fbase).read_text())["evaluations"]

        d417 = _enrich_evals(ev417, t, "v417_mult3_strain")
        dbr = _enrich_evals(evbr, t, abr)
        dmol = _enrich_evals(evbs, t, "molpal_dual_v410_N108_1s")
        dga = _enrich_evals(evbs, t, "ga_dual_v410_N108_1s")
        d1gp = _enrich_evals(evbs, t, "v410_1gp_dual_N108_1s")
        rows.append({"target": t, "seed": sd, "v417": d417, "brics2": dbr, "molpal": dmol, "ga": dga, "onegp": d1gp})

        def _f(v, fmt=".3f"): return format(v, fmt) if v is not None else "  –  "
        print(
            f"  {t:4s} S{sd} | v4.17: BZ={_f(d417['bz'])} AffP={_f(d417['affp'])} PX={_f(d417['px'])} OF3={_f(d417['of3'])} CHAI={_f(d417['ch'])} PB={_f(d417['pb'],'.2f')} dE={_f(d417['strain'],'.1f')} Vina={_f(d417['vina'],'+.2f')} CNN={_f(d417['cnn'])} | "
            f"2-AF3: BZ={_f(dbr['bz'])} PX={_f(dbr['px'])} OF3={_f(dbr['of3'])} CHAI={_f(dbr['ch'])} dE={_f(dbr['strain'],'.1f')}"
        )

    for grp_name, sub in [("n=12 POST-CUTOFF (4T x 3S)", [r for r in rows if r["target"] != "4zzn"]), ("n=13 ALL (4T x 3S + 4ZZN)", rows)]:
        if len(sub) < 12:
            continue
        print(f"\n=== {grp_name} SUMMARY ===")
        for fam, flbl in [("molpal", "MolPAL-GP"), ("ga", "Graph-GA"), ("onegp", "v410_1gp_dual"), ("brics2", "MedChem-BRICS (2-AF3)"), ("v417", "v4.17 (3-AF3+strain)")]:
            def _m(k):
                vs = [r[fam][k] for r in sub if r[fam] and r[fam].get(k) is not None]
                return (statistics.mean(vs), len(vs)) if vs else (None, 0)
            parts = []
            for k, fmt in [("bz", ".3f"), ("affp", ".3f"), ("px", ".3f"), ("of3", ".3f"), ("ch", ".3f"), ("pb", ".2f"), ("strain", ".1f"), ("vina", "+.2f"), ("cnn", ".3f"), ("rmsd_bz_of3", ".2f"), ("rmsd_of3_px", ".2f")]:
                mv, cnt = _m(k)
                s = f"{mv:{fmt}}" if mv is not None else "–"
                if cnt and cnt < len(sub):
                    s += f"({cnt})"
                parts.append(f"{k}={s}")
            print(f"  {flbl:22s}: " + " | ".join(parts))

        print(f"\n  -- Exact Two-Sided Paired Wilcoxon ({grp_name}) --")
        for comp, clbl in [("brics2", "MedChem-BRICS (2-AF3)"), ("molpal", "MolPAL-GP"), ("ga", "Graph-GA"), ("onegp", "v410_1gp_dual")]:
            out_parts = []
            for k, klbl, hb in [
                ("bz", "BZ_MSA", True), ("affp", "AffP", True), ("px", "PX_MSA", True),
                ("of3", "OF3", True), ("ch", "Chai-1", True), ("strain", "dE", False),
                ("vina", "Vina", False), ("cnn", "CNN", True), ("rmsd_bz_of3", "BZ↔OF3", False),
            ]:
                pairs = [(r["v417"][k], r[comp][k]) for r in sub if r["v417"] and r[comp] and r["v417"].get(k) is not None and r[comp].get(k) is not None]
                if len(pairs) < 5:
                    continue
                xs, ys = [p[0] for p in pairs], [p[1] for p in pairs]
                p, wp, n = exact_wilcoxon(xs, ys)
                dlt = statistics.mean(xs) - statistics.mean(ys)
                wins = wp if hb else (n - wp)
                out_parts.append(f"{klbl} {dlt:+.3f} ({wins}/{n}, p={p:.4f})")
            print(f"  v4.17 vs {clbl:22s}: " + "; ".join(out_parts))

    out_p = RES / "phase26_v417_multiseed_summary.json"
    out_p.write_text(json.dumps({"rows": rows}, indent=2))
    print(f"\nSaved -> {out_p}")


if __name__ == "__main__":
    main()

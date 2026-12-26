"""Exact Paired n=8 Causal Audit of Phase 27 v4.18 (strict pocket_ipSAE gate) vs v4.17 (ipTM-leaked) & 2-AF3.

Compares `v418_strict3_strain` head-to-head on identical Wave-0 ZINC anchors and identical seeds across:
  - 4 Post-Cutoff Seed 0 runs: 36en S0, 9o0z S0, 21er S0, 9tht S0
  - Unseen 7th superfamily: 4zzn S0
  - 3 Phase 26 ipTM-leaked failure seeds: 9tht S1, 9o0z S2, 36en S2

Evaluates all 4 AF3-class models (BZ_MSA, AffP, PX_MSA, OF3, strictly unseen Chai-1), 3D quality
(PB75, MMFF94 ΔE, 6-pair cross-model RMSD), and unseen rigid + co-folded GNINA.
"""
from __future__ import annotations

import json
import statistics
from pathlib import Path

from audit_phase26_multiseed import exact_wilcoxon

RES = Path(__file__).resolve().parent / "results"


def _mean(rs: list[dict], key: str) -> float | None:
    vs = [float(r[key]) for r in rs if r.get(key) is not None]
    return statistics.mean(vs) if vs else None


def _summarize(evs: list[dict], target: str, arm: str, p21a: dict, p21b: dict) -> dict | None:
    rs = [r for r in evs if r["target"] == target and r["arm"] == arm]
    if not rs:
        return None
    of3_vs, ch_vs, ch_inp_vs = [], [], []
    r_bp, r_bo, r_op, r_bc, cf_cnn = [], [], [], [], []
    for r in rs:
        t, smi = r["target"], r["smi"]
        vo = r.get("of3_pkt_ipsae")
        if vo is None and (t, smi) in p21a:
            vo = p21a[(t, smi)]["openfold3"].get("of3_pocket_ipsae")
        if vo is not None:
            of3_vs.append(float(vo))

        vc = r.get("chai_pkt_ipsae")
        vci = r.get("chai_in_pkt")
        if vc is None and (t, smi) in p21b:
            vc = p21b[(t, smi)]["chai1"].get("chai_pocket_ipsae")
            vci = p21b[(t, smi)]["chai1"].get("in_pocket_atom_frac")
        if vc is not None:
            ch_vs.append(float(vc))
        if vci is not None:
            ch_inp_vs.append(float(vci))

        def _r21(rec, k):
            v = rec.get(k)
            if isinstance(v, dict):
                return float(v["lig_rmsd_A"]) if v.get("rmsd_ok") and v.get("lig_rmsd_A") is not None else None
            return float(v) if v is not None else None

        rm = r.get("cross_model_rmsd_A") or {}
        if rm.get("bz_vs_px") is not None: r_bp.append(float(rm["bz_vs_px"]))
        if rm.get("bz_vs_of3") is not None: r_bo.append(float(rm["bz_vs_of3"]))
        elif (t, smi) in p21a and _r21(p21a[(t, smi)], "rmsd_vs_bz_msa") is not None:
            r_bo.append(_r21(p21a[(t, smi)], "rmsd_vs_bz_msa"))
        if rm.get("of3_vs_px") is not None: r_op.append(float(rm["of3_vs_px"]))
        elif (t, smi) in p21a and _r21(p21a[(t, smi)], "rmsd_vs_px_msa") is not None:
            r_op.append(_r21(p21a[(t, smi)], "rmsd_vs_px_msa"))
        if rm.get("bz_vs_ch") is not None: r_bc.append(float(rm["bz_vs_ch"]))
        elif (t, smi) in p21b and _r21(p21b[(t, smi)], "rmsd_vs_bz_msa") is not None:
            r_bc.append(_r21(p21b[(t, smi)], "rmsd_vs_bz_msa"))
        if isinstance(r.get("bz_cofold_gnina"), dict) and r["bz_cofold_gnina"].get("min_cnn_score") is not None:
            cf_cnn.append(float(r["bz_cofold_gnina"]["min_cnn_score"]))

    return {
        "bz": _mean(rs, "msa_bz_ipsae"),
        "affp": _mean(rs, "msa_bz_aff_prob"),
        "px": _mean(rs, "px_msa_pkt_ipsae"),
        "of3": statistics.mean(of3_vs) if of3_vs else None,
        "ch": statistics.mean(ch_vs) if ch_vs else None,
        "ch_inp": statistics.mean(ch_inp_vs) if ch_inp_vs else None,
        "pb": _mean(rs, "msa_bz_pb"),
        "strain": _mean(rs, "msa_bz_mmff_strain"),
        "vina": _mean(rs, "vina_2s_mean"),
        "cnn": _mean(rs, "cnn_score_2s"),
        "cf_cnn": statistics.mean(cf_cnn) if cf_cnn else None,
        "qed": _mean(rs, "qed"),
        "sa": _mean(rs, "ertl_sa"),
        "rmsd_bz_px": statistics.mean(r_bp) if r_bp else None,
        "rmsd_bz_of3": statistics.mean(r_bo) if r_bo else None,
        "rmsd_of3_px": statistics.mean(r_op) if r_op else None,
        "rmsd_bz_ch": statistics.mean(r_bc) if r_bc else None,
    }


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

    slots = [
        ("36en", 0, "phase27_36en_v418_s0/phase22_v415_final.json", "phase24_36en_v417_mult3_strain/phase22_v415_final.json", "phase19c_v414_36en_s0/phase9_v47_oracle_scaling_final.json", "v414_medchem_brics_N108_1s"),
        ("9o0z", 0, "phase27_9o0z_v418_s0/phase22_v415_final.json", "phase24_9o0z_v417_mult3_strain/phase22_v415_final.json", "phase19d_v414_9o0z_s0/phase9_v47_oracle_scaling_final.json", "v414_medchem_brics_N108_1s"),
        ("21er", 0, "phase27_21er_v418_s0/phase22_v415_final.json", "phase24_21er_v417_mult3_strain/phase22_v415_final.json", "phase16b_v413_21er/phase9_v47_oracle_scaling_final.json", "v413_medchem_brics_N108_1s"),
        ("9tht", 0, "phase27_9tht_v418_s0/phase22_v415_final.json", "phase24_9tht_v417_mult3_strain/phase22_v415_final.json", "phase16d_v413_9tht/phase9_v47_oracle_scaling_final.json", "v413_medchem_brics_N108_1s"),
        ("4zzn", 0, "phase27_4zzn_v418_s0/phase22_v415_final.json", "phase26_4zzn_v417_s0/phase22_v415_final.json", "phase20a_v414_4zzn_ext/phase9_v47_oracle_scaling_final.json", "v414_medchem_brics_N108_1s"),
        ("9tht", 1, "phase27_9tht_v418_s1/phase22_v415_final.json", "phase26_9tht_v417_s1/phase22_v415_final.json", "phase19b_v414_9tht_s1/phase9_v47_oracle_scaling_final.json", "v414_medchem_brics_N108_1s"),
        ("9o0z", 2, "phase27_9o0z_v418_s2/phase22_v415_final.json", "phase26_9o0z_v417_s2/phase22_v415_final.json", "phase17b_s2_9o0z/phase9_v47_oracle_scaling_final.json", "v413_medchem_brics_N108_1s"),
        ("36en", 2, "phase27_36en_v418_s2/phase22_v415_final.json", "phase26_36en_v417_s2/phase22_v415_final.json", "phase19a_v414_36en_s2/phase9_v47_oracle_scaling_final.json", "v414_medchem_brics_N108_1s"),
    ]

    rows = []
    f = lambda v, fmt=".3f": format(v, fmt) if v is not None else "  –  "
    print("=== PER-TRIAL PHASE 27 v4.18 (strict3) vs v4.17 (ipTM-leaked) vs 2-AF3 ===")
    for t, sd, f418, f417, fbr, abr in slots:
        p418 = RES / f418
        if not p418.exists():
            print(f"  [MISSING] {f418}")
            continue
        d418 = _summarize(json.loads(p418.read_text())["evaluations"], t, "v418_strict3_strain", p21a, p21b)
        d417 = _summarize(json.loads((RES / f417).read_text())["evaluations"], t, "v417_mult3_strain", p21a, p21b)
        dbr = _summarize(json.loads((RES / fbr).read_text())["evaluations"], t, abr, p21a, p21b)
        rows.append({"target": t, "seed": sd, "v418": d418, "v417": d417, "brics2": dbr})
        print(
            f"  {t:4s} S{sd} | v4.18: BZ={f(d418['bz'])} PX={f(d418['px'])} OF3={f(d418['of3'])} CH={f(d418['ch'])} dE={f(d418['strain'],'.1f')} BO={f(d418['rmsd_bz_of3'],'.2f')}Å"
            f" | v4.17: BZ={f(d417['bz'])} PX={f(d417['px'])} OF3={f(d417['of3'])} CH={f(d417['ch'])} BO={f(d417['rmsd_bz_of3'],'.2f')}Å"
            f" | 2-AF3: BZ={f(dbr['bz'])} PX={f(dbr['px'])} OF3={f(dbr['of3'])} CH={f(dbr['ch'])}"
        )

    if not rows:
        return

    for gname, sub in [
        (f"ALL n={len(rows)} PAIRED", rows),
        ("3 LEAKED SEEDS (9tht S1, 9o0z S2, 36en S2)", [r for r in rows if (r["target"], r["seed"]) in {("9tht", 1), ("9o0z", 2), ("36en", 2)}]),
        ("4 POST-CUTOFF S0 + 4ZZN S0 (n=5)", [r for r in rows if r["seed"] == 0]),
    ]:
        if not sub:
            continue
        print(f"\n=== {gname} ===")
        for fam, lbl in [("brics2", "2-AF3 MedChem-BRICS"), ("v417", "v4.17 (ipTM-leaked)"), ("v418", "v4.18 (strict3)")]:
            parts = []
            for k, fmt in [("bz", ".3f"), ("affp", ".3f"), ("px", ".3f"), ("of3", ".3f"), ("ch", ".3f"), ("pb", ".2f"), ("strain", ".1f"), ("vina", "+.2f"), ("cnn", ".3f"), ("rmsd_bz_of3", ".2f"), ("rmsd_bz_ch", ".2f")]:
                vs = [r[fam][k] for r in sub if r[fam].get(k) is not None]
                s = f"{statistics.mean(vs):{fmt}}" if vs else "–"
                if vs and len(vs) < len(sub):
                    s += f"({len(vs)})"
                parts.append(f"{k}={s}")
            print(f"  {lbl:20s}: " + " | ".join(parts))

        if len(sub) >= 5:
            for comp, clbl in [("v417", "v4.17"), ("brics2", "2-AF3")]:
                wparts = []
                for k, klbl, hb in [("bz", "BZ", True), ("affp", "AffP", True), ("px", "PX", True), ("of3", "OF3", True), ("ch", "Chai", True), ("strain", "dE", False), ("cnn", "CNN", True), ("rmsd_bz_of3", "BZ↔OF3", False)]:
                    pairs = [(r["v418"][k], r[comp][k]) for r in sub if r["v418"].get(k) is not None and r[comp].get(k) is not None]
                    if len(pairs) < 5:
                        continue
                    xs, ys = [p[0] for p in pairs], [p[1] for p in pairs]
                    p, wp, n = exact_wilcoxon(xs, ys)
                    wins = wp if hb else (n - wp)
                    wparts.append(f"{klbl} {statistics.mean(xs)-statistics.mean(ys):+.3f} ({wins}/{n}, p={p:.4f})")
                print(f"  Wilcoxon v4.18 vs {clbl:5s}: " + "; ".join(wparts))

    out_p = RES / "phase27_v418_causal_summary.json"
    out_p.write_text(json.dumps({"rows": rows}, indent=2))
    print(f"\nSaved -> {out_p}")


if __name__ == "__main__":
    main()

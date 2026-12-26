"""Multi-Target, Multi-Seed Budget Scaling Plateau Audit (1x -> 2x -> 3x -> 4x -> 5x).

Aggregates checkpoint-tagged high-fidelity 4-way evaluations (`N108`, `N216`, `N324`, `N432`, `N540`)
across multiple post-cutoff targets and multiple independent seeds, computing:
  - Per-budget means across all 4 AF3 models (`BZ_MSA`, `AffP`, `PX_MSA`, `OF3`, strictly unseen `Chai-1`)
  - Strictly unseen rigid & co-folded `GNINA` (`Vina`, `CNN`, `cfCNN`)
  - 3D physical quality (`PB75`, `MMFF94 ΔE`) and cross-model 3D RMSD (`BZ↔PX`, `BZ↔OF3`, `BZ↔Chai`)
  - Exact two-sided paired Wilcoxon tests for marginal gains (`2x vs 1x`, `3x vs 2x`, `4x vs 3x`, `5x vs 4x`, `4x vs 1x`)
  - Explicit plateau diagnostics on unseen `Chai-1`, unseen `GNINA`, and 3D cross-model RMSD.
"""
from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

from audit_phase26_multiseed import exact_wilcoxon

RES = Path(__file__).resolve().parent / "results"


def _mean(rs: list[dict], key: str) -> float | None:
    vs = [float(r[key]) for r in rs if r.get(key) is not None]
    return statistics.mean(vs) if vs else None


def _summarize_eval_file(fp: Path, target: str, arm: str) -> dict | None:
    if not fp.exists():
        return None
    evs = [r for r in json.loads(fp.read_text()).get("evaluations", []) if r["target"] == target and r["arm"] == arm]
    if not evs:
        return None
    r_bp, r_bo, r_op, r_bc, cf_cnn = [], [], [], [], []
    for r in evs:
        rm = r.get("cross_model_rmsd_A") or {}
        if rm.get("bz_vs_px") is not None: r_bp.append(float(rm["bz_vs_px"]))
        if rm.get("bz_vs_of3") is not None: r_bo.append(float(rm["bz_vs_of3"]))
        if rm.get("of3_vs_px") is not None: r_op.append(float(rm["of3_vs_px"]))
        if rm.get("bz_vs_ch") is not None: r_bc.append(float(rm["bz_vs_ch"]))
        if isinstance(r.get("bz_cofold_gnina"), dict) and r["bz_cofold_gnina"].get("min_cnn_score") is not None:
            cf_cnn.append(float(r["bz_cofold_gnina"]["min_cnn_score"]))
    return {
        "bz": _mean(evs, "msa_bz_ipsae"),
        "affp": _mean(evs, "msa_bz_aff_prob"),
        "px": _mean(evs, "px_msa_pkt_ipsae"),
        "of3": _mean(evs, "of3_pkt_ipsae"),
        "ch": _mean(evs, "chai_pkt_ipsae"),
        "ch_inp": _mean(evs, "chai_in_pkt"),
        "pb": _mean(evs, "msa_bz_pb"),
        "strain": _mean(evs, "msa_bz_mmff_strain"),
        "vina": _mean(evs, "vina_2s_mean"),
        "cnn": _mean(evs, "cnn_score_2s"),
        "cf_cnn": statistics.mean(cf_cnn) if cf_cnn else None,
        "qed": _mean(evs, "qed"),
        "sa": _mean(evs, "ertl_sa"),
        "rmsd_bz_px": statistics.mean(r_bp) if r_bp else None,
        "rmsd_bz_of3": statistics.mean(r_bo) if r_bo else None,
        "rmsd_of3_px": statistics.mean(r_op) if r_op else None,
        "rmsd_bz_ch": statistics.mean(r_bc) if r_bc else None,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", type=Path, required=True, help="JSON listing runs and budget tags to compare")
    ap.add_argument("--out", type=Path, default=RES / "phase28_multiseed_scaling_summary.json")
    args = ap.parse_args()

    spec = json.loads(args.manifest.read_text())
    budgets: list[str] = spec["budgets"]  # e.g. ["N108", "N216", "N324", "N432"]
    runs: list[dict] = spec["runs"]       # [{target, seed, arm, files: {N108: ..., N216: ...}}]

    records = []
    for r in runs:
        row = {"target": r["target"], "seed": r["seed"], "arm": r["arm"], "budgets": {}}
        for b in budgets:
            rel = r["files"].get(b)
            if rel:
                d = _summarize_eval_file(RES / rel, r["target"], r["arm"])
                if d is not None:
                    row["budgets"][b] = d
        records.append(row)

    print(f"=== MULTI-SEED BUDGET SCALING SUMMARY ({len(records)} runs, budgets={budgets}) ===")
    for b in budgets:
        sub = [r["budgets"][b] for r in records if b in r["budgets"]]
        if not sub:
            continue
        def _am(k, fmt=".3f"):
            vs = [x[k] for x in sub if x.get(k) is not None]
            return format(statistics.mean(vs), fmt) if vs else "–"
        cal_ch = [r["budgets"][b]["ch"] for r in records if b in r["budgets"] and r["target"] != "36en" and r["budgets"][b].get("ch") is not None]
        cal_bc = [r["budgets"][b]["rmsd_bz_ch"] for r in records if b in r["budgets"] and r["target"] != "36en" and r["budgets"][b].get("rmsd_bz_ch") is not None]
        cch_s = f"{statistics.mean(cal_ch):.3f}" if cal_ch else "–"
        cbc_s = f"{statistics.mean(cal_bc):.2f}Å" if cal_bc else "–"
        print(
            f"  {b:5s} (n={len(sub):2d}): BZ={_am('bz')} AffP={_am('affp')} PX={_am('px')} OF3={_am('of3')} "
            f"Chai={_am('ch')} (cal={cch_s}) | PB={_am('pb','.2f')} dE={_am('strain','.1f')} "
            f"Vina={_am('vina','+.2f')} CNN={_am('cnn')} cfCNN={_am('cf_cnn')} | "
            f"BZ↔OF3={_am('rmsd_bz_of3','.2f')}Å BZ↔Chai={_am('rmsd_bz_ch','.2f')}Å (cal={cbc_s})"
        )

    # Marginal step-by-step exact paired Wilcoxon
    pairs_to_test = [(budgets[i + 1], budgets[i]) for i in range(len(budgets) - 1)]
    if len(budgets) >= 3:
        pairs_to_test.append((budgets[-1], budgets[0]))
    print("\n=== EXACT PAIRED WILCOXON MARGINAL SCALING STEPS ===")
    wilcoxon_out = {}
    for b_hi, b_lo in pairs_to_test:
        parts = []
        w_entry = {}
        for k, klbl, hb in [
            ("bz", "BZ", True), ("affp", "AffP", True), ("px", "PX", True), ("of3", "OF3", True),
            ("ch", "Chai", True), ("cnn", "CNN", True), ("cf_cnn", "cfCNN", True),
            ("vina", "Vina", False), ("rmsd_bz_of3", "BZ↔OF3", False), ("rmsd_bz_ch", "BZ↔Chai", False),
        ]:
            ps = [
                (r["budgets"][b_hi][k], r["budgets"][b_lo][k])
                for r in records
                if b_hi in r["budgets"] and b_lo in r["budgets"]
                and r["budgets"][b_hi].get(k) is not None and r["budgets"][b_lo].get(k) is not None
            ]
            if len(ps) < 4:
                continue
            xs, ys = [p[0] for p in ps], [p[1] for p in ps]
            pval, wp, n = exact_wilcoxon(xs, ys)
            dlt = statistics.mean(xs) - statistics.mean(ys)
            wins = wp if hb else (n - wp)
            parts.append(f"{klbl} {dlt:+.3f} ({wins}/{n}, p={pval:.4f})")
            w_entry[k] = {"delta": round(dlt, 4), "wins": wins, "n": n, "p": round(pval, 4)}
        if parts:
            print(f"  {b_hi} vs {b_lo}: " + "; ".join(parts))
            wilcoxon_out[f"{b_hi}_vs_{b_lo}"] = w_entry

    args.out.write_text(json.dumps({"budgets": budgets, "records": records, "wilcoxon": wilcoxon_out}, indent=2))
    print(f"\nSaved -> {args.out}")


if __name__ == "__main__":
    main()

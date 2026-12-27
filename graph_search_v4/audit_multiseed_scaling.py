"""Multi-Target, Multi-Seed Budget Scaling Plateau Audit (1x -> 2x -> 3x -> 4x -> 5x).

Aggregates checkpoint-tagged high-fidelity 4-way evaluations (`N108`, `N162`, `N216`, `N324`, `N432`, `N486`, `N540`)
across multiple post-cutoff targets and multiple independent seeds, computing:
  - Per-budget means across all 4 AF3 models (`BZ_MSA`, `AffP`, `PX_MSA`, `OF3`, strictly unseen `Chai-1`)
  - Explicit crystal-calibrated (`excl. 36EN`) unseen `Chai-1` & `BZ↔Chai` RMSD statistics (avoiding `36EN` GDP-site artifact)
  - Strictly unseen rigid & co-folded `GNINA` (`Vina`, `CNN`, `cfCNN`), `PB75`, `MMFF94 ΔE`, and 6-pair 3D RMSD
  - Both per-run (`n = T x S`) AND per-target (`T = 4` independent targets) aggregated means
  - Exact two-sided paired Wilcoxon tests with explicit `wins/ties/losses` counts AND Holm-Bonferroni corrected `p_holm`
  - Co-fold budget tracking (`2*N` for `2-AF3`, `3*N` for `3-AF3`) so molecule-matched AND compute-matched curves are explicit.
"""
from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

from audit_phase26_multiseed import exact_wilcoxon

RES = Path(__file__).resolve().parent / "results"


def holm_bonferroni(pvals: list[float]) -> list[float]:
    m = len(pvals)
    if m == 0:
        return []
    order = sorted(range(m), key=lambda i: pvals[i])
    adj = [0.0] * m
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, pvals[idx] * (m - rank))
        running_max = max(running_max, val)
        adj[idx] = running_max
    return adj


def exact_wilcoxon_with_ties(xs: list[float], ys: list[float], higher_better: bool) -> dict:
    p, wp, n_nz = exact_wilcoxon(xs, ys)
    n_tot = len(xs)
    ties = n_tot - n_nz
    wins = wp if higher_better else (n_nz - wp)
    losses = n_nz - wins
    return {
        "delta": round(statistics.mean(xs) - statistics.mean(ys), 4),
        "wins": wins,
        "ties": ties,
        "losses": losses,
        "n_pairs": n_tot,
        "n_nonzero": n_nz,
        "p_raw": round(p, 4),
    }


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
    ch_m = _mean(evs, "chai_pkt_ipsae")
    bc_m = statistics.mean(r_bc) if r_bc else None
    is_cal = (target != "36en")
    return {
        "bz": _mean(evs, "msa_bz_ipsae"),
        "affp": _mean(evs, "msa_bz_aff_prob"),
        "px": _mean(evs, "px_msa_pkt_ipsae"),
        "of3": _mean(evs, "of3_pkt_ipsae"),
        "ch": ch_m,
        "cal_ch": ch_m if is_cal else None,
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
        "rmsd_bz_ch": bc_m,
        "cal_rmsd_bz_ch": bc_m if is_cal else None,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", type=Path, required=True, help="JSON listing runs and budget tags to compare")
    ap.add_argument("--out", type=Path, default=RES / "phase28_multiseed_scaling_summary.json")
    args = ap.parse_args()

    spec = json.loads(args.manifest.read_text())
    budgets: list[str] = spec["budgets"]
    cofolds_per_mol: int = int(spec.get("cofolds_per_mol", 3))
    runs: list[dict] = spec["runs"]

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

    print(f"=== MULTI-SEED BUDGET SCALING SUMMARY ({len(records)} runs, {cofolds_per_mol}x folds/mol, budgets={budgets}) ===")
    for b in budgets:
        sub = [r["budgets"][b] for r in records if b in r["budgets"]]
        if not sub:
            continue
        n_mols = int(b[1:]) if b.startswith("N") and b[1:].isdigit() else 0
        cf_s = f"{n_mols * cofolds_per_mol}f" if n_mols else ""
        def _am(k, fmt=".3f"):
            vs = [x[k] for x in sub if x.get(k) is not None]
            return format(statistics.mean(vs), fmt) if vs else "–"
        print(
            f"  {b:5s} ({cf_s:5s}, n={len(sub):2d}): BZ={_am('bz')} AffP={_am('affp')} PX={_am('px')} OF3={_am('of3')} "
            f"calChai={_am('cal_ch')} (all={_am('ch')}) | PB={_am('pb','.2f')} dE={_am('strain','.1f')} "
            f"Vina={_am('vina','+.2f')} CNN={_am('cnn')} cfCNN={_am('cf_cnn')} | "
            f"BZ↔OF3={_am('rmsd_bz_of3','.2f')}Å calBZ↔Ch={_am('cal_rmsd_bz_ch','.2f')}Å"
        )

    # Per-target summary (hierarchical transparency: 4 independent targets)
    targets = sorted({r["target"] for r in records})
    print("\n=== PER-TARGET MEAN TRAJECTORY (4 INDEPENDENT TARGETS) ===")
    for t in targets:
        t_rows = [r for r in records if r["target"] == t]
        parts = []
        for b in budgets:
            sub = [r["budgets"][b] for r in t_rows if b in r["budgets"]]
            if not sub:
                continue
            bz = statistics.mean(x["bz"] for x in sub if x.get("bz") is not None)
            o3 = statistics.mean(x["of3"] for x in sub if x.get("of3") is not None)
            ch_vs = [x["ch"] for x in sub if x.get("ch") is not None]
            ch_s = f"{statistics.mean(ch_vs):.3f}" if ch_vs else "–"
            parts.append(f"{b}: BZ={bz:.3f}/OF3={o3:.3f}/Ch={ch_s}")
        print(f"  {t:4s} (seeds={len(t_rows)}): " + "  ->  ".join(parts))

    # Marginal step-by-step exact paired Wilcoxon with wins/ties/losses + Holm-Bonferroni correction
    pairs_to_test = [(budgets[i + 1], budgets[i]) for i in range(len(budgets) - 1)]
    if len(budgets) >= 3:
        pairs_to_test.append((budgets[-1], budgets[0]))
    metrics = [
        ("bz", "BZ", True), ("affp", "AffP", True), ("px", "PX", True), ("of3", "OF3", True),
        ("cal_ch", "calChai", True), ("cnn", "CNN", True), ("cf_cnn", "cfCNN", True),
        ("vina", "Vina", False), ("rmsd_bz_of3", "BZ↔OF3", False), ("cal_rmsd_bz_ch", "calBZ↔Ch", False),
    ]
    print("\n=== EXACT PAIRED WILCOXON MARGINAL SCALING STEPS (W/T/L + Holm-Bonferroni) ===")
    wilcoxon_out = {}
    for b_hi, b_lo in pairs_to_test:
        tested = []
        for k, klbl, hb in metrics:
            ps = [
                (r["budgets"][b_hi][k], r["budgets"][b_lo][k])
                for r in records
                if b_hi in r["budgets"] and b_lo in r["budgets"]
                and r["budgets"][b_hi].get(k) is not None and r["budgets"][b_lo].get(k) is not None
            ]
            if len(ps) < 4:
                continue
            stat = exact_wilcoxon_with_ties([p[0] for p in ps], [p[1] for p in ps], hb)
            tested.append((k, klbl, stat))
        if not tested:
            continue
        p_adj = holm_bonferroni([t[2]["p_raw"] for t in tested])
        parts = []
        w_entry = {}
        for (k, klbl, st), ph in zip(tested, p_adj):
            st["p_holm"] = round(ph, 4)
            w_entry[k] = st
            parts.append(f"{klbl} {st['delta']:+.3f} ({st['wins']}W/{st['ties']}T/{st['losses']}L, p={st['p_raw']:.4f}, p_H={st['p_holm']:.4f})")
        print(f"  {b_hi} vs {b_lo}: " + "; ".join(parts))
        wilcoxon_out[f"{b_hi}_vs_{b_lo}"] = w_entry

    args.out.write_text(json.dumps({"budgets": budgets, "cofolds_per_mol": cofolds_per_mol, "records": records, "wilcoxon": wilcoxon_out}, indent=2))
    print(f"\nSaved -> {args.out}")


if __name__ == "__main__":
    main()

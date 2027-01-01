#!/usr/bin/env python3
"""Aggregate frozen Clean-v5.3 multi-seed campaign summaries into canonical thesis tables.

Supports combining any set of `campaign_summary_N108*.json` files (e.g. S0-S1 Batch 1 + S2 -> 3-seed 24/24,
and later + S3 + S4 -> 5-seed 40/40) with mean, SD, 95% bootstrap CI, per-target breakdown, and split means.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import statistics
from pathlib import Path

POST_CUTOFF_4 = ["21er", "9o0z", "9tht", "36en"]
DBMOL_4 = ["2p15", "3zme", "4zzn", "2iok"]
ALL_8 = POST_CUTOFF_4 + DBMOL_4

METRIC_KEYS = [
    "bz", "affp", "px", "of3", "chai", "pb75", "strain",
    "vina", "cnn", "cf_cnn", "qed", "sa", "bcov",
    "rmsd_bz_px", "rmsd_bz_of3", "rmsd_bz_ch",
]


def _m4_pkt(m: dict) -> float | None:
    vals = [m.get(k) for k in ("bz", "px", "of3", "chai")]
    if any(v is None for v in vals):
        return None
    return sum(float(v) for v in vals) / 4.0


def _boot_ci(vals: list[float], n_boot: int = 4000, seed: int = 2027) -> list[float] | None:
    if len(vals) < 2:
        return None
    rng = random.Random(seed)
    n = len(vals)
    means = sorted(sum(vals[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot))
    lo = means[int(0.025 * n_boot)]
    hi = means[int(0.975 * n_boot)]
    return [round(lo, 4), round(hi, 4)]


def _agg_split(runs: list[dict], field: str) -> dict:
    out: dict = {"n_runs": len(runs)}
    for k in METRIC_KEYS:
        vs = [float(r[field][k]) for r in runs if r.get(field) and r[field].get(k) is not None]
        if vs:
            out[k] = round(statistics.mean(vs), 4)
            out[f"{k}_sd"] = round(statistics.stdev(vs), 4) if len(vs) > 1 else 0.0
        else:
            out[k] = None
            out[f"{k}_sd"] = None
    m4s = [_m4_pkt(r[field]) for r in runs if r.get(field)]
    m4s = [v for v in m4s if v is not None]
    out["m4_pkt"] = round(statistics.mean(m4s), 4) if m4s else None
    out["m4_pkt_sd"] = round(statistics.stdev(m4s), 4) if len(m4s) > 1 else 0.0
    out["m4_pkt_ci95"] = _boot_ci(m4s) if m4s else None
    cal_ch = [
        float(r[field]["chai"])
        for r in runs
        if r["target"] != "36en" and r.get(field) and r[field].get("chai") is not None
    ]
    out["cal_chai"] = round(statistics.mean(cal_ch), 4) if cal_ch else None
    # Target-level seed-mean aggregation (equal target weight + between-seed SD)
    by_t: dict[str, list[float]] = {}
    for r in runs:
        v = _m4_pkt(r[field]) if r.get(field) else None
        if v is not None:
            by_t.setdefault(r["target"], []).append(v)
    within_sds = [statistics.stdev(vs) for vs in by_t.values() if len(vs) > 1]
    out["m4_pkt_within_target_sd_mean"] = round(statistics.mean(within_sds), 4) if within_sds else None
    return out


def _per_target_summary(runs: list[dict], field: str) -> dict[str, dict]:
    res: dict[str, dict] = {}
    for t in ALL_8:
        sub = [r for r in runs if r["target"] == t and r.get(field)]
        if not sub:
            continue
        row = _agg_split(sub, field)
        row["seeds"] = sorted(int(r["seed"]) for r in sub)
        res[t] = row
    return res


def _f(v: float | None, fmt: str = ".3f") -> str:
    return format(v, fmt) if v is not None else "–"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", nargs="+", required=True)
    ap.add_argument("--out-prefix", required=True)
    ap.add_argument("--label", required=True)
    args = ap.parse_args()

    dedup: dict[tuple[str, str, int], dict] = {}
    crystals: dict[str, dict] = {}
    for p_str in args.inputs:
        data = json.loads(Path(p_str).read_text())
        for t, c in (data.get("crystal_by_target") or {}).items():
            crystals.setdefault(t, c)
        for r in data.get("per_run") or []:
            key = (r["target"], r["arm"], int(r["seed"]))
            dedup[key] = r

    runs = sorted(
        dedup.values(),
        key=lambda r: (ALL_8.index(r["target"]) if r["target"] in ALL_8 else 99, int(r["seed"])),
    )
    seeds_present = sorted({int(r["seed"]) for r in runs})
    post_runs = [r for r in runs if r["target"] in POST_CUTOFF_4]
    dbm_runs = [r for r in runs if r["target"] in DBMOL_4]

    summary = {
        "label": args.label,
        "method": "Clean-v5.3 3-AF3 (frozen commit 2d674066, N=108, 0 pre-anchors/templates)",
        "eval_protocol": "Top-5 & Top-3 diverse (T<0.65), 3-seed Boltz-2 [42,43,44] + Protenix + OpenFold3 + unseen Chai-1 + 2-seed GNINA + PB75/MMFF94 + DBMol BCov_3.5A",
        "seeds": seeds_present,
        "n_runs": len(runs),
        "top5_stitching_parity": {
            "all8": _agg_split(runs, "metrics_topk"),
            "postcutoff4": _agg_split(post_runs, "metrics_topk"),
            "dbmol4": _agg_split(dbm_runs, "metrics_topk"),
            "by_target": _per_target_summary(runs, "metrics_topk"),
        },
        "top3": {
            "all8": _agg_split(runs, "metrics"),
            "postcutoff4": _agg_split(post_runs, "metrics"),
            "dbmol4": _agg_split(dbm_runs, "metrics"),
            "by_target": _per_target_summary(runs, "metrics"),
        },
        "crystal_by_target": crystals,
        "per_run": runs,
    }

    out_prefix = Path(args.out_prefix)
    out_prefix.parent.mkdir(parents=True, exist_ok=True)
    out_json = out_prefix.with_suffix(".json")
    out_md = out_prefix.with_suffix(".md")
    out_json.write_text(json.dumps(summary, indent=2))

    md = [
        f"# {args.label} – Frozen `Clean-v5.3 3-AF3` (`{len(runs)}` Runs: 8 Aligned Targets × Seeds `{seeds_present}`)\n",
        "Frozen `graph_search_v4/clean_v5.py` (`2d674066`), `N = 108` evaluated molecules/run (`324` search co-folds), zero pre-anchors, zero templates, byte-for-byte shared target fixtures/pockets/MSAs with `GradStitching`.\n",
    ]
    for title, block_key in [
        ("Top-5 Diverse (`T < 0.65` – Exact `GradStitching` Parity, 3-Seed Boltz-2 `[42, 43, 44]`)", "top5_stitching_parity"),
        ("Top-3 Diverse (`T < 0.65`)", "top3"),
    ]:
        blk = summary[block_key]
        md.append(f"## {title}\n")
        md.append("| Split | Runs | `BZ` | `PX` | `OF3` | `Chai` (`cal`) | **`m4_pkt`** (`± within-tgt SD`, 95% CI) | `PB75` | `ΔE` | `Vina` | `CNN` | `cfCNN` | `QED` | `SA` | `BCov` | `BZ↔OF3` | `BZ↔Ch` |")
        md.append("|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for s_lbl, s_key in [
            ("All 8 Targets", "all8"),
            ("Post-Cutoff 4 (`21er,9o0z,9tht,36en`)", "postcutoff4"),
            ("DBMol / LIT-PCBA 4 (`2p15,3zme,4zzn,2iok`)", "dbmol4"),
        ]:
            s = blk[s_key]
            ci = s.get("m4_pkt_ci95")
            ci_s = f"[{ci[0]:.3f}, {ci[1]:.3f}]" if ci else "–"
            wsd = f"±{s['m4_pkt_within_target_sd_mean']:.3f}" if s.get("m4_pkt_within_target_sd_mean") is not None else ""
            md.append(
                f"| {s_lbl} | {s['n_runs']} | {_f(s['bz'])} | {_f(s['px'])} | {_f(s['of3'])} "
                f"| {_f(s['chai'])} ({_f(s['cal_chai'])}) | **{_f(s['m4_pkt'])}** ({wsd}, {ci_s}) "
                f"| {_f(s['pb75'], '.2f')} | {_f(s['strain'], '.1f')} | {_f(s['vina'], '+.2f')} "
                f"| {_f(s['cnn'])} | {_f(s['cf_cnn'])} | {_f(s['qed'], '.2f')} | {_f(s['sa'], '.2f')} "
                f"| {_f(s['bcov'], '.2f')} | {_f(s['rmsd_bz_of3'], '.2f')} Å | {_f(s['rmsd_bz_ch'], '.2f')} Å |"
            )
        md.append("")
        md.append(f"### Per-Target Breakdown ({block_key})\n")
        md.append("| Target | Split | Seeds | `BZ` | `PX` | `OF3` | `Chai` | **`m4_pkt ± SD`** | `PB75` | `Vina` | `CNN` | `cfCNN` | `QED` | `SA` | `BCov` | `BZ↔OF3` | `BZ↔Ch` |")
        md.append("|---|---|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for t in ALL_8:
            row = blk["by_target"].get(t)
            if not row:
                continue
            sp = "Post-4" if t in POST_CUTOFF_4 else "DBMol-4"
            md.append(
                f"| `{t}` | {sp} | {len(row['seeds'])} | {_f(row['bz'])} | {_f(row['px'])} | {_f(row['of3'])} | {_f(row['chai'])} "
                f"| **{_f(row['m4_pkt'])} ± {_f(row['m4_pkt_sd'])}** | {_f(row['pb75'], '.2f')} | {_f(row['vina'], '+.2f')} "
                f"| {_f(row['cnn'])} | {_f(row['cf_cnn'])} | {_f(row['qed'], '.2f')} | {_f(row['sa'], '.2f')} "
                f"| {_f(row['bcov'], '.2f')} | {_f(row['rmsd_bz_of3'], '.2f')} Å | {_f(row['rmsd_bz_ch'], '.2f')} Å |"
            )
        md.append("")

    out_md.write_text("\n".join(md))
    print(f"WROTE {out_json} and {out_md} ({len(runs)} runs, seeds={seeds_present})")


if __name__ == "__main__":
    main()

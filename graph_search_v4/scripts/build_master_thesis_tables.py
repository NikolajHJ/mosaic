#!/usr/bin/env python3
"""Build Master Thesis Comparison Tables & Paired Statistical Audits (JSON + Markdown).

Unifies:
  - Frozen Clean-v5.3 3-AF3 (auto-detects latest 5-seed 40/40 or 4-seed 32/32 summary)
  - Gradient Stitching GS-1hZUL63 (from GradStitching canonical master JSON)
  - Co-Crystal Reference (all 8 aligned targets)
  - All directly re-evaluated DBMol Table 1 comparators (SynFormer, DiffSBDD, DeFoG_Uncond,
    and Fixed MSA-ON DBMol Guided + Zero across Post-Cutoff 4 + DBMol-4 -> All 8!)
  - Verbatim published DBMol Paper Table 1 (arXiv:2607.19237v1) + calibration check
  - Unconfounded Frozen Clean-v5.3 1/2/3-AF3 Equal-Compute Goodhart Frontier (when available)
"""
from __future__ import annotations

import itertools
import json
import random
import statistics
from pathlib import Path

ROOT = Path("/Users/bumblebee/Github_repos/DTU/Bachelor/mosaic-graph-search/graph_search_v4/results")
POST4 = ["21er", "9o0z", "9tht", "36en"]
DBM4 = ["2p15", "3zme", "4zzn", "2iok"]
ALL8 = POST4 + DBM4


def _mean(xs: list[float | None]) -> float | None:
    vs = [float(x) for x in xs if x is not None]
    return statistics.mean(vs) if vs else None


def _f(v: float | None, fmt: str = ".3f") -> str:
    return format(v, fmt) if v is not None else "–"


def exact_paired_stats(
    vals_a: list[float],
    vals_b: list[float],
    *,
    n_boot: int = 10000,
    seed: int = 2027,
) -> dict:
    """Two-sided exact sign-flip permutation p-value (or 20k MC if n > 14) + 95% paired bootstrap CI."""
    assert len(vals_a) == len(vals_b) and len(vals_a) > 0
    n = len(vals_a)
    diffs = [a - b for a, b in zip(vals_a, vals_b)]
    obs = statistics.mean(diffs)
    wins = sum(1 for d in diffs if d > 1e-12)
    losses = sum(1 for d in diffs if d < -1e-12)
    ties = n - wins - losses

    if n <= 14:
        ge = 0
        total = 1 << n
        for signs in itertools.product((-1.0, 1.0), repeat=n):
            m = sum(s * d for s, d in zip(signs, diffs)) / n
            if abs(m) >= abs(obs) - 1e-12:
                ge += 1
        p_val = ge / total
    else:
        rng = random.Random(seed)
        n_perm = 20000
        ge = 0
        for _ in range(n_perm):
            m = sum((1.0 if rng.random() < 0.5 else -1.0) * d for d in diffs) / n
            if abs(m) >= abs(obs) - 1e-12:
                ge += 1
        p_val = (ge + 1) / (n_perm + 1)

    rng_b = random.Random(seed + 17)
    boots = sorted(sum(diffs[rng_b.randrange(n)] for _ in range(n)) / n for _ in range(n_boot))
    ci95 = [round(boots[int(0.025 * n_boot)], 4), round(boots[int(0.975 * n_boot)], 4)]
    return {
        "n": n,
        "mean_a": round(statistics.mean(vals_a), 4),
        "mean_b": round(statistics.mean(vals_b), 4),
        "delta": round(obs, 4),
        "ci95": ci95,
        "wins": wins,
        "ties": ties,
        "losses": losses,
        "p_perm_2s": round(p_val, 5),
    }


def load_clean_v53() -> tuple[dict, str]:
    for cand in (
        ROOT / "thesis_batch2/clean_v53_all8_5seed_s01234_summary.json",
        ROOT / "thesis_batch2/clean_v53_all8_4seed_s0123_summary.json",
        ROOT / "thesis_batch2/clean_v53_all8_3seed_s012_summary.json",
    ):
        if cand.is_file():
            return json.loads(cand.read_text()), cand.name
    raise FileNotFoundError("No Clean-v5.3 multi-seed summary found")


def load_combined_dbmol() -> dict:
    p4_p = ROOT / "thesis_baselines/dbmol_fixed_msa_post4_5oracle_summary.json"
    d4_p = ROOT / "thesis_baselines/dbmol_fixed_msa_dbm4_5oracle_summary.json"
    arms: dict[str, dict[str, dict]] = {}
    for p in (p4_p, d4_p):
        if not p.is_file():
            continue
        d = json.loads(p.read_text())
        for arm, info in d.get("arms", {}).items():
            arms.setdefault(arm, {}).update(info.get("per_target", {}))
    out = {}
    metrics = [
        "bz_pkt_ipsae", "px_pkt_ipsae", "of3_pkt_ipsae", "ch_pkt_ipsae", "m4_pkt",
        "bcov35_sh_bz", "bcov35_ref35_bz", "dist_bz", "succ_bz",
        "vina", "cnn", "pb75", "strain", "qed", "sa", "ref_sim", "div",
    ]
    for arm, pt in arms.items():
        out[arm] = {
            "n_targets": len(pt),
            "per_target": pt,
            "macro_all": {m: _mean([pt[t].get(m) for t in ALL8 if t in pt]) for m in metrics},
            "macro_postcutoff4": {m: _mean([pt[t].get(m) for t in POST4 if t in pt]) for m in metrics},
            "macro_dbmol4": {m: _mean([pt[t].get(m) for t in DBM4 if t in pt]) for m in metrics},
        }
    return out


def normalize_row(name: str, note: str, d: dict, *, src_type: str) -> dict:
    if src_type == "clean":
        return {
            "method": name,
            "note": note,
            "bz": d.get("bz"),
            "px": d.get("px"),
            "of3": d.get("of3"),
            "chai": d.get("chai"),
            "m4_pkt": d.get("m4_pkt"),
            "pb75": d.get("pb75"),
            "strain": d.get("strain"),
            "vina": d.get("vina"),
            "cnn": d.get("cnn"),
            "cf_cnn": d.get("cf_cnn"),
            "qed": d.get("qed"),
            "sa": d.get("sa"),
            "bcov_sh": d.get("bcov"),
        }
    if src_type == "gs":
        pb = d.get("pb75_pct")
        return {
            "method": name,
            "note": note,
            "bz": d.get("bz3s_ipsae"),
            "px": d.get("px_pkt_ipsae"),
            "of3": d.get("of3_pkt_ipsae"),
            "chai": d.get("ch_pkt_ipsae"),
            "m4_pkt": d.get("m4_pkt"),
            "pb75": (pb / 100.0) if pb is not None else None,
            "strain": d.get("mmff_mean"),
            "vina": d.get("gnina_vina"),
            "cnn": None,
            "cf_cnn": d.get("gnina_cnn"),
            "qed": d.get("qed"),
            "sa": d.get("sa"),
            "bcov_sh": d.get("bcov_35"),
        }
    if src_type == "crystal":
        return {
            "method": name,
            "note": note,
            "bz": d.get("bz"),
            "px": d.get("px"),
            "of3": d.get("of3"),
            "chai": d.get("chai"),
            "m4_pkt": d.get("m4_pkt"),
            "pb75": d.get("pb75"),
            "strain": d.get("strain"),
            "vina": None,
            "cnn": None,
            "cf_cnn": None,
            "qed": d.get("qed"),
            "sa": d.get("sa"),
            "bcov_sh": d.get("bcov_sh"),
        }
    # baseline summary
    return {
        "method": name,
        "note": note,
        "bz": d.get("bz_pkt_ipsae"),
        "px": d.get("px_pkt_ipsae"),
        "of3": d.get("of3_pkt_ipsae"),
        "chai": d.get("ch_pkt_ipsae"),
        "m4_pkt": d.get("m4_pkt"),
        "pb75": d.get("pb75"),
        "strain": d.get("strain"),
        "vina": d.get("vina"),
        "cnn": d.get("cnn"),
        "cf_cnn": None,
        "qed": d.get("qed"),
        "sa": d.get("sa"),
        "bcov_sh": d.get("bcov35_sh_bz"),
    }


def main() -> None:
    clean_d, clean_fn = load_clean_v53()
    n_clean_seeds = len(clean_d["seeds"])
    n_clean_runs = clean_d["n_runs"]

    cryst_d = json.loads((ROOT / "thesis_baselines/crystal_ref_8t_5oracle_parity.json").read_text())
    diff_d = json.loads((ROOT / "thesis_baselines/diffsbdd_8t_5oracle_summary.json").read_text())["arms"]["DiffSBDD"]
    ds_raw = json.loads((ROOT / "thesis_baselines/defog_synformer_8t_5oracle_summary.json").read_text())["arms"]
    defog_d = ds_raw["DeFoG_Uncond"]
    synf_d = ds_raw["SynFormer"]
    dbmol_d = load_combined_dbmol()

    gs_d = json.loads((ROOT / "thesis_baselines/gs_1hzul63_results_master_20270101.json").read_text())
    # Auto-detect 40-block or 24-block GS keys
    gs_prefix = "ul63_40blocks" if "ul63_40blocks_top5_all8" in gs_d else "ul63_24blocks"
    gs_nblk = gs_d[f"{gs_prefix}_top5_all8"]["n_blocks"]
    gs_seeds = gs_nblk // 8

    # Build Crystal split dicts from per-target entries
    def _cryst_split(ts: list[str]) -> dict:
        rows = [cryst_d["targets"][t] for t in ts if t in cryst_d["targets"]]
        return {
            "bz": _mean([r.get("bz3s_pkt_ipsae", r.get("bz3s_ipsae")) for r in rows]),
            "px": _mean([r.get("px_pkt_ipsae") for r in rows]),
            "of3": _mean([r.get("of3_pkt_ipsae") for r in rows]),
            "chai": _mean([r.get("ch_pkt_ipsae") for r in rows]),
            "m4_pkt": _mean([r.get("m4_pkt") for r in rows]),
            "pb75": _mean([1.0 if r.get("pb75_pass") else 0.0 for r in rows]),
            "strain": _mean([r.get("mmff_strain") for r in rows]),
            "qed": _mean([r.get("qed") for r in rows]),
            "sa": _mean([r.get("sa") for r in rows]),
            "bcov_sh": _mean([r.get("bcov_35") for r in rows]),
        }

    splits = [
        ("all8", "All 8 Aligned Targets", ALL8, "all8", "macro_all"),
        ("postcutoff4", "Strict Post-Cutoff 4 Targets (`21er, 9o0z, 9tht, 36en`)", POST4, "post4", "macro_postcutoff4"),
        ("dbmol4", "DBMol / LIT-PCBA 4 Targets (`2p15, 3zme, 4zzn, 2iok`)", DBM4, "dbmol4", "macro_dbmol4"),
    ]

    tables_out: dict[str, list[dict]] = {}
    for sk, _, ts, gs_sk, base_sk in splits:
        rows = [
            normalize_row("Co-Crystal Ref", "Experimental ligand (upper bound)", _cryst_split(ts), src_type="crystal"),
            normalize_row(f"GradStitching GS-1hZUL63 (Top-5, {gs_seeds}s)", f"{gs_nblk} runs, 1500 pre-anchors", gs_d[f"{gs_prefix}_top5_{gs_sk}"], src_type="gs"),
            normalize_row(f"Clean-v5.3 3-AF3 (Top-5 parity, {n_clean_seeds}s)", f"{n_clean_runs} runs, 0 pre-anchors, N=108", clean_d["top5_stitching_parity"][sk], src_type="clean"),
            normalize_row(f"Clean-v5.3 3-AF3 (Top-3, {n_clean_seeds}s)", f"{n_clean_runs} runs, 0 pre-anchors, N=108", clean_d["top3"][sk], src_type="clean"),
            normalize_row("SynFormer (Ref-Ligand #1)", "DBMol Table 1 upper bound (16/tgt)", synf_d[base_sk], src_type="base"),
            normalize_row("DiffSBDD (3D Pocket)", "3D pocket diffusion (16/tgt)", diff_d[base_sk], src_type="base"),
            normalize_row("DeFoG (Uncond)", "Unconditional graph flow (16/tgt)", defog_d[base_sk], src_type="base"),
        ]
        if "DBMol_FixedMSA_Guided" in dbmol_d:
            nt = dbmol_d["DBMol_FixedMSA_Guided"]["n_targets"]
            if sk == "postcutoff4" or nt == 8 or (sk == "dbmol4" and any(t in dbmol_d["DBMol_FixedMSA_Guided"]["per_target"] for t in DBM4)):
                rows.append(normalize_row(f"DBMol Fixed-MSA Guided ({nt}/8t)", "MSA=ON, rec=1, 50 steps, Eq.8", dbmol_d["DBMol_FixedMSA_Guided"][base_sk], src_type="base"))
                rows.append(normalize_row(f"DBMol Fixed-MSA Zero ({nt}/8t)", "Step-0 unoptimized DeFoG proj", dbmol_d["DBMol_FixedMSA_Zero"][base_sk], src_type="base"))
        tables_out[sk] = rows

    # Paired target-level statistical tests for Clean-v5.3 Top-5 (and Top-3) vs every comparator
    c_t5 = {t: clean_d["top5_stitching_parity"]["by_target"][t]["m4_pkt"] for t in ALL8}
    c_t3 = {t: clean_d["top3"]["by_target"][t]["m4_pkt"] for t in ALL8}
    gs_t5 = {t: gs_d["ul63_per_target"][t]["mean_top5_m4p"] for t in ALL8}
    cr_t = {t: cryst_d["targets"][t]["m4_pkt"] for t in ALL8}
    sy_t = {t: synf_d["per_target"][t]["m4_pkt"] for t in ALL8}
    di_t = {t: diff_d["per_target"][t]["m4_pkt"] for t in ALL8}
    df_t = {t: defog_d["per_target"][t]["m4_pkt"] for t in ALL8}

    paired = {
        "clean_t5_vs_synformer_8t": exact_paired_stats([c_t5[t] for t in ALL8], [sy_t[t] for t in ALL8]),
        "clean_t5_vs_diffsbdd_8t": exact_paired_stats([c_t5[t] for t in ALL8], [di_t[t] for t in ALL8]),
        "clean_t5_vs_defog_8t": exact_paired_stats([c_t5[t] for t in ALL8], [df_t[t] for t in ALL8]),
        "clean_t5_vs_gs_ul63_8t": exact_paired_stats([c_t5[t] for t in ALL8], [gs_t5[t] for t in ALL8]),
        "clean_t3_vs_gs_ul63_8t": exact_paired_stats([c_t3[t] for t in ALL8], [gs_t5[t] for t in ALL8]),
        "clean_t5_vs_crystal_8t": exact_paired_stats([c_t5[t] for t in ALL8], [cr_t[t] for t in ALL8]),
    }
    if "DBMol_FixedMSA_Guided" in dbmol_d:
        pt_g = dbmol_d["DBMol_FixedMSA_Guided"]["per_target"]
        pt_z = dbmol_d["DBMol_FixedMSA_Zero"]["per_target"]
        ts_dbm = [t for t in ALL8 if t in pt_g]
        paired[f"clean_t5_vs_dbmol_fixed_guided_{len(ts_dbm)}t"] = exact_paired_stats(
            [c_t5[t] for t in ts_dbm], [pt_g[t]["m4_pkt"] for t in ts_dbm]
        )
        paired[f"dbmol_fixed_guided_vs_zero_{len(ts_dbm)}t"] = exact_paired_stats(
            [pt_g[t]["m4_pkt"] for t in ts_dbm], [pt_z[t]["m4_pkt"] for t in ts_dbm]
        )

    # Also exact paired target x seed block test Clean-v5.3 vs GS-1hZUL63 on all overlapping (target, seed) pairs
    clean_blk = {(r["target"], int(r["seed"])): r["metrics_topk"] for r in clean_d["per_run"]}
    gs_blk = {}
    for t in ALL8:
        for s_str, sd in gs_d["ul63_per_target"][t]["seeds"].items():
            gs_blk[(t, int(s_str))] = sd["top5"]
    shared_keys = sorted(set(clean_blk) & set(gs_blk))
    if shared_keys:
        c_m4s = [sum(clean_blk[k][m] for m in ("bz", "px", "of3", "chai")) / 4.0 for k in shared_keys]
        g_m4s = [gs_blk[k]["m4_pkt"] for k in shared_keys]
        paired[f"clean_t5_vs_gs_ul63_{len(shared_keys)}blocks"] = exact_paired_stats(c_m4s, g_m4s)

    # Build Unconfounded Frozen Clean-v5.3 1/2/3-AF3 Goodhart Frontier (POST4 x S0-S2, n=12/arm)
    frontier_specs = [
        ("1af3_N108", "Clean-v5.3 1-AF3 (`N=108`, 108 folds)", ROOT / "thesis_batch2/frontier_1af3/campaign_summary_N108.json"),
        ("1af3_N324", "Clean-v5.3 1-AF3 (`N=324`, 324 folds = eq-compute)", ROOT / "thesis_batch2/frontier_1af3/campaign_summary_N324.json"),
        ("2af3_N108", "Clean-v5.3 2-AF3 (`N=108`, 216 folds)", ROOT / "thesis_batch2/frontier_2af3/campaign_summary_N108.json"),
        ("2af3_N168", "Clean-v5.3 2-AF3 (`N=168`, 336 folds ≈ eq-compute)", ROOT / "thesis_batch2/frontier_2af3/campaign_summary_N168.json"),
    ]
    frontier_runs: dict[str, dict[tuple[str, int], dict]] = {}
    frontier_labels: dict[str, str] = {
        "3af3_N108": "Clean-v5.3 3-AF3 (`N=108`, 324 folds = eq-compute)",
    }
    # Extract exact matched 3-AF3 N108 runs on POST4 x {0, 1, 2} from clean_d
    frontier_runs["3af3_N108"] = {
        (r["target"], int(r["seed"])): r
        for r in clean_d["per_run"]
        if r["target"] in POST4 and int(r["seed"]) in (0, 1, 2)
    }
    for key, label, p in frontier_specs:
        frontier_labels[key] = label
        if p.is_file():
            fd = json.loads(p.read_text())
            frontier_runs[key] = {
                (r["target"], int(r["seed"])): r
                for r in fd.get("per_run", [])
                if r.get("target") in POST4 and int(r.get("seed", -1)) in (0, 1, 2)
            }

    def _agg_frontier(runs_map: dict[tuple[str, int], dict], mk: str) -> dict:
        ms = [r[mk] for r in runs_map.values() if r.get(mk)]
        bz = _mean([m.get("bz") for m in ms])
        px = _mean([m.get("px") for m in ms])
        of3 = _mean([m.get("of3") for m in ms])
        ch = _mean([m.get("chai") for m in ms])
        m4_list = [
            sum(m[k] for k in ("bz", "px", "of3", "chai")) / 4.0
            for m in ms
            if all(m.get(k) is not None for k in ("bz", "px", "of3", "chai"))
        ]
        gap_list = [
            m["bz"] - m["chai"]
            for m in ms
            if m.get("bz") is not None and m.get("chai") is not None
        ]
        return {
            "n_runs": len(ms),
            "bz": bz,
            "px": px,
            "of3": of3,
            "chai": ch,
            "m4_pkt": _mean(m4_list),
            "goodhart_gap_bz_minus_ch": _mean(gap_list),
            "pb75": _mean([m.get("pb75") for m in ms]),
            "strain": _mean([m.get("strain") for m in ms]),
            "vina": _mean([m.get("vina") for m in ms]),
            "cf_cnn": _mean([m.get("cf_cnn") for m in ms]),
            "qed": _mean([m.get("qed") for m in ms]),
            "sa": _mean([m.get("sa") for m in ms]),
            "rmsd_bz_ch": _mean([m.get("rmsd_bz_ch") for m in ms]),
        }

    frontier_summary: dict[str, dict] = {}
    for arm_key in ("1af3_N108", "2af3_N108", "3af3_N108", "1af3_N324", "2af3_N168"):
        if arm_key in frontier_runs and frontier_runs[arm_key]:
            frontier_summary[arm_key] = {
                "label": frontier_labels[arm_key],
                "top5": _agg_frontier(frontier_runs[arm_key], "metrics_topk"),
                "top3": _agg_frontier(frontier_runs[arm_key], "metrics"),
            }

    frontier_paired: dict[str, dict] = {}
    for pair_name, a_k, b_k in (
        ("3af3_N108_vs_1af3_N108_same_N", "3af3_N108", "1af3_N108"),
        ("3af3_N108_vs_1af3_N324_eq_compute", "3af3_N108", "1af3_N324"),
        ("3af3_N108_vs_2af3_N108_same_N", "3af3_N108", "2af3_N108"),
        ("3af3_N108_vs_2af3_N168_eq_compute", "3af3_N108", "2af3_N168"),
        ("2af3_N168_vs_1af3_N324_eq_compute", "2af3_N168", "1af3_N324"),
        ("2af3_N108_vs_1af3_N108_same_N", "2af3_N108", "1af3_N108"),
    ):
        if a_k in frontier_runs and b_k in frontier_runs:
            sk_pair = sorted(set(frontier_runs[a_k]) & set(frontier_runs[b_k]))
            if sk_pair:
                pair_out = {}
                for view, mk in (("top5", "metrics_topk"), ("top3", "metrics")):
                    def _metric_vec(arm_d: dict, m_name: str) -> list[float]:
                        out_v = []
                        for k in sk_pair:
                            mm = arm_d[k][mk]
                            if m_name == "m4_pkt":
                                out_v.append(sum(mm[x] for x in ("bz", "px", "of3", "chai")) / 4.0)
                            elif m_name == "gap":
                                out_v.append(mm["bz"] - mm["chai"])
                            else:
                                out_v.append(float(mm[m_name]))
                        return out_v
                    pair_out[view] = {
                        "chai": exact_paired_stats(_metric_vec(frontier_runs[a_k], "chai"), _metric_vec(frontier_runs[b_k], "chai")),
                        "m4_pkt": exact_paired_stats(_metric_vec(frontier_runs[a_k], "m4_pkt"), _metric_vec(frontier_runs[b_k], "m4_pkt")),
                        "bz_minus_chai_gap": exact_paired_stats(_metric_vec(frontier_runs[a_k], "gap"), _metric_vec(frontier_runs[b_k], "gap")),
                        "pb75": exact_paired_stats(_metric_vec(frontier_runs[a_k], "pb75"), _metric_vec(frontier_runs[b_k], "pb75")),
                    }
                frontier_paired[pair_name] = pair_out

    out_dir = ROOT / "thesis_master"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_json = out_dir / "master_thesis_results.json"
    payload = {
        "clean_v53_source": clean_fn,
        "clean_v53_seeds": clean_d["seeds"],
        "gs_ul63_blocks": gs_nblk,
        "dbmol_fixed_targets": sorted(dbmol_d.get("DBMol_FixedMSA_Guided", {}).get("per_target", {}).keys()),
        "tables": tables_out,
        "paired_stats": paired,
        "per_target_m4_pkt": {
            t: {
                "crystal": round(cr_t[t], 4),
                "gs_ul63_t5": round(gs_t5[t], 4),
                "clean_v53_t5": round(c_t5[t], 4),
                "clean_v53_t3": round(c_t3[t], 4),
                "synformer": round(sy_t[t], 4),
                "diffsbdd": round(di_t[t], 4),
                "defog": round(df_t[t], 4),
                "dbmol_fixed_guided": round(dbmol_d["DBMol_FixedMSA_Guided"]["per_target"][t]["m4_pkt"], 4)
                if "DBMol_FixedMSA_Guided" in dbmol_d and t in dbmol_d["DBMol_FixedMSA_Guided"]["per_target"] else None,
                "dbmol_fixed_zero": round(dbmol_d["DBMol_FixedMSA_Zero"]["per_target"][t]["m4_pkt"], 4)
                if "DBMol_FixedMSA_Zero" in dbmol_d and t in dbmol_d["DBMol_FixedMSA_Zero"]["per_target"] else None,
            }
            for t in ALL8
        },
        "frontier_present": list(frontier_summary.keys()),
        "frontier_summary": frontier_summary,
        "frontier_paired": frontier_paired,
    }
    out_json.write_text(json.dumps(payload, indent=2))

    md = [
        f"# Master Thesis Benchmark Summary (`Clean-v5.3` {n_clean_seeds}-Seed `{n_clean_runs}` Runs vs `GS-1hZUL63` `{gs_nblk}` Runs & External Comparators)\n",
        "All methods evaluated on the exact same 8 byte-for-byte aligned targets (`21er, 9o0z, 9tht, 36en` strict post-cutoff; `2p15, 3zme, 4zzn, 2iok` DBMol/LIT-PCBA resolved sequences), identical pocket definitions, identical `.a3m` / `.aligned.pqt` MSAs, 3-seed Boltz-2 `[42, 43, 44]`, Protenix-Base, OpenFold3, mutually unseen Chai-1, 2-seed GNINA, PoseBusters PB75, MMFF94 strain, and DBMol-C.7 `BCov_3.5A`.\n",
    ]
    for sk, label, _, _, _ in splits:
        md.append(f"## {label}\n")
        md.append("| Method | Setup | `BZ` | `PX` | `OF3` | `Chai` | **`m4_pkt`** | `PB75` | `ΔE` | `Vina` | `CNN` | `cfCNN` | `QED` | `SA` | `BCov` |")
        md.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for r in tables_out[sk]:
            md.append(
                f"| **{r['method']}** | {r['note']} | {_f(r['bz'])} | {_f(r['px'])} | {_f(r['of3'])} | {_f(r['chai'])} "
                f"| **{_f(r['m4_pkt'])}** | {_f(r['pb75'], '.2f')} | {_f(r['strain'], '.1f')} | {_f(r['vina'], '+.2f')} "
                f"| {_f(r['cnn'])} | {_f(r['cf_cnn'])} | {_f(r['qed'], '.2f')} | {_f(r['sa'], '.2f')} | {_f(r['bcov_sh'], '.2f')} |"
            )
        md.append("")

    md.append("## Paired Statistical Comparisons (Exact Sign-Flip Permutation + 95% Paired Bootstrap CI)\n")
    md.append("| Comparison | `n` | Mean A | Mean B | `Δ (A − B)` | 95% Bootstrap CI | W–T–L | 2-sided `p` |")
    md.append("|---|---:|---:|---:|---:|---|---:|---:|")
    for k, st in paired.items():
        md.append(
            f"| `{k}` | {st['n']} | {st['mean_a']:.3f} | {st['mean_b']:.3f} | {st['delta']:+.3f} "
            f"| [{st['ci95'][0]:+.3f}, {st['ci95'][1]:+.3f}] | {st['wins']}–{st['ties']}–{st['losses']} | {st['p_perm_2s']:.4f} |"
        )
    md.append("")

    md.append("## Per-Target `m4_pkt` Head-to-Head Matrix (All 8 Aligned Targets)\n")
    md.append("| Target | Split | Crystal | `GS-1hZUL63` (T5) | **`Clean-v5.3` (T5)** | **`Clean-v5.3` (T3)** | `SynFormer` | `DiffSBDD` | `DeFoG` | `DBMol-MSA (G)` | `DBMol-MSA (Z)` |")
    md.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for t in ALL8:
        sp = "Post-4" if t in POST4 else "DBMol-4"
        pt = payload["per_target_m4_pkt"][t]
        md.append(
            f"| `{t}` | {sp} | {_f(pt['crystal'])} | {_f(pt['gs_ul63_t5'])} | **{_f(pt['clean_v53_t5'])}** | **{_f(pt['clean_v53_t3'])}** "
            f"| {_f(pt['synformer'])} | {_f(pt['diffsbdd'])} | {_f(pt['defog'])} | {_f(pt['dbmol_fixed_guided'])} | {_f(pt['dbmol_fixed_zero'])} |"
        )
    md.append("")

    md.append("## Verbatim Published DBMol Paper Table 1 Reference (`arXiv:2607.19237v1`, 7 LIT-PCBA Targets, 100 Valid Mols, Zero Post-Selection)\n")
    md.append("| Method (Published Table 1) | Conditioning | `BCov` | `AF3 Succ` | `iPAE` | `Dist (Å)` | `Div` | `Vina` | `Boltz Succ` |")
    md.append("|---|---|---:|---:|---:|---:|---:|---:|---:|")
    for row in [
        ("DeFoG", "Unconditional graph flow", "0.37", "0.75", "16.5", "6.2", "0.89", "-8.0", "0.14"),
        ("DiffSBDD", "3D pocket diffusion", "0.50", "0.94", "13.3", "4.4", "0.85", "-8.3", "0.26"),
        ("CGFlow-ZS", "3D pocket synth flow (ICML '25)", "0.35", "0.80", "15.3", "5.5", "0.92", "-8.2", "0.22"),
        ("ShEPhERD", "3D pharmacophore/shape", "0.37", "0.88", "13.4", "5.2", "0.90", "-8.5", "0.27"),
        ("SynCoGen", "3D synth co-generation", "0.41", "0.84", "15.2", "5.0", "0.90", "-8.4", "0.20"),
        ("SynFormer", "Reference-ligand analog (#1)", "0.55", "0.93", "11.5", "4.3", "0.53", "-9.0", "0.57"),
        ("DBMol", "Boltz-2 grad + DeFoG proj", "0.51", "0.92", "11.8", "4.6", "0.89", "-8.7", "0.47"),
    ]:
        md.append(f"| {row[0]} | {row[1]} | {row[2]} | {row[3]} | {row[4]} | {row[5]} | {row[6]} | {row[7]} | {row[8]} |")
    md.append("\n*Calibration note:* Our re-evaluation on the 4 DBMol/LIT-PCBA overlap targets closely reproduces published Table 1 metrics for both `DiffSBDD` (`BCov_35 = 0.477, Succ = 0.95` vs published `0.50 / 0.94`) and `SynFormer` (`BCov_35 = 0.523, Succ = 0.98, RefSim = 0.44` vs published `0.55 / 0.93` & Table 5 `0.447`). `CGFlow-ZS` public weights (`3dsynthflow_tacogfn.ckpt`) hard-code `n_type = 430` from the authors' unreleased `stock-2504-druglike` Enamine catalog index without storing the key map, so we report its verbatim published Table 1 row rather than misaligning weights.\n")

    if len(frontier_summary) > 1:
        md.append("## Unconfounded Frozen `Clean-v5.3` `1/2/3-AF3` Goodhart Frontier (`21er, 9o0z, 9tht, 36en × S0–S2`, `n = 12`/arm)\n")
        for view_lbl, vk in (("Top-5 Diverse (Parity)", "top5"), ("Top-3 Diverse", "top3")):
            md.append(f"### {view_lbl}\n")
            md.append("| Arm | `n` | `BZ` | `PX` | `OF3` | **Unseen `Chai`** | **`m4_pkt`** | `BZ−Chai` Gap | `PB75` | `Vina` | `cfCNN` | `QED` | `SA` | `BZ↔Chai (Å)` |")
            md.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
            for ak in ("1af3_N108", "2af3_N108", "3af3_N108", "1af3_N324", "2af3_N168"):
                if ak not in frontier_summary:
                    continue
                fs = frontier_summary[ak]
                r = fs[vk]
                md.append(
                    f"| **{fs['label']}** | {r['n_runs']} | {_f(r['bz'])} | {_f(r['px'])} | {_f(r['of3'])} "
                    f"| **{_f(r['chai'])}** | **{_f(r['m4_pkt'])}** | {_f(r['goodhart_gap_bz_minus_ch'], '+.3f')} "
                    f"| {_f(r['pb75'], '.2f')} | {_f(r['vina'], '+.2f')} | {_f(r['cf_cnn'])} "
                    f"| {_f(r['qed'], '.2f')} | {_f(r['sa'], '.2f')} | {_f(r['rmsd_bz_ch'], '.2f')} |"
                )
            md.append("")
        if frontier_paired:
            md.append("### Frontier Paired Block Tests (`n = 12` Target × Seed Blocks, Top-5 Parity)\n")
            md.append("| Pair | Metric | Mean A | Mean B | `Δ (A − B)` | 95% CI | W–T–L | 2-sided `p` |")
            md.append("|---|---|---:|---:|---:|---|---:|---:|")
            for pk, pdata in frontier_paired.items():
                for m_lbl, mk_s in (("Unseen `Chai`", "chai"), ("`m4_pkt`", "m4_pkt"), ("`BZ−Chai` Gap", "bz_minus_chai_gap"), ("`PB75`", "pb75")):
                    st = pdata["top5"][mk_s]
                    md.append(
                        f"| `{pk}` | {m_lbl} | {st['mean_a']:.3f} | {st['mean_b']:.3f} | {st['delta']:+.3f} "
                        f"| [{st['ci95'][0]:+.3f}, {st['ci95'][1]:+.3f}] | {st['wins']}–{st['ties']}–{st['losses']} | {st['p_perm_2s']:.4f} |"
                    )
            md.append("")

    out_md = out_dir / "master_thesis_results.md"
    out_md.write_text("\n".join(md))
    print(f"WROTE {out_json} and {out_md}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Merge HPC, mypc, & local GP DBMol-parity JSON audits into Batch 1 (S0-S1)
& Batch 2 (S0-S2) apples-to-apples thesis benchmark tables (Top-5 & Top-3, 8 aligned targets).
"""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np

RES_DIR = Path(__file__).resolve().parent.parent / "results"
DOCS_DIR = Path(__file__).resolve().parent.parent / "docs"
HPC_JSON = RES_DIR / "batch1_hpc_parity.json"
HPC_JSONS = [RES_DIR / "batch1_hpc_parity.json", RES_DIR / "batch1_hpc_wave2_parity.json", RES_DIR / "batch1_hpc_wave4_parity.json", RES_DIR / "batch1_hpc_wave5_parity.json"]
MYPC_JSON = RES_DIR / "batch1_mypc_parity.json"
MYPC_JSONS = [RES_DIR / "batch1_mypc_parity.json", RES_DIR / "batch1_mypc_wave2_parity.json", RES_DIR / "batch1_mypc_wave3_parity.json", RES_DIR / "batch1_mypc_wave4_parity.json"]
LOCAL_GP_JSON = RES_DIR / "batch1_mypc_gp_and_k20_parity.json"
CRYSTAL_JSON = RES_DIR / "crystal_ref_8t_5oracle_parity.json"
OUT_MD = DOCS_DIR / "BATCH1_PARITY_SUMMARY.md"

TARGETS_8 = ["2p15", "3zme", "4zzn", "2iok", "21er", "9o0z", "9tht", "36en"]
DBMOL_4 = ["2p15", "3zme", "4zzn", "2iok"]

MANIFEST: list[tuple[str, int, str, str, str, str]] = [
    ("21er", 0, "GS-1hZ", "hpc", "results_m2lab_m2_21er_s0_1hzfix_all3_v100", "M2_1hZ_RawDual_1s_small_preOnly"),
    ("21er", 1, "GS-1hZ", "mypc", "results_mypc_21er_s1_1hzfix_all3", "M2_1hZ_RawDual_1s_small_preOnly"),
    ("21er", 2, "GS-1hZ", "hpc", "results_m2lab_m2_21er_s2_1hzfix_all3_v100", "M2_1hZ_RawDual_1s_small_preOnly"),
    ("21er", 0, "GS-1hZScr", "hpc", "results_m2lab_m2_21er_s0_1hzfix_all3_v100", "M2_1hZScr_RawDual_1s_small_preOnly"),
    ("21er", 1, "GS-1hZScr", "mypc", "results_mypc_21er_s1_1hzfix_all3", "M2_1hZScr_RawDual_1s_small_preOnly"),
    ("21er", 2, "GS-1hZScr", "hpc", "results_m2lab_m2_21er_s2_1hzfix_all3_v100", "M2_1hZScr_RawDual_1s_small_preOnly"),
    ("21er", 0, "Base_GP_Full", "hpc", "results_m2lab_m2_21er_r17_split_raw_gp", "Base_GP_Full"),
    ("21er", 0, "Base_GP_Pre1500", "hpc", "results_m2lab_m2_21er_s0_gppre1500_v100", "Base_GP_Pre1500"),

    ("9o0z", 0, "GS-1hZ", "mypc", "results_dse_9o0z_s0_1hzfix_1s_ms", "M2_1hZ_RawDual_1s_small_preOnly"),
    ("9o0z", 1, "GS-1hZ", "mypc", "results_dse_9o0z_s1_1hzfix_all3", "M2_1hZ_RawDual_1s_small_preOnly"),
    ("9o0z", 2, "GS-1hZ", "mypc", "results_dse_9o0z_s2_1hzfix_all3", "M2_1hZ_RawDual_1s_small_preOnly"),
    ("9o0z", 0, "GS-1hZScr", "mypc", "results_dse_9o0z_s0_1hzscr_fix", "M2_1hZScr_RawDual_1s_small_preOnly"),
    ("9o0z", 1, "GS-1hZScr", "mypc", "results_dse_9o0z_s1_1hzfix_all3", "M2_1hZScr_RawDual_1s_small_preOnly"),
    ("9o0z", 2, "GS-1hZScr", "mypc", "results_dse_9o0z_s2_1hzfix_all3", "M2_1hZScr_RawDual_1s_small_preOnly"),
    ("9o0z", 0, "Base_GP_Full", "local_gp", "results_m2_9o0z_s0_core5_r17", "Base_GP_Full"),

    ("9tht", 0, "GS-1hZ", "mypc", "results_dse_9tht_s0_1hzfix_1s_ms", "M2_1hZ_RawDual_1s_small_preOnly"),
    ("9tht", 1, "GS-1hZ", "mypc", "results_dse_9tht_s1_1hzfix_1s_ms", "M2_1hZ_RawDual_1s_small_preOnly"),
    ("9tht", 2, "GS-1hZ", "mypc", "results_dse_9tht_s2_1hzfix_1s_ms", "M2_1hZ_RawDual_1s_small_preOnly"),
    ("9tht", 0, "GS-1hZScr", "mypc", "results_dse_9tht_s0_1hzscr_fix", "M2_1hZScr_RawDual_1s_small_preOnly"),
    ("9tht", 1, "GS-1hZScr", "mypc", "results_dse_9tht_s1_1hzscr_fix", "M2_1hZScr_RawDual_1s_small_preOnly"),
    ("9tht", 2, "GS-1hZScr", "mypc", "results_dse_9tht_s2_1hzscr_fix", "M2_1hZScr_RawDual_1s_small_preOnly"),
    ("9tht", 0, "Base_GP_Full", "local_gp", "results_m2_9tht_s0_core3_r17", "Base_GP_Full"),
    ("9tht", 0, "Base_GP_Pre1500", "mypc", "results_m2_9tht_s0_gppre1500_1hmr_r17", "Base_GP_Pre1500"),

    ("36en", 0, "GS-1hZ", "mypc", "results_dse_36en_s0_1hzfix_1s_ms", "M2_1hZ_RawDual_1s_small_preOnly"),
    ("36en", 1, "GS-1hZ", "mypc", "results_dse_36en_s1_1hzfix_1s_ms", "M2_1hZ_RawDual_1s_small_preOnly"),
    ("36en", 2, "GS-1hZ", "mypc", "results_dse_36en_s2_1hzfix_1s_ms", "M2_1hZ_RawDual_1s_small_preOnly"),
    ("36en", 0, "GS-1hZScr", "mypc", "results_dse_36en_s0_1hzscr_fix", "M2_1hZScr_RawDual_1s_small_preOnly"),
    ("36en", 1, "GS-1hZScr", "mypc", "results_dse_36en_s1_1hzscr_fix", "M2_1hZScr_RawDual_1s_small_preOnly"),
    ("36en", 2, "GS-1hZScr", "mypc", "results_dse_36en_s2_1hzscr_fix", "M2_1hZScr_RawDual_1s_small_preOnly"),
    ("36en", 0, "Base_GP_Full", "local_gp", "results_m2_36en_s0_all9_r17", "Base_GP_Full"),
    ("36en", 1, "Base_GP_Full", "local_gp", "results_m2_36en_s1_all6_r17", "Base_GP_Full"),
    ("36en", 0, "Base_GP_Pre1500", "hpc", "results_m2lab_m2_36en_s0_gppre1500_r17", "Base_GP_Pre1500"),

    ("2p15", 0, "GS-1hZ", "hpc", "results_m2lab_m2_2p15_s0_1hzfix_raw2hz_v100", "M2_1hZ_RawDual_1s_small_preOnly"),
    ("2p15", 1, "GS-1hZ", "hpc", "results_m2lab_m2_2p15_s1_1hzfix_all3_v100", "M2_1hZ_RawDual_1s_small_preOnly"),
    ("2p15", 0, "GS-1hZScr", "hpc", "results_m2lab_m2_2p15_s0_1hzfix_raw2hz_v100", "M2_1hZScr_RawDual_1s_small_preOnly"),
    ("2p15", 1, "GS-1hZScr", "hpc", "results_m2lab_m2_2p15_s1_1hzfix_all3_v100", "M2_1hZScr_RawDual_1s_small_preOnly"),
    ("2p15", 0, "Base_GP_Full", "hpc", "results_m2lab_m2_2p15_s0_gp_r17", "Base_GP_Full"),

    ("3zme", 0, "GS-1hZ", "hpc", "results_m2lab_m2_3zme_s0_1hzfix_all4_l40s", "M2_1hZ_RawDual_1s_small_preOnly"),
    ("3zme", 1, "GS-1hZ", "hpc", "results_m2lab_m2_3zme_s1_1hzfix_all3_v100", "M2_1hZ_RawDual_1s_small_preOnly"),
    ("3zme", 0, "GS-1hZScr", "hpc", "results_m2lab_m2_3zme_s0_1hzfix_all4_l40s", "M2_1hZScr_RawDual_1s_small_preOnly"),
    ("3zme", 1, "GS-1hZScr", "hpc", "results_m2lab_m2_3zme_s1_1hzfix_all3_v100", "M2_1hZScr_RawDual_1s_small_preOnly"),
    ("3zme", 0, "Base_GP_Full", "hpc", "results_m2lab_m2_3zme_s0_gp_full_v100", "Base_GP_Full"),

    ("4zzn", 0, "GS-1hZ", "hpc", "results_m2lab_m2_4zzn_s0_1hzfix_all3_v100", "M2_1hZ_RawDual_1s_small_preOnly"),
    ("4zzn", 1, "GS-1hZ", "hpc", "results_m2lab_m2_4zzn_s1_1hzfix_all3_a100", "M2_1hZ_RawDual_1s_small_preOnly"),
    ("4zzn", 0, "GS-1hZScr", "hpc", "results_m2lab_m2_4zzn_s0_1hzfix_all3_v100", "M2_1hZScr_RawDual_1s_small_preOnly"),
    ("4zzn", 1, "GS-1hZScr", "hpc", "results_m2lab_m2_4zzn_s1_1hzfix_all3_a100", "M2_1hZScr_RawDual_1s_small_preOnly"),

    ("2iok", 0, "GS-1hZ", "hpc", "results_m2lab_m2_2iok_s0_1hzfix_v100", "M2_1hZ_RawDual_1s_small_preOnly"),
    ("2iok", 1, "GS-1hZ", "hpc", "results_m2lab_m2_2iok_s1_locked_v100", "M2_1hZ_RawDual_1s_small_preOnly"),
]

METRICS = [
    "m4_global", "m4_pkt", "bz3s_ipsae", "bz3s_iptm", "px_ipsae", "ch_ipsae", "of3_ipsae",
    "cent_A", "pb75_pct", "mmff_med", "bcov_35", "dist_A", "af3_succ", "div", "qed", "sa"
]


def avg(rows: list[dict], key: str) -> float | None:
    vals = [r[key] for r in rows if r.get(key) is not None]
    return float(np.mean(vals)) if vals else None


def fm(v: float | None, fmt: str = ".3f") -> str:
    return f"{v:{fmt}}" if v is not None else "—"


def main() -> None:
    hpc = {}
    for p in HPC_JSONS:
        if p.exists():
            hpc.update(json.load(open(p)))
    mypc = {}
    for p in MYPC_JSONS:
        if p.exists():
            mypc.update(json.load(open(p)))
    local_gp = json.load(open(LOCAL_GP_JSON)) if LOCAL_GP_JSON.exists() else {}
    cryst = json.load(open(CRYSTAL_JSON)) if CRYSTAL_JSON.exists() else {}
    srcs = {"hpc": hpc, "mypc": mypc, "local_gp": local_gp}

    records: dict[tuple[str, str], dict[int, dict]] = {}
    for tgt, seed, fam, src, folder, raw_arm in MANIFEST:
        d = srcs[src].get(folder, {}).get("arms", {}).get(raw_arm)
        if d:
            records.setdefault((tgt, fam), {})[seed] = d

    lines = [
        "# Apples-to-Apples Thesis Benchmark – Batch 1 (S0–S1) & Batch 2 (S0–S2) Parity Report",
        "",
        "Byte-for-byte aligned with `GraphSearchV2 Clean-v5.3` across all 8 core targets (4 DBMol resolved: `2P15, 3ZME, 4ZZN, 2IOK`; 4 post-cutoff: `21ER, 9O0Z, 9THT, 36EN`) and exact DBMol Sec C.7 (`arXiv:2607.19237v1`) metrics (`BCov_3.5A`, `Dist`, `AF3 Succ`, `Div`, `QED`, `SA`).",
        "",
    ]

    for batch_name, allowed_seeds in [("Batch 1 Pilot (Seeds S0–S1)", {0, 1}), ("Batch 2 Standard (All Completed Seeds S0–S2)", {0, 1, 2})]:
        for topk in ("top5", "top3"):
            lines.append(f"## {batch_name} – {topk.upper()} Diverse")
            lines.append("")
            lines.append("| Target | Arm | Seeds | 4M Glob | 4M Pkt | BZ3s (ipTM) | PX | Chai | OF3 | BCov3.5 | Dist (Å) | Succ | CentA | PB75 | MMFF | Div | QED | SA |")
            lines.append("| --- | --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")

            fam_target_means: dict[str, list[dict]] = {}
            fam_dbmol4_means: dict[str, list[dict]] = {}
            for tgt in TARGETS_8:
                for fam in ("GS-1hZ", "GS-1hZScr"):
                    sdict = records.get((tgt, fam), {})
                    use = [sdict[s][topk] for s in sorted(sdict) if s in allowed_seeds]
                    if not use:
                        continue
                    s_lbl = ",".join(str(s) for s in sorted(sdict) if s in allowed_seeds)
                    agg = {k: avg(use, k) for k in METRICS}
                    fam_target_means.setdefault(fam, []).append(agg)
                    if tgt in DBMOL_4:
                        fam_dbmol4_means.setdefault(fam, []).append(agg)
                    lines.append(
                        f"| `{tgt.upper()}` | `{fam}` | {s_lbl} | **{fm(agg['m4_global'])}** | {fm(agg['m4_pkt'])} | "
                        f"{fm(agg['bz3s_ipsae'])} ({fm(agg['bz3s_iptm'])}) | {fm(agg['px_ipsae'])} | {fm(agg['ch_ipsae'])} | {fm(agg['of3_ipsae'])} | "
                        f"{fm(agg['bcov_35'])} | {fm(agg['dist_A'],'.2f')} | {fm(agg['af3_succ'],'.2f')} | "
                        f"{fm(agg['cent_A'],'.2f')} | {fm(agg['pb75_pct'],'.0f')}% | {fm(agg['mmff_med'],'.1f')} | "
                        f"{fm(agg['div'])} | {fm(agg['qed'],'.2f')} | {fm(agg['sa'],'.2f')} |"
                    )
            lines.append("")
            lines.append(f"### Summary Means Across Targets ({batch_name}, {topk.upper()})")
            lines.append("| Scope & Method | Targets | 4M Glob | 4M Pkt | BZ ipTM | BCov3.5 | Dist (Å) | AF3 Succ | CentA | PB75 | MMFF | Div | QED | SA |")
            lines.append("| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
            for scope, bucket in [("All 8 Aligned", fam_target_means), ("DBMol-4 Overlap", fam_dbmol4_means)]:
                for fam in ("GS-1hZ", "GS-1hZScr"):
                    rows = bucket.get(fam, [])
                    if not rows:
                        continue
                    a = {k: avg(rows, k) for k in METRICS}
                    lines.append(
                        f"| {scope}: **`{fam}`** | {len(rows)} | **{fm(a['m4_global'])}** | {fm(a['m4_pkt'])} | {fm(a['bz3s_iptm'])} | "
                        f"**{fm(a['bcov_35'])}** | {fm(a['dist_A'],'.2f')} | **{fm(a['af3_succ'],'.2f')}** | "
                        f"{fm(a['cent_A'],'.2f')} | {fm(a['pb75_pct'],'.0f')}% | {fm(a['mmff_med'],'.1f')} | "
                        f"{fm(a['div'])} | {fm(a['qed'],'.2f')} | {fm(a['sa'],'.2f')} |"
                    )
            if cryst:
                for label, ck, n_t in [("All 8 Aligned: *Co-Crystal Ref*", "mean_all8", 8), ("DBMol-4 Overlap: *Co-Crystal Ref*", "mean_dbmol4", 4)]:
                    c = cryst.get(ck, {})
                    lines.append(
                        f"| {label} | {n_t} | **{fm(c.get('m4_global'))}** | {fm(c.get('m4_pkt'))} | {fm(c.get('bz3s_iptm'))} | "
                        f"**{fm(c.get('bcov_35'))}** | {fm(c.get('dist_A'),'.2f')} | **{fm(c.get('af3_succ'),'.2f')}** | "
                        f"{fm(c.get('cent_A'),'.2f')} | {fm(c.get('pb75_pct'),'.0f')}% | {fm(c.get('mmff_strain'),'.1f')} | "
                        f"— | {fm(c.get('qed'),'.2f')} | {fm(c.get('sa'),'.2f')} |"
                    )
            lines.append("| *Published DBMol Table 1 (arXiv:2607.19237v1, 7-tgt, 100 valid)* | *7* | *—* | *—* | *—* | *0.510* | *4.60* | *0.92* | *—* | *—* | *—* | *0.890* | *—* | *—* |")
            lines.append("")

    OUT_MD.write_text("\n".join(lines) + "\n")
    for i, ln in enumerate(lines):
        if ln.startswith("### Summary Means") and "Batch 1" in ln:
            print("\n" + "\n".join(lines[i:i+11]))


if __name__ == "__main__":
    main()

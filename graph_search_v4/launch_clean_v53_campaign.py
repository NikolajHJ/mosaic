#!/usr/bin/env python3
"""Parameterized DTU HPC Launcher & Summary Exporter for Frozen Clean-v5.3 Campaigns.

Supports running frozen `Clean-v5.3` across any list of targets, seeds, wave budgets, and oracle
counts (`1af3`, `2af3`, `3af3`, singly or co-batched in one campaign), including:
  - Strict preflight verification of fixtures, `.a3m` MSAs, Chai-1 `.aligned.pqt` MSAs, ZINC library,
    caches, Python environments, and `ARM_SPECS` before emitting or submitting any job.
  - Strict HPC concurrency cap (`--max-v100 2` default: `1af3` uses 1 V100 `BZ`, `2af3` uses `BZ || PX`,
    `3af3`/mixed uses `BZ || (PX -> OF3)`), plus 1 brief `gpul40s` job for unseen `Chai-1` HF evaluation.
  - Full 4-way HF MSA evaluation (`Boltz-2` 2-seed, `Protenix-Base`, `OpenFold3`, `Chai-1`) + rigid &
    co-folded `GNINA` + automatic `campaign_summary.json` and `campaign_summary.md` export on completion.
  - Safe-by-default `--dry-run` mode: requires explicit `--submit` to run `bsub`.

Examples:
  # Dry-run preflight & DAG check (zero jobs queued):
  python launch_clean_v53_campaign.py \\
      --campaign-name final_thesis_v53 \\
      --targets 21er 36en 9o0z 9tht 2p15full 3zmefull 4zzn \\
      --seeds 0 1 2 --oracles 1af3 2af3 3af3 --n-waves 9 --dry-run

  # Submit a real campaign:
  python launch_clean_v53_campaign.py \\
      --campaign-name phase29f_v53_readiness_3t \\
      --targets 2p15full 3zmefull 4zzn --seeds 0 --oracles 3af3 --n-waves 9 --submit

  # Re-run summary export on an existing completed campaign directory:
  python launch_clean_v53_campaign.py --summarize --campaign-dir /path/to/campaign_dir
"""
from __future__ import annotations

import argparse
import json
import math
import re
import statistics
import subprocess
import sys
from pathlib import Path

DEFAULT_ROOT = Path("/work3/s224177/research_v4_20261222")
DEFAULT_SCORING = Path("/work3/s224177/overnight_20261217/scoring")
DEFAULT_CODE = DEFAULT_ROOT / "code_v503"
DEFAULT_FIX_DIRS = (
    "/work3/s224177/research_v4_20261222/fixtures:"
    "/work3/s224177/research_v4_20261222/fixtures_v414:"
    "/work3/s224177/overnight_20261217/scoring/fixtures"
)

ORACLE_TO_ARM = {
    "1af3": "v53_clean_1af3",
    "2af3": "v53_clean_2af3",
    "3af3": "v53_clean_3af3",
}


def _fmt_walltime(minutes: int, *, max_hours: int = 24) -> str:
    mins = max(15, min(int(minutes), max_hours * 60))
    return f"{mins // 60}:{mins % 60:02d}"


def _find_fixture_dir(fix_dirs: str, target: str) -> Path | None:
    for d in fix_dirs.split(":"):
        p = Path(d) / target
        if p.is_dir():
            return p
    return None


def preflight_verify(
    *,
    targets: list[str],
    arms: list[str],
    code_dir: Path,
    root_dir: Path,
    scoring_dir: Path,
    fix_dirs: str,
    msa_dir: Path,
    chai_msa_root: Path,
    zinc_path: Path,
    require_chai_msa: bool = True,
) -> list[str]:
    """Verify all required code, ARM_SPECS, fixtures, MSAs, caches, and binaries exist."""
    errors: list[str] = []
    extra_dir = root_dir / "extra_models"

    required_paths = [
        ("code clean_v5.py", code_dir / "clean_v5.py"),
        ("code run_highutil_multioracle_wave.py", code_dir / "run_highutil_multioracle_wave.py"),
        ("code run_phase22_multioracle_search.py", code_dir / "run_phase22_multioracle_search.py"),
        ("ZINC library", zinc_path),
        ("Boltz-2 python", scoring_dir / "envs/boltz/bin/python"),
        ("Protenix python", scoring_dir / "envs/protenix/bin/python"),
        ("OpenFold3 bin", extra_dir / "envs/openfold3/bin/run_openfold"),
        ("OpenFold3 ckpt", extra_dir / "cache/openfold3/of3-ob-2025-06-30-174k.pt"),
        ("Chai-1 python", extra_dir / "envs/chai1/bin/python"),
        ("GNINA wrapper", scoring_dir / "dock_binary.sh"),
        ("Boltz cache", scoring_dir / "cache/boltz"),
        ("Protenix cache", scoring_dir / "cache/protenix"),
        ("Chai-1 cache", extra_dir / "cache/chai1"),
    ]
    for label, p in required_paths:
        if not p.exists():
            errors.append(f"MISSING {label}: {p}")

    # Verify ARM_SPECS registrations in frozen code_dir
    p22_path = code_dir / "run_phase22_multioracle_search.py"
    if p22_path.exists():
        txt = p22_path.read_text()
        for arm in arms:
            if f'"{arm}"' not in txt:
                errors.append(f"MISSING ARM_SPECS entry `{arm}` in {p22_path}")

    # Verify every target's fixture + .a3m MSA + Chai-1 .aligned.pqt MSA
    for t in targets:
        fdir = _find_fixture_dir(fix_dirs, t)
        if fdir is None:
            errors.append(f"MISSING fixture dir for target `{t}` in {fix_dirs}")
        else:
            for fname in ("protein.pdb", "pocket.json", "reference.sdf"):
                if not (fdir / fname).exists():
                    errors.append(f"MISSING fixture file for `{t}`: {fdir / fname}")
        msa_p = msa_dir / f"{t}.a3m"
        if not (msa_p.exists() and msa_p.stat().st_size > 100):
            errors.append(f"MISSING/EMPTY .a3m MSA for `{t}`: {msa_p}")
        ch_dir = chai_msa_root / t
        pqt_files = list(ch_dir.glob("*.aligned.pqt")) if ch_dir.is_dir() else []
        if require_chai_msa and not pqt_files:
            errors.append(f"MISSING Chai-1 .aligned.pqt MSA for `{t}` in {ch_dir}")

    return errors


def _bsub(script_path: Path, *, submit: bool) -> str:
    subprocess.run(["bash", "-n", str(script_path)], check=True)
    if not submit:
        return f"DRY_{script_path.stem}"
    out = subprocess.check_output(["bsub"], stdin=script_path.open("rb"), text=True)
    m = re.search(r"<(\d+)>", out)
    if not m:
        raise RuntimeError(f"Failed to parse bsub job ID from output: {out!r}")
    return m.group(1)


def _write_bsub(path: Path, lines: list[str]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n")
    path.chmod(0o755)
    return path


def summarize_campaign(campaign_dir: Path, *, checkpoint_tag: str | None = None) -> tuple[Path, Path]:
    """Aggregate all completed `phase22_v415_final_*.json` files in a campaign into JSON + Markdown."""
    spec = json.loads((campaign_dir / "campaign_spec.json").read_text())
    n_waves = int(spec.get("n_waves", 9))
    ck_tag = checkpoint_tag or f"N{n_waves * 12}"
    sfx = f"_{ck_tag}" if ck_tag else ""

    per_run: list[dict] = []
    crystal_by_target: dict[str, dict] = {}
    missing_runs: list[str] = []

    def _agg_rows(rows: list[dict]) -> dict:
        def _m(key: str) -> float | None:
            vs = [float(r[key]) for r in rows if r.get(key) is not None]
            return round(statistics.mean(vs), 4) if vs else None

        cf_vs = [
            float(r["bz_cofold_gnina"]["min_cnn_score"])
            for r in rows
            if isinstance(r.get("bz_cofold_gnina"), dict) and r["bz_cofold_gnina"].get("min_cnn_score") is not None
        ]
        rm_keys = ("bz_vs_px", "bz_vs_of3", "of3_vs_px", "bz_vs_ch")
        rms: dict[str, list[float]] = {k: [] for k in rm_keys}
        for r in rows:
            rm = r.get("cross_model_rmsd_A") or {}
            for k in rm_keys:
                if rm.get(k) is not None:
                    rms[k].append(float(rm[k]))
        return {
            "n_mols": len(rows),
            "bz": _m("msa_bz_ipsae"),
            "affp": _m("msa_bz_aff_prob"),
            "px": _m("px_msa_pkt_ipsae"),
            "of3": _m("of3_pkt_ipsae"),
            "chai": _m("chai_pkt_ipsae"),
            "pb75": _m("msa_bz_pb"),
            "strain": _m("msa_bz_mmff_strain"),
            "vina": _m("vina_2s_mean"),
            "cnn": _m("cnn_score_2s"),
            "cf_cnn": round(statistics.mean(cf_vs), 4) if cf_vs else None,
            "qed": _m("qed"),
            "sa": _m("ertl_sa"),
            "bcov": _m("bz_bcov_35A"),
            "chai_pb75": _m("chai_pb75"),
            "chai_strain": _m("chai_strain"),
            "rmsd_bz_px": round(statistics.mean(rms["bz_vs_px"]), 3) if rms["bz_vs_px"] else None,
            "rmsd_bz_of3": round(statistics.mean(rms["bz_vs_of3"]), 3) if rms["bz_vs_of3"] else None,
            "rmsd_of3_px": round(statistics.mean(rms["of3_vs_px"]), 3) if rms["of3_vs_px"] else None,
            "rmsd_bz_ch": round(statistics.mean(rms["bz_vs_ch"]), 3) if rms["bz_vs_ch"] else None,
            "_raw_bz_of3": rms["bz_vs_of3"],
            "_raw_bz_ch": rms["bz_vs_ch"],
        }

    for r in spec["runs"]:
        rd = Path(r["run_dir"])
        fin_p = rd / f"phase22_v415_final{sfx}.json"
        if not fin_p.exists():
            fin_p = rd / "phase22_v415_final.json"
        if not fin_p.exists():
            missing_runs.append(r["run_id"])
            continue
        data = json.loads(fin_p.read_text())
        evs = data.get("evaluations") or []
        t, arm = r["target"], r["arm"]
        cryst = [e for e in evs if e.get("target") == t and e.get("arm") == "crystal"]
        if cryst and t not in crystal_by_target:
            crystal_by_target[t] = _agg_rows(cryst)
        mols = sorted(
            [e for e in evs if e.get("target") == t and e.get("arm") == arm],
            key=lambda e: int(e.get("rank", 999)),
        )
        if not mols:
            missing_runs.append(r["run_id"])
            continue
        mols_top3 = [e for e in mols if int(e.get("rank", 999)) <= 3] or mols[:3]
        agg = _agg_rows(mols_top3)
        agg_all = _agg_rows(mols) if len(mols) > len(mols_top3) else None
        per_run.append({
            "run_id": r["run_id"],
            "target": t,
            "arm": arm,
            "seed": int(r["seed"]),
            "final_json": str(fin_p),
            "metrics": {k: v for k, v in agg.items() if not k.startswith("_")},
            "metrics_topk": ({k: v for k, v in agg_all.items() if not k.startswith("_")} if agg_all else None),
            "_raw_bz_of3": agg["_raw_bz_of3"],
            "_raw_bz_ch": agg["_raw_bz_ch"],
            "_raw_bz_of3_all": (agg_all["_raw_bz_of3"] if agg_all else agg["_raw_bz_of3"]),
            "_raw_bz_ch_all": (agg_all["_raw_bz_ch"] if agg_all else agg["_raw_bz_ch"]),
        })

    # Aggregate by arm across all completed runs (always Top-3; plus Top-K if eval_top_k > 3)
    metric_keys = [
        "bz", "affp", "px", "of3", "chai", "pb75", "strain",
        "vina", "cnn", "cf_cnn", "qed", "sa", "bcov", "rmsd_bz_px", "rmsd_bz_of3", "rmsd_bz_ch",
    ]
    def _build_arm_block(m_field: str, bo_field: str, bc_field: str) -> dict[str, dict]:
        out: dict[str, dict] = {}
        for arm in sorted({x["arm"] for x in per_run}):
            sub = [x for x in per_run if x["arm"] == arm and x.get(m_field)]
            if not sub:
                continue
            means = {}
            for k in metric_keys:
                vs = [x[m_field][k] for x in sub if x[m_field].get(k) is not None]
                means[k] = round(statistics.mean(vs), 4) if vs else None
            raw_bo = [v for x in sub for v in x[bo_field]]
            raw_bc = [v for x in sub for v in x[bc_field]]
            cal_ch = [x[m_field]["chai"] for x in sub if x["target"] != "36en" and x[m_field].get("chai") is not None]
            cal_bc = [v for x in sub if x["target"] != "36en" for v in x[bc_field]]
            out[arm] = {
                "n_runs": len(sub),
                "means": means,
                "cal_chai": round(statistics.mean(cal_ch), 4) if cal_ch else None,
                "rmsd_bz_of3_med": round(statistics.median(raw_bo), 3) if raw_bo else None,
                "rmsd_bz_ch_med": round(statistics.median(raw_bc), 3) if raw_bc else None,
                "cal_rmsd_bz_ch_mean": round(statistics.mean(cal_bc), 3) if cal_bc else None,
                "cal_rmsd_bz_ch_med": round(statistics.median(cal_bc), 3) if cal_bc else None,
            }
        return out

    by_arm = _build_arm_block("metrics", "_raw_bz_of3", "_raw_bz_ch")
    by_arm_topk = _build_arm_block("metrics_topk", "_raw_bz_of3_all", "_raw_bz_ch_all")

    out_json_data = {
        "campaign_name": spec["campaign_name"],
        "checkpoint_tag": ck_tag,
        "n_waves": n_waves,
        "eval_top_k": int(spec.get("eval_top_k", 3)),
        "bz_eval_seeds": spec.get("bz_eval_seeds", [42, 101]),
        "n_completed": len(per_run),
        "n_expected": len(spec["runs"]),
        "missing_runs": missing_runs,
        "by_arm": by_arm,
        "by_arm_topk": by_arm_topk,
        "crystal_by_target": {t: {k: v for k, v in d.items() if not k.startswith("_")} for t, d in crystal_by_target.items()},
        "per_run": [{k: v for k, v in x.items() if not k.startswith("_")} for x in per_run],
    }
    out_json = campaign_dir / f"campaign_summary{sfx}.json"
    out_json.write_text(json.dumps(out_json_data, indent=2))

    # Build clean Markdown table
    def _f(v: float | None, fmt: str = ".3f") -> str:
        return format(v, fmt) if v is not None else "–"

    md_lines = [
        f"# Campaign Summary: `{spec['campaign_name']}` (`{ck_tag}`, `{len(per_run)}/{len(spec['runs'])}` runs, `Top-{spec.get('eval_top_k', 3)}`, BZ seeds `{spec.get('bz_eval_seeds', [42, 101])}`)\n",
        "## Arm-Level Means (Top-3 Diverse, `T < 0.65`)\n",
        "| Arm | Runs | `BZ` | `AffP` | `PX` | `OF3` | `Chai` (`cal`) | `PB75` | `ΔE` | `Vina` | `CNN` | `cfCNN` | `QED` | `SA` | `BCov` | `BZ↔OF3` (med) | `calBZ↔Ch` (med) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for arm, info in by_arm.items():
        m = info["means"]
        md_lines.append(
            f"| `{arm}` | {info['n_runs']} | {_f(m['bz'])} | {_f(m['affp'])} | {_f(m['px'])} | {_f(m['of3'])} "
            f"| {_f(m['chai'])} ({_f(info['cal_chai'])}) | {_f(m['pb75'], '.2f')} | {_f(m['strain'], '.1f')} "
            f"| {_f(m['vina'], '+.2f')} | {_f(m['cnn'])} | {_f(m['cf_cnn'])} | {_f(m['qed'], '.2f')} | {_f(m['sa'], '.2f')} "
            f"| {_f(m.get('bcov'), '.2f')} "
            f"| {_f(m['rmsd_bz_of3'], '.2f')} Å ({_f(info['rmsd_bz_of3_med'], '.2f')} Å) "
            f"| {_f(info['cal_rmsd_bz_ch_mean'], '.2f')} Å ({_f(info['cal_rmsd_bz_ch_med'], '.2f')} Å) |"
        )
    if by_arm_topk:
        md_lines.extend([
            f"\n## Arm-Level Means (Top-{spec.get('eval_top_k', 5)} Diverse, `T < 0.65` — Stitching Parity)\n",
            "| Arm | Runs | `BZ` | `AffP` | `PX` | `OF3` | `Chai` (`cal`) | `PB75` | `ΔE` | `Vina` | `CNN` | `cfCNN` | `QED` | `SA` | `BCov` | `BZ↔OF3` (med) | `calBZ↔Ch` (med) |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for arm, info in by_arm_topk.items():
            m = info["means"]
            md_lines.append(
                f"| `{arm}` | {info['n_runs']} | {_f(m['bz'])} | {_f(m['affp'])} | {_f(m['px'])} | {_f(m['of3'])} "
                f"| {_f(m['chai'])} ({_f(info['cal_chai'])}) | {_f(m['pb75'], '.2f')} | {_f(m['strain'], '.1f')} "
                f"| {_f(m['vina'], '+.2f')} | {_f(m['cnn'])} | {_f(m['cf_cnn'])} | {_f(m['qed'], '.2f')} | {_f(m['sa'], '.2f')} "
                f"| {_f(m.get('bcov'), '.2f')} "
                f"| {_f(m['rmsd_bz_of3'], '.2f')} Å ({_f(info['rmsd_bz_of3_med'], '.2f')} Å) "
                f"| {_f(info['cal_rmsd_bz_ch_mean'], '.2f')} Å ({_f(info['cal_rmsd_bz_ch_med'], '.2f')} Å) |"
            )

    md_lines.extend([
        "\n## Per-Run & Crystal Reference Results\n",
        "| Target | Arm | Seed | `BZ` | `AffP` | `PX` | `OF3` | `Chai` | `PB75` | `ΔE` | `Vina` | `CNN` | `cfCNN` | `QED` | `SA` | `BZ↔OF3` | `BZ↔Ch` |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for t in sorted(crystal_by_target):
        c = crystal_by_target[t]
        md_lines.append(
            f"| `{t}` | `crystal` | – | {_f(c['bz'])} | {_f(c['affp'])} | {_f(c['px'])} | {_f(c['of3'])} | {_f(c['chai'])} "
            f"| {_f(c['pb75'], '.2f')} | {_f(c['strain'], '.1f')} | {_f(c['vina'], '+.2f')} | {_f(c['cnn'])} | {_f(c['cf_cnn'])} "
            f"| {_f(c['qed'], '.2f')} | {_f(c['sa'], '.2f')} | {_f(c['rmsd_bz_of3'], '.2f')} Å | {_f(c['rmsd_bz_ch'], '.2f')} Å |"
        )
    for x in per_run:
        m = x["metrics"]
        md_lines.append(
            f"| `{x['target']}` | `{x['arm']}` | {x['seed']} | {_f(m['bz'])} | {_f(m['affp'])} | {_f(m['px'])} | {_f(m['of3'])} | {_f(m['chai'])} "
            f"| {_f(m['pb75'], '.2f')} | {_f(m['strain'], '.1f')} | {_f(m['vina'], '+.2f')} | {_f(m['cnn'])} | {_f(m['cf_cnn'])} "
            f"| {_f(m['qed'], '.2f')} | {_f(m['sa'], '.2f')} | {_f(m['rmsd_bz_of3'], '.2f')} Å | {_f(m['rmsd_bz_ch'], '.2f')} Å |"
        )
    if missing_runs:
        md_lines.append(f"\n*Missing runs:* `{', '.join(missing_runs)}`\n")

    out_md = campaign_dir / f"campaign_summary{sfx}.md"
    out_md.write_text("\n".join(md_lines) + "\n")
    print(f"[SUMMARY EXPORTED] {out_json} and {out_md} ({len(per_run)}/{len(spec['runs'])} runs)", flush=True)
    return out_json, out_md


def launch_campaign(args: argparse.Namespace) -> None:
    targets = list(dict.fromkeys(args.targets))
    seeds = list(dict.fromkeys(args.seeds))
    oracles = list(dict.fromkeys(args.oracles))
    arms = [ORACLE_TO_ARM[o] for o in oracles]
    n_waves = int(args.n_waves)
    if n_waves < 1:
        raise ValueError("--n-waves must be >= 1")

    root_dir = Path(args.root_dir)
    scoring_dir = Path(args.scoring_dir)
    extra_dir = root_dir / "extra_models"
    code_dir = Path(args.code_dir)
    msa_dir = Path(args.msa_dir or (root_dir / "msas"))
    chai_msa_root = Path(args.chai_msa_root or (extra_dir / "msas_chai1"))
    zinc_path = Path(args.zinc or (root_dir / "code/zinc10k_clean_noleak.smi"))
    cdir = Path(args.campaign_dir) if args.campaign_dir else (root_dir / args.campaign_name)

    errors = preflight_verify(
        targets=targets,
        arms=arms,
        code_dir=code_dir,
        root_dir=root_dir,
        scoring_dir=scoring_dir,
        fix_dirs=args.fix_dirs,
        msa_dir=msa_dir,
        chai_msa_root=chai_msa_root,
        zinc_path=zinc_path,
        require_chai_msa=not args.allow_missing_chai_msa,
    )
    if errors:
        print("=== PREFLIGHT VERIFICATION FAILED ===", file=sys.stderr)
        for err in errors:
            print(f"  [ERROR] {err}", file=sys.stderr)
        sys.exit(2)

    runs = []
    for t in targets:
        for o in oracles:
            arm = ORACLE_TO_ARM[o]
            for s in seeds:
                rid = f"{t}_{o}_s{s}"
                rdir = str(cdir / "runs" / rid)
                runs.append({
                    "run_id": rid,
                    "run_dir": rdir,
                    "target": t,
                    "arm": arm,
                    "seed": int(s),
                })

    k_runs = len(runs)
    need_px = any(o in ("2af3", "3af3") for o in oracles)
    need_of3 = any(o == "3af3" for o in oracles)
    max_v100_used = 1 if (not need_px and not need_of3) else min(int(args.max_v100), 2)

    eval_top_k = int(args.eval_top_k)
    bz_eval_seeds = [int(s) for s in dict.fromkeys(args.bz_eval_seeds)]

    # Dynamic safe walltime scaling (minutes) from co-batched run count K
    bz_search_m = max(45, int(math.ceil(15 + 12 * k_runs * 0.45)))
    px_search_m = max(45, int(math.ceil(15 + 12 * k_runs * 0.30)))
    of3_search_m = max(60, int(math.ceil(20 + 12 * k_runs * 0.45)))
    cpu_parse_m = max(30, int(math.ceil(15 + 3 * k_runs)))

    n_eval_mols = eval_top_k * k_runs + len(targets)
    eval_bz_m = max(60, int(math.ceil(20 + len(bz_eval_seeds) * n_eval_mols * 0.55)))
    eval_px_m = max(45, int(math.ceil(15 + n_eval_mols * 0.35)))
    eval_of3_m = max(60, int(math.ceil(20 + n_eval_mols * 0.45)))
    eval_cprep_m = max(45, int(math.ceil(15 + n_eval_mols * 0.8 + len(targets) * 3)))
    eval_ch_m = max(45, int(math.ceil(15 + n_eval_mols * 0.6)))
    eval_fin_m = max(45, int(math.ceil(15 + n_eval_mols * 1.2)))

    # Checkpoint evaluations (default: final N = 12 * n_waves only)
    eval_waves = sorted({int(w) for w in (args.eval_waves or [n_waves - 1])})
    for ew in eval_waves:
        if not (0 <= ew < n_waves):
            raise ValueError(f"--eval-waves entry {ew} out of [0, {n_waves - 1}]")

    cofolds_total = sum(
        12 * n_waves * (1 if o == "1af3" else 2 if o == "2af3" else 3)
        for _t in targets for o in oracles for _s in seeds
    )

    print("=== CLEAN-V5.3 CAMPAIGN PREFLIGHT PASSED ===")
    print(f"  mode        : {'SUBMIT (LIVE BSUB)' if args.submit else 'DRY-RUN (ZERO JOBS QUEUED)'}")
    print(f"  campaign    : {args.campaign_name} -> {cdir}")
    print(f"  code_dir    : {code_dir} (frozen Clean-v5.3)")
    print(f"  targets ({len(targets):2d}) : {', '.join(targets)}")
    print(f"  seeds   ({len(seeds):2d}) : {', '.join(map(str, seeds))}")
    print(f"  oracles ({len(oracles):2d}) : {', '.join(oracles)} -> {', '.join(arms)}")
    print(f"  runs / waves: K={k_runs} runs x {n_waves} waves (N={12 * n_waves} mols/run, {cofolds_total} total search co-folds)")
    print(f"  eval ckpts  : {', '.join(f'W{w:02d}(N{(w+1)*12})' for w in eval_waves)} -> 4-way HF (Top-{eval_top_k}, BZ {len(bz_eval_seeds)}s {bz_eval_seeds}, PX, OF3, Chai-1) + GNINA + BCov3.5A + Summary")
    print(f"  HPC cap     : <= {max_v100_used} concurrent {args.gpu_queue} GPU(s) + 1 brief {args.chai_queue} Chai-1 eval job")
    print(
        f"  walltimes   : search BZ={_fmt_walltime(bz_search_m)} PX={_fmt_walltime(px_search_m)} "
        f"OF3={_fmt_walltime(of3_search_m)} | eval BZ={_fmt_walltime(eval_bz_m)} PX={_fmt_walltime(eval_px_m)} "
        f"OF3={_fmt_walltime(eval_of3_m)} CH={_fmt_walltime(eval_ch_m)} FIN={_fmt_walltime(eval_fin_m)}"
    )

    spec = {
        "campaign_name": args.campaign_name,
        "n_waves": n_waves,
        "eval_top_k": eval_top_k,
        "bz_eval_seeds": bz_eval_seeds,
        "shared_cache": str(root_dir / "shared_cache"),
        "zinc": str(zinc_path),
        "fix_dirs": args.fix_dirs,
        "msa_dir": str(msa_dir),
        "chai_msa_root": str(chai_msa_root),
        "boltz_cache": str(scoring_dir / "cache/boltz"),
        "bz_search_recycles": 1,
        "bz_search_steps": 20,
        "bz_search_seed": 29,
        "px_model": "protenix_base_default_v1.0.0",
        "px_search_cycles": 2,
        "px_search_steps": 15,
        "px_search_seed": 17,
        "of3_search_recycles": 2,
        "of3_search_steps": 20,
        "of3_search_seed": 17,
        "runs": runs,
    }

    if not args.submit and not args.write_dry_run_dir:
        n_search_jobs = 1 + n_waves * (1 + 1 + int(need_px) + int(need_of3))
        n_eval_jobs = len(eval_waves) * 7
        print(f"  planned DAG : {n_search_jobs} search jobs + {n_eval_jobs} eval/summary jobs = {n_search_jobs + n_eval_jobs} total BSUB jobs")
        print("  [DRY-RUN COMPLETE] Zero files written, zero jobs submitted. Re-run with --submit to launch.")
        return

    cdir.mkdir(parents=True, exist_ok=True)
    (cdir / "campaign_spec.json").write_text(json.dumps(spec, indent=2))
    jdir = cdir / "jobs"
    ldir = cdir / "logs"
    jdir.mkdir(parents=True, exist_ok=True)
    ldir.mkdir(parents=True, exist_ok=True)

    tag = re.sub(r"[^A-Za-z0-9_]", "", args.job_prefix or args.campaign_name)[:20]
    boltz_py = f"{scoring_dir}/envs/boltz/bin/python"
    px_py = f"{scoring_dir}/envs/protenix/bin/python"
    chai_py = f"{extra_dir}/envs/chai1/bin/python"
    wave_py = f"{code_dir}/run_highutil_multioracle_wave.py"
    self_py = f"{code_dir}/launch_clean_v53_campaign.py"

    # W00 CPU Propose + Prep
    f_w00 = _write_bsub(jdir / f"job_{tag}_w00_prep.bsub", [
        "#!/bin/bash",
        f"#BSUB -J {tag}_w00_prep",
        f"#BSUB -q {args.cpu_queue}",
        "#BSUB -n 8",
        '#BSUB -R "span[hosts=1]"',
        '#BSUB -R "rusage[mem=3GB]"',
        f"#BSUB -W {_fmt_walltime(cpu_parse_m)}",
        f"#BSUB -o {ldir}/{tag}_w00_prep_%J.out",
        f"#BSUB -e {ldir}/{tag}_w00_prep_%J.err",
        "set -euo pipefail",
        "date",
        f"export V4_BOLTZ_PY={boltz_py}",
        f"export V4_GNINA={scoring_dir}/dock_binary.sh",
        f"{boltz_py} -u {wave_py} --stage cpu_propose_prep --campaign-dir {cdir} --wave 0 --workers 8",
        "date",
    ])
    prev = _bsub(f_w00, submit=args.submit)
    print(f"  W00_PREP: {prev}")

    eval_handles: list[dict] = []
    consolidate = bool(args.consolidate_waves) or int(args.max_v100) == 1
    for w in range(n_waves):
        wp = f"{w:02d}"
        w_dep = f"done({prev})"
        if w == 0 and args.after_job:
            w_dep = f"done({prev}) && ended({args.after_job})"
        if consolidate:
            gpu_m = bz_search_m + (px_search_m if need_px else 0) + (of3_search_m if need_of3 else 0)
            gpu_lines = [
                "#!/bin/bash",
                f"#BSUB -J {tag}_w{wp}_gpu",
                f"#BSUB -q {args.gpu_queue}",
                '#BSUB -gpu "num=1:mode=exclusive_process"',
                "#BSUB -n 4",
                '#BSUB -R "span[hosts=1]"',
                '#BSUB -R "rusage[mem=6GB]"',
                f"#BSUB -W {_fmt_walltime(gpu_m)}",
                f'#BSUB -w "{w_dep}"',
                f"#BSUB -o {ldir}/{tag}_w{wp}_gpu_%J.out",
                f"#BSUB -e {ldir}/{tag}_w{wp}_gpu_%J.err",
                "set -euo pipefail",
                "date",
                f"export V4_BOLTZ_PY={boltz_py}",
                "export V4_NO_KERNELS=1",
                f"export V4_PX_PY={px_py}",
                f"export PROTENIX_ROOT_DIR={scoring_dir}/cache/protenix",
                f"export V4_EXTRA_ROOT={extra_dir}",
                f'echo "=== W{wp} [1] BOLTZ2 ===" && date',
                f"{boltz_py} -u {wave_py} --stage gpu_boltz2 --campaign-dir {cdir} --wave {w} --dl-workers 4",
            ]
            if need_px:
                gpu_lines.extend([
                    f'echo "=== W{wp} [2] PROTENIX ===" && date',
                    f"{boltz_py} -u {wave_py} --stage gpu_protenix --campaign-dir {cdir} --wave {w} --dl-workers 4",
                ])
            if need_of3:
                gpu_lines.extend([
                    f'echo "=== W{wp} [3] OPENFOLD3 ===" && date',
                    f"{boltz_py} -u {wave_py} --stage gpu_openfold3 --campaign-dir {cdir} --wave {w} --dl-workers 4",
                ])
            gpu_lines.append("date")
            f_gpu = _write_bsub(jdir / f"job_{tag}_w{wp}_gpu.bsub", gpu_lines)
            j_gpu = _bsub(f_gpu, submit=args.submit)
            parse_deps = [f"done({j_gpu})"]
            j_bz, j_px, j_of3 = j_gpu, "bundled" if need_px else "-", "bundled" if need_of3 else "-"
        else:
            # Slot A (V100 #1): Boltz-2
            f_bz = _write_bsub(jdir / f"job_{tag}_w{wp}_bz.bsub", [
                "#!/bin/bash",
                f"#BSUB -J {tag}_w{wp}_bz",
                f"#BSUB -q {args.gpu_queue}",
                '#BSUB -gpu "num=1:mode=exclusive_process"',
                "#BSUB -n 4",
                '#BSUB -R "span[hosts=1]"',
                '#BSUB -R "rusage[mem=5GB]"',
                f"#BSUB -W {_fmt_walltime(bz_search_m)}",
                f'#BSUB -w "{w_dep}"',
                f"#BSUB -o {ldir}/{tag}_w{wp}_bz_%J.out",
                f"#BSUB -e {ldir}/{tag}_w{wp}_bz_%J.err",
                "set -euo pipefail",
                "date",
                f"export V4_BOLTZ_PY={boltz_py}",
                "export V4_NO_KERNELS=1",
                f"{boltz_py} -u {wave_py} --stage gpu_boltz2 --campaign-dir {cdir} --wave {w} --dl-workers 4",
                "date",
            ])
            j_bz = _bsub(f_bz, submit=args.submit)
            parse_deps = [f"done({j_bz})"]
            j_px, j_of3 = "-", "-"

            # Slot B (V100 #2, or serialized after BZ if --max-v100 1): Protenix -> OpenFold3
            slot_b_dep = prev if max_v100_used >= 2 else j_bz
            if need_px:
                f_px = _write_bsub(jdir / f"job_{tag}_w{wp}_px.bsub", [
                    "#!/bin/bash",
                    f"#BSUB -J {tag}_w{wp}_px",
                    f"#BSUB -q {args.gpu_queue}",
                    '#BSUB -gpu "num=1:mode=exclusive_process"',
                    "#BSUB -n 4",
                    '#BSUB -R "span[hosts=1]"',
                    '#BSUB -R "rusage[mem=5GB]"',
                    f"#BSUB -W {_fmt_walltime(px_search_m)}",
                    f'#BSUB -w "done({slot_b_dep})"',
                    f"#BSUB -o {ldir}/{tag}_w{wp}_px_%J.out",
                    f"#BSUB -e {ldir}/{tag}_w{wp}_px_%J.err",
                    "set -euo pipefail",
                    "date",
                    f"export V4_PX_PY={px_py}",
                    f"export PROTENIX_ROOT_DIR={scoring_dir}/cache/protenix",
                    f"{boltz_py} -u {wave_py} --stage gpu_protenix --campaign-dir {cdir} --wave {w} --dl-workers 4",
                    "date",
                ])
                j_px = _bsub(f_px, submit=args.submit)
                slot_b_dep = j_px
            if need_of3:
                f_of3 = _write_bsub(jdir / f"job_{tag}_w{wp}_of3.bsub", [
                    "#!/bin/bash",
                    f"#BSUB -J {tag}_w{wp}_of3",
                    f"#BSUB -q {args.gpu_queue}",
                    '#BSUB -gpu "num=1:mode=exclusive_process"',
                    "#BSUB -n 4",
                    '#BSUB -R "span[hosts=1]"',
                    '#BSUB -R "rusage[mem=6GB]"',
                    f"#BSUB -W {_fmt_walltime(of3_search_m)}",
                    f'#BSUB -w "done({slot_b_dep})"',
                    f"#BSUB -o {ldir}/{tag}_w{wp}_of3_%J.out",
                    f"#BSUB -e {ldir}/{tag}_w{wp}_of3_%J.err",
                    "set -euo pipefail",
                    "date",
                    f"export V4_EXTRA_ROOT={extra_dir}",
                    f"{boltz_py} -u {wave_py} --stage gpu_openfold3 --campaign-dir {cdir} --wave {w} --dl-workers 4",
                    "date",
                ])
                j_of3 = _bsub(f_of3, submit=args.submit)
                slot_b_dep = j_of3
            if need_px or need_of3:
                parse_deps.append(f"done({slot_b_dep})")

        prep_next = "--prep-next-wave" if w + 1 < n_waves else ""
        f_parse = _write_bsub(jdir / f"job_{tag}_w{wp}_parse.bsub", [
            "#!/bin/bash",
            f"#BSUB -J {tag}_w{wp}_parse",
            f"#BSUB -q {args.cpu_queue}",
            "#BSUB -n 8",
            '#BSUB -R "span[hosts=1]"',
            '#BSUB -R "rusage[mem=3GB]"',
            f"#BSUB -W {_fmt_walltime(cpu_parse_m)}",
            f'#BSUB -w "{" && ".join(parse_deps)}"',
            f"#BSUB -o {ldir}/{tag}_w{wp}_parse_%J.out",
            f"#BSUB -e {ldir}/{tag}_w{wp}_parse_%J.err",
            "set -euo pipefail",
            "date",
            f"export V4_BOLTZ_PY={boltz_py}",
            f"export V4_GNINA={scoring_dir}/dock_binary.sh",
            f"{boltz_py} -u {wave_py} --stage cpu_parse_update --campaign-dir {cdir} --wave {w} --workers 8 {prep_next}".strip(),
            "date",
        ])
        prev = _bsub(f_parse, submit=args.submit)
        print(f"  W{wp}: BZ={j_bz} | PX={j_px} | OF3={j_of3} -> PARSE={prev}")

        if w in eval_waves:
            eval_handles.append({"wave": w, "ck_tag": f"N{(w + 1) * 12}", "after": prev})

    # Chain 4-way HF evaluation + automatic summary export after the search finishes
    # (so intermediate eval checkpoints never compete with search V100 slots!)
    eval_gate = prev
    last_fin = prev
    for eh in eval_handles:
        ew, ck = eh["wave"], eh["ck_tag"]
        ep_tag = f"{tag}_e{ck}"
        f_ep = _write_bsub(jdir / f"job_{ep_tag}_prep.bsub", [
            "#!/bin/bash",
            f"#BSUB -J {ep_tag}_prep",
            f"#BSUB -q {args.cpu_queue}",
            "#BSUB -n 8",
            '#BSUB -R "span[hosts=1]"',
            '#BSUB -R "rusage[mem=3GB]"',
            f"#BSUB -W {_fmt_walltime(cpu_parse_m)}",
            f'#BSUB -w "done({eval_gate})"',
            f"#BSUB -o {ldir}/{ep_tag}_prep_%J.out",
            f"#BSUB -e {ldir}/{ep_tag}_prep_%J.err",
            "set -euo pipefail",
            "date",
            f"export V4_BOLTZ_PY={boltz_py}",
            f"{boltz_py} -u {wave_py} --stage eval_cpu_prep --campaign-dir {cdir} --checkpoint-tag {ck} --max-wave {ew} --workers 8",
            "date",
        ])
        j_ep = _bsub(f_ep, submit=args.submit)

        f_cp = _write_bsub(jdir / f"job_{ep_tag}_cprep.bsub", [
            "#!/bin/bash",
            f"#BSUB -J {ep_tag}_cprep",
            f"#BSUB -q {args.cpu_queue}",
            "#BSUB -n 8",
            '#BSUB -R "span[hosts=1]"',
            '#BSUB -R "rusage[mem=4GB]"',
            f"#BSUB -W {_fmt_walltime(eval_cprep_m)}",
            f'#BSUB -w "done({j_ep})"',
            f"#BSUB -o {ldir}/{ep_tag}_cprep_%J.out",
            f"#BSUB -e {ldir}/{ep_tag}_cprep_%J.err",
            "set -euo pipefail",
            "date",
            f"export CHAI_DOWNLOADS_DIR={extra_dir}/cache/chai1",
            f"export V4_CHAI_MSA_ROOT={chai_msa_root}",
            f"{chai_py} -u {wave_py} --stage eval_chai_prep --campaign-dir {cdir} --checkpoint-tag {ck} --max-wave {ew} --workers 8",
            "date",
        ])
        j_cp = _bsub(f_cp, submit=args.submit)

        if consolidate:
            egpu_m = eval_bz_m + eval_px_m + eval_of3_m
            f_egpu = _write_bsub(jdir / f"job_{ep_tag}_gpu.bsub", [
                "#!/bin/bash",
                f"#BSUB -J {ep_tag}_gpu",
                f"#BSUB -q {args.gpu_queue}",
                '#BSUB -gpu "num=1:mode=exclusive_process"',
                "#BSUB -n 4",
                '#BSUB -R "span[hosts=1]"',
                '#BSUB -R "rusage[mem=6GB]"',
                f"#BSUB -W {_fmt_walltime(egpu_m)}",
                f'#BSUB -w "done({j_ep})"',
                f"#BSUB -o {ldir}/{ep_tag}_gpu_%J.out",
                f"#BSUB -e {ldir}/{ep_tag}_gpu_%J.err",
                "set -euo pipefail",
                "date",
                f"export V4_BOLTZ_PY={boltz_py}",
                "export V4_NO_KERNELS=1",
                f"export V4_PX_PY={px_py}",
                f"export PROTENIX_ROOT_DIR={scoring_dir}/cache/protenix",
                f"export V4_EXTRA_ROOT={extra_dir}",
                f'echo "=== EVAL[{ck}] [1/3] BOLTZ2 ===" && date',
                f"{boltz_py} -u {wave_py} --stage eval_gpu_boltz2 --campaign-dir {cdir} --checkpoint-tag {ck} --max-wave {ew} --dl-workers 4",
                f'echo "=== EVAL[{ck}] [2/3] PROTENIX ===" && date',
                f"{boltz_py} -u {wave_py} --stage eval_gpu_protenix --campaign-dir {cdir} --checkpoint-tag {ck} --max-wave {ew} --dl-workers 4",
                f'echo "=== EVAL[{ck}] [3/3] OPENFOLD3 ===" && date',
                f"{boltz_py} -u {wave_py} --stage eval_gpu_openfold3 --campaign-dir {cdir} --checkpoint-tag {ck} --max-wave {ew} --dl-workers 4",
                "date",
            ])
            j_ebz = _bsub(f_egpu, submit=args.submit)
            j_epx, j_eof3 = "bundled", "bundled"
            efin_gpu_dep = f"done({j_ebz})"
        else:
            f_ebz = _write_bsub(jdir / f"job_{ep_tag}_bz.bsub", [
                "#!/bin/bash",
                f"#BSUB -J {ep_tag}_bz",
                f"#BSUB -q {args.gpu_queue}",
                '#BSUB -gpu "num=1:mode=exclusive_process"',
                "#BSUB -n 4",
                '#BSUB -R "span[hosts=1]"',
                '#BSUB -R "rusage[mem=5GB]"',
                f"#BSUB -W {_fmt_walltime(eval_bz_m)}",
                f'#BSUB -w "done({j_ep})"',
                f"#BSUB -o {ldir}/{ep_tag}_bz_%J.out",
                f"#BSUB -e {ldir}/{ep_tag}_bz_%J.err",
                "set -euo pipefail",
                "date",
                f"export V4_BOLTZ_PY={boltz_py}",
                "export V4_NO_KERNELS=1",
                f"{boltz_py} -u {wave_py} --stage eval_gpu_boltz2 --campaign-dir {cdir} --checkpoint-tag {ck} --max-wave {ew} --dl-workers 4",
                "date",
            ])
            j_ebz = _bsub(f_ebz, submit=args.submit)

            epx_dep = j_ep if int(args.max_v100) >= 2 else j_ebz
            f_epx = _write_bsub(jdir / f"job_{ep_tag}_px.bsub", [
                "#!/bin/bash",
                f"#BSUB -J {ep_tag}_px",
                f"#BSUB -q {args.gpu_queue}",
                '#BSUB -gpu "num=1:mode=exclusive_process"',
                "#BSUB -n 4",
                '#BSUB -R "span[hosts=1]"',
                '#BSUB -R "rusage[mem=5GB]"',
                f"#BSUB -W {_fmt_walltime(eval_px_m)}",
                f'#BSUB -w "done({epx_dep})"',
                f"#BSUB -o {ldir}/{ep_tag}_px_%J.out",
                f"#BSUB -e {ldir}/{ep_tag}_px_%J.err",
                "set -euo pipefail",
                "date",
                f"export V4_PX_PY={px_py}",
                f"export PROTENIX_ROOT_DIR={scoring_dir}/cache/protenix",
                f"{boltz_py} -u {wave_py} --stage eval_gpu_protenix --campaign-dir {cdir} --checkpoint-tag {ck} --max-wave {ew} --dl-workers 4",
                "date",
            ])
            j_epx = _bsub(f_epx, submit=args.submit)

            f_eof3 = _write_bsub(jdir / f"job_{ep_tag}_of3.bsub", [
                "#!/bin/bash",
                f"#BSUB -J {ep_tag}_of3",
                f"#BSUB -q {args.gpu_queue}",
                '#BSUB -gpu "num=1:mode=exclusive_process"',
                "#BSUB -n 4",
                '#BSUB -R "span[hosts=1]"',
                '#BSUB -R "rusage[mem=6GB]"',
                f"#BSUB -W {_fmt_walltime(eval_of3_m)}",
                f'#BSUB -w "done({j_epx})"',
                f"#BSUB -o {ldir}/{ep_tag}_of3_%J.out",
                f"#BSUB -e {ldir}/{ep_tag}_of3_%J.err",
                "set -euo pipefail",
                "date",
                f"export V4_EXTRA_ROOT={extra_dir}",
                f"{boltz_py} -u {wave_py} --stage eval_gpu_openfold3 --campaign-dir {cdir} --checkpoint-tag {ck} --max-wave {ew} --dl-workers 4",
                "date",
            ])
            j_eof3 = _bsub(f_eof3, submit=args.submit)
            efin_gpu_dep = f"done({j_ebz}) && done({j_eof3})"

        f_ech = _write_bsub(jdir / f"job_{ep_tag}_ch.bsub", [
            "#!/bin/bash",
            f"#BSUB -J {ep_tag}_ch",
            f"#BSUB -q {args.chai_queue}",
            '#BSUB -gpu "num=1:mode=exclusive_process"',
            "#BSUB -n 4",
            '#BSUB -R "span[hosts=1]"',
            '#BSUB -R "rusage[mem=6GB]"',
            f"#BSUB -W {_fmt_walltime(eval_ch_m)}",
            f'#BSUB -w "done({j_cp})"',
            f"#BSUB -o {ldir}/{ep_tag}_ch_%J.out",
            f"#BSUB -e {ldir}/{ep_tag}_ch_%J.err",
            "set -euo pipefail",
            "date",
            f"export CHAI_DOWNLOADS_DIR={extra_dir}/cache/chai1",
            f"export V4_CHAI_MSA_ROOT={chai_msa_root}",
            f"{chai_py} -u {wave_py} --stage eval_gpu_chai1 --campaign-dir {cdir} --checkpoint-tag {ck} --max-wave {ew}",
            "date",
        ])
        j_ech = _bsub(f_ech, submit=args.submit)

        f_efin = _write_bsub(jdir / f"job_{ep_tag}_fin.bsub", [
            "#!/bin/bash",
            f"#BSUB -J {ep_tag}_fin",
            f"#BSUB -q {args.cpu_queue}",
            "#BSUB -n 8",
            '#BSUB -R "span[hosts=1]"',
            '#BSUB -R "rusage[mem=3GB]"',
            f"#BSUB -W {_fmt_walltime(eval_fin_m)}",
            f'#BSUB -w "{efin_gpu_dep} && done({j_ech})"',
            f"#BSUB -o {ldir}/{ep_tag}_fin_%J.out",
            f"#BSUB -e {ldir}/{ep_tag}_fin_%J.err",
            "set -euo pipefail",
            "date",
            f"export V4_BOLTZ_PY={boltz_py}",
            f"export V4_GNINA={scoring_dir}/dock_binary.sh",
            f"{boltz_py} -u {wave_py} --stage eval_cpu_finalize --campaign-dir {cdir} --checkpoint-tag {ck} --max-wave {ew} --workers 8",
            f"{boltz_py} -u {self_py} --summarize --campaign-dir {cdir} --checkpoint-tag {ck}",
            "date",
        ])
        j_efin = _bsub(f_efin, submit=args.submit)
        eval_gate = j_efin
        last_fin = j_efin
        print(f"  EVAL[{ck}]: PREP={j_ep} CPREP={j_cp} BZ={j_ebz} || (PX={j_epx} -> OF3={j_eof3}) CH={j_ech} -> FIN={j_efin}")

    print(f"=== DONE: SEARCH_END={prev} | FINAL_JOB={last_fin} | CAMPAIGN_DIR={cdir} ===")


def main() -> None:
    ap = argparse.ArgumentParser(description="Parameterized HPC launcher & summary exporter for frozen Clean-v5.3.")
    ap.add_argument("--summarize", action="store_true", help="Summarize a completed campaign directory instead of launching.")
    ap.add_argument("--campaign-dir", type=Path, default=None, help="Explicit campaign directory (required for --summarize).")
    ap.add_argument("--checkpoint-tag", type=str, default=None, help="Checkpoint tag for --summarize (default: N{12*n_waves}).")

    ap.add_argument("--campaign-name", type=str, default="", help="Campaign directory name under --root-dir.")
    ap.add_argument("--job-prefix", type=str, default="", help="Short BSUB job-name prefix (<=20 chars).")
    ap.add_argument("--targets", nargs="+", default=[], help="Target names (e.g., 2p15full 3zmefull 4zzn 21er 36en 9o0z 9tht).")
    ap.add_argument("--seeds", nargs="+", type=int, default=[0], help="Integer seeds (e.g., 0 1 2).")
    ap.add_argument("--oracles", nargs="+", choices=["1af3", "2af3", "3af3"], default=["3af3"], help="Oracle counts to run.")
    ap.add_argument("--n-waves", type=int, default=9, help="Total waves (9 -> N=108, 18 -> N=216, 27 -> N=324).")
    ap.add_argument("--eval-waves", nargs="+", type=int, default=None, help="Wave indices (0-based) to run 4-way HF eval on.")
    ap.add_argument("--eval-top-k", type=int, default=3, help="Diverse (T<0.65) Top-K molecules audited in 4-way HF eval (default: 3; use 5 for Stitching parity).")
    ap.add_argument("--bz-eval-seeds", nargs="+", type=int, default=[42, 101], help="Boltz-2 HF eval diffusion seeds (default: 42 101; e.g. 42 43 44 for 3-seed parity).")

    ap.add_argument("--gpu-queue", type=str, default="gpuv100")
    ap.add_argument("--chai-queue", type=str, default="gpul40s")
    ap.add_argument("--cpu-queue", type=str, default="hpc")
    ap.add_argument("--max-v100", type=int, default=2, choices=[1, 2], help="Max concurrent V100 GPUs (default: 2).")
    ap.add_argument("--consolidate-waves", action="store_true", help="Bundle BZ+PX+OF3 into 1 GPU job per wave (auto-on when --max-v100 1).")
    ap.add_argument("--after-job", type=str, default="", help="Optional LSF job ID that W00 GPU job must wait on (ended(ID)).")

    ap.add_argument("--root-dir", type=Path, default=DEFAULT_ROOT)
    ap.add_argument("--scoring-dir", type=Path, default=DEFAULT_SCORING)
    ap.add_argument("--code-dir", type=Path, default=DEFAULT_CODE)
    ap.add_argument("--fix-dirs", type=str, default=DEFAULT_FIX_DIRS)
    ap.add_argument("--msa-dir", type=Path, default=None)
    ap.add_argument("--chai-msa-root", type=Path, default=None)
    ap.add_argument("--zinc", type=Path, default=None)
    ap.add_argument("--allow-missing-chai-msa", action="store_true")

    mode_grp = ap.add_mutually_exclusive_group()
    mode_grp.add_argument("--dry-run", action="store_true", help="Validate inputs and print DAG without submitting (default).")
    mode_grp.add_argument("--submit", action="store_true", help="Write BSUB scripts and submit to LSF via bsub.")
    ap.add_argument("--write-dry-run-dir", action="store_true", help="Also generate & bash -n check BSUB files during --dry-run.")

    args = ap.parse_args()
    if args.summarize:
        if args.campaign_dir is None:
            ap.error("--summarize requires --campaign-dir")
        summarize_campaign(args.campaign_dir, checkpoint_tag=args.checkpoint_tag)
        return
    if not args.campaign_name or not args.targets:
        ap.error("--campaign-name and --targets are required when launching/dry-running.")
    launch_campaign(args)


if __name__ == "__main__":
    main()

"""Batched Strictly Unseen AF3 Cross-Judge Evaluator (`Chai-1` or `OpenFold3`) for Phase 22 Run Directories.

Loads model weights ONCE across all specified Phase 22 run directories, writes each directory's
`eval_chai1_msa.json` (or `eval_of3_msa.json`), and leaves 4-way 3D RMSD + final JSON assembly to
fast CPU `run_phase22_multioracle_search.py --mode finalize_cpu`.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
import oracles_extra_v4 as oex
import run_phase22_multioracle_search as p22
import run_phase4_v43 as p4


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--judge", choices=["chai1", "openfold3"], required=True)
    ap.add_argument("--run-dirs", type=str, required=True, help="Comma-separated Phase 22 run directories")
    ap.add_argument("--shared-cache", type=Path, required=True)
    ap.add_argument("--fix-dirs", type=str, required=True)
    ap.add_argument("--msa-dir", type=Path, required=True)
    ap.add_argument("--work-dir", type=Path, required=True)
    args = ap.parse_args()

    run_dirs = [Path(x.strip()) for x in args.run_dirs.split(",") if x.strip()]
    specs = []
    all_targets = set()
    for rd in run_dirs:
        prog_p = rd / "search_progress_v415.json"
        if not prog_p.exists():
            print(f"[SKIP] Missing {prog_p}", flush=True)
            continue
        prog = json.loads(prog_p.read_text())
        t_list = sorted({k.split(":")[0] for k in prog})
        arms = sorted({k.split(":")[1] for k in prog})
        all_targets.update(t_list)
        specs.append((rd, t_list, arms))

    assets = p4.load_assets(args.fix_dirs, sorted(all_targets))
    per_dir_items: dict[Path, list[dict]] = {}
    uniq_items: dict[tuple[str, str], tuple[str, str, str]] = {}
    for rd, t_list, arms in specs:
        its = p22.build_eval_items(rd, assets, t_list, arms)
        per_dir_items[rd] = its
        for it in its:
            sig = (it["target"], it["smi"])
            if sig not in uniq_items:
                uniq_items[sig] = (f"{it['target']}__{len(uniq_items)}", it["target"], it["smi"])

    batch = list(uniq_items.values())
    print(f"[UNSEEN JUDGE {args.judge.upper()}] {len(batch)} unique complexes across {len(specs)} Phase 22 runs...", flush=True)
    args.work_dir.mkdir(parents=True, exist_ok=True)
    if args.judge == "chai1":
        res_by_ukey = oex.score_chai1_batch(
            batch, assets, args.work_dir / "chai1_batch",
            cache_dir=args.shared_cache / "chai1_msa_cache",
            trunk_recycles=3, diff_timesteps=100, seed=42, compute_strain=True,
        )
        out_name = "eval_chai1_msa.json"
        score_field = "chai_pocket_ipsae"
    else:
        res_by_ukey = oex.score_openfold3_batch(
            batch, assets, args.work_dir / "of3_batch",
            cache_dir=args.shared_cache / "openfold3_msa_cache",
            msa_dir=args.msa_dir, recycles=3, diffusion_steps=50, seed=42, compute_strain=True,
        )
        out_name = "eval_of3_msa.json"
        score_field = "of3_pocket_ipsae"

    sig_to_res = {sig: res_by_ukey[uk] for sig, (uk, _, _) in uniq_items.items()}
    for rd, _, _ in specs:
        out_map = {it["key"]: sig_to_res[(it["target"], it["smi"])] for it in per_dir_items[rd]}
        (rd / out_name).write_text(json.dumps(out_map, indent=2))
        el = [out_map[it["key"]].get(score_field) for it in per_dir_items[rd] if it["arm"] != "crystal"]
        cr = [out_map[it["key"]].get(score_field) for it in per_dir_items[rd] if it["arm"] == "crystal"]
        el_v = [float(x) for x in el if x is not None]
        cr_v = [float(x) for x in cr if x is not None]
        print(
            f"  Wrote {rd.name}/{out_name}: top3_mean={statistics.mean(el_v) if el_v else float('nan'):.3f} "
            f"(crystal={statistics.mean(cr_v) if cr_v else float('nan'):.3f})",
            flush=True,
        )


if __name__ == "__main__":
    main()

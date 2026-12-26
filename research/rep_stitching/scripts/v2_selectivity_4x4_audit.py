#!/usr/bin/env python3
"""Template-Free 4x4 Cross-Target Selectivity Audit (Directly Comparable to Graph Search Phase 18C).

Evaluates the Top-3 elites from each of the 4 unseen 2026 post-cutoff targets (`36en`, `9o0z`, `21er`, `9tht`
-> 12 ligands x 4 targets = 48 target-ligand pairs) under BOTH independent template-free co-folding oracles:
  1. 2-seed blind HF Boltz-2 + MSA (`rec=3, steps=50, seeds=42,101`, zero templates)
  2. Unseen template-free Protenix-Base v1.0.0 + MSA (`N_cycle=4, N_step=50, seed=17`)

Zero selectivity penalty during search -> proves emergent 3D pocket specificity across both co-folders.
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, os.environ.get("APTS_ROOT", "/work3/s224177/stitching_mol_20261219/v2"))

TARGETS = ["36en", "9o0z", "21er", "9tht"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input-json", required=True, help="JSON list of {src_target, rank, arm, smiles, qed, sa}")
    ap.add_argument("--output-json", required=True)
    ap.add_argument("--msa-dir", default=os.environ.get("APTS_MSA_DIR", "/work3/s224177/stitching_mol_20261219/v2/msas"))
    ap.add_argument("--boltz-seeds", nargs="+", type=int, default=[42, 101])
    args = ap.parse_args()

    t0 = time.time()
    ligs = json.loads(Path(args.input_json).read_text())
    here = Path(__file__).resolve().parent
    boltz_py = sys.executable
    px_py = os.environ.get("APTS_PROTENIX_PY", "/work3/s224177/overnight_20261217/scoring/envs/protenix/bin/python")
    px_script = Path(os.environ.get("APTS_PX_AUDIT", str(here / "mypc_protenix_full3d_audit.py")))
    if not px_script.exists():
        px_script = Path("/opt/rep_stitching_20261220/mypc_protenix_full3d_audit.py")

    # Build 48-row cross-target panel (each ligand x all 4 targets)
    panel = []
    for l in ligs:
        for ev_t in TARGETS:
            panel.append({
                "target": ev_t,
                "arm": f"{l['src_target']}_r{l['rank']}_on_{ev_t}",
                "src_target": l["src_target"],
                "rank": int(l["rank"]),
                "src_arm": l.get("arm", ""),
                "smiles": l["smiles"],
                "qed": l.get("qed"),
                "sa": l.get("sa"),
            })

    out_p = Path(args.output_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    work = out_p.parent / f"work_sel4x4_{out_p.stem}"
    work.mkdir(parents=True, exist_ok=True)
    panel_p = work / "sel4x4_panel.json"
    bz_p = work / "sel4x4_boltz2s.json"
    px_p = work / "sel4x4_px3d.json"
    panel_p.write_text(json.dumps(panel, indent=2) + "\n")

    if not bz_p.exists():
        print(f"[SEL 4x4] Running {len(args.boltz_seeds)}-seed blind HF Boltz-2+MSA on {len(panel)} pairs...", flush=True)
        cmd_bz = [
            boltz_py, "-u", str(here / "mypc_3seed_boltz_capstone.py"),
            "--panel-json", str(panel_p), "--output-json", str(bz_p),
            "--msa-dir", str(args.msa_dir), "--seeds", *[str(s) for s in args.boltz_seeds],
            "--resident-workers",
        ]
        subprocess.run(cmd_bz, check=True)

    if not px_p.exists():
        print(f"[SEL 4x4] Running unseen Protenix-Base+MSA on {len(panel)} pairs...", flush=True)
        cmd_px = [
            px_py, "-u", str(px_script),
            "--panel-json", str(panel_p), "--output-json", str(px_p),
            "--n-cycle", "4", "--n-step", "50", "--seed", "17",
        ]
        subprocess.run(cmd_px, check=True)

    bz_rows = {(r["target"].lower(), r["smiles"]): r for r in json.loads(bz_p.read_text())["rows"]}
    px_rows = {(r["target"].lower(), r["smiles"]): r for r in json.loads(px_p.read_text())["rows"]}

    records = []
    for l in ligs:
        src_t, rk, smi = l["src_target"].lower(), int(l["rank"]), l["smiles"]
        per_t = {}
        for ev_t in TARGETS:
            br = bz_rows.get((ev_t, smi), {})
            pr = px_rows.get((ev_t, smi), {})
            per_t[ev_t] = {
                "bz_msa_ipsae": br.get("ipsae_3s_mean"),
                "bz_msa_aff_prob": br.get("aff_prob_3s_mean"),
                "bz_msa_aff_val": br.get("aff_val_3s_mean"),
                "px_msa_ipsae": pr.get("px3d_ipsae"),
                "px_msa_iptm": pr.get("px3d_iptm"),
                "px_msa_pkt_jacc": pr.get("px3d_pkt_jacc"),
            }
        on_bz = per_t[src_t]["bz_msa_ipsae"]
        off_bz = [per_t[t]["bz_msa_ipsae"] for t in TARGETS if t != src_t and per_t[t]["bz_msa_ipsae"] is not None]
        on_ap = per_t[src_t]["bz_msa_aff_prob"]
        off_ap = [per_t[t]["bz_msa_aff_prob"] for t in TARGETS if t != src_t and per_t[t]["bz_msa_aff_prob"] is not None]
        on_px = per_t[src_t]["px_msa_ipsae"]
        off_px = [per_t[t]["px_msa_ipsae"] for t in TARGETS if t != src_t and per_t[t]["px_msa_ipsae"] is not None]
        records.append({
            **l,
            "per_target": per_t,
            "delta_bz_mean_off": round(on_bz - statistics.mean(off_bz), 4) if (on_bz is not None and off_bz) else None,
            "delta_bz_max_off": round(on_bz - max(off_bz), 4) if (on_bz is not None and off_bz) else None,
            "delta_ap_mean_off": round(on_ap - statistics.mean(off_ap), 4) if (on_ap is not None and off_ap) else None,
            "delta_px_mean_off": round(on_px - statistics.mean(off_px), 4) if (on_px is not None and off_px) else None,
            "delta_px_max_off": round(on_px - max(off_px), 4) if (on_px is not None and off_px) else None,
        })

    matrix = {}
    for src_t in TARGETS:
        sub = [r for r in records if r["src_target"].lower() == src_t]
        matrix[src_t] = {
            ev_t: {
                "bz": round(statistics.mean(r["per_target"][ev_t]["bz_msa_ipsae"] for r in sub if r["per_target"][ev_t]["bz_msa_ipsae"] is not None), 4),
                "px": round(statistics.mean(r["per_target"][ev_t]["px_msa_ipsae"] for r in sub if r["per_target"][ev_t]["px_msa_ipsae"] is not None), 4),
            }
            for ev_t in TARGETS
        }
        matrix[src_t]["delta_bz_mean_off"] = round(statistics.mean(r["delta_bz_mean_off"] for r in sub if r["delta_bz_mean_off"] is not None), 4)
        matrix[src_t]["delta_px_mean_off"] = round(statistics.mean(r["delta_px_mean_off"] for r in sub if r["delta_px_mean_off"] is not None), 4)

    n_bz_pos = sum(1 for r in records if (r["delta_bz_mean_off"] or -1) > 0)
    n_px_pos = sum(1 for r in records if (r["delta_px_mean_off"] or -1) > 0)
    summary = {
        "n_ligands": len(records),
        "bz_positive": f"{n_bz_pos}/{len(records)}",
        "px_positive": f"{n_px_pos}/{len(records)}",
        "mean_delta_bz": round(statistics.mean(r["delta_bz_mean_off"] for r in records if r["delta_bz_mean_off"] is not None), 4),
        "mean_delta_ap": round(statistics.mean(r["delta_ap_mean_off"] for r in records if r["delta_ap_mean_off"] is not None), 4),
        "mean_delta_px": round(statistics.mean(r["delta_px_mean_off"] for r in records if r["delta_px_mean_off"] is not None), 4),
    }
    out_p.write_text(json.dumps({"summary": summary, "matrix_4x4": matrix, "records": records, "elapsed_s": round(time.time() - t0, 1)}, indent=2) + "\n")
    print("\n=== 4x4 CROSS-TARGET SELECTIVITY SUMMARY ===", json.dumps(summary, indent=2))
    for src_t in TARGETS:
        row_s = " | ".join(f"{ev}:{matrix[src_t][ev]['bz']:.3f}/{matrix[src_t][ev]['px']:.3f}" for ev in TARGETS)
        print(f"  {src_t:4s} -> {row_s} | dBZ={matrix[src_t]['delta_bz_mean_off']:+.3f} dPX={matrix[src_t]['delta_px_mean_off']:+.3f}")


if __name__ == "__main__":
    main()

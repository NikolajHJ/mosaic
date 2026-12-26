"""Wave 4.1 — Multi-Seed High-Fidelity Boltz-2 (seeds 42, 43, 44; rec=3, steps=50, mw_corr) Capstone Audit.

Runs exact Neutral-Judge-Protocol 3-seed Blind High-Fidelity Boltz-2 across our top champions
on BRD4, 2P15, and 4ZZN (reusing already-computed seed=42 results and folding seeds 43 & 44),
producing exact per-molecule and per-arm mean +/- sd for apples-to-apples comparison against
Graph Search v3.3, hybrid_a2_to_a1, Old Stitching A2, Direct COATI, and PDB crystals.
"""
import argparse
import json
import os
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, os.environ.get("APTS_ROOT", "/opt/rep_stitching_20261220"))
from mypc_heldout_boltz42_audit import (
    BOLTZ_BIN,
    compute_ipsae_from_pae,
    exp_crystal_contacts,
    parse_pdb_contacts,
)
from mypc_gpu_oracle_worker import (
    BOLTZ_CACHE,
    BOLTZ_PY,
    ROOT,
    atomic_write,
    check_boltz2_pdb_geometry_clash,
    get_pocket_json,
)
from v2_extract_wide_anchor_trunks import boltz_use_kernels
from v2_resident_client import ResidentWorkerClient


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--panel-json", required=True)
    ap.add_argument("--seed42-cache-json", default="")
    ap.add_argument("--output-json", required=True)
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    ap.add_argument("--batch-size", type=int, default=6)
    ap.add_argument("--msa-dir", default="", help="Optional directory containing <target>.a3m files; empty = single-sequence mode")
    ap.add_argument("--resident-workers", dest="resident_workers", action="store_true", default=True)
    ap.add_argument("--no-resident-workers", dest="resident_workers", action="store_false")
    args = ap.parse_args()

    t0 = time.time()
    rows = json.loads(Path(args.panel_json).read_text())
    out_p = Path(args.output_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    # Seed cache: (target, smiles, seed) -> dict
    scache = {}
    if args.seed42_cache_json and Path(args.seed42_cache_json).exists():
        for r in json.loads(Path(args.seed42_cache_json).read_text()):
            if r.get("b42_ok"):
                scache[(r["target"].lower(), r["smiles"], 42)] = {
                    "ok": True,
                    "ipsae": r["b42_ipsae"],
                    "iptm": r.get("b42_iptm", 0.0),
                    "aff_prob": r["b42_aff_prob"],
                    "aff_val": r["b42_aff_val"],
                    "geom_pass": bool(r.get("b42_geom_pass", True)),
                    "pkt_jacc_exp": r.get("b42_pkt_jacc_exp_cryst", r.get("b42_pkt_jacc_exp", 0.0)) or 0.0,
                }
        print(f"[Cache] Pre-loaded {len(scache)} seed=42 complexes.", flush=True)

    if out_p.exists():
        try:
            prev = json.loads(out_p.read_text())
            for r in prev.get("rows", []):
                for s_str, sv in r.get("per_seed", {}).items():
                    if sv.get("ok"):
                        scache[(r["target"].lower(), r["smiles"], int(s_str))] = sv
            print(f"[Resume] Cache now has {len(scache)} (target, smiles, seed) records.", flush=True)
        except Exception:
            pass

    targets = sorted({r["target"].lower() for r in rows})
    work_root = ROOT / f"work/capstone3s_{os.getpid()}"
    work_root.mkdir(parents=True, exist_ok=True)
    here = Path(__file__).resolve().parent
    boltz_worker = (
        ResidentWorkerClient("boltz-3s", BOLTZ_PY, here / "v2_boltz_resident_worker.py")
        if args.resident_workers
        else None
    )
    use_kernels_cli = boltz_use_kernels() if not args.resident_workers else False

    try:
        for tgt in targets:
            seq = get_pocket_json(tgt)["protein_sequence"]
            exp_c = exp_crystal_contacts(tgt, cutoff=4.0)
            msa_val = "empty"
            if args.msa_dir:
                cand_msa = Path(args.msa_dir) / f"{tgt}.a3m"
                if cand_msa.exists() and cand_msa.stat().st_size > 100:
                    msa_val = str(cand_msa.resolve())
            print(f"[Target {tgt.upper()}] msa={msa_val} resident={args.resident_workers}", flush=True)
            uniq_smis = sorted({r["smiles"] for r in rows if r["target"].lower() == tgt})
            for seed in args.seeds:
                todo = [s for s in uniq_smis if (tgt, s, seed) not in scache]
                if not todo:
                    continue
                print(f"\n=== [3-Seed Boltz-2 {tgt.upper()} seed={seed} msa={'ON' if msa_val != 'empty' else 'OFF'}] todo={len(todo)}/{len(uniq_smis)} ===", flush=True)
                if boltz_worker is not None:
                    bt0 = time.time()
                    pdb_tmp = work_root / f"{tgt}_s{seed}_pdbs"
                    resp = boltz_worker.call({
                        "cmd": "fold",
                        "seq": seq,
                        "smiles": todo,
                        "seed": int(seed),
                        "rec": 3,
                        "steps": 50,
                        "affinity_steps": 50,
                        "msa_path": None if msa_val == "empty" else msa_val,
                        "save_pdb_dir": str(pdb_tmp),
                        "pdb_prefix": f"s{seed}_",
                    }, timeout=3600.0)
                    print(f"  [{tgt.upper()} s={seed} RESIDENT] {len(todo)} mols in {time.time()-bt0:.1f}s (pre={resp.get('preproc_s')}s st={resp.get('struct_s')}s af={resp.get('aff_s')}s)", flush=True)
                    for smi, row in resp.get("rows", {}).items():
                        if row.get("ok") and row.get("pdb_path") and Path(row["pdb_path"]).exists():
                            pbp = Path(row["pdb_path"])
                            gchk = check_boltz2_pdb_geometry_clash(pbp, smi)
                            c_res, _ = parse_pdb_contacts(pbp)
                            pj = round(len(c_res & exp_c) / max(len(c_res | exp_c), 1), 4)
                            scache[(tgt, smi, seed)] = {
                                "ok": True,
                                "ipsae": float(row["ipsae"]),
                                "iptm": float(row["iptm"]),
                                "aff_prob": float(row["aff_prob"]),
                                "aff_val": float(row["aff_val"]),
                                "geom_pass": bool(gchk.get("geom_clash_pass", False)),
                                "pkt_jacc_exp": pj,
                            }
                        else:
                            scache[(tgt, smi, seed)] = {"ok": False}
                    shutil.rmtree(pdb_tmp, ignore_errors=True)
                    continue
                for b_idx in range(0, len(todo), args.batch_size):
                    chunk = todo[b_idx : b_idx + args.batch_size]
                    bdir = work_root / f"{tgt}_s{seed}_b{b_idx}"
                    yd, od = bdir / "in", bdir / "out"
                    yd.mkdir(parents=True, exist_ok=True)
                    cid2s = {}
                    for j, smi in enumerate(chunk):
                        cid = f"c3s_{tgt}_{seed}_{b_idx+j:03d}"
                        cid2s[cid] = smi
                        y = (
                            "version: 1\nsequences:\n"
                            f"  - protein:\n      id: A\n      sequence: {seq}\n      msa: {msa_val}\n"
                            f"  - ligand:\n      id: B\n      smiles: '{smi}'\n"
                            "properties:\n  - affinity:\n      binder: B\n"
                        )
                        (yd / f"{cid}.yaml").write_text(y)
                    bt0 = time.time()
                    cmd = [
                        str(BOLTZ_BIN), "predict", str(yd),
                        "--out_dir", str(od), "--cache", str(BOLTZ_CACHE),
                        "--accelerator", "gpu", "--model", "boltz2",
                        "--recycling_steps", "3", "--sampling_steps", "50",
                        "--diffusion_samples", "1", "--sampling_steps_affinity", "50",
                        "--diffusion_samples_affinity", "1", "--affinity_mw_correction",
                        "--seed", str(seed), "--output_format", "pdb",
                        "--preprocessing-threads", "8", "--num_workers", "2", "--write_full_pae",
                    ]
                    if not use_kernels_cli:
                        cmd.append("--no_kernels")
                    proc = subprocess.run(cmd, check=False, capture_output=True, text=True, timeout=1800)
                    print(f"  [{tgt.upper()} s={seed} b{b_idx}] {len(chunk)} mols in {time.time()-bt0:.1f}s (rc={proc.returncode})", flush=True)
                    pred_root = od / f"boltz_results_{yd.name}" / "predictions"
                    for cid, smi in cid2s.items():
                        cdir = pred_root / cid
                        cfp, afp, pap, pbp = (
                            cdir / f"confidence_{cid}_model_0.json",
                            cdir / f"affinity_{cid}.json",
                            cdir / f"pae_{cid}_model_0.npz",
                            cdir / f"{cid}_model_0.pdb",
                        )
                        if cfp.exists() and afp.exists() and pap.exists() and pbp.exists():
                            cf = json.loads(cfp.read_text())
                            af = json.loads(afp.read_text())
                            gchk = check_boltz2_pdb_geometry_clash(pbp, smi)
                            c_res, _ = parse_pdb_contacts(pbp)
                            pj = round(len(c_res & exp_c) / max(len(c_res | exp_c), 1), 4)
                            scache[(tgt, smi, seed)] = {
                                "ok": True,
                                "ipsae": compute_ipsae_from_pae(pap, len(seq)),
                                "iptm": round(float(cf.get("iptm", 0.0)), 4),
                                "aff_prob": round(float(af.get("affinity_probability_binary", 0.0)), 4),
                                "aff_val": round(float(af.get("affinity_pred_value", 0.0)), 4),
                                "geom_pass": bool(gchk.get("geom_clash_pass", False)),
                                "pkt_jacc_exp": pj,
                            }
                        else:
                            scache[(tgt, smi, seed)] = {"ok": False}
                    shutil.rmtree(bdir, ignore_errors=True)

            # Checkpoint after every target
            out_rows = []
            for r in rows:
                t = r["target"].lower()
                ps = {str(s): scache[(t, r["smiles"], s)] for s in args.seeds if (t, r["smiles"], s) in scache}
                oks = [v for v in ps.values() if v.get("ok")]
                rc = dict(r)
                rc["per_seed"] = ps
                rc["n_seeds_ok"] = len(oks)
                if oks:
                    rc["ipsae_3s_mean"] = round(statistics.mean(v["ipsae"] for v in oks), 4)
                    rc["ipsae_3s_sd"] = round(statistics.stdev(v["ipsae"] for v in oks), 4) if len(oks) > 1 else 0.0
                    rc["aff_prob_3s_mean"] = round(statistics.mean(v["aff_prob"] for v in oks), 4)
                    rc["aff_val_3s_mean"] = round(statistics.mean(v["aff_val"] for v in oks), 4)
                    rc["pkt_jacc_3s_mean"] = round(statistics.mean(v["pkt_jacc_exp"] for v in oks), 4)
                    rc["geom_pass_3s_pct"] = round(100.0 * statistics.mean(float(v["geom_pass"]) for v in oks), 1)
                out_rows.append(rc)
            atomic_write(out_p, {"seeds": args.seeds, "rows": out_rows, "elapsed_s": round(time.time() - t0, 1)})
    finally:
        if boltz_worker is not None:
            boltz_worker.close()
        shutil.rmtree(work_root, ignore_errors=True)

    # Final summary by (target, arm)
    summary = {}
    for tgt in targets:
        summary[tgt] = {}
        arms = sorted({r["arm"] for r in out_rows if r["target"].lower() == tgt})
        for arm in arms:
            sub = [r for r in out_rows if r["target"].lower() == tgt and r["arm"] == arm and r.get("n_seeds_ok", 0) > 0]
            if not sub:
                continue
            summary[tgt][arm] = {
                "n": len(sub),
                "ipsae_3s": round(statistics.mean(r["ipsae_3s_mean"] for r in sub), 4),
                "ipsae_seed_sd": round(statistics.mean(r["ipsae_3s_sd"] for r in sub), 4),
                "aff_prob_3s": round(statistics.mean(r["aff_prob_3s_mean"] for r in sub), 4),
                "aff_val_3s": round(statistics.mean(r["aff_val_3s_mean"] for r in sub), 4),
                "pkt_jacc_3s": round(statistics.mean(r["pkt_jacc_3s_mean"] for r in sub), 4),
                "geom_pass_3s_pct": round(statistics.mean(r["geom_pass_3s_pct"] for r in sub), 1),
            }
    atomic_write(out_p, {"seeds": args.seeds, "summary": summary, "rows": out_rows, "elapsed_s": round(time.time() - t0, 1)})
    print("\n=== 3-SEED NEUTRAL-JUDGE-PROTOCOL BOLTZ-2 CAPSTONE LEADERBOARD ===", flush=True)
    for tgt in targets:
        print(f"\n--- {tgt.upper()} ---", flush=True)
        for arm, s in sorted(summary[tgt].items(), key=lambda x: -x[1]["ipsae_3s"]):
            print(
                f"  {arm:30s} n={s['n']} | ipSAE={s['ipsae_3s']:.3f}±{s['ipsae_seed_sd']:.3f} | "
                f"AffP={s['aff_prob_3s']:.3f} | AffV={s['aff_val_3s']:+.3f} | PktJ={s['pkt_jacc_3s']:.3f} | 3D={s['geom_pass_3s_pct']:5.1f}%",
                flush=True,
            )
    print(f"SAVED {out_p} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()

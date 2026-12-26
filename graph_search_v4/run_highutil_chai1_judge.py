"""High-Utilization CPU/GPU-Decoupled Batched Chai-1 Judge (Zero CPU Prep/Audit on GPU Nodes).

Splits Chai-1 unseen-judge evaluation into 3 strict stages so DTU HPC GPU nodes perform ONLY
back-to-back CUDA `run_folding_on_context` forward passes with all 6 TorchScript modules loaded ONCE:

  1. `--stage build_manifest` (CPU `-q hpc`, `boltz` env):
     Collects all unique `(target, smi)` pairs across the target Phase 22/23/24 run dirs, skips
     already-cached complexes in `shared_cache/chai1_msa_cache`, and writes `manifest.json`.
  2. `--stage cpu_prep` (CPU `-q hpc`, `chai1` env):
     Memoizes ESM-2 protein embeddings per unique protein sequence, runs
     `make_all_atom_feature_context(..., esm_device=cpu)` (RDKit, Pandera, `.aligned.pqt` MSA, ESM-2),
     and serializes each `AllAtomFeatureContext` to `<work_dir>/precomp_ctx/<cid>.ctx.pt`.
  3. `--stage gpu_fold` (GPU `gpul40s` / `gpua100`, `chai1` env):
     Loads all 6 Chai-1 TorchScript modules ONCE, prefetches `<cid>.ctx.pt` in a background thread,
     and executes `run_folding_on_context` continuously back-to-back with zero RDKit/MSA/audit work.
  4. `--stage cpu_parse` (CPU `-q hpc`, `boltz` env, `--workers 8`):
     Computes token-level PAE `ipSAE`, gemmi normalization, RDKit `PB75` + `MMFF94 ΔE` in parallel,
     populates `shared_cache/chai1_msa_cache`, and writes `eval_chai1_msa.json` into every run dir.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import statistics
import sys
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

os.environ.setdefault("DISABLE_PANDERA_IMPORT_WARNING", "True")

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))


def stage_build_manifest(args: argparse.Namespace) -> None:
    import oracles_extra_v4 as oex
    import run_phase22_multioracle_search as p22
    import run_phase4_v43 as p4

    run_dirs = [Path(x.strip()) for x in args.run_dirs.split(",") if x.strip()]
    cache_dir = args.shared_cache / "chai1_msa_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    msa_root = Path(os.environ.get("V4_CHAI_MSA_ROOT", str(oex.CHAI_MSA_ROOT)))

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
    per_dir_records = []
    todo_by_cid: dict[str, dict] = {}
    n_cached = 0

    for rd, t_list, arms in specs:
        its = p22.build_eval_items(rd, assets, t_list, arms)
        mapped = []
        for it in its:
            t, smi = it["target"], it["smi"]
            msa_d = msa_root / t
            has_msa = bool(msa_d.exists() and any(msa_d.glob("*.aligned.pqt")))
            tag = f"chai1:r{args.recycles}:s{args.steps}:sd{args.seed}:{'msa' if has_msa else 'nomsa'}:{t}:{smi}"
            cid = f"{t}_{'m' if has_msa else 's'}_{hashlib.sha256(tag.encode()).hexdigest()[:14]}"
            mapped.append({**it, "cid": cid})
            rp = cache_dir / cid / "result.json"
            if rp.exists():
                try:
                    d = json.loads(rp.read_text())
                    if d.get("chai_status") == "ok":
                        n_cached += 1
                        continue
                except Exception:
                    pass
            if cid not in todo_by_cid:
                todo_by_cid[cid] = {
                    "cid": cid,
                    "target": t,
                    "sequence": assets[t]["sequence"],
                    "smi": smi,
                    "msa_dir": str(msa_d.resolve()) if has_msa else None,
                    "n_prot": len(assets[t]["sequence"]),
                    "pocket_positions": assets[t]["pocket_positions"],
                }
        per_dir_records.append({"run_dir": str(rd), "items": mapped})

    args.work_dir.mkdir(parents=True, exist_ok=True)
    man = {
        "recycles": int(args.recycles),
        "steps": int(args.steps),
        "seed": int(args.seed),
        "cache_dir": str(cache_dir),
        "out_root": str((args.work_dir / "chai_out").resolve()),
        "ctx_dir": str((args.work_dir / "precomp_ctx").resolve()),
        "tasks": list(todo_by_cid.values()),
        "per_dir": per_dir_records,
    }
    man_p = args.work_dir / "manifest.json"
    man_p.write_text(json.dumps(man, indent=2))
    print(
        f"[BUILD_MANIFEST] {len(specs)} dirs -> {len(todo_by_cid)} uncached complexes "
        f"({n_cached} cache hits) -> {man_p}",
        flush=True,
    )


def stage_cpu_prep(args: argparse.Namespace) -> None:
    import torch
    import chai_lab.chai1 as chai1
    import chai_lab.data.dataset.embeddings.esm as chai_esm

    man = json.loads((args.work_dir / "manifest.json").read_text())
    ctx_dir = Path(man["ctx_dir"])
    ctx_dir.mkdir(parents=True, exist_ok=True)
    fasta_dir = args.work_dir / "fastas"
    fasta_dir.mkdir(parents=True, exist_ok=True)

    # Memoize ESM-2 embeddings per unique protein sequence so ESM-2 runs ONCE per target!
    esm_cache: dict[str, object] = {}
    orig_esm_fn = chai_esm._get_esm_contexts_for_sequences

    def _cached_esm(prot_sequences, device):
        missing = [s for s in prot_sequences if s not in esm_cache]
        if missing:
            t_e = time.monotonic()
            fresh = orig_esm_fn(prot_sequences=set(missing), device=device)
            esm_cache.update(fresh)
            print(f"  [CPU_PREP ESM-2] Computed {len(missing)} protein seq(s) on CPU in {time.monotonic() - t_e:.1f}s", flush=True)
        return {s: esm_cache[s] for s in prot_sequences}

    chai_esm._get_esm_contexts_for_sequences = _cached_esm

    # Also memoize raw parquet MSA reads per (msa_dir, seq) if helpful via OS page cache
    tasks = man["tasks"]
    t_all = time.monotonic()
    n_built = 0
    for idx, t in enumerate(tasks, 1):
        cid = t["cid"]
        ctx_p = ctx_dir / f"{cid}.ctx.pt"
        if ctx_p.exists() and ctx_p.stat().st_size > 1000:
            continue
        t0 = time.monotonic()
        fasta_p = fasta_dir / f"{cid}.fasta"
        fasta_p.write_text(f">protein|name=A\n{t['sequence']}\n>ligand|name=B\n{t['smi']}\n")
        tmp_out = args.work_dir / "prep_tmp" / cid
        tmp_out.mkdir(parents=True, exist_ok=True)
        msa_d = Path(t["msa_dir"]) if t.get("msa_dir") else None
        ctx = chai1.make_all_atom_feature_context(
            fasta_file=fasta_p,
            output_dir=tmp_out,
            use_esm_embeddings=True,
            use_msa_server=False,
            msa_directory=msa_d,
            use_templates_server=False,
            esm_device=torch.device("cpu"),
        )
        tmp_pt = ctx_p.with_suffix(".tmp")
        torch.save(ctx, tmp_pt)
        tmp_pt.replace(ctx_p)
        n_built += 1
        if idx <= 3 or idx % 5 == 0 or idx == len(tasks):
            print(f"  [CPU_PREP {idx}/{len(tasks)} {cid}] {time.monotonic() - t0:.1f}s ({ctx_p.stat().st_size / 1e6:.1f} MB)", flush=True)
    print(f"[CPU_PREP DONE] Built {n_built}/{len(tasks)} feature contexts in {time.monotonic() - t_all:.1f}s", flush=True)


def stage_gpu_fold(args: argparse.Namespace) -> None:
    import numpy as np
    import torch
    import chai_lab.chai1 as chai1
    from chai_lab.ranking.rank import get_scores

    man = json.loads((args.work_dir / "manifest.json").read_text())
    ctx_dir = Path(man["ctx_dir"])
    out_root = Path(man["out_root"])
    out_root.mkdir(parents=True, exist_ok=True)
    recycles = int(man["recycles"])
    timesteps = int(man["steps"])
    seed = int(man["seed"])

    # Load all 6 TorchScript modules ONCE onto GPU!
    orig_load = chai1.load_exported
    mod_cache: dict[tuple[str, str], object] = {}

    def _cached_load(comp_key: str, device: torch.device):
        k = (comp_key, str(device))
        if k not in mod_cache:
            mod_cache[k] = orig_load(comp_key, device)
        return mod_cache[k]

    chai1.load_exported = _cached_load

    assert torch.cuda.is_available(), "gpu_fold must run on a CUDA GPU!"
    props = torch.cuda.get_device_properties(0)
    vram_gb = props.total_memory / (1024 ** 3)
    device = torch.device("cuda:0")
    low_mem = vram_gb < 30.0
    print(
        f"[GPU_FOLD START] GPU={props.name} sm_{props.major}{props.minor} "
        f"VRAM={vram_gb:.1f}GB low_memory={low_mem} tasks={len(man['tasks'])}",
        flush=True,
    )

    tasks = man["tasks"]
    res_path = args.work_dir / "gpu_results.json"
    results: dict[str, dict] = json.loads(res_path.read_text()) if res_path.exists() else {}

    pending = [t for t in tasks if results.get(t["cid"], {}).get("status") != "ok"]
    t_all = time.monotonic()

    def _load_ctx(cid: str):
        return torch.load(ctx_dir / f"{cid}.ctx.pt", map_location="cpu", weights_only=False)

    with ThreadPoolExecutor(max_workers=1) as prefetcher:
        next_fut = prefetcher.submit(_load_ctx, pending[0]["cid"]) if pending else None
        for idx, t in enumerate(pending, 1):
            cid = t["cid"]
            ctx = next_fut.result() if next_fut is not None else _load_ctx(cid)
            if idx < len(pending):
                next_fut = prefetcher.submit(_load_ctx, pending[idx]["cid"])
            else:
                next_fut = None

            cdir = out_root / cid
            pred_dir = cdir / "pred"
            if pred_dir.exists():
                shutil.rmtree(pred_dir)
            pred_dir.mkdir(parents=True, exist_ok=True)
            t0 = time.monotonic()
            try:
                cand = chai1.run_folding_on_context(
                    ctx,
                    output_dir=pred_dir,
                    num_trunk_recycles=recycles,
                    num_diffn_timesteps=timesteps,
                    num_diffn_samples=1,
                    seed=seed,
                    device=device,
                    low_memory=low_mem,
                )
                sc = get_scores(cand.ranking_data[0])
                pae_np = cand.pae[0].detach().cpu().float().numpy()
                pae_p = cdir / "pae.npy"
                np.save(pae_p, pae_np.astype(np.float16))
                cif_p = Path(cand.cif_paths[0]).resolve()

                iptm_val = float(np.asarray(sc["iptm"]).reshape(-1)[0])
                pcp = np.asarray(sc.get("per_chain_pair_iptm"))
                if pcp.ndim >= 2 and pcp.shape[-2] >= 2 and pcp.shape[-1] >= 2:
                    pcp2 = pcp.reshape(-1, pcp.shape[-2], pcp.shape[-1])[0]
                    ab_iptm = float(0.5 * (pcp2[0, 1] + pcp2[1, 0]))
                else:
                    ab_iptm = iptm_val

                dt = round(time.monotonic() - t0, 1)
                results[cid] = {
                    "status": "ok",
                    "cif_path": str(cif_p),
                    "pae_path": str(pae_p.resolve()),
                    "ptm": round(float(np.asarray(sc["ptm"]).reshape(-1)[0]), 4),
                    "iptm": round(ab_iptm, 4),
                    "global_iptm": round(iptm_val, 4),
                    "aggregate_score": round(float(np.asarray(sc["aggregate_score"]).reshape(-1)[0]), 4),
                    "has_clash": bool(np.asarray(sc["has_inter_chain_clashes"]).reshape(-1)[0]),
                    "elapsed_s": dt,
                }
                print(
                    f"  [GPU_FOLD {idx}/{len(pending)} {cid}] {dt}s "
                    f"ipTM={ab_iptm:.3f} pTM={results[cid]['ptm']:.3f}",
                    flush=True,
                )
            except Exception as e:
                results[cid] = {"status": "failed", "reason": str(e)[:220]}
                print(f"  [GPU_FOLD {idx}/{len(pending)} {cid}] FAILED: {e}", flush=True)
            res_path.write_text(json.dumps(results, indent=2))

    dt_all = time.monotonic() - t_all
    print(
        f"[GPU_FOLD DONE] {len(pending)} complexes in {dt_all:.1f}s "
        f"({dt_all / max(1, len(pending)):.1f}s/complex)",
        flush=True,
    )


def _parse_one_chai(task: tuple) -> tuple[str, dict]:
    import numpy as np
    import chem_v4 as cv4
    import oracles_extra_v4 as oex

    t, wres, cache_dir_s = task
    cid = t["cid"]
    smi = t["smi"]
    n_prot = int(t["n_prot"])
    pkt_pos = t["pocket_positions"]
    cache_dir = Path(cache_dir_s)
    if wres.get("status") != "ok":
        return cid, {"chai_status": "failed", "chai_reason": wres.get("reason", "unknown"), "fold_score": 0.0}
    try:
        cif_p = Path(wres["cif_path"])
        pae_p = Path(wres["pae_path"]) if wres.get("pae_path") else None
        g_ip, p_ip, sp_ip, d0_2a = 0.0, 0.0, 0.0, 0.0
        pae_shape = None
        if pae_p is not None and pae_p.exists():
            pae_arr = np.load(pae_p, allow_pickle=False)
            pae_shape = list(pae_arr.shape)
            g_ip, p_ip, sp_ip, d0_2a = oex.compute_ipsae_from_pae_array(pae_arr, n_prot, pkt_pos)
        cdir = cache_dir / cid
        cdir.mkdir(parents=True, exist_ok=True)
        saved_cif = cdir / "model.cif"
        shutil.copy2(cif_p, saved_cif)
        norm_pdb = oex.normalize_complex_to_ab_pdb(saved_cif, cdir / "normalized.pdb")
        geom = cv4.audit_complex_pdb(norm_pdb, smi, pkt_pos, compute_strain=True)
        d = {
            "chai_status": "ok",
            "chai_iptm": round(float(wres.get("iptm", 0.0)), 4),
            "chai_ptm": round(float(wres.get("ptm", 0.0)), 4),
            "chai_aggregate_score": round(float(wres.get("aggregate_score", 0.0)), 4),
            "chai_has_clash": bool(wres.get("has_clash", False)),
            "chai_ipsae": g_ip,
            "chai_pocket_ipsae": p_ip,
            "chai_soft_pocket_ipsae": sp_ip,
            "chai_ipsae_d0_2A": d0_2a,
            "chai_pae_shape": pae_shape,
            "struct_path": str(saved_cif),
            **geom,
        }
        d["fold_score"] = oex.compute_chai1_fold_score(d)
        (cdir / "result.json").write_text(json.dumps(d, indent=2))
        return cid, d
    except Exception as e:
        return cid, {"chai_status": "failed", "chai_reason": str(e)[:180], "fold_score": 0.0}


def stage_cpu_parse(args: argparse.Namespace) -> None:
    man = json.loads((args.work_dir / "manifest.json").read_text())
    cache_dir = Path(man["cache_dir"])
    gpu_res = json.loads((args.work_dir / "gpu_results.json").read_text()) if (args.work_dir / "gpu_results.json").exists() else {}

    parse_tasks = [(t, gpu_res.get(t["cid"], {}), str(cache_dir)) for t in man["tasks"]]
    parsed: dict[str, dict] = {}
    if parse_tasks:
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            for cid, d in ex.map(_parse_one_chai, parse_tasks):
                parsed[cid] = d
    print(f"[CPU_PARSE] Parsed {len(parsed)} newly folded Chai-1 complexes across {args.workers} CPU workers.", flush=True)

    # Write eval_chai1_msa.json into every run directory
    for entry in man["per_dir"]:
        rd = Path(entry["run_dir"])
        out_map = {}
        el_v, cr_v = [], []
        for it in entry["items"]:
            cid = it["cid"]
            d = parsed.get(cid)
            if d is None:
                rp = cache_dir / cid / "result.json"
                if rp.exists():
                    d = json.loads(rp.read_text())
            if d is None:
                d = {"chai_status": "missing"}
            out_map[it["key"]] = d
            v = d.get("chai_pocket_ipsae")
            if v is not None:
                (cr_v if it["arm"] == "crystal" else el_v).append(float(v))
        (rd / "eval_chai1_msa.json").write_text(json.dumps(out_map, indent=2))
        print(
            f"  Wrote {rd.name}/eval_chai1_msa.json: top3_mean={statistics.mean(el_v) if el_v else float('nan'):.3f} "
            f"(crystal={statistics.mean(cr_v) if cr_v else float('nan'):.3f})",
            flush=True,
        )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["build_manifest", "cpu_prep", "gpu_fold", "cpu_parse"], required=True)
    ap.add_argument("--work-dir", type=Path, required=True)
    ap.add_argument("--run-dirs", type=str, default="")
    ap.add_argument("--shared-cache", type=Path, default=None)
    ap.add_argument("--fix-dirs", type=str, default="")
    ap.add_argument("--recycles", type=int, default=3)
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    if args.stage == "build_manifest":
        stage_build_manifest(args)
    elif args.stage == "cpu_prep":
        stage_cpu_prep(args)
    elif args.stage == "gpu_fold":
        stage_gpu_fold(args)
    elif args.stage == "cpu_parse":
        stage_cpu_parse(args)


if __name__ == "__main__":
    main()

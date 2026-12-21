"""Batched held-out Boltz-2 (ipSAE, ipTM, Affinity, optional 3D PDB geometry/clash) evaluator.

Prepares ALL valid .yaml inputs upfront on CPU into a single directory and runs ONE batched
`boltz predict <yaml_dir>/` invocation per seed (loading Python and the ~2 GB Boltz-2
checkpoint ONCE per seed across the entire batch instead of per-molecule subprocess reloads).
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, "/work3/s224177/overnight_20261217/scoring")
sys.path.insert(0, "/work3/s224177/stitching_mol_20261219/scripts")

from rdkit import Chem, RDLogger
from archive_code.ip_score import ligand_ipsae

RDLogger.DisableLog("rdApp.*")

ROOT = Path("/work3/s224177/stitching_mol_20261219")
SCORING = Path("/work3/s224177/overnight_20261217/scoring")
FIX = SCORING / "fixtures"
BOLTZ_PY = SCORING / "envs/boltz/bin/python"
BOLTZ_READOUT = SCORING / "boltz_fixed_readout.py"
BOLTZ_CACHE = SCORING / "cache/boltz"


def _safe_cid(idx: int, label: str) -> str:
    clean = "".join(c if (c.isalnum() or c in "_-") else "_" for c in str(label))[:48]
    return f"b{idx:04d}_{clean}" if clean else f"b{idx:04d}"


def prepare_boltz_yaml_dir(items: list[dict], yaml_dir: Path) -> tuple[dict, dict]:
    """Prepare all Boltz-2 .yaml inputs upfront on CPU for a single batched `boltz predict` call.

    Each item must contain `label`, `smiles`, and `target`. Duplicate `(target, canonical_smiles)`
    pairs are automatically deduplicated so GPU compute is never spent twice on the same complex.
    Returns `(meta_by_cid, bad_by_idx)` plus mapping `key_to_cid`.
    """
    if yaml_dir.exists():
        shutil.rmtree(yaml_dir, ignore_errors=True)
    yaml_dir.mkdir(parents=True, exist_ok=True)

    seq_cache: dict[str, str] = {}
    key_to_cid: dict[tuple[str, str], str] = {}
    meta_by_cid: dict[str, dict] = {}
    bad_by_idx: dict[int, dict] = {}

    for idx, item in enumerate(items):
        tgt = str(item["target"]).lower()
        if tgt not in seq_cache:
            pocket = json.loads((FIX / tgt / "pocket.json").read_text())
            seq_cache[tgt] = pocket["protein_sequence"]
        seq = seq_cache[tgt]

        mol = Chem.MolFromSmiles(str(item.get("smiles", "")))
        if mol is None:
            bad_by_idx[idx] = {"ok": False, "boltz_ok": False, "err": "bad_smiles"}
            continue
        can_smi = Chem.MolToSmiles(mol, canonical=True)
        key = (tgt, can_smi)
        if key in key_to_cid:
            continue

        cid = _safe_cid(len(meta_by_cid), item.get("label", f"{tgt}_{idx}"))
        key_to_cid[key] = cid
        meta_by_cid[cid] = {
            "cid": cid,
            "target": tgt,
            "smiles": can_smi,
            "n_atoms": int(mol.GetNumHeavyAtoms()),
            "seq_len": len(seq),
            "label": str(item.get("label", cid)),
        }
        (yaml_dir / f"{cid}.yaml").write_text(
            json.dumps(
                {
                    "version": 1,
                    "sequences": [
                        {"protein": {"id": "A", "sequence": seq, "msa": "empty"}},
                        {"ligand": {"id": "B", "smiles": can_smi}},
                    ],
                    "properties": [{"affinity": {"binder": "B"}}],
                }
            )
        )

    return {"meta_by_cid": meta_by_cid, "key_to_cid": key_to_cid, "bad_by_idx": bad_by_idx}


def _parse_pred_dir(pred: Path, meta: dict, per_mol_s: float, do_3d: bool = False) -> dict:
    cid = meta["cid"]
    res = {
        "ok": True,
        "boltz_ok": True,
        "smiles": meta["smiles"],
        "target": meta["target"],
        "elapsed_s": round(per_mol_s, 1),
        "boltz_elapsed_s": round(per_mol_s, 1),
    }
    try:
        res["ipsae"] = float(ligand_ipsae(pred, cid, meta["n_atoms"], meta["seq_len"]))
    except Exception as e:
        res["ipsae"] = None
        res["ipsae_err"] = str(e)[:120]
    try:
        res["iptm"] = float(json.loads((pred / f"confidence_{cid}_model_0.json").read_text())["iptm"])
    except Exception:
        res["iptm"] = None
    try:
        aff = json.loads((pred / f"affinity_{cid}.json").read_text())
        res["aff_prob"] = float(aff.get("affinity_probability_binary"))
        res["aff_val"] = float(aff.get("affinity_pred_value"))
    except Exception:
        res["aff_prob"] = None
        res["aff_val"] = None
    if do_3d:
        try:
            from pub_bench_bridges import check_boltz2_pdb_geometry_clash

            pdbs = sorted(pred.glob("*.pdb"))
            if pdbs:
                res.update(check_boltz2_pdb_geometry_clash(pdbs[0], meta["smiles"]))
            else:
                res["geom_checked"] = False
                res["geom_clash_pass"] = None
        except Exception as e:
            res["geom_checked"] = False
            res["geom_err"] = str(e)[:120]
    return res


def score_boltz_batch(
    items: list[dict],
    work_dir: Path,
    seed: int = 17,
    recycling_steps: int = 0,
    sampling_steps: int = 25,
    sampling_steps_affinity: int = 25,
    diffusion_samples: int = 1,
    affinity_mw_correction: bool = False,
    preprocessing_threads: int = 4,
    num_workers: int = 2,
    do_3d: bool = False,
    keep_work: bool = False,
    prepared_yaml_dir: Path | None = None,
) -> list[dict]:
    """Run ONE batched `boltz predict <yaml_dir>/` over all unique valid complexes in `items`.

    Avoids per-molecule subprocess overhead (Python startup + 2 GB Boltz-2 checkpoint reload),
    keeping GPU utilization high throughout the batch.
    """
    work_dir = Path(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    yaml_dir = Path(prepared_yaml_dir) if prepared_yaml_dir is not None else (work_dir / f"yamls_seed{seed}")
    out_dir = work_dir / f"out_seed{seed}"
    if out_dir.exists():
        shutil.rmtree(out_dir, ignore_errors=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    prep = prepare_boltz_yaml_dir(items, yaml_dir) if prepared_yaml_dir is None else None
    if prep is None:
        # Rebuild metadata index against an existing pre-prepared YAML dir
        prep = prepare_boltz_yaml_dir(items, work_dir / f"_meta_tmp_seed{seed}")
        shutil.rmtree(work_dir / f"_meta_tmp_seed{seed}", ignore_errors=True)

    meta_by_cid = prep["meta_by_cid"]
    key_to_cid = prep["key_to_cid"]
    bad_by_idx = prep["bad_by_idx"]

    n_unique = len(meta_by_cid)
    res_by_cid: dict[str, dict] = {}
    if n_unique > 0:
        cmd = [
            str(BOLTZ_PY),
            str(BOLTZ_READOUT),
            "predict",
            str(yaml_dir),
            "--cache", str(BOLTZ_CACHE),
            "--out_dir", str(out_dir),
            "--accelerator", "gpu",
            "--model", "boltz2",
            "--recycling_steps", str(recycling_steps),
            "--sampling_steps", str(sampling_steps),
            "--diffusion_samples", str(diffusion_samples),
            "--sampling_steps_affinity", str(sampling_steps_affinity),
            "--diffusion_samples_affinity", "1",
            "--seed", str(seed),
            "--no_kernels",
            "--output_format", "pdb",
            "--preprocessing-threads", str(preprocessing_threads),
            "--num_workers", str(num_workers),
            "--write_full_pae",
        ]
        if affinity_mw_correction:
            cmd.append("--affinity_mw_correction")

        env = os.environ.copy()
        env["BOLTZ_CASE_SEED"] = str(seed)
        print(
            f"[Boltz2 BATCH seed={seed}] Running single batched boltz predict on {n_unique} unique complexes "
            f"(rec={recycling_steps}, steps={sampling_steps}, mw_corr={affinity_mw_correction})...",
            flush=True,
        )
        t0 = time.time()
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=max(1800, 120 * n_unique))
            elapsed = time.time() - t0
            per_mol = elapsed / max(1, n_unique)
            print(
                f"[Boltz2 BATCH seed={seed}] Finished {n_unique} complexes in {elapsed:.1f}s "
                f"({per_mol:.1f}s/mol, rc={proc.returncode})",
                flush=True,
            )
            err_tail = (proc.stderr[-300:] or proc.stdout[-300:]).strip()
        except subprocess.TimeoutExpired:
            elapsed = time.time() - t0
            per_mol = elapsed / max(1, n_unique)
            err_tail = "batch_timeout"

        pred_roots = list(out_dir.glob("boltz_results_*/predictions"))
        pred_root = pred_roots[0] if pred_roots else None

        for cid, meta in meta_by_cid.items():
            pred = (pred_root / cid) if (pred_root is not None and (pred_root / cid).is_dir()) else None
            if pred is not None and (pred / f"affinity_{cid}.json").exists():
                res_by_cid[cid] = _parse_pred_dir(pred, meta, per_mol, do_3d=do_3d)
            else:
                res_by_cid[cid] = {
                    "ok": False,
                    "boltz_ok": False,
                    "smiles": meta["smiles"],
                    "target": meta["target"],
                    "err": err_tail or "missing_prediction",
                }

    # Map deduplicated batch results back onto every input item in original order
    out_rows = []
    for idx, item in enumerate(items):
        if idx in bad_by_idx:
            out_rows.append({**item, **bad_by_idx[idx]})
            continue
        tgt = str(item["target"]).lower()
        mol = Chem.MolFromSmiles(str(item["smiles"]))
        can_smi = Chem.MolToSmiles(mol, canonical=True)
        cid = key_to_cid[(tgt, can_smi)]
        out_rows.append({**item, **res_by_cid[cid]})

    if not keep_work:
        shutil.rmtree(out_dir, ignore_errors=True)
        if prepared_yaml_dir is None:
            shutil.rmtree(yaml_dir, ignore_errors=True)
    return out_rows


def score_one_boltz(label: str, smiles: str, target: str, work_dir: Path):
    """Backward-compatible wrapper; callers should prefer `score_boltz_batch` to saturate GPU."""
    return score_boltz_batch([{"label": label, "smiles": smiles, "target": target}], work_dir)[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input-json", required=True)
    ap.add_argument("--output-json", required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[17], help="One or more Boltz-2 seeds (1 batched call per seed)")
    ap.add_argument("--recycling-steps", type=int, default=0)
    ap.add_argument("--sampling-steps", type=int, default=25)
    ap.add_argument("--sampling-steps-affinity", type=int, default=25)
    ap.add_argument("--affinity-mw-correction", action="store_true")
    ap.add_argument("--preprocessing-threads", type=int, default=4)
    ap.add_argument("--num-workers", type=int, default=2)
    ap.add_argument("--do-3d", action="store_true")
    ap.add_argument("--prepare-only-dir", default=None, help="Prepare YAML directory on CPU and exit without running Boltz-2")
    ap.add_argument("--prepared-yaml-dir", default=None, help="Reuse a CPU-prepared YAML directory on GPU")
    args = ap.parse_args()

    items = json.loads(Path(args.input_json).read_text())
    out_path = Path(args.output_json)

    if args.prepare_only_dir:
        prep = prepare_boltz_yaml_dir(items, Path(args.prepare_only_dir))
        print(f"Prepared {len(prep['meta_by_cid'])} unique Boltz-2 YAMLs in {args.prepare_only_dir}", flush=True)
        return

    work_dir = ROOT / "data" / "boltz_work" / f"{out_path.stem}_{os.getpid()}"
    work_dir.mkdir(parents=True, exist_ok=True)

    # Prepare YAML directory ONCE on CPU and reuse across all requested seeds
    yaml_dir = Path(args.prepared_yaml_dir) if args.prepared_yaml_dir else (work_dir / "yamls")
    if not args.prepared_yaml_dir:
        prepare_boltz_yaml_dir(items, yaml_dir)

    try:
        if len(args.seeds) == 1:
            results = score_boltz_batch(
                items,
                work_dir,
                seed=args.seeds[0],
                recycling_steps=args.recycling_steps,
                sampling_steps=args.sampling_steps,
                sampling_steps_affinity=args.sampling_steps_affinity,
                affinity_mw_correction=args.affinity_mw_correction,
                preprocessing_threads=args.preprocessing_threads,
                num_workers=args.num_workers,
                do_3d=args.do_3d,
                prepared_yaml_dir=yaml_dir,
            )
        else:
            per_seed = {}
            for s in args.seeds:
                per_seed[s] = score_boltz_batch(
                    items,
                    work_dir,
                    seed=s,
                    recycling_steps=args.recycling_steps,
                    sampling_steps=args.sampling_steps,
                    sampling_steps_affinity=args.sampling_steps_affinity,
                    affinity_mw_correction=args.affinity_mw_correction,
                    preprocessing_threads=args.preprocessing_threads,
                    num_workers=args.num_workers,
                    do_3d=args.do_3d,
                    prepared_yaml_dir=yaml_dir,
                )
            results = []
            for idx, item in enumerate(items):
                seed_rows = [per_seed[s][idx] for s in args.seeds]
                ok_rows = [r for r in seed_rows if r.get("ok")]
                row = dict(item)
                row["seeds"] = list(args.seeds)
                row["n_ok"] = len(ok_rows)
                row["ok"] = len(ok_rows) > 0
                row["per_seed"] = [
                    {k: r.get(k) for k in ("ok", "ipsae", "iptm", "aff_prob", "aff_val", "geom_clash_pass")}
                    for r in seed_rows
                ]
                for metric in ("ipsae", "iptm", "aff_prob", "aff_val"):
                    vals = [r[metric] for r in ok_rows if r.get(metric) is not None]
                    row[metric] = round(sum(vals) / len(vals), 4) if vals else None
                results.append(row)

        out_path.write_text(json.dumps(results, indent=2) + "\n")
        for i, row in enumerate(results, 1):
            print(
                f"[{i}/{len(results)}] {row.get('arm', '?'):28s} | ok={row.get('ok')} "
                f"ipsae={row.get('ipsae')} iptm={row.get('iptm')} "
                f"aff_prob={row.get('aff_prob')} aff_val={row.get('aff_val')}",
                flush=True,
            )
        print(f"Saved batched Boltz-2 results to {out_path}", flush=True)
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)


if __name__ == "__main__":
    main()

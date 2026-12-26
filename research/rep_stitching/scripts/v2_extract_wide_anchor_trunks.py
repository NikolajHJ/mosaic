#!/usr/bin/env python3
"""Zero-GPU-idle sharded extractor for 10,000+ full-dimensional raw Boltz-2 rec=0 pocket trunks.

Modes:
  1. --mode preproc-cpu
       CPU-only (0 GPU hours!): runs Boltz-2 `process_inputs` on chunks of `--chunk-size` molecules
       (default 500) and saves preprocessed structures/manifests under `<preproc-dir>/chunk_XXX/`.
  2. --mode extract-gpu --chunk-start S --chunk-end E
       100% pure single-process GPU (native on DTU HPC exclusive_process GPUs, RunPod, and mypc!):
       loads `boltz2_conf.ckpt` ONCE, loops over preprocessed chunks S..E (or preprocesses on-the-fly
       if `--on-the-fly` is set), extracts FULL RAW pocket tensors (`z_pl [P*256]`, `s_pkt [P*384]`,
       `s_lig [768]` in float16 + `c_mean` in float32), and saves atomic per-chunk `.pt` files.
  3. --mode merge
       Merges all chunk `.pt` files into `<out-dir>/wide_trunks_<target>_<trunk_mode>.pt`.
"""
import argparse
import dataclasses
import json
import os
import shutil
import tempfile
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, Descriptors

Chem.SetDefaultPickleProperties(Chem.PropertyPickleOptions.AllProps)
RDLogger.DisableLog("rdApp.*")

BOLTZ_CACHE = Path(os.environ.get("APTS_BOLTZ_CACHE", "/work3/s224177/overnight_20261217/scoring/cache/boltz"))
FIXTURE_ROOT = Path(os.environ.get("APTS_FIXTURES", "/work3/s224177/stitching_mol_20261219/v2/fixtures"))


def get_fixture_dir(target: str) -> Path:
    for cand in [
        FIXTURE_ROOT / "dbmol7-fixtures" / target,
        FIXTURE_ROOT / target,
        FIXTURE_ROOT / "brd4-benchmark-20261218" / "fixture" if target == "brd4" else Path("/nonexistent"),
    ]:
        if (cand / "pocket.json").exists():
            return cand
    raise FileNotFoundError(f"Could not locate pocket.json for target={target} under {FIXTURE_ROOT}")


def load_target_meta(target: str) -> tuple[str, list[int]]:
    fdir = get_fixture_dir(target)
    pj = json.loads((fdir / "pocket.json").read_text())
    seq = pj.get("protein_sequence") or pj.get("sequence")
    if "residues" in pj and isinstance(pj["residues"], list):
        ppos = [int(r["sequence_position"]) for r in pj["residues"]]
    else:
        ppos = [int(x) for x in (pj.get("pocket_residue_positions") or pj.get("pocket_positions") or pj.get("pocket_residues") or [])]
    assert seq and ppos, f"Missing seq/ppos in {fdir / 'pocket.json'}: keys={list(pj.keys())}"
    return str(seq), sorted(set(ppos))


def preprocess_chunk(
    chunk_id: int,
    smis: list[str],
    seq: str,
    ppos: list[int],
    trunk_mode: str,
    chunk_dir: Path,
    threads: int = 8,
    msa_path: str | None = None,
):
    from boltz.main import check_inputs, process_inputs

    done_flag = chunk_dir / "DONE.json"
    if done_flag.exists():
        return
    if chunk_dir.exists():
        shutil.rmtree(chunk_dir, ignore_errors=True)
    yd = chunk_dir / "y"
    od = chunk_dir / "o"
    yd.mkdir(parents=True, exist_ok=True)
    od.mkdir(parents=True, exist_ok=True)

    msa_val = str(Path(msa_path).resolve()) if msa_path else "empty"
    cstr = ", ".join(f"[A, {p}]" for p in ppos)
    id2s = {}
    for i, s in enumerate(smis):
        rid = f"c{chunk_id:03d}_{i:04d}"
        id2s[rid] = s
        y = (
            "version: 1\nsequences:\n"
            f"  - protein:\n      id: A\n      sequence: {seq}\n      msa: {msa_val}\n"
            f"  - ligand:\n      id: B\n      smiles: '{s}'\n"
        )
        if trunk_mode == "pocket":
            y += (
                "constraints:\n  - pocket:\n      binder: B\n"
                f"      contacts: [{cstr}]\n      max_distance: 6.0\n      force: false\n"
            )
        (yd / f"{rid}.yaml").write_text(y)

    t0 = time.time()
    with patch.object(AllChem, "Descriptors", Descriptors, create=True):
        process_inputs(
            data=check_inputs(yd),
            out_dir=od,
            ccd_path=BOLTZ_CACHE / "ccd.pkl",
            mol_dir=BOLTZ_CACHE / "mols",
            use_msa_server=False,
            msa_server_url="",
            msa_pairing_strategy="greedy",
            boltz2=True,
            preprocessing_threads=threads,
            max_msa_seqs=1024 if msa_path else 1,
        )
    # Remove YAML inputs to save inodes; keep processed/ + id2s map
    shutil.rmtree(yd, ignore_errors=True)
    done_flag.write_text(json.dumps({"chunk_id": chunk_id, "n": len(smis), "id2s": id2s, "sec": round(time.time() - t0, 2)}))


def boltz_use_kernels(force_no_kernels: bool = False) -> bool:
    """Enable Boltz-2 cuEquivariance kernels iff GPU SM >= 8.0 and cuequivariance ops are available.

    Safe to call from CPU-only parent processes (queries nvidia-smi without creating a CUDA context
    when CUDA is not yet initialized, preserving DTU HPC exclusive_process compatibility).
    Also installs a harmless no-op shim for `torch.jit.script` on PyTorch 2.16+ where cuEq 0.14
    still decorates `ensure_dims` with `@torch.jit.script`.
    """
    if force_no_kernels or os.environ.get("APTS_NO_KERNELS", "0") == "1":
        return False
    import importlib.util
    import subprocess as _sp

    if importlib.util.find_spec("cuequivariance_torch") is None:
        return False
    if importlib.util.find_spec("cuequivariance_ops_torch") is None:
        return False
    try:
        if torch.cuda.is_initialized():
            major, _ = torch.cuda.get_device_capability(0)
        else:
            out = _sp.check_output(
                ["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"],
                text=True,
                timeout=5,
            ).strip().splitlines()
            if not out:
                return False
            major = int(out[0].strip().split(".")[0])
        if major < 8:
            return False
        if not hasattr(torch.jit, "script"):
            torch.jit.script = lambda fn, *a, **kw: fn  # type: ignore[attr-defined]
        import cuequivariance_torch  # noqa: F401
        import cuequivariance_ops_torch  # noqa: F401
        os.environ.setdefault("CUEQ_DEFAULT_CONFIG", "1")
        os.environ.setdefault("CUEQ_DISABLE_AOT_TUNING", "1")
        return True
    except Exception:
        return False


def load_boltz2_trunk_model(device: torch.device, use_kernels: bool | None = None):
    from boltz.main import Boltz2DiffusionParams, BoltzSteeringParams, MSAModuleArgs, PairformerArgsV2
    from boltz.model.models.boltz2 import Boltz2

    if use_kernels is None:
        use_kernels = boltz_use_kernels() if device.type == "cuda" else False
    dp, pa = Boltz2DiffusionParams(), PairformerArgsV2()
    dp.step_scale = 1.5
    ma = MSAModuleArgs(subsample_msa=False, num_subsampled_msa=1024, use_paired_feature=True)
    sa = BoltzSteeringParams()
    sa.fk_steering = False
    sa.physical_guidance_update = False
    model = Boltz2.load_from_checkpoint(
        BOLTZ_CACHE / "boltz2_conf.ckpt",
        strict=True,
        predict_args={
            "recycling_steps": 0,
            "sampling_steps": 1,
            "diffusion_samples": 1,
            "max_parallel_samples": 1,
            "write_confidence_summary": False,
            "write_full_pae": False,
            "write_full_pde": False,
        },
        map_location="cpu",
        diffusion_process_args=dataclasses.asdict(dp),
        ema=False,
        use_kernels=use_kernels,
        pairformer_args=dataclasses.asdict(pa),
        msa_args=dataclasses.asdict(ma),
        steering_args=dataclasses.asdict(sa),
    )
    model.skip_run_structure = True
    model.confidence_prediction = False
    model.affinity_prediction = False
    model.eval().to(device)
    for p in model.parameters():
        p.requires_grad_(False)
    return model


@torch.no_grad()
def extract_one_chunk(
    model,
    chunk_dir: Path,
    p_idx: torch.Tensor,
    cb: torch.Tensor,
    device: torch.device,
    rec: int = 0,
    num_workers: int = 2,
) -> dict:
    from boltz.data.module.inferencev2 import Boltz2InferenceDataModule
    from boltz.data.types import Manifest

    meta = json.loads((chunk_dir / "DONE.json").read_text())
    id2s = meta["id2s"]
    pd = chunk_dir / "o" / "processed"
    dm = Boltz2InferenceDataModule(
        manifest=Manifest.load(pd / "manifest.json"),
        target_dir=pd / "structures",
        msa_dir=pd / "msa",
        mol_dir=BOLTZ_CACHE / "mols",
        num_workers=num_workers,
        constraints_dir=pd / "constraints" if (pd / "constraints").exists() else None,
        template_dir=pd / "templates" if (pd / "templates").exists() else None,
        extra_mols_dir=pd / "mols" if (pd / "mols").exists() else None,
    )
    dm.setup("predict")

    amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    z_pl_map, s_pkt_map, s_lig_map, c_map = {}, {}, {}, {}
    for b in dm.predict_dataloader():
        rid = b["record"][0].id if hasattr(b["record"][0], "id") else str(b["record"][0])
        s = id2s[rid]
        bd = {k: v.to(device, non_blocking=True) if torch.is_tensor(v) else v for k, v in b.items()}
        with torch.amp.autocast("cuda", dtype=amp_dtype):
            o = model(bd, recycling_steps=rec)
        s_t, z_t = o["s"][0].float(), o["z"][0].float()
        cp = torch.softmax(o["pdistogram"][0, :, :, 0, :].float(), dim=-1)[..., cb].sum(-1)
        pad = bd["token_pad_mask"][0].bool()
        prot_idx = torch.where((bd["mol_type"][0] == 0) & pad)[0]
        lig_idx = torch.where((bd["mol_type"][0] != 0) & pad)[0]
        pt = prot_idx[p_idx]
        c_mean = float(cp[pt][:, lig_idx].max(0).values.mean().item())
        z_pl = z_t[pt][:, lig_idx]
        z_pl_vec = torch.cat([z_pl.mean(1).reshape(-1), z_pl.max(1).values.reshape(-1)], dim=0).half().cpu()
        s_pkt_vec = s_t[pt].reshape(-1).half().cpu()
        s_lig_t = s_t[lig_idx]
        s_lig_vec = torch.cat([s_lig_t.mean(0), s_lig_t.max(0).values], dim=0).half().cpu()
        z_pl_map[s] = z_pl_vec
        s_pkt_map[s] = s_pkt_vec
        s_lig_map[s] = s_lig_vec
        c_map[s] = c_mean

    # Preserve exact input order within chunk
    ordered_smis = list(id2s.values())
    ok_mask = torch.tensor([s in z_pl_map for s in ordered_smis], dtype=torch.bool)
    first_ok = next((s for s in ordered_smis if s in z_pl_map), None)
    if first_ok is None:
        return {
            "chunk_id": meta["chunk_id"],
            "smiles": ordered_smis,
            "ok_mask": ok_mask,
            "z_pl": torch.zeros((len(ordered_smis), 0), dtype=torch.float16),
            "s_pkt": torch.zeros((len(ordered_smis), 0), dtype=torch.float16),
            "s_lig": torch.zeros((len(ordered_smis), 0), dtype=torch.float16),
            "c_mean": torch.zeros((len(ordered_smis),), dtype=torch.float32),
        }
    d_zpl = z_pl_map[first_ok].numel()
    d_sp = s_pkt_map[first_ok].numel()
    d_sl = s_lig_map[first_ok].numel()
    n = len(ordered_smis)
    Zpl = torch.zeros((n, d_zpl), dtype=torch.float16)
    Sp = torch.zeros((n, d_sp), dtype=torch.float16)
    Sl = torch.zeros((n, d_sl), dtype=torch.float16)
    Cm = torch.zeros((n,), dtype=torch.float32)
    for i, s in enumerate(ordered_smis):
        if s in z_pl_map:
            Zpl[i] = z_pl_map[s]
            Sp[i] = s_pkt_map[s]
            Sl[i] = s_lig_map[s]
            Cm[i] = c_map[s]
    return {
        "chunk_id": meta["chunk_id"],
        "smiles": ordered_smis,
        "ok_mask": ok_mask,
        "z_pl": Zpl,
        "s_pkt": Sp,
        "s_lig": Sl,
        "c_mean": Cm,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["preproc-cpu", "extract-gpu", "merge"])
    ap.add_argument("--target", required=True)
    ap.add_argument("--trunk-mode", default="pocket", choices=["pocket", "blind"])
    ap.add_argument("--smiles-json", required=True, help="anchor_union_smiles.json")
    ap.add_argument("--preproc-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--chunk-size", type=int, default=500)
    ap.add_argument("--chunk-start", type=int, default=0)
    ap.add_argument("--chunk-end", type=int, default=-1, help="exclusive; -1 means all chunks")
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--num-workers", type=int, default=2)
    ap.add_argument("--rec", type=int, default=0)
    ap.add_argument("--on-the-fly", action="store_true", help="Preprocess missing chunks in /tmp before GPU pass")
    ap.add_argument("--cleanup-preproc", action="store_true", help="Delete preproc chunk dir after saving .pt")
    args = ap.parse_args()

    torch.set_num_threads(4)
    seq, ppos = load_target_meta(args.target)
    smeta = json.loads(Path(args.smiles_json).read_text())
    all_smis = smeta["smiles"]
    n_total = len(all_smis)
    n_chunks = (n_total + args.chunk_size - 1) // args.chunk_size
    c_start = max(0, args.chunk_start)
    c_end = n_chunks if args.chunk_end < 0 else min(n_chunks, args.chunk_end)

    preproc_dir = Path(args.preproc_dir)
    out_dir = Path(args.out_dir)
    preproc_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    chunks_out = out_dir / f"chunks_{args.target}_{args.trunk_mode}"
    chunks_out.mkdir(parents=True, exist_ok=True)

    print(
        f"[{args.mode}] target={args.target} ({len(seq)}aa, {len(ppos)} pkt res) mode={args.trunk_mode} "
        f"total={n_total} chunks={c_start}..{c_end-1}/{n_chunks}",
        flush=True,
    )

    if args.mode == "preproc-cpu":
        t0 = time.time()
        for cid in range(c_start, c_end):
            lo, hi = cid * args.chunk_size, min(n_total, (cid + 1) * args.chunk_size)
            cdir = preproc_dir / f"chunk_{cid:03d}"
            preprocess_chunk(cid, all_smis[lo:hi], seq, ppos, args.trunk_mode, cdir, threads=args.threads)
            print(f"  preproc chunk {cid:03d} ({hi-lo} mols) done | elapsed {time.time()-t0:.1f}s", flush=True)
        print(f"PREPROC_CPU_DONE in {time.time()-t0:.1f}s", flush=True)
        return

    if args.mode == "extract-gpu":
        t0 = time.time()
        device = torch.device("cuda")
        model = load_boltz2_trunk_model(device)
        p_idx = torch.tensor([p - 1 for p in ppos], dtype=torch.long, device=device)
        cb = torch.linspace(model.min_dist, model.max_dist, model.num_bins, device=device) < 8.0
        print(f"  Loaded Boltz-2 trunk model on {torch.cuda.get_device_name(0)} in {time.time()-t0:.1f}s", flush=True)

        for cid in range(c_start, c_end):
            out_p = chunks_out / f"chunk_{cid:03d}.pt"
            if out_p.exists():
                print(f"  chunk {cid:03d} already extracted -> skip", flush=True)
                continue
            lo, hi = cid * args.chunk_size, min(n_total, (cid + 1) * args.chunk_size)
            cdir = preproc_dir / f"chunk_{cid:03d}"
            tmp_dir = None
            if not (cdir / "DONE.json").exists():
                if not args.on_the_fly:
                    raise FileNotFoundError(f"Missing preprocessed chunk {cdir}; run --mode preproc-cpu or pass --on-the-fly")
                tmp_dir = Path(tempfile.mkdtemp(prefix=f"otf_c{cid:03d}_", dir="/tmp"))
                cdir = tmp_dir
                preprocess_chunk(cid, all_smis[lo:hi], seq, ppos, args.trunk_mode, cdir, threads=args.threads)
            tc = time.time()
            res = extract_one_chunk(model, cdir, p_idx, cb, device, rec=args.rec, num_workers=args.num_workers)
            tmp_out = out_p.with_suffix(".pt.tmp")
            torch.save(res, tmp_out)
            tmp_out.rename(out_p)
            dt = time.time() - tc
            n_ok = int(res["ok_mask"].sum().item())
            print(
                f"  chunk {cid:03d} DONE: {n_ok}/{hi-lo} ok | {dt:.1f}s ({dt/max(n_ok,1):.3f} s/mol) | "
                f"dims=({res['z_pl'].shape[1]}, {res['s_pkt'].shape[1]}, {res['s_lig'].shape[1]}) | "
                f"c_mean={float(res['c_mean'][res['ok_mask']].mean()):.3f}",
                flush=True,
            )
            if tmp_dir is not None:
                shutil.rmtree(tmp_dir, ignore_errors=True)
            elif args.cleanup_preproc:
                shutil.rmtree(cdir, ignore_errors=True)
        print(f"EXTRACT_GPU_DONE chunks {c_start}..{c_end-1} in {time.time()-t0:.1f}s", flush=True)
        return

    if args.mode == "merge":
        t0 = time.time()
        Zpl_l, Sp_l, Sl_l, Cm_l, ok_l, smi_l = [], [], [], [], [], []
        for cid in range(n_chunks):
            p = chunks_out / f"chunk_{cid:03d}.pt"
            assert p.exists(), f"Missing chunk {p}"
            d = torch.load(p, map_location="cpu", weights_only=False)
            Zpl_l.append(d["z_pl"])
            Sp_l.append(d["s_pkt"])
            Sl_l.append(d["s_lig"])
            Cm_l.append(d["c_mean"])
            ok_l.append(d["ok_mask"])
            smi_l.extend(d["smiles"])
        merged = {
            "target": args.target,
            "trunk_mode": args.trunk_mode,
            "pocket_pos": ppos,
            "smiles": smi_l,
            "ok_mask": torch.cat(ok_l, dim=0),
            "z_pl": torch.cat(Zpl_l, dim=0),
            "s_pkt": torch.cat(Sp_l, dim=0),
            "s_lig": torch.cat(Sl_l, dim=0),
            "c_mean": torch.cat(Cm_l, dim=0),
            "bank_indices": smeta["bank_indices"],
            "rand_10k_union_pos": smeta["rand_10k_union_pos"],
            "val_500_union_pos": smeta["val_500_union_pos"],
            "abscos_1k_union_pos": smeta["abscos_1k_union_pos"],
            "kmeans_256_union_pos": smeta["kmeans_256_union_pos"],
        }
        out_path = out_dir / f"wide_trunks_{args.target}_{args.trunk_mode}.pt"
        torch.save(merged, out_path)
        n_ok = int(merged["ok_mask"].sum().item())
        d_tot = merged["z_pl"].shape[1] + merged["s_pkt"].shape[1] + merged["s_lig"].shape[1]
        print(
            f"MERGED {out_path} ({out_path.stat().st_size / 1e6:.1f} MB) | "
            f"{n_ok}/{len(smi_l)} ok | D_raw={d_tot} "
            f"(z_pl={merged['z_pl'].shape[1]}, s_pkt={merged['s_pkt'].shape[1]}, s_lig={merged['s_lig'].shape[1]}) | "
            f"{time.time()-t0:.1f}s",
            flush=True,
        )


if __name__ == "__main__":
    main()

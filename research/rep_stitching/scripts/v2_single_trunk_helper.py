#!/usr/bin/env python3
"""Tiny single-process GPU Boltz-2 rec=0 raw trunk extractor for active-loop batches.

Runs in its own short-lived OS process and exits cleanly so the parent active-loop process
NEVER holds a CUDA context while spawning `boltz predict` (100% safe on DTU HPC exclusive_process GPUs).
"""
import argparse
import json
import os
import shutil
import tempfile
import time
from pathlib import Path

import torch

# Reuse exact verified functions from v2_extract_wide_anchor_trunks.py
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from v2_extract_wide_anchor_trunks import (
    extract_one_chunk,
    load_boltz2_trunk_model,
    load_target_meta,
    preprocess_chunk,
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", required=True)
    ap.add_argument("--trunk-mode", default="pocket", choices=["pocket", "blind"])
    ap.add_argument("--smiles-in", required=True, help="JSON list of SMILES to extract")
    ap.add_argument("--cache-pt", required=True, help="Persistent dict[smiles -> {z_pl, s_pkt, s_lig, c_mean}]")
    ap.add_argument("--rec", type=int, default=0)
    ap.add_argument("--threads", type=int, default=6)
    args = ap.parse_args()

    torch.set_num_threads(4)
    smis = json.loads(Path(args.smiles_in).read_text())
    cache_p = Path(args.cache_pt)
    cache = torch.load(cache_p, map_location="cpu", weights_only=False) if cache_p.exists() else {}
    todo = [s for s in smis if s not in cache]
    if not todo:
        print(f"[trunk-helper] all {len(smis)} cached -> 0s", flush=True)
        return

    t0 = time.time()
    seq, ppos = load_target_meta(args.target)
    tmp_dir = Path(tempfile.mkdtemp(prefix="v2_trk_hlp_", dir="/tmp"))
    try:
        preprocess_chunk(0, todo, seq, ppos, args.trunk_mode, tmp_dir, threads=args.threads)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = load_boltz2_trunk_model(device)
        p_idx = torch.tensor([p - 1 for p in ppos], dtype=torch.long, device=device)
        cb = torch.linspace(model.min_dist, model.max_dist, model.num_bins, device=device) < 8.0
        res = extract_one_chunk(model, tmp_dir, p_idx, cb, device, rec=args.rec, num_workers=0)
        for i, s in enumerate(res["smiles"]):
            if bool(res["ok_mask"][i].item()):
                cache[s] = {
                    "z_pl": res["z_pl"][i].clone(),
                    "s_pkt": res["s_pkt"][i].clone(),
                    "s_lig": res["s_lig"][i].clone(),
                    "c_mean": float(res["c_mean"][i].item()),
                }
        tmp_save = cache_p.with_suffix(".pt.tmp")
        cache_p.parent.mkdir(parents=True, exist_ok=True)
        torch.save(cache, tmp_save)
        tmp_save.rename(cache_p)
        print(
            f"[trunk-helper] extracted {int(res['ok_mask'].sum())}/{len(todo)} for {args.target} "
            f"({args.trunk_mode}) in {time.time()-t0:.1f}s",
            flush=True,
        )
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    main()

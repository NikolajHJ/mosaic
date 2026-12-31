#!/usr/bin/env python3
"""Extract lightweight final-layer (L63 only, ZERO forward hooks) Pairformer pocket trunks
for the exact post-diffusion anchor SMILES in an anchors_* directory.

Produces a schema-compatible wide_trunks_<target>_pocket_l63_msa_<N>.pt file (~3x smaller than ML3)
ready for unified `1hZUL63` candidate screening in grad_stitch_m2_lab.py.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import torch

APTS_ROOT = Path(os.environ.get("APTS_ROOT", "/work3/s224177/stitching_mol_20261219/v2"))
PILOT_ROOT = Path(os.environ.get("PILOT_ROOT", "/work3/s224177/grad_stitch_pilot_20261227"))
sys.path.insert(0, str(APTS_ROOT / "scripts"))
sys.path.insert(0, str(PILOT_ROOT / "scripts"))

from grad_stitch_m2_lab import M2BoltzEngine
from load_anchors import load_ready_anchors
from v2_extract_wide_anchor_trunks import load_target_meta


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", required=True)
    ap.add_argument("--anchors-dir", required=True)
    ap.add_argument("--out-pt", required=True)
    ap.add_argument("--max-anchors", type=int, default=1500)
    ap.add_argument("--trunk-mode", default="pocket", choices=["pocket", "blind"])
    ap.add_argument("--batch-size", type=int, default=64)
    args = ap.parse_args()

    t0 = time.time()
    out_pt = Path(args.out_pt)
    if out_pt.exists():
        print(f"[L63 TRUNKS] {out_pt} already exists; skipping.", flush=True)
        return

    bank = load_ready_anchors(args.anchors_dir, ok_only=True, include_x_pred=False, max_anchors=args.max_anchors)
    smis_all = list(bank["smiles"])
    bidx_all = [int(x) for x in bank["bank_idx"].tolist()]
    seq, ppos = load_target_meta(args.target)
    msa_path = str(APTS_ROOT / "msas" / f"{args.target}.a3m")
    print(
        f"[L63 TRUNKS] target={args.target} (len={len(seq)}, P={len(ppos)}) mode={args.trunk_mode} "
        f"N={len(smis_all)} bs={args.batch_size}",
        flush=True,
    )

    engine = M2BoltzEngine(seq=seq, ppos=ppos, msa_path=msa_path, trunk_mode=args.trunk_mode)
    for i0 in range(0, len(smis_all), args.batch_size):
        batch = smis_all[i0 : i0 + args.batch_size]
        engine.extract_trunks_batch(batch, layers=[63])
        done = min(i0 + args.batch_size, len(smis_all))
        n_ok = sum(1 for s in smis_all[:done] if s in engine.trunk_cache and 63 in engine.trunk_cache[s]["layers"])
        print(f"  [L63 {args.target}] {done}/{len(smis_all)} (ok={n_ok}) elapsed={time.time()-t0:.1f}s", flush=True)

    keep_smis, keep_bidx, z_pl_list, s_pkt_list, s_lig_list, c_mean_list = [], [], [], [], [], []
    for s, bi in zip(smis_all, bidx_all):
        ent = engine.trunk_cache.get(s)
        if ent is None or 63 not in ent["layers"]:
            continue
        l63 = ent["layers"][63]
        keep_smis.append(s)
        keep_bidx.append(bi)
        z_pl_list.append(l63["z_pl"].float().reshape(-1).half())
        s_pkt_list.append(l63["s_pkt"].float().reshape(-1).half())
        s_lig_list.append(l63["s_lig"].float().reshape(-1).half())
        c_mean_list.append(float(ent["c_mean"]))

    N = len(keep_smis)
    assert N > 0, "0 L63 trunks extracted!"
    z_pl_t = torch.stack(z_pl_list, dim=0)
    s_pkt_t = torch.stack(s_pkt_list, dim=0)
    s_lig_t = torch.stack(s_lig_list, dim=0)
    c_mean_t = torch.tensor(c_mean_list, dtype=torch.float32)

    payload = {
        "target": args.target,
        "trunk_mode": args.trunk_mode,
        "layer_indices": [63],
        "smiles": keep_smis,
        "bank_indices": keep_bidx,
        "val_500_union_pos": [],
        "rand_10k_union_pos": list(range(N)),
        "abscos_1k_union_pos": [],
        "kmeans_256_union_pos": [],
        "ok_mask": torch.ones(N, dtype=torch.bool),
        "z_pl": z_pl_t,
        "s_pkt": s_pkt_t,
        "s_lig": s_lig_t,
        "c_mean": c_mean_t,
        "layers": {
            63: {
                "z_pl": z_pl_t,
                "s_pkt": s_pkt_t,
                "s_lig": s_lig_t,
            }
        },
    }
    out_pt.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, out_pt)
    mb = out_pt.stat().st_size / (1024 * 1024)
    print(
        f"[L63 TRUNKS DONE {time.time()-t0:.1f}s] Saved {out_pt} ({mb:.1f} MB) | "
        f"N={N}/{len(smis_all)} z_pl={tuple(z_pl_t.shape)} s_pkt={tuple(s_pkt_t.shape)} s_lig={tuple(s_lig_t.shape)}",
        flush=True,
    )


if __name__ == "__main__":
    main()

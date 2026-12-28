#!/usr/bin/env python3
"""Live streaming reader for incrementally saved 21ER Boltz-2 post-diffusion anchors.

Safe to call at ANY time while parallel collector jobs are still running:
only reads atomically finalized `chunks/chunk_XXX.pt` files (never touches `.tmp*`).

Usage as a library:
    from load_anchors import load_ready_anchors
    bank = load_ready_anchors("/work3/s224177/grad_stitch_pilot_20261227/anchors_21er_1500")
    # bank["trunk_pos"], bank["bank_idx"], bank["smiles"],
    # bank["z_conf_pl"], bank["z_conf_lp"], bank["s_conf_lig"], bank["g1_pre"], bank["g2_pre"], ...

Usage from CLI (live status dashboard):
    python load_anchors.py /work3/s224177/grad_stitch_pilot_20261227/anchors_21er_1500
"""
from __future__ import annotations

import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import torch


_CHUNK_RE = re.compile(r"^chunk_(\d+)\.pt$")


def list_ready_chunks(anchor_dir: str | Path) -> list[tuple[int, Path]]:
    cdir = Path(anchor_dir) / "chunks"
    if not cdir.exists():
        return []
    found: list[tuple[int, Path]] = []
    for p in cdir.iterdir():
        m = _CHUNK_RE.match(p.name)
        if m and p.is_file():
            found.append((int(m.group(1)), p))
    found.sort(key=lambda kv: kv[0])
    return found


def load_ready_anchors(
    anchor_dir: str | Path,
    ok_only: bool = True,
    include_x_pred: bool = False,
    max_anchors: int | None = None,
) -> dict[str, Any]:
    root = Path(anchor_dir)
    meta_path = root / "meta.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    ready = list_ready_chunks(root)
    claims_dir = root / "claims"
    in_flight = sorted(p.stem for p in claims_dir.glob("chunk_*.lock")) if claims_dir.exists() else []

    if not ready:
        return {
            "meta": meta,
            "n_chunks_done": 0,
            "n_chunks_total": int(meta.get("n_chunks", 0)),
            "n_ready": 0,
            "n_ok": 0,
            "n_total": int(meta.get("n_anchors", 0)),
            "chunk_ids": [],
            "in_flight": in_flight,
        }

    tensor_keys = [
        "anchor_rank",
        "trunk_pos",
        "bank_idx",
        "ok_mask",
        "z_conf_pl",
        "z_conf_lp",
        "z_conf_pl_max",
        "z_conf_lp_max",
        "s_conf_lig",
        "s_conf_lig_max",
        "s_conf_pkt",
        "g1_pre",
        "g2_pre",
        "n_lig_tokens",
    ]
    buckets: dict[str, list[torch.Tensor]] = {k: [] for k in tensor_keys}
    smiles_out: list[str] = []
    scores_out: list[dict[str, Any]] = []
    x_pred_out: list[torch.Tensor | None] = []
    gpu_names: list[str] = []
    amp_dtypes: list[str] = []
    chunk_ids: list[int] = []
    n_seen = 0

    for cid, path in ready:
        ch = torch.load(path, map_location="cpu", weights_only=False)
        chunk_ids.append(cid)
        m = int(ch["ok_mask"].shape[0])
        n_seen += m
        for k in tensor_keys:
            buckets[k].append(ch[k])
        smiles_out.extend(ch["smiles"])
        scores_out.extend(ch["scores"])
        gpu_names.extend([str(ch.get("gpu_name", "unknown"))] * m)
        amp_dtypes.extend([str(ch.get("amp_dtype", "unknown"))] * m)
        if include_x_pred:
            x_pred_out.extend(ch["x_pred"])

    out: dict[str, Any] = {
        "meta": meta,
        "n_chunks_done": len(chunk_ids),
        "n_chunks_total": int(meta.get("n_chunks", 0)),
        "n_ready": n_seen,
        "n_total": int(meta.get("n_anchors", 0)),
        "chunk_ids": chunk_ids,
        "in_flight": in_flight,
    }
    for k in tensor_keys:
        out[k] = torch.cat(buckets[k], dim=0)
    out["smiles"] = smiles_out
    out["scores"] = scores_out
    out["gpu_names"] = gpu_names
    out["amp_dtypes"] = amp_dtypes
    if include_x_pred:
        out["x_pred"] = x_pred_out

    n_ok_all = int(out["ok_mask"].sum().item())
    out["n_ok"] = n_ok_all

    if ok_only:
        idx = torch.where(out["ok_mask"])[0]
        if max_anchors is not None:
            idx = idx[: int(max_anchors)]
        idx_list = idx.tolist()
        for k in tensor_keys:
            out[k] = out[k][idx]
        out["smiles"] = [out["smiles"][i] for i in idx_list]
        out["scores"] = [out["scores"][i] for i in idx_list]
        out["gpu_names"] = [out["gpu_names"][i] for i in idx_list]
        out["amp_dtypes"] = [out["amp_dtypes"][i] for i in idx_list]
        if include_x_pred:
            out["x_pred"] = [out["x_pred"][i] for i in idx_list]
        out["n_ok"] = len(idx_list)
    elif max_anchors is not None:
        lim = int(max_anchors)
        for k in tensor_keys:
            out[k] = out[k][:lim]
        out["smiles"] = out["smiles"][:lim]
        out["scores"] = out["scores"][:lim]
        out["gpu_names"] = out["gpu_names"][:lim]
        out["amp_dtypes"] = out["amp_dtypes"][:lim]
        if include_x_pred:
            out["x_pred"] = out["x_pred"][:lim]
        out["n_ok"] = int(out["ok_mask"].sum().item())

    return out


def print_status(anchor_dir: str | Path) -> None:
    d = load_ready_anchors(anchor_dir, ok_only=True, include_x_pred=False)
    print(
        f"Anchors ready: {d['n_ready']}/{d['n_total']} "
        f"(ok={d['n_ok']}, chunks={d['n_chunks_done']}/{d['n_chunks_total']}, "
        f"in_flight={len(d['in_flight'])})"
    )
    if d["n_ok"] > 0:
        sc = d["scores"]
        ips = [s["pkt_ipsae"] for s in sc]
        aps = [s["aff_prob"] for s in sc]
        avs = [s["aff_val"] for s in sc]
        g3s = [1.0 if s.get("g3") else 0.0 for s in sc]
        gpus = dict(Counter(d["gpu_names"]))
        print(
            f"  Mean pkt_ipSAE={np.mean(ips):.3f} (p90={np.percentile(ips, 90):.3f}) | "
            f"AffP={np.mean(aps):.3f} | AffV={np.mean(avs):.2f} | 3D_pass={100*np.mean(g3s):.1f}%"
        )
        print(f"  Tensor shapes: z_conf_pl={tuple(d['z_conf_pl'].shape)} g1_pre={tuple(d['g1_pre'].shape)} | GPUs={gpus}")
        if d["in_flight"]:
            print(f"  Active claims: {d['in_flight']}")


if __name__ == "__main__":
    target_dir = sys.argv[1] if len(sys.argv) > 1 else "/work3/s224177/grad_stitch_pilot_20261227/anchors_21er_1500"
    print_status(target_dir)

#!/usr/bin/env python3
"""Multi-Layer Boltz-2 rec=0 Pocket Trunk Extractor (Direction 3b — ZERO extra GPU time!).

Hooks intermediate Pairformer blocks (default layers 21, 42, 63 of 64 — 1/3, 2/3, final) during a single
`rec=0` Boltz-2 forward pass, extracting pocket-ligand pair (z_pl), pocket single (s_pkt), and ligand single
(s_lig) tensors at EVERY depth in float16.

Output `.pt` is 100% backwards-compatible with single-layer scripts (top-level keys `z_pl`, `s_pkt`, `s_lig`,
`c_mean` hold the final layer 63) AND includes `"layers": {21: {"z_pl", "s_pkt", "s_lig"}, 42: {...}, 63: {...}}`.

Supports:
  - --mode preproc-cpu : CPU-only Boltz-2 input preprocessing for selected subset (e.g. val_500 + rand_3k = 3,500 mols!)
  - --mode extract-gpu : single-process GPU extraction over chunks (or --on-the-fly)
  - --mode merge       : atomic merge into `wide_trunks_<target>_<trunk_mode>_ml3.pt`
  - --mode single-cache: active-loop helper extracting multi-layer dicts for a batch of SMILES into cache_pt!
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from v2_extract_wide_anchor_trunks import (
    BOLTZ_CACHE,
    load_boltz2_trunk_model,
    load_target_meta,
    preprocess_chunk,
)


def _pool_sz(s_t: torch.Tensor, z_t: torch.Tensor, pt: torch.Tensor, lig_idx: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    z_pl = z_t[pt][:, lig_idx]
    z_pl_vec = torch.cat([z_pl.mean(1).reshape(-1), z_pl.max(1).values.reshape(-1)], dim=0).half().cpu()
    s_pkt_vec = s_t[pt].reshape(-1).half().cpu()
    s_lig_t = s_t[lig_idx]
    s_lig_vec = torch.cat([s_lig_t.mean(0), s_lig_t.max(0).values], dim=0).half().cpu()
    return z_pl_vec, s_pkt_vec, s_lig_vec


@torch.no_grad()
def extract_multilayer_chunk(
    model,
    chunk_dir: Path,
    p_idx: torch.Tensor,
    cb: torch.Tensor,
    device: torch.device,
    layer_indices: list[int],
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

    # Attach lightweight forward hooks to intermediate Pairformer layers!
    pf_mod = model.pairformer_module._orig_mod if getattr(model, "is_pairformer_compiled", False) else model.pairformer_module
    n_blocks = len(pf_mod.layers)
    valid_layers = sorted(set(min(max(0, l), n_blocks - 1) for l in layer_indices))
    final_l = valid_layers[-1]
    captured: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
    hooks = []
    for l_idx in valid_layers:
        if l_idx == n_blocks - 1:
            continue  # final layer is already returned in o["s"], o["z"]!

        def _make_hook(li):
            def _hook(_mod, _inp, out):
                s_out, z_out = out
                captured[li] = (s_out[0].detach().float(), z_out[0].detach().float())
            return _hook

        hooks.append(pf_mod.layers[l_idx].register_forward_hook(_make_hook(l_idx)))

    amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    per_layer_maps = {li: {"z_pl": {}, "s_pkt": {}, "s_lig": {}} for li in valid_layers}
    c_map = {}

    try:
        for b in dm.predict_dataloader():
            rid = b["record"][0].id if hasattr(b["record"][0], "id") else str(b["record"][0])
            s = id2s[rid]
            captured.clear()
            bd = {k: v.to(device, non_blocking=True) if torch.is_tensor(v) else v for k, v in b.items()}
            with torch.amp.autocast("cuda", dtype=amp_dtype):
                o = model(bd, recycling_steps=rec)
            s_fin, z_fin = o["s"][0].float(), o["z"][0].float()
            cp = torch.softmax(o["pdistogram"][0, :, :, 0, :].float(), dim=-1)[..., cb].sum(-1)
            pad = bd["token_pad_mask"][0].bool()
            prot_idx = torch.where((bd["mol_type"][0] == 0) & pad)[0]
            lig_idx = torch.where((bd["mol_type"][0] != 0) & pad)[0]
            pt = prot_idx[p_idx]
            c_map[s] = float(cp[pt][:, lig_idx].max(0).values.mean().item())

            for li in valid_layers:
                if li == n_blocks - 1:
                    s_l, z_l = s_fin, z_fin
                else:
                    s_l, z_l = captured[li]
                zv, spv, slv = _pool_sz(s_l, z_l, pt, lig_idx)
                per_layer_maps[li]["z_pl"][s] = zv
                per_layer_maps[li]["s_pkt"][s] = spv
                per_layer_maps[li]["s_lig"][s] = slv
            captured.clear()
    finally:
        for h in hooks:
            h.remove()

    ordered_smis = list(id2s.values())
    n = len(ordered_smis)
    ok_mask = torch.tensor([s in c_map for s in ordered_smis], dtype=torch.bool)
    first_ok = next((s for s in ordered_smis if s in c_map), None)
    layers_out = {}
    for li in valid_layers:
        if first_ok is None:
            layers_out[li] = {
                "z_pl": torch.zeros((n, 0), dtype=torch.float16),
                "s_pkt": torch.zeros((n, 0), dtype=torch.float16),
                "s_lig": torch.zeros((n, 0), dtype=torch.float16),
            }
            continue
        dz = per_layer_maps[li]["z_pl"][first_ok].numel()
        dp = per_layer_maps[li]["s_pkt"][first_ok].numel()
        dl = per_layer_maps[li]["s_lig"][first_ok].numel()
        Zpl = torch.zeros((n, dz), dtype=torch.float16)
        Sp = torch.zeros((n, dp), dtype=torch.float16)
        Sl = torch.zeros((n, dl), dtype=torch.float16)
        for i, s in enumerate(ordered_smis):
            if s in c_map:
                Zpl[i] = per_layer_maps[li]["z_pl"][s]
                Sp[i] = per_layer_maps[li]["s_pkt"][s]
                Sl[i] = per_layer_maps[li]["s_lig"][s]
        layers_out[li] = {"z_pl": Zpl, "s_pkt": Sp, "s_lig": Sl}

    Cm = torch.zeros((n,), dtype=torch.float32)
    for i, s in enumerate(ordered_smis):
        if s in c_map:
            Cm[i] = c_map[s]

    return {
        "chunk_id": meta["chunk_id"],
        "smiles": ordered_smis,
        "ok_mask": ok_mask,
        "layer_indices": valid_layers,
        "z_pl": layers_out[final_l]["z_pl"],
        "s_pkt": layers_out[final_l]["s_pkt"],
        "s_lig": layers_out[final_l]["s_lig"],
        "c_mean": Cm,
        "layers": layers_out,
    }


def build_subset_smiles(smiles_json: Path, max_rand: int) -> dict:
    """Build exact compact subset containing val_500 + first max_rand random anchors (zero wasted folds!)."""
    smeta = json.loads(Path(smiles_json).read_text())
    all_smis = smeta["smiles"]
    all_bidx = smeta["bank_indices"]
    val_orig = smeta["val_500_union_pos"]
    rand_orig = smeta["rand_10k_union_pos"][:max_rand]
    # Preserve deterministic order: val_500 first, then rand_orig (deduplicated)
    seen = set()
    keep_orig = []
    for p in list(val_orig) + list(rand_orig):
        if p not in seen:
            seen.add(p)
            keep_orig.append(p)
    orig2new = {p: i for i, p in enumerate(keep_orig)}
    return {
        "smiles": [all_smis[p] for p in keep_orig],
        "bank_indices": [all_bidx[p] for p in keep_orig],
        "val_500_union_pos": [orig2new[p] for p in val_orig],
        "rand_10k_union_pos": [orig2new[p] for p in rand_orig],
        "abscos_1k_union_pos": [],
        "kmeans_256_union_pos": [],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["preproc-cpu", "extract-gpu", "merge", "single-cache"])
    ap.add_argument("--target", required=True)
    ap.add_argument("--trunk-mode", default="pocket", choices=["pocket", "blind"])
    ap.add_argument("--layers", nargs="+", type=int, default=[21, 42, 63])
    ap.add_argument("--smiles-json", default=None)
    ap.add_argument("--max-rand", type=int, default=3000, help="Compact subset size: val_500 + max_rand (default 3,500)")
    ap.add_argument("--preproc-dir", default=None)
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--chunk-size", type=int, default=500)
    ap.add_argument("--chunk-start", type=int, default=0)
    ap.add_argument("--chunk-end", type=int, default=-1)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--num-workers", type=int, default=2)
    ap.add_argument("--rec", type=int, default=0)
    ap.add_argument("--on-the-fly", action="store_true")
    ap.add_argument("--cleanup-preproc", action="store_true")
    ap.add_argument("--msa-dir", default="", help="Optional directory containing <target>.a3m files for Boltz-2 MSA conditioning")
    # single-cache mode args (for active loop!)
    ap.add_argument("--smiles-in", default=None)
    ap.add_argument("--cache-pt", default=None)
    args = ap.parse_args()

    torch.set_num_threads(4)
    seq, ppos = load_target_meta(args.target)
    msa_path = None
    if args.msa_dir:
        cand = Path(args.msa_dir) / f"{args.target.lower()}.a3m"
        if cand.exists() and cand.stat().st_size > 100:
            msa_path = str(cand.resolve())
        else:
            raise FileNotFoundError(f"--msa-dir specified but missing {cand}")
    msa_suf = "_msa" if msa_path else ""

    if args.mode == "single-cache":
        smis = json.loads(Path(args.smiles_in).read_text())
        cache_p = Path(args.cache_pt)
        cache = torch.load(cache_p, map_location="cpu", weights_only=False) if cache_p.exists() else {}
        req_layers = [int(li) for li in args.layers]
        todo = [s for s in smis if s not in cache or not all(li in cache[s].get("layers", {}) for li in req_layers)]
        if not todo:
            print(f"[ml-helper] all {len(smis)} cached -> 0s", flush=True)
            return
        t0 = time.time()
        tmp_dir = Path(tempfile.mkdtemp(prefix="v2_ml_hlp_", dir="/tmp"))
        try:
            preprocess_chunk(0, todo, seq, ppos, args.trunk_mode, tmp_dir, threads=args.threads, msa_path=msa_path)
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            model = load_boltz2_trunk_model(device)
            p_idx = torch.tensor([p - 1 for p in ppos], dtype=torch.long, device=device)
            cb = torch.linspace(model.min_dist, model.max_dist, model.num_bins, device=device) < 8.0
            res = extract_multilayer_chunk(model, tmp_dir, p_idx, cb, device, args.layers, rec=args.rec, num_workers=0)
            for i, s in enumerate(res["smiles"]):
                if bool(res["ok_mask"][i].item()):
                    merged_layers = dict(cache.get(s, {}).get("layers", {}))
                    for li in res["layer_indices"]:
                        merged_layers[li] = {
                            "z_pl": res["layers"][li]["z_pl"][i].clone(),
                            "s_pkt": res["layers"][li]["s_pkt"][i].clone(),
                            "s_lig": res["layers"][li]["s_lig"][i].clone(),
                        }
                    all_li = sorted(merged_layers.keys())
                    fin = merged_layers[all_li[-1]]
                    entry = {
                        "z_pl": fin["z_pl"],
                        "s_pkt": fin["s_pkt"],
                        "s_lig": fin["s_lig"],
                        "c_mean": float(res["c_mean"][i].item()),
                        "layer_indices": all_li,
                        "layers": merged_layers,
                    }
                    cache[s] = entry
            cache_p.parent.mkdir(parents=True, exist_ok=True)
            tmp_s = cache_p.with_suffix(".pt.tmp")
            torch.save(cache, tmp_s)
            tmp_s.rename(cache_p)
            print(f"[ml-helper] extracted {int(res['ok_mask'].sum())}/{len(todo)} layers={res['layer_indices']} in {time.time()-t0:.1f}s", flush=True)
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)
        return

    smeta = build_subset_smiles(Path(args.smiles_json), max_rand=args.max_rand)
    all_smis = smeta["smiles"]
    n_total = len(all_smis)
    n_chunks = (n_total + args.chunk_size - 1) // args.chunk_size
    c_start = max(0, args.chunk_start)
    c_end = n_chunks if args.chunk_end < 0 else min(n_chunks, args.chunk_end)

    preproc_dir = Path(args.preproc_dir)
    out_dir = Path(args.out_dir)
    preproc_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    chunks_out = out_dir / f"chunks_{args.target}_{args.trunk_mode}_ml3{msa_suf}"
    chunks_out.mkdir(parents=True, exist_ok=True)

    print(
        f"[ml3:{args.mode}] target={args.target} ({len(seq)}aa, {len(ppos)} pkt) mode={args.trunk_mode} "
        f"msa={'ON' if msa_path else 'OFF'} layers={args.layers} total={n_total} chunks={c_start}..{c_end-1}/{n_chunks}",
        flush=True,
    )

    if args.mode == "preproc-cpu":
        t0 = time.time()
        for cid in range(c_start, c_end):
            lo, hi = cid * args.chunk_size, min(n_total, (cid + 1) * args.chunk_size)
            preprocess_chunk(cid, all_smis[lo:hi], seq, ppos, args.trunk_mode, preproc_dir / f"chunk_{cid:03d}", threads=args.threads, msa_path=msa_path)
            print(f"  preproc chunk {cid:03d} ({hi-lo}) done | elapsed {time.time()-t0:.1f}s", flush=True)
        print(f"PREPROC_CPU_DONE in {time.time()-t0:.1f}s", flush=True)
        return

    if args.mode == "extract-gpu":
        t0 = time.time()
        device = torch.device("cuda")
        model = load_boltz2_trunk_model(device)
        p_idx = torch.tensor([p - 1 for p in ppos], dtype=torch.long, device=device)
        cb = torch.linspace(model.min_dist, model.max_dist, model.num_bins, device=device) < 8.0
        for cid in range(c_start, c_end):
            out_p = chunks_out / f"chunk_{cid:03d}.pt"
            if out_p.exists():
                print(f"  chunk {cid:03d} already done -> skip", flush=True)
                continue
            lo, hi = cid * args.chunk_size, min(n_total, (cid + 1) * args.chunk_size)
            cdir = preproc_dir / f"chunk_{cid:03d}"
            tmp_dir = None
            if not (cdir / "DONE.json").exists():
                if not args.on_the_fly:
                    raise FileNotFoundError(f"Missing {cdir}; run preproc-cpu or --on-the-fly")
                tmp_dir = Path(tempfile.mkdtemp(prefix=f"otf_ml_{cid:03d}_", dir="/tmp"))
                cdir = tmp_dir
                preprocess_chunk(cid, all_smis[lo:hi], seq, ppos, args.trunk_mode, cdir, threads=args.threads, msa_path=msa_path)
            tc = time.time()
            res = extract_multilayer_chunk(model, cdir, p_idx, cb, device, args.layers, rec=args.rec, num_workers=args.num_workers)
            tmp_o = out_p.with_suffix(".pt.tmp")
            torch.save(res, tmp_o)
            tmp_o.rename(out_p)
            dt = time.time() - tc
            n_ok = int(res["ok_mask"].sum().item())
            print(f"  chunk {cid:03d} DONE: {n_ok}/{hi-lo} ok | {dt:.1f}s ({dt/max(n_ok,1):.3f} s/mol) layers={res['layer_indices']}", flush=True)
            if tmp_dir is not None:
                shutil.rmtree(tmp_dir, ignore_errors=True)
            elif args.cleanup_preproc:
                shutil.rmtree(cdir, ignore_errors=True)
        print(f"EXTRACT_ML3_DONE in {time.time()-t0:.1f}s", flush=True)
        return

    if args.mode == "merge":
        t0 = time.time()
        parts = [torch.load(chunks_out / f"chunk_{cid:03d}.pt", map_location="cpu", weights_only=False) for cid in range(n_chunks)]
        l_idxs = parts[0]["layer_indices"]
        layers_merged = {}
        for li in l_idxs:
            layers_merged[li] = {
                "z_pl": torch.cat([p["layers"][li]["z_pl"] for p in parts], dim=0),
                "s_pkt": torch.cat([p["layers"][li]["s_pkt"] for p in parts], dim=0),
                "s_lig": torch.cat([p["layers"][li]["s_lig"] for p in parts], dim=0),
            }
        final_l = l_idxs[-1]
        merged = {
            "target": args.target,
            "trunk_mode": args.trunk_mode,
            "layer_indices": l_idxs,
            "smiles": sum([p["smiles"] for p in parts], []),
            "bank_indices": smeta["bank_indices"],
            "val_500_union_pos": smeta["val_500_union_pos"],
            "rand_10k_union_pos": smeta["rand_10k_union_pos"],
            "abscos_1k_union_pos": [],
            "kmeans_256_union_pos": [],
            "ok_mask": torch.cat([p["ok_mask"] for p in parts], dim=0),
            "z_pl": layers_merged[final_l]["z_pl"],
            "s_pkt": layers_merged[final_l]["s_pkt"],
            "s_lig": layers_merged[final_l]["s_lig"],
            "c_mean": torch.cat([p["c_mean"] for p in parts], dim=0),
            "layers": layers_merged,
        }
        out_p = out_dir / f"wide_trunks_{args.target}_{args.trunk_mode}_ml3{msa_suf}.pt"
        tmp_o = out_p.with_suffix(".pt.tmp")
        torch.save(merged, tmp_o)
        tmp_o.rename(out_p)
        print(f"MERGED {out_p} ({int(merged['ok_mask'].sum())}/{len(merged['smiles'])} ok, layers={l_idxs}) in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()

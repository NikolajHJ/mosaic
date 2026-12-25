#!/usr/bin/env python3
"""Zero-Diffusion Chai-1 (+MSA) Pocket-Ligand Trunk Representation Extractor for Representation Stitching.

Extracts Chai-1's post-trunk single (`token_single_trunk_repr`) and pair (`token_pair_trunk_repr`)
representations with ZERO diffusion sampling (`num_trunk_recycles=1`, fast ~0.5-1.5s/mol):
  - `s_lig`: mean ligand token single representation [C_s]
  - `z_pl` : pocket-residue x ligand mean pair representation [P * C_z]
  - `z_lp` : ligand x pocket-residue mean pair representation [P * C_z]
  - `z_ll` : ligand x ligand mean pair representation [C_z]
  - `z_mean`: mean of `z_pl` across pocket residues [C_z] (for cross-protein zero-shot stitching!)

Saves in the exact `.pt` schema consumed by `v2_iter17_v3_active.py` (`smiles`, `s_lig`, `z_pl`, `z_lp`,
`z_ll`, `z_mean`, `target`, `pocket_positions`), enabling BOTH standalone Chai-1 -> COATI stitching
and 3-model side-by-side fusion (`Boltz-2 + Protenix-Base + Chai-1`).
"""
from __future__ import annotations

import argparse
import functools
import json
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path

os.environ.setdefault("DISABLE_PANDERA_IMPORT_WARNING", "True")
os.environ.setdefault("CHAI_DOWNLOADS_DIR", "/opt/rep_stitching_20261220/caches/chai1")

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, os.environ.get("APTS_ROOT", "/opt/rep_stitching_20261220"))

import torch
from einops import rearrange

import chai_lab.chai1 as chai1_mod
import chai_lab.data.dataset.embeddings.esm as _chai_esm_mod
import chai_lab.data.dataset.msas.load as _chai_msa_mod
from chai_lab.chai1 import (
    AVAILABLE_MODEL_SIZES,
    make_all_atom_feature_context,
)
from chai_lab.data.collate.collate import Collate
from chai_lab.data.collate.utils import AVAILABLE_MODEL_SIZES as _AMS
from chai_lab.data.features.generators.token_bond import TokenBondRestraint
from chai_lab.model.utils import center_random_augmentation
from chai_lab.utils.tensor_utils import move_data_to_device, und_self

from v2_chai1_audit import load_target_info

# Exact in-process memoization of protein-only ESM embeddings and .aligned.pqt MSA parsing
# (gives 100% identical outputs to uncached Chai-1 while cutting trunk extraction from ~15s/mol to <1s/mol)
_ESM_SEQ_CACHE: dict[str, object] = {}
_PQT_MSA_CACHE: dict[str, object] = {}
_ORIG_ESM_FN = _chai_esm_mod._get_esm_contexts_for_sequences
_ORIG_PQT_FN = _chai_msa_mod.parse_aligned_pqt_to_msa_context


def _cached_esm_fn(prot_sequences, device):
    missing = {s for s in prot_sequences if s not in _ESM_SEQ_CACHE}
    if missing:
        _ESM_SEQ_CACHE.update(_ORIG_ESM_FN(prot_sequences=missing, device=device))
    return {s: _ESM_SEQ_CACHE[s] for s in prot_sequences}


def _cached_pqt_fn(path):
    key = str(path)
    if key not in _PQT_MSA_CACHE:
        _PQT_MSA_CACHE[key] = _ORIG_PQT_FN(path)
    return _PQT_MSA_CACHE[key]


_chai_esm_mod._get_esm_contexts_for_sequences = _cached_esm_fn
_chai_msa_mod.parse_aligned_pqt_to_msa_context = _cached_pqt_fn


@functools.lru_cache(maxsize=None)
def _load_comp(comp_key: str, device_str: str):
    return chai1_mod.load_exported(comp_key, torch.device(device_str))


@torch.no_grad()
def extract_one_chai1_trunk(
    target: str,
    smiles: str,
    tinfo: dict,
    msa_dir: Path | None,
    num_recycles: int,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    seq = tinfo["seq"]
    n_prot = len(seq)
    pidx = torch.tensor([p - 1 for p in tinfo["ppos"] if 0 <= p - 1 < n_prot], dtype=torch.long)

    work = Path(tempfile.mkdtemp(prefix=f"chai1_tr_{target}_"))
    try:
        fasta_p = work / "input.fasta"
        fasta_p.write_text(f">protein|name={target}\n{seq}\n>ligand|name=lig\n{smiles}\n")
        feature_context = make_all_atom_feature_context(
            fasta_file=fasta_p,
            output_dir=work / "ctx",
            use_esm_embeddings=True,
            use_msa_server=False,
            msa_directory=msa_dir if (msa_dir is not None and msa_dir.exists()) else None,
            esm_device=device,
        )
        # Collate to smallest supported model_size
        n_tokens = feature_context.structure_context.num_tokens
        model_size = next((s for s in sorted(AVAILABLE_MODEL_SIZES) if s >= n_tokens), max(AVAILABLE_MODEL_SIZES))
        collator = Collate(
            feature_factory=chai1_mod.feature_factory,
            num_key_atoms=128,
            num_query_atoms=32,
        )
        batch = collator([feature_context])
        batch = move_data_to_device(batch, device=device)

        features = {name: feature for name, feature in batch["features"].items()}
        inputs = batch["inputs"]
        block_indices_h = inputs["block_atom_pair_q_idces"]
        block_indices_w = inputs["block_atom_pair_kv_idces"]
        atom_single_mask = inputs["atom_exists_mask"]
        atom_token_indices = inputs["atom_token_index"].long()
        token_single_mask = inputs["token_exists_mask"]
        token_pair_mask = und_self(token_single_mask, "b i, b j -> b i j")
        msa_mask = inputs["msa_mask"]
        template_input_masks = und_self(inputs["template_mask"], "b t n1, b t n2 -> b t n1 n2")
        block_atom_pair_mask = inputs["block_atom_pair_mask"]
        _, _, model_size = msa_mask.shape

        dev_s = str(device)
        feature_embedding = _load_comp("feature_embedding.pt", dev_s)
        bond_loss_input_proj = _load_comp("bond_loss_input_proj.pt", dev_s)
        token_input_embedder = _load_comp("token_embedder.pt", dev_s)
        trunk = _load_comp("trunk.pt", dev_s)

        embedded_features = feature_embedding.forward(
            crop_size=model_size,
            move_to_device=device,
            return_on_cpu=False,
            **features,
        )
        token_single_input_feats = embedded_features["TOKEN"]
        token_pair_input_feats, _ = embedded_features["TOKEN_PAIR"].chunk(2, dim=-1)
        atom_single_input_feats, _ = embedded_features["ATOM"].chunk(2, dim=-1)
        block_atom_pair_input_feats, _ = embedded_features["ATOM_PAIR"].chunk(2, dim=-1)
        template_input_feats = embedded_features["TEMPLATES"]
        msa_input_feats = embedded_features["MSA"]

        bond_ft = TokenBondRestraint().generate(batch=batch).data
        trunk_bond_feat, _ = bond_loss_input_proj.forward(
            return_on_cpu=False,
            move_to_device=device,
            crop_size=model_size,
            input=bond_ft,
        ).chunk(2, dim=-1)
        token_pair_input_feats = token_pair_input_feats + trunk_bond_feat.to(token_pair_input_feats.dtype)

        token_single_initial_repr, _, token_pair_initial_repr = token_input_embedder.forward(
            return_on_cpu=False,
            move_to_device=device,
            token_single_input_feats=token_single_input_feats,
            token_pair_input_feats=token_pair_input_feats,
            atom_single_input_feats=atom_single_input_feats,
            block_atom_pair_feat=block_atom_pair_input_feats,
            block_atom_pair_mask=block_atom_pair_mask,
            block_indices_h=block_indices_h,
            block_indices_w=block_indices_w,
            atom_single_mask=atom_single_mask,
            atom_token_indices=atom_token_indices,
            crop_size=model_size,
        )

        s_tr = token_single_initial_repr
        z_tr = token_pair_initial_repr
        for _ in range(num_recycles):
            s_tr, z_tr = trunk.forward(
                move_to_device=device,
                token_single_trunk_initial_repr=token_single_initial_repr,
                token_pair_trunk_initial_repr=token_pair_initial_repr,
                token_single_trunk_repr=s_tr,
                token_pair_trunk_repr=z_tr,
                msa_input_feats=msa_input_feats,
                msa_mask=msa_mask,
                template_input_feats=template_input_feats,
                template_input_masks=template_input_masks,
                token_single_mask=token_single_mask,
                token_pair_mask=token_pair_mask,
                crop_size=model_size,
            )

        tmask = rearrange(token_single_mask, "1 b -> b").bool()
        s_valid = s_tr[0, tmask].float().cpu()       # [T_real, C_s]
        z_valid = z_tr[0][tmask][:, tmask].float().cpu()  # [T_real, T_real, C_z]
        assert s_valid.shape[0] > n_prot, f"Expected ligand tokens beyond n_prot={n_prot}, got {s_valid.shape[0]}"

        s_lig = s_valid[n_prot:].mean(dim=0)                         # [C_s]
        z_pl_mat = z_valid[pidx][:, n_prot:].mean(dim=1)             # [P, C_z]
        z_lp_mat = z_valid[n_prot:][:, pidx].mean(dim=0)             # [P, C_z]
        z_ll = z_valid[n_prot:, n_prot:].mean(dim=(0, 1))            # [C_z]
        z_mean = z_pl_mat.mean(dim=0)                                # [C_z]
        return {
            "s_lig": s_lig.half(),
            "z_pl": z_pl_mat.reshape(-1).half(),
            "z_lp": z_lp_mat.reshape(-1).half(),
            "z_ll": z_ll.half(),
            "z_mean": z_mean.half(),
        }
    finally:
        shutil.rmtree(work, ignore_errors=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="pool", choices=["pool", "single-cache"])
    ap.add_argument("--target", required=True)
    ap.add_argument("--smiles-from-pt", default=None, help="Existing trunk .pt whose smiles list to match 1:1")
    ap.add_argument("--smiles-json", default=None, help="JSON list of SMILES strings")
    ap.add_argument("--smiles-in", default=None, help="JSON list of SMILES strings for single-cache mode")
    ap.add_argument("--cache-pt", default=None, help="Dict cache .pt path for single-cache mode")
    ap.add_argument("--max-n", type=int, default=1000)
    ap.add_argument("--msa-dir", default=os.environ.get("APTS_CHAI_MSA_DIR", "/opt/rep_stitching_20261220/msas_chai"))
    ap.add_argument("--n-recycles", type=int, default=1)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out-pt", default=None)
    args = ap.parse_args()

    t0 = time.time()
    tgt = args.target.lower()
    tinfo = load_target_info(tgt)
    msa_dir = Path(args.msa_dir) if args.msa_dir else None
    device = torch.device(args.device)

    if args.mode == "single-cache":
        assert args.smiles_in and args.cache_pt, "single-cache requires --smiles-in and --cache-pt"
        smis = list(json.loads(Path(args.smiles_in).read_text()))
        cp = Path(args.cache_pt)
        cp.parent.mkdir(parents=True, exist_ok=True)
        cache = torch.load(cp, map_location="cpu", weights_only=False) if cp.exists() else {}
        todo = [s for s in smis if s not in cache]
        for idx, smi in enumerate(todo, start=1):
            try:
                cache[smi] = extract_one_chai1_trunk(tgt, smi, tinfo, msa_dir, args.n_recycles, device)
            except Exception as e:
                print(f"  [CHAI1 SC {tgt.upper()} {idx}/{len(todo)}] ERR {repr(e)}", flush=True)
        tmp = cp.with_suffix(".pt.tmp")
        torch.save(cache, tmp)
        tmp.replace(cp)
        print(f"[CHAI1 SINGLE-CACHE {tgt.upper()}] added={len(todo)} total={len(cache)} in {time.time()-t0:.1f}s", flush=True)
        return

    assert args.out_pt, "pool mode requires --out-pt"
    ref_bidx: dict[str, int] = {}
    if args.smiles_from_pt:
        d = torch.load(args.smiles_from_pt, map_location="cpu", weights_only=False)
        ok_ref = d["ok_mask"].numpy() if "ok_mask" in d else [True] * len(d["smiles"])
        order_ref = list(d["rand_10k_union_pos"]) if "rand_10k_union_pos" in d else list(range(len(d["smiles"])))
        smiles_list = []
        for p in order_ref:
            if ok_ref[p]:
                s = d["smiles"][p]
                smiles_list.append(s)
                if "bank_indices" in d:
                    ref_bidx[s] = int(d["bank_indices"][p])
                if len(smiles_list) >= args.max_n:
                    break
    elif args.smiles_json:
        smiles_list = list(json.loads(Path(args.smiles_json).read_text()))[: args.max_n]
    else:
        raise SystemExit("Provide --smiles-from-pt or --smiles-json")

    out_p = Path(args.out_pt)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    existing: dict[str, dict[str, torch.Tensor]] = {}
    if out_p.exists():
        prev = torch.load(out_p, map_location="cpu", weights_only=False)
        for i, smi in enumerate(prev.get("smiles", [])):
            if "ok_mask" not in prev or bool(prev["ok_mask"][i]):
                existing[smi] = {k: prev[k][i] for k in ("s_lig", "z_pl", "z_lp", "z_ll", "z_mean") if k in prev}
        print(f"[CHAI1 TRUNK] Resumed {len(existing)}/{len(smiles_list)} cached smiles from {out_p}", flush=True)

    todo = [s for s in smiles_list if s not in existing]
    print(f"[CHAI1 TRUNK {tgt.upper()}] total={len(smiles_list)} todo={len(todo)} rec={args.n_recycles} P={len(tinfo['ppos'])}", flush=True)

    def _save():
        ordered = [s for s in smiles_list if s in existing]
        if not ordered:
            return
        payload = {
            "target": tgt,
            "model": "chai1",
            "n_recycles": args.n_recycles,
            "pocket_positions": tinfo["ppos"],
            "smiles": ordered,
            "ok_mask": torch.ones(len(ordered), dtype=torch.bool),
            "rand_10k_union_pos": list(range(len(ordered))),
            "s_lig": torch.stack([existing[s]["s_lig"] for s in ordered]),
            "z_pl": torch.stack([existing[s]["z_pl"] for s in ordered]),
            "z_lp": torch.stack([existing[s]["z_lp"] for s in ordered]),
            "z_ll": torch.stack([existing[s]["z_ll"] for s in ordered]),
            "z_mean": torch.stack([existing[s]["z_mean"] for s in ordered]),
        }
        if ref_bidx and all(s in ref_bidx for s in ordered):
            payload["bank_indices"] = [ref_bidx[s] for s in ordered]
        tmp = out_p.with_suffix(".pt.tmp")
        torch.save(payload, tmp)
        tmp.replace(out_p)

    for idx, smi in enumerate(todo, start=1):
        ts = time.time()
        try:
            feats = extract_one_chai1_trunk(tgt, smi, tinfo, msa_dir, args.n_recycles, device)
            existing[smi] = feats
            if idx == 1 or idx % 25 == 0 or idx == len(todo):
                dt = time.time() - ts
                print(
                    f"  [CHAI1 TRUNK {tgt.upper()} {idx:4d}/{len(todo)}] {dt:.2f}s/mol | s_lig={tuple(feats['s_lig'].shape)} z_pl={tuple(feats['z_pl'].shape)} elapsed={time.time()-t0:.0f}s",
                    flush=True,
                )
            if idx % 50 == 0:
                _save()
        except Exception as e:
            print(f"  [CHAI1 TRUNK {tgt.upper()} {idx:4d}/{len(todo)}] ERR {repr(e)}", flush=True)
    _save()
    print(f"CHAI1_TRUNK_DONE {out_p} n={len(existing)} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()

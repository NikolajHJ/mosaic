#!/usr/bin/env python3
"""Wave 3 — Full-Dimensional Per-Residue Protenix Base v1.0.0 Wide-Anchor Trunk Extractor.

Produces `wide_trunks_<target>_protenix_base.pt` with the EXACT same tensor schema as
Boltz-2's `wide_trunks_<target>_<mode>.pt`:
  - `z_pl`:  [N, P * 256] float16  (per-pocket-residue mean + max over ligand tokens of z_ij [128])
  - `s_pkt`: [N, P * 384] float16  (per-pocket-residue single rep s_i [384])
  - `s_lig`: [N, 768]     float16  (mean + max over ligand tokens of s_j [384])
  - `c_mean`:[N]          float32  (mean over ligand tokens of max pocket contact prob P(d<=8A))
  - `ok_mask`, `smiles`, `pocket_pos`, `bank_indices`, `rand_10k_union_pos`, `val_500_union_pos`, ...

Because the schema is 100% identical to Boltz-2 wide trunks, every operator in
`v2_wide_bridges.py` (`PlainRidge`, `wsrc`, `CovMatch_BW_wsrc`, `CCA_Factor1`, `Fine_Alone`,
`LIRP_LocalResidual`, `GREL_Mean`) and `ellipsoid_multi` COATI-Ellipsoid GP works directly on
Protenix Base wide anchors with ZERO Boltz-2 anywhere in training or active search!

Modes:
  1. `--mode extract-wide`: Extracts a subset of `anchor_union_smiles.json` (default: first
     `--n-train 2500` of `rand_10k_union_pos` + all `500` of `val_500_union_pos` = 3,000 anchors,
     checkpointed every `--chunk-size 250` molecules) and merges into `<out-dir>/wide_trunks_<target>_protenix_base.pt`.
  2. `--mode single-cache`: Subprocess helper for active search (`--smiles-in` + `--cache-pt`),
     mirroring `v2_single_trunk_helper.py` cleanly in `/opt/venv-protenix/bin/python`.
"""
import argparse
import gc
import json
import os
import sys
import tempfile
import time
from pathlib import Path
from unittest.mock import patch

OFFICIAL_PX = Path(os.environ.get("APTS_PROTENIX_ROOT", "/opt/bachelor-latent-study-20261217/official-px"))
os.environ["LAYERNORM_TYPE"] = "torch"
os.environ["FUSED_DROPOUT_RESIDUAL"] = "False"
os.environ["PROTENIX_ROOT_DIR"] = str(OFFICIAL_PX)

if (OFFICIAL_PX / "feature-deps").exists():
    sys.path.insert(0, str(OFFICIAL_PX / "feature-deps"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, os.environ.get("APTS_ROOT", "/opt/rep_stitching_20261220"))

import numpy as np
import torch
from ml_collections import ConfigDict
from rdkit import RDLogger
from rdkit.Chem import AllChem

from configs.configs_base import configs as px_base
from configs.configs_data import data_configs
from configs.configs_inference import inference_configs
from configs.configs_model_type import model_configs
from protenix.config.config import parse_configs
from protenix.data.inference.infer_dataloader import InferenceDataset
from protenix.model import sample_confidence
from protenix.model.protenix import Protenix, update_input_feature_dict
from protenix.utils.seed import seed_everything
from protenix.utils.torch_utils import to_device

from mypc_gpu_oracle_worker import get_pocket_json

RDLogger.DisableLog("rdApp.*")
MODEL_NAME = "protenix_base_default_v1.0.0"
CHECKPOINT = OFFICIAL_PX / "checkpoint" / f"{MODEL_NAME}.pt"

CURRENT_SEED = 17
_orig_embed = AllChem.EmbedMolecule


def _seeded_embed(mol, *args, **kwargs):
    kwargs["randomSeed"] = CURRENT_SEED + int(bool(kwargs.get("useRandomCoords", False)))
    return _orig_embed(mol, *args, **kwargs)


def load_protenix_base(n_cycle: int = 1, seed: int = 17, use_msa: bool = True):
    use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    run_dtype = "bf16" if use_bf16 else "fp16"
    dtype = torch.bfloat16 if use_bf16 else torch.float16

    config = parse_configs(
        {**px_base, "data": data_configs, **inference_configs, "model_name": MODEL_NAME},
        fill_required_with_null=True,
    )
    config.update(ConfigDict(model_configs[MODEL_NAME]))
    config.seeds = [seed]
    config.model.N_cycle = n_cycle
    config.sample_diffusion.N_sample = 1
    config.sample_diffusion.N_step = 1
    config.dtype = run_dtype
    config.use_msa = use_msa
    config.use_template = False
    config.use_rna_msa = False
    config.use_seeds_in_json = False
    config.triangle_attention = "torch"
    config.triangle_multiplicative = "torch"
    config.enable_diffusion_shared_vars_cache = True
    config.enable_efficient_fusion = False

    model = Protenix(config)
    ckpt = torch.load(CHECKPOINT, map_location="cpu", weights_only=False)
    params = {k.removeprefix("module."): v for k, v in ckpt["model"].items()}
    model.load_state_dict(params, strict=False)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.eval().requires_grad_(False).to(device)
    return model, config, device, dtype


@torch.no_grad()
def extract_smiles_batch(
    model,
    config,
    device: torch.device,
    dtype: torch.dtype,
    seq: str,
    pidx: torch.Tensor,
    msa_p: Path | None,
    smis: list[str],
    n_cycle: int = 1,
    seed: int = 17,
    layers: list[int] | None = None,
) -> dict[str, dict]:
    """Return {smi: {'z_pl': f16, 's_pkt': f16, 's_lig': f16, 'c_mean': float, ['layers': ...]}} for valid molecules."""
    n_protein = len(seq)
    bin_params = sample_confidence.get_bin_params(config.loss.distogram)
    pchain = {"sequence": seq, "count": 1}
    if msa_p is not None and msa_p.exists() and msa_p.stat().st_size > 100:
        pchain["unpairedMsaPath"] = str(msa_p)
    entries = [
        {
            "name": f"pxw_{i:04d}",
            "sequences": [
                {"proteinChain": dict(pchain)},
                {"ligand": {"ligand": s, "count": 1}},
            ],
        }
        for i, s in enumerate(smis)
    ]
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as tf:
        json.dump(entries, tf)
        json_path = tf.name

    def _pack_sz(s_t: torch.Tensor, z_t: torch.Tensor, lig_idx: torch.Tensor) -> dict:
        s_f = s_t.detach().float().squeeze(0) if s_t.dim() == 3 else s_t.detach().float()
        z_f = z_t.detach().float().squeeze(0) if z_t.dim() == 4 else z_t.detach().float()
        z_sub = z_f[pidx][:, lig_idx]
        z_pl_vec = torch.cat(
            [z_sub.mean(1).reshape(-1), z_sub.max(1).values.reshape(-1)], dim=0
        ).half().cpu()
        s_pkt_vec = s_f[pidx].reshape(-1).half().cpu()
        s_lig_t = s_f[lig_idx]
        s_lig_vec = torch.cat([s_lig_t.mean(0), s_lig_t.max(0).values], dim=0).half().cpu()
        return {"z_pl": z_pl_vec, "s_pkt": s_pkt_vec, "s_lig": s_lig_vec}

    layer_list = sorted({int(x) for x in (layers or [])})
    cur_state = {"lig_idx": None, "cap": {}}
    hooks = []
    if layer_list:
        blocks = model.pairformer_stack.blocks
        for li in layer_list:
            def _make_hook(l_idx: int):
                def _hook(_mod, _inp, output):
                    lidx = cur_state["lig_idx"]
                    if lidx is None:
                        return
                    s_out, z_out = output
                    cur_state["cap"][l_idx] = _pack_sz(s_out, z_out, lidx)
                return _hook
            hooks.append(blocks[li].register_forward_hook(_make_hook(li)))

    out = {}
    t0 = time.time()
    try:
        config.input_json_path = json_path
        config.seeds = [seed]
        dataset = InferenceDataset(config)
        with patch.object(AllChem, "EmbedMolecule", side_effect=_seeded_embed):
            for i, smi in enumerate(smis):
                seed_everything(seed=seed, deterministic=False)
                try:
                    data, _, err = dataset[i]
                    if err:
                        continue
                    feat = to_device(data["input_feature_dict"], device)
                    feat = model.relative_position_encoding.generate_relp(feat)
                    feat = update_input_feature_dict(feat)
                    n_tok = int(feat["residue_index"].shape[-1])
                    if n_tok <= n_protein:
                        continue
                    lig_idx = torch.arange(n_protein, n_tok, device=device)
                    cur_state["lig_idx"] = lig_idx
                    cur_state["cap"] = {}
                    with torch.amp.autocast("cuda", dtype=dtype):
                        _, s, z = model.get_pairformer_output(
                            input_feature_dict=feat, N_cycle=n_cycle, inplace_safe=True
                        )
                        dist_logits = model.distogram_head(z)
                        p_cont = sample_confidence.compute_contact_prob(dist_logits.float(), **bin_params)
                    cur_state["lig_idx"] = None
                    p_f = p_cont.float().squeeze(0) if p_cont.dim() == 3 else p_cont.float()
                    c_mean = float(p_f[pidx][:, lig_idx].max(0).values.mean().item())
                    rec = _pack_sz(s, z, lig_idx)
                    rec["c_mean"] = c_mean
                    if layer_list:
                        if not all(li in cur_state["cap"] for li in layer_list):
                            continue
                        rec["layers"] = dict(cur_state["cap"])
                    out[smi] = rec
                except Exception as e:
                    cur_state["lig_idx"] = None
                    if i < 5:
                        print(f"  [PXWide {i}] ERR: {str(e)[:120]}", flush=True)
                if (i + 1) % 50 == 0 or (i + 1) == len(smis):
                    dt = time.time() - t0
                    print(
                        f"  [PXWide] {i+1}/{len(smis)} ok={len(out)} | {dt:.1f}s ({dt/max(i+1,1):.2f} s/mol)",
                        flush=True,
                    )
    finally:
        for h in hooks:
            h.remove()
        if os.path.exists(json_path):
            os.remove(json_path)
    return out


def main():
    global CURRENT_SEED
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["extract-wide", "single-cache"])
    ap.add_argument("--target", required=True)
    ap.add_argument("--n-cycle", type=int, default=1)
    ap.add_argument("--seed", type=int, default=17)
    ap.add_argument("--layers", nargs="*", type=int, default=[], help="Optional Pairformer block indices for multi-layer extraction (e.g. 15 31 47)")
    ap.add_argument("--msa-dir", default=os.environ.get("APTS_MSA_DIR", "/opt/rep_stitching_20261220/msas"))
    # extract-wide args
    ap.add_argument("--smiles-json", default="")
    ap.add_argument("--out-dir", default="")
    ap.add_argument("--n-train", type=int, default=2500)
    ap.add_argument("--chunk-size", type=int, default=250)
    # single-cache args
    ap.add_argument("--smiles-in", default="")
    ap.add_argument("--cache-pt", default="")
    args = ap.parse_args()

    CURRENT_SEED = args.seed
    layer_list = sorted({int(x) for x in args.layers})
    pkt = get_pocket_json(args.target)
    seq = pkt["protein_sequence"]
    ppos = sorted({int(r["sequence_position"]) for r in pkt["residues"]})
    msa_p = Path(args.msa_dir) / f"{args.target.lower()}.a3m"
    use_msa = msa_p.exists() and msa_p.stat().st_size > 100

    model, config, device, dtype = load_protenix_base(n_cycle=args.n_cycle, seed=args.seed, use_msa=use_msa)
    pidx = torch.tensor([p - 1 for p in ppos], dtype=torch.long, device=device)
    print(
        f"[PXWide] target={args.target.upper()} ({len(seq)}aa, P={len(ppos)}) "
        f"N_cycle={args.n_cycle} layers={layer_list or 'last'} MSA={msa_p.name if use_msa else 'NONE'} on {torch.cuda.get_device_name(0)}",
        flush=True,
    )

    if args.mode == "single-cache":
        smis = json.loads(Path(args.smiles_in).read_text())
        cp = Path(args.cache_pt)
        cache = torch.load(cp, map_location="cpu", weights_only=False) if cp.exists() else {}
        todo = [s for s in smis if s not in cache or (layer_list and not all(li in cache[s].get("layers", {}) for li in layer_list))]
        if todo:
            got = extract_smiles_batch(model, config, device, dtype, seq, pidx, msa_p if use_msa else None, todo, n_cycle=args.n_cycle, seed=args.seed, layers=layer_list)
            for s, rec in got.items():
                if s in cache and "layers" in cache[s] and "layers" in rec:
                    merged_l = dict(cache[s]["layers"])
                    merged_l.update(rec["layers"])
                    rec["layers"] = merged_l
                cache[s] = rec
            cp.parent.mkdir(parents=True, exist_ok=True)
            tmp = cp.with_suffix(".pt.tmp")
            torch.save(cache, tmp)
            tmp.rename(cp)
        print(f"[PXWide single-cache] cached {len(cache)} total (+{len(todo)} requested)", flush=True)
        return

    # extract-wide mode: preserve union indexing for selected subset (rand[:n_train] + val_500)
    t0 = time.time()
    smeta = json.loads(Path(args.smiles_json).read_text())
    all_smis = smeta["smiles"]
    bank_indices_all = smeta["bank_indices"]
    rand_pos_all = smeta["rand_10k_union_pos"]
    val_pos_all = smeta["val_500_union_pos"]

    train_union = rand_pos_all[: args.n_train]
    keep_union = []
    seen_u = set()
    for u in train_union + val_pos_all:
        if u not in seen_u:
            seen_u.add(u)
            keep_union.append(u)
    u2new = {u: i for i, u in enumerate(keep_union)}
    sub_smis = [all_smis[u] for u in keep_union]
    sub_bank_indices = [bank_indices_all[u] for u in keep_union]
    sub_rand_pos = [u2new[u] for u in train_union]
    sub_val_pos = [u2new[u] for u in val_pos_all]

    ml_suf = f"_ml{len(layer_list)}" if layer_list else ""
    out_dir = Path(args.out_dir)
    chunks_dir = out_dir / f"chunks_{args.target.lower()}_protenix_base{ml_suf}"
    chunks_dir.mkdir(parents=True, exist_ok=True)
    n_tot = len(sub_smis)
    n_chunks = (n_tot + args.chunk_size - 1) // args.chunk_size
    print(f"[PXWide extract-wide] total={n_tot} (train={len(sub_rand_pos)} + val={len(sub_val_pos)}) chunks={n_chunks} layers={layer_list or 'last'}", flush=True)

    for cid in range(n_chunks):
        cp = chunks_dir / f"chunk_{cid:03d}.pt"
        if cp.exists():
            print(f"  chunk {cid:03d} already exists -> skip", flush=True)
            continue
        lo, hi = cid * args.chunk_size, min(n_tot, (cid + 1) * args.chunk_size)
        ch_smis = sub_smis[lo:hi]
        got = extract_smiles_batch(model, config, device, dtype, seq, pidx, msa_p if use_msa else None, ch_smis, n_cycle=args.n_cycle, seed=args.seed, layers=layer_list)
        ok_mask = torch.tensor([s in got for s in ch_smis], dtype=torch.bool)
        first_ok = next((s for s in ch_smis if s in got), None)
        assert first_ok is not None, f"Chunk {cid} produced 0 valid molecules!"
        d_zpl = got[first_ok]["z_pl"].numel()
        d_sp = got[first_ok]["s_pkt"].numel()
        d_sl = got[first_ok]["s_lig"].numel()
        Zpl = torch.zeros((len(ch_smis), d_zpl), dtype=torch.float16)
        Sp = torch.zeros((len(ch_smis), d_sp), dtype=torch.float16)
        Sl = torch.zeros((len(ch_smis), d_sl), dtype=torch.float16)
        Cm = torch.zeros((len(ch_smis),), dtype=torch.float32)
        lay_pack = {
            li: {
                "z_pl": torch.zeros((len(ch_smis), d_zpl), dtype=torch.float16),
                "s_pkt": torch.zeros((len(ch_smis), d_sp), dtype=torch.float16),
                "s_lig": torch.zeros((len(ch_smis), d_sl), dtype=torch.float16),
            }
            for li in layer_list
        }
        for j, s in enumerate(ch_smis):
            if s in got:
                Zpl[j] = got[s]["z_pl"]
                Sp[j] = got[s]["s_pkt"]
                Sl[j] = got[s]["s_lig"]
                Cm[j] = got[s]["c_mean"]
                for li in layer_list:
                    lay_pack[li]["z_pl"][j] = got[s]["layers"][li]["z_pl"]
                    lay_pack[li]["s_pkt"][j] = got[s]["layers"][li]["s_pkt"]
                    lay_pack[li]["s_lig"][j] = got[s]["layers"][li]["s_lig"]
        res = {"chunk_id": cid, "smiles": ch_smis, "ok_mask": ok_mask, "z_pl": Zpl, "s_pkt": Sp, "s_lig": Sl, "c_mean": Cm}
        if layer_list:
            res["layers"] = lay_pack
            res["layer_indices"] = layer_list
        tmp = cp.with_suffix(".pt.tmp")
        torch.save(res, tmp)
        tmp.rename(cp)
        print(f"  saved {cp.name} ({int(ok_mask.sum())}/{len(ch_smis)} ok) | total elapsed {time.time()-t0:.1f}s", flush=True)

    # Merge into exact wide_trunks schema
    Zpl_l, Sp_l, Sl_l, Cm_l, ok_l, smi_l = [], [], [], [], [], []
    lay_lists = {li: {"z_pl": [], "s_pkt": [], "s_lig": []} for li in layer_list}
    for cid in range(n_chunks):
        d = torch.load(chunks_dir / f"chunk_{cid:03d}.pt", map_location="cpu", weights_only=False)
        Zpl_l.append(d["z_pl"])
        Sp_l.append(d["s_pkt"])
        Sl_l.append(d["s_lig"])
        Cm_l.append(d["c_mean"])
        ok_l.append(d["ok_mask"])
        smi_l.extend(d["smiles"])
        for li in layer_list:
            lay_lists[li]["z_pl"].append(d["layers"][li]["z_pl"])
            lay_lists[li]["s_pkt"].append(d["layers"][li]["s_pkt"])
            lay_lists[li]["s_lig"].append(d["layers"][li]["s_lig"])
    merged = {
        "target": args.target.lower(),
        "trunk_mode": f"protenix_base{ml_suf}",
        "pocket_pos": ppos,
        "smiles": smi_l,
        "ok_mask": torch.cat(ok_l, dim=0),
        "z_pl": torch.cat(Zpl_l, dim=0),
        "s_pkt": torch.cat(Sp_l, dim=0),
        "s_lig": torch.cat(Sl_l, dim=0),
        "c_mean": torch.cat(Cm_l, dim=0),
        "bank_indices": sub_bank_indices,
        "rand_10k_union_pos": sub_rand_pos,
        "val_500_union_pos": sub_val_pos,
        "abscos_1k_union_pos": [],
        "kmeans_256_union_pos": [],
    }
    if layer_list:
        merged["layer_indices"] = layer_list
        merged["layers"] = {
            li: {k: torch.cat(lay_lists[li][k], dim=0) for k in ("z_pl", "s_pkt", "s_lig")}
            for li in layer_list
        }
    out_p = out_dir / f"wide_trunks_{args.target.lower()}_protenix_base{ml_suf}.pt"
    tmp_m = out_p.with_suffix(".pt.tmp")
    torch.save(merged, tmp_m)
    tmp_m.rename(out_p)
    d_tot = merged["z_pl"].shape[1] + merged["s_pkt"].shape[1] + merged["s_lig"].shape[1]
    print(
        f"MERGED {out_p} ({out_p.stat().st_size / 1e6:.1f} MB) | "
        f"{int(merged['ok_mask'].sum())}/{len(smi_l)} ok | layers={layer_list or 'last'} D_per_layer={d_tot} in {time.time()-t0:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()

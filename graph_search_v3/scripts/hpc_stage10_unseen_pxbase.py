"""Stage 10 (HPC A100): Completely Unseen 3rd-Oracle Evaluation via Protenix Base v1.0.0.

Scores any manifest of de-novo ligands (plus all 8 PDB crystal references) on completely
unseen Protenix Base v1.0.0 (4 recycling steps, seed=29, bf16) to measure orthogonal
contact probability & pocket loss with zero oracle overlap with v3.2 / v3.3 search.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from pathlib import Path

os.environ["LAYERNORM_TYPE"] = "torch"
os.environ["FUSED_DROPOUT_RESIDUAL"] = "False"

import torch
from ml_collections import ConfigDict
from rdkit import Chem, rdBase

rdBase.DisableLog("rdApp.*")

SCORING = Path("/work3/s224177/overnight_20261217/scoring")
FIX = SCORING / "fixtures"
WORK = Path("/work3/s224177/research_v3_20261218")
PX_CKPT_DIR = SCORING / "cache" / "protenix" / "checkpoint"
DEST = WORK / "stage10_unseen_pxbase"

import hard_native
from configs.configs_base import configs as base_cfg
from configs.configs_data import data_configs
from configs.configs_inference import inference_configs
from configs.configs_model_type import model_configs
from native_forward import contact_matrix, scores
from protenix.config.config import parse_configs
from protenix.model.protenix import Protenix
from protenix.utils.seed import seed_everything


def load_protenix_base(device: str = "cuda"):
    model_name = "protenix_base_default_v1.0.0"
    config = parse_configs(
        {**base_cfg, "data": data_configs, **inference_configs, "model_name": model_name},
        fill_required_with_null=True,
    )
    config.update(ConfigDict(model_configs[model_name]))
    config.seeds = [29]
    config.model.N_cycle = 4
    config.sample_diffusion.N_sample = 1
    config.sample_diffusion.N_step = 25
    config.dtype = "bf16"
    config.use_msa = False
    config.use_template = False
    config.use_rna_msa = False
    config.use_seeds_in_json = False
    config.triangle_attention = "torch"
    config.triangle_multiplicative = "torch"
    config.enable_diffusion_shared_vars_cache = True
    config.enable_efficient_fusion = False
    config.enable_tf32 = False
    config.need_atom_confidence = True
    config.sample_diffusion.guidance.enable = False
    model = Protenix(config)
    ckpt = torch.load(PX_CKPT_DIR / f"{model_name}.pt", map_location="cpu", weights_only=False)
    params = {k.removeprefix("module."): v for k, v in ckpt["model"].items()}
    model.load_state_dict(params, strict=False)
    model.eval()
    return model.to(device=device, dtype=torch.bfloat16)


def score_one(model, tname: str, smi: str, pkt: dict, tmp_dir: Path, cache_dir: Path) -> dict:
    h = hashlib.sha256(f"pxbase29:{tname}:{smi}".encode()).hexdigest()[:20]
    cpath = cache_dir / f"{tname}_{h}.json"
    if cpath.exists():
        return json.loads(cpath.read_text())
    device = next(model.parameters()).device
    seq = pkt["protein_sequence"]
    pocket = torch.tensor([r["sequence_position"] - 1 for r in pkt["residues"]], device=device)
    t0 = time.monotonic()
    try:
        with torch.no_grad():
            x, _, _, _, _, chunk = hard_native.ordered_features(model, smi, seq, tmp_dir)
            seed_everything(29, deterministic=False)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                _, _, z = model.get_pairformer_output(x, 4, inplace_safe=False, chunk_size=chunk, mc_dropout=False)
                mat = contact_matrix(model, z.float(), len(seq), pocket)
            contact, pocket_loss = scores(mat).cpu().tolist()
        out = {
            "status": "ok",
            "pxbase_contact": round(float(contact), 4),
            "pxbase_pocket_loss": round(float(pocket_loss), 4),
            "sec": round(time.monotonic() - t0, 1),
        }
    except Exception as e:
        out = {"status": "failed", "reason": str(e)}
    cpath.write_text(json.dumps(out, indent=2))
    return out


def main():
    manifest_path = Path(sys.argv[1])
    out_path = Path(sys.argv[2])
    DEST.mkdir(exist_ok=True, parents=True)
    cache_dir = DEST / "pxbase_cache"
    cache_dir.mkdir(exist_ok=True, parents=True)
    tmp_dir = DEST / "tmp_feats"
    tmp_dir.mkdir(exist_ok=True, parents=True)

    items = json.loads(manifest_path.read_text())
    targets = sorted({"brd4", "2iok", "2p15", "2v3d", "3a2i", "3zme", "4zzn", "5l2m"} | {it["target"] for it in items})
    pkts = {}
    for t in targets:
        pkt = json.loads((FIX / t / "pocket.json").read_text())
        pkts[t] = pkt
        hard_native.SEQUENCES[hashlib.sha256(pkt["protein_sequence"].encode()).hexdigest()] = t

    print("Loading Protenix Base v1.0.0 (bf16)...", flush=True)
    model = load_protenix_base("cuda")

    crystals = {}
    for t in sorted({it["target"] for it in items}):
        ref_mol = Chem.SDMolSupplier(str(FIX / t / "reference.sdf"))[0]
        ref_smi = Chem.MolToSmiles(Chem.RemoveHs(ref_mol), isomericSmiles=True)
        res = score_one(model, t, ref_smi, pkts[t], tmp_dir, cache_dir)
        crystals[t] = {"target": t, "smi": ref_smi, **res}
        print(f"  [CRYSTAL {t}] contact={res.get('pxbase_contact')} loss={res.get('pxbase_pocket_loss')} ({res.get('sec')}s)", flush=True)

    rows = []
    for it in items:
        t = it["target"]
        res = score_one(model, t, it["smi"], pkts[t], tmp_dir, cache_dir)
        c_ref = crystals[t].get("pxbase_contact")
        row = {
            **it,
            **res,
            "crystal_pxbase_contact": c_ref,
            "beats_crystal_pxbase": (res.get("pxbase_contact") is not None and c_ref is not None and res["pxbase_contact"] >= c_ref),
        }
        rows.append(row)
        print(
            f"  [{it['label']:24s}] ({t}) contact={res.get('pxbase_contact')} (crys={c_ref}) "
            f"loss={res.get('pxbase_pocket_loss')} beats={row['beats_crystal_pxbase']} ({res.get('sec')}s)",
            flush=True,
        )

    out_path.write_text(json.dumps({"crystals": crystals, "rows": rows}, indent=2))
    print(f"Saved {len(rows)} rows -> {out_path}", flush=True)


if __name__ == "__main__":
    main()

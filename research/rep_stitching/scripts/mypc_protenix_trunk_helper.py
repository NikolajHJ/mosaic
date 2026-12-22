"""Minimal Protenix Trunk Feature Extractor (Tiny v0.5.0 or Base v1.0.0) for Active Closed-Loop Scaling Law.

Runs cleanly inside `/opt/bachelor-latent-study-20261217/official-px/venv/bin/python` (no venv clash
with Boltz-2 / COATI) and outputs `(z_pl, s_pkt, s_lig, c_mean)` per SMILES to an `.npz` cache.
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

MODELS = {
    "protenix_tiny": "protenix_tiny_default_v0.5.0",
    "protenix_base": "protenix_base_default_v1.0.0",
}

CURRENT_SEED = 17
_orig_embed = AllChem.EmbedMolecule


def _seeded_embed(mol, *args, **kwargs):
    kwargs["randomSeed"] = CURRENT_SEED + int(bool(kwargs.get("useRandomCoords", False)))
    return _orig_embed(mol, *args, **kwargs)


def load_protenix_model(family: str, n_cycle: int = 2, seed: int = 17, use_msa: bool = True):
    model_name = MODELS[family]
    ckpt_p = OFFICIAL_PX / "checkpoint" / f"{model_name}.pt"
    use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    run_dtype = "bf16" if use_bf16 else "fp16"
    dtype = torch.bfloat16 if use_bf16 else torch.float16

    config = parse_configs(
        {**px_base, "data": data_configs, **inference_configs, "model_name": model_name},
        fill_required_with_null=True,
    )
    config.update(ConfigDict(model_configs[model_name]))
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
    ckpt = torch.load(ckpt_p, map_location="cpu", weights_only=False)
    params = {k.removeprefix("module."): v for k, v in ckpt["model"].items()}
    model.load_state_dict(params, strict=False)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.eval().requires_grad_(False).to(device)
    return model, config, device, dtype


def main():
    global CURRENT_SEED
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", required=True, choices=list(MODELS.keys()))
    ap.add_argument("--target", required=True)
    ap.add_argument("--smiles-json", required=True)
    ap.add_argument("--out-npz", required=True)
    ap.add_argument("--n-cycle", type=int, default=2)
    ap.add_argument("--seed", type=int, default=17)
    args = ap.parse_args()

    CURRENT_SEED = args.seed
    t0 = time.time()
    smis = json.loads(Path(args.smiles_json).read_text())
    pkt = get_pocket_json(args.target)
    seq = pkt["protein_sequence"]
    n_protein = len(seq)

    msa_dir = Path(os.environ.get("APTS_MSA_DIR", "/opt/rep_stitching_20261220/msas"))
    msa_p = msa_dir / f"{args.target.lower()}.a3m"
    use_msa = msa_p.exists() and msa_p.stat().st_size > 100
    model, config, device, dtype = load_protenix_model(args.family, n_cycle=args.n_cycle, seed=args.seed, use_msa=use_msa)
    pidx = torch.tensor(sorted({int(r["sequence_position"]) - 1 for r in pkt["residues"]}), device=device, dtype=torch.long)
    bin_params = sample_confidence.get_bin_params(config.loss.distogram)

    pchain = {"sequence": seq, "count": 1}
    if use_msa:
        pchain["unpairedMsaPath"] = str(msa_p)
        print(f"  [PXTrunk {args.family} {args.target.upper()}] Using MSA: {msa_p}", flush=True)
    entries = [
        {
            "name": f"trk_{i:04d}",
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

    out_smis, z_pls, s_pkts, s_ligs, c_means = [], [], [], [], []
    try:
        config.input_json_path = json_path
        config.seeds = [args.seed]
        dataset = InferenceDataset(config)
        with patch.object(AllChem, "EmbedMolecule", side_effect=_seeded_embed):
            for i, smi in enumerate(smis):
                seed_everything(seed=args.seed, deterministic=False)
                try:
                    data, _, err = dataset[i]
                    if err:
                        continue
                    feat = to_device(data["input_feature_dict"], device)
                    feat = model.relative_position_encoding.generate_relp(feat)
                    feat = update_input_feature_dict(feat)
                    n_tok = int(feat["residue_index"].shape[-1])
                    with torch.no_grad(), torch.amp.autocast("cuda", dtype=dtype):
                        _, s, z = model.get_pairformer_output(input_feature_dict=feat, N_cycle=args.n_cycle, inplace_safe=True)
                        dist_logits = model.distogram_head(z)
                        p_cont = sample_confidence.compute_contact_prob(dist_logits.float(), **bin_params)
                    lig_idx = torch.arange(n_protein, n_tok, device=device)
                    s_f = s.float().squeeze(0) if s.dim() == 3 else s.float()
                    z_f = z.float().squeeze(0) if z.dim() == 4 else z.float()
                    p_f = p_cont.float().squeeze(0) if p_cont.dim() == 3 else p_cont.float()

                    # Contact-weighted pocket-ligand pair features + pocket/ligand single features
                    c_pl = p_f[pidx][:, lig_idx]  # [P, L]
                    c_mean = float(c_pl.mean().item())
                    w = (c_pl + 1e-4)
                    w = w / w.sum()
                    z_sub = z_f[pidx][:, lig_idx]  # [P, L, Cz]
                    z_w = (z_sub * w[..., None]).sum(dim=(0, 1))
                    z_m = z_sub.mean(dim=(0, 1))
                    z_pl = torch.cat([z_w, z_m], dim=0).cpu().numpy().astype(np.float32)
                    s_pkt = s_f[pidx].mean(dim=0).cpu().numpy().astype(np.float32)
                    s_lig = s_f[lig_idx].mean(dim=0).cpu().numpy().astype(np.float32)

                    out_smis.append(smi)
                    z_pls.append(z_pl)
                    s_pkts.append(s_pkt)
                    s_ligs.append(s_lig)
                    c_means.append(c_mean)
                except Exception as e:
                    print(f"  [PXTrunk {args.family} {i}] ERR: {str(e)[:100]}", flush=True)
                if (i + 1) % 32 == 0 or i + 1 == len(smis):
                    print(f"  [PXTrunk {args.family} {args.target.upper()}] {i+1}/{len(smis)} in {time.time()-t0:.1f}s", flush=True)
    finally:
        if os.path.exists(json_path):
            os.remove(json_path)
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    np.savez_compressed(
        args.out_npz,
        smiles=np.array(out_smis, dtype=object),
        z_pl=np.stack(z_pls) if z_pls else np.zeros((0, 1), dtype=np.float32),
        s_pkt=np.stack(s_pkts) if s_pkts else np.zeros((0, 1), dtype=np.float32),
        s_lig=np.stack(s_ligs) if s_ligs else np.zeros((0, 1), dtype=np.float32),
        c_mean=np.array(c_means, dtype=np.float32),
    )
    print(f"[PXTrunk {args.family}] Saved {len(out_smis)}/{len(smis)} trunks -> {args.out_npz} ({time.time()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()

"""Stage 2B (DTU HPC A100): 7-Target DBMol LIT-PCBA Oracle Calibration Audit.

Targets (exact 7 PDBs from DBMol arXiv:2607.19237):
  2iok, 2p15, 2v3d, 3a2i, 3zme, 4zzn, 5l2m

For each target, scores 12 ligands:
  - All 7 true DBMol crystal binders (1 cognate + 6 real-drug cross-target specificity decoys)
  - Blank C25 carbon chain
  - 4 target-blind random chemically viable molecules
across:
  1. Protenix Tiny (v0.5.0)
  2. Protenix Base (v1.0.0)
  3. GNINA Vina + GNINA CNNscore + GNINA CNNaffinity
  4. Boltz-2 Confidence (ipSAE + ipTM) + Boltz-2 Affinity (boltz2_aff.ckpt)
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

os.environ["LAYERNORM_TYPE"] = "torch"
os.environ["FUSED_DROPOUT_RESIDUAL"] = "False"

import numpy as np
import torch
from ml_collections import ConfigDict
from rdkit import Chem, rdBase
from rdkit.Chem import AllChem

rdBase.DisableLog("rdApp.*")

SCORING = Path("/work3/s224177/overnight_20261217/scoring")
FIX = SCORING / "fixtures"
DEST = Path("/work3/s224177/research_v3_20261218/dbmol7_audit")
GNINA = SCORING / "dock_binary.sh"
BOLTZ_PY = SCORING / "envs" / "boltz" / "bin" / "python"
BOLTZ_BIN = SCORING / "envs" / "boltz" / "bin" / "boltz"
BOLTZ_CACHE = SCORING / "cache" / "boltz"
PX_CKPT_DIR = SCORING / "cache" / "protenix" / "checkpoint"

import hard_native
from configs.configs_base import configs as base_cfg
from configs.configs_data import data_configs
from configs.configs_inference import inference_configs
from configs.configs_model_type import model_configs
from native_forward import contact_matrix, scores
from protenix.config.config import parse_configs
from protenix.model.protenix import Protenix
from protenix.utils.seed import seed_everything

TARGETS = ("2iok", "2p15", "2v3d", "3a2i", "3zme", "4zzn", "5l2m")
RANDOM_VIABLE = [
    ("rand_viable_01", "O=C1NN(c2ccc3ccsc3c2)CCO1"),
    ("rand_viable_03", "Nc1cc(C(=O)O)c2cc(-c3ccccc3)nnc2c1"),
    ("rand_viable_04", "Oc1nc2ccccc2cc1N1CCOCC1"),
    ("rand_viable_07", "Cc1c(O)nc(-c2cccnc2)c2ccccc12"),
]


def load_protenix_variant(model_name: str, ckpt_path: Path, device: str = "cuda"):
    config = parse_configs(
        {**base_cfg, "data": data_configs, **inference_configs, "model_name": model_name},
        fill_required_with_null=True,
    )
    config.update(ConfigDict(model_configs[model_name]))
    config.seeds = [29]
    config.model.N_cycle = 4
    config.sample_diffusion.N_sample = 1
    config.sample_diffusion.N_step = 25
    config.dtype = "bf16" if "base" in model_name else "fp32"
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
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    params = {k.removeprefix("module."): v for k, v in ckpt["model"].items()}
    model.load_state_dict(params, strict=False)
    model.eval()
    if "base" in model_name:
        model = model.to(device=device, dtype=torch.bfloat16)
    else:
        model = model.to(device=device)
    return model


def score_protenix(model, label: str, target_info: dict, panel: list[dict], tmp_dir: Path, use_bf16: bool) -> dict:
    tmp_dir.mkdir(exist_ok=True, parents=True)
    device = next(model.parameters()).device
    out = {}
    t0 = time.monotonic()
    for tname in TARGETS:
        pkt = target_info[tname]["pocket"]
        seq = pkt["protein_sequence"]
        pocket = torch.tensor([r["sequence_position"] - 1 for r in pkt["residues"]], device=device)
        out[tname] = {}
        for item in panel:
            try:
                with torch.no_grad():
                    x, _, _, _, _, chunk = hard_native.ordered_features(model, item["smiles"], seq, tmp_dir)
                    seed_everything(29, deterministic=False)
                    if use_bf16:
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                            _, _, z = model.get_pairformer_output(x, 4, inplace_safe=False, chunk_size=chunk, mc_dropout=False)
                            mat = contact_matrix(model, z.float(), len(seq), pocket)
                    else:
                        _, _, z = model.get_pairformer_output(x, 4, inplace_safe=False, chunk_size=chunk, mc_dropout=False)
                        mat = contact_matrix(model, z, len(seq), pocket)
                    contact, pocket_loss = scores(mat).cpu().tolist()
                out[tname][item["id"]] = {"status": "ok", "contact": round(float(contact), 4), "pocket_loss": round(float(pocket_loss), 4)}
            except Exception as e:
                out[tname][item["id"]] = {"status": "failed", "reason": str(e)}
        print(f"  [{label}] {tname} ({time.monotonic()-t0:.1f}s) cognate={out[tname].get('crystal_'+tname)}", flush=True)
    return out


def score_gnina(target_info: dict, panel: list[dict], work_dir: Path) -> dict:
    work_dir.mkdir(exist_ok=True, parents=True)
    out = {}
    t0 = time.monotonic()
    for tname in TARGETS:
        out[tname] = {}
        for item in panel:
            folder = work_dir / tname / item["id"]
            folder.mkdir(exist_ok=True, parents=True)
            try:
                m = Chem.MolFromSmiles(item["smiles"])
                mh = Chem.AddHs(m)
                params = AllChem.ETKDGv3()
                params.randomSeed = 35471
                if AllChem.EmbedMolecule(mh, params) != 0:
                    params.useRandomCoords = True
                    if AllChem.EmbedMolecule(mh, params) != 0:
                        raise ValueError("conformer_failed")
                if AllChem.UFFHasAllMoleculeParams(mh):
                    AllChem.UFFOptimizeMolecule(mh, maxIters=200)
                in_sdf = folder / "in.sdf"
                with Chem.SDWriter(str(in_sdf)) as w:
                    w.write(mh)
                vinas, cnns, cnnaffs = [], [], []
                for seed in (35471, 35479):
                    out_sdf = folder / f"out_{seed}.sdf"
                    cmd = [
                        str(GNINA),
                        "-r", str(target_info[tname]["pdb"]),
                        "-l", str(in_sdf),
                        "--autobox_ligand", str(target_info[tname]["sdf"]),
                        "--autobox_add", "4",
                        "--cnn_scoring", "rescore",
                        "--scoring", "vina",
                        "--seed", str(seed),
                        "--cpu", "4",
                        "--exhaustiveness", "8",
                        "--num_modes", "3",
                        "-o", str(out_sdf),
                    ]
                    subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True, timeout=240)
                    pose = Chem.SDMolSupplier(str(out_sdf))[0]
                    if pose is None:
                        raise ValueError("no_pose")
                    vinas.append(float(pose.GetProp("minimizedAffinity")))
                    cnns.append(float(pose.GetProp("CNNscore")))
                    cnnaffs.append(float(pose.GetProp("CNNaffinity")))
                out[tname][item["id"]] = {
                    "status": "ok",
                    "vina": round(float(np.mean(vinas)), 3),
                    "cnn_score": round(float(np.mean(cnns)), 4),
                    "cnn_affinity": round(float(np.mean(cnnaffs)), 3),
                }
            except Exception as e:
                out[tname][item["id"]] = {"status": "failed", "reason": str(e)}
        print(f"  [GNINA] {tname} ({time.monotonic()-t0:.1f}s) cognate={out[tname].get('crystal_'+tname)}", flush=True)
    return out


def main():
    torch.set_num_threads(4)
    torch.backends.mha.set_fastpath_enabled(False)
    DEST.mkdir(exist_ok=True, parents=True)

    target_info = {}
    panel = []
    for tname in TARGETS:
        pkt = json.loads((FIX / tname / "pocket.json").read_text())
        seq = pkt["protein_sequence"]
        hard_native.SEQUENCES[hashlib.sha256(seq.encode()).hexdigest()] = tname
        target_info[tname] = {
            "pdb": FIX / tname / "protein.pdb",
            "sdf": FIX / tname / "reference.sdf",
            "pocket": pkt,
        }
        m = Chem.SDMolSupplier(str(FIX / tname / "reference.sdf"))[0]
        panel.append({"id": f"crystal_{tname}", "cognate_for": tname, "smiles": Chem.MolToSmiles(m, isomericSmiles=True)})
        print(f"DBMol target {tname}: len={len(seq)} pocket_res={len(pkt['residues'])} ref_atoms={m.GetNumHeavyAtoms()}", flush=True)

    panel.append({"id": "blank_c25", "cognate_for": None, "smiles": "C" * 25})
    for rid, smi in RANDOM_VIABLE:
        panel.append({"id": rid, "cognate_for": None, "smiles": smi})
    (DEST / "panel.json").write_text(json.dumps({"targets": list(TARGETS), "panel": panel}, indent=2))

    # 1. Protenix Tiny
    print("\n=== [DBMOL7 1/3] PROTENIX TINY ===", flush=True)
    m_tiny = load_protenix_variant("protenix_tiny_default_v0.5.0", PX_CKPT_DIR / "protenix_tiny_default_v0.5.0.pt", "cuda")
    res_tiny = score_protenix(m_tiny, "Protenix-Tiny", target_info, panel, DEST / "tmp_tiny", use_bf16=False)
    (DEST / "protenix_tiny.json").write_text(json.dumps(res_tiny, indent=2))
    del m_tiny
    torch.cuda.empty_cache()

    # 2. Protenix Base v1.0.0
    print("\n=== [DBMOL7 2/3] PROTENIX BASE v1.0.0 ===", flush=True)
    m_base = load_protenix_variant("protenix_base_default_v1.0.0", PX_CKPT_DIR / "protenix_base_default_v1.0.0.pt", "cuda")
    res_base = score_protenix(m_base, "Protenix-Base", target_info, panel, DEST / "tmp_base", use_bf16=True)
    (DEST / "protenix_base.json").write_text(json.dumps(res_base, indent=2))
    del m_base
    torch.cuda.empty_cache()

    # 3. GNINA Vina + CNN
    print("\n=== [DBMOL7 3/3] GNINA VINA + CNN ===", flush=True)
    res_gnina = score_gnina(target_info, panel, DEST / "gnina_work")
    (DEST / "gnina_vina_cnn.json").write_text(json.dumps(res_gnina, indent=2))
    print("DBMOL7 PART 1 DONE", flush=True)


if __name__ == "__main__":
    main()

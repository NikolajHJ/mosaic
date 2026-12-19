"""Stage 2: 4-Target Oracle Calibration & Discrimination Audit.

Scores 12 ligands (all 4 true crystal binders as cognate + cross-target decoys,
blank C25, and 7 target-blind random viable molecules) across 4 diverse targets:
  - BRD4 (3MXF, cognate = (+)-JQ1)
  - Fluorescein lipocalin (1N0S, cognate = Fluorescein)
  - FKBP12 (1FKF, cognate = FK506)
  - T4 Lysozyme L99A (4W52, cognate = Benzene)

Measures:
  1. Protenix Tiny (v0.5.0) contact & pocket loss
  2. Protenix Base (v1.0.0) contact & pocket loss
  3. GNINA Vina + GNINA CNNaffinity + GNINA CNNscore
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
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

STUDY = Path("/opt/bachelor-latent-study-20261217")
BASE = Path("/opt/bachelor-research-20261022")
DEST = STUDY / "research-v3-20261218" / "stage2_oracle_audit"
GNINA = BASE / "bin" / "gnina"

import hard_native
import official_t4l_runtime as runtime
from configs.configs_base import configs as base_cfg
from configs.configs_data import data_configs
from configs.configs_inference import inference_configs
from configs.configs_model_type import model_configs
from native_forward import contact_matrix, scores
from protenix.config.config import parse_configs
from protenix.model.protenix import Protenix
from protenix.utils.seed import seed_everything

AA3_TO_1 = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
}


def build_pocket_from_pdb(pdb_path: Path, sdf_path: Path, cutoff: float = 5.0) -> dict:
    """Extract chain-A sequence and 1-based pocket residue indices within cutoff Angstroms of ligand."""
    lig = Chem.SDMolSupplier(str(sdf_path))[0]
    lconf = lig.GetConformer()
    lcoords = np.array([list(lconf.GetAtomPosition(i)) for i in range(lig.GetNumAtoms())], dtype=float)

    res_order = []
    res_atoms = {}
    res_aa = {}
    for line in pdb_path.read_text().splitlines():
        if not line.startswith("ATOM  "):
            continue
        resname = line[17:20].strip()
        if resname not in AA3_TO_1:
            continue
        resseq = (line[21], line[22:27].strip())
        if resseq not in res_atoms:
            res_order.append(resseq)
            res_atoms[resseq] = []
            res_aa[resseq] = AA3_TO_1[resname]
        x, y, z = float(line[30:38]), float(line[38:46]), float(line[46:54])
        res_atoms[resseq].append((x, y, z))

    seq = "".join(res_aa[r] for r in res_order)
    pocket_res = []
    for idx1, r in enumerate(res_order, 1):
        coords = np.array(res_atoms[r], dtype=float)
        dmin = float(np.min(np.linalg.norm(coords[:, None, :] - lcoords[None, :, :], axis=-1)))
        if dmin <= cutoff:
            pocket_res.append({"sequence_position": idx1, "min_dist": round(dmin, 2)})
    return {"protein_sequence": seq, "residues": pocket_res}


def prepare_targets() -> dict:
    targets = {
        "brd4": {
            "pdb": STUDY / "brd4-benchmark-20261218" / "fixture" / "protein.pdb",
            "sdf": STUDY / "brd4-benchmark-20261218" / "fixture" / "reference.sdf",
            "pocket": json.loads((STUDY / "brd4-benchmark-20261218" / "fixture" / "pocket.json").read_text()),
        },
        "1n0s": {
            "pdb": STUDY / "fluorescein-docking" / "fixture" / "protein.pdb",
            "sdf": STUDY / "fluorescein-docking" / "fixture" / "reference.sdf",
            "pocket": json.loads((STUDY / "fluorescein-hallucination-v1" / "pocket.json").read_text()),
        },
        "fkbp12": {
            "pdb": BASE / "assets" / "targets" / "fkbp12" / "protein.pdb",
            "sdf": BASE / "assets" / "targets" / "fkbp12" / "reference.sdf",
            "pocket": build_pocket_from_pdb(
                BASE / "assets" / "targets" / "fkbp12" / "protein.pdb",
                BASE / "assets" / "targets" / "fkbp12" / "reference.sdf",
            ),
        },
        "t4l": {
            "pdb": BASE / "assets" / "targets" / "t4l" / "protein.pdb",
            "sdf": BASE / "assets" / "targets" / "t4l" / "reference.sdf",
            "pocket": build_pocket_from_pdb(
                BASE / "assets" / "targets" / "t4l" / "protein.pdb",
                BASE / "assets" / "targets" / "t4l" / "reference.sdf",
            ),
        },
    }
    for tname, info in targets.items():
        seq = info["pocket"]["protein_sequence"]
        hard_native.SEQUENCES[hashlib.sha256(seq.encode()).hexdigest()] = tname
        print(f"Target {tname:7s}: len={len(seq)}, pocket_residues={len(info['pocket']['residues'])}", flush=True)
    return targets


def build_panel(targets: dict) -> list[dict]:
    panel = []
    for tname in ("brd4", "1n0s", "fkbp12", "t4l"):
        m = Chem.SDMolSupplier(str(targets[tname]["sdf"]))[0]
        panel.append({"id": f"crystal_{tname}", "cognate_for": tname, "smiles": Chem.MolToSmiles(m, isomericSmiles=True)})
    panel.append({"id": "blank_c25", "cognate_for": None, "smiles": "C" * 25})
    rv_path = STUDY / "brd4-v2-20261218" / "v2_starts.json"
    rv_all = [r for r in json.loads(rv_path.read_text()) if r["group"] == "random_viable"][:7]
    for r in rv_all:
        panel.append({"id": r["id"], "cognate_for": None, "smiles": r["smiles"]})
    return panel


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


def score_protenix_model(model, model_label: str, targets: dict, panel: list[dict], tmp_dir: Path, use_bf16: bool = False) -> dict:
    tmp_dir.mkdir(exist_ok=True, parents=True)
    device = next(model.parameters()).device
    out = {}
    t0 = time.monotonic()
    for tname, tinfo in targets.items():
        seq = tinfo["pocket"]["protein_sequence"]
        pocket = torch.tensor([r["sequence_position"] - 1 for r in tinfo["pocket"]["residues"]], device=device)
        out[tname] = {}
        for item in panel:
            smi = item["smiles"]
            try:
                t_one = time.monotonic()
                with torch.no_grad():
                    x, _, _, _, _, chunk = hard_native.ordered_features(model, smi, seq, tmp_dir)
                    seed_everything(29, deterministic=False)
                    if use_bf16:
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                            _, _, z = model.get_pairformer_output(x, 4, inplace_safe=False, chunk_size=chunk, mc_dropout=False)
                            mat = contact_matrix(model, z.float(), len(seq), pocket)
                    else:
                        _, _, z = model.get_pairformer_output(x, 4, inplace_safe=False, chunk_size=chunk, mc_dropout=False)
                        mat = contact_matrix(model, z, len(seq), pocket)
                    contact, pocket_loss = scores(mat).cpu().tolist()
                out[tname][item["id"]] = {
                    "status": "ok",
                    "contact": round(float(contact), 4),
                    "pocket_loss": round(float(pocket_loss), 4),
                    "sec": round(time.monotonic() - t_one, 2),
                }
            except Exception as e:
                out[tname][item["id"]] = {"status": "failed", "reason": str(e)}
        print(f"  [{model_label}] {tname} done ({time.monotonic()-t0:.1f}s) cognate={out[tname].get('crystal_'+tname)}", flush=True)
    return out


def score_gnina_vina_and_cnn(targets: dict, panel: list[dict], work_dir: Path) -> dict:
    """Dock with GNINA default CNN rescoring (gives Vina energy + CNNscore + CNNaffinity in one pass!)."""
    work_dir.mkdir(exist_ok=True, parents=True)
    out = {}
    t0 = time.monotonic()
    for tname, tinfo in targets.items():
        out[tname] = {}
        for item in panel:
            smi = item["smiles"]
            folder = work_dir / tname / item["id"]
            folder.mkdir(exist_ok=True, parents=True)
            try:
                m = Chem.MolFromSmiles(smi)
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
                        "-r", str(tinfo["pdb"]),
                        "-l", str(in_sdf),
                        "--autobox_ligand", str(tinfo["sdf"]),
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
        print(f"  [GNINA Vina+CNN] {tname} done ({time.monotonic()-t0:.1f}s) cognate={out[tname].get('crystal_'+tname)}", flush=True)
    return out


def main():
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.backends.mha.set_fastpath_enabled(False)
    DEST.mkdir(exist_ok=True, parents=True)

    targets = prepare_targets()
    panel = build_panel(targets)
    (DEST / "panel.json").write_text(json.dumps({
        "panel": panel,
        "targets": {k: {"seq": v["pocket"]["protein_sequence"], "n_pocket": len(v["pocket"]["residues"])} for k, v in targets.items()},
    }, indent=2))

    # 1. Protenix Tiny
    print("\n=== [STAGE 2 1/3] PROTENIX TINY v0.5.0 ===", flush=True)
    tiny_model = runtime.load_model("cuda")
    res_tiny = score_protenix_model(tiny_model, "Protenix-Tiny", targets, panel, DEST / "tmp_tiny", use_bf16=False)
    (DEST / "protenix_tiny.json").write_text(json.dumps(res_tiny, indent=2))
    del tiny_model
    torch.cuda.empty_cache()

    # 2. Protenix Base v1.0.0 (if checkpoint exists)
    base_ckpt = STUDY / "official-px" / "checkpoint" / "protenix_base_default_v1.0.0.pt"
    if base_ckpt.exists() and base_ckpt.stat().st_size > 100_000_000:
        print("\n=== [STAGE 2 2/3] PROTENIX BASE v1.0.0 ===", flush=True)
        try:
            base_model = load_protenix_variant("protenix_base_default_v1.0.0", base_ckpt, "cuda")
            res_base = score_protenix_model(base_model, "Protenix-Base-v1", targets, panel, DEST / "tmp_base", use_bf16=True)
            (DEST / "protenix_base.json").write_text(json.dumps(res_base, indent=2))
            del base_model
            torch.cuda.empty_cache()
        except Exception as e:
            print(f"Protenix Base failed: {e}", flush=True)
            (DEST / "protenix_base.json").write_text(json.dumps({"error": str(e)}))
    else:
        print("Protenix Base checkpoint missing, skipping", flush=True)

    # 3. GNINA Vina + CNN rescoring
    print("\n=== [STAGE 2 3/3] GNINA VINA + CNN AFFINITY ===", flush=True)
    res_gnina = score_gnina_vina_and_cnn(targets, panel, DEST / "gnina_work")
    (DEST / "gnina_vina_cnn.json").write_text(json.dumps(res_gnina, indent=2))
    print("STAGE 2 PART 1 COMPLETE", flush=True)


if __name__ == "__main__":
    main()

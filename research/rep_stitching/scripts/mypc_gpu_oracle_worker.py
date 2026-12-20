"""Isolated RTX 4080 GPU Oracle Worker for mypc (/opt/rep_stitching_20261220/).

Runs 100% bit-for-bit matched Boltz-2 CLI flags (seed=17, recycling_steps=0, sampling_steps=25,
diffusion_samples=1, sampling_steps_affinity=25, no_kernels, output_format=pdb, write_full_pae),
exact same 3D PDB pose geometry & steric clash check, and exact same Protenix Base v1.0.0 (n_cycle=4, seed=17)
contact probability as DTU HPC's pub_bench_part3_gpu_oracle.py!
"""
import argparse
import gc
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from unittest.mock import patch

os.environ["LAYERNORM_TYPE"] = "torch"
os.environ["FUSED_DROPOUT_RESIDUAL"] = "False"
os.environ["PROTENIX_ROOT_DIR"] = "/opt/bachelor-latent-study-20261217/official-px"

sys.path.insert(0, "/opt/bachelor-latent-study-20261217/fixed_pc")

import numpy as np
from rdkit import Chem, RDLogger, rdBase
from rdkit.Chem import AllChem, rdMolTransforms
from archive_code.ip_score import ligand_ipsae

RDLogger.DisableLog("rdApp.*")

ROOT = Path("/opt/rep_stitching_20261220")
BOLTZ_PY = Path("/opt/bachelor-research-20261022/venv-boltz/bin/python")
BOLTZ_READOUT = Path("/opt/bachelor-latent-study-20261217/fixed_pc/boltz_fixed_readout.py")
BOLTZ_CACHE = Path("/opt/bachelor-research-20261022/assets/boltz-cache")

VDW_RADII = {
    "H": 1.20, "C": 1.70, "N": 1.55, "O": 1.52, "F": 1.47,
    "P": 1.80, "S": 1.80, "Cl": 1.75, "Br": 1.85, "I": 1.98,
    "B": 1.92, "Si": 2.10, "Se": 1.90,
}

CURRENT_SEED = 17
_orig_embed = AllChem.EmbedMolecule


def _seeded_embed(mol, *args, **kwargs):
    kwargs["randomSeed"] = CURRENT_SEED + int(bool(kwargs.get("useRandomCoords", False)))
    return _orig_embed(mol, *args, **kwargs)


def get_pocket_json(target: str) -> dict:
    if target == "brd4":
        p = Path("/opt/bachelor-latent-study-20261217/brd4-benchmark-20261218/fixture/pocket.json")
    else:
        p = Path(f"/opt/bachelor-latent-study-20261217/dbmol7-fixtures/{target}/pocket.json")
    return json.loads(p.read_text())


def check_boltz2_pdb_geometry_clash(pdb_path: Path, canonical_smiles: str) -> dict:
    out = {
        "pdb_exists": pdb_path.exists(),
        "geom_checked": False,
        "lig_sanitized": False,
        "max_bond_err_A": None,
        "n_internal_clashes": None,
        "n_pl_clashes_lt2A": None,
        "n_pl_vdw_clashes": None,
        "min_pl_dist_A": None,
        "geom_clash_pass": False,
    }
    if not pdb_path.exists():
        return out
    try:
        lines = pdb_path.read_text().splitlines()
        prot_coords, prot_elems = [], []
        lig_lines, lig_coords, lig_elems = [], [], []
        for ln in lines:
            if not (ln.startswith("ATOM  ") or ln.startswith("HETATM")):
                continue
            chain = ln[21:22].strip()
            elem = ln[76:78].strip() if len(ln) >= 78 else ln[12:16].strip()[0]
            elem = elem.capitalize() if len(elem) <= 2 else elem[0].upper()
            if elem == "H":
                continue
            x, y, z = float(ln[30:38]), float(ln[38:46]), float(ln[46:54])
            if chain == "A" and ln.startswith("ATOM  "):
                prot_coords.append([x, y, z])
                prot_elems.append(elem)
            elif chain == "B" or ln.startswith("HETATM"):
                lig_lines.append(ln)
                lig_coords.append([x, y, z])
                lig_elems.append(elem)
        if not prot_coords or not lig_coords:
            return out

        P = np.asarray(prot_coords, dtype=np.float64)
        L = np.asarray(lig_coords, dtype=np.float64)
        dists = np.linalg.norm(P[:, None, :] - L[None, :, :], axis=-1)
        min_pl = float(dists.min())
        n_lt2 = int((dists < 2.0).sum())
        p_vdw = np.array([VDW_RADII.get(e, 1.70) for e in prot_elems], dtype=np.float64)
        l_vdw = np.array([VDW_RADII.get(e, 1.70) for e in lig_elems], dtype=np.float64)
        n_vdw_clash = int((dists < 0.65 * (p_vdw[:, None] + l_vdw[None, :])).sum())

        out["min_pl_dist_A"] = round(min_pl, 3)
        out["n_pl_clashes_lt2A"] = n_lt2
        out["n_pl_vdw_clashes"] = n_vdw_clash

        lig_pdb = "\n".join(lig_lines) + "\nEND\n"
        mol_3d = Chem.MolFromPDBBlock(lig_pdb, sanitize=False, removeHs=True)
        ref_mol = Chem.MolFromSmiles(canonical_smiles)
        max_bond_err = None
        n_int_clash = None
        sanitized = False

        if mol_3d is not None and ref_mol is not None:
            try:
                mol_bo = AllChem.AssignBondOrdersFromTemplate(ref_mol, mol_3d)
                Chem.SanitizeMol(mol_bo)
                sanitized = True
                conf = mol_bo.GetConformer()
                ref_h = Chem.AddHs(ref_mol)
                AllChem.EmbedMolecule(ref_h, randomSeed=17)
                try:
                    AllChem.MMFFOptimizeMolecule(ref_h, maxIters=200)
                except Exception:
                    pass
                ref_nh = Chem.RemoveHs(ref_h)
                match = mol_bo.GetSubstructMatch(ref_nh)
                if len(match) == ref_nh.GetNumAtoms():
                    ref_conf = ref_nh.GetConformer()
                    errs = [
                        abs(rdMolTransforms.GetBondLength(conf, match[b.GetBeginAtomIdx()], match[b.GetEndAtomIdx()])
                            - rdMolTransforms.GetBondLength(ref_conf, b.GetBeginAtomIdx(), b.GetEndAtomIdx()))
                        for b in ref_nh.GetBonds()
                    ]
                    if errs:
                        max_bond_err = float(max(errs))
                else:
                    errs = []
                    for b in mol_bo.GetBonds():
                        d_pred = rdMolTransforms.GetBondLength(conf, b.GetBeginAtomIdx(), b.GetEndAtomIdx())
                        errs.append(abs(d_pred - 1.5) if (d_pred < 1.0 or d_pred > 2.15) else 0.0)
                    max_bond_err = float(max(errs)) if errs else 0.0

                dm = Chem.GetDistanceMatrix(mol_bo)
                pos = conf.GetPositions()
                pdist = np.linalg.norm(pos[:, None, :] - pos[None, :, :], axis=-1)
                nb_mask = (dm >= 3.0) & np.triu(np.ones_like(dm, dtype=bool), k=1)
                n_int_clash = int((pdist[nb_mask] < 1.15).sum()) if nb_mask.any() else 0
            except Exception:
                pdist = np.linalg.norm(L[:, None, :] - L[None, :, :], axis=-1)
                tri = np.triu(np.ones_like(pdist, dtype=bool), k=1)
                n_int_clash = int((pdist[tri] < 0.90).sum()) if tri.any() else 0

        out["geom_checked"] = True
        out["lig_sanitized"] = sanitized
        out["max_bond_err_A"] = round(max_bond_err, 3) if max_bond_err is not None else None
        out["n_internal_clashes"] = n_int_clash
        bond_ok = (max_bond_err is not None and max_bond_err < 0.25)
        int_ok = (n_int_clash is not None and n_int_clash == 0)
        pl_ok = (n_vdw_clash == 0 and min_pl >= 1.80 and min_pl <= 5.00)
        out["geom_clash_pass"] = bool(sanitized and bond_ok and int_ok and pl_ok)
    except Exception as e:
        out["geom_err"] = str(e)[:150]
    return out


def score_one_boltz(label: str, smiles: str, target: str, work_dir: Path, do_3d: bool = True):
    pocket = get_pocket_json(target)
    seq = pocket["protein_sequence"]
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return {"ok": False, "boltz_ok": False, "err": "bad_smiles"}
    n_atoms = mol.GetNumHeavyAtoms()
    can_smi = Chem.MolToSmiles(mol, canonical=True)

    case_dir = work_dir / label
    if case_dir.exists():
        shutil.rmtree(case_dir, ignore_errors=True)
    case_dir.mkdir(parents=True, exist_ok=True)
    yaml_path = case_dir / f"{label}.yaml"
    yaml_path.write_text(json.dumps({
        "version": 1,
        "sequences": [
            {"protein": {"id": "A", "sequence": seq, "msa": "empty"}},
            {"ligand": {"id": "B", "smiles": can_smi}},
        ],
        "properties": [{"affinity": {"binder": "B"}}],
    }))

    cmd = [
        str(BOLTZ_PY), str(BOLTZ_READOUT), "predict", str(yaml_path),
        "--cache", str(BOLTZ_CACHE), "--out_dir", str(case_dir),
        "--accelerator", "gpu", "--model", "boltz2",
        "--recycling_steps", "0", "--sampling_steps", "25", "--diffusion_samples", "1",
        "--sampling_steps_affinity", "25", "--diffusion_samples_affinity", "1",
        "--seed", "17", "--no_kernels", "--output_format", "pdb",
        "--num_workers", "0", "--write_full_pae",
    ]
    t0 = time.time()
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    except subprocess.TimeoutExpired:
        shutil.rmtree(case_dir, ignore_errors=True)
        return {"ok": False, "boltz_ok": False, "err": "timeout"}

    preds = list(case_dir.glob(f"boltz_results_*/predictions/{label}"))
    if len(preds) != 1:
        err_msg = (proc.stderr[-250:] or proc.stdout[-250:]).strip()
        shutil.rmtree(case_dir, ignore_errors=True)
        return {"ok": False, "boltz_ok": False, "err": err_msg}
    pred = preds[0]

    res = {"ok": True, "boltz_ok": True, "smiles": can_smi, "boltz_elapsed_s": round(time.time() - t0, 1)}
    try:
        res["ipsae"] = float(ligand_ipsae(pred, label, n_atoms, len(seq)))
    except Exception as e:
        res["ipsae"] = None
        res["ipsae_err"] = str(e)[:120]
    try:
        res["iptm"] = float(json.loads((pred / f"confidence_{label}_model_0.json").read_text())["iptm"])
    except Exception:
        res["iptm"] = None
    try:
        aff = json.loads((pred / f"affinity_{label}.json").read_text())
        res["aff_prob"] = float(aff.get("affinity_probability_binary"))
        res["aff_val"] = float(aff.get("affinity_pred_value"))
    except Exception:
        res["aff_prob"] = None
        res["aff_val"] = None

    if do_3d:
        pdbs = sorted(pred.glob("*.pdb"))
        if pdbs:
            res.update(check_boltz2_pdb_geometry_clash(pdbs[0], can_smi))
        else:
            res["geom_checked"] = False
            res["geom_clash_pass"] = False

    shutil.rmtree(case_dir, ignore_errors=True)
    return res


def run_protenix_contact_batch(target: str, smi_list: list[str], n_cycle: int = 4, seed: int = 17) -> dict:
    import torch
    from protenix.data.inference.infer_dataloader import InferenceDataset
    from protenix.model import sample_confidence
    from protenix.model.protenix import update_input_feature_dict
    from protenix.utils.seed import seed_everything
    from protenix.utils.torch_utils import to_device
    from runner.batch_inference import get_default_runner

    if not smi_list:
        return {}
    t0 = time.time()
    pocket = get_pocket_json(target)
    seq = pocket["protein_sequence"]
    pocket_idx = torch.tensor([r["sequence_position"] - 1 for r in pocket["residues"]], dtype=torch.long)
    n_protein = len(seq)

    use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    run_dtype = "bf16" if use_bf16 else "fp16"
    dtype = torch.bfloat16 if use_bf16 else torch.float16
    runner = get_default_runner(
        seeds=[seed], n_cycle=n_cycle, n_step=1, n_sample=1,
        dtype=run_dtype, model_name="protenix_base_default_v1.0.0", use_msa=False,
    )
    runner.model.eval()
    device = next(runner.model.parameters()).device
    bin_params = sample_confidence.get_bin_params(runner.model.configs.loss.distogram)
    pidx = pocket_idx.to(device)
    print(f"[mypc Protenix {target}] Loaded ({run_dtype}) on {device} in {time.time()-t0:.1f}s for {len(smi_list)} SMILES", flush=True)

    entries = [
        {"name": f"px_{i}", "sequences": [{"proteinChain": {"sequence": seq, "count": 1}}, {"ligand": {"ligand": s, "count": 1}}]}
        for i, s in enumerate(smi_list)
    ]

    global CURRENT_SEED
    CURRENT_SEED = seed
    with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as tf:
        json_path = tf.name
        json.dump(entries, tf)

    out_map = {}
    try:
        runner.configs.input_json_path = json_path
        runner.configs.seeds = [seed]
        dataset = InferenceDataset(runner.configs)
        with patch.object(AllChem, "EmbedMolecule", _seeded_embed):
            for i, smi in enumerate(smi_list):
                seed_everything(seed, deterministic=False)
                rdBase.SeedRandomNumberGenerator(seed)
                try:
                    data, _, err = dataset[i]
                    if err:
                        out_map[smi] = {"px_ok": False}
                        continue
                    feat = to_device(data["input_feature_dict"], device)
                    feat = runner.model.relative_position_encoding.generate_relp(feat)
                    feat = update_input_feature_dict(feat)
                    n_tok = int(feat["residue_index"].shape[-1])
                    if n_tok <= n_protein:
                        out_map[smi] = {"px_ok": False}
                        continue
                    with torch.no_grad(), torch.amp.autocast("cuda", dtype=dtype):
                        _, _, z = runner.model.get_pairformer_output(input_feature_dict=feat, N_cycle=n_cycle, inplace_safe=True)
                        dist_logits = runner.model.distogram_head(z)
                        p_cont = sample_confidence.compute_contact_prob(dist_logits.float(), **bin_params)
                    lig_idx = torch.arange(n_protein, n_tok, device=device)
                    c_pl = p_cont[pidx][:, lig_idx]
                    out_map[smi] = {
                        "px_ok": True,
                        "px_contact": round(float(c_pl.mean().item()), 4),
                        "px_contact_max": round(float(c_pl.max().item()), 4),
                    }
                except Exception as e:
                    out_map[smi] = {"px_ok": False, "px_err": str(e)[:120]}
                if (i + 1) % 15 == 0 or i + 1 == len(smi_list):
                    print(f"  [mypc Protenix {target}] {i+1}/{len(smi_list)} done", flush=True)
    finally:
        if os.path.exists(json_path):
            os.remove(json_path)
        del runner
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return out_map


def atomic_write(path: Path, obj):
    tmp = path.with_suffix(f".tmp.{os.getpid()}.json")
    tmp.write_text(json.dumps(obj, indent=2) + "\n")
    tmp.replace(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", required=True)
    ap.add_argument("--input-json", required=True)
    ap.add_argument("--output-json", required=True)
    ap.add_argument("--boltz-only", action="store_true")
    args = ap.parse_args()

    out_p = Path(args.output_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    rows = json.loads(out_p.read_text()) if out_p.exists() else json.loads(Path(args.input_json).read_text())

    work_dir = ROOT / "work" / f"{out_p.stem}_{os.getpid()}"
    work_dir.mkdir(parents=True, exist_ok=True)

    cache = {}
    for i, row in enumerate(rows, 1):
        smi = row["smiles"]
        if row.get("boltz_ok") and row.get("ipsae") is not None and (args.boltz_only or row.get("geom_checked") is not None):
            cache[smi] = row
            continue
        if smi in cache:
            prev = cache[smi]
            for k in ("ok", "boltz_ok", "ipsae", "iptm", "aff_prob", "aff_val", "boltz_elapsed_s",
                      "pdb_exists", "geom_checked", "lig_sanitized", "max_bond_err_A", "n_internal_clashes",
                      "n_pl_clashes_lt2A", "n_pl_vdw_clashes", "min_pl_dist_A", "geom_clash_pass"):
                if k in prev:
                    row[k] = prev[k]
        else:
            res = score_one_boltz(row["label"], smi, args.target, work_dir, do_3d=(not args.boltz_only))
            row.update(res)
            if res.get("boltz_ok"):
                cache[smi] = row
            print(
                f"[mypc Boltz2 {args.target} {i:2d}/{len(rows)}] {row['arm']:24s} | "
                f"ipSAE={row.get('ipsae')} AffV={row.get('aff_val')} pBind={row.get('aff_prob')} "
                f"3D={row.get('geom_clash_pass')} ({row.get('boltz_elapsed_s')}s)",
                flush=True,
            )
        atomic_write(out_p, rows)

    shutil.rmtree(work_dir, ignore_errors=True)

    if not args.boltz_only:
        need_px = list(dict.fromkeys(r["smiles"] for r in rows if not r.get("px_ok")))
        if need_px:
            px_map = run_protenix_contact_batch(args.target, need_px, n_cycle=4, seed=17)
            for r in rows:
                if not r.get("px_ok") and r["smiles"] in px_map:
                    r.update(px_map[r["smiles"]])
            atomic_write(out_p, rows)

    print(f"[mypc DONE] {out_p}", flush=True)


if __name__ == "__main__":
    main()

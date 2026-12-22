"""Isolated, GPU-saturated RTX 4080 Oracle Worker for mypc (/opt/rep_stitching_20261220/).

Runs Boltz-2 in BATCH DIRECTORY MODE (loading the Boltz-2 structure & affinity checkpoints
ONCE per batch of up to --boltz-batch-size unique molecules with --preprocessing-threads 8
and --num_workers 2) so the RTX 4080 stays continuously saturated instead of idling between
single-molecule subprocess reloads.

Matched Boltz-2 CLI settings: seed=17, recycling_steps=0, sampling_steps=25,
diffusion_samples=1, sampling_steps_affinity=25, diffusion_samples_affinity=1,
no_kernels, output_format=pdb, write_full_pae.
Also runs identical 3D PDB pose geometry/clash checks and Protenix Base v1.0.0 (n_cycle=4, seed=17).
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
os.environ.setdefault("PROTENIX_ROOT_DIR", os.environ.get("APTS_PROTENIX_ROOT", "/opt/bachelor-latent-study-20261217/official-px"))

sys.path.insert(0, os.environ.get("APTS_FIXED_PC", "/opt/bachelor-latent-study-20261217/fixed_pc"))

import numpy as np
from rdkit import Chem, RDLogger, rdBase
from rdkit.Chem import AllChem, rdMolTransforms
from archive_code.ip_score import ligand_ipsae

RDLogger.DisableLog("rdApp.*")

ROOT = Path(os.environ.get("APTS_ROOT", "/opt/rep_stitching_20261220"))
BOLTZ_PY = Path(os.environ.get("APTS_BOLTZ_PY", "/opt/bachelor-research-20261022/venv-boltz/bin/python"))
BOLTZ_READOUT = Path(os.environ.get("APTS_FIXED_PC", "/opt/bachelor-latent-study-20261217/fixed_pc")) / "boltz_fixed_readout.py"
BOLTZ_CACHE = Path(os.environ.get("APTS_BOLTZ_CACHE", "/opt/bachelor-research-20261022/assets/boltz-cache"))
FIXTURE_ROOT = Path(os.environ.get("APTS_FIXTURES", "/opt/bachelor-latent-study-20261217"))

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
    for cand in [
        FIXTURE_ROOT / "dbmol7-fixtures" / target / "pocket.json",
        FIXTURE_ROOT / target / "pocket.json",
        FIXTURE_ROOT / "brd4-benchmark-20261218" / "fixture" / "pocket.json" if target == "brd4" else Path("/nonexistent"),
    ]:
        if cand.exists():
            return json.loads(cand.read_text())
    raise FileNotFoundError(f"Missing pocket.json for {target} under {FIXTURE_ROOT}")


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
            x = float(ln[30:38])
            y = float(ln[38:46])
            z = float(ln[46:54])
            if chain == "A":
                prot_coords.append((x, y, z))
                prot_elems.append(elem)
            elif chain == "B":
                lig_coords.append((x, y, z))
                lig_elems.append(elem)
                lig_lines.append(ln)

        if not prot_coords or not lig_coords:
            return out

        P = np.asarray(prot_coords, dtype=np.float64)
        L = np.asarray(lig_coords, dtype=np.float64)
        dmat = np.linalg.norm(P[:, None, :] - L[None, :, :], axis=-1)
        min_pl = float(dmat.min())
        n_lt2 = int((dmat < 2.0).sum())
        p_rad = np.asarray([VDW_RADII.get(e, 1.70) for e in prot_elems], dtype=np.float64)
        l_rad = np.asarray([VDW_RADII.get(e, 1.70) for e in lig_elems], dtype=np.float64)
        vdw_thresh = 0.60 * (p_rad[:, None] + l_rad[None, :])
        n_vdw_clash = int((dmat < vdw_thresh).sum())

        out["min_pl_dist_A"] = round(min_pl, 3)
        out["n_pl_clashes_lt2A"] = n_lt2
        out["n_pl_vdw_clashes"] = n_vdw_clash

        mol_3d = Chem.MolFromPDBBlock("\n".join(lig_lines) + "\nEND\n", sanitize=False, removeHs=True)
        ref_mol = Chem.MolFromSmiles(canonical_smiles)
        sanitized = False
        max_bond_err = None
        n_int_clash = None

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


def parse_boltz_pred(pred: Path, cid: str, can_smi: str, n_atoms: int, seq_len: int, per_mol_s: float, do_3d: bool) -> dict:
    res = {"ok": True, "boltz_ok": True, "smiles": can_smi, "boltz_elapsed_s": round(per_mol_s, 1)}
    try:
        res["ipsae"] = float(ligand_ipsae(pred, cid, n_atoms, seq_len))
    except Exception as e:
        res["ipsae"] = None
        res["ipsae_err"] = str(e)[:120]
    try:
        res["iptm"] = float(json.loads((pred / f"confidence_{cid}_model_0.json").read_text())["iptm"])
    except Exception:
        res["iptm"] = None
    try:
        aff = json.loads((pred / f"affinity_{cid}.json").read_text())
        res["aff_prob"] = float(aff.get("affinity_probability_binary"))
        res["aff_val"] = float(aff.get("affinity_pred_value"))
    except Exception:
        res["aff_prob"] = None
        res["aff_val"] = None
    if do_3d:
        res.update(check_boltz2_pdb_geometry_clash(pred / f"{cid}_model_0.pdb", can_smi))
    return res


def score_boltz_batch(items: list[tuple[str, str]], target: str, work_dir: Path, do_3d: bool = True, batch_idx: int = 0) -> dict[str, dict]:
    """Run Boltz-2 ONCE on a directory of YAMLs so the RTX 4080 stays continuously saturated."""
    pocket = get_pocket_json(target)
    seq = pocket["protein_sequence"]
    batch_dir = work_dir / f"batch_{batch_idx:03d}"
    yaml_dir = batch_dir / "yamls"
    out_dir = batch_dir / "out"
    if batch_dir.exists():
        shutil.rmtree(batch_dir, ignore_errors=True)
    yaml_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    meta = {}
    results = {}
    for idx, (orig_smi, lbl) in enumerate(items):
        mol = Chem.MolFromSmiles(orig_smi)
        if mol is None:
            results[orig_smi] = {"ok": False, "boltz_ok": False, "err": "bad_smiles"}
            continue
        can_smi = Chem.MolToSmiles(mol, canonical=True)
        cid = f"c{batch_idx:02d}_{idx:03d}"
        meta[cid] = (orig_smi, can_smi, mol.GetNumHeavyAtoms(), lbl)
        (yaml_dir / f"{cid}.yaml").write_text(json.dumps({
            "version": 1,
            "sequences": [
                {"protein": {"id": "A", "sequence": seq, "msa": "empty"}},
                {"ligand": {"id": "B", "smiles": can_smi}},
            ],
            "properties": [{"affinity": {"binder": "B"}}],
        }))

    if not meta:
        shutil.rmtree(batch_dir, ignore_errors=True)
        return results

    cmd = [
        str(BOLTZ_PY), str(BOLTZ_READOUT), "predict", str(yaml_dir),
        "--cache", str(BOLTZ_CACHE), "--out_dir", str(out_dir),
        "--accelerator", "gpu", "--model", "boltz2",
        "--recycling_steps", "0", "--sampling_steps", "25", "--diffusion_samples", "1",
        "--sampling_steps_affinity", "25", "--diffusion_samples_affinity", "1",
        "--seed", "17", "--no_kernels", "--output_format", "pdb",
        "--preprocessing-threads", "8", "--num_workers", "2", "--write_full_pae",
    ]
    print(f"  [mypc Boltz2 BATCH {batch_idx}] Launching {len(meta)} unique mols for {target} on RTX 4080...", flush=True)
    t0 = time.time()
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=max(900, 60 * len(meta)))
    elapsed = time.time() - t0
    per_mol = elapsed / max(1, len(meta))
    print(f"  [mypc Boltz2 BATCH {batch_idx}] Finished {len(meta)} mols in {elapsed:.1f}s ({per_mol:.1f}s/mol, rc={proc.returncode})", flush=True)
    if proc.returncode != 0:
        print(f"  [mypc Boltz2 BATCH {batch_idx} STDERR] {proc.stderr[-600:]}", flush=True)

    pred_roots = list(out_dir.glob("boltz_results_*/predictions"))
    pred_root = pred_roots[0] if pred_roots else None

    missing = []
    for cid, (orig_smi, can_smi, n_atoms, lbl) in meta.items():
        pred = (pred_root / cid) if (pred_root is not None and (pred_root / cid).is_dir()) else None
        if pred is not None and (pred / f"affinity_{cid}.json").exists():
            results[orig_smi] = parse_boltz_pred(pred, cid, can_smi, n_atoms, len(seq), per_mol, do_3d)
        else:
            missing.append((orig_smi, can_smi, n_atoms, lbl))

    shutil.rmtree(batch_dir, ignore_errors=True)

    # Single-molecule fallback ONLY for any failed/missing item in the batch
    for m_idx, (orig_smi, can_smi, n_atoms, lbl) in enumerate(missing):
        print(f"  [mypc Boltz2 retry] {lbl} ({can_smi[:40]})...", flush=True)
        cdir = work_dir / f"retry_{batch_idx}_{m_idx}"
        cdir.mkdir(parents=True, exist_ok=True)
        cid = f"r_{batch_idx}_{m_idx}"
        yp = cdir / f"{cid}.yaml"
        yp.write_text(json.dumps({
            "version": 1,
            "sequences": [
                {"protein": {"id": "A", "sequence": seq, "msa": "empty"}},
                {"ligand": {"id": "B", "smiles": can_smi}},
            ],
            "properties": [{"affinity": {"binder": "B"}}],
        }))
        rcmd = [
            str(BOLTZ_PY), str(BOLTZ_READOUT), "predict", str(yp),
            "--cache", str(BOLTZ_CACHE), "--out_dir", str(cdir),
            "--accelerator", "gpu", "--model", "boltz2",
            "--recycling_steps", "0", "--sampling_steps", "25", "--diffusion_samples", "1",
            "--sampling_steps_affinity", "25", "--diffusion_samples_affinity", "1",
            "--seed", "17", "--no_kernels", "--output_format", "pdb",
            "--num_workers", "0", "--write_full_pae",
        ]
        rt0 = time.time()
        rproc = subprocess.run(rcmd, capture_output=True, text=True, timeout=600)
        preds = list(cdir.glob(f"boltz_results_*/predictions/{cid}"))
        if len(preds) == 1 and (preds[0] / f"affinity_{cid}.json").exists():
            results[orig_smi] = parse_boltz_pred(preds[0], cid, can_smi, n_atoms, len(seq), time.time() - rt0, do_3d)
        else:
            results[orig_smi] = {"ok": False, "boltz_ok": False, "err": (rproc.stderr[-250:] or rproc.stdout[-250:]).strip()}
        shutil.rmtree(cdir, ignore_errors=True)

    return results


def run_protenix_contact_batch(target: str, smi_list: list[str], n_cycle: int = 4, seed: int = 17) -> dict[str, dict]:
    import torch
    from configs.configs_base import configs as configs_base
    from configs.configs_data import data_configs
    from configs.configs_inference import inference_configs
    from configs.configs_model_type import model_configs
    from protenix.config import parse_configs
    from protenix.data.inference.infer_dataloader import InferenceDataset
    from protenix.metrics import sample_confidence
    from protenix.utils.seed import seed_everything
    from protenix.utils.torch_utils import to_device
    from runner.inference import InferenceRunner, update_input_feature_dict

    pocket = get_pocket_json(target)
    seq = pocket["protein_sequence"]
    n_protein = len(seq)
    pocket_indices = [int(r["sequence_position"]) - 1 for r in pocket["residues"]]

    print(f"\n=== [mypc Protenix Base] {target}: loading model once for {len(smi_list)} unique molecules ===", flush=True)
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as tf:
        dummy_path = tf.name
        json.dump([{"name": "init", "sequences": [{"proteinChain": {"sequence": seq, "count": 1}}]}], tf)
    try:
        configs = {**configs_base, **{"data": data_configs}, **inference_configs}
        model_name = "protenix_base_default_v1.0.0"
        configs = parse_configs(configs=configs, fill_required_with_null=True)
        configs.update(model_configs[model_name])
        configs.model_name = model_name
        configs.input_json_path = dummy_path
        configs.dump_dir = "/tmp/protenix_mypc_out"
        configs.use_msa = False
        configs.use_template = False
        configs.use_rna_msa = False
        configs.sample_diffusion.N_sample = 1
        configs.model.N_cycle = n_cycle
        configs.need_atom_confidence = False
        configs.load_strict = True
        configs.dtype = "bf16"
        configs.enable_tf32 = True
        configs.enable_diffusion_shared_vars_cache = True
        configs.enable_efficient_fusion = True
        runner = InferenceRunner(configs)
        runner.model.eval()
        device = runner.device
    finally:
        if os.path.exists(dummy_path):
            os.remove(dummy_path)

    bin_params = {"min_bin": 2.3125, "max_bin": 21.6875, "no_bins": 64, "distance_threshold": 8.0}
    pidx = torch.tensor(pocket_indices, dtype=torch.long, device=device)
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16

    entries = [
        {"name": f"px_{i}", "sequences": [
            {"proteinChain": {"sequence": seq, "count": 1}},
            {"ligand": {"ligand": smi, "count": 1}},
        ]}
        for i, smi in enumerate(smi_list)
    ]
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as tf:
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
    ap.add_argument("--skip-protenix", action="store_true")
    ap.add_argument("--boltz-batch-size", type=int, default=40)
    args = ap.parse_args()

    out_p = Path(args.output_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    rows = json.loads(out_p.read_text()) if out_p.exists() else json.loads(Path(args.input_json).read_text())

    work_dir = ROOT / "work" / f"{out_p.stem}_{os.getpid()}"
    work_dir.mkdir(parents=True, exist_ok=True)

    # Identify unique SMILES that still need Boltz-2 scoring
    done_cache = {}
    todo_unique = []
    seen_todo = set()
    for row in rows:
        smi = row["smiles"]
        if row.get("boltz_ok") and row.get("ipsae") is not None and (args.boltz_only or row.get("geom_checked") is not None):
            done_cache[smi] = row
        elif smi not in seen_todo and smi not in done_cache:
            seen_todo.add(smi)
            todo_unique.append((smi, row.get("label", f"m_{len(todo_unique)}")))

    print(f"[mypc {args.target}] Total rows={len(rows)}, already_done={len(done_cache)}, unique_todo={len(todo_unique)}, batch_size={args.boltz_batch_size}", flush=True)

    # Score in large GPU-saturating batches
    for b_idx, start in enumerate(range(0, len(todo_unique), args.boltz_batch_size)):
        chunk = todo_unique[start : start + args.boltz_batch_size]
        batch_res = score_boltz_batch(chunk, args.target, work_dir, do_3d=(not args.boltz_only), batch_idx=b_idx)
        done_cache.update(batch_res)
        # Apply to all matching rows & write checkpoint atomically
        for row in rows:
            smi = row["smiles"]
            if smi in done_cache and not (row.get("boltz_ok") and row.get("ipsae") is not None and (args.boltz_only or row.get("geom_checked") is not None)):
                res = done_cache[smi]
                for k in ("ok", "boltz_ok", "ipsae", "iptm", "aff_prob", "aff_val", "boltz_elapsed_s", "err",
                          "pdb_exists", "geom_checked", "lig_sanitized", "max_bond_err_A", "n_internal_clashes",
                          "n_pl_clashes_lt2A", "n_pl_vdw_clashes", "min_pl_dist_A", "geom_clash_pass"):
                    if k in res:
                        row[k] = res[k]
        atomic_write(out_p, rows)
        ok_n = sum(1 for r in rows if r.get("boltz_ok"))
        valid_aff = [r["aff_val"] for r in rows if r.get("aff_val") is not None]
        best_aff = f"{min(valid_aff):.3f}" if valid_aff else "n/a"
        print(f"  [mypc {args.target} CHECKPOINT] {ok_n}/{len(rows)} rows scored, best AffV={best_aff}", flush=True)

    shutil.rmtree(work_dir, ignore_errors=True)

    if (not args.boltz_only) and (not args.skip_protenix):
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

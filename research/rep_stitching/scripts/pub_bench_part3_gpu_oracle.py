"""Publication Benchmark Part 3 (GPU): Real Boltz-2 + 3D PDB Pose Geometry/Clash Sanity Check + Real Protenix Base Contact.

Works cleanly on gpuv100 (gpu32gb), gpua100, and gpul40s!
Features:
  - Per-target SMILES oracle cache (data/pub_oracle_cache/{target}.json) so identical (target, smiles)
    across arms or between single-model and multi-model (crystal_ref, top5_best_anchors, random_vae_prior)
    never waste GPU time twice!
  - Atomic checkpointing after every molecule; resumes seamlessly.
  - Runs 3D geometry & steric clash check (check_boltz2_pdb_geometry_clash) directly on every Boltz-2 .pdb pose
    before cleaning temporary files so /work3 stays tidy!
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
os.environ["PROTENIX_ROOT_DIR"] = "/work3/s224177/overnight_20261217/scoring/cache/protenix"

sys.path.insert(0, "/work3/s224177/stitching_mol_20261219/scripts")
sys.path.insert(0, "/work3/s224177/overnight_20261217/scoring")

import numpy as np
from rdkit import Chem, RDLogger, rdBase
from rdkit.Chem import AllChem
from archive_code.ip_score import ligand_ipsae

from pub_bench_bridges import check_boltz2_pdb_geometry_clash

RDLogger.DisableLog("rdApp.*")
ROOT = Path("/work3/s224177/stitching_mol_20261219")
SCORING = Path("/work3/s224177/overnight_20261217/scoring")
FIXTURES = SCORING / "fixtures"
BOLTZ_PY = SCORING / "envs/boltz/bin/python"
BOLTZ_READOUT = SCORING / "boltz_fixed_readout.py"
BOLTZ_CACHE = SCORING / "cache/boltz"

CURRENT_SEED = 17
_orig_embed = AllChem.EmbedMolecule


def _seeded_embed(mol, *args, **kwargs):
    kwargs["randomSeed"] = CURRENT_SEED + int(bool(kwargs.get("useRandomCoords", False)))
    return _orig_embed(mol, *args, **kwargs)


def score_one_boltz_with_3d_check(label: str, smiles: str, target: str, work_dir: Path):
    pocket = json.loads((FIXTURES / target / "pocket.json").read_text())
    seq = pocket["protein_sequence"]
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return {"boltz_ok": False, "err": "bad_smiles"}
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
        return {"boltz_ok": False, "err": "timeout"}

    preds = list(case_dir.glob(f"boltz_results_*/predictions/{label}"))
    if len(preds) != 1:
        err_msg = (proc.stderr[-250:] or proc.stdout[-250:]).strip()
        shutil.rmtree(case_dir, ignore_errors=True)
        return {"boltz_ok": False, "err": err_msg}
    pred = preds[0]

    res = {"boltz_ok": True, "boltz_elapsed_s": round(time.time() - t0, 1)}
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

    # 3D geometry & protein-ligand clash sanity check on the generated Boltz-2 .pdb pose!
    pdbs = sorted(pred.glob("*.pdb"))
    if pdbs:
        g3d = check_boltz2_pdb_geometry_clash(pdbs[0], can_smi)
        res.update(g3d)
    else:
        res["geom_checked"] = False
        res["geom_clash_pass"] = False

    # Clean case_dir after extracting all metrics & 3D checks to save disk space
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
    pocket = json.loads((FIXTURES / target / "pocket.json").read_text())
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
    print(f"[{target}] Loaded Protenix Base ({run_dtype}) on {device} in {time.time()-t0:.1f}s for {len(smi_list)} unique SMILES", flush=True)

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
                    print(f"  [Protenix {target}] {i+1}/{len(smi_list)} done", flush=True)
    finally:
        if os.path.exists(json_path):
            os.remove(json_path)
        del runner
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return out_map


def atomic_write_json(path: Path, obj):
    tmp = path.with_suffix(f".tmp.{os.getpid()}.json")
    tmp.write_text(json.dumps(obj, indent=2) + "\n")
    tmp.replace(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["single", "multi"], required=True)
    ap.add_argument("--target", required=True)
    args = ap.parse_args()

    panel_p = ROOT / f"data/pub_panel_{args.mode}_{args.target}.json"
    out_p = ROOT / f"results/pub_part3_oracle_{args.mode}_{args.target}.json"
    cache_dir = ROOT / "data/pub_oracle_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_p = cache_dir / f"{args.mode}_{args.target}.json"

    rows = json.loads(out_p.read_text()) if out_p.exists() else json.loads(panel_p.read_text())
    cache = {}
    # Read-only seed from opposite mode cache if already completed (zero write race!)
    other_mode = "single" if args.mode == "multi" else "multi"
    other_cache_p = cache_dir / f"{other_mode}_{args.target}.json"
    if other_cache_p.exists():
        try:
            cache.update(json.loads(other_cache_p.read_text()))
        except Exception:
            pass
    if cache_p.exists():
        cache.update(json.loads(cache_p.read_text()))

    work_dir = ROOT / "data/boltz_work" / f"pub_{args.mode}_{args.target}_{os.getpid()}"
    work_dir.mkdir(parents=True, exist_ok=True)

    # 1) REAL Boltz-2 + 3D Geometry/Clash Check (deduplicated per unique SMILES!)
    n_hit_cache = 0
    for i, row in enumerate(rows, 1):
        smi = row["smiles"]
        if row.get("boltz_ok") and row.get("ipsae") is not None and row.get("geom_checked") is not None:
            continue
        if smi in cache and cache[smi].get("boltz_ok") and cache[smi].get("geom_checked") is not None:
            row.update({k: v for k, v in cache[smi].items() if not k.startswith("px_")})
            n_hit_cache += 1
        else:
            res = score_one_boltz_with_3d_check(row["label"], smi, args.target, work_dir)
            row.update(res)
            if res.get("boltz_ok"):
                cache.setdefault(smi, {}).update(res)
                atomic_write_json(cache_p, cache)
            print(
                f"[Boltz2+3D {args.mode}/{args.target} {i:2d}/{len(rows)}] {row['arm']:24s} | "
                f"ipSAE={row.get('ipsae')} AffV={row.get('aff_val')} pBind={row.get('aff_prob')} "
                f"3Dpass={row.get('geom_clash_pass')} clashes={row.get('n_pl_vdw_clashes')}",
                flush=True,
            )
        atomic_write_json(out_p, rows)

    shutil.rmtree(work_dir, ignore_errors=True)
    print(f"[{args.mode}/{args.target}] Boltz-2+3D done (cache hits={n_hit_cache})", flush=True)

    # 2) REAL Protenix Base Contact (deduplicated per unique SMILES!)
    need_px = []
    seen_px = set()
    for row in rows:
        smi = row["smiles"]
        if row.get("px_ok"):
            continue
        if smi in cache and cache[smi].get("px_ok"):
            row["px_ok"] = True
            row["px_contact"] = cache[smi]["px_contact"]
            row["px_contact_max"] = cache[smi]["px_contact_max"]
        elif smi not in seen_px:
            seen_px.add(smi)
            need_px.append(smi)

    if need_px:
        px_map = run_protenix_contact_batch(args.target, need_px, n_cycle=4, seed=17)
        for smi, pval in px_map.items():
            if pval.get("px_ok"):
                cache.setdefault(smi, {}).update(pval)
        atomic_write_json(cache_p, cache)
        for row in rows:
            smi = row["smiles"]
            if not row.get("px_ok") and smi in px_map:
                row.update(px_map[smi])

    atomic_write_json(out_p, rows)

    # Print summary per arm
    print(f"\n=== PUB PART 3 SUMMARY [{args.mode.upper()} | {args.target.upper()}] ===", flush=True)
    for arm in list(dict.fromkeys(r["arm"] for r in rows)):
        sub = [r for r in rows if r["arm"] == arm and r.get("boltz_ok")]
        if not sub:
            continue
        ips = [r["ipsae"] for r in sub if r.get("ipsae") is not None]
        av = [r["aff_val"] for r in sub if r.get("aff_val") is not None]
        ap = [r["aff_prob"] for r in sub if r.get("aff_prob") is not None]
        vn = [r["vina"] for r in sub if r.get("vina") is not None]
        cn = [r["cnn_score"] for r in sub if r.get("cnn_score") is not None]
        px = [r["px_contact"] for r in sub if r.get("px_contact") is not None]
        g3 = [1.0 if r.get("geom_clash_pass") else 0.0 for r in sub]
        print(
            f"  {arm:24s} (n={len(sub)}) | ipSAE={np.mean(ips):.3f} ({np.max(ips):.3f}) | "
            f"AffV={np.mean(av):+.3f} ({np.min(av):+.3f}) | pBind={np.mean(ap):.3f} | "
            f"Vina={np.mean(vn) if vn else 0:.2f} | CNNsc={np.mean(cn) if cn else 0:.3f} | "
            f"PX={np.mean(px) if px else 0:.3f} | 3Dpass={np.mean(g3)*100:.0f}%",
            flush=True,
        )


if __name__ == "__main__":
    main()

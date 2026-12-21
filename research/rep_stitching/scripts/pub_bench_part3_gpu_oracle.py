"""Publication Benchmark Part 3 (GPU): Batched Real Boltz-2 + 3D PDB Pose Geometry/Clash Check + Persistent Protenix Base Contact.

Works cleanly on gpuv100 (gpu32gb), gpua100, and gpul40s with high GPU utilization:
  - Prepares ALL uncached unique SMILES as .yaml files upfront on CPU and runs ONE single batched
    `boltz predict <yaml_dir>/` invocation (eliminating per-molecule Python + 2 GB weight reloads).
  - Supports a persistent loaded Protenix Base v1.0.0 runner (`load_protenix_runner`) so multi-target
    jobs load Protenix ONCE onto GPU instead of reloading per target.
  - Per-target SMILES oracle cache (`data/pub_oracle_cache/{mode}_{target}.json`) avoids duplicate GPU work.
"""
import argparse
import gc
import json
import os
import shutil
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
from rdkit import RDLogger, rdBase
from rdkit.Chem import AllChem

from eval_boltz2_candidates import score_boltz_batch

RDLogger.DisableLog("rdApp.*")
ROOT = Path("/work3/s224177/stitching_mol_20261219")
SCORING = Path("/work3/s224177/overnight_20261217/scoring")
FIXTURES = SCORING / "fixtures"

CURRENT_SEED = 17
_orig_embed = AllChem.EmbedMolecule


def _seeded_embed(mol, *args, **kwargs):
    kwargs["randomSeed"] = CURRENT_SEED + int(bool(kwargs.get("useRandomCoords", False)))
    return _orig_embed(mol, *args, **kwargs)


def score_one_boltz_with_3d_check(label: str, smiles: str, target: str, work_dir: Path):
    """Backward-compatible wrapper; prefers batched `score_boltz_batch` for multi-molecule runs."""
    return score_boltz_batch(
        [{"label": label, "smiles": smiles, "target": target}],
        work_dir,
        do_3d=True,
    )[0]


def load_protenix_runner(n_cycle: int = 4, seed: int = 17):
    """Load Protenix Base v1.0.0 ONCE onto GPU so callers can score many targets back-to-back."""
    import torch
    from runner.batch_inference import get_default_runner

    t0 = time.time()
    use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    run_dtype = "bf16" if use_bf16 else "fp16"
    runner = get_default_runner(
        seeds=[seed], n_cycle=n_cycle, n_step=1, n_sample=1,
        dtype=run_dtype, model_name="protenix_base_default_v1.0.0", use_msa=False,
    )
    runner.model.eval()
    device = next(runner.model.parameters()).device
    print(f"[Protenix] Loaded persistent Protenix Base ({run_dtype}) on {device} in {time.time()-t0:.1f}s", flush=True)
    return runner


def unload_protenix_runner(runner):
    import torch

    del runner
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def run_protenix_contact_batch(
    target: str,
    smi_list: list[str],
    n_cycle: int = 4,
    seed: int = 17,
    runner=None,
) -> dict:
    import torch
    from protenix.data.inference.infer_dataloader import InferenceDataset
    from protenix.model import sample_confidence
    from protenix.model.protenix import update_input_feature_dict
    from protenix.utils.seed import seed_everything
    from protenix.utils.torch_utils import to_device

    if not smi_list:
        return {}

    pocket = json.loads((FIXTURES / target / "pocket.json").read_text())
    seq = pocket["protein_sequence"]
    pocket_idx = torch.tensor([r["sequence_position"] - 1 for r in pocket["residues"]], dtype=torch.long)
    n_protein = len(seq)

    own_runner = runner is None
    if own_runner:
        runner = load_protenix_runner(n_cycle=n_cycle, seed=seed)

    use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    dtype = torch.bfloat16 if use_bf16 else torch.float16
    device = next(runner.model.parameters()).device
    bin_params = sample_confidence.get_bin_params(runner.model.configs.loss.distogram)
    pidx = pocket_idx.to(device)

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
        if own_runner:
            unload_protenix_runner(runner)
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
    other_mode = "single" if args.mode == "multi" else "multi"
    other_cache_p = cache_dir / f"{other_mode}_{args.target}.json"
    if other_cache_p.exists():
        try:
            cache.update(json.loads(other_cache_p.read_text()))
        except Exception:
            pass
    if cache_p.exists():
        cache.update(json.loads(cache_p.read_text()))

    # 1) REAL Boltz-2 + 3D Geometry/Clash Check — SINGLE batched `boltz predict <yaml_dir>/` over ALL uncached unique SMILES!
    n_hit_cache = 0
    todo_smiles = []
    seen_todo = set()
    for row in rows:
        smi = row["smiles"]
        if row.get("boltz_ok") and row.get("ipsae") is not None and row.get("geom_checked") is not None:
            continue
        if smi in cache and cache[smi].get("boltz_ok") and cache[smi].get("geom_checked") is not None:
            row.update({k: v for k, v in cache[smi].items() if not k.startswith("px_")})
            n_hit_cache += 1
        elif smi not in seen_todo:
            seen_todo.add(smi)
            todo_smiles.append((row["label"], smi))

    if todo_smiles:
        work_dir = ROOT / "data/boltz_work" / f"pub_{args.mode}_{args.target}_{os.getpid()}"
        work_dir.mkdir(parents=True, exist_ok=True)
        try:
            todo_items = [{"label": lbl, "smiles": smi, "target": args.target} for lbl, smi in todo_smiles]
            batch_res = score_boltz_batch(
                todo_items,
                work_dir,
                seed=17,
                recycling_steps=0,
                sampling_steps=25,
                sampling_steps_affinity=25,
                preprocessing_threads=4,
                num_workers=2,
                do_3d=True,
            )
            res_by_smi = {}
            for (_, orig_smi), res in zip(todo_smiles, batch_res):
                clean_res = {k: v for k, v in res.items() if k not in ("label", "target", "smiles")}
                res_by_smi[orig_smi] = clean_res
                if clean_res.get("boltz_ok"):
                    cache.setdefault(orig_smi, {}).update(clean_res)
            atomic_write_json(cache_p, cache)
            for row in rows:
                smi = row["smiles"]
                if smi in res_by_smi and not (row.get("boltz_ok") and row.get("ipsae") is not None and row.get("geom_checked") is not None):
                    row.update(res_by_smi[smi])
        finally:
            shutil.rmtree(work_dir, ignore_errors=True)

    atomic_write_json(out_p, rows)
    print(f"[{args.mode}/{args.target}] Batched Boltz-2+3D done (new={len(todo_smiles)}, cache hits={n_hit_cache})", flush=True)

    # 2) REAL Protenix Base Contact (deduplicated per unique SMILES, single model load)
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

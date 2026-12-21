"""Full GPU Oracle Evaluator: Batched REAL Boltz-2 (ipSAE, ipTM, AffP, AffV) + Persistent Protenix Base v1.0.0 Contact Probability.

Prepares all Boltz-2 .yaml inputs upfront and runs ONE single batched `boltz predict <yaml_dir>/`
call for all uncached molecules, then loads Protenix Base v1.0.0 ONCE to score all molecules back-to-back.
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
FIXTURES = Path("/work3/s224177/overnight_20261217/scoring/fixtures")

CURRENT_SEED = 17
_orig_embed = AllChem.EmbedMolecule


def _seeded_embed(mol, *args, **kwargs):
    kwargs["randomSeed"] = CURRENT_SEED + int(bool(kwargs.get("useRandomCoords", False)))
    return _orig_embed(mol, *args, **kwargs)


def run_protenix_contact(target: str, rows: list, out_path: Path, n_cycle: int = 4, seed: int = 17):
    import torch
    from protenix.data.inference.infer_dataloader import InferenceDataset
    from protenix.model import sample_confidence
    from protenix.model.protenix import update_input_feature_dict
    from protenix.utils.seed import seed_everything
    from protenix.utils.torch_utils import to_device
    from runner.batch_inference import get_default_runner

    todo_indices = [i for i, r in enumerate(rows) if not r.get("px_ok")]
    if not todo_indices:
        return

    t0 = time.time()
    pocket = json.loads((FIXTURES / target / "pocket.json").read_text())
    seq = pocket["protein_sequence"]
    pocket_idx = torch.tensor([r["sequence_position"] - 1 for r in pocket["residues"]], dtype=torch.long)
    n_protein = len(seq)

    run_dtype = "bf16" if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else "fp16"
    runner = get_default_runner(
        seeds=[seed], n_cycle=n_cycle, n_step=1, n_sample=1,
        dtype=run_dtype, model_name="protenix_base_default_v1.0.0", use_msa=False,
    )
    runner.model.eval()
    device = next(runner.model.parameters()).device
    dtype = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else torch.float16
    bin_params = sample_confidence.get_bin_params(runner.model.configs.loss.distogram)
    pidx = pocket_idx.to(device)
    print(f"[{target}] Loaded Protenix Base v1.0.0 on {device} in {time.time() - t0:.1f}s ({len(todo_indices)} todo)", flush=True)

    entries = [
        {
            "name": rows[i]["label"],
            "sequences": [
                {"proteinChain": {"sequence": seq, "count": 1}},
                {"ligand": {"ligand": rows[i]["smiles"], "count": 1}},
            ],
        }
        for i in todo_indices
    ]

    global CURRENT_SEED
    CURRENT_SEED = seed
    with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as tf:
        json_path = tf.name
        json.dump(entries, tf)

    try:
        runner.configs.input_json_path = json_path
        runner.configs.seeds = [seed]
        dataset = InferenceDataset(runner.configs)

        with patch.object(AllChem, "EmbedMolecule", _seeded_embed):
            for k, row_i in enumerate(todo_indices):
                row = rows[row_i]
                seed_everything(seed, deterministic=False)
                rdBase.SeedRandomNumberGenerator(seed)
                try:
                    data, _, err = dataset[k]
                    if err:
                        row["px_ok"] = False
                        continue
                    feat = to_device(data["input_feature_dict"], device)
                    feat = runner.model.relative_position_encoding.generate_relp(feat)
                    feat = update_input_feature_dict(feat)
                    n_tok = int(feat["residue_index"].shape[-1])
                    if n_tok <= n_protein:
                        row["px_ok"] = False
                        continue
                    with torch.no_grad(), torch.amp.autocast("cuda", dtype=dtype):
                        _, _, z = runner.model.get_pairformer_output(
                            input_feature_dict=feat, N_cycle=n_cycle, inplace_safe=True,
                        )
                        dist_logits = runner.model.distogram_head(z)
                        p_cont = sample_confidence.compute_contact_prob(dist_logits.float(), **bin_params)
                    lig_idx = torch.arange(n_protein, n_tok, device=device)
                    c_pl = p_cont[pidx][:, lig_idx]
                    row["px_ok"] = True
                    row["px_contact"] = round(float(c_pl.mean().item()), 4)
                    row["px_contact_max"] = round(float(c_pl.max().item()), 4)
                except Exception as e:
                    row["px_ok"] = False
                    row["px_err"] = str(e)[:200]
                if (k + 1) % 10 == 0 or k + 1 == len(todo_indices):
                    out_path.write_text(json.dumps(rows, indent=2) + "\n")
                    print(f"  [Protenix {target}] {k+1}/{len(todo_indices)} done", flush=True)
    finally:
        if os.path.exists(json_path):
            os.remove(json_path)
        del runner
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", required=True)
    ap.add_argument("--input-json", required=True)
    ap.add_argument("--output-json", required=True)
    ap.add_argument("--seed", type=int, default=17)
    ap.add_argument("--recycling-steps", type=int, default=0)
    ap.add_argument("--sampling-steps", type=int, default=25)
    ap.add_argument("--affinity-mw-correction", action="store_true")
    args = ap.parse_args()

    out_path = Path(args.output_json)
    if out_path.exists():
        rows = json.loads(out_path.read_text())
        print(f"Resuming {out_path} ({len(rows)} rows)", flush=True)
    else:
        rows = json.loads(Path(args.input_json).read_text())

    work_dir = ROOT / "data" / "boltz_work" / f"{out_path.stem}_{os.getpid()}"
    work_dir.mkdir(parents=True, exist_ok=True)

    # 1) REAL Boltz-2 — single batched `boltz predict <yaml_dir>/` across ALL remaining molecules!
    todo_idx = [i for i, r in enumerate(rows) if not (r.get("boltz_ok") and r.get("ipsae") is not None)]
    if todo_idx:
        todo_items = [
            {"label": rows[i]["label"], "smiles": rows[i]["smiles"], "target": args.target}
            for i in todo_idx
        ]
        batch_res = score_boltz_batch(
            todo_items,
            work_dir,
            seed=args.seed,
            recycling_steps=args.recycling_steps,
            sampling_steps=args.sampling_steps,
            sampling_steps_affinity=args.sampling_steps,
            affinity_mw_correction=args.affinity_mw_correction,
            preprocessing_threads=4,
            num_workers=2,
            do_3d=False,
        )
        for i, res in zip(todo_idx, batch_res):
            row = rows[i]
            row["boltz_ok"] = res.get("ok", False)
            row["ipsae"] = res.get("ipsae")
            row["iptm"] = res.get("iptm")
            row["aff_prob"] = res.get("aff_prob")
            row["aff_val"] = res.get("aff_val")
            row["boltz_elapsed_s"] = res.get("elapsed_s")
            print(
                f"[Boltz2 {args.target} {i+1}/{len(rows)}] {row.get('arm', '?'):26s} | ipsae={row['ipsae']} "
                f"aff_val={row['aff_val']} aff_prob={row['aff_prob']}",
                flush=True,
            )
        out_path.write_text(json.dumps(rows, indent=2) + "\n")

    # 2) REAL Protenix Base v1.0.0 Contact Probability (single model load)
    run_protenix_contact(args.target, rows, out_path, n_cycle=4, seed=args.seed)

    # Print final summary table
    arms = list(dict.fromkeys(r["arm"] for r in rows))
    print(f"\n=== FINAL FULL ORACLE SUMMARY ({args.target.upper()}) ===", flush=True)
    for arm in arms:
        sub = [r for r in rows if r["arm"] == arm and r.get("boltz_ok")]
        ips = [r["ipsae"] for r in sub if r.get("ipsae") is not None]
        av = [r["aff_val"] for r in sub if r.get("aff_val") is not None]
        ap_v = [r["aff_prob"] for r in sub if r.get("aff_prob") is not None]
        vn = [r["vina"] for r in sub if r.get("vina") is not None]
        cn = [r["cnn_score"] for r in sub if r.get("cnn_score") is not None]
        px = [r["px_contact"] for r in sub if r.get("px_contact") is not None]
        qd = [r["qed"] for r in sub if r.get("qed") is not None]
        sa = [r["sa"] for r in sub if r.get("sa") is not None]
        print(
            f"  {arm:26s} (n={len(sub)}) | ipSAE={np.mean(ips):.3f} ({np.max(ips):.3f}) | "
            f"AffV={np.mean(av):+.3f} ({np.min(av):+.3f}) | AffP={np.mean(ap_v):.3f} | "
            f"Vina={np.mean(vn):.2f} | CNNsc={np.mean(cn):.3f} | PXcon={np.mean(px) if px else 0:.3f} | "
            f"QED={np.mean(qd):.3f} | SA={np.mean(sa):.2f}",
            flush=True,
        )


if __name__ == "__main__":
    main()

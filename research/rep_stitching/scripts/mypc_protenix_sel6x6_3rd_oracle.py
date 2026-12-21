"""Phase 14B — Independent 3rd-Oracle Protenix Base v1.0.0 6x6 Champion Cross-Target Selectivity Matrix:
Evaluates the exact 6x6 (36-complex) cross-target selectivity matrix of our 6 flagship champions
(matching Phase 11E High-Fidelity Boltz-2 selectivity) on strictly held-out Protenix Base v1.0.0
contact probability (`px_contact`, `px_contact_max`), computing exact 720-permutation p-values!
"""
import argparse, gc, itertools, json, os, statistics, sys, tempfile, time
from pathlib import Path
from unittest.mock import patch

OFFICIAL_PX = Path("/opt/bachelor-latent-study-20261217/official-px")
os.environ["LAYERNORM_TYPE"] = "torch"
os.environ["FUSED_DROPOUT_RESIDUAL"] = "False"
os.environ["PROTENIX_ROOT_DIR"] = str(OFFICIAL_PX)

sys.path.insert(0, str(OFFICIAL_PX / "feature-deps"))
sys.path.insert(0, "/opt/rep_stitching_20261220")

import torch
from rdkit import RDLogger, rdBase
from rdkit.Chem import AllChem

from protenix.data.inference.infer_dataloader import InferenceDataset
from protenix.model import sample_confidence
from protenix.model.protenix import update_input_feature_dict
from protenix.utils.seed import seed_everything
from protenix.utils.torch_utils import to_device

from mypc_gpu_oracle_worker import atomic_write, get_pocket_json
from mypc_protenix_3rd_oracle_6p import load_protenix_base

RDLogger.DisableLog("rdApp.*")
STD6 = ["brd4", "2p15", "3zme", "4zzn", "2iok", "3a2i"]

CURRENT_SEED = 17
_orig_embed = AllChem.EmbedMolecule


def _seeded_embed(mol, *args, **kwargs):
    kwargs["randomSeed"] = CURRENT_SEED + int(bool(kwargs.get("useRandomCoords", False)))
    return _orig_embed(mol, *args, **kwargs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--panel-json", required=True)
    ap.add_argument("--output-json", required=True)
    ap.add_argument("--n-cycle", type=int, default=4)
    ap.add_argument("--seed", type=int, default=17)
    args = ap.parse_args()

    t0 = time.time()
    out_p = Path(args.output_json)
    rows = json.loads(Path(args.panel_json).read_text())

    model, config, device, dtype = load_protenix_base(n_cycle=args.n_cycle, seed=args.seed)
    bin_params = sample_confidence.get_bin_params(model.configs.loss.distogram)
    global CURRENT_SEED
    CURRENT_SEED = args.seed

    by_tgt = {t: [r for r in rows if r["target"].lower() == t] for t in STD6}
    try:
        for tgt in STD6:
            trows = by_tgt[tgt]
            pocket = get_pocket_json(tgt)
            seq = pocket["protein_sequence"]
            pidx = torch.tensor([r["sequence_position"] - 1 for r in pocket["residues"]], dtype=torch.long, device=device)
            n_protein = len(seq)

            entries = [
                {"name": f"sel_{tgt}_{i}", "sequences": [{"proteinChain": {"sequence": seq, "count": 1}}, {"ligand": {"ligand": r["smiles"], "count": 1}}]}
                for i, r in enumerate(trows)
            ]
            with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as tf:
                json_path = tf.name
                json.dump(entries, tf)

            try:
                config.input_json_path = json_path
                config.seeds = [args.seed]
                dataset = InferenceDataset(config)
                with patch.object(AllChem, "EmbedMolecule", _seeded_embed):
                    for i, r in enumerate(trows):
                        seed_everything(args.seed, deterministic=False)
                        rdBase.SeedRandomNumberGenerator(args.seed)
                        try:
                            data, _, err = dataset[i]
                            if err:
                                r.update({"px_ok": False, "px_err": str(err)[:120]})
                                continue
                            feat = to_device(data["input_feature_dict"], device)
                            feat = model.relative_position_encoding.generate_relp(feat)
                            feat = update_input_feature_dict(feat)
                            n_tok = int(feat["residue_index"].shape[-1])
                            with torch.no_grad(), torch.amp.autocast("cuda", dtype=dtype):
                                _, _, z = model.get_pairformer_output(input_feature_dict=feat, N_cycle=args.n_cycle, inplace_safe=True)
                                dist_logits = model.distogram_head(z)
                                p_cont = sample_confidence.compute_contact_prob(dist_logits.float(), **bin_params)
                            lig_idx = torch.arange(n_protein, n_tok, device=device)
                            c_pl = p_cont[pidx][:, lig_idx]
                            r.update({
                                "px_ok": True,
                                "px_contact": round(float(c_pl.mean().item()), 4),
                                "px_contact_max": round(float(c_pl.max().item()), 4),
                            })
                        except Exception as e:
                            r.update({"px_ok": False, "px_err": str(e)[:150]})
            finally:
                if os.path.exists(json_path):
                    os.remove(json_path)
            print(f"[Sel6x6 Protenix {tgt.upper()}] 6/6 done", flush=True)
    finally:
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Compute exact 720-permutation selectivity statistics (raw AND target-z-scored, since pockets have different baselines!)
    summary = {}
    for metric in ("px_contact", "px_contact_max"):
        mat = [[ [r for r in rows if r["designed_for"].lower() == dt and r["target"].lower() == et][0][metric] for et in STD6] for dt in STD6]
        on_v = [mat[i][i] for i in range(6)]
        off_v = [mat[i][j] for i in range(6) for j in range(6) if i != j]
        obs = sum(on_v)
        p720 = sum(1 for perm in itertools.permutations(range(6)) if sum(mat[i][perm[i]] for i in range(6)) >= obs - 1e-12) / 720.0
        # Also column-normalized (z-scored per evaluated pocket) to remove pocket-size baseline differences!
        mat_z = [[0.0] * 6 for _ in range(6)]
        for j in range(6):
            col = [mat[i][j] for i in range(6)]
            mu = statistics.mean(col)
            sd = statistics.stdev(col) or 1.0
            for i in range(6):
                mat_z[i][j] = (mat[i][j] - mu) / sd
        on_z = [mat_z[i][i] for i in range(6)]
        off_z = [mat_z[i][j] for i in range(6) for j in range(6) if i != j]
        obs_z = sum(on_z)
        p720_z = sum(1 for perm in itertools.permutations(range(6)) if sum(mat_z[i][perm[i]] for i in range(6)) >= obs_z - 1e-12) / 720.0
        summary[metric] = {
            "on_mean": round(statistics.mean(on_v), 4),
            "off_mean": round(statistics.mean(off_v), 4),
            "delta": round(statistics.mean(on_v) - statistics.mean(off_v), 4),
            "exact_720_perm_p": round(p720, 4),
            "col_z_on_mean": round(statistics.mean(on_z), 3),
            "col_z_off_mean": round(statistics.mean(off_z), 3),
            "col_z_exact_720_perm_p": round(p720_z, 4),
        }

    atomic_write(out_p, {"summary": summary, "rows": rows, "elapsed_s": round(time.time() - t0, 1)})
    print("\n=== PROTENIX BASE 3RD-ORACLE 6x6 SELECTIVITY SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)
    print(f"SAVED {out_p} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()

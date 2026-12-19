"""Extract multi-view pocket-conditioned Protenix Base v1.0.0 embeddings + noise-repeat conformers."""
import argparse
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

import numpy as np
import torch
from rdkit import RDLogger, rdBase
from rdkit.Chem import AllChem

from protenix.data.inference.infer_dataloader import InferenceDataset
from protenix.model import sample_confidence
from protenix.model.protenix import update_input_feature_dict
from protenix.utils.seed import seed_everything
from protenix.utils.torch_utils import to_device
from runner.batch_inference import get_default_runner

RDLogger.DisableLog("rdApp.*")

ROOT = Path("/work3/s224177/stitching_mol_20261219")
FIXTURES = Path("/work3/s224177/overnight_20261217/scoring/fixtures")

CURRENT_SEED = 17
_orig_embed = AllChem.EmbedMolecule


def _seeded_embed(mol, *args, **kwargs):
    kwargs["randomSeed"] = CURRENT_SEED + int(bool(kwargs.get("useRandomCoords", False)))
    return _orig_embed(mol, *args, **kwargs)


def extract_for_entries(runner, entries, pocket_idx_list, n_protein, n_cycle, seed, label_prefix, out_npz: Path | None = None, ckpt_every: int = 100):
    global CURRENT_SEED
    CURRENT_SEED = seed
    t0 = time.time()

    with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as tf:
        json_path = tf.name
        json.dump(entries, tf)

    try:
        runner.configs.input_json_path = json_path
        runner.configs.seeds = [seed]
        dataset = InferenceDataset(runner.configs)

        pocket_idx = torch.tensor(pocket_idx_list, dtype=torch.long)
        n = len(entries)
        P_p = len(pocket_idx_list)
        out = None
        done_mask = np.zeros(n, dtype=bool)
        if out_npz is not None and out_npz.exists():
            prev = np.load(out_npz)
            if len(prev["ok"]) == n:
                out = {k: prev[k].copy() for k in prev.files}
                done_mask = out["ok"].astype(bool).copy()
                print(f"[{label_prefix}] Resuming from {out_npz}: {int(done_mask.sum())}/{n} already ok", flush=True)

        bin_params = sample_confidence.get_bin_params(runner.model.configs.loss.distogram)
        device = next(runner.model.parameters()).device
        dtype = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else torch.float16

        n_new = 0
        with patch.object(AllChem, "EmbedMolecule", _seeded_embed):
            for i in range(n):
                if done_mask[i]:
                    continue
                seed_everything(seed, deterministic=False)
                rdBase.SeedRandomNumberGenerator(seed)
                try:
                    data, _, err = dataset[i]
                    if err:
                        continue
                    feat = to_device(data["input_feature_dict"], device)
                    feat = runner.model.relative_position_encoding.generate_relp(feat)
                    feat = update_input_feature_dict(feat)
                    n_tok = int(feat["residue_index"].shape[-1])
                    if n_tok <= n_protein:
                        continue
                    with torch.no_grad(), torch.amp.autocast("cuda", dtype=dtype):
                        s_inputs, s, z = runner.model.get_pairformer_output(
                            input_feature_dict=feat,
                            N_cycle=n_cycle,
                            inplace_safe=True,
                            chunk_size=None,
                            mc_dropout=False,
                        )
                        dist_logits = runner.model.distogram_head(z)
                    with torch.no_grad():
                        cprobs = sample_confidence.compute_contact_prob(
                            distogram_logits=dist_logits.float(), **bin_params
                        )  # [N_tok, N_tok]

                    # Squeeze leading batch dims if present
                    if s.ndim == 3:
                        s = s[0]
                    if s_inputs.ndim == 3:
                        s_inputs = s_inputs[0]
                    if z.ndim == 4:
                        z = z[0]
                    if cprobs.ndim == 3:
                        cprobs = cprobs[0]

                    pidx = pocket_idx.to(device)
                    # Pocket-ligand contact submatrix: [P_pocket, L]
                    sub_c = cprobs[pidx, n_protein:]
                    c_per_atom = sub_c.max(dim=0).values  # [L]
                    contact_prob = float(c_per_atom.mean().item())
                    loss_mat = -torch.log(sub_c.clamp_min(1e-8))
                    pocket_loss = float(0.5 * (loss_mat.min(dim=1).values.mean().item() + loss_mat.min().item()))
                    max_contact = float(sub_c.max().item())

                    # Ligand single representations [L, 384]
                    s_lig = s[n_protein:].float()
                    w_cw = torch.softmax(c_per_atom * 6.0, dim=0)
                    s_lig_cw = (w_cw[:, None] * s_lig).sum(dim=0)

                    # Pocket residue single representations [P_p, 384]
                    s_p = s[pidx].float()

                    # Cross-pair pocket x ligand [P_p, L, 128]
                    z_pl = z[pidx, n_protein:].float()
                    z_pl_mean = z_pl.mean(dim=1).reshape(-1)
                    z_pl_max = z_pl.max(dim=1).values.reshape(-1)

                    # Ligand self-pair [L, L, 128]
                    z_ll = z[n_protein:, n_protein:].float()
                    z_ll_mean = z_ll.mean(dim=(0, 1))
                    z_ll_max = z_ll.amax(dim=(0, 1))

                    # Input ligand features [L, c_inp]
                    si_lig = s_inputs[n_protein:].float()

                    if out is None:
                        c_s = int(s_lig.shape[-1])
                        c_z = int(z_pl.shape[-1])
                        c_inp = int(si_lig.shape[-1])
                        out = {
                            "s_lig_mean": np.zeros((n, c_s), dtype=np.float16),
                            "s_lig_max": np.zeros((n, c_s), dtype=np.float16),
                            "s_lig_std": np.zeros((n, c_s), dtype=np.float16),
                            "s_lig_cw": np.zeros((n, c_s), dtype=np.float16),
                            "s_pocket_flat": np.zeros((n, P_p * c_s), dtype=np.float16),
                            "s_pocket_mean": np.zeros((n, c_s), dtype=np.float16),
                            "z_pocket_lig_mean": np.zeros((n, P_p * c_z), dtype=np.float16),
                            "z_pocket_lig_max": np.zeros((n, P_p * c_z), dtype=np.float16),
                            "z_lig_self_mean": np.zeros((n, c_z), dtype=np.float16),
                            "z_lig_self_max": np.zeros((n, c_z), dtype=np.float16),
                            "s_inputs_lig_mean": np.zeros((n, c_inp), dtype=np.float16),
                            "s_inputs_lig_max": np.zeros((n, c_inp), dtype=np.float16),
                            "contact_prob": np.full(n, np.nan, dtype=np.float32),
                            "pocket_loss": np.full(n, np.nan, dtype=np.float32),
                            "max_contact": np.full(n, np.nan, dtype=np.float32),
                            "ok": np.zeros(n, dtype=np.bool_),
                        }
                        print(f"[{label_prefix}] inferred dims c_s={c_s} c_z={c_z} c_inp={c_inp}", flush=True)

                    out["s_lig_mean"][i] = s_lig.mean(dim=0).cpu().numpy().astype(np.float16)
                    out["s_lig_max"][i] = s_lig.max(dim=0).values.cpu().numpy().astype(np.float16)
                    out["s_lig_std"][i] = (
                        s_lig.std(dim=0, unbiased=False).cpu().numpy().astype(np.float16)
                        if s_lig.shape[0] > 1
                        else np.zeros(s_lig.shape[-1], dtype=np.float16)
                    )
                    out["s_lig_cw"][i] = s_lig_cw.cpu().numpy().astype(np.float16)
                    out["s_pocket_flat"][i] = s_p.reshape(-1).cpu().numpy().astype(np.float16)
                    out["s_pocket_mean"][i] = s_p.mean(dim=0).cpu().numpy().astype(np.float16)
                    out["z_pocket_lig_mean"][i] = z_pl_mean.cpu().numpy().astype(np.float16)
                    out["z_pocket_lig_max"][i] = z_pl_max.cpu().numpy().astype(np.float16)
                    out["z_lig_self_mean"][i] = z_ll_mean.cpu().numpy().astype(np.float16)
                    out["z_lig_self_max"][i] = z_ll_max.cpu().numpy().astype(np.float16)
                    out["s_inputs_lig_mean"][i] = si_lig.mean(dim=0).cpu().numpy().astype(np.float16)
                    out["s_inputs_lig_max"][i] = si_lig.max(dim=0).values.cpu().numpy().astype(np.float16)
                    out["contact_prob"][i] = contact_prob
                    out["pocket_loss"][i] = pocket_loss
                    out["max_contact"][i] = max_contact
                    out["ok"][i] = True
                    n_new += 1
                except Exception as e:
                    if i < 5:
                        print(f"[{label_prefix}] item {i} error: {e}", flush=True)
                    if i == 0:
                        raise
                    continue

                if out_npz is not None and out is not None and ((i + 1) % ckpt_every == 0 or (i + 1) == n):
                    tmp_p = out_npz.with_suffix(".tmp.npz")
                    np.savez(tmp_p, **out)
                    tmp_p.replace(out_npz)

                if (i + 1) in (5, 25, 100) or (i + 1) % 200 == 0 or (i + 1) == n:
                    dt = time.time() - t0
                    rate = max(n_new, 1) / max(dt, 1e-6)
                    rem = int((~done_mask[i + 1 :]).sum())
                    eta = rem / max(rate, 1e-6)
                    ok_c = out["contact_prob"][: i + 1][out["ok"][: i + 1]]
                    print(
                        f"[{label_prefix}] {i+1}/{n} ok={int(out['ok'][:i+1].sum())} "
                        f"mean_c={float(np.mean(ok_c)) if len(ok_c) else 0:.3f} "
                        f"max_c={float(np.max(ok_c)) if len(ok_c) else 0:.3f} "
                        f"rate={rate:.2f}/s eta={eta/60:.1f}m",
                        flush=True,
                    )
        return out
    finally:
        Path(json_path).unlink(missing_ok=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", default="brd4")
    ap.add_argument("--n-cycle", type=int, default=4)
    ap.add_argument("--n-noise", type=int, default=512)
    ap.add_argument("--model-name", default="protenix_base_default_v1.0.0")
    ap.add_argument("--out-prefix", default="protenix_base")
    args = ap.parse_args()

    t0 = time.time()
    pocket = json.loads((FIXTURES / args.target / "pocket.json").read_text())
    seq = pocket["protein_sequence"]
    pocket_idx = [r["sequence_position"] - 1 for r in pocket["residues"]]
    n_protein = len(seq)
    print(f"Target {args.target}: len={n_protein}, pocket_residues={len(pocket_idx)}, n_cycle={args.n_cycle}", flush=True)

    mols = json.loads((ROOT / "data" / "pilot1_molecules.json").read_text())
    refs = json.loads((ROOT / "data" / "reference_ligands.json").read_text())

    run_dtype = "bf16" if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else "fp16"
    runner = get_default_runner(
        seeds=[17],
        n_cycle=args.n_cycle,
        n_step=1,
        n_sample=1,
        dtype=run_dtype,
        model_name=args.model_name,
        use_msa=False,
    )
    runner.model.eval()
    dev = next(runner.model.parameters()).device
    print(f"Loaded {args.model_name} on {dev} in {time.time()-t0:.1f}s", flush=True)

    def make_entry(name, smi):
        return {
            "name": name,
            "sequences": [
                {"proteinChain": {"sequence": seq, "count": 1}},
                {"ligand": {"ligand": smi, "count": 1}},
            ],
        }

    main_entries = [make_entry(f"{args.target}_{m['idx']}", m["smiles"]) for m in mols]
    # Append reference crystal ligand strictly at end (test-only index = len(mols))
    has_ref = args.target in refs
    if has_ref:
        main_entries.append(make_entry(f"{args.target}_REF", refs[args.target]["smiles"]))

    main_npz = ROOT / "data" / f"{args.out_prefix}_{args.target}_main.npz"
    main_out = extract_for_entries(
        runner, main_entries, pocket_idx, n_protein, args.n_cycle, seed=17, label_prefix=f"{args.target}_main", out_npz=main_npz, ckpt_every=100
    )
    np.savez_compressed(main_npz, **main_out)
    print(f"Saved main features for {args.target} ({args.out_prefix})", flush=True)

    # Extract 2nd-conformer repeat on first n_noise anchors for exact empirical noise covariance Sigma_noise!
    noise_entries = [make_entry(f"{args.target}_nw_{m['idx']}", m["smiles"]) for m in mols[: args.n_noise]]
    noise_npz = ROOT / "data" / f"{args.out_prefix}_{args.target}_noise2.npz"
    noise_out = extract_for_entries(
        runner, noise_entries, pocket_idx, n_protein, args.n_cycle, seed=29, label_prefix=f"{args.target}_noise2", out_npz=noise_npz, ckpt_every=100
    )
    np.savez_compressed(noise_npz, **noise_out)
    print(f"Saved noise2 features for {args.target} ({args.out_prefix}) in {time.time()-t0:.1f}s total", flush=True)


if __name__ == "__main__":
    main()

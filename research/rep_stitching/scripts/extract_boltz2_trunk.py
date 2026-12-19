"""Extract multi-view Boltz-2 Pairformer trunk representations (skip_run_structure=True) for Pilot 1 + conformer noise repeats.

Saves the exact same multi-view NPZ schema as extract_protenix_pilot1.py so all Pilot 1/2/3 stitching,
conformer noise whitening, and multi-model (Protenix Base + Boltz-2) BlockRidge scripts work seamlessly!
"""
import argparse
import dataclasses
import json
import os
import shutil
import tempfile
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from rdkit.Chem import AllChem, Descriptors

from boltz.data.module.inferencev2 import Boltz2InferenceDataModule
from boltz.data.types import Manifest
from boltz.main import (
    Boltz2DiffusionParams,
    BoltzProcessedInput,
    BoltzSteeringParams,
    MSAModuleArgs,
    PairformerArgsV2,
    check_inputs,
    process_inputs,
)
from boltz.model.models.boltz2 import Boltz2

ROOT = Path("/work3/s224177/stitching_mol_20261219")
SCORING = Path("/work3/s224177/overnight_20261217/scoring")
FIXTURES = SCORING / "fixtures"
BOLTZ_CACHE = SCORING / "cache/boltz"


def load_boltz2_trunk(device: torch.device) -> Boltz2:
    diffusion_params = Boltz2DiffusionParams()
    diffusion_params.step_scale = 1.5
    pairformer_args = PairformerArgsV2()
    msa_args = MSAModuleArgs(subsample_msa=False, num_subsampled_msa=1024, use_paired_feature=True)
    steering_args = BoltzSteeringParams()
    steering_args.fk_steering = False
    steering_args.physical_guidance_update = False

    predict_args = {
        "recycling_steps": 0,
        "sampling_steps": 1,
        "diffusion_samples": 1,
        "max_parallel_samples": 1,
        "write_confidence_summary": False,
        "write_full_pae": False,
        "write_full_pde": False,
    }
    model = Boltz2.load_from_checkpoint(
        BOLTZ_CACHE / "boltz2_conf.ckpt",
        strict=True,
        predict_args=predict_args,
        map_location="cpu",
        diffusion_process_args=dataclasses.asdict(diffusion_params),
        ema=False,
        use_kernels=False,
        pairformer_args=dataclasses.asdict(pairformer_args),
        msa_args=dataclasses.asdict(msa_args),
        steering_args=dataclasses.asdict(steering_args),
    )
    model.skip_run_structure = True
    model.confidence_prediction = False
    model.affinity_prediction = False
    model.eval()
    model.to(device)
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def move_batch_to_device(batch: dict, device: torch.device) -> dict:
    out = {}
    for k, v in batch.items():
        if torch.is_tensor(v):
            out[k] = v.to(device, non_blocking=True)
        else:
            out[k] = v
    return out


def extract_split(
    model: Boltz2,
    device: torch.device,
    entries: list[dict],
    seq: str,
    pocket_idx: list[int],
    out_npz: Path,
    conformer_seed: int,
    chunk_size: int = 256,
    prep_threads: int = 8,
    tag: str = "main",
):
    n = len(entries)
    n_protein = len(seq)
    n_pocket = len(pocket_idx)
    p_idx_t = torch.tensor(pocket_idx, dtype=torch.long, device=device)

    use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16

    # Resume support if checkpoint exists
    done_mask = np.zeros(n, dtype=bool)
    arrays = None
    if out_npz.exists():
        prev = np.load(out_npz)
        if len(prev["ok"]) == n:
            done_mask = prev["ok"].astype(bool).copy()
            arrays = {k: prev[k].copy() for k in prev.files}
            print(f"[{tag}] Resuming from {out_npz}: {int(done_mask.sum())}/{n} already done", flush=True)

    orig_embed = AllChem.EmbedMolecule

    def embed_seeded(mol, options):
        options.randomSeed = int(conformer_seed) + int(bool(options.useRandomCoords))
        return orig_embed(mol, options)

    bin_centers = torch.linspace(model.min_dist, model.max_dist, model.num_bins, device=device)
    contact_bins = bin_centers < 8.0

    t0 = time.time()
    n_processed_new = 0
    n_ok_total = int(done_mask.sum())

    for start in range(0, n, chunk_size):
        end = min(n, start + chunk_size)
        todo = [i for i in range(start, end) if not done_mask[i]]
        if not todo:
            continue

        work_tmp = Path(tempfile.mkdtemp(prefix=f"boltz_trunk_{tag}_{start}_", dir="/tmp"))
        try:
            yaml_dir = work_tmp / "yamls"
            yaml_dir.mkdir(parents=True, exist_ok=True)
            id_to_idx = {}
            for i in todo:
                rec_id = f"m_{i:05d}"
                id_to_idx[rec_id] = i
                yp = yaml_dir / f"{rec_id}.yaml"
                yp.write_text(
                    json.dumps(
                        {
                            "version": 1,
                            "sequences": [
                                {"protein": {"id": "A", "sequence": seq, "msa": "empty"}},
                                {"ligand": {"id": "B", "smiles": entries[i]["smiles"]}},
                            ],
                        }
                    )
                )

            out_dir = work_tmp / "processed_out"
            out_dir.mkdir(parents=True, exist_ok=True)
            with patch.object(AllChem, "Descriptors", Descriptors, create=True), patch.object(
                AllChem, "EmbedMolecule", embed_seeded
            ):
                data_paths = check_inputs(yaml_dir)
                process_inputs(
                    data=data_paths,
                    out_dir=out_dir,
                    ccd_path=BOLTZ_CACHE / "ccd.pkl",
                    mol_dir=BOLTZ_CACHE / "mols",
                    use_msa_server=False,
                    msa_server_url="",
                    msa_pairing_strategy="greedy",
                    boltz2=True,
                    preprocessing_threads=prep_threads,
                    max_msa_seqs=1,
                )

            manifest = Manifest.load(out_dir / "processed" / "manifest.json")
            processed_dir = out_dir / "processed"
            processed = BoltzProcessedInput(
                manifest=manifest,
                targets_dir=processed_dir / "structures",
                msa_dir=processed_dir / "msa",
                constraints_dir=(processed_dir / "constraints") if (processed_dir / "constraints").exists() else None,
                template_dir=(processed_dir / "templates") if (processed_dir / "templates").exists() else None,
                extra_mols_dir=(processed_dir / "mols") if (processed_dir / "mols").exists() else None,
            )
            dm = Boltz2InferenceDataModule(
                manifest=processed.manifest,
                target_dir=processed.targets_dir,
                msa_dir=processed.msa_dir,
                mol_dir=BOLTZ_CACHE / "mols",
                num_workers=0,
                constraints_dir=processed.constraints_dir,
                template_dir=processed.template_dir,
                extra_mols_dir=processed.extra_mols_dir,
            )
            dm.setup("predict")
            loader = dm.predict_dataloader()

            for batch in loader:
                rec_obj = batch["record"][0]
                rec_id = rec_obj.id if hasattr(rec_obj, "id") else str(rec_obj)
                idx = id_to_idx[rec_id]
                try:
                    b_dev = move_batch_to_device(batch, device)
                    with torch.no_grad(), torch.amp.autocast("cuda", dtype=amp_dtype, enabled=torch.cuda.is_available()):
                        out = model(b_dev, recycling_steps=0)

                    s = out["s"][0].float()       # [N_tok, c_s]
                    z = out["z"][0].float()       # [N_tok, N_tok, c_z]
                    pdist = out["pdistogram"][0, :, :, 0, :].float()  # [N_tok, N_tok, num_bins]

                    pad = b_dev["token_pad_mask"][0].bool()
                    mol_type = b_dev["mol_type"][0]
                    prot_mask = (mol_type == 0) & pad
                    lig_mask = (mol_type != 0) & pad
                    prot_idx_all = torch.where(prot_mask)[0]
                    lig_idx_all = torch.where(lig_mask)[0]

                    if len(prot_idx_all) != n_protein or len(lig_idx_all) == 0:
                        raise RuntimeError(
                            f"Unexpected token counts: prot={len(prot_idx_all)} (expected {n_protein}), lig={len(lig_idx_all)}"
                        )

                    p_tok = prot_idx_all[p_idx_t]
                    c_s = s.shape[-1]
                    c_z = z.shape[-1]

                    if arrays is None:
                        print(f"[{tag}] inferred Boltz-2 dims c_s={c_s} c_z={c_z} n_pocket={n_pocket} bins={pdist.shape[-1]}", flush=True)
                        arrays = {
                            "ok": np.zeros(n, dtype=bool),
                            "s_lig_mean": np.zeros((n, c_s), dtype=np.float16),
                            "s_lig_max": np.zeros((n, c_s), dtype=np.float16),
                            "s_lig_std": np.zeros((n, c_s), dtype=np.float16),
                            "s_lig_cw": np.zeros((n, c_s), dtype=np.float16),
                            "s_pocket_flat": np.zeros((n, n_pocket * c_s), dtype=np.float16),
                            "z_pocket_lig_mean": np.zeros((n, n_pocket * c_z), dtype=np.float16),
                            "z_pocket_lig_max": np.zeros((n, n_pocket * c_z), dtype=np.float16),
                            "z_lig_self_mean": np.zeros((n, c_z), dtype=np.float16),
                            "z_lig_self_max": np.zeros((n, c_z), dtype=np.float16),
                            "pocket_contact_mean": np.zeros(n, dtype=np.float32),
                            "pocket_contact_max": np.zeros(n, dtype=np.float32),
                        }

                    # Distogram contact prob (< 8A) between pocket residues and ligand atoms
                    logits_pl = pdist[p_tok][:, lig_idx_all, :]  # [P, L, B]
                    probs_pl = torch.softmax(logits_pl, dim=-1)
                    contact_pl = probs_pl[..., contact_bins].sum(dim=-1)  # [P, L]

                    c_mean = float(contact_pl.mean().item())
                    c_max = float(contact_pl.max().item())

                    s_lig = s[lig_idx_all]  # [L, c_s]
                    lig_w = contact_pl.mean(dim=0)  # [L]
                    lig_w = lig_w / (lig_w.sum() + 1e-8)

                    s_pocket = s[p_tok]  # [P, c_s]
                    z_pl = 0.5 * (z[p_tok][:, lig_idx_all, :] + z[lig_idx_all][:, p_tok, :].transpose(0, 1))  # [P, L, c_z]
                    z_ll = z[lig_idx_all][:, lig_idx_all, :]  # [L, L, c_z]

                    arrays["s_lig_mean"][idx] = s_lig.mean(dim=0).cpu().numpy().astype(np.float16)
                    arrays["s_lig_max"][idx] = s_lig.max(dim=0).values.cpu().numpy().astype(np.float16)
                    arrays["s_lig_std"][idx] = s_lig.std(dim=0, unbiased=False).cpu().numpy().astype(np.float16)
                    arrays["s_lig_cw"][idx] = (lig_w[:, None] * s_lig).sum(dim=0).cpu().numpy().astype(np.float16)
                    arrays["s_pocket_flat"][idx] = s_pocket.reshape(-1).cpu().numpy().astype(np.float16)
                    arrays["z_pocket_lig_mean"][idx] = z_pl.mean(dim=1).reshape(-1).cpu().numpy().astype(np.float16)
                    arrays["z_pocket_lig_max"][idx] = z_pl.max(dim=1).values.reshape(-1).cpu().numpy().astype(np.float16)
                    arrays["z_lig_self_mean"][idx] = z_ll.mean(dim=(0, 1)).cpu().numpy().astype(np.float16)
                    arrays["z_lig_self_max"][idx] = z_ll.amax(dim=(0, 1)).cpu().numpy().astype(np.float16)
                    arrays["pocket_contact_mean"][idx] = c_mean
                    arrays["pocket_contact_max"][idx] = c_max
                    arrays["ok"][idx] = True
                    done_mask[idx] = True
                    n_ok_total += 1
                    n_processed_new += 1

                    if n_processed_new == 1:
                        print(f"[{tag}] FIRST ITEM OK idx={idx} c_mean={c_mean:.4f} c_max={c_max:.4f}", flush=True)
                except Exception as e:
                    print(f"[{tag}] ERR idx={idx}: {e}", flush=True)
                    if n_processed_new == 0 and start == 0:
                        raise

        finally:
            shutil.rmtree(work_tmp, ignore_errors=True)

        if arrays is not None:
            tmp_npz = out_npz.with_suffix(".tmp.npz")
            np.savez(tmp_npz, **arrays)
            tmp_npz.replace(out_npz)
            dt = time.time() - t0
            rate = max(n_processed_new, 1) / max(dt, 1e-3)
            rem = (n - end) / rate / 60.0
            ok_c = arrays["pocket_contact_mean"][arrays["ok"]]
            print(
                f"[{tag}] {end}/{n} ok={n_ok_total} mean_c={ok_c.mean():.3f} max_c={ok_c.max():.3f} "
                f"rate={rate:.2f}/s eta={rem:.1f}m",
                flush=True,
            )

    print(f"[{tag}] COMPLETE {n_ok_total}/{n} saved to {out_npz} in {(time.time()-t0)/60:.1f}m", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", default="brd4")
    ap.add_argument("--n-noise", type=int, default=256)
    ap.add_argument("--chunk-size", type=int, default=256)
    ap.add_argument("--prep-threads", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0, help="Debug limit (0 = full 2049)")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pocket = json.loads((FIXTURES / args.target / "pocket.json").read_text())
    seq = pocket["protein_sequence"]
    pocket_idx = [r["sequence_position"] - 1 for r in pocket["residues"]]

    mols = json.loads((ROOT / "data" / "pilot1_molecules.json").read_text())
    refs = json.loads((ROOT / "data" / "reference_ligands.json").read_text())
    entries = list(mols) + [{"smiles": refs[args.target]["smiles"], "idx": len(mols), "is_ref": True}]
    if args.limit > 0:
        entries = entries[: args.limit]

    t_load = time.time()
    model = load_boltz2_trunk(device)
    print(f"Loaded Boltz-2 trunk on {device} in {time.time() - t_load:.1f}s (n_protein={len(seq)}, n_pocket={len(pocket_idx)})", flush=True)

    main_npz = ROOT / "data" / f"boltz2_{args.target}_main.npz"
    extract_split(
        model, device, entries, seq, pocket_idx, main_npz,
        conformer_seed=17, chunk_size=args.chunk_size, prep_threads=args.prep_threads,
        tag=f"boltz2_{args.target}_main",
    )

    if args.n_noise > 0:
        n_n = min(args.n_noise, len(entries))
        n2_npz = ROOT / "data" / f"boltz2_{args.target}_noise2.npz"
        extract_split(
            model, device, entries[:n_n], seq, pocket_idx, n2_npz,
            conformer_seed=1017, chunk_size=min(args.chunk_size, n_n), prep_threads=args.prep_threads,
            tag=f"boltz2_{args.target}_noise2",
        )


if __name__ == "__main__":
    main()

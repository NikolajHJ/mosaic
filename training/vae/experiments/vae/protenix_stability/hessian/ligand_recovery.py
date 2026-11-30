"""Run a paired rank-16 and SGD recovery pilot around the JQ1 encoder mean."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def prepare_native(settings, native, output):
    sys.path.insert(0, str(Path(native["mosaic_source"]).resolve()))
    from mosaic.small_molecule.features import prepare_context
    from mosaic.small_molecule.gradient_checks import array_digest
    from mosaic.small_molecule.io import save_context, write_json
    from mosaic.small_molecule.pocket import map_protenix_pocket

    pocket_path = Path(native["pocket_path"])
    pocket = read(pocket_path)
    if (sha(pocket_path) != native["pocket_sha256"] or pocket["pdb_id"] != settings["pdb"]
            or pocket["reference_ligand"] != settings["ligand"]
            or pocket["reference_ligand_heavy_atoms"] != settings["occupied_atoms"]):
        raise ValueError("Unexpected archived pocket or cocrystal ligand")
    context, _ = prepare_context(
        settings["ligand_smiles"], protein_chains=(pocket["protein_sequence"],),
        cache_dir=Path(native["cache_dir"]), input_name="brd4-jq1-recovery",
        identities={"protein_sequence": pocket["protein_sequence"]},
    )
    if context.geometry_mode != "off" or context.n_atoms != settings["occupied_atoms"]:
        raise ValueError("Unexpected JQ1 native context")
    map_protenix_pocket(context, pocket)
    write_json(output / "context-ready.json",
               dict(context_files=save_context(output / "context", context), context_digest=array_digest(context),
                    pocket_sha256=native["pocket_sha256"], n_atoms=context.n_atoms))


def run(args):
    import numpy as np
    import torch
    from rdkit import Chem, DataStructs
    from rdkit.Chem import rdFingerprintGenerator

    from latentmol.chemistry import encode_smiles
    from latentmol.design.latent_protenix import LatentDesignConfig, _model_identity, evaluate_point
    from latentmol.evaluation.evaluate import load_model
    from latentmol.experiments import write_json
    from latentmol.guidance.mosaic_protenix import MosaicProtenixScorer
    from latentmol.representation import HardGraphBatch
    from experiments.vae.protenix_stability.replay import _observe
    from .one_update import NO_REPAIR, losses
    from .trajectory import ARMS, check_model, independent_steps

    plan, settings, native = (read(p) for p in (args.plan, args.settings, args.native))
    rate_plan = read(args.rate_plan)
    rates = rate_plan["learning_rates"]
    design_settings = read(args.design)["design"]
    design_settings["occupied_atoms"] = settings["occupied_atoms"]
    design = LatentDesignConfig(**design_settings)
    if (sha(args.plan) != args.plan_sha256 or sha(args.checkpoint) != plan["checkpoint_sha256"]
            or set(rates) != set(ARMS) or design.max_step_norm != rate_plan["maximum_step_norm"]):
        raise ValueError("Unexpected archived inputs or learning-rate plan")

    torch.set_num_threads(4)
    model, checkpoint = load_model(args.checkpoint, "cpu")
    model.eval().requires_grad_(False)
    before = _model_identity(model)
    if checkpoint["continuation"]["updates"] != 633116 or model.config.latent != 256:
        raise ValueError("Unexpected VAE checkpoint")
    source_mol = Chem.MolFromSmiles(settings["ligand_smiles"])
    if (source_mol is None or Chem.MolToInchiKey(source_mol) != settings["neutral_inchikey"]
            or source_mol.GetNumHeavyAtoms() != settings["occupied_atoms"] or Chem.GetFormalCharge(source_mol) != 0):
        raise ValueError("The neutral JQ1 input does not match its declared identity")
    labels = encode_smiles(settings["ligand_smiles"], model.spec)
    known = HardGraphBatch(*(torch.from_numpy(labels[k])[None].long() for k in ("atom_types", "charges", "bond_types")))
    active = known.atoms[0] != 0
    if int(active.sum()) != settings["occupied_atoms"]:
        raise ValueError("The JQ1 graph lost occupied slots during encoding")
    hard_reference = known.to_relaxed(model.spec)
    with torch.no_grad():
        mu, _ = model.encode(hard_reference)
    center = mu[0].numpy()
    if center.shape != (256,) or center.dtype != np.float32 or not np.isfinite(center).all():
        raise ValueError("Nonfinite or incompatible JQ1 encoding")

    output = args.output
    output.mkdir(exist_ok=False)
    native_out = output / "native"
    native_out.mkdir()
    subprocess.run([plan["mosaic_python"], "-m", __package__ + ".ligand_recovery",
                    "--prepare-native", "--settings", str(args.settings), "--native", str(args.native),
                    "--output", str(native_out)], check=True)
    ready = native_out / "context-ready.json"
    native.update(context_ready=str(ready), context_ready_sha256=sha(ready),
                  expected_context_digest=read(ready)["context_digest"])
    write_json(output / "native-config.json", native)

    rng = np.random.default_rng(settings["rng_seed"])
    starts = [(0, 0., center)]
    for draw in range(1, settings["directions"] + 1):
        direction = rng.normal(size=center.size)
        direction /= np.linalg.norm(direction)
        starts.extend((draw, radius, (center + radius * direction).astype(np.float32)) for radius in settings["radii"])

    target = labels["smiles"]
    fingerprint = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    target_fp = fingerprint.GetFingerprint(Chem.MolFromSmiles(target))

    def measure(row):
        smiles = row["smiles"]
        mol = Chem.MolFromSmiles(smiles) if smiles else None
        return dict(update=row["step"], relaxed_loss=row["contact"], decoded_smiles=smiles, valid=row["valid"],
                    exact_match=smiles == target, distance_to_encoded=math.dist(row["latent"], center),
                    tanimoto=DataStructs.TanimotoSimilarity(target_fp, fingerprint.GetFingerprint(mol)) if mol else None)

    command = [plan["mosaic_python"], "-m", __package__ + ".batch_native", "--batched-scalar-four"]
    with MosaicProtenixScorer(model.spec, active, command=command, config=native,
                               stderr_path=output / "native.log", startup_timeout=480, timeout=300) as scorer:
        with torch.no_grad():
            hard_loss = float(scorer(hard_reference)[0])
        if not math.isfinite(hard_loss):
            raise FloatingPointError("Nonfinite hard JQ1 reference loss")
        contract = dict(job=os.environ["LSB_JOBID"], profile=args.gpu_profile, source=args.source_sha256,
                        checkpoint=plan["checkpoint_sha256"], vae=before, native=scorer.identity, devices=scorer.devices,
                        settings=settings, target_smiles=target, target_hard_loss=hard_loss, encoded_latent=center.tolist(),
                        matched_arms=["block-krylov16", "sgd"], rates=rates, max_step_norm=design.max_step_norm,
                        stereo_scored=False, selection="fixed radii and seed, independent of loss and validity")
        write_json(output / "contract.json", contract)
        results = []
        for index, (draw, radius, point) in enumerate(starts):
            root = output / f"initial-{index}"
            segment = root / "segments" / os.environ["LSB_JOBID"]
            segment.mkdir(parents=True, exist_ok=False)
            evaluated = evaluate_point(model, scorer, torch.from_numpy(point[None]), active, design, 0,
                                       target_bundle=NO_REPAIR)
            state = dict(step=0, latent=point.tolist(), next_radius=design.max_step_norm, accepted_updates=0,
                         **losses(evaluated), **_observe(evaluated["graph"], None, active, model.spec))
            write_json(root / "founder.json", state)
            starting = measure(state)
            print(f"start {index}, draw={draw}, L2={starting['distance_to_encoded']:.4f}, "
                  f"valid={starting['valid']}, exact={starting['exact_match']}", flush=True)
            independent_steps(root, state, model, scorer, active, design, segment, before,
                              updates=settings["updates"], rates=rates, hessian_proposal="block-krylov16")
            case = dict(index=index, draw=draw, radius=radius, start=starting, arms={})
            for arm in ARMS:
                rows = [read(p) for p in sorted((root / arm).glob("step-*.json"))]
                samples = [starting, *(measure(row) for row in rows)]
                matches = [point["update"] for point in samples[1:] if point["exact_match"]]
                case["arms"][arm] = dict(first_match_after_start=min(matches, default=None),
                                         endpoint=samples[-1], samples=samples,
                                         accepted=rows[-1]["accepted_updates"],
                                         optimizer_seconds=sum(r["seconds"]["total"] for r in rows))
            write_json(root / "comparison.json", case)
            results.append(case)
        check_model(model, before)
    write_json(output / "comparison.json", dict(target_smiles=target, native_shutdown=scorer.shutdown_status,
               encoded_reconstructs_target=results[0]["start"]["exact_match"], cases=results))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare-native", action="store_true")
    for name in ("settings", "native", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    for name in ("plan", "checkpoint", "design", "rate-plan"):
        parser.add_argument("--" + name, type=Path)
    for name in ("plan-sha256", "source-sha256", "gpu-profile"):
        parser.add_argument("--" + name)
    args = parser.parse_args()
    if args.prepare_native:
        prepare_native(read(args.settings), read(args.native), args.output)
    else:
        run(args)

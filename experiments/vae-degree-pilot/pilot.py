"""Compare two exported Mosaic VAE runtimes in matched Protenix-Tiny contexts."""

import argparse
import json
import math
import os
from pathlib import Path

import jax
import numpy as np
import torch
from rdkit import Chem, rdBase

from mosaic.small_molecule.core.experiment import resolve_target
from mosaic.small_molecule.core.optimizers import evaluate_graph
from mosaic.small_molecule.Stage1.diagnostics import raw_readout
from mosaic.small_molecule.VAE.optimization import LatentOptimization

AMIDE = Chem.MolFromSmarts("[NX3][CX3](=[OX1])")


def write_json(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def hard_readout(graph):
    with rdBase.BlockLogs():
        hard, record = raw_readout(graph)
        smiles = record["canonical_smiles"]
        mol = Chem.MolFromSmiles(smiles) if smiles else None
    valid = (
        mol is not None
        and record["fragment_count"] == 1
        and not any(
            atom.GetNumRadicalElectrons() or atom.GetFormalCharge()
            for atom in mol.GetAtoms()
        )
    )
    return hard, record | {
        "valid": valid,
        "aromatic": bool(
            valid and any(atom.GetIsAromatic() for atom in mol.GetAtoms())
        ),
        "amide": bool(valid and mol.HasSubstructMatch(AMIDE)),
    }


def initialize(args, config, start):
    states = {}
    smiles = start["smiles"]
    expected = Chem.MolToSmiles(Chem.MolFromSmiles(smiles), isomericSmiles=False)
    for head, checkpoint in (("motifs", args.motifs), ("motifs-degree", args.degree)):
        settings = {
            "seed": start["seed"],
            "learning_rate": config["learning_rate"],
            "vae": {
                "checkpoint": str(checkpoint.resolve()),
                "temperature": config["temperature"],
            },
        }
        state = LatentOptimization.create(
            settings, args.config, start["n_atoms"], smiles=smiles
        )
        _, initial = hard_readout(state.graph())
        if not initial["valid"] or initial["canonical_smiles"] != expected:
            raise ValueError(
                f"{head} did not reproduce the shared start {start['name']}"
            )
        states[head] = state
    parent, degree = states.values()
    if not torch.equal(parent.slots, degree.slots):
        raise ValueError("The runtimes use different atom slot mappings")
    torch.testing.assert_close(parent.z, degree.z, atol=1e-6, rtol=2e-5)
    return states, expected


def run_arm(state, loss, config, start, founder, output):
    calls = config["optimization_calls"]
    if type(calls) is not int or calls < 2:
        raise ValueError("Require at least one update and one final score")
    optimization_key = jax.random.key(start["seed"])
    hard_key = jax.random.fold_in(optimization_key, calls)
    rows, atoms, bonds, latents = [], [], [], []
    candidates = {}
    for step in range(calls):
        graph = state.graph()
        evaluation = evaluate_graph(
            loss, graph, jax.random.fold_in(optimization_key, step)
        )
        value = float(evaluation.value)
        hard, readout = hard_readout(graph)
        rows.append(readout | {"step": step, "contact": value})
        if step in (0, calls - 1):
            with torch.no_grad():
                native_atoms, _ = state.provider.module.decode(state.z)
                occupancy = 1 - native_atoms.softmax(-1)[0, :, 0]
            rows[-1]["expected_native_atom_count"] = float(occupancy.sum())
        if step == 0:
            initial_hard = hard
        atoms.append(np.asarray(graph.X))
        bonds.append(np.asarray(graph.E_upper))
        latents.append(state.z.detach().numpy())
        key = readout["canonical_smiles"]
        if readout["valid"] and (key not in candidates or value < candidates[key][0]):
            candidates[key] = (value, step, hard, readout)
        if step + 1 < calls:
            state.step(evaluation, normalized_step=config.get("normalized_step"))
            rows[-1]["latent_gradient_norm"] = state.last_gradient_norm
            rows[-1]["latent_step_norm"] = state.last_step_norm
    write_json(output / "trace.json", rows)
    np.savez_compressed(
        output / "trajectory.npz",
        X=atoms,
        E_upper=bonds,
        z=latents,
        slots=state.slots.numpy(),
    )

    def rescore(key, candidate):
        value, step, graph, readout = candidate
        fresh, _ = loss(graph, key=hard_key)
        fresh = float(fresh)
        if not math.isfinite(fresh):
            raise FloatingPointError(f"Nonfinite hard contact for {key}")
        return {
            "smiles": key,
            "state": step,
            "relaxed_contact": value,
            "hard_contact": fresh,
            "aromatic": readout["aromatic"],
            "amide": readout["amide"],
        }

    # Use the initial hard graph as the baseline, irrespective of later relaxed scores.
    initial = rescore(founder, (rows[0]["contact"], 0, initial_hard, rows[0]))
    edits = [
        rescore(key, candidate)
        for key, candidate in candidates.items()
        if key != founder
    ]
    for record in edits:
        record["hard_contact_change"] = record["hard_contact"] - initial["hard_contact"]
    result = {
        "runtime": state.identity,
        "optimization_calls": calls,
        "hard_scoring_calls": len(edits) + 1,
        "valid_states": sum(r["valid"] for r in rows),
        "initial": initial,
        "distinct_valid_edits": len(edits),
        "improved_edits": sum(
            record["hard_contact_change"] < -1e-6 for record in edits
        ),
        "edits": edits,
    }
    write_json(output / "summary.json", result)
    return result


def pocket_tokens(context, target):
    indices = np.asarray(context.protein_token_indices)
    positions = np.asarray(context.base_features["residue_index"])[indices]
    token_by_position = dict(zip(positions.tolist(), indices.tolist(), strict=True))
    if len(token_by_position) != len(target["protein_sequence"]):
        raise ValueError("The fixed protein residue mapping differs from the target")
    return tuple(token_by_position[r["sequence_position"]] for r in target["residues"])


def main(args):
    config = json.loads(args.config.read_text(encoding="utf-8"))
    if args.normalized_step is not None:
        config["normalized_step"] = args.normalized_step
    if not args.preflight:
        if (
            not os.environ.get("LSB_JOBID")
            or sum(d.platform == "gpu" for d in jax.devices()) != 1
        ):
            raise RuntimeError("The native pilot requires one allocated DTU GPU")
        if args.cache is None or args.output is None:
            raise ValueError("The native pilot requires --cache and --output")
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    arms = [(case, *initialize(args, config, case)) for case in config["starts"]]
    target = resolve_target(Path(config["target"]), config["chain"], config["pocket"])
    if args.preflight:
        print(
            json.dumps(
                {"shared_identical_starts": [case["name"] for case, _, _ in arms]}
            )
        )
        return
    from mosaic.small_molecule.core.features import prepare_context
    from mosaic.small_molecule.core.losses import NativeContactLoss
    from mosaic.small_molecule.core.protenix import FrozenProtenixTiny

    jax.config.update("jax_default_matmul_precision", "highest")
    model = FrozenProtenixTiny.load(cache_dir=args.cache)
    args.output.mkdir(exist_ok=False)
    write_json(
        args.output / "inputs.json",
        config | {"scorer": model.identities, "target_resolved": target},
    )
    for offset, (case, states, founder) in enumerate(arms):
        context, _ = prepare_context(
            case["smiles"],
            protein_chains=(target["protein_sequence"],),
            cache_dir=args.cache,
            input_name=case["name"],
        )
        pocket = pocket_tokens(context, target)
        loss = model.build_loss(
            context=context, loss=NativeContactLoss(config["contact_cutoff"], pocket)
        )
        order = list(states) if offset % 2 == 0 else list(reversed(states))
        case_dir = args.output / case["name"]
        case_dir.mkdir()
        results = {}
        for head in order:
            output = case_dir / head
            output.mkdir()
            results[head] = run_arm(states[head], loss, config, case, founder, output)
            print(case["name"], head, results[head]["distinct_valid_edits"], flush=True)
        if not math.isclose(
            results["motifs"]["initial"]["hard_contact"],
            results["motifs-degree"]["initial"]["hard_contact"],
            abs_tol=1e-6,
        ):
            raise ValueError("The shared founder received different hard scores")
        write_json(case_dir / "matched.json", results)
    write_json(
        args.output / "complete.json",
        {"cases": len(arms), "job_id": os.environ["LSB_JOBID"]},
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("config", "motifs", "degree"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--normalized-step", type=float)
    main(parser.parse_args())

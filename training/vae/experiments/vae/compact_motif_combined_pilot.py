"""Matched latent steps and fresh hard-graph scores after the combined gate."""

import importlib.util
import json
import math
import os
from pathlib import Path

import jax
import numpy as np
import torch
from experiments.vae.compact_aromatic_common import prepare_experiment, random_points
from experiments.vae.compact_motif_combined import (
    SPECIALISTS,
    load_stages,
    parse,
    predict,
)
from experiments.vae.compact_motif_gaps import load_baseline
from experiments.vae.research_panel import score
from latentmol.chemistry import _label_molecule
from latentmol.experiments import file_sha256, write_json
from rdkit import Chem

from mosaic.small_molecule.core.experiment import resolve_target
from mosaic.small_molecule.core.features import prepare_context
from mosaic.small_molecule.core.losses import NativeContactLoss
from mosaic.small_molecule.core.optimizers import evaluate_graph
from mosaic.small_molecule.core.protenix import FrozenProtenixTiny
from mosaic.small_molecule.core.state import (
    BOND_STATES,
    ELEMENTS,
    bond_existence,
    graph_from_hard,
)
from mosaic.small_molecule.VAE.optimization import LatentOptimization

ATOMIC_NUMBERS = (6, 7, 8, 16, 9, 17)
CALLS = 33
NORMALIZED_STEP = 0.20


def labels(hard):
    return hard.atoms, hard.charges, hard.bonds


class ActiveSlots:
    """Keep the original slot order and expose the underlying native labels."""

    def __init__(self, spec, predict_graph):
        if (
            tuple(Chem.GetPeriodicTable().GetAtomicNumber(e) for e in ELEMENTS)
            != ATOMIC_NUMBERS
        ):
            raise ValueError("Mosaic scorer element vocabulary changed")
        self.spec = spec
        self.predict_graph = predict_graph
        self.elements = tuple(spec.atomic_numbers.index(a) for a in ATOMIC_NUMBERS)
        self.bonds = tuple(
            spec.bond_names.index("NONE" if b == "NO_BOND" else b) for b in BOND_STATES
        )

    def decode(self, z, slots, temperature=1.0):
        self.raw = self.predict_graph(z)
        i, j = torch.triu_indices(len(slots), len(slots), 1)
        x = self.raw.atoms[0, slots][:, self.elements]
        e = self.raw.symmetric_bond_logits[0, slots[i], slots[j]][:, self.bonds]
        return (x / temperature).softmax(-1), (e / temperature).softmax(-1)

    def hard_state(self, slots):
        a, c, b = (x[0].detach().numpy() for x in labels(self.raw.harden(self.spec)))
        record = score((a, c, b), self.spec)
        if not record["readable"] or record["radical"]:
            return record | {"eligible": False, "exclusion": "invalid"}, None
        indices = slots.numpy()
        if not np.array_equal(np.sort(indices), np.flatnonzero(a)):
            return record | {
                "eligible": False,
                "exclusion": "different_occupied_slots",
            }, None
        molecule = Chem.MolFromSmiles(record["smiles"])
        if any(c[slot] != self.spec.formal_charges.index(0) for slot in indices) or any(
            atom.GetFormalCharge() for atom in molecule.GetAtoms()
        ):
            return record | {"eligible": False, "exclusion": "formal_charge"}, None
        orders = b[np.ix_(indices, indices)][np.triu_indices(len(indices), 1)]
        if not set(a[indices]).issubset(self.elements) or not set(orders).issubset(
            self.bonds
        ):
            return record | {
                "eligible": False,
                "exclusion": "unsupported_vocabulary",
            }, None
        hard = graph_from_hard(
            [self.elements.index(k) for k in a[indices]],
            [self.bonds.index(k) for k in orders],
        )
        return record | {"eligible": True, "exclusion": None}, hard


def identical_neutral_start(labels, spec):
    a, c, b = labels
    active = np.flatnonzero(a)
    if not {spec.atomic_numbers[i] for i in a[active]}.issubset(ATOMIC_NUMBERS):
        return None
    if any(spec.formal_charges[i] != 0 for i in c[active]):
        return None
    mol = _label_molecule(a, c, b[np.ix_(active, active)], spec, active)
    if (
        Chem.SanitizeMol(mol, catchErrors=True)
        or len(Chem.GetMolFrags(mol)) != 1
        or any(
            t.GetNumRadicalElectrons() or t.GetFormalCharge() for t in mol.GetAtoms()
        )
    ):
        return None
    smiles = Chem.MolToSmiles(mol, isomericSmiles=False)
    order = json.loads(mol.GetProp("_smilesAtomOutputOrder"))
    return smiles, torch.as_tensor(active[order])


@torch.no_grad()
def matched_starts(args, exp, decode):
    """Pick four common hard starts without looking at any scorer output."""
    spec = exp.model.compact.spec
    starts = {0: [], 1: []}
    seen = set()
    offset = 0
    for z in random_points(384, args.seed + 1471).split(24):
        prepared = exp.model.prepare(z)
        control, variant = [r.harden(spec) for r in decode(z, prepared).values()]
        equal = torch.stack(
            [
                (a == b).reshape(len(z), -1).all(-1)
                for a, b in zip(labels(control), labels(variant), strict=True)
            ]
        ).all(0) & prepared[3].ge(0.98)
        for i in equal.nonzero().flatten().tolist():
            sample = [x[i].numpy() for x in labels(control)]
            count = np.count_nonzero(sample[0])
            if not 15 <= count <= 30 or len(starts[count > 22]) >= 2:
                continue
            chosen = identical_neutral_start(sample, spec)
            if chosen is None or chosen[0] in seen:
                continue
            smiles, slots = chosen
            seen.add(smiles)
            starts[count > 22].append((offset + i, z[i : i + 1].clone(), slots, smiles))
        if all(len(group) == 2 for group in starts.values()):
            return starts[0] + starts[1]
        offset += len(z)
    raise RuntimeError(
        "Could not find four shared neutral starts in the declared draw bank"
    )


def trace_arm(z, slots, native, loss, run, seed, output):
    output.mkdir()
    state = LatentOptimization(run, z, slots, {"temperature": 1.0}, 1.0)
    key = jax.random.key(seed)
    hard_key = jax.random.fold_in(key, CALLS)
    first, candidates = None, {}
    rows, atoms, bonds, latents = [], [], [], []
    for step in range(CALLS):
        graph = state.graph()
        evaluation = evaluate_graph(loss, graph, jax.random.fold_in(key, step))
        value = float(evaluation.value)
        row, hard = run.hard_state(slots)
        smiles = row["smiles"]
        row.update(step=step, relaxed_contact=value)
        if step == 0:
            if hard is None:
                raise ValueError("Shared founder is outside the scorer contract")
            np.testing.assert_array_equal(np.asarray(hard.X), np.asarray(native.X))
            np.testing.assert_array_equal(
                np.asarray(bond_existence(hard)), np.asarray(bond_existence(native))
            )
            first = (smiles, hard)
        if (
            hard is not None
            and smiles != first[0]
            and (smiles not in candidates or value < candidates[smiles][0])
        ):
            candidates[smiles] = (value, step, hard)
        atoms.append(np.asarray(graph.X))
        bonds.append(np.asarray(graph.E_upper))
        latents.append(state.z.detach().numpy())
        if step + 1 < CALLS:
            state.step(evaluation, normalized_step=NORMALIZED_STEP)
            row.update(
                gradient_norm=state.last_gradient_norm, step_norm=state.last_step_norm
            )
        rows.append(row)
    write_json(output / "trace.json", rows)
    np.savez_compressed(
        output / "trajectory.npz",
        X=atoms,
        E_upper=bonds,
        z=latents,
        slots=slots.numpy(),
    )

    def rescore(graph):
        value, _ = loss(graph, key=hard_key)
        if not math.isfinite(float(value)):
            raise FloatingPointError("Nonfinite one-hot contact score")
        return float(value)

    founder = rescore(first[1])
    rescored = []
    for smiles, (relaxed, step, hard) in candidates.items():
        fresh = rescore(hard)
        rescored.append(
            {
                "smiles": smiles,
                "step": step,
                "relaxed_contact": relaxed,
                "fresh_contact": fresh,
                "change": fresh - founder,
            }
        )
    result = {
        "optimization_calls": CALLS,
        "native_valid_states": sum(
            row["readable"] and not row["radical"] for row in rows
        ),
        "rescoring_eligible_states": sum(row["eligible"] for row in rows),
        "exclusions": {
            reason: sum(row["exclusion"] == reason for row in rows)
            for reason in sorted({row["exclusion"] for row in rows if row["exclusion"]})
        },
        "initial_fresh_contact": founder,
        "distinct_valid_molecules": len(
            {row["smiles"] for row in rows if row["readable"] and not row["radical"]}
        ),
        "fresh_contact_calls": len(rescored) + 1,
        "distinct_rescored_edits": len(rescored),
        "improved_edits": sum(row["change"] < -1e-6 for row in rescored),
        "rescored": rescored,
    }
    write_json(output / "summary.json", result)
    return result


def main(args):
    gate_path = Path(os.environ["MOTIF_GATE"])
    decision = json.loads(gate_path.read_text())
    order = tuple(decision["order"])
    if (
        decision["pass"] is not True
        or not all(decision["checks"].values())
        or decision["plan_sha"] != file_sha256(args.plan)
        or sorted(order) != sorted(SPECIALISTS)
    ):
        raise ValueError(
            "Matched 50,000-draw confirmation did not authorize this pilot"
        )
    if (
        not os.environ.get("LSB_JOBID")
        or sum(d.platform == "gpu" for d in jax.devices()) != 1
    ):
        raise RuntimeError("The live pilot requires one allocated DTU GPU")
    if args.device != "cpu":
        raise ValueError("The matched runtime uses CPU Torch and one GPU for Protenix")
    exp = prepare_experiment(args)
    stages, _ = load_stages(args.plan, exp)
    config = json.loads(Path(os.environ["MOTIF_PILOT_CONFIG"]).read_text())
    baseline = load_baseline(args, exp)
    decode = predict(baseline, stages, {"combined": order})
    starts = matched_starts(args, exp, decode)

    # Use the same frozen scorer and pocket mapping as the validated degree pilot.
    previous = Path(os.environ["MOTIF_NATIVE_PILOT"])
    spec = importlib.util.spec_from_file_location("validated_degree_pilot", previous)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    target = resolve_target(Path(config["target"]), config["chain"], config["pocket"])
    cache = Path(os.environ["MOTIF_NATIVE_CACHE"])
    jax.config.update("jax_default_matmul_precision", "highest")
    model = FrozenProtenixTiny.load(cache_dir=cache)
    write_json(
        args.output / "pilot-inputs.json",
        {
            "gate_sha256": file_sha256(gate_path),
            "order": order,
            "start_selection": "matched Gaussian",
            "scorer": model.identities,
            "target": target,
            "normalized_step": NORMALIZED_STEP,
        },
    )
    totals = []
    for i, (index, z, slots, smiles) in enumerate(starts):
        case = args.output / f"prior-{index:03d}"
        case.mkdir()
        context, native = prepare_context(
            smiles,
            protein_chains=(target["protein_sequence"],),
            cache_dir=cache,
            input_name=case.name,
        )
        loss = model.build_loss(
            context=context,
            loss=NativeContactLoss(
                config["contact_cutoff"], module.pocket_tokens(context, target)
            ),
        )
        arms = ("fixed", "combined") if i % 2 == 0 else ("combined", "fixed")
        outcomes = {}
        for name in arms:

            def readout(embedding, arm=name):
                prepared = exp.model.prepare(embedding)
                return (
                    baseline(embedding, prepared)
                    if arm == "fixed"
                    else decode(embedding, prepared)[arm]
                )

            run = ActiveSlots(exp.model.compact.spec, readout)
            outcomes[name] = trace_arm(
                z, slots, native, loss, run, args.seed + index, case / name
            )
        if not math.isclose(
            outcomes["fixed"]["initial_fresh_contact"],
            outcomes["combined"]["initial_fresh_contact"],
            abs_tol=1e-6,
        ):
            raise ValueError("Matched arms did not share the same founder score")
        totals.append({"index": index, "founder": smiles, "arms": outcomes})
        print(
            case.name,
            {name: out["improved_edits"] for name, out in outcomes.items()},
            flush=True,
        )
    write_json(
        args.output / "complete.json",
        {"cases": totals, "job_id": os.environ["LSB_JOBID"]},
    )


if __name__ == "__main__":
    main(parse())

"""Run the Stage 1 baseline and record how the ligand changes.

Start from a random state or a saved checkpoint selected in the general YAML.
The optional frozen VAE also accepts a SMILES start and updates its latent.
Protenix-Tiny scores contacts over the whole domain or a selected pocket.
Boltz2 scores affinity with a prepared pose. Both update atom and bond probabilities.
This baseline measures chemical problems in the resulting graphs without
using them to guide the updates.
"""

from contextlib import ExitStack
from functools import cache
import json
import os
from pathlib import Path


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def log_row(stream, row):
    stream.write(json.dumps(row, allow_nan=False) + "\n")
    stream.flush()


def run(general, stage, general_path, stage_path, output):
    if not os.environ.get("LSB_JOBID"):
        raise RuntimeError("Run Stage 1 inside an allocated DTU HPC GPU job.")
    with ExitStack() as resources:
        optimize(general, stage, general_path, stage_path, output, resources)


def optimize(
    general, stage, general_path, stage_path, output, resources, *,
    after_update=None, prepare_loss=None, stage_details=None,
):
    """Run the same model and optimizer for Stage 1 and its Stage 2 comparisons."""
    import jax
    import numpy as np

    from mosaic.small_molecule.core.experiment import (
        file_sha256, pocket_token_indices, resolve_configured_target,
    )
    from mosaic.small_molecule.core.losses import validate_contact_residue_percent
    from mosaic.small_molecule.core.optimizers import evaluate_graph, projected_step
    from mosaic.small_molecule.core.state import RelaxedGraph, initialize_graph, validate_graph

    from .diagnostics import graph_metrics, raw_readout

    def input_path(value):
        return (general_path.parent / Path(value).expanduser()).resolve()

    use_vae = general.get("use_vae", False)
    if type(use_vae) is not bool:
        raise ValueError("use_vae must be a YAML boolean.")
    if use_vae:
        from mosaic.small_molecule.VAE.optimization import LatentOptimization

        if after_update is not None:
            raise ValueError("VAE updates require operators.mode: none; a post-step graph edit has no latent state.")

    model_name = general["model"]
    if "vae_size" in general:
        raise ValueError("Put vae_size in the Stage 1 config.")
    size_options = stage.get("vae_size", {"mode": "fixed"})
    if not isinstance(size_options, dict):
        raise ValueError("vae_size must be a YAML mapping.")
    variable_size = size_options.get("mode") != "fixed"
    if variable_size:
        if not (use_vae and model_name == "protenix-tiny"
                and stage["stage"].lower() in ("stage1", "vae") and prepare_loss is None):
            raise ValueError("Variable-size VAE requires Stage 1 with a fixed Protenix-Tiny objective.")
        from mosaic.small_molecule.VAE.variable_size import save_variable_trajectory
    else:
        if size_options.keys() - {"mode"}:
            raise ValueError("Fixed VAE sizing accepts only vae_size.mode.")
        size_options = None

    if "vae_hessian" in general or "vae_hessian" in stage:
        raise ValueError("Replace the legacy vae_hessian block with vae.optimizer and vae.rank.")

    synthesis = None
    if "synthesis" in general:
        raise ValueError("Put synthesis in the Stage 1 config.")
    if "synthesis" in stage:
        if not (model_name == "protenix-tiny" and stage["stage"].lower() in ("stage1", "vae")
                and prepare_loss is None):
            raise ValueError("Synthesis scoring requires the Stage 1 Protenix-Tiny contact objective.")
        from mosaic.small_molecule.VAE.synthesis_loss import SynthesisLoss

        synthesis = SynthesisLoss.from_config(stage["synthesis"], stage_path)
    synthesis_record = synthesis.identity() if synthesis is not None else None

    contact_scope = general.get("contact_scope", "whole_target")
    if contact_scope not in ("whole_target", "pocket"):
        raise ValueError("contact_scope must be whole_target or pocket.")
    residue_percent = validate_contact_residue_percent(
        general.get("contact_residue_percent", 0)
    )
    if residue_percent and contact_scope != "pocket":
        raise ValueError("contact_residue_percent requires contact_scope: pocket.")
    pocket = None
    if contact_scope == "pocket":
        if model_name != "protenix-tiny" or not general.get("pocket"):
            raise ValueError("Pocket contact requires Protenix-Tiny and a pocket specification.")
        pocket = general["pocket"]
    protein = general["protein"]
    target = resolve_configured_target(
        input_path(protein["structure"]), protein["chain"], pocket,
    )
    n_atoms = general["n_atoms"]
    initialization = general.get("initialization", {})
    epochs = general["epochs"]
    eta_X = stage.get("eta_X", general["learning_rate"])
    eta_E = stage.get("eta_E", general["learning_rate"])
    seed = general.get("seed", 17)
    init_key, model_key = jax.random.split(jax.random.key(seed))
    model_key_data = np.asarray(jax.random.key_data(model_key))

    output.mkdir(parents=True, exist_ok=False)
    (output / "general_config.yaml").write_bytes(general_path.read_bytes())
    (output / "stage_config.yaml").write_bytes(stage_path.read_bytes())
    write_json(output / "target.json", target)

    if model_name == "boltz2":
        from mosaic.small_molecule.core.boltz2.setup import open_affinity

        loss, identity, prepared = resources.enter_context(
            open_affinity(general, general_path, target, output, n_atoms)
        )
        score_name, score_sign = "affinity_pred_value", 1
        objective = "boltz2_fixed_pose_affinity"
        model_record = {"model": identity, "prepared_input": prepared}
        rng_policy = "seeded graph initialization; affinity uses a fixed prepared pose"
    else:
        from mosaic.small_molecule.core.features import prepare_context
        from mosaic.small_molecule.core.losses import NativeContactLoss
        from mosaic.small_molecule.core.protenix import FrozenProtenixTiny, ligand_pae_gate_prerequisites

        if not any(device.platform == "gpu" for device in jax.devices()):
            raise RuntimeError("JAX cannot see an allocated GPU.")
        if protein.get("use_msa", False):
            raise ValueError("Stage 1 Protenix-Tiny uses the target sequence without an MSA.")
        jax.config.update("jax_default_matmul_precision", "highest")
        cache_dir = input_path(general["model_cache"]) if general.get("model_cache") else None
        model = FrozenProtenixTiny.load(cache_dir=cache_dir)
        prepared_by_count = {}

        @cache
        def loss_for_atom_count(count):
            # A compact chain sets up native slots. The geometry-off model sees
            # the VAE graph's atom and bond probabilities in those slots.
            prepared, _ = prepare_context(
                "C" * count, protein_chains=(target["protein_sequence"],),
                cache_dir=cache_dir, input_name="stage1",
            )
            tokens = pocket_token_indices(prepared, target) if pocket is not None else None
            scorer = model.build_loss(
                context=prepared,
                loss=NativeContactLoss(
                    cutoff_angstrom=8.0,
                    pocket_token_indices=tokens,
                    residue_percent=residue_percent,
                ),
            )
            if variable_size:
                prepared_by_count[str(count)] = {
                    "prepared_input": prepared.identities,
                    **({"pocket_token_indices": list(tokens)} if tokens is not None else {}),
                }
            return scorer, prepared, tokens

        loss, context, pocket_tokens = loss_for_atom_count(n_atoms)
        score_name, score_sign = "contact_score", -1
        objective = f"{contact_scope}_contact_8A"
        model_record = {
            "model": model.identities,
            "prepared_input": context.identities,
            **({"pocket_token_indices": list(pocket_tokens)} if pocket_tokens is not None else {}),
            "pae_gate": ligand_pae_gate_prerequisites(context) | {"native_pae_trial": "not_run"},
        }
        rng_policy = "same model key at every state and for its hard readout"
        if variable_size:
            model_record["prepared_inputs_by_atom_count"] = prepared_by_count
            rng_policy = "same model key for every state, resize candidate and hard readout"

    @cache
    def objective_for_atom_count(count):
        native = loss_for_atom_count(count)[0] if variable_size else loss
        return synthesis.mix(native) if synthesis is not None else native

    parent = None
    latent = None
    if checkpoint := initialization.get("checkpoint"):
        path = input_path(checkpoint)
        parent_manifest = json.loads((path.parent / "manifest.json").read_text())
        parent_target = json.loads((path.parent / "target.json").read_text())
        if (
            parent_manifest["objective"] != objective
            or parent_manifest.get("contact_residue_percent", 0) != residue_percent
            or parent_manifest.get("synthesis") != synthesis_record
            or parent_manifest["model"] != model_record["model"]
            or parent_manifest["prepared_input"] != model_record["prepared_input"]
            or parent_target["structure_sha256"] != target["structure_sha256"]
            or parent_target["chain"] != target["chain"]
            or (pocket is not None and parent_target["residues"] != target["residues"])
        ):
            raise ValueError("The starting checkpoint must use the same target, model and objective.")
        import jax.numpy as jnp

        with np.load(path, allow_pickle=False) as saved:
            if use_vae:
                latent = LatentOptimization.create(
                    general, general_path, n_atoms, saved=saved, size_options=size_options,
                )
                graph = latent.graph()
            else:
                if "vae_z" in saved:
                    raise ValueError("Enable use_vae to resume this latent checkpoint.")
                graph = RelaxedGraph(jnp.asarray(saved["X"]), jnp.asarray(saved["E_upper"]))
            model_key_data = saved["model_key"]
            parent = {"path": str(path), "sha256": file_sha256(path), "state": int(saved["state"])}
        validate_graph(graph)
        if not variable_size and graph.n_atoms != n_atoms:
            raise ValueError("The checkpoint must match n_atoms in the general YAML.")
        model_key = jax.random.wrap_key_data(jnp.asarray(model_key_data))
    elif use_vae:
        latent = LatentOptimization.create(general, general_path, n_atoms, size_options=size_options)
        graph = latent.graph()
    else:
        graph = initialize_graph(n_atoms, init_key, **initialization["random"])

    loss_for_state = prepare_loss(loss, epochs) if prepare_loss is not None else None

    def score_candidate(candidate):
        return objective_for_atom_count(candidate.n_atoms)(candidate, key=model_key)[0]

    manifest = {
        "status": "running",
        "stage": stage["stage"].lower(),
        **(stage_details or {}),
        **({"starting_checkpoint": parent} if parent else {}),
        "objective": objective,
        **({"synthesis": synthesis_record} if synthesis_record is not None else {}),
        **({"contact_residue_percent": residue_percent} if residue_percent else {}),
        "model_name": model_name,
        **model_record,
        "seed": seed,
        "model_key": model_key_data.tolist(),
        "rng_policy": rng_policy,
        "optimizer": latent.optimizer_record if use_vae else {
            "name": "projected_gradient", "eta_X": eta_X, "eta_E": eta_E,
        },
        **({"trajectory_format": "variable_vae_v1"} if variable_size else {}),
        "updates_requested": epochs,
    }
    write_json(output / "manifest.json", manifest)

    atoms, bonds, slot_maps = [], [], []

    def write_trajectory(path):
        if variable_size:
            save_variable_trajectory(path, atoms, bonds, slot_maps)
        else:
            np.savez_compressed(path, X=atoms, E_upper=bonds)

    initial_bond_mass = 1 - np.asarray(graph.E_upper)[:, 0]
    # Track turnover among roughly as many edges as the initial expected bonds.
    n_strong_edges = max(1, round(float(initial_bond_mass.sum())))
    initial_strong = np.argsort(-initial_bond_mass, kind="stable")[:n_strong_edges]
    initial_mask = np.zeros_like(initial_bond_mass, dtype=bool)
    initial_mask[initial_strong] = True
    completed = 0
    operator_report = None
    try:
        with (output / "trace.jsonl").open("w", encoding="utf-8") as trace, (
            output / "hard_readouts.jsonl"
        ).open("w", encoding="utf-8") as readouts:
            for state in range(epochs + 1):
                native_loss = loss_for_atom_count(graph.n_atoms)[0] if variable_size else loss
                current_loss = (
                    loss_for_state(graph, state) if loss_for_state else objective_for_atom_count(graph.n_atoms)
                )
                evaluation = evaluate_graph(current_loss, graph, model_key)
                # A prepared loss may add a prior. Keep the model score separate
                # from that combined objective, including between readouts.
                if synthesis is not None:
                    native_value = evaluation.aux["synthesis_contact_loss"]
                else:
                    native_value = evaluation.aux.get("defog_native_loss", evaluation.value)
                soft_score = score_sign * float(native_value)
                atoms.append(np.asarray(graph.X))
                bonds.append(np.asarray(graph.E_upper))
                if variable_size:
                    slot_maps.append(latent.slots.numpy())
                comparable_slots = not variable_size or np.array_equal(slot_maps[-1], slot_maps[0])
                row = {
                    "state": state,
                    "loss": float(evaluation.value),
                    score_name: soft_score,
                    "atom_gradient_norm": float(np.linalg.norm(evaluation.gradients.X)),
                    "bond_gradient_norm": float(np.linalg.norm(evaluation.gradients.E_upper)),
                    **graph_metrics(graph),
                }
                if residue_percent:
                    row.update({
                        name: float(evaluation.aux[name])
                        for name in ("atom_contact_score", "residue_contact_score")
                        if name in evaluation.aux
                    })
                if comparable_slots:
                    current_mass = 1 - bonds[-1][:, 0]
                    current_strong = np.argsort(-current_mass, kind="stable")[:n_strong_edges]
                    row.update(
                        atom_change_from_start=float(np.linalg.norm(atoms[-1] - atoms[0])),
                        bond_change_from_start=float(np.linalg.norm(bonds[-1] - bonds[0])),
                        initial_strong_edges_weakened=int(np.sum(
                            current_mass[initial_mask] < initial_bond_mass[initial_mask] - 1e-6
                        )),
                        new_edges_among_strongest=int(np.sum(~initial_mask[current_strong])),
                    )
                if variable_size:
                    row.update(latent.state_metrics(float(evaluation.value)))
                if synthesis is not None:
                    row["contact_loss"] = float(native_value)
                    for name in ("synthesis_difficulty", "synthesis_log_contact_loss", "synthesis_log_difficulty"):
                        if name in evaluation.aux:
                            row[name] = float(evaluation.aux[name])
                if use_vae and latent.last_gradient_norm is not None:
                    row["previous_latent_gradient_norm"] = latent.last_gradient_norm
                    update = latent.last_update.copy()
                    resize = update.pop("resize", None)
                    row["previous_latent_update"] = update
                    if resize is not None:
                        if synthesis is not None:
                            for candidate in resize.get("candidates", ()):
                                candidate["objective_loss"] = candidate.pop("contact_loss")
                        row["previous_resize"] = resize
                if model_name == "boltz2":
                    row.update({name: float(value) for name, value in evaluation.aux.items()
                                if name.startswith("affinity_")})
                if operator_report is not None:
                    row["chemistry_update"] = operator_report
                if loss_for_state and "forward_hardness" in evaluation.aux:
                    row["forward_hardness"] = float(evaluation.aux["forward_hardness"])
                row.update({name: float(value) for name, value in evaluation.aux.items()
                            if name.startswith("defog_")})
                log_row(trace, row)

                if state in (0, epochs) or state % stage["readout_every"] == 0:
                    # Score raw argmax choices with the same model inputs and key.
                    # RDKit validity is a report; it never changes the graph.
                    hard_graph, report = raw_readout(graph)
                    hard_loss, hard_metrics = native_loss(hard_graph, key=model_key)
                    hard_score = score_sign * float(hard_loss)
                    # For a hardening comparison, measure the gap against the
                    # underlying soft graph, not the hardened model input.
                    soft_loss = (
                        native_loss(graph, key=model_key)[0]
                        if "forward_hardness" in evaluation.aux else native_value
                    )
                    soft_score = score_sign * float(soft_loss)
                    log_row(readouts, {
                        "state": state,
                        **({"active_vae_slots": slot_maps[-1].tolist()} if variable_size else {}),
                        f"soft_{score_name}": soft_score,
                        f"hard_{score_name}": hard_score,
                        "hard_minus_soft_loss": float(hard_loss) - float(soft_loss),
                        **(
                            {"soft_minus_hard_score": soft_score - hard_score}
                            if model_name == "protenix-tiny"
                            else {f"hard_{name}": float(value) for name, value in hard_metrics.items()}
                        ),
                        **report,
                    })
                    checkpoint = output / "checkpoint.partial.npz"
                    np.savez_compressed(
                        checkpoint, X=atoms[-1], E_upper=bonds[-1], state=state,
                        model_key=model_key_data,
                        **(latent.arrays() if use_vae else {"eta_X": eta_X, "eta_E": eta_E}),
                    )
                    checkpoint.replace(output / "checkpoint.npz")

                if state < epochs:
                    if use_vae:
                        graph = latent.step(
                            evaluation,
                            lambda trial: evaluate_graph(current_loss, trial, model_key),
                            score=score_candidate if variable_size else None,
                        )
                    else:
                        graph = projected_step(evaluation, eta_X=eta_X, eta_E=eta_E).next_graph
                    if after_update is not None:
                        graph, operator_report = after_update(graph, state + 1)
                    completed += 1

        write_trajectory(output / "trajectory.npz")
        write_json(output / "manifest.json", manifest | {
            "status": "complete", "updates_performed": completed, "states_written": len(atoms),
        })
    except Exception as error:
        if atoms:
            write_trajectory(output / "trajectory.partial.npz")
        write_json(output / "manifest.json", manifest | {
            "status": "failed", "updates_performed": completed, "states_written": len(atoms),
            "error": f"{type(error).__name__}: {error}",
        })
        raise

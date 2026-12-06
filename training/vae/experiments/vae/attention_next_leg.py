"""Resume the epoch-48 VAE with wider atom attention and incidence bond attention."""

import argparse
from contextlib import nullcontext
from dataclasses import replace
import json
import os
from pathlib import Path
import time

import torch

from experiments.vae.encoder_upgrade_pilot import PILOT_RECIPE, effective_config
from latentmol.datasets.bulk_view import BalancedSparseCorpus
from latentmol.datasets.ordering import verify_canonical_training_cache
from latentmol.experiments import write_json
from latentmol.models import GraphAutoencoder
from latentmol.training.attention_expansion import expand_attention, expanded_attention_config
from latentmol.training.combined_continuation import _check_cuda_requirement, _load, _train
from latentmol.training.motif_activation import _digest
from latentmol.training.projected_continuation import _arm_identity, _read_resume, _student, projected_update


def inherited_config(base, recipe, source, state, fork):
    """Recover the exact objectives selected in the predecessor and verify the handoff."""
    prior = state["experiment_state"]["generated_bond_handoff"]
    if (_digest(prior) != fork["config_sha256"] or prior["experiment"] != "epoch48-generated-bond-successor"
            or prior["predecessor_sha256"] != fork["resume"]["sha256"]
            or prior["source_protocol"] != fork["source_config_sha256"]):
        raise ValueError("Mismatched generated-bond predecessor")
    identity = _arm_identity(base, fork["parent"]["sha256"], 3)
    config = effective_config(source, state, identity, recipe, state_identity=fork["config_sha256"])
    config["generated_roundtrip"] = dict(config["generated_roundtrip"], **prior["policy"])
    config["quality_panel"] = dict(config["quality_panel"], generated_cycle_bins=True)
    if (config["generated_roundtrip"] != fork["generated_roundtrip"] or config["quality_panel"] != fork["quality_panel"]
            or fork["motif_winner"] != state["experiment_state"]["motif_activation"]["winner"]):
        raise ValueError("Training losses or quality monitoring differ from the source fork")
    return config


def restore_expanded(directory, expected_sha256, template, source, payload, train_size,
                     expected_fork, experiment_state):
    """Authenticate an already-expanded checkpoint from the same training fork."""
    fork = json.loads((directory / "fork.json").read_bytes())
    fields = ("parent", "resume", "source_config_sha256", "generated_roundtrip",
              "motif_winner", "quality_panel", "attention")
    if any(fork[field] != expected_fork[field] for field in fields):
        raise ValueError("Expanded checkpoint belongs to a different attention training fork")
    history = fork.get("objective_continuations", [])
    identity = expected_fork["config_sha256"]
    for item in history:
        if item["training_fork"] != identity:
            raise ValueError("Broken objective continuation history")
        identity = _digest(item)
    if fork["config_sha256"] != identity:
        raise ValueError("Expanded checkpoint objective history differs from its receipt")
    if history:
        experiment_state = dict(experiment_state, objective_continuations=history)
    layout = expanded_attention_config(replace(template.config, extra_bond_rounds=3))
    template = GraphAutoencoder(template.spec, layout)
    receipt, state = _read_resume(directory / "latest.json", fork["config_sha256"], source,
                                  template, payload, 3, train_size)
    if (receipt["sha256"] != expected_sha256 or receipt["updates"] <= fork["resume"]["updates"]
            or state["experiment_state"] != experiment_state):
        raise ValueError("Expanded checkpoint digest, cursor or experiment state differs from the requested resume")
    return template, receipt, state


def run(args, *, pilot=None, continuation=None, update_fn=projected_update, evaluation_guard_factory=None,
        configure_student=None, resume_study=None, target_update=None):
    entered = time.monotonic()
    recipe = json.loads(PILOT_RECIPE.read_bytes())
    base = PILOT_RECIPE.with_name(recipe["source_recipe"])
    directory = args.source_dir.resolve(strict=True)
    output = args.output.resolve()
    if (args.config.resolve() != base.resolve() or output.exists() or output.is_relative_to(directory)
            or directory.is_relative_to(output)):
        raise ValueError("Unexpected training recipe or overlapping output directory")
    if not os.environ.get("LSB_JOBID", "").isdigit() or not torch.cuda.is_available():
        raise RuntimeError("Requires an allocated GPU")
    resuming = args.resume_expanded_from is not None
    if resuming != (args.resume_sha256 is not None):
        raise ValueError("Specify both the expanded segment directory and its checkpoint SHA-256")
    if resuming:
        previous = args.resume_expanded_from.resolve(strict=True)
        if output.is_relative_to(previous) or previous.is_relative_to(output):
            raise ValueError("Expanded checkpoint and new output directories must be disjoint")
    receipt = json.loads((directory / "latest.json").read_bytes())
    cutoff = json.loads((directory.parent / "cutover.json").read_bytes())
    if (cutoff["latest"] != receipt or cutoff["terminal_status"] not in {"DONE", "EXIT"}
            or cutoff["last_logged_update"] < receipt["updates"]):
        raise ValueError("Pinned checkpoint differs from the stopped worker's receipt")
    fork = json.loads((directory / "fork.json").read_bytes())
    source = json.loads(base.read_bytes())
    parent = fork["parent"]
    source["checkpoint"] = dict(path=parent["checkpoint"], sha256=parent["sha256"])
    allocation = source["execution"]
    segment = pilot or continuation
    if pilot is not None and continuation is not None:
        raise ValueError("Choose a diagnostic pilot or a production continuation")
    if segment and "gpu_cpus" in segment:
        if not resuming or segment["gpu_cpus"] < allocation["torch_threads"]:
            raise ValueError("Segment allocation must cover the configured CPU threads")
        allocation = dict(allocation, gpu_cpus=segment["gpu_cpus"])
    requirement = source["cuda_by_extra_rounds"]["3"]
    if segment and "allocation_queue" in segment:
        if os.environ.get("LSB_QUEUE") != segment["allocation_queue"]:
            raise RuntimeError("The GPU queue differs from the declared study allocation")
        requirement = segment["cuda_requirement"]
    _check_cuda_requirement(dict(source, execution=allocation, cuda_requirement=requirement))
    torch.set_num_threads(source["execution"]["torch_threads"])
    corpus = BalancedSparseCorpus(source["data"], expected_sha256=source["data_sha256"])
    data = corpus.split("train")
    verify_canonical_training_cache(data, range(16))
    old, payload, *references = _load(source, corpus, "cuda")
    if (len(data) != 60_000_000 or payload["config_sha256"] != source["parent_config_sha256"]
            or payload["continuation"]["updates"] != source["parent_updates"]):
        raise ValueError("Unexpected original training checkpoint or corpus")
    template = GraphAutoencoder(old.spec, replace(old.config, encoder_degree_features=True,
        encoder_graph_attention_layers=3, atom_refinement_dropout=source["atom_refinement_dropout"]))
    verified, state = _read_resume(directory / "latest.json", fork["config_sha256"], source,
                                   template, payload, 3, len(data))
    if verified != receipt:
        raise ValueError("Pinned source changed during restoration")
    config = inherited_config(base, recipe, source, state, fork)
    handoff = dict(experiment="epoch48-atom-and-bond-attention-v1", source_protocol=fork["config_sha256"],
                   predecessor_sha256=receipt["sha256"], initialization_seed=2026112507)
    identity = _digest(handoff)
    experiment_state = dict(state["experiment_state"], attention_graft=handoff)
    output_fork = dict(parent=parent, resume=receipt, config_sha256=identity,
                       source_config_sha256=fork["config_sha256"], generated_roundtrip=config["generated_roundtrip"],
                       motif_winner=fork["motif_winner"], quality_panel=config["quality_panel"],
                       wall_seconds=config["wall_seconds"], target_updates=config["leg_updates"], attention=handoff)
    if resuming:
        template, expanded_receipt, state = restore_expanded(previous, args.resume_sha256, template, source,
                                                             payload, len(data), output_fork, experiment_state)
        output_fork["expanded_resume"] = expanded_receipt
        experiment_state = dict(state["experiment_state"])
        identity = state["config_sha256"]
        if history := experiment_state.get("objective_continuations"):
            if pilot is None and continuation is None:
                raise ValueError("Resume this checkpoint with an explicit objective continuation policy")
            output_fork["objective_continuations"] = history
    if continuation is not None:
        if not resuming or evaluation_guard_factory is None:
            raise ValueError("Production objective changes require a saved checkpoint and an evaluation guard")
        if (expanded_receipt["updates"], expanded_receipt["sha256"]) != (
            continuation["checkpoint_updates"], continuation["checkpoint_sha256"]
        ):
            raise ValueError("Production continuation checkpoint differs from its recipe")
        change = dict(training_fork=identity, checkpoint=expanded_receipt, policy=continuation)
        history = [*experiment_state.get("objective_continuations", []), change]
        identity = _digest(change)
        experiment_state["objective_continuations"] = history
        config.update(leg_updates=continuation["updates"], wall_seconds=continuation["wall_seconds"])
        if "microbatch" in continuation:
            config["microbatch"] = continuation["microbatch"]
        output_fork.update(config_sha256=identity, objective_continuations=history,
                           target_updates=config["leg_updates"], wall_seconds=config["wall_seconds"])
    if pilot is not None:
        if not resuming:
            raise ValueError("A diagnostic pilot must start from a saved expanded checkpoint")
        config["quality_panel"] = dict(config["quality_panel"], **pilot["panel"])
        config["leg_updates"] = pilot["updates"]
        config["wall_seconds"] = pilot["wall_seconds"]
        if "training_seed" in pilot:
            config["shuffle_seed"] = pilot["training_seed"]
        if pilot["direct_motif"] is not None:
            config["direct_motif"] = pilot["direct_motif"]
        provenance = dict(pilot=pilot, checkpoint_sha256=expanded_receipt["sha256"],
                          training_fork=identity)
        experiment_state["direct_motif_pilot"] = provenance
        identity = _digest(provenance)
        output_fork.update(config_sha256=identity, diagnostic=provenance, quality_panel=config["quality_panel"],
                           target_updates=config["leg_updates"], wall_seconds=config["wall_seconds"])
    if resume_study is not None:
        template, state = resume_study(template, state, source, payload, len(data), identity)
    if target_update is not None:
        if state is None:
            raise ValueError("An absolute target update requires a restored training cursor")
        remaining = target_update - state["continuation"]["updates"]
        if not 0 < remaining <= config["leg_updates"]:
            raise ValueError("The absolute training target is outside the segment budget")
        config["leg_updates"] = remaining
        output_fork.update(target_updates=remaining, target_update=target_update)
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "fork.json", output_fork)

    def student(*inputs, **kwargs):
        model, optimizer, training, generators = _student(*inputs, **kwargs, count=3,
            seed=source["extension_seed"], atom_order=source["atom_order"])
        if pilot and "training_seed" in pilot:
            # Reseed after restoring AdamW and the saved RNG state. A pair uses
            # identical streams, while independent training replicates diverge.
            seed = pilot["training_seed"]
            torch.manual_seed(seed)
            for offset, key in enumerate(sorted(generators), start=1):
                generators[key].manual_seed(seed + offset)
        if not resuming:
            old_count = sum(p.numel() for p in model.parameters())
            expand_attention(model, optimizer, seed=handoff["initialization_seed"])
            count = sum(p.numel() for p in model.parameters())
            if (old_count, count) != (4_526_158, 5_058_652):
                raise RuntimeError(f"Unexpected parameter totals {old_count} -> {count}")
            write_json(output / "attention-graft.json", dict(start_update=receipt["updates"],
                       original_parameters=old_count, expanded_parameters=count, model=vars(model.config)))
        if configure_student is not None:
            configure_student(model, optimizer, output)
        if marker := os.environ.get("DBMOL_LAUNCH_READY"):
            write_json(Path(marker), dict(status="models_and_inputs_ready", job_id=os.environ["LSB_JOBID"],
                                          nonce=os.environ["DBMOL_LAUNCH_NONCE"]))
        return model, optimizer, replace(training, model=model.config), generators

    return _train(config, identity, data, (template, payload, *references), output, "cuda",
                  config["batch_size"], state, config["leg_updates"], entered + config["wall_seconds"],
                  config["microbatch"], validation=corpus.split("val"), student_factory=student,
                  teacher_factory=lambda *_: nullcontext(), update_fn=update_fn,
                  experiment_state=experiment_state, evaluation_guard_factory=evaluation_guard_factory)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--source-dir", required=True, type=Path)
    parser.add_argument("--resume-expanded-from", type=Path)
    parser.add_argument("--resume-sha256")
    parser.add_argument("--output", required=True, type=Path)
    run(parser.parse_args())

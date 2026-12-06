import copy
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from experiments.vae.margin_benchmark import paired_outcomes
from experiments.vae.margin_decisions import compare, select_combination, select_confirmation


def measurements():
    return dict(
        checkpoint="hash",
        training_seed=104,
        dataset_sha256="dataset",
        initial_panel_sha256="initial",
        validation_rows_sha256="rows",
        endpoint_seed=123,
        batch_size=240,
        microbatch_size=48,
        updates=512,
        prior_points=16384,
        validation_points=2048,
        midpoint_amide=40,
        seconds_per_update=5.0,
        metrics=dict(aromatic=100, amide=90, valid=800, argmax_valid=900, exact=400),
    )


def test_gate_requires_matching_seed_and_non_decreasing_quality():
    control = measurements()
    arm = copy.deepcopy(control)
    arm["metrics"]["aromatic"] += 10
    arm["seconds_per_update"] = 7.0
    result = compare(control, arm, 0.40)
    assert result["passed"]
    assert select_confirmation({"low": result, "high": result}) == "low"
    arm["metrics"]["exact"] -= 1
    assert not compare(control, arm, 0.40)["passed"]
    arm["training_seed"] += 1
    with pytest.raises(ValueError, match="training_seed"):
        compare(control, arm, 0.40)


def test_combination_needs_repeated_cross_motif_loss_and_credible_amide_gain():
    ctrl = measurements()
    treated = copy.deepcopy(ctrl)
    treated["metrics"].update(aromatic=118, amide=85)
    direct = {"comparisons": {"amide": {"categorical_distinct_motif_gain": 10, "overhead_fraction": 0.2}}}
    bad = compare(ctrl, treated, 0.4)
    neutral = compare(ctrl, ctrl, 0.4)
    assert select_combination({"low": bad, "high": neutral}, direct, 0.4) is None
    treated["midpoint_amide"] -= 1
    bad = compare(ctrl, treated, 0.4)
    assert select_combination({"low": bad, "high": neutral}, direct, 0.4) == "low"
    direct["comparisons"]["amide"]["categorical_distinct_motif_gain"] = 0
    assert select_combination({"low": bad, "high": neutral}, direct, 0.4) is None


def test_paired_outputs_count_motifs_and_exact_graph_reconstruction():
    base = dict(
        seed=7,
        validation_rows=[20, 21],
        targets=["CCC", "CCO"],
        categorical=["CC(=O)N", None],
        argmax=["CCC", None],
        reconstruction=["CCC", None],
    )
    arm = dict(base, categorical=[None, "c1ccccc1"], argmax=["CCC", "CCO"], reconstruction=["CC", "CCO"])
    pair = paired_outcomes(base, arm)
    assert pair == dict(
        argmax=dict(gained=1, lost=0),
        categorical=dict(gained=1, lost=1),
        sampled_aromatic=dict(gained=1, lost=0),
        sampled_amide=dict(gained=0, lost=1),
        reconstruction=dict(gained=1, lost=1),
    )
    with pytest.raises(ValueError):
        paired_outcomes(base, dict(arm, validation_rows=[21, 20]))


def test_arm_report_reads_training_events_and_counts_its_saved_endpoint(tmp_path, monkeypatch):
    """Exercise the reporting boundary with real decoding and RDKit on a tiny CPU VAE."""
    from dataclasses import asdict

    import torch
    from experiments.vae import margin_benchmark as bench
    from latentmol.chemistry import encode_smiles
    from latentmol.evaluation.evaluate import load_model
    from latentmol.models import GraphAutoencoder, ModelConfig
    from latentmol.representation import GraphSpec

    spec = GraphSpec(max_nodes=6)
    layout = ModelConfig(hidden=12, latent=8, layers=1, global_hidden=12, pair_hidden=6,
                         triangle_hidden=3, decoder_variant="triangle_refine", encoder_pooling="canonical")
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        model = GraphAutoencoder(spec, layout)
    recipe = bench.read(Path(bench.__file__).with_name("margin-benchmark.json"))
    parent = dict(updates=recipe["checkpoint_updates"], sha256=recipe["checkpoint_sha256"])
    recipe["endpoint"].update(prior_points=8, validation_points=2, batch_size=2)
    directory = tmp_path / "combined"
    smiles = ["CC", "CO", "CCC"]

    class Validation(list):
        split = "val"
        manifest = dict(dataset_sha256="fixture", provenance=dict(
            source_counts={"val": 0}, added_holdout_source="pubchem", added_holdouts_per_split=3))

    validation = Validation()
    validation.smiles = smiles
    for molecule in smiles:
        graph = encode_smiles(molecule, spec)
        validation.append(dict(
            atoms=torch.as_tensor(graph["atom_types"], dtype=torch.long),
            bonds=torch.as_tensor(graph["bond_types"], dtype=torch.long),
            charges=torch.as_tensor(graph["charges"], dtype=torch.long),
        ))

    def training_receipt(args, *, pilot, update_fn):
        assert args.output == directory and pilot["direct_motif"] == recipe["amide"]
        directory.mkdir()
        checkpoint = directory / "checkpoint.pt"
        torch.save(dict(format_version=1, model_state=model.state_dict(), model_config=asdict(layout),
                        graph_spec=spec.to_dict()), checkpoint)
        panels = [dict(updates=parent["updates"] + n, row=n * 240, seed=pilot["panel"]["seed"],
                       prior_valid=4, reconstruction_exact=1, validation_rows=[1, 2],
                       prior_categorical_motifs={"distinct_valid_amide": 9}) for n in (0, 128, 256, 512)]
        events = [dict(seconds=2) for _ in range(512)]
        for event in events[3::4]:
            event.update(auxiliary={"sites": 2}, direct_motif={"sites": 1, "inspected": 16})
        for name, data in (("quality-panel", panels), ("training", events)):
            (directory / (name + ".jsonl")).write_text("".join(json.dumps(row) + "\n" for row in data))
        return dict(batch_size=240, microbatch_size=48, segment_updates=512, updates=parent["updates"] + 512,
                    latest=dict(checkpoint=str(checkpoint), sha256="fixture"))

    monkeypatch.setattr(bench, "run", training_receipt)
    monkeypatch.setattr(bench, "read_model", lambda receipt: load_model(Path(receipt["checkpoint"]), "cpu")[0])
    result = bench.evaluate_arm(SimpleNamespace(), recipe, validation, parent, 0, "combined", 0.03,
                                None, [], directory)
    assert bench.read(directory / "arm-result.json") == result
    assert (result["active_aromatic_sites"], result["active_amide_sites"]) == (256, 128)
    assert result["midpoint_amide"] == 9 and result["seconds_per_update"] == 2
    draws = bench.read(directory / "endpoint/draws.json")
    assert len(draws["argmax"]) == len(draws["categorical"]) == result["prior_points"] == 8
    assert len(draws["targets"]) == len(draws["reconstruction"]) == result["validation_points"] == 2
    assert result["metrics"]["argmax_valid"] == sum(s is not None for s in draws["argmax"])
    assert result["metrics"]["exact"] == sum(a == b for a, b in zip(draws["reconstruction"], draws["targets"], strict=True))


def test_stage_wiring_and_automatic_replication(tmp_path, monkeypatch):
    from experiments.vae import margin_benchmark as bench

    recipe_path = Path(bench.__file__).with_name("margin-benchmark.json")
    recipe = bench.read(recipe_path)
    parent = dict(updates=recipe["checkpoint_updates"], sha256=recipe["checkpoint_sha256"])
    (tmp_path / "latest.json").write_text(json.dumps(parent))
    source = tmp_path / "config.json"
    source.write_text(json.dumps(dict(execution=dict(torch_threads=2), data="mock", data_sha256="sample")))
    args = SimpleNamespace(
        pilot=recipe_path,
        config=source,
        resume_expanded_from=tmp_path,
        resume_sha256=parent["sha256"],
        stage="screen",
        output=tmp_path / "screen",
    )
    monkeypatch.setattr(bench, "BalancedSparseCorpus", lambda *a, **k: SimpleNamespace(split=lambda _: None))
    monkeypatch.setattr(bench, "read_model", lambda *a: object())
    monkeypatch.setattr(bench, "MarginProtocol", lambda *a, **k: SimpleNamespace(audit={}))
    monkeypatch.setattr(bench, "build_sites", lambda *a: ([], {}))
    calls = []

    def arm(args, recipe, validation, receipt, index, name, weight, protocol, heldout, directory):
        calls.append((index, name, weight))
        result = measurements()
        result["training_seed"] = recipe["training_seeds"][index]
        if weight:
            result["metrics"]["aromatic"] += 10
            result["metrics"]["amide"] -= 1
            result["midpoint_amide"] -= 1
        if name in ("amide", "combined"):
            result["metrics"]["amide"] += 5
        (directory / "endpoint").mkdir(parents=True)
        bench.write_json(directory / "arm-result.json", result)
        bench.write_json(
            directory / "endpoint/draws.json",
            dict(seed=10, validation_rows=[], targets=[], argmax=[], categorical=[], reconstruction=[]),
        )
        return result

    monkeypatch.setattr(bench, "evaluate_arm", arm)
    bench.main(args)
    assert calls == [(0, "control", 0), (0, "low", 0.03), (0, "high", 0.06)]
    args.screen = args.output
    args.stage, args.output = "confirm", tmp_path / "confirm"
    bench.main(args)
    assert calls[-4:] == [(1, "control", 0), (1, "low", 0.03), (2, "control", 0), (2, "low", 0.03)]
    assert bench.read(args.output / "comparison.json")["passed_all_three"]
    args.stage, args.output = "combined", tmp_path / "combined"
    args.amide_result = tmp_path / "amide.json"
    bench.write_json(
        args.amide_result,
        dict(
            arms=dict(control=dict(start=parent["updates"])),
            comparisons=dict(amide=dict(categorical_distinct_motif_gain=12, overhead_fraction=0.2)),
        ),
    )
    bench.main(args)
    assert calls[-2:] == [(0, "amide", 0), (0, "combined", 0.03)]
    assert bench.read(args.output / "comparison.json")["both_motifs_and_quality"]


def test_cpu_callbacks_only_submit_if_evidence_qualifies(tmp_path, monkeypatch):
    import hashlib
    from experiments.vae import submit_margin_benchmark as submit

    def store(path, value):
        path.write_text(json.dumps(value))

    recipe = {"checkpoint_sha256": "source-hash", "checkpoint_updates": 10, "max_overhead_fraction": 0.4}
    for file in ("source.tar.gz", "submit_margin_benchmark.py", "margin_decisions.py"):
        (tmp_path / file).write_bytes(b"fixture")
    store(tmp_path / "margin-benchmark.json", recipe)
    sha = lambda name: hashlib.sha256((tmp_path / name).read_bytes()).hexdigest()
    store(
        tmp_path / "release.json",
        dict(
            sha256=sha("source.tar.gz"),
            amide_result=str(tmp_path / "amide.json"),
            files={
                n: sha(n)
                for n in ("submit_margin_benchmark.py", "margin_decisions.py", "margin-benchmark.json")
            },
        ),
    )
    store(
        tmp_path / "amide.json",
        dict(
            arms=dict(control=dict(start=10)),
            comparisons=dict(amide=dict(categorical_distinct_motif_gain=8, overhead_fraction=0.02)),
        ),
    )
    out = tmp_path / "screen"
    out.mkdir()
    ctrl = measurements()
    no_gain = compare(ctrl, ctrl, 0.4)
    screen = dict(
        stage="screen",
        recipe=recipe,
        checkpoint=dict(sha256="source-hash"),
        comparisons=dict(low=no_gain, high=no_gain),
    )
    store(out / "comparison.json", screen)
    observed = []
    monkeypatch.setattr(submit, "gpu_command", lambda root, manifest, stage: [stage])
    monkeypatch.setattr(submit, "submit_once", lambda root, stage, argv: observed.append(stage) or 101)
    for stage in ("confirm", "combined"):
        submit.main(tmp_path, stage)
        assert submit.read(tmp_path / (stage + ".decision.json"))["selected"] is None
    assert observed == []
    arm = copy.deepcopy(ctrl)
    arm["metrics"].update(aromatic=112, amide=84)
    arm["midpoint_amide"] -= 2
    screen["comparisons"]["low"] = compare(ctrl, arm, 0.4)
    store(out / "comparison.json", screen)
    for stage in ("confirm", "combined"):
        submit.main(tmp_path, stage)
        assert submit.read(tmp_path / (stage + ".decision.json"))["job"] == 101
    assert observed == ["confirm", "combined"]

"""Production-batch aromatic screen, conditional seed replication and amide interaction."""

import argparse
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import time

import torch
from rdkit import Chem, rdBase
from rdkit.Chem import rdMolDescriptors

from experiments.vae.aromatic_margin import MarginProtocol
from experiments.vae.aromatic_replay import score_ring_bank
from experiments.vae.attention_next_leg import run
from experiments.vae.direct_motif_pilot import read_events, summarize
from experiments.vae.margin_decisions import compare, select_confirmation, select_combination
from experiments.vae.whole_ring import build_sites
from experiments.vae.whole_ring_pilot import read_model
from latentmol.datasets.bulk_view import BalancedSparseCorpus
from latentmol.experiments import write_json
from latentmol.guidance.motif_completion import AMIDE
from latentmol.training.occupancy_monitor import OccupancyMonitor
from latentmol.training.projected_continuation import projected_update


def read(path):
    return json.loads(path.read_bytes())


def paired_outcomes(reference, treatment):
    if (
        reference["validation_rows"] != treatment["validation_rows"]
        or reference["targets"] != treatment["targets"]
        or reference["seed"] != treatment["seed"]
    ):
        raise ValueError("Mismatched raw evaluation panels")

    @lru_cache(maxsize=40000)
    def sampled(s):
        mol = Chem.MolFromSmiles(s) if s else None
        return (
            mol is not None,
            bool(mol and rdMolDescriptors.CalcNumAromaticRings(mol)),
            bool(mol and mol.HasSubstructMatch(AMIDE)),
        )

    result = {
        key: dict(gained=0, lost=0)
        for key in ("argmax", "categorical", "sampled_aromatic", "sampled_amide", "reconstruction")
    }

    def count(key, old, new):
        result[key]["gained"] += int(new and not old)
        result[key]["lost"] += int(old and not new)

    for field in ("argmax", "categorical", "reconstruction"):
        for i, (a, b) in enumerate(zip(reference[field], treatment[field], strict=True)):
            if field == "reconstruction":
                old, new = a == reference["targets"][i], b == reference["targets"][i]
            elif field == "categorical":
                with rdBase.BlockLogs():
                    old, new = sampled(a), sampled(b)
                for key, left, right in zip(("categorical", "sampled_aromatic", "sampled_amide"), old, new):
                    count(key, left, right)
                continue
            else:
                old, new = bool(a), bool(b)
            count(field, old, new)
    return result


def evaluate_arm(args, recipe, validation, receipt, index, arm, weight, protocol, heldout, directory):
    seed = recipe["training_seeds"][index]
    panel = dict(recipe["monitor"], seed=recipe["monitor_seeds"][index])
    amide = recipe["amide"] if arm in {"amide", "combined"} else None
    pilot = dict(
        updates=recipe["updates"],
        panel=panel,
        wall_seconds=recipe["arm_seconds"],
        gpu_cpus=recipe["gpu_cpus"],
        direct_motif=amide,
        training_seed=seed,
        aromatic_weight=weight,
        arm=arm,
        bank_seed=recipe["bank_seeds"][index],
    )

    def update(
        config,
        model,
        reference,
        optimizer,
        hard,
        training,
        composition,
        teacher,
        generators,
        absolute,
        epoch,
        microbatch,
    ):
        aux = (
            protocol.auxiliary("margin", model, absolute - receipt["updates"], weight=weight)
            if weight
            else None
        )
        return projected_update(
            config,
            model,
            reference,
            optimizer,
            hard,
            training,
            composition,
            teacher,
            generators,
            absolute,
            epoch,
            microbatch,
            auxiliary_before_clip=aux,
        )

    report = run(argparse.Namespace(**(vars(args) | {"output": directory})), pilot=pilot, update_fn=update)
    checkpoint = report["latest"]
    if (
        report["batch_size"] != 240
        or report["microbatch_size"] != 48
        or report["segment_updates"] != recipe["updates"]
        or report["updates"] != receipt["updates"] + recipe["updates"]
    ):
        raise RuntimeError("Incomplete or incorrectly shaped matched training arm")
    warm = recipe["warmup_updates"]
    summary = summarize(directory, warm)
    panels = read_events(directory / "quality-panel.jsonl")
    if [p["updates"] - receipt["updates"] for p in panels] != [0, 128, 256, 512]:
        raise RuntimeError("Missing matched training quality check")
    rows = read_events(directory / "training.jsonl")
    aux = [x["auxiliary"] for x in rows if "auxiliary" in x]
    direct_sites = sum(x["direct_motif"]["sites"] for x in rows if "direct_motif" in x)
    if (weight and (len(aux) != recipe["updates"] // 4 or not sum(x["sites"] for x in aux))) or (
        amide and not direct_sites
    ):
        raise RuntimeError("No active motif targets or incorrect auxiliary cadence")

    endpoint = directory / "endpoint"
    endpoint.mkdir()
    model = read_model(checkpoint)
    policy = dict(recipe["endpoint"], seed=recipe["endpoint_seeds"][index])
    monitor = OccupancyMonitor(policy, validation, model, endpoint, report["updates"])
    monitor.record(model, {"updates": report["updates"]}, force=True, draws_path=endpoint / "draws.json")
    (final,) = read_events(endpoint / "quality-panel.jsonl")
    sampled = final["prior_categorical_motifs"]
    metrics = dict(
        aromatic=sampled["distinct_valid_aromatic"],
        amide=sampled["distinct_valid_amide"],
        valid=sampled["valid"],
        argmax_valid=final["prior_valid"],
        exact=final["reconstruction_exact"],
        scaffolds=sampled["distinct_nonempty_scaffolds"],
        three_membered=sampled["molecules_by_ring_size"].get("3", 0),
    )
    initial = {
        key: panels[0][key]
        for key in ("updates", "row", "seed", "prior_valid", "reconstruction_exact", "validation_rows")
    }
    result = dict(
        arm=arm,
        training_seed=seed,
        endpoint_seed=policy["seed"],
        checkpoint=receipt["sha256"],
        output_sha256=checkpoint["sha256"],
        dataset_sha256=final["dataset_sha256"],
        initial_panel_sha256=hashlib.sha256(json.dumps(initial, sort_keys=True).encode()).hexdigest(),
        validation_rows_sha256=hashlib.sha256(json.dumps(final["validation_rows"]).encode()).hexdigest(),
        batch_size=report["batch_size"],
        microbatch_size=report["microbatch_size"],
        updates=report["segment_updates"],
        prior_points=final["prior_points"],
        validation_points=final["validation_points"],
        seconds_per_update=summary["seconds_per_update"],
        midpoint_amide=panels[2]["prior_categorical_motifs"]["distinct_valid_amide"],
        metrics=metrics,
        heldout_sites=score_ring_bank(model, heldout),
        active_aromatic_sites=sum(x["sites"] for x in aux),
        active_amide_sites=direct_sites,
    )
    write_json(directory / "arm-result.json", result)
    return result


def main(args):
    recipe = read(args.pilot)
    receipt = read(args.resume_expanded_from / "latest.json")
    if (receipt["updates"], receipt["sha256"]) != (
        recipe["checkpoint_updates"],
        recipe["checkpoint_sha256"],
    ) or args.resume_sha256 != receipt["sha256"]:
        raise ValueError("This experiment requires the pinned source checkpoint")
    source = read(args.config)
    torch.set_num_threads(source["execution"]["torch_threads"])
    corpus = BalancedSparseCorpus(source["data"], expected_sha256=source["data_sha256"])
    validation = corpus.split("val")
    screen = None
    if args.stage == "screen":
        indices, arms = [0], ["control", "low", "high"]
    else:
        screen = read(args.screen / "comparison.json")
        if screen["recipe"] != recipe or screen["checkpoint"] != receipt or screen["stage"] != "screen":
            raise ValueError("Mismatched screen results")
        if args.stage == "confirm":
            selected = select_confirmation(screen["comparisons"])
            indices, arms = [1, 2], ["control", selected]
        else:
            direct = read(args.amide_result)
            if direct["arms"]["control"]["start"] != receipt["updates"]:
                raise ValueError("Amide diagnostic used a different starting update")
            selected = select_combination(screen["comparisons"], direct, recipe["max_overhead_fraction"])
            indices, arms = [0], ["amide", "combined"]
        if not selected:
            raise ValueError("Conditional stage did not qualify")
    args.output.mkdir(parents=True, exist_ok=False)
    repeats = {}
    for index in indices:
        out = args.output / f"seed-{index}"
        out.mkdir()
        t0 = time.perf_counter()
        starting = read_model(receipt, args.resume_sha256)
        protocol = MarginProtocol(starting, seed=recipe["bank_seeds"][index])
        prep = time.perf_counter() - t0
        heldout, counts = build_sites(starting, 4096, recipe["endpoint_seeds"][index] + 500)
        write_json(
            out / "banks.json", dict(training=protocol.audit, heldout=counts, training_bank_seconds=prep)
        )
        del starting
        torch.cuda.empty_cache()
        reports, comparisons = {}, {}
        baseline_root = args.screen / "seed-0/control" if args.stage == "combined" else out / "control"
        for arm in arms:
            dose = selected if arm == "combined" else arm
            report = evaluate_arm(
                args,
                recipe,
                validation,
                receipt,
                index,
                arm,
                recipe["weights"].get(dose, 0.0),
                protocol,
                heldout,
                out / arm,
            )
            reports[arm] = report
            if arm != "control":
                control = read(baseline_root / "arm-result.json")
                result = compare(control, report, recipe["max_overhead_fraction"])
                result["paired"] = paired_outcomes(
                    read(baseline_root / "endpoint/draws.json"), read(out / arm / "endpoint/draws.json")
                )
                result["overhead_with_training_bank"] = (
                    report["seconds_per_update"]
                    + (prep / report["updates"] if dose in recipe["weights"] else 0.0)
                ) / control["seconds_per_update"] - 1
                comparisons[arm] = result
            torch.cuda.empty_cache()
        repeats[str(index)] = dict(reports=reports, comparisons=comparisons)
        write_json(out / "comparison.json", repeats[str(index)])
    result = dict(stage=args.stage, checkpoint=receipt, recipe=recipe, seeds=repeats)
    if args.stage == "screen":
        result.update(comparisons=comparisons, selected=select_confirmation(comparisons))
    elif args.stage == "confirm":
        result.update(
            selected=selected,
            passed_all_three=all(x["comparisons"][selected]["passed"] for x in repeats.values())
            and screen["comparisons"][selected]["passed"],
        )
    else:
        base_aromatic = screen["seeds"]["0"]["reports"][selected]
        combined = reports["combined"]
        result.update(
            aromatic_arm=selected,
            versus_aromatic=compare(base_aromatic, combined, recipe["max_overhead_fraction"]),
            versus_amide=compare(reports["amide"], combined, recipe["max_overhead_fraction"]),
            both_motifs_and_quality=comparisons["combined"]["passed"]
            and comparisons["combined"]["delta"]["amide"] > 0,
        )
    write_json(args.output / "comparison.json", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("config", "pilot", "source-dir", "resume-expanded-from", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--resume-sha256", required=True)
    parser.add_argument("--stage", choices=("screen", "confirm", "combined"), required=True)
    parser.add_argument("--screen", type=Path)
    parser.add_argument("--amide-result", type=Path)
    main(parser.parse_args())

"""Matched rank-16 Newton pilot with an optional frozen hard-graph blend."""

import argparse
import base64
import gzip
import json
import os
from pathlib import Path
import subprocess
from time import monotonic

import numpy as np
import torch

from latentmol.chemistry import MoleculeRejected, encode_smiles
from latentmol.evaluation.evaluate import load_model
from latentmol.representation import HardGraphBatch

from .argmax_blend import decode, file_sha256, graph_id, hard_from_graph, read_state, write_json
from .approximate import batch_scorer, block_krylov16
from .curvature import PROPORTIONAL_EIGEN_FLOOR, newton_direction
from .discrete_first import fixed_anchor_transform, gradient, walk
from .timed_benchmark import TimedProtenix
from .trajectory import _observe, check_model
from .trust_pilot import SEEDS, permute

STEPS = 10
ARMS = {"relaxed": 0.0, "anchor": 0.5}
ORDER_SEED = 520761


def rescore(scorer, model, mask, orders, smiles):
    try:
        labels = encode_smiles(smiles, model.spec)
    except MoleculeRejected as exc:
        return {"error": str(exc)}
    hard = HardGraphBatch(
        *(torch.from_numpy(labels[k])[None].long() for k in ("atom_types", "charges", "bond_types"))
    )
    if not torch.equal(hard.atoms[0] != 0, mask):
        raise ValueError("Re-encoding changed the occupied slots")
    graph = hard.to_relaxed(model.spec)
    if _observe(graph, None, mask, model.spec)["smiles"] != smiles:
        raise ValueError("Re-encoding changed the hard molecule")
    values = [scorer.value(permute(graph, mask, order)) for order in orders]
    if not np.isfinite(values).all():
        raise FloatingPointError("Nonfinite held-out score")
    return {"values": values}


def screen_directions(args, model, scorer, mask, reference, dest):
    """Score proposed directions at identical norms from fixed off-trajectory centers."""
    rows = []
    sizes = (0.5, 0.25, 0.125, 0.0625, 0.03125)
    for seed in SEEDS:
        paired = args.output / f"paired-{seed}"
        contract = read_state(paired / "contract.json")
        if (
            contract["native"] != reference["native"]
            or contract["active_slots"] != reference["active_slots"]
        ):
            raise ValueError("Screen centers use different scorer inputs")
        for step in (6, 5, 4, 3, 2, 1, 0):
            path = paired / (f"newton/step-{step:04d}.json" if step else "founder.json")
            r = read_state(path)
            if r["valid"]:
                break
        z = np.asarray(r["latent"], dtype=np.float32)
        soft = decode(model, mask, z)
        hard = hard_from_graph(soft).to_relaxed(model.spec)
        center_hard = scorer.value(hard)
        center_soft = scorer.value(soft)
        if max(abs(center_hard - r["hard_contact"]), abs(center_soft - r["contact"])) > 2e-5:
            raise ValueError("Changed screen center scores")
        key = graph_id(soft)
        visited = {key: center_hard}
        unblended = None
        for weight in (0.0, 0.5, 0.8):
            start = monotonic()
            transform = fixed_anchor_transform(hard, weight) if weight else None
            value, g = gradient(model, scorer, mask, z, transform=transform)
            scale = 1 / (1 - weight)
            g *= scale
            if np.linalg.norm(g) == 0:
                rows.append(dict(seed=seed, step=step, weight=weight, reason="flat gradient"))
                continue

            def probes(group):
                for v, f in batch_scorer(model, scorer, mask, group, transform=transform):
                    yield v * scale, f * scale

            q, raw, _ = block_krylov16(z, g, probes, 0.0025)
            p, _, _, diagnostics = newton_direction(
                raw, q.T @ g, None, minimum_eigenvalue=PROPORTIONAL_EIGEN_FLOOR
            )
            direction = q @ p
            direction /= np.linalg.norm(direction)
            if weight == 0.0:
                unblended = direction
            trials = []
            n_hard = 0
            for length in sizes:
                point = (z + length * direction).astype(np.float32)
                candidate = decode(model, mask, point)
                obs = _observe(candidate, None, mask, model.spec)
                ident = graph_id(candidate)
                if obs["valid"] and ident not in visited:
                    visited[ident] = scorer.value(hard_from_graph(candidate).to_relaxed(model.spec))
                    n_hard += 1
                h = visited[ident] if obs["valid"] else None
                trials.append(
                    dict(
                        norm=length,
                        valid=obs["valid"],
                        changed=ident != key,
                        hard_gain=center_hard - h if h is not None else None,
                        relaxed_gain=center_soft - scorer.value(candidate),
                    )
                )
            rows.append(
                dict(
                    seed=seed,
                    step=step,
                    weight=weight,
                    source=file_sha256(path),
                    center_gap=center_hard - value,
                    cosine=float(unblended @ direction) if unblended is not None else None,
                    trials=trials,
                    probes=2 * q.shape[1],
                    hard_calls=n_hard,
                    diagnostics=diagnostics,
                    seconds=monotonic() - start,
                )
            )
            write_json(dest / "proposals.json", rows)
            print(f"Screened {seed} at step {step}, weight {weight}", flush=True)


def cohort_latent(args, reference):
    source = (
        args.output.parent
        / "brd4-optimizers-100x60-v2"
        / f"slot-{args.cohort_slot:03d}"
        / "triplet.json.gz"
    )
    with gzip.open(source, "rt") as f:
        record = json.load(f)
    if (
        not record["finished"]
        or record["index"] != args.cohort_slot
        or record["slots"] != reference["active_slots"]
        or not record["founder"]["valid"]
    ):
        raise ValueError("Invalid cohort founder")
    value = np.frombuffer(base64.b64decode(record["founder"]["latent"], validate=True), dtype="<f4")
    if value.shape != (256,) or not np.isfinite(value).all():
        raise ValueError("Invalid cohort latent")
    return record["seed"], value.tolist(), record["founder"]["smiles"], file_sha256(source)


def run(args):
    started = monotonic()
    torch.set_num_threads(4)
    plan = read_state(args.plan)
    if (
        file_sha256(args.plan) != args.plan_sha256
        or file_sha256(args.checkpoint) != plan["checkpoint_sha256"]
    ):
        raise ValueError("Changed model inputs")
    model, _ = load_model(args.checkpoint, "cpu")
    model.eval().requires_grad_(False)
    paired = args.output / f"paired-{args.seed}"
    reference = read_state(paired / "contract.json")
    founder = read_state(paired / "founder.json")
    check_model(model, reference["vae"])
    mask = torch.zeros(model.spec.max_nodes, dtype=torch.bool)
    mask[reference["active_slots"]] = True
    rates = read_state(args.output.parent / "20261129-vae-krylov16b4-seed17-01" / "contract.json")[
        "learning_rates"
    ]
    config = read_state(Path("experiments/latent-design/protenix-vae/native-dtu.json"))
    config["expected_model_digest"] = reference["native"]["model_digest"]
    config["cache_dir"] = str(args.control.parent / "cache")
    actual_seed = args.seed
    founder_source = file_sha256(paired / "founder.json")
    if args.cohort_slot is not None:
        actual_seed, latent, smiles, founder_source = cohort_latent(args, reference)
        founder = dict(step=0, latent=latent, smiles=smiles, valid=True)
        suffix = f"slot-{args.cohort_slot:03d}"
    else:
        suffix = "screen" if args.screen else str(args.seed)
    dest = args.output / f"rank16-anchor-{suffix}"
    dest.mkdir()
    rng = np.random.default_rng(ORDER_SEED)
    orders = [rng.permutation(int(mask.sum())) for _ in range(12)]
    relaxed_first = args.seed == 18 or args.cohort_slot == 31
    arm_order = list(ARMS) if relaxed_first else list(reversed(ARMS))
    with TimedProtenix(
        model.spec,
        mask,
        command=[plan["mosaic_python"], "-m", __package__ + ".base_native"],
        config=config,
        stderr_path=dest / "native.log",
        startup_timeout=600,
        timeout=900,
    ) as scorer:
        if scorer.identity != reference["native"]:
            raise ValueError("Changed Base scoring context")
        if args.cohort_slot is not None:
            graph = decode(model, mask, founder["latent"])
            observation = _observe(graph, None, mask, model.spec)
            if not observation["valid"] or observation["smiles"] != founder["smiles"]:
                raise ValueError("Cohort founder did not decode to its saved molecule")
            founder.update(
                contact=scorer.value(graph),
                hard_contact=scorer.value(hard_from_graph(graph).to_relaxed(model.spec)),
            )
        write_json(
            dest / "contract.json",
            dict(
                job=os.environ["LSB_JOBID"],
                manifest=args.manifest,
                hardware=subprocess.check_output(
                    ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], text=True
                ).strip(),
                checkpoint=plan["checkpoint_sha256"],
                seed=actual_seed,
                cohort_slot=args.cohort_slot,
                mode="equal_length" if args.screen else "trajectory",
                rank=16,
                fd_step=0.0025,
                case_order=arm_order,
                weights=ARMS,
                attempts=STEPS,
                latent_step_cap=0.5,
                rate=rates["hessian"],
                orders=[p.tolist() for p in orders],
                setup_s=monotonic() - started,
                source_founder=founder_source,
            ),
        )
        checked = {}
        if args.screen:
            screen_directions(args, model, scorer, mask, reference, dest)
        else:
            for key in arm_order:
                print(f"Starting {actual_seed} {key}", flush=True)
                rows = walk(
                    model,
                    scorer,
                    mask,
                    founder,
                    False,
                    dest / (key + ".json"),
                    newton_rate=rates["hessian"],
                    steps=STEPS,
                    anchor_weight=ARMS[key],
                )
                print(f"Completed {actual_seed} {key} {rows[-1]['hard_contact']:.6f}", flush=True)
            # Freeze the selections before checking new slot assignments. Also score the
            # prefix-end hard winners to compare early progress with the same holdout.
            molecules = {founder["smiles"]}
            for key in ARMS:
                rows = read_state(dest / (key + ".json"))
                for update in (1, 3, 5, STEPS):
                    molecules.add(rows[update]["smiles"])
            checked = {s: rescore(scorer, model, mask, orders, s) for s in sorted(molecules)}
            write_json(dest / "heldout.json", checked)
        check_model(model, reference["vae"])
    write_json(
        dest / "finished.json",
        dict(
            native_shutdown=scorer.shutdown_status,
            attempts=STEPS,
            total_s=monotonic() - started,
            rescored=len(checked),
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("plan", "checkpoint", "control", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    for key in ("plan-sha256", "manifest"):
        parser.add_argument("--" + key, required=True)
    parser.add_argument("--seed", type=int, choices=SEEDS, required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--screen", action="store_true")
    mode.add_argument("--cohort-slot", type=int, choices=(31, 32))
    run(parser.parse_args())

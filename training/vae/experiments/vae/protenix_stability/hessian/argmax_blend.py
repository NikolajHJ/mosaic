"""Replay and optimize mixtures of T=1 decoder probabilities and their one-hot labels."""

import argparse
import hashlib
import math
import os
from pathlib import Path
import subprocess

import numpy as np
import torch

from latentmol.design.latent_protenix import LatentDesignConfig, _model_identity, evaluate_point, hard_from_graph
from latentmol.evaluation.evaluate import load_model
from latentmol.experiments import file_sha256, write_json
from latentmol.graph_policy import graph_from_decoder
from latentmol.representation import RelaxedGraph

from .approximate import BLOCK_SEED
from .cooling_pilot import feature_errors
from .curvature import PROPORTIONAL_EIGEN_FLOOR
from .one_update import NO_REPAIR, SCALES, STEP
from .prior_cooling import UPDATES, WARM_UPDATES, run_arms
from .rescore_argmax import score_batch
from .summarize_prior_cooling import compare_seed
from .timed_benchmark import TimedProtenix
from .trajectory import check_model, initial_state, one_iteration, read_state


FIELDS = ("atoms", "charges", "bonds")
FRACTIONS = (0., .5, .8, .95)


def hard_fraction(step):
    return .8 * (max(0, step - WARM_UPDATES) / (UPDATES - WARM_UPDATES))


def mix(soft, hard, fraction):
    if fraction == 0:
        return soft
    return RelaxedGraph(*(torch.lerp(getattr(soft, k), getattr(hard, k).detach(), fraction) for k in FIELDS))


@torch.no_grad()
def decode(model, active, z, temperature=1.):
    point = torch.as_tensor(z, dtype=torch.float32).reshape(1, 256)
    return graph_from_decoder(model.decode(point), model.spec, fixed_active=active, temperature=temperature)


def graph_id(graph):
    labels = hard_from_graph(graph)
    return hashlib.sha256(b"".join(getattr(labels, k).numpy().tobytes() for k in FIELDS)).hexdigest()


def observe(model, scorer, active, z, fraction):
    soft = decode(model, active, z)
    hard = hard_from_graph(soft).to_relaxed(model.spec)
    mixed = mix(soft, hard, fraction)
    value, warm, discrete = score_batch(scorer, [mixed, soft, hard])
    return dict(hard_fraction=fraction, temperature=1., scheduled_contact=value, warm_contact=warm,
                hard_contact=discrete, gap=discrete-value, warm_gap=discrete-warm,
                hard_graph_sha256=graph_id(soft), **feature_errors(mixed, hard, active, model.spec))


def advance(method, previous, step, fraction, path, model, scorer, active, design, rates):
    anchor = hard_from_graph(decode(model, active, previous["latent"])).to_relaxed(model.spec)

    def local(soft):
        return mix(soft, anchor, fraction)

    def center(z, index):
        return evaluate_point(model, lambda graph: scorer(local(graph)), torch.from_numpy(z[None]),
                              active, design, index, target_bundle=NO_REPAIR)

    def trial(z, schedule):
        soft = decode(model, active, z)
        candidate = hard_from_graph(soft).to_relaxed(model.spec)
        value = scorer.value(mix(soft, candidate, fraction))
        if not math.isfinite(value):
            raise FloatingPointError("Nonfinite mixed trial loss")
        return dict(binding=value, chemistry=0., graph=soft, schedule=schedule)

    scale = 1 / (1 - fraction)
    row = one_iteration(method, previous, step, model, scorer, active, design, path, rates=rates,
                        hessian_proposal="block-krylov16", batch_width=4, save_matrix=False,
                        evaluate_center=center, evaluate_trials=trial, probe_transform=local, derivative_scale=scale)
    row.update(observe(model, scorer, active, row["latent"], fraction))
    row["derivative_scale"] = scale
    if not math.isclose(row["scheduled_contact"], row["contact"], abs_tol=2e-5):
        raise ValueError("Candidate blend does not reproduce its committed loss")
    return row


def references(args):
    yield 17, args.runs / "20261129-vae-krylov16b4-seed17-01", args.block
    for seed, index in ((18, 1), (29, 3)):
        root = args.runs / f"20261130-vae-krylov16-multistart-01/initial-{index}/block-krylov16"
        yield seed, root, args.founders / f"initial-{index}.npz"


def replay_cases(args, model, refs):
    for seed, (root, _, active) in refs.items():
        for step in range(0, 101, 10):
            path = root / ("founder.json" if step == 0 else f"hessian/step-{step:04d}.json")
            yield "soft", seed, "hessian", step, active, path
    reference = read_state(refs[17][0] / "contract.json")
    for seed in (2101, 2102, 2103):
        root = args.runs / f"20261202-protenix-prior-cooling-01/seed-{seed}"
        settings = read_state(root / "contract.json")
        if any(settings[k] != reference[k] for k in ("native", "checkpoint", "vae", "plan")):
            raise ValueError(f"Different replay context for cooled seed {seed}")
        active = torch.zeros_like(refs[17][2])
        active[settings["active_slots"]] = True
        if int(active.sum()) != 25:
            raise ValueError("Cooled endpoint mask changed")
        for method in ("gradient", "hessian"):
            yield "cooled", seed, method, 100, active, root / f"{method}-cooled/step-0100.json"


def screen(args, model, scorer, refs):
    rows = []
    for panel, seed, method, step, active, path in replay_cases(args, model, refs):
        state = read_state(path)
        soft = decode(model, active, state["latent"])
        cold = decode(model, active, state["latent"], .35)
        hard = hard_from_graph(soft).to_relaxed(model.spec)
        graphs = [mix(soft, hard, a) for a in FRACTIONS]
        digest = graph_id(soft)
        if (any(graph_id(g) != digest for g in [*graphs, cold]) or
                state.get("hard_graph_sha256", digest) != digest):
            raise ValueError(f"Changed argmax at {path}")
        scores = score_batch(scorer, graphs, active)
        discrete, cooled = score_batch(scorer, [hard, cold], active)
        recorded = state["warm_contact"] if panel == "cooled" else state["contact"]
        rows.append(dict(panel=panel, seed=seed, method=method, step=step, source_sha256=file_sha256(path),
                         valid=state["valid"], argmax=discrete, cooled=cooled, losses=scores,
                         abs_gaps=[abs(v-discrete) for v in scores], warm_replay_delta=scores[0]-recorded,
                         features=[feature_errors(g, hard, active, model.spec) for g in graphs]))
    if len(rows) != 39:
        raise ValueError("Incomplete replay panel")
    write_json(args.output / "replay.json", dict(fractions=FRACTIONS, rows=rows))
    return dict(points=len(rows), native_batches=2*len(rows))


def run(args):
    modes = ("cheap_pilot", "trust_pilot", "nearby_pilot")
    if any(getattr(args, flag, False) for flag in modes):
        if getattr(args, "gap", None) != "base" or args.case == "screen" or args.vina_labels:
            raise ValueError("Research pilots require one Base seed without Vina labels")
    plan = read_state(args.plan)
    if file_sha256(args.plan) != args.plan_sha256 or file_sha256(args.checkpoint) != plan["checkpoint_sha256"]:
        raise ValueError("Frozen plan or VAE checkpoint changed")
    torch.set_num_threads(4)
    model, checkpoint = load_model(args.checkpoint, "cpu")
    model.eval().requires_grad_(False)
    identity = _model_identity(model)
    if checkpoint["continuation"]["updates"] != 633116 or model.config.latent != 256:
        raise ValueError("Unexpected checkpoint")
    refs, founders = {}, {}
    for seed, root, block in references(args):
        if args.case != "screen" and seed != int(args.case):
            continue
        c = read_state(root / "contract.json")
        if (c["plan"] != args.plan_sha256 or c["checkpoint"] != plan["checkpoint_sha256"]
                or c["vae"] != identity or c["block"] != file_sha256(block)
                or (c.get("initialization_seed") or c["design"]["seed"]) != seed):
            raise ValueError(f"Unexpected archive for seed {seed}")
        with np.load(block, allow_pickle=False) as saved:
            z = saved["latent"][0].copy()
            labels = [saved[k][0] for k in ("atoms", "charges", "bonds_upper")]
            upper = saved["upper_left"], saved["upper_right"]
        active = torch.from_numpy(labels[0] != 0)
        start = read_state(root / "founder.json")
        if int(active.sum()) != 25 or not start["valid"] or z.tolist() != start["latent"]:
            raise ValueError(f"Changed starting point for seed {seed}")
        refs[seed] = (root, c, active)
        founders[seed] = (z, labels, upper, start)

    selected = 17 if args.case == "screen" else int(args.case)
    _, c, active = refs[selected]
    z, labels, upper, start = founders[selected]
    args.output.mkdir(parents=True, exist_ok=False)
    hardware = subprocess.check_output(["nvidia-smi", "--query-gpu=name,memory.total,compute_mode",
                                        "--format=csv,noheader"], text=True).strip()
    config = read_state(args.native)
    gap = getattr(args, "gap", None)
    worker = [__package__ + ".batch_native", "--batched-scalar-four"]
    if gap == "base":
        config.pop("expected_model_digest")
        config["cache_dir"] = str(args.founders.parent / "cache")
        worker = [__package__ + ".base_native"]
    with TimedProtenix(model.spec, active,
                       command=[plan["mosaic_python"], "-m", *worker],
                       config=config, stderr_path=args.output / "native.log",
                       startup_timeout=600, timeout=900) as scorer:
        if gap == "base":
            from .base_gap import verify_base
            for _, ref, _ in refs.values():
                verify_base(scorer.identity, ref["native"])
        elif any(scorer.identity != contract["native"] for _, contract, _ in refs.values()):
            raise ValueError("Native Protenix context changed")
        contract = dict(job=os.environ["LSB_JOBID"], hardware=hardware, source=args.manifest, plan=args.plan_sha256,
                        checkpoint=plan["checkpoint_sha256"], vae=identity, native=scorer.identity)
        if gap:
            if getattr(args, "cheap_pilot", False):
                from .cheap_directions import experiment
            elif getattr(args, "nearby_pilot", False):
                from .base_nearby import experiment
            elif getattr(args, "trust_pilot", False):
                from .trust_pilot import experiment
            else:
                from .base_gap import experiment
            result = experiment(args, model, scorer, refs, contract, selected, founders[selected])
        elif args.vina_labels:
            from .vina_balance import optimize
            design = LatentDesignConfig(**c["design"])
            founder = initial_state(model, design, scorer, z, active, labels, upper, expected_smiles=start["smiles"])
            result = optimize(args, contract, c, founder, model, active, scorer, design)
        elif args.case == "screen":
            write_json(args.output / "contract.json", dict(contract, fractions=FRACTIONS))
            result = screen(args, model, scorer, refs)
        else:
            design = LatentDesignConfig(**c["design"])
            if design.temperature_initial != 1 or design.temperature_final != 1 or design.max_step_norm != .5:
                raise ValueError("Unexpected temperature or clipping radius")
            rates = c["learning_rates"]
            founder = initial_state(model, design, scorer, z, active, labels, upper, expected_smiles=start["smiles"])
            founder.update(observe(model, scorer, active, z, 0.))
            write_json(args.output / "founder.json", founder)
            write_json(args.output / "contract.json", dict(contract, initialization_seed=int(args.case),
                       founder_block=c["block"], active_slots=torch.where(active)[0].tolist(), updates=UPDATES,
                       shared_prefix=WARM_UPDATES, hard_fractions=[hard_fraction(i) for i in range(1, UPDATES+1)],
                       learning_rates=rates, scales=SCALES, trust_radius=.5, backtracking=True, validity_gate=False,
                       fd_step=STEP, minimum_eigenvalue=PROPORTIONAL_EIGEN_FLOOR, krylov_rank=16,
                       krylov_rng_seed=BLOCK_SEED, batch_width=4, temperature=1.))
            def update(method, previous, step, fraction, path):
                return advance(method, previous, step, fraction, path, model, scorer, active, design, rates)

            count = run_arms(args.output, founder, update, intervention="blended", schedule=hard_fraction)
            result = dict(logical_updates=4*UPDATES, physical_updates=count)
        check_model(model, identity)
    write_json(args.output / "finished.json", dict(result, native_shutdown=scorer.shutdown_status))
    if args.case != "screen" and not args.vina_labels and not gap:
        write_json(args.output / "comparison.json", dict(arms=compare_seed(args.output)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("plan", "checkpoint", "native", "output", "block", "runs", "founders"):
        parser.add_argument("--"+arg, type=Path, required=True)
    parser.add_argument("--plan-sha256", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--case", choices=("screen", "17", "18", "29"), required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--cheap-pilot", action="store_true")
    mode.add_argument("--trust-pilot", action="store_true")
    mode.add_argument("--nearby-pilot", action="store_true")
    parser.add_argument("--gap", choices=("base", "tiny"))
    parser.add_argument("--vina-labels", type=Path)
    run(parser.parse_args())

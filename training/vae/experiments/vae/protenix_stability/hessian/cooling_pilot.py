"""Fork a saved latent and compare constant and annealed decoder temperatures."""

import argparse
from dataclasses import replace
import hashlib
import math
import os
from pathlib import Path
import subprocess
import time

import numpy as np
import torch

from latentmol.design.latent_protenix import LatentDesignConfig, _model_identity, evaluate_point, hard_from_graph
from latentmol.evaluation.evaluate import load_model
from latentmol.experiments import file_sha256, write_json
from latentmol.graph_policy import graph_from_decoder

from .one_update import NO_REPAIR, STEP
from .rescore_argmax import score_batch
from .timed_benchmark import TimedProtenix
from .trajectory import check_model, one_iteration, read_state


START_SHA = "6190fef15a312575714fc030632005c73093a8910ea33accf21631a373459c47"
UPDATES = 12


def schedule(step):
    """First update at T=1, eighth and subsequent updates at T=0.35."""
    return .35 ** (min(7, step - 1) / 7)


def feature_errors(graph, hard, active, spec):
    atoms = (graph.atoms - hard.atoms)[0, active].abs().sum(-1) / 2
    charge = (graph.expected_charge(spec) - hard.expected_charge(spec))[0, active].abs()
    bonds = (graph.bonds - hard.bonds)[0, active][:, active, 0].abs()
    i, j = torch.triu_indices(len(atoms), len(atoms), offset=1)
    return dict(element_mean_tv=atoms.mean().item(), charge_mean_abs=charge.mean().item(),
                bond_presence_mean_abs=bonds[i, j].mean().item())


def cooling_readouts(model, scorer, active):
    def decode(z, temperature):
        return graph_from_decoder(model.decode(z), model.spec, temperature=temperature, fixed_active=active)

    @torch.no_grad()
    def observe(z, temperature):
        x = torch.tensor(z, dtype=torch.float32).reshape(1, 256)
        graph = decode(x, temperature)
        warm = decode(x, 1.) if temperature != 1. else graph
        labels, reference_labels = hard_from_graph(graph), hard_from_graph(warm)
        fields = ("atoms", "charges", "bonds")
        if any(not torch.equal(getattr(labels, k), getattr(reference_labels, k)) for k in fields):
            raise ValueError("Argmax changed when temperature was applied to the same latent")
        hard = labels.to_relaxed(model.spec)
        cold_loss, warm_loss, hard_loss = score_batch(scorer, [graph, warm, hard])
        key = hashlib.sha256(b"".join(getattr(labels, k).numpy().tobytes() for k in fields)).hexdigest()
        return dict(temperature=temperature, scheduled_contact=cold_loss, warm_contact=warm_loss,
                    hard_contact=hard_loss, hard_graph_sha256=key, gap=hard_loss-cold_loss,
                    warm_gap=hard_loss-warm_loss, **feature_errors(graph, hard, active, model.spec))

    @torch.no_grad()
    def trial(point, settings):
        graph = decode(torch.from_numpy(point[None]), settings["temperature"])
        value = float(scorer.value(graph))
        if not math.isfinite(value):
            raise FloatingPointError("Nonfinite trial")
        return dict(binding=value, chemistry=0., graph=graph, schedule=settings)

    return observe, trial


def cooling_update(method, previous, step, temperature, model, scorer, active, design, rates, out, observe, trial):
    settings = replace(design, temperature_initial=temperature, temperature_final=temperature)
    row = one_iteration(method, previous, step, model, scorer, active, settings, out,
                        rates=rates, hessian_proposal="block-krylov16",
                        evaluate_trials=trial, save_matrix=False, batch_width=4)
    row.update(observe(row["latent"], temperature))
    if not math.isclose(row["contact"], row["scheduled_contact"], abs_tol=2e-5):
        raise ValueError("Rescored relaxed contact differs from the committed point")
    return row


def run(args):
    started = time.monotonic()
    job = os.environ["LSB_JOBID"]
    plan = read_state(args.plan)
    contract = read_state(args.reference / "contract.json")
    saved = args.reference / "hessian" / "step-0010.json"
    if (file_sha256(args.plan) != args.plan_sha256 or contract["plan"] != args.plan_sha256
            or file_sha256(args.checkpoint) != plan["checkpoint_sha256"]
            or contract["checkpoint"] != plan["checkpoint_sha256"]
            or file_sha256(args.block) != contract["block"] or file_sha256(saved) != START_SHA
            or contract["objective"] != "relaxed_contact_only" or contract["native_batch_width"] != 4):
        raise ValueError("Reference inputs changed")
    original = read_state(saved)
    design = LatentDesignConfig(**contract["design"])
    torch.set_num_threads(4)
    model, checkpoint = load_model(args.checkpoint, "cpu")
    model.eval().requires_grad_(False)
    if (checkpoint["continuation"]["updates"] != 633116 or model.config.latent != 256
            or _model_identity(model) != contract["vae"] or not original["valid"]):
        raise ValueError("Unexpected checkpoint or fork state")
    with np.load(args.block, allow_pickle=False) as block:
        active = torch.from_numpy(block["atoms"][0] != 0)
    if int(active.sum()) != 25:
        raise ValueError("Unexpected mask")
    hardware = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,memory.total,compute_mode", "--format=csv,noheader"], text=True).strip()
    args.output.mkdir(parents=True, exist_ok=False)

    with TimedProtenix(
        model.spec, active, command=[plan["mosaic_python"], "-m", __package__ + ".batch_native", "--batched-scalar-four"],
        config=read_state(args.native), stderr_path=args.output / "native.log", startup_timeout=480, timeout=300,
    ) as scorer:
        if scorer.identity != contract["native"]:
            raise ValueError("Scorer differs from the original run")

        observe, trial = cooling_readouts(model, scorer, active)

        x = torch.tensor(original["latent"], dtype=torch.float32).reshape(1, 256)
        screen = []
        for temperature in (1., .7, .5, .35, .2):
            settings = replace(design, temperature_initial=temperature, temperature_final=temperature)
            center = evaluate_point(model, scorer, x, active, settings, 0, target_bundle=NO_REPAIR)
            gradient = center["gradient"].reshape(-1).detach().numpy().astype(np.float64)
            norm = np.linalg.norm(gradient)
            if not math.isfinite(norm):
                raise FloatingPointError("Invalid screening gradient")
            if temperature == 1.:
                reference_gradient = gradient.copy()
            measurements = observe(original["latent"], temperature)
            if not math.isclose(measurements["scheduled_contact"], float(center["binding"]), abs_tol=2e-5):
                raise ValueError("Value-only and gradient evaluations disagree")
            denom = np.linalg.norm(reference_gradient) * norm
            # Test the derivative along its own unit direction in the actual latent space.
            derivative = None
            if norm:
                displacement = torch.from_numpy((STEP * gradient / norm).astype(np.float32))[None]
                with torch.no_grad():
                    plus, minus = score_batch(scorer, [decode(x + displacement, temperature),
                                                       decode(x - displacement, temperature)])
                derivative = (plus - minus) / (2 * STEP)
            screen.append(dict(**measurements, gradient_norm=float(norm), directional_fd=derivative,
                               cosine_to_warm=float(reference_gradient @ gradient / denom) if denom else None))
        if not math.isclose(screen[0]["warm_contact"], original["contact"], abs_tol=2e-5):
            raise ValueError("Warm replay differs from saved starting loss")
        write_json(args.output / "screen.json", screen)
        write_json(args.output / "contract.json", dict(job=job, hardware=hardware, fork_sha256=START_SHA,
                   original_update=original["step"], plan=args.plan_sha256, reference=str(args.reference),
                   reference_contract_sha256=file_sha256(args.reference / "contract.json"), seed=design.seed,
                   updates_per_arm=UPDATES, cooling=[schedule(i) for i in range(1, UPDATES+1)],
                   rates=contract["learning_rates"], radius=design.max_step_norm, scales=contract["scales"],
                   minimum_eigenvalue=contract["minimum_eigenvalue"], fd_step=STEP, batch_width=4,
                   setup_and_screen_seconds=time.monotonic()-started))
        arms = [(method, policy) for method in ("gradient", "hessian") for policy in ("fixed", "cooled")]
        fork = dict(original, step=0, accepted_updates=0, hard_contact=screen[0]["hard_contact"])
        states = {arm: fork for arm in arms}
        for method, policy in arms:
            (args.output / f"{method}-{policy}").mkdir()
        for i in range(1, UPDATES+1):
            for method, policy in arms:
                temperature = schedule(i) if policy == "cooled" else 1.
                out = args.output / f"{method}-{policy}"
                row = cooling_update(method, states[method, policy], i, temperature, model, scorer, active,
                                     design, contract["learning_rates"], out, observe, trial)
                write_json(out / f"step-{i:04d}.json", row)
                states[method, policy] = row
                print(i, method, policy, temperature, row["contact"], row["hard_contact"], row["valid"], flush=True)
        check_model(model, contract["vae"])
    write_json(args.output / "finished.json", dict(job=job, seconds=time.monotonic()-started, steps=UPDATES*len(arms)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("plan", "checkpoint", "block", "reference", "native", "output"):
        parser.add_argument("--" + arg, required=True, type=Path)
    parser.add_argument("--plan-sha256", required=True)
    run(parser.parse_args())

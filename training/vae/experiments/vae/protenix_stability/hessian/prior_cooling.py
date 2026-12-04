"""Compare delayed decoder cooling from one unfiltered VAE prior draw per seed."""

import argparse
import os
from pathlib import Path
import subprocess
import time

import numpy as np
import torch

from latentmol.chemistry import inspect_graph
from latentmol.design.latent_protenix import LatentDesignConfig, _model_identity
from latentmol.evaluation.evaluate import load_model
from latentmol.experiments import file_sha256, write_json

from .approximate import BLOCK_SEED
from .cooling_pilot import cooling_readouts, cooling_update
from .curvature import PROPORTIONAL_EIGEN_FLOOR
from .founder_panel import sample
from .one_update import SCALES, STEP
from .timed_benchmark import TimedProtenix
from .trajectory import check_model, read_state


SEEDS = (2101, 2102, 2103)
UPDATES = 100
WARM_UPDATES = 30
MIN_TEMPERATURE = .35
REFERENCE_SHA = "00c31e7f9de39a12d0efd026c80bff3837ebecc9f2d680d395533b348664f509"


def temperature_at(step):
    if not 1 <= step <= UPDATES:
        raise ValueError("Update outside the cooling schedule")
    return MIN_TEMPERATURE ** (max(0, step - WARM_UPDATES) / (UPDATES - WARM_UPDATES))


def run_arms(root, founder, advance, *, intervention="cooled", schedule=temperature_at):
    """Share the identical warm prefix within each method, including its trust radius."""
    methods = ("gradient", "hessian")
    policies = ("fixed", intervention)
    states = {(m, policy): founder for m in methods for policy in policies}
    paths = {arm: root / "-".join(arm) for arm in states}
    for path in paths.values():
        path.mkdir()
    physical_updates = 0
    for step in range(1, UPDATES + 1):
        name = f"step-{step:04d}.json"
        for method in methods:
            for policy in policies:
                arm = (method, policy)
                if policy == intervention and step <= WARM_UPDATES:
                    fixed = (method, "fixed")
                    os.link(paths[fixed] / name, paths[arm] / name)
                    states[arm] = states[fixed]
                    continue
                setting = schedule(step if policy == intervention else 1)
                row = advance(method, states[arm], step, setting, paths[arm])
                write_json(paths[arm] / name, row)
                states[arm] = row
                physical_updates += 1
                if step in (1, WARM_UPDATES, WARM_UPDATES+1, UPDATES) or step % 10 == 0:
                    print(step, *arm, setting, row["contact"], row["hard_contact"], row["valid"], flush=True)
    return physical_updates


def run(args):
    started = time.monotonic()
    job = os.environ["LSB_JOBID"]
    plan = read_state(args.plan)
    reference = read_state(args.reference)
    if (file_sha256(args.reference) != REFERENCE_SHA or file_sha256(args.plan) != args.plan_sha256
            or reference["plan"] != args.plan_sha256 or reference["checkpoint"] != plan["checkpoint_sha256"]
            or file_sha256(args.checkpoint) != reference["checkpoint"]):
        raise ValueError("Frozen experiment inputs differ")
    design = LatentDesignConfig(**reference["design"])
    torch.set_num_threads(4)
    model, checkpoint = load_model(args.checkpoint, "cpu")
    model.eval().requires_grad_(False)
    if (checkpoint["continuation"]["updates"] != 633116 or model.config.latent != 256
            or _model_identity(model) != reference["vae"]):
        raise ValueError("Unexpected frozen VAE")
    z, (atoms, charges, bonds) = sample(model, args.seed)
    active = torch.from_numpy(atoms != 0)
    if int(active.sum()) != 25 or z.shape != (256,) or not np.isfinite(z).all():
        raise ValueError("Unexpected prior draw or occupancy mask")
    chemistry = inspect_graph(atoms, charges, bonds, model.spec)
    hardware = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,memory.total,compute_mode", "--format=csv,noheader"], text=True).strip()
    args.output.mkdir(parents=True, exist_ok=False)
    with TimedProtenix(
        model.spec, active, command=[plan["mosaic_python"], "-m", __package__ + ".batch_native", "--batched-scalar-four"],
        config=read_state(args.native), stderr_path=args.output / "native.log", startup_timeout=480, timeout=300,
    ) as scorer:
        if scorer.identity != reference["native"]:
            raise ValueError("Native BRD4 scorer changed")
        observe, trial = cooling_readouts(model, scorer, active)
        measurements = observe(z, 1.)
        loss = measurements["scheduled_contact"]
        founder = dict(step=0, latent=z.tolist(), valid=chemistry.smiles is not None, smiles=chemistry.smiles,
                       failure_reason=chemistry.failure_reason, contact=loss, total=loss, chemistry=0.,
                       accepted_updates=0, next_radius=design.max_step_norm, **measurements)
        write_json(args.output / "founder.json", founder)
        rates = reference["learning_rates"]
        write_json(args.output / "contract.json", dict(
            job=job, hardware=hardware, initialization_seed=args.seed, initializer="first torch CPU standard normal draw",
            active_slots=torch.where(active)[0].tolist(), founder_sha256=file_sha256(args.output / "founder.json"),
            plan=args.plan_sha256, reference_contract=REFERENCE_SHA, checkpoint=reference["checkpoint"],
            vae=reference["vae"], native=scorer.identity, design=reference["design"], objective="relaxed_contact_only",
            updates=UPDATES, shared_prefix=WARM_UPDATES, cooling=[temperature_at(i) for i in range(1, UPDATES+1)],
            learning_rates=rates, trust_radius=design.max_step_norm, scales=SCALES, backtracking=True, validity_gate=False,
            fd_step=STEP, minimum_eigenvalue=PROPORTIONAL_EIGEN_FLOOR, krylov_rank=16, batch_width=4,
            krylov_rng_seed=BLOCK_SEED, setup_seconds=time.monotonic()-started))

        def advance(method, previous, step, temperature, path):
            return cooling_update(method, previous, step, temperature, model, scorer, active, design, rates,
                                  path, observe, trial)

        physical_updates = run_arms(args.output, founder, advance)
        check_model(model, reference["vae"])
    write_json(args.output / "finished.json", dict(job=job, seed=args.seed, logical_updates=4*UPDATES,
               physical_updates=physical_updates, seconds=time.monotonic()-started))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("plan", "checkpoint", "reference", "native", "output"):
        parser.add_argument("--"+arg, required=True, type=Path)
    parser.add_argument("--plan-sha256", required=True)
    parser.add_argument("--seed", type=int, required=True, choices=SEEDS)
    run(parser.parse_args())

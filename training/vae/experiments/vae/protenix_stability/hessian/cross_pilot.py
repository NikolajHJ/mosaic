"""Score frozen Protenix Base trajectories with Nesso-1, fixed crop per founder."""

import argparse
from pathlib import Path
import os

import numpy as np
import torch
from latentmol.design.latent_protenix import _model_identity
from latentmol.evaluation.evaluate import load_model
from .timed_nesso import TimedNesso
from .trust_pilot import SEEDS, panel, read_state, write_json, file_sha256, audit_order
from .trajectory import check_model


def run(args):
    torch.set_num_threads(4)
    plan = read_state(args.plan)
    if (
        file_sha256(args.plan) != args.plan_sha256
        or file_sha256(args.checkpoint) != plan["checkpoint_sha256"]
    ):
        raise ValueError("Changed inputs")
    model, ckpt = load_model(args.checkpoint, "cpu")
    model.eval().requires_grad_(False)
    identity = _model_identity(model)
    for seed in SEEDS:
        root = args.output.parent / "20261204-base-gap-01" / f"base-{seed}"
        c = read_state(root / "contract.json")
        if (
            c["vae"] != identity
            or c["checkpoint"] != plan["checkpoint_sha256"]
            or c["plan"] != args.plan_sha256
        ):
            raise ValueError("Historical decoder differs")
        z = np.asarray(read_state(root / "founder.json")["latent"], dtype=np.float32)
        with torch.no_grad():
            # Recover the full padded mask length from the historical founder block.
            block = args.control / "founders/initial-1.npz"
            with np.load(block, allow_pickle=False) as f:
                active = torch.zeros(f["atoms"].shape[1], dtype=torch.bool)
        active[c["active_slots"]] = True
        directory = args.output / f"nesso-{seed}"
        directory.mkdir()
        with TimedNesso(
            model,
            z,
            active,
            Path("nesso_runtime"),
            args.control / "nesso-plan.json",
            directory / "worker",
            None,
        ) as native:
            write_json(
                directory / "contract.json",
                dict(
                    native=native.identity,
                    base=file_sha256(root / "contract.json"),
                    seed=seed,
                    job=os.environ["LSB_JOBID"],
                    manifest=args.manifest,
                ),
            )
            n = audit_order(
                model, native, active, panel(root), directory / "orders.json", base=False
            )
            check_model(model, identity)
        write_json(
            directory / "finished.json", dict(order_cases=n, native_shutdown=native.shutdown_status)
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("plan", "checkpoint", "output", "control"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--plan-sha256", required=True)
    p.add_argument("--manifest", required=True)
    run(p.parse_args())

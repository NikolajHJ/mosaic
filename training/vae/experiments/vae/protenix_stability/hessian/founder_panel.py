"""Select three valid, distinct starts in seed order without calling Protenix."""

import argparse
from pathlib import Path

import numpy as np
import torch

from latentmol.chemistry import inspect_graph
from latentmol.design.latent_protenix import choose_active, hard_from_graph
from latentmol.evaluation.evaluate import load_model
from latentmol.experiments import file_sha256, write_json
from latentmol.graph_policy import graph_from_decoder
from .one_update import BLOCK_SHA, FOUNDER
from .trajectory import read_state


@torch.inference_mode()
def sample(model, seed):
    generator = torch.Generator(device="cpu").manual_seed(seed)
    latent = torch.randn((1, model.config.latent), generator=generator)
    logits = model.decode(latent)
    active = choose_active(logits, model.spec, 25)
    hard = hard_from_graph(graph_from_decoder(logits, model.spec, temperature=1., fixed_active=active))
    return latent[0].numpy(), (hard.atoms[0].numpy(), hard.charges[0].numpy(), hard.bonds[0].numpy())


def select(args):
    plan = read_state(args.plan)
    if (file_sha256(args.plan) != args.plan_sha256 or file_sha256(args.block) != BLOCK_SHA
            or file_sha256(args.checkpoint) != plan["checkpoint_sha256"]):
        raise ValueError("Incorrect founder screen inputs")
    torch.set_num_threads(4)
    model, checkpoint = load_model(args.checkpoint, "cpu")
    if checkpoint["continuation"]["updates"] != 633116:
        raise ValueError("Unexpected checkpoint update")
    latent, (atoms, charges, bonds) = sample(model, 17)
    with np.load(args.block, allow_pickle=False) as saved:
        upper = (saved["upper_left"].copy(), saved["upper_right"].copy())
        if not all(np.array_equal(actual, saved[name][0]) for name, actual in
                   zip(("latent", "atoms", "charges", "bonds_upper"), (latent, atoms, charges, bonds[upper]))):
            raise ValueError("The initializer did not reproduce the original seed-17 founder")
    args.output.mkdir(exist_ok=False)
    cases, screened = [], []
    seen = {FOUNDER}
    for seed in range(18, 1042):
        z, (atoms, charges, bonds) = sample(model, seed)
        obs = inspect_graph(atoms, charges, bonds, model.spec)
        screened.append(dict(seed=seed, smiles=obs.smiles, reason=obs.failure_reason))
        if obs.smiles is None or obs.smiles in seen:
            continue
        seen.add(obs.smiles)
        index = len(cases) + 1
        path = args.output / f"initial-{index}.npz"
        np.savez_compressed(path, latent=z[None], atoms=atoms[None], charges=charges[None],
                            bonds_upper=bonds[upper][None], upper_left=upper[0], upper_right=upper[1],
                            steps=np.array([0]))
        cases.append(dict(index=index, seed=seed, smiles=obs.smiles, block=path.name,
                          block_sha256=file_sha256(path), active_slots=np.flatnonzero(atoms).tolist()))
        if len(cases) == 3:
            break
    if len(cases) != 3:
        raise RuntimeError("The prespecified screening range did not yield three distinct valid starts")
    write_json(args.output / "founders.json", dict(
        updates=75, checkpoint_sha256=plan["checkpoint_sha256"], reference_block_sha256=BLOCK_SHA,
        rule="first three valid distinct canonical structures from seeds 18 through 1041",
        seeds_examined=screened, cases=cases))
    print("Selected seeds", [case["seed"] for case in cases], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("plan", "block", "checkpoint", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--plan-sha256", required=True)
    select(parser.parse_args())

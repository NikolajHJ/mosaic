"""Prepare fixed-mask latent perturbations and compare their relaxation trajectories."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
from statistics import median

import numpy as np


RNG_SEED = 29017
RADII = (.025, .1)
ARMS = ("hessian", "gradient")


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write(path, data):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, indent=2, allow_nan=False)
        stream.write("\n")


def prepare(args):
    import torch
    from latentmol.chemistry import inspect_graph
    from latentmol.design.latent_protenix import hard_from_graph
    from latentmol.evaluation.evaluate import load_model
    from latentmol.graph_policy import graph_from_decoder

    from .one_update import BLOCK_SHA, FOUNDER

    plan = read(args.plan)
    clean = read(args.clean / "contract.json")
    rate = read(args.rate_plan)
    if (sha(args.plan) != clean["plan"] or sha(args.block) != clean["block"] or clean["block"] != BLOCK_SHA
            or sha(args.checkpoint) != clean["checkpoint"] or clean["checkpoint"] != plan["checkpoint_sha256"]
            or rate["learning_rates"] != clean["learning_rates"] or rate["maximum_step_norm"] != clean["trust_radius"]):
        raise ValueError("Perturbation inputs differ from the clean LR 60 reference")

    torch.set_num_threads(4)
    model, checkpoint = load_model(args.checkpoint, "cpu")
    model.eval().requires_grad_(False)
    if checkpoint["continuation"]["updates"] != 633116 or model.config.latent != 256:
        raise ValueError("Unexpected frozen checkpoint")
    with np.load(args.block, allow_pickle=False) as saved:
        original = saved["latent"][0].copy()
        labels = [saved[k][0].copy() for k in ("atoms", "charges", "bonds_upper")]
        upper = (saved["upper_left"].copy(), saved["upper_right"].copy())
    active = torch.from_numpy(labels[0] != 0)
    if int(active.sum()) != 25 or original.tolist() != read(args.clean / "founder.json")["latent"]:
        raise ValueError("Unexpected clean founder or occupied slots")

    @torch.inference_mode()
    def decode(z):
        graph = graph_from_decoder(model.decode(torch.from_numpy(z[None])), model.spec, temperature=1., fixed_active=active)
        hard = hard_from_graph(graph)
        atoms, charges, bonds = [t[0].numpy() for t in (hard.atoms, hard.charges, hard.bonds)]
        obs = inspect_graph(atoms, charges, bonds, model.spec)
        return atoms, charges, bonds[upper], obs.smiles

    replay = decode(original)
    if replay[-1] != FOUNDER or any(not np.array_equal(a, b) for a, b in zip(replay[:3], labels)):
        raise ValueError("The clean hard graph did not replay")

    rng = np.random.default_rng(RNG_SEED)
    args.output.mkdir(exist_ok=False)
    cases, screened = [], []
    for draw in range(1, 33):
        direction = rng.normal(size=256)
        direction /= np.linalg.norm(direction)
        starts = [(original + radius * direction).astype(np.float32) for radius in RADII]
        decoded = [decode(z) for z in starts]
        screened.append(dict(draw=draw, valid=[bool(d[-1]) for d in decoded]))
        if not all(d[-1] for d in decoded):
            continue
        for radius, z, (atoms, charges, bonds, smiles) in zip(RADII, starts, decoded, strict=True):
            index = len(cases) + 1
            path = args.output / f"initial-{index}.npz"
            np.savez_compressed(path, latent=z[None], atoms=atoms[None], charges=charges[None],
                                bonds_upper=bonds[None], upper_left=upper[0], upper_right=upper[1], steps=np.array([0]))
            cases.append(dict(index=index, seed=17, draw=draw, requested_l2=radius,
                              realized_l2=math.dist(original, z), same_initial_structure=smiles == FOUNDER,
                              smiles=smiles, block=path.name, block_sha256=sha(path),
                              active_slots=active.nonzero().flatten().tolist()))
        if len(cases) == 4:
            break
    if len(cases) != 4:
        raise ValueError("Could not find two directions with valid starts at both radii")
    write(args.output / "founders.json", dict(updates=rate["updates"], checkpoint_sha256=clean["checkpoint"],
          reference_block_sha256=clean["block"], rng_seed=RNG_SEED, screened=screened, cases=cases))
    print([(c["index"], c["draw"], c["realized_l2"], c["same_initial_structure"]) for c in cases], flush=True)


def history(root, arm, target):
    files = sorted((root / arm).glob("step-*.json"))[:target]
    if [p.name for p in files] != [f"step-{i:04d}.json" for i in range(1, len(files) + 1)]:
        raise ValueError(f"Gap in {root / arm}")
    return [read(root / "founder.json"), *(read(f) for f in files)]


def compare(args):
    panel = read(args.panel)
    target = panel["updates"]
    clean = read(args.clean / "contract.json")
    controls = {arm: history(args.clean, arm, target) for arm in ARMS}
    results = []
    for case in panel["cases"]:
        root = args.runs / f"initial-{case['index']}"
        result = dict(case, arms={})
        results.append(result)
        if not (root / "founder.json").is_file():
            continue
        trial = read(root / "contract.json")
        if (any(trial[k] != clean[k] for k in ("checkpoint", "vae", "design", "objective", "learning_rates", "scales",
                                               "trust_radius", "backtracking", "coordinate_step", "minimum_eigenvalue"))
                or any(trial["native"][k] != clean["native"][k] for k in ("context_digest", "model_digest", "pocket_sha256"))
                or trial["updates"] != target or trial["block"] != case["block_sha256"]
                or trial["initialization_panel_sha256"] != sha(args.panel)):
            raise ValueError(f"Perturbation contract differs for case {case['index']}")
        for arm, control in controls.items():
            rows = history(root, arm, target)
            distances = [math.dist(a["latent"], b["latent"]) for a, b in zip(rows, control)]
            if not math.isclose(distances[0], case["realized_l2"], rel_tol=1e-10):
                raise ValueError("Saved initial perturbation differs from the panel")
            result["arms"][arm] = dict(updates=len(distances)-1, samples=[
                dict(update=i, paired_l2=distance, distance_ratio=distance / distances[0],
                     relaxed_loss=a["contact"], clean_relaxed_loss=b["contact"], loss_gap=a["contact"]-b["contact"],
                     same_decoded_structure=a["smiles"] == b["smiles"] if a["smiles"] and b["smiles"] else None)
                for i, (distance, a, b) in enumerate(zip(distances, rows, control))])
    complete = [r for r in results if all(r["arms"].get(a, {}).get("updates") == target for a in ARMS)]
    summaries = {}
    for radius in RADII:
        selected = [r for r in complete if r["requested_l2"] == radius]
        summaries[str(radius)] = {arm: dict(cases=len(selected),
            median_distance_ratio=median(r["arms"][arm]["samples"][-1]["distance_ratio"] for r in selected) if selected else None,
            median_absolute_loss_gap=median(abs(r["arms"][arm]["samples"][-1]["loss_gap"]) for r in selected) if selected else None)
            for arm in ARMS}
    payload = dict(captured=datetime.now(timezone.utc).isoformat(), target_updates=target, completed_cases=len(complete),
                   by_radius=summaries, cases=results)
    if args.output:
        write(args.output, payload)
    print(json.dumps(dict(completed_cases=len(complete), by_radius=summaries), indent=2, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(required=True)
    prep = modes.add_parser("prepare")
    for name in ("plan", "block", "checkpoint", "clean", "rate-plan", "output"):
        prep.add_argument("--" + name, type=Path, required=True)
    prep.set_defaults(run=prepare)
    summary = modes.add_parser("compare")
    for name in ("clean", "panel", "runs"):
        summary.add_argument("--" + name, type=Path, required=True)
    summary.add_argument("--output", type=Path)
    summary.set_defaults(run=compare)
    args = parser.parse_args()
    args.run(args)

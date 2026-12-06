"""BRD4 Base trust-region attempts and discrete score robustness pilot."""

import time
import numpy as np
import torch

from .argmax_blend import (
    NO_REPAIR,
    STEP,
    BLOCK_SEED,
    LatentDesignConfig,
    RelaxedGraph,
    decode,
    evaluate_point,
    file_sha256,
    graph_id,
    hard_from_graph,
    initial_state,
    read_state,
    write_json,
)
from .approximate import batch_scorer, block_krylov16
from .trajectory import _observe
from .trust_pilot_step import propose, assess

STEPS = 15
ARMS = ("sgd", "newton", "bonds", "select")
SEEDS = (17, 18, 29)


def panel(root):
    # Distinct slot-labelled graphs; one SMILES can occur with different assignments.
    picked = {}
    for arm in ARMS:
        for i in range(31):
            path = root / arm / f"step-{i:04d}.json"
            state = read_state(path)
            if state["valid"]:
                key = state.get("hard_graph_sha256", "founder")
                picked.setdefault(key, (path, state))
    return list(picked.values())


def permute(graph, active, order):
    """Change categorical assignment to fixed scorer slots, moving both bond axes."""
    ix = torch.arange(active.numel())
    ix[active] = torch.where(active)[0][order]
    return RelaxedGraph(graph.atoms[:, ix], graph.charges[:, ix], graph.bonds[:, ix][:, :, ix])


def audit_order(model, scorer, active, cases, out, base=True):
    rng = np.random.default_rng(60625)
    orders = [np.arange(25)] + [rng.permutation(25) for _ in range(6)]
    rows = []
    seen = set()
    for path, r in cases:
        graph = decode(model, active, r["latent"])
        key = graph_id(graph)
        if r.get("hard_graph_sha256", key) != key:
            raise ValueError("Changed archived graph")
        if key in seen:
            continue
        seen.add(key)
        hard = hard_from_graph(graph).to_relaxed(model.spec)
        scores = []
        for order in orders:
            g = permute(hard, active, order)
            if _observe(g, None, active, model.spec)["smiles"] != r["smiles"]:
                raise ValueError("Permutation changed decoded molecule")
            scores.append(float(scorer.value(g)))
        if base and abs(scores[0] - r["hard_contact"]) > 2e-3:
            raise ValueError("Archived Base score does not replay")
        rows.append(
            dict(
                smiles=r["smiles"],
                digest=key,
                file=str(path),
                source=file_sha256(path),
                base=r["hard_contact"],
                scores=scores,
            )
        )
        write_json(out, dict(orders=[a.tolist() for a in orders], rows=rows))
    return len(rows)


def experiment(args, model, scorer, refs, contract, seed, saved):
    _, ref, active = refs[seed]
    design = LatentDesignConfig(**ref["design"])
    root = args.runs / "20261204-base-gap-01" / f"base-{seed}"
    historical = read_state(root / "contract.json")
    for k in ("native", "checkpoint", "vae", "plan"):
        if contract[k] != historical[k]:
            raise ValueError("Historical Base input mismatch: " + k)
    z, labels, upper, start = saved
    founder = initial_state(
        model, design, scorer, z, active, labels, upper, expected_smiles=start["smiles"]
    )
    previous = read_state(root / "founder.json")
    if (
        founder["latent"] != previous["latent"]
        or abs(founder["contact"] - previous["contact"]) > 2e-3
    ):
        raise ValueError("Changed historical founder")
    write_json(
        args.output / "contract.json",
        dict(
            contract,
            seed=seed,
            steps=STEPS,
            rank=16,
            step=STEP,
            krylov_seed=BLOCK_SEED,
            radius=0.5,
            historical=file_sha256(root / "contract.json"),
            active_slots=torch.where(active)[0].tolist(),
            shadow="same length steepest descent",
        ),
    )
    write_json(args.output / "founder.json", founder)
    radius = 0.5
    rebuild = True
    state = founder
    builds = moves = 0
    for i in range(1, STEPS + 1):
        t = time.monotonic()
        if rebuild:
            ev = evaluate_point(
                model, scorer, torch.from_numpy(z[None]), active, design, 0, target_bundle=NO_REPAIR
            )
            g = ev["gradient"].flatten().numpy().astype(float)
            loss = float(ev["binding"])
            if abs(loss - state["contact"]) > 2e-5 or not np.linalg.norm(g):
                raise ValueError("Center does not replay or zero gradient")
            q, h, _ = block_krylov16(z, g, lambda x: batch_scorer(model, scorer, active, x), STEP)
            builds += 1
        point, pred, info = propose(z, g, q, h, radius)
        length = float(np.linalg.norm(point.astype(float) - z))

        def trial(x):
            soft = decode(model, active, x)
            obs = _observe(soft, None, active, model.spec)
            return dict(
                **obs,
                contact=scorer.value(soft),
                hard_contact=scorer.value(hard_from_graph(soft).to_relaxed(model.spec)),
                hard_graph_sha256=graph_id(soft),
                latent=x.tolist(),
            )

        candidate = trial(point)
        actual = loss - candidate["contact"]
        result = assess(pred, actual, length, radius)
        shadow = trial((z - length * g / np.linalg.norm(g)).astype(np.float32))
        if result["accepted"]:
            moves += 1
            z = point
            state = candidate
        row = dict(state)
        row.update(
            step=i,
            radius=radius,
            rebuilt=rebuild,
            trial_length=length,
            diagnostics=info,
            gradient_norm=float(np.linalg.norm(g)),
            center=loss,
            trial=candidate,
            shadow=shadow,
            predicted=pred,
            actual=actual,
            accepted_updates=moves,
            seconds=time.monotonic() - t,
            **result,
        )
        write_json(args.output / f"step-{i:04d}.json", row)
        radius = result["next_radius"]
        rebuild = result["accepted"]
        print(seed, i, row["contact"], row["valid"], result, flush=True)
    cases = panel(root)
    for i in range(1, STEPS + 1):
        path = args.output / f"step-{i:04d}.json"
        r = read_state(path)
        if r["valid"]:
            cases.append((path, r))
    # Fresh controls share hardware and scorer settings with the trust arm.
    from .base_gap import advance

    for arm in ("sgd", "newton"):
        curr = dict(founder)
        directory = args.output / arm
        directory.mkdir()
        for i in range(1, STEPS + 1):
            curr = advance(
                arm, curr, i, directory, model, scorer, active, design, ref["learning_rates"]
            )
            path = directory / f"step-{i:04d}.json"
            write_json(path, curr)
            if curr["valid"]:
                cases.append((path, curr))
            print(seed, arm, i, curr["contact"], curr["valid"], flush=True)
    n = audit_order(model, scorer, active, cases, args.output / "orders.json")
    return dict(moves=moves, builds=builds, attempts=STEPS, order_cases=n)

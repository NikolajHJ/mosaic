"""Paired short trajectories from unchanged and antithetic Base starts."""

import numpy as np
from .argmax_blend import (
    LatentDesignConfig,
    decode,
    graph_id,
    hard_from_graph,
    initial_state,
    write_json,
)
from .trajectory import _observe
from .base_gap import advance


def experiment(args, model, scorer, refs, contract, seed, saved):
    _, ref, active = refs[seed]
    design = LatentDesignConfig(**ref["design"])
    z, labels, upper, start = saved
    clean = initial_state(
        model, design, scorer, z, active, labels, upper, expected_smiles=start["smiles"]
    )
    v = np.random.default_rng(36100 + seed).normal(size=z.shape)
    v /= np.linalg.norm(v)
    write_json(
        args.output / "contract.json",
        dict(
            contract,
            seed=seed,
            steps=6,
            radius=0.1,
            direction_seed=36100 + seed,
            rates=ref["learning_rates"],
            validity_gate=False,
        ),
    )
    for case, sign in [("clean", 0), ("plus", 1), ("minus", -1)]:
        x = (z + sign * 0.10 * v).astype(np.float32)
        soft = decode(model, active, x)
        obs = _observe(soft, None, active, model.spec)
        loss = float(scorer.value(soft))
        hard = float(scorer.value(hard_from_graph(soft).to_relaxed(model.spec)))
        row = dict(clean)
        row.update(
            **obs,
            contact=loss,
            total=loss,
            hard_contact=hard,
            latent=x.tolist(),
            hard_graph_sha256=graph_id(soft),
        )
        for arm in ("sgd", "newton"):
            path = args.output / case / arm
            path.mkdir(parents=True)
            curr = dict(row)
            write_json(path / "step-0000.json", curr)
            for i in range(1, 7):
                curr = advance(
                    arm, curr, i, path, model, scorer, active, design, ref["learning_rates"]
                )
                write_json(path / f"step-{i:04d}.json", curr)
                print(seed, case, arm, i, curr["contact"], curr["valid"], flush=True)
    return dict(trajectories=6, attempts=36)

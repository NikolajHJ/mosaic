"""Small Krylov subspaces and a saved-Hessian screen for latent directions."""

import argparse
import time
from pathlib import Path

import numpy as np

from .curvature import PROPORTIONAL_EIGEN_FLOOR, newton_direction


RANKS = (4, 8, 16)


def cosine(left, right):
    return float(left @ right / (np.linalg.norm(left) * np.linalg.norm(right)))


def damped(matrix, gradient):
    return newton_direction(matrix, gradient, None, minimum_eigenvalue=PROPORTIONAL_EIGEN_FLOOR)[0]


def projected(gradient, product, ranks=RANKS):
    """Build one nested subspace using central finite-difference HVPs or matrix products."""
    n = len(gradient)
    basis = np.empty((n, max(ranks)))
    images = np.empty_like(basis)
    v = -gradient / np.linalg.norm(gradient)
    for j in range(max(ranks)):
        basis[:, j] = v
        images[:, j] = product(v)
        q = basis[:, :j+1]
        # A second orthogonalization keeps columns independent when curvature is concentrated.
        v = images[:, j] - q @ (q.T @ images[:, j])
        v -= q @ (q.T @ v)
        norm = np.linalg.norm(v)
        if j+1 in ranks or norm < 1e-10:
            small = q.T @ images[:, :j+1]
            direction = q @ damped(small, q.T @ gradient)
            yield j+1, direction
        if norm < 1e-10:
            break
        v /= norm


def screen(root, output):
    import json
    import os
    import statistics

    rows = []
    matrices = sorted(root.glob("hessian-*.npz"))
    chosen = [p for p in matrices if (int(p.stem[-4:])-1) % 4 == 0]
    if len(chosen) < 2:
        raise ValueError("Expected multiple saved Hessian centers")
    for index, path in enumerate(chosen):
        with np.load(path, allow_pickle=False) as data:
            raw, gradient = data["hessian_raw"], data["gradient"]
        symmetric = (raw + raw.T) / 2
        full = damped(raw, gradient)
        stale = None if index == 0 else damped(prior, gradient)
        prior = raw
        approx = dict(projected(gradient, lambda v: symmetric @ v))
        directions = {"SGD": -gradient, **{f"k{k}": d for k, d in approx.items()}}
        if stale is not None:
            directions["reuse_4"] = stale
        row = {}
        for name, d in directions.items():
            u = .01 * d / np.linalg.norm(d)
            row[name] = dict(cosine=cosine(d, full), model_delta=float(gradient @ u + .5 * u @ symmetric @ u))
        rows.append(dict(step=int(path.stem[-4:]), methods=row))
    summary = {}
    for method in rows[-1]["methods"]:
        values = [r["methods"][method]["cosine"] for r in rows if method in r["methods"]]
        summary[method] = dict(median_cosine=statistics.median(values), min_cosine=min(values), centers=len(values))
    result = dict(job=os.environ["LSB_JOBID"], rows=rows, summary=summary,
                  note="Oracle products use archived symmetric matrices, without fresh gradients or endpoint scoring.")
    with output.open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    start = time.monotonic()
    screen(args.root, args.output)
    print(f"Screen wall time: {time.monotonic()-start:.1f} s", flush=True)

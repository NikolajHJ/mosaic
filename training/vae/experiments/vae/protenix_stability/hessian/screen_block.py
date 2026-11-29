"""Screen rank-16 direction agreement on the 100 saved LR60 seed-17 Hessians."""
import argparse
import json
from pathlib import Path

import numpy as np

from .approximate import block_krylov16, cosine, damped, projected


def screen(reference):
    rows = []
    for step in range(1, 101):
        record = json.loads((reference / "hessian" / f"step-{step:04d}.json").read_bytes())
        with np.load(reference / record["matrix_file"], allow_pickle=False) as saved:
            raw = saved["hessian_raw"].astype(float)
            gradient = saved["gradient"].astype(float)
            dense = saved["direction"].astype(float)
        matrix = .5 * (raw + raw.T)
        if not np.linalg.norm(dense):
            continue

        def quadratic(points):
            products = points @ matrix
            gradients = gradient + products
            losses = points @ gradient + .5 * np.sum(products * points, axis=1)
            return zip(gradients, losses)

        # Use the existing batched central-difference path on the local quadratic at its origin.
        basis, small, _ = block_krylov16(np.zeros_like(gradient, dtype=np.float32), gradient, quadratic, .0025)
        block = basis @ damped(small, basis.T @ gradient)
        single = next(projected(gradient, lambda v: matrix @ v, (16,)))[1]
        rows.append(dict(step=step, block16=cosine(block, dense), sequential16=cosine(single, dense)))
    summary = {}
    for method in ("block16", "sequential16"):
        values = [r[method] for r in rows]
        summary[method] = dict(minimum=min(values), median=float(np.median(values)),
                               founder=values[0], worst_step=rows[int(np.argmin(values))]["step"])
    return dict(nonzero_directions=len(rows), summary=summary, rows=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = screen(args.reference)
    with args.output.open("x") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
    print(json.dumps(result["summary"]))

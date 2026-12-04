"""Small Krylov subspaces and a saved-Hessian screen for latent directions."""

import argparse
import time
from pathlib import Path

import numpy as np

from .curvature import PROPORTIONAL_EIGEN_FLOOR, newton_direction


RANKS = (4, 8, 16)
BLOCK_SEED = 17


def batch_scorer(model, worker, active, points, *, temperature=1., transform=None):
    """Evaluate distinct relaxed graphs together, then pull each derivative back to its latent."""
    import torch
    from latentmol.graph_policy import graph_from_decoder

    inputs, features = [], []
    for point in points:
        z = torch.from_numpy(point[None]).requires_grad_(True)
        graph = graph_from_decoder(model.decode(z), model.spec, temperature=temperature, fixed_active=active)
        if transform is not None:
            graph = transform(graph)
        inputs.append(z)
        features.append((graph.atoms[0, active, 1:], graph.charges[0, active], graph.bonds[0, active][:, active]))
    names = ("atoms", "charges", "bonds")
    arrays = {name: torch.stack(values).detach().tolist() for name, values in zip(names, zip(*features))}
    result = worker._rpc(dict(op="evaluate", batch=arrays))
    output = []
    for i, (z, values) in enumerate(zip(inputs, features, strict=True)):
        derivatives = tuple(torch.as_tensor(result["gradients"][name][i], dtype=value.dtype)
                            for name, value in zip(names, values))
        g, = torch.autograd.grad(values, z, derivatives)
        output.append((g.detach().numpy().ravel(), result["losses"][i]))
    return output


def block_krylov16(point, gradient, evaluate_batch, step):
    """Four block-Arnoldi rounds, each with four central gradient differences."""
    n = len(gradient)
    if (point.shape != (n,) or n < 16 or point.dtype != np.float32 or step <= 0
            or not np.isfinite(step) or not np.isfinite(point).all() or not np.isfinite(gradient).all()):
        raise ValueError("Invalid block Krylov inputs")
    q = np.empty((n, 16))
    images = np.empty_like(q)
    offsets = np.empty((16, 2))
    losses = np.empty((16, 2))
    gradients = np.empty((16, 2, n), dtype=np.float32)
    rank = 0
    restarts = 0
    if np.linalg.norm(gradient):
        rng = np.random.default_rng(BLOCK_SEED)
        block = np.column_stack((-gradient / np.linalg.norm(gradient), rng.standard_normal((n, 3))))
        for start in range(0, 16, 4):
            for v in block.T:
                # Twice-modified Gram-Schmidt against every previous column, including this block.
                basis = q[:, :rank]
                residual = v - basis @ (basis.T @ v)
                residual -= basis @ (basis.T @ residual)
                if np.linalg.norm(residual) <= 1e-10 * max(1., np.linalg.norm(v)):
                    restarts += 1
                    residual = rng.standard_normal(n)
                    residual -= basis @ (basis.T @ residual)
                    residual -= basis @ (basis.T @ residual)
                q[:, rank] = residual / np.linalg.norm(residual)
                rank += 1
            group = slice(start, rank)
            directions = q[:, group].T
            for side, sign in enumerate((-1, 1)):
                points = (point + sign * step * directions).astype(np.float32)
                offsets[group, side] = np.sum((points.astype(float) - point) * directions, axis=1)
                values = list(evaluate_batch(points))
                g, f = (np.asarray(items) for items in zip(*values))
                if (g.shape != (4, n) or f.shape != (4,) or not np.isfinite(g).all()
                        or not np.isfinite(f).all() or (sign * offsets[group, side] <= 0).any()):
                    raise ValueError("Invalid four-lane curvature probe")
                gradients[group, side], losses[group, side] = g, f
            widths = np.diff(offsets[group], axis=1)
            block = ((gradients[group, 1].astype(float) - gradients[group, 0]) / widths).T
            images[:, group] = block
    basis = q[:, :rank]
    return basis, basis.T @ images[:, :rank], dict(offsets=offsets[:rank], probe_losses=losses[:rank],
            probe_gradients=gradients[:rank], block_restarts=restarts)


def cosine(left, right):
    return float(left @ right / (np.linalg.norm(left) * np.linalg.norm(right)))


def damped(matrix, gradient):
    return newton_direction(matrix, gradient, None, minimum_eigenvalue=PROPORTIONAL_EIGEN_FLOOR)[0]


def krylov_models(gradient, product, ranks):
    """Yield orthonormal bases and their projected curvature matrices."""
    n = len(gradient)
    basis = np.empty((n, max(ranks)))
    images = np.empty_like(basis)
    length = np.linalg.norm(gradient)
    if length == 0:
        return
    v = -gradient / length
    for j in range(max(ranks)):
        basis[:, j] = v
        images[:, j] = product(v)
        q = basis[:, :j+1]
        # A second orthogonalization keeps columns independent when curvature is concentrated.
        v = images[:, j] - q @ (q.T @ images[:, j])
        v -= q @ (q.T @ v)
        norm = np.linalg.norm(v)
        if j+1 in ranks or norm < 1e-10:
            yield q, q.T @ images[:, :j+1]
        if norm < 1e-10:
            break
        v /= norm


def projected(gradient, product, ranks=RANKS):
    """Solve nested projected systems with the benchmark's uncapped damping."""
    for basis, matrix in krylov_models(gradient, product, ranks):
        yield basis.shape[1], basis @ damped(matrix, basis.T @ gradient)


def finite_difference_subspace(point, gradient, gradient_and_loss, step, rank):
    """Construct a Krylov model with two native gradient probes per direction."""
    offsets, losses, gradients = [], [], []

    def product(unit):
        minus, plus = ((point + sign * step * unit).astype(np.float32) for sign in (-1, 1))
        low = float((minus.astype(float) - point) @ unit)
        high = float((plus.astype(float) - point) @ unit)
        if not low < 0 < high:
            raise ValueError("Directional perturbation rounded away")
        points = [gradient_and_loss(p) for p in (minus, plus)]
        g, f = (np.asarray(values) for values in zip(*points))
        if g.shape != (2, len(point)) or f.shape != (2,) or not np.isfinite(g).all() or not np.isfinite(f).all():
            raise ValueError("Nonfinite or incompatible directional probe")
        offsets.append((low, high))
        losses.append(f)
        gradients.append(g)
        return (g[1].astype(float) - g[0]) / (high - low)

    basis = np.empty((len(point), 0))
    raw = np.empty((0, 0))
    for basis, raw in krylov_models(gradient, product, (rank,)):
        pass
    return basis, raw, dict(offsets=np.asarray(offsets).reshape(-1, 2),
                            probe_losses=np.asarray(losses).reshape(-1, 2),
                            probe_gradients=np.asarray(gradients).reshape(-1, 2, len(point)))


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

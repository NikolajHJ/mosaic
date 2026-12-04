"""Damped block Krylov Newton using only first derivatives of a frozen objective."""

import numpy as np

PROBE_STEP = 0.0025
BLOCK_SIZE = 4
MIN_EIGENVALUE = 0.5


def newton_direction(z, gradient, rank, gradient_at):
    """Return a direction in the full latent space and diagnostics for the projected solve.

    The first block spans the gradient and reproducible random directions. Later
    blocks extend it with Hessian-vector products. All probes use raw gradients,
    even if the right-hand side of the Newton system has been norm-clipped.
    """
    size = len(z)
    if not 1 <= rank <= size:
        raise ValueError("Newton rank must be between 1 and the latent dimension.")
    norm = np.linalg.norm(gradient)
    if not norm:
        return np.zeros(size), {"rank": 0, "probes": 0, "shift": 0.0}

    rng = np.random.default_rng(17)
    q = np.empty((size, rank))
    hq = np.empty_like(q)
    seeds = np.column_stack(
        (-gradient / norm, rng.standard_normal((size, BLOCK_SIZE - 1)))
    )
    for j in range(rank):
        v = seeds[:, j] if j < BLOCK_SIZE else hq[:, j - BLOCK_SIZE]
        basis = q[:, :j]
        # Reorthogonalize twice. Flat curvature may require an independent restart.
        for _ in range(2):
            residual = v - basis @ (basis.T @ v)
            residual -= basis @ (basis.T @ residual)
            length = np.linalg.norm(residual)
            if length > 1e-10 * max(1.0, np.linalg.norm(v)):
                break
            v = rng.standard_normal(size)
        else:
            raise FloatingPointError("Could not extend the latent Krylov basis.")
        unit = q[:, j] = residual / length
        plus = (z + PROBE_STEP * unit).astype(z.dtype)
        minus = (z - PROBE_STEP * unit).astype(z.dtype)
        width = (plus.astype(float) - minus) @ unit
        if width <= 0:
            raise FloatingPointError(
                "Latent probe spacing vanished at decoder precision."
            )
        hq[:, j] = (gradient_at(plus) - gradient_at(minus)) / width

    raw = q.T @ hq
    if not np.isfinite(raw).all():
        raise FloatingPointError("Nonfinite projected latent Hessian.")
    values, vectors = np.linalg.eigh((raw + raw.T) * 0.5)
    floor = max(MIN_EIGENVALUE, 1e-3 * np.abs(values).max())
    shift = float(max(0.0, floor - values[0]))
    direction = -q @ (vectors @ ((vectors.T @ (q.T @ gradient)) / (values + shift)))
    return direction, {"rank": rank, "probes": 2 * rank, "shift": shift}

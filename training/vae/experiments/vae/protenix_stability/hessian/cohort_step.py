"""Three paired methods with a shared, fixed scalar objective and raw-gradient probes."""

import numpy as np

from .approximate import block_krylov16
from .curvature import newton_direction

METHODS = ("newton", "guarded", "plain")


def update(method, z, radius, config, center, probe, value):
    if method not in METHODS:
        raise ValueError(method)
    gradient, loss = center(z)
    gradient = np.asarray(gradient, dtype=float)
    if (
        gradient.shape != z.shape
        or not np.isfinite(gradient).all()
        or not np.isfinite(loss)
    ):
        raise FloatingPointError("Nonfinite or malformed center")
    guarded = method != "plain"
    norm = float(np.linalg.norm(gradient))
    factor = min(1.0, config["gradient_cap"] / norm) if guarded and norm else 1.0
    rhs = gradient * factor
    details = {
        "gradient_norm": norm,
        "gradient_clipped": factor < 1,
        "probes": 0,
        "shift": None,
    }
    if method == "newton" and norm:
        basis, raw, _ = block_krylov16(z, gradient, probe, config["fd_step"])
        direction, _, _, info = newton_direction(
            raw, basis.T @ rhs, None, minimum_eigenvalue=config["floor"]
        )
        delta = config["newton_lr"] * (basis @ direction)
        details.update(probes=32, shift=info["diagonal_shift"])
    else:
        delta = -config["sgd_lr"] * rhs
    length = float(np.linalg.norm(delta))
    if not np.isfinite(length):
        raise FloatingPointError("Nonfinite proposal")
    capped = guarded and length > radius
    if capped:
        delta *= radius / length
    details.update(
        step_clipped=capped,
        radius=radius if guarded else None,
        accepted=False,
        trials=0,
        step_norm=0.0,
        scale=0.0,
        center=loss,
    )
    for i in range(9 if guarded else 1):
        scale = 2.0**-i
        point = (z + scale * delta).astype(np.float32)
        if np.array_equal(point, z):
            break
        if not np.isfinite(point).all():
            raise FloatingPointError("Nonfinite proposed latent")
        if guarded:
            details["trials"] += 1
            trial = value(point)
            if not np.isfinite(trial) or trial >= loss - 1e-7 * min(1.0, abs(loss)):
                continue
            details["trial_loss"] = trial
        details.update(
            accepted=True,
            scale=scale,
            step_norm=float(np.linalg.norm(point.astype(float) - z)),
        )
        return (
            point,
            min(config["step_cap"], 2 * radius) if guarded else radius,
            details,
        )
    return z, max(1e-6, radius / 4) if guarded else radius, details

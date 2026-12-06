"""One quadratic proposal per budgeted trust-region attempt. No line search."""

import numpy as np
from .curvature import alternative_direction


def propose(z, g, q, raw, radius):
    small, h, _, info = alternative_direction(raw, q.T @ g, radius, "trust-region")
    point = (z + q @ small).astype(np.float32)
    actual = point.astype(float) - z
    d = q.T @ actual
    predicted_reduction = -float(g @ actual + 0.5 * d @ h @ d)
    return point, predicted_reduction, info


def assess(predicted, actual, length, radius):
    if not np.isfinite([predicted, actual, length, radius]).all():
        raise FloatingPointError("Nonfinite quadratic trial")
    ratio = actual / predicted if predicted > 1e-12 else None
    ok = actual > 1e-7 and ratio is not None and ratio >= 0.1
    if not ok or ratio < 0.25:
        new = max(1e-6, radius * 0.25)
    elif ratio > 0.75 and length >= 0.9 * radius:
        new = min(0.5, radius * 2)
    else:
        new = radius
    return dict(accepted=bool(ok), rho=ratio, next_radius=new)

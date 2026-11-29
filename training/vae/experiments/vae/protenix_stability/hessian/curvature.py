"""One dense central-difference latent Hessian and a shifted Newton direction."""

import numpy as np

# The original founder solve left its smallest shifted eigenvalue close to 0.5.
# This lower bound stabilizes uncapped learning-rate sweeps without fixing their step length.
PROPORTIONAL_EIGEN_FLOOR = 0.5


def dense_hessian(point, gradient_and_loss, step, progress=None, *, evaluate_many=None):
    """Probe both sides of each FP32 coordinate, differencing in FP64."""
    point = np.asarray(point)
    if point.ndim != 1 or point.dtype != np.float32 or not np.isfinite(point).all():
        raise ValueError("Expected one finite FP32 latent")
    if not np.isfinite(step) or step <= 0:
        raise ValueError("Require a positive finite coordinate step")
    n = point.size
    gradients = np.empty((n, 2, n), dtype=np.float32)
    losses = np.empty((n, 2))
    offsets = np.empty((n, 2))
    def probes():
        for i in range(n):
            for j, sign in enumerate((-1, 1)):
                probe = point.copy()
                probe[i] += sign * step
                offsets[i, j] = float(probe[i]) - float(point[i])
                if sign * offsets[i, j] <= 0:
                    raise ValueError("Coordinate perturbation rounded away")
                yield probe

    responses = (map(gradient_and_loss, probes()) if evaluate_many is None
                 else evaluate_many(probes()))
    for index, (grad, loss) in zip(range(2 * n), responses, strict=True):
        i, j = divmod(index, 2)
        if grad.shape != (n,) or not np.isfinite(grad).all() or not np.isfinite(loss):
            raise ValueError(f"Invalid probe on coordinate {i}")
        gradients[i, j], losses[i, j] = grad, loss
        if j == 1 and progress is not None:
            progress(i + 1)
    widths = offsets[:, 1] - offsets[:, 0]
    raw = ((gradients[:, 1].astype(np.float64) - gradients[:, 0]) / widths[:, None]).T
    return raw, dict(probe_gradients=gradients, probe_losses=losses, offsets=offsets)


def newton_direction(raw, gradient, radius, *, minimum_eigenvalue=1e-12):
    """Symmetrize and shift to positive definite. A supplied radius also bounds the step."""
    gradient = np.asarray(gradient, dtype=np.float64)
    if (raw.shape != (gradient.size, gradient.size) or gradient.ndim != 1
            or not np.isfinite(raw).all() or not np.isfinite(gradient).all()
            or not np.isfinite(minimum_eigenvalue) or minimum_eigenvalue <= 0
            or (radius is not None and (not np.isfinite(radius) or radius <= 0))):
        raise ValueError("Invalid Hessian, gradient or trust radius")
    symmetric = (raw + raw.T) / 2
    eigenvalues, vectors = np.linalg.eigh(symmetric)
    coefficients = vectors.T @ gradient
    # Keep at least 1e-3 of the spectral radius of positive curvature.
    floor = max(minimum_eigenvalue, 1e-3 * np.max(np.abs(eigenvalues)))
    shift = max(0., floor - eigenvalues[0])

    def components(mu):
        return -coefficients / (eigenvalues + mu)

    if radius is not None and np.linalg.norm(components(shift)) > radius:
        lo, hi = shift, shift + np.linalg.norm(gradient) / radius
        for _ in range(60):
            mid = (lo + hi) / 2
            if np.linalg.norm(components(mid)) > radius:
                lo = mid
            else:
                hi = mid
        shift = hi
    direction = vectors @ components(shift)
    if not np.isfinite(direction).all():
        raise FloatingPointError("Nonfinite Newton displacement")
    raw_norm = float(np.linalg.norm(raw))
    denom = np.linalg.norm(gradient) * np.linalg.norm(direction)
    info = dict(asymmetry_frobenius_ratio=float(np.linalg.norm(raw - raw.T) / raw_norm) if raw_norm else 0.,
                eigen_min=float(eigenvalues[0]), eigen_max=float(eigenvalues[-1]),
                negative_eigenvalues=int(np.sum(eigenvalues < 0)), curvature_floor=float(floor),
                diagonal_shift=float(shift), shifted_condition=float((eigenvalues[-1] + shift) / (eigenvalues[0] + shift)),
                direction_norm=float(np.linalg.norm(direction)),
                cosine_negative_gradient=float(-gradient @ direction / denom) if denom else None)
    return direction, symmetric, eigenvalues, info


def trust_region_step(eigenvalues, coefficients, radius):
    """Minimize the quadratic on the L2 ball in its orthonormal eigenbasis."""
    shift = max(0., -eigenvalues[0])
    curvature = eigenvalues + shift
    null = curvature == 0.
    step = np.divide(-coefficients, curvature, out=np.zeros_like(coefficients), where=~null)
    length = np.linalg.norm(step)
    null_gradient = np.linalg.norm(coefficients[null])
    if null_gradient == 0. and length <= radius:
        if shift > 0.:
            # In the hard case use a minimum-eigenvalue direction to reach the boundary.
            step[0] = np.sqrt((radius - length) * (radius + length))
        return step, shift

    # Search the positive offset from the PSD bound to retain tiny near-hard offsets.
    lo, hi = 0., np.linalg.norm(coefficients) / radius
    if length < radius:
        room = np.sqrt((radius - length) * (radius + length))
        hi = min(hi, null_gradient / room)
    for _ in range(100):
        mid = lo + (hi - lo) / 2.
        if mid in (lo, hi):
            break
        if np.linalg.norm(coefficients / (curvature + mid)) > radius:
            lo = mid
        else:
            hi = mid
    return -coefficients / (curvature + hi), shift + hi


def alternative_direction(raw, gradient, radius, method):
    """Use absolute spectral curvature or solve the indefinite trust-region model."""
    if (gradient.ndim != 1 or raw.shape != (gradient.size, gradient.size)
            or not np.isfinite(raw).all() or not np.isfinite(gradient).all()
            or not np.isfinite(radius) or radius <= 0.):
        raise ValueError("Invalid Hessian, gradient or trust radius")
    symmetric = (raw + raw.T) / 2.
    eigenvalues, vectors = np.linalg.eigh(symmetric)
    coefficients = vectors.T @ gradient
    if method == "saddle-free":
        floor = max(PROPORTIONAL_EIGEN_FLOOR, 1e-3 * np.max(np.abs(eigenvalues)))
        step = -coefficients / np.maximum(np.abs(eigenvalues), floor)
        diagnostics = dict(curvature_floor=float(floor))
    elif method == "trust-region":
        step, shift = trust_region_step(eigenvalues, coefficients, radius)
        diagnostics = dict(trust_region_multiplier=float(shift))
    else:
        raise ValueError(f"Unexpected Hessian proposal method {method!r}")
    direction = vectors @ step
    if not np.isfinite(direction).all():
        raise FloatingPointError("Nonfinite Hessian displacement")
    raw_norm = np.linalg.norm(raw)
    direction_norm = np.linalg.norm(direction)
    denom = np.linalg.norm(gradient) * direction_norm
    diagnostics.update(asymmetry_frobenius_ratio=float(np.linalg.norm(raw - raw.T) / raw_norm) if raw_norm else 0.,
                       eigen_min=float(eigenvalues[0]), eigen_max=float(eigenvalues[-1]),
                       negative_eigenvalues=int(np.sum(eigenvalues < 0)), direction_norm=float(direction_norm),
                       cosine_negative_gradient=float(-gradient @ direction / denom) if denom else None)
    return direction, symmetric, eigenvalues, diagnostics

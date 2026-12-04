"""Full finite-difference latent curvature for the Stage 1 VAE.

The dense estimate, damped Newton solve, and rank-16 basis come from
curvature.py and approximate.py on
codex/protenix-latent-full-hessian at dee6428936dcfa70f9cdd5fdbde9409ce604e970.
"""

from dataclasses import dataclass
import math

import numpy as np


@dataclass(frozen=True)
class HessianOptions:
    difference_step: float = 0.0025
    max_step_norm: float = 0.5
    method: str = "dense"

    @classmethod
    def from_config(cls, options):
        if not isinstance(options, dict) or options.keys() - {
            "enabled", "method", "difference_step", "max_step_norm",
        }:
            raise ValueError("vae_hessian accepts enabled, method, difference_step and max_step_norm.")
        enabled = options.get("enabled", False)
        if type(enabled) is not bool:
            raise ValueError("vae_hessian.enabled must be a YAML boolean.")
        method = options.get("method", cls.method)
        if method not in ("dense", "block_krylov16"):
            raise ValueError("vae_hessian.method must be dense or block_krylov16.")
        difference_step = options.get("difference_step", cls.difference_step)
        max_step_norm = options.get("max_step_norm", cls.max_step_norm)
        if any(type(value) not in (int, float) or not math.isfinite(value) or value <= 0
               for value in (difference_step, max_step_norm)):
            raise ValueError("VAE Hessian difference_step and max_step_norm must be finite and positive.")
        return cls(float(difference_step), float(max_step_norm), method) if enabled else None

    def displacement(self, point, gradient, probe, learning_rate):
        # Scale the gradient before the damped solve so the radius caps the applied step.
        applied_gradient = learning_rate * np.asarray(gradient, dtype=np.float64)
        if self.method == "dense":
            raw, _ = dense_hessian(point, probe, self.difference_step)
            direction, _, _, diagnostics = newton_direction(raw, applied_gradient, self.max_step_norm)
            return direction, diagnostics | {"gradient_probes": 2 * point.size}

        # Preserve the source branch's four-lane basis construction. The
        # Stage 1 scorer evaluates those lanes individually.
        def evaluate_block(points):
            return map(probe, points)

        basis, raw, probes = block_krylov16(point, gradient, evaluate_block, self.difference_step)
        rank = basis.shape[1]
        diagnostics = {}
        direction = np.zeros_like(applied_gradient)
        if rank:
            projected_gradient = basis.T @ applied_gradient
            step, _, _, diagnostics = newton_direction(raw, projected_gradient, self.max_step_norm)
            direction = basis @ step
        return direction, diagnostics | {
            "gradient_probes": 2 * rank,
            "krylov_rank": rank,
            "block_restarts": probes["block_restarts"],
            "direction_norm": float(np.linalg.norm(direction)),
        }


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


BLOCK_SEED = 17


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

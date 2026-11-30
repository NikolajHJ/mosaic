"""Stateful directions for the matched wall-time experiment."""

from collections import deque
import time

import numpy as np

from .approximate import block_krylov16
from .curvature import PROPORTIONAL_EIGEN_FLOOR, newton_direction


class LimitedMemoryBFGS:
    memory = 10

    def __init__(self, initial_scale):
        self.initial_scale = initial_scale
        self.history = deque(maxlen=self.memory)
        self.previous = None

    def __call__(self, point, gradient, _probe_batch):
        if self.previous is not None:
            previous_point, previous_gradient = self.previous
            displacement = point - previous_point
            change = gradient - previous_gradient
            curvature = float(displacement @ change)
            norm_product = float(np.linalg.norm(displacement) * np.linalg.norm(change))
            if curvature > 1e-8 * norm_product:
                self.history.append((displacement, change, curvature))
        self.previous = (point.astype(float), gradient.copy())

        direction = gradient.copy()
        coefficients = []
        scale = self.initial_scale
        if self.history:
            _, change, curvature = self.history[-1]
            scale = curvature / float(change @ change)
        for displacement, change, curvature in reversed(self.history):
            alpha = float(displacement @ direction) / curvature
            coefficients.append(alpha)
            direction -= alpha * change
        direction *= scale
        for (displacement, change, curvature), alpha in zip(self.history, reversed(coefficients), strict=True):
            direction += displacement * (alpha - float(change @ direction) / curvature)

        if np.any(gradient) and (not np.isfinite(direction).all() or float(gradient @ direction) <= 0):
            self.history.clear()
            direction = self.initial_scale * gradient
        return -direction, None, dict(lbfgs_pairs=len(self.history))


class ReusedKrylov:
    interval = 5

    def __init__(self, complement_scale, step):
        self.complement_scale = complement_scale
        self.step = step
        self.cache = None
        self.age = self.interval

    def invalidate(self):
        self.cache = None

    def __call__(self, point, gradient, probe_batch):
        start = time.monotonic()
        rebuilt = self.cache is None or self.age >= self.interval
        if rebuilt:
            basis, raw, probes = block_krylov16(point, gradient, probe_batch, self.step)
            self.cache = basis, raw
            self.age = 0
            if probes["offsets"].shape[0] != basis.shape[1]:
                raise RuntimeError("Incomplete Krylov probes")
        construction = time.monotonic() - start if rebuilt else 0.
        basis, raw = self.cache
        local_gradient = basis.T @ gradient
        complement = gradient - basis @ local_gradient
        direction = -self.complement_scale * complement
        matrix = None
        if basis.shape[1]:
            local_step, symmetric, _, _ = newton_direction(
                raw, local_gradient, None, minimum_eigenvalue=PROPORTIONAL_EIGEN_FLOOR)
            direction += basis @ local_step
            matrix = basis @ symmetric @ basis.T
        diagnostics = dict(krylov_rank=basis.shape[1], curvature_rebuilt=rebuilt, curvature_age=self.age,
                           curvature_construction_seconds=construction,
                           gradient_complement_norm=float(np.linalg.norm(complement)))
        self.age += 1
        return direction, matrix, diagnostics

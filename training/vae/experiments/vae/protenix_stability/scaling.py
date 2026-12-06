"""Global norm clipping and Adam proposals for a single frozen-model latent.

Trial generation is side-effect free. A line search may reject an entire
ladder and retry a smaller ladder at the same center. Only an accepted update
advances the Adam clock and its moments.
"""

from dataclasses import dataclass
import math

import torch


SCALED_MODES = ("clipped", "adam", "clipped_adam", "checked_adam")
ADAM_MODES = ("adam", "clipped_adam", "checked_adam")


@dataclass(frozen=True)
class ScalingConfig:
    clip_norm: float
    beta1: float = .9
    beta2: float = .999
    epsilon: float = 1e-8

    def __post_init__(self):
        if not math.isfinite(self.clip_norm) or self.clip_norm <= 0:
            raise ValueError("clip_norm must be a finite positive global L2 bound")
        if not 0 <= self.beta1 < 1 or not 0 <= self.beta2 < 1:
            raise ValueError("Adam beta values must lie in [0, 1)")
        if not math.isfinite(self.epsilon) or self.epsilon <= 0:
            raise ValueError("Adam epsilon must be finite and positive")


@dataclass(frozen=True)
class Proposal:
    displacement: torch.Tensor
    diagnostics: dict
    step: int
    first_moment: torch.Tensor | None
    second_moment: torch.Tensor | None


class LatentStepPolicy:
    """One optimizer instance per arm and seed, using ordinary Adam without decay.

    Choose Adam's scalar LR once so the first displacement has the same
    L2 norm as capped raw SGD at this starting point. Subsequent proposals
    use this same scalar LR and the common final displacement cap.
    """

    def __init__(self, mode, config, *, learning_rate, max_step_norm):
        if mode not in SCALED_MODES:
            raise ValueError(f"Unknown scaling rule {mode}")
        for value in (learning_rate, max_step_norm):
            if not math.isfinite(value) or value <= 0:
                raise ValueError("Learning rate and displacement cap must be finite and positive")
        self.mode = mode
        self.config = config
        self.base_lr = learning_rate
        self.max_step_norm = max_step_norm
        self.learning_rate = None if mode in ADAM_MODES else learning_rate
        self.step = 0
        self.first_moment = self.second_moment = None

    @torch.no_grad()
    def propose(self, gradient):
        raw_norm = float(gradient.norm())
        if not math.isfinite(raw_norm):
            raise FloatingPointError("Nonfinite latent gradient norm")
        clip_factor = 1.
        if self.mode in ("clipped", "clipped_adam") and raw_norm > self.config.clip_norm:
            clip_factor = self.config.clip_norm / raw_norm
        scaled = gradient * clip_factor
        first = second = None
        step = self.step + 1
        reference_norm = min(self.base_lr * raw_norm, self.max_step_norm)
        lr = self.learning_rate
        if self.mode in ADAM_MODES:
            beta1, beta2 = self.config.beta1, self.config.beta2
            first = (1. - beta1) * scaled
            second = (1. - beta2) * scaled.square()
            if self.first_moment is not None:
                first = first + beta1 * self.first_moment
                second = second + beta2 * self.second_moment
            if not bool(first.isfinite().all() and second.isfinite().all()):
                raise FloatingPointError("Nonfinite Adam moments")
            corrected_first = first / (1. - beta1 ** step)
            corrected_second = second / (1. - beta2 ** step)
            direction = corrected_first / (corrected_second.sqrt() + self.config.epsilon)
            if lr is None:
                direction_norm = float(direction.norm())
                if not direction_norm or not math.isfinite(direction_norm):
                    raise FloatingPointError("Adam first-step calibration requires a finite nonzero gradient")
                lr = reference_norm / direction_norm
        else:
            direction = scaled
        unbounded = -lr * direction
        norm = float(unbounded.norm())
        if not math.isfinite(norm):
            raise FloatingPointError("Nonfinite scaled latent displacement")
        bound = self.max_step_norm / norm if norm > self.max_step_norm else 1.
        displacement = unbounded * bound
        diagnostics = dict(optimizer_step=step, raw_gradient_norm=raw_norm,
                           clip_factor=clip_factor, optimizer_input_norm=float(scaled.norm()),
                           effective_lr=lr, raw_sgd_reference_step_norm=reference_norm,
                           pre_cap_displacement_norm=norm, displacement_cap_factor=bound,
                           direction_dot_gradient=float((gradient * displacement).sum()))
        return Proposal(displacement, diagnostics, step, first, second)

    def commit(self, proposal):
        if proposal.step != self.step + 1:
            raise ValueError("Cannot commit a proposal from a previous optimizer step")
        self.step = proposal.step
        self.first_moment = proposal.first_moment
        self.second_moment = proposal.second_moment
        self.learning_rate = proposal.diagnostics["effective_lr"]

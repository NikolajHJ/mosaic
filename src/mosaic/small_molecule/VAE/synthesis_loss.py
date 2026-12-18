"""Stage 1 objective terms for the frozen SynFrag and DFRscore soft adapters."""

from dataclasses import dataclass
import hashlib
import math
from pathlib import Path
from typing import Callable

import jax
import jax.numpy as jnp
import numpy as np
import torch

from .synthesis_graph import SPEC, from_compact


LOG_LOSS_EPSILON = 1e-6

SYNFRAG_WEIGHTS_SHA256 = "b199767d33d30dd9314c2a06de35786f29b3b230ca84d3043a830da854b96eba"


def _graph_difficulty(model):
    """Use Torch first derivatives in the JAX graph loss and Krylov probes."""

    def torch_inputs(atoms, bonds, *, requires_grad=False):
        return tuple(
            torch.tensor(np.asarray(values), dtype=torch.float32, requires_grad=requires_grad)
            for values in (atoms, bonds)
        )

    def torch_score(atoms, bonds):
        return model(*from_compact(atoms, bonds))["difficulty"].reshape(())

    def value(atoms, bonds):
        with torch.no_grad():
            try:
                score = torch_score(*torch_inputs(atoms, bonds))
            except (FloatingPointError, torch.linalg.LinAlgError):
                return np.asarray(np.nan, dtype=atoms.dtype)
        return np.asarray(score.numpy(), dtype=atoms.dtype)

    def value_and_gradient(atoms, bonds):
        with torch.enable_grad():
            inputs = torch_inputs(atoms, bonds, requires_grad=True)
            try:
                score = torch_score(*inputs)
                atom_grad, bond_grad = torch.autograd.grad(score, inputs)
            except (FloatingPointError, torch.linalg.LinAlgError):
                return (
                    np.asarray(np.nan, dtype=atoms.dtype),
                    np.full_like(atoms, np.nan),
                    np.full_like(bonds, np.nan),
                )
        return (
            np.asarray(score.detach().numpy(), dtype=atoms.dtype),
            np.asarray(atom_grad.numpy(), dtype=atoms.dtype),
            np.asarray(bond_grad.numpy(), dtype=bonds.dtype),
        )

    @jax.custom_vjp
    def difficulty(atoms, bonds):
        return jax.pure_callback(value, jax.ShapeDtypeStruct((), atoms.dtype), atoms, bonds)

    def forward(atoms, bonds):
        shapes = (
            jax.ShapeDtypeStruct((), atoms.dtype),
            jax.ShapeDtypeStruct(atoms.shape, atoms.dtype),
            jax.ShapeDtypeStruct(bonds.shape, bonds.dtype),
        )
        score, atom_grad, bond_grad = jax.pure_callback(value_and_gradient, shapes, atoms, bonds)
        return score, (atom_grad, bond_grad)

    def backward(gradients, cotangent):
        return tuple(cotangent * gradient for gradient in gradients)

    difficulty.defvjp(forward, backward)
    return difficulty


@dataclass(frozen=True)
class SynthesisLoss:
    model: str
    weight: float
    checkpoint_sha256: str | None
    feature_policy: str | None
    difficulty: Callable | None
    log_losses: bool = False

    @classmethod
    def from_config(cls, options, stage_path):
        if not isinstance(options, dict) or options.keys() - {"model", "weight", "checkpoint", "log_losses"}:
            raise ValueError("synthesis accepts model, weight, checkpoint and log_losses.")
        name, weight = options.get("model"), options.get("weight")
        if name not in ("synfrag", "dfrscore"):
            raise ValueError("synthesis.model must be synfrag or dfrscore.")
        if type(weight) not in (int, float) or not math.isfinite(weight) or not 0 <= weight <= 1:
            raise ValueError("synthesis.weight must be between 0 and 1.")
        log_losses = options.get("log_losses", False)
        if type(log_losses) is not bool:
            raise ValueError("synthesis.log_losses must be a YAML boolean.")
        if weight == 0:
            if log_losses:
                return cls(name, 0.0, None, None, None, log_losses=True)
            return None
        checkpoint = options.get("checkpoint")
        if not isinstance(checkpoint, str) or not checkpoint.strip():
            raise ValueError("A positive synthesis.weight requires synthesis.checkpoint.")
        checkpoint = (Path(stage_path).parent / Path(checkpoint).expanduser()).resolve()
        if name == "synfrag":
            from .synthesis_synfrag import FrozenSynFrag

            digest = SYNFRAG_WEIGHTS_SHA256
            if hashlib.sha256(checkpoint.read_bytes()).hexdigest() != digest:
                raise ValueError("SynFrag checkpoint does not match the recorded public weights.")
            model = FrozenSynFrag(SPEC, checkpoint)
            policy = model.feature_policy
        else:
            from .synthesis_dfr import DFR_WEIGHTS_SHA256, FrozenDFRscore

            digest = DFR_WEIGHTS_SHA256
            model = FrozenDFRscore(SPEC, checkpoint)
            policy = model.adapter_metadata["policy"]
        return cls(name, float(weight), digest, policy, _graph_difficulty(model), log_losses)

    def identity(self):
        return {
            "model": self.model,
            "weight": self.weight,
            "checkpoint_sha256": self.checkpoint_sha256,
            "feature_policy": self.feature_policy,
            **({"log_losses": True, "log_epsilon": LOG_LOSS_EPSILON} if self.log_losses else {}),
        }

    def mix(self, contact_loss):
        weight = self.weight

        def loss(graph, *, key):
            contact, aux = contact_loss(graph, key=key)
            metrics = {**aux, "synthesis_contact_loss": contact}
            contact_term = contact
            if self.log_losses:
                # The native contact objective is -P(contact). One minus the
                # probability is the positive loss with the same minimizer.
                contact_term = jnp.log(jnp.maximum(1 + contact, LOG_LOSS_EPSILON))
                metrics["synthesis_log_contact_loss"] = contact_term
            if weight == 0:
                return contact_term, metrics

            difficulty = self.difficulty(graph.X, graph.E_upper)
            metrics["synthesis_difficulty"] = difficulty
            synthesis_term = difficulty
            if self.log_losses:
                synthesis_term = jnp.log(jnp.maximum(difficulty, LOG_LOSS_EPSILON))
                metrics["synthesis_log_difficulty"] = synthesis_term
            if weight == 1:
                return synthesis_term, metrics
            return (1 - weight) * contact_term + weight * synthesis_term, metrics

        return loss

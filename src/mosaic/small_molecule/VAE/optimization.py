"""Update a latent using the existing scorer's atom and bond probability gradients."""

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import jax.numpy as jnp
import numpy as np
import torch

from mosaic.small_molecule.core.state import RelaxedGraph, validate_graph

from .newton import newton_direction
from .provider import load_provider


@dataclass(frozen=True)
class UpdateSettings:
    optimizer: str = "sgd"
    rank: int | None = None
    gradient_clip: float | None = None
    step_clip: float | None = None
    backtracking: bool = False

    @classmethod
    def parse(cls, options, dimension):
        method = options.get("optimizer", "sgd")
        if method not in ("sgd", "hessian"):
            raise ValueError("vae.optimizer must be sgd or hessian.")
        newton = method == "hessian"
        # Rank 16 worked well in the BRD4 pilots. Smaller decoders can use their full dimension.
        rank = options.get("rank", min(16, dimension) if newton else None)
        if not newton and rank is not None:
            raise ValueError("vae.rank requires vae.optimizer: hessian.")
        if newton and (type(rank) is not int or not 1 <= rank <= dimension):
            raise ValueError(f"vae.rank must be an integer from 1 to {dimension}.")
        backtracking = options.get("backtracking", newton)
        if type(backtracking) is not bool:
            raise ValueError("vae.backtracking must be a YAML boolean.")

        def limit(name, default):
            value = options.get(name, default if newton else None)
            if value is not None and (
                type(value) not in (float, int)
                or not math.isfinite(value)
                or value <= 0
            ):
                raise ValueError(
                    f"vae.{name} must be a positive finite number or null."
                )
            return value

        return cls(
            method,
            rank,
            limit("gradient_clip", 1.0),
            limit("step_clip", 0.5),
            backtracking,
        )


class LatentOptimization:
    """One frozen model, one latent vector, and a fixed set of occupied slots."""

    @classmethod
    def create(cls, general, general_path, n_atoms, *, saved=None, smiles=None):
        options = general.get("vae", {})
        allowed = {"checkpoint", "temperature", *UpdateSettings.__dataclass_fields__}
        if not isinstance(options, dict) or options.keys() - allowed:
            raise ValueError("vae accepts " + ", ".join(sorted(allowed)) + ".")
        checkpoint = options.get("checkpoint")
        if checkpoint is not None:
            checkpoint = (
                Path(general_path).parent / Path(checkpoint).expanduser()
            ).resolve()
        provider = load_provider(checkpoint)
        settings = UpdateSettings.parse(options, provider.latent_dim)
        if type(n_atoms) is not int or not 1 <= n_atoms <= provider.capacity:
            raise ValueError(
                f"n_atoms must be between 1 and {provider.capacity} for this VAE."
            )
        temperature = float(options.get("temperature", 1.0))
        rate = float(general["learning_rate"])
        if not all(math.isfinite(v) and v > 0 for v in (temperature, rate)):
            raise ValueError(
                "VAE temperature and latent learning_rate must be finite and positive."
            )
        identity = {
            "provider": provider.identity,
            "temperature": temperature,
            "n_atoms": n_atoms,
        }
        if saved is None:
            init = general.get("initialization", {})
            smiles = smiles or init.get("smiles")
            if init.get("input") and not smiles:
                raise ValueError(
                    "VAE initialization needs a SMILES string for a prepared input."
                )
            z, slots = provider.initialize(
                n_atoms, general.get("seed", 17), smiles=smiles
            )
        else:
            if not {"vae_z", "vae_slots", "vae_identity", "X", "E_upper"}.issubset(
                saved.keys()
            ):
                raise ValueError(
                    "Resuming VAE optimization requires a saved latent checkpoint."
                )
            if json.loads(saved["vae_identity"].item()) != identity:
                raise ValueError(
                    "Starting checkpoint uses a different VAE, temperature or atom count."
                )
            z = torch.from_numpy(saved["vae_z"])
            slots = torch.from_numpy(saved["vae_slots"])
        if (
            z.shape != (1, provider.latent_dim)
            or z.dtype != torch.float32
            or not torch.isfinite(z).all()
            or slots.dtype != torch.int64
            or slots.shape != (n_atoms,)
            or len(torch.unique(slots)) != n_atoms
            or (slots < 0).any()
            or (slots >= provider.capacity).any()
        ):
            raise ValueError("Invalid VAE latent or occupied slot indices.")
        session = cls(provider, z, slots, identity, rate, settings)
        if saved is not None:
            if "vae_update" in saved:
                update = json.loads(saved["vae_update"].item())
                if (
                    update["settings"] == asdict(settings)
                    and settings.step_clip is not None
                ):
                    radius = update["radius"]
                    if not 0 < radius <= settings.step_clip:
                        raise ValueError("Invalid saved latent step radius.")
                    session.radius = radius
            for field in ("X", "E_upper"):
                graph_value = np.asarray(getattr(session.graph(), field))
                if graph_value.shape != saved[field].shape or not np.allclose(
                    graph_value, saved[field], rtol=2e-5, atol=1e-6
                ):
                    raise ValueError(
                        "The decoded latent does not reproduce the saved graph."
                    )
        return session

    def __init__(self, provider, z, slots, identity, rate, settings=UpdateSettings()):
        self.provider = provider
        self.slots = slots.detach().clone()
        self.identity = identity
        self.learning_rate = rate
        self.settings = settings
        self.radius = settings.step_clip
        self.last_update = None
        self.last_gradient_norm = None
        self._decode(z)

    def _decode(self, z):
        self.z, self._outputs, self._graph = self._point(z)

    def _point(self, z):
        z = z.detach().requires_grad_(True)
        outputs = self.provider.decode(
            z, self.slots, temperature=self.identity["temperature"]
        )
        x, edges = outputs
        if any(t.numel() and not t.requires_grad for t in outputs):
            raise ValueError(
                "VAE decoder detached the required atom or bond probability path."
            )
        graph = RelaxedGraph(
            jnp.asarray(x.detach().numpy()), jnp.asarray(edges.detach().numpy())
        )
        validate_graph(graph)
        return z, outputs, graph

    @property
    def optimizer_record(self):
        name = "latent_hessian" if self.settings.rank else "latent_gradient"
        return {
            "name": name,
            "learning_rate": self.learning_rate,
            "vae": self.identity,
            **asdict(self.settings),
        }

    def arrays(self):
        return {
            "vae_z": self.z.detach().numpy(),
            "vae_slots": self.slots.numpy(),
            "vae_update": json.dumps(
                {"settings": asdict(self.settings), "radius": self.radius}
            ),
            "vae_identity": json.dumps(self.identity, sort_keys=True),
        }

    def graph(self):
        return self._graph

    @staticmethod
    def _gradient(z, outputs, evaluation):
        # JAX differentiated the scorer with respect to its two probability arrays.
        # Give those exact cotangents to the same Torch forward that produced them.
        active_outputs = []
        cotangents = []
        for output, gradient in zip(
            outputs, (evaluation.gradients.X, evaluation.gradients.E_upper)
        ):
            if output.numel():
                active_outputs.append(output)
                cotangents.append(
                    torch.tensor(np.asarray(gradient), dtype=output.dtype)
                )
        (grad,) = torch.autograd.grad(active_outputs, z, grad_outputs=cotangents)
        if not torch.isfinite(grad).all():
            raise FloatingPointError("Nonfinite VAE latent gradient.")
        return grad

    def step(self, evaluation, evaluate=None):
        """Use the same prepared loss, targets and random key for every probe and trial."""
        if evaluation.graph is not self._graph:
            raise ValueError(
                "VAE update requires the evaluation of the current decoded graph."
            )
        cfg = self.settings
        if (cfg.rank or cfg.backtracking) and evaluate is None:
            raise ValueError(
                "Hessian and backtracking require a frozen graph evaluation callback."
            )

        def gradient_at(point):
            z, outputs, graph = self._point(torch.from_numpy(point[None]))
            return self._gradient(z, outputs, evaluate(graph)).double().numpy().ravel()

        grad = self._gradient(self.z, self._outputs, evaluation)
        norm = self.last_gradient_norm = float(grad.double().norm())
        clipped = cfg.gradient_clip is not None and norm > cfg.gradient_clip
        if clipped:
            grad = grad * (cfg.gradient_clip / norm)
        z = self.z.detach()
        diagnostics = {"probes": 0}
        if cfg.rank:
            direction, diagnostics = newton_direction(
                z.numpy().ravel(), grad.double().numpy().ravel(), cfg.rank, gradient_at
            )
            delta = self.learning_rate * torch.from_numpy(direction[None])
        else:
            delta = -self.learning_rate * grad
        length = float(delta.double().norm())
        if not math.isfinite(length):
            raise FloatingPointError("Nonfinite VAE latent update.")
        capped = self.radius is not None and length > self.radius
        if capped:
            delta *= self.radius / length
        info = dict(
            diagnostics,
            gradient_clipped=clipped,
            step_clipped=capped,
            radius=self.radius,
            accepted=False,
            trials=0,
            scale=0.0,
            step_norm=0.0,
        )
        for i in range(9 if cfg.backtracking else 1):
            scale = 2.0**-i
            proposed = (z + scale * delta).to(z.dtype)
            if torch.equal(proposed, z):
                break
            if not torch.isfinite(proposed).all():
                raise FloatingPointError("Nonfinite proposed latent.")
            candidate = self._point(proposed)
            if cfg.backtracking:
                info["trials"] += 1
                try:
                    value = float(evaluate(candidate[2]).value)
                except FloatingPointError:
                    continue
                center = float(evaluation.value)
                tolerance = 1e-7 * min(1.0, abs(center))
                if not math.isfinite(value) or not value < center - tolerance:
                    continue
            self.z, self._outputs, self._graph = candidate
            info.update(
                accepted=True,
                scale=scale,
                step_norm=float((proposed.double() - z).norm()),
            )
            break
        if not info["accepted"]:
            self._decode(
                z
            )  # Refresh the consumed autograd tape without moving the latent.
        if cfg.backtracking and self.radius is not None:
            self.radius = min(
                cfg.step_clip,
                self.radius * 2 if info["accepted"] else max(1e-6, self.radius / 4),
            )
        self.last_update = info
        return self.graph()

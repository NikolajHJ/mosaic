"""Update a latent using the existing scorer's atom and bond probability gradients."""

from dataclasses import asdict
import json
import math
from pathlib import Path

import jax.numpy as jnp
import numpy as np
import torch

from mosaic.small_molecule.core.state import RelaxedGraph, validate_graph
from .provider import load_provider


class LatentOptimization:
    """One frozen model, one latent vector, and a fixed set of occupied slots."""

    @classmethod
    def create(cls, general, general_path, n_atoms, *, saved=None, smiles=None, size_options=None):
        options = general.get("vae", {})
        if not isinstance(options, dict) or options.keys() - {"checkpoint", "temperature"}:
            raise ValueError("vae accepts checkpoint and temperature.")
        checkpoint = options.get("checkpoint")
        if checkpoint is not None:
            checkpoint = (Path(general_path).parent / Path(checkpoint).expanduser()).resolve()
        provider = load_provider(checkpoint)
        if type(n_atoms) is not int or not 1 <= n_atoms <= provider.capacity:
            raise ValueError(f"n_atoms must be between 1 and {provider.capacity} for this VAE.")
        temperature = float(options.get("temperature", 1.0))
        rate = float(general["learning_rate"])
        if not all(math.isfinite(v) and v > 0 for v in (temperature, rate)):
            raise ValueError("VAE temperature and latent learning_rate must be finite and positive.")
        identity = {"provider": provider.identity, "temperature": temperature, "n_atoms": n_atoms}
        policy = None
        if size_options is not None:
            from .variable_size import MIN_ATOMS, SizePolicy, VariableLatentOptimization

            policy = SizePolicy.from_config(size_options)
            if n_atoms < MIN_ATOMS:
                raise ValueError(f"Variable-size VAE starts need at least {MIN_ATOMS} atoms.")
            identity["size_policy"] = asdict(policy)
        if saved is None:
            init = general.get("initialization", {})
            smiles = smiles or init.get("smiles")
            if init.get("input") and not smiles:
                raise ValueError("VAE initialization needs a SMILES string for a prepared input.")
            z, slots = provider.initialize(n_atoms, general.get("seed", 17), smiles=smiles)
        else:
            if not {"vae_z", "vae_slots", "vae_identity", "X", "E_upper"}.issubset(saved.keys()):
                raise ValueError("Resuming VAE optimization requires a saved latent checkpoint.")
            if json.loads(saved["vae_identity"].item()) != identity:
                raise ValueError("Starting checkpoint uses a different VAE, temperature or atom count.")
            z = torch.from_numpy(saved["vae_z"])
            slots = torch.from_numpy(saved["vae_slots"])
        slot_count = n_atoms
        if policy is not None and saved is not None:
            if "vae_slot_order" not in saved or not MIN_ATOMS <= slots.numel() <= provider.capacity:
                raise ValueError("Invalid variable-size VAE checkpoint slots.")
            slot_count = slots.numel()
        if (z.shape != (1, provider.latent_dim) or z.dtype != torch.float32
                or not torch.isfinite(z).all() or slots.dtype != torch.int64
                or slots.shape != (slot_count,) or len(torch.unique(slots)) != slot_count
                or (slots < 0).any() or (slots >= provider.capacity).any()):
            raise ValueError("Invalid VAE latent or occupied slot indices.")
        if policy is None:
            session = cls(provider, z, slots, identity, rate)
        else:
            session = VariableLatentOptimization(
                provider, z, slots, identity, rate, policy=policy,
                saved_slot_order=None if saved is None else saved["vae_slot_order"],
            )
        if saved is not None:
            for field in ("X", "E_upper"):
                graph_value = np.asarray(getattr(session.graph(), field))
                if graph_value.shape != saved[field].shape or not np.allclose(
                    graph_value, saved[field], rtol=2e-5, atol=1e-6
                ):
                    raise ValueError("The decoded latent does not reproduce the saved graph.")
        return session

    def __init__(self, provider, z, slots, identity, rate):
        self.provider = provider
        self.slots = slots.detach().clone()
        self.identity = identity
        self.learning_rate = rate
        self.last_gradient_norm = None
        self.hessian = None
        self.last_hessian = None
        self._decode(z)

    def _decode(self, z):
        self.z = z.detach().requires_grad_(True)
        self._set_outputs(self.provider.decode(self.z, self.slots, temperature=self.identity["temperature"]))

    @staticmethod
    def _as_graph(outputs):
        x, edges = outputs
        graph = RelaxedGraph(jnp.asarray(x.detach().numpy()), jnp.asarray(edges.detach().numpy()))
        validate_graph(graph)
        return graph

    def _set_outputs(self, outputs):
        if any(t.numel() and not t.requires_grad for t in outputs):
            raise ValueError("VAE decoder detached the required atom or bond probability path.")
        self._graph = self._as_graph(outputs)
        self._outputs = outputs

    @property
    def optimizer_record(self):
        record = {"name": "latent_gradient", "learning_rate": self.learning_rate, "vae": self.identity}
        if self.hessian is not None:
            name = "latent_full_hessian" if self.hessian.method == "dense" else "latent_block_krylov16"
            record.update(name=name, hessian=asdict(self.hessian))
        return record

    def arrays(self):
        return {"vae_z": self.z.detach().numpy(), "vae_slots": self.slots.numpy(),
                "vae_identity": json.dumps(self.identity, sort_keys=True)}

    def graph(self):
        return self._graph

    @staticmethod
    def _latent_gradient(evaluation, z, outputs, latent_penalty):
        # JAX differentiated the scorer with respect to its two probability arrays.
        # Give those exact cotangents to the same Torch forward that produced them.
        active_outputs = []
        cotangents = []
        for output, gradient in zip(outputs, (evaluation.gradients.X, evaluation.gradients.E_upper)):
            if output.numel():
                active_outputs.append(output)
                cotangents.append(torch.tensor(np.asarray(gradient), dtype=output.dtype))
        if latent_penalty is not None:
            active_outputs.append(latent_penalty)
            cotangents.append(torch.ones_like(latent_penalty))
        grad, = torch.autograd.grad(active_outputs, z, grad_outputs=cotangents)
        return grad

    def _probe_outputs(self, z):
        x_and_bonds = self.provider.decode(z, self.slots, temperature=self.identity["temperature"])
        return x_and_bonds, None

    def _propose(self, evaluation, latent_penalty=None, *, evaluate_probe=None):
        if evaluation.graph is not self._graph:
            raise ValueError("VAE update requires the evaluation of the current decoded graph.")
        grad = self._latent_gradient(evaluation, self.z, self._outputs, latent_penalty)
        if not torch.isfinite(grad).all():
            raise FloatingPointError("Nonfinite VAE latent gradient.")
        self.last_gradient_norm = float(grad.double().norm())
        origin = self.z.detach()
        if self.hessian is None:
            proposed = origin - self.learning_rate * grad
        else:
            if evaluate_probe is None:
                raise ValueError("The Hessian update requires a latent probe evaluator.")

            def probe(point):
                z = torch.from_numpy(point).reshape_as(origin).requires_grad_(True)
                outputs, penalty = self._probe_outputs(z)
                measured = evaluate_probe(self._as_graph(outputs))
                derivative = self._latent_gradient(measured, z, outputs, penalty)
                value = float(measured.value)
                if penalty is not None:
                    value += float(penalty.detach())
                return derivative.detach().numpy().ravel(), value

            direction, self.last_hessian = self.hessian.displacement(
                origin.numpy().ravel(), grad.detach().numpy().ravel(), probe, self.learning_rate,
            )
            proposed = origin + torch.from_numpy(direction).to(dtype=origin.dtype).reshape_as(origin)
        if not torch.isfinite(proposed).all():
            raise FloatingPointError("Nonfinite VAE latent update.")
        return proposed

    def step(self, evaluation, *, evaluate_probe=None):
        self._decode(self._propose(evaluation, evaluate_probe=evaluate_probe))
        return self.graph()

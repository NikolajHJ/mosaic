"""Direct relaxed logits with a matched decoded starting graph."""

from dataclasses import replace
from types import SimpleNamespace

import torch

from latentmol.design.latent_protenix import evaluate_point
from latentmol.graph_policy import graph_from_decoder
from latentmol.representation import DecoderOutput


class DirectLogits(torch.nn.Module):
    def __init__(self, spec, initial):
        super().__init__()
        self.spec = spec
        self.atoms = initial.atoms.shape[1:]
        self.charges = initial.charges.shape[1:]
        self.lower, self.upper = torch.triu_indices(spec.max_nodes, spec.max_nodes, offset=1)
        self.n_bonds = initial.bonds.shape[-1]
        bond = initial.bonds[:, self.lower, self.upper]
        self.initial = torch.cat([
            initial.atoms.flatten(1), initial.charges.flatten(1), bond.flatten(1),
        ], dim=1).detach()
        self.config = SimpleNamespace(latent=self.initial.shape[1])

    def decode(self, point):
        atoms, charges, upper = point.split(
            [self.atoms.numel(), self.charges.numel(), self.lower.numel() * self.n_bonds], dim=-1,
        )
        matrix = point.new_zeros((len(point), self.spec.max_nodes, self.spec.max_nodes, self.n_bonds))
        matrix[:, self.lower, self.upper] = upper.unflatten(-1, (self.lower.numel(), self.n_bonds))
        matrix = matrix + matrix.transpose(1, 2)
        return DecoderOutput(atoms.unflatten(-1, self.atoms), charges.unflatten(-1, self.charges), matrix)


def movement(left, right, active):
    """Mean decision-level TV with the same weight on each active label distribution."""
    slots = active.nonzero().flatten()
    i, j = torch.triu_indices(len(slots), len(slots), offset=1)
    fields = [
        (left.atoms[:, slots], right.atoms[:, slots]),
        (left.charges[:, slots], right.charges[:, slots]),
        (left.bonds[:, slots[i], slots[j]], right.bonds[:, slots[i], slots[j]]),
    ]
    difference = torch.cat([(a - b).abs().sum(-1) * .5 for a, b in fields], dim=1)
    return float(difference.mean())


def direct_control(model, scorer, design, start):
    """Match the first applied probability displacement in the VAE fixed-step arm."""
    z, active = start["latent"], start["active"]
    with torch.no_grad():
        decoder = DirectLogits(model.spec, model.decode(z))
    latent = evaluate_point(model, scorer, z, active, design, 0)
    direct = evaluate_point(decoder, scorer, decoder.initial, active, design, 0,
                            target_bundle=latent["target_bundle"])
    if movement(latent["graph"], direct["graph"], active) > 1e-7:
        raise ValueError("Direct and VAE starts give different relaxed molecule probabilities")
    latent_move = design.learning_rate * latent["gradient"]
    latent_move *= min(1.0, design.max_step_norm / max(float(latent_move.norm()), 1e-12))
    with torch.no_grad():
        latent_next = graph_from_decoder(model.decode(z - latent_move), model.spec,
                                         temperature=1.0, fixed_active=active)
        target = movement(latent["graph"], latent_next, active)
        grad = direct["gradient"]
        if target <= 0 or not float(grad.norm()):
            raise ValueError("Neither direct rate nor the matched probability step can be calibrated")
        def tv(rate):
            g = graph_from_decoder(decoder.decode(decoder.initial - rate * grad), model.spec,
                                   temperature=1.0, fixed_active=active)
            return movement(direct["graph"], g, active)
        lo, hi = 0.0, 1.0
        while tv(hi) < target and hi < 1e6:
            hi *= 2
        if tv(hi) < target:
            raise ValueError("Could not bracket the target probability displacement")
        for _ in range(22):
            mid = (lo + hi) / 2
            if tv(mid) < target:
                lo = mid
            else:
                hi = mid
        rate = (lo + hi) / 2
        effective_cap = max(float(grad.norm()) * rate * 4, 1e-4)
    return decoder, dict(latent=decoder.initial, active=active), replace(
        design, learning_rate=rate, max_step_norm=effective_cap,
    ), dict(native_calibration_calls=2, latent_first_tv=target, direct_first_tv=tv(rate),
            learning_rate=rate, max_step_norm=effective_cap)

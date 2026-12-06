"""Apply the tested decoder step policies to the features Protenix actually sees."""

import math

import torch

from experiments.vae.relaxed_step_projection import projected_guard, ray_guard
from latentmol.graph_policy import graph_from_decoder


POLICIES = ("refined", "projected")


def feature_change(before, after, active, spec):
    """Return per-graph maxima in atom TV, charge expectation and bond presence."""
    i, j = torch.triu_indices(active.numel(), active.numel(), 1, device=active.device)
    keep = active[i] & active[j]
    atoms = (after.atoms[:, active] - before.atoms[:, active]).abs().sum(-1).amax(-1) * .5
    charge = ((after.charges[:, active] - before.charges[:, active])
              @ after.charges.new_tensor(spec.formal_charges)).abs().amax(-1)
    bonds = (after.bonds[:, i[keep], j[keep], 0] - before.bonds[:, i[keep], j[keep], 0]).abs().amax(-1)
    return torch.stack((atoms, charge, bonds), dim=-1)


def guard_step(model, center, delta, active, temperature, *, policy, limit):
    if policy not in POLICIES or not math.isfinite(limit) or limit <= 0 or int(active.sum()) < 2:
        raise ValueError("Invalid probability guard")
    start = center["point"].detach()
    original = start + delta

    def graph(decoded):
        return graph_from_decoder(decoded, model.spec, temperature=temperature, fixed_active=active)

    def measure(before, after):
        return feature_change(graph(before), graph(after), active, model.spec).amax(-1)

    with torch.no_grad():
        reference = model.decode(start)
        original_change = measure(reference, model.decode(original))
        if not torch.isfinite(original_change).all():
            raise FloatingPointError("Nonfinite change in proposed Protenix features")
        (_, _), (point, ray_evals) = ray_guard(
            model, start, delta, reference, original_change, limit, refinements=3, measure=measure)
    corrections = 0
    projected = False
    exceeded = bool(original_change[0] > limit)
    if exceeded and policy == "projected":
        with torch.enable_grad():
            point, trials, accepted = projected_guard(
                model, start, delta, reference, original, original_change, point, limit, measure=measure)
        corrections = int(trials[0])
        projected = bool(accepted[0])
    with torch.no_grad():
        checked = feature_change(graph(reference), graph(model.decode(point)), active, model.spec)[0]
    if not torch.isfinite(checked).all() or float(checked.max()) > limit + 1e-6:
        raise AssertionError("Accepted step violates the Protenix feature limit")
    step = point.detach() - start
    norm = float(delta.norm())
    fraction = float(step.norm()) / norm if norm else 0.
    progress = float((step * delta).sum()) / norm**2 if norm else 0.
    info = dict(
        exceeded=exceeded, correction_accepted=projected, correction_vjps=corrections,
        decoder_forwards=int(ray_evals[0]) + 2 * corrections + 2,
        initial_change=float(original_change[0]), final_change=float(checked.max()),
        final_feature_changes=dict(zip(("atom_tv", "charge_expectation", "bond_presence"), checked.tolist())),
        norm_fraction=fraction, forward_fraction=progress,
    )
    return step, info

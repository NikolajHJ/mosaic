"""Resolve saved loss spikes along a latent chord and its relaxed-graph chord."""

import math
from pathlib import Path

import torch

from latentmol.chemistry import inspect_graph
from latentmol.design.latent_protenix import hard_from_graph
from latentmol.experiments import write_json
from latentmol.graph_policy import graph_from_decoder
from latentmol.representation import RelaxedGraph


FIELDS = ("atoms", "charges", "bonds")
FRACTIONS = tuple(index / 8 for index in range(9))


def _fields(graph):
    return tuple(getattr(graph, name) for name in FIELDS)


def _dot(left, right):
    return float(torch.dot(left.flatten().double(), right.flatten().double()))


def _cosine(left, right):
    norm_product = float(left.double().norm() * right.double().norm())
    if norm_product == 0.0:
        return None
    return max(-1.0, min(1.0, _dot(left, right) / norm_product))


def _score(scorer, graph, point=None):
    loss, aux = scorer(graph)
    inputs = _fields(graph) if point is None else (*_fields(graph), point)
    gradients = torch.autograd.grad(loss, inputs)
    if loss.ndim or not bool(torch.isfinite(loss)) or any(
        not bool(torch.isfinite(value).all()) for value in gradients
    ):
        raise ValueError("Spike replay produced a nonfinite score or derivative")
    return float(loss.detach()), aux, tuple(value.detach() for value in gradients)


def _soft_deltas(before, after, active, spec):
    """Distance in the three effective feature families transmitted to Protenix."""
    active_rows = active.nonzero(as_tuple=True)[0]
    pair = torch.triu_indices(len(active_rows), len(active_rows), 1, device=active.device)
    left, right = active_rows[pair[0]], active_rows[pair[1]]
    atom_change = 0.5 * (before.atoms[0, active] - after.atoms[0, active]).abs().sum(-1)
    charge_values = after.charges.new_tensor(spec.formal_charges)
    charge_change = ((after.charges - before.charges)[0, active] @ charge_values).abs()
    # This Protenix bridge discards bond order and aromaticity at equal presence.
    bond_change = (after.bonds[0, left, right, 0] - before.bonds[0, left, right, 0]).abs()
    return {
        name: {"mean": float(value.mean()) if value.numel() else 0.0,
               "max": float(value.max()) if value.numel() else 0.0}
        for name, value in (("atom_total_variation", atom_change), ("expected_charge", charge_change),
                            ("bond_presence", bond_change))
    }


def _observe(graph, previous, active, spec):
    hard = hard_from_graph(graph)
    raw = tuple(getattr(hard, name)[0].detach().cpu() for name in FIELDS)
    assessment = inspect_graph(*raw, spec)
    row = dict(valid=assessment.smiles is not None, smiles=assessment.smiles,
               failure_reason=assessment.failure_reason)
    if previous is not None:
        prior_hard = hard_from_graph(previous)
        changes = tuple((a[0] != b[0]) for a, b in zip(_fields(hard), _fields(prior_hard)))
        row["hard_changes_from_previous"] = dict(atoms=int(changes[0][active].sum()),
            charges=int(changes[1][active].sum()), bonds=int(changes[2].triu(1).sum()))
        row["soft_changes_from_previous"] = _soft_deltas(previous, graph, active, spec)
    return row


def _summarize(rows):
    deltas = [right["contact_loss"] - left["contact_loss"] for left, right in zip(rows, rows[1:])]
    values = [row["contact_loss"] for row in rows]
    return dict(endpoint_change=values[-1] - values[0], loss_range=max(values) - min(values),
        largest_adjacent_change=max(abs(delta) for delta in deltas),
        largest_uphill_change=max(0.0, *deltas), uphill_intervals=sum(delta > 1e-6 for delta in deltas),
        chord_departure=max(abs(value - (values[0] + (values[-1] - values[0]) * row["t"]))
                            for row, value in zip(rows, values)),
        first_order_residual_max=max(abs(delta - (right["path_derivative"] + left["path_derivative"])
                                             * (right["t"] - left["t"]) / 2)
                                     for left, right, delta in zip(rows, rows[1:], deltas)))


def _decode(model, point, active):
    return graph_from_decoder(model.decode(point), model.spec, temperature=1.0, fixed_active=active)


def _replay_case(model, scorer, active, case, reference):
    left, right = (torch.as_tensor(case[key], dtype=reference.dtype, device=reference.device).reshape(1, -1)
                   for key in ("left", "right"))
    if left.shape != (1, model.config.latent) or right.shape != left.shape:
        raise ValueError("Replay endpoints must have the checkpoint's latent width")
    if not bool(left.isfinite().all() and right.isfinite().all()):
        raise ValueError("Replay endpoints must be finite")
    step = right - left
    with torch.no_grad():
        low, high = _decode(model, left, active), _decode(model, right, active)
    prob_chord = tuple(end - start for start, end in zip(_fields(low), _fields(high)))

    latent_rows, relaxed_rows, endpoints = [], [], {}
    previous_graph = previous_gradient = initial_gradient = None
    for t in FRACTIONS:
        point = left.lerp(right, t).detach().requires_grad_(True)
        graph = _decode(model, point, active)
        loss, aux, gradients = _score(scorer, graph, point)
        latent_gradient = gradients[-1]
        if initial_gradient is None:
            initial_gradient = latent_gradient
        latent_rows.append(dict(t=t, contact_loss=loss, path_derivative=_dot(latent_gradient, step),
            latent_gradient_norm=float(latent_gradient.double().norm()),
            cosine_gradient_to_initial=_cosine(latent_gradient, initial_gradient),
            cosine_gradient_to_previous=None if previous_gradient is None else _cosine(latent_gradient, previous_gradient),
            direction_cosine=_cosine(latent_gradient, step),
            change_from_direct_graph_chord=_soft_deltas(
                RelaxedGraph(*(a.lerp(b, t) for a, b in zip(_fields(low), _fields(high)))), graph, active, model.spec),
            native_aux=aux, **_observe(graph, previous_graph, active, model.spec)))
        if t in (0.0, 1.0):
            endpoints[t] = (loss, aux, gradients[:-1])
        previous_graph = RelaxedGraph(*(value.detach() for value in _fields(graph)))
        previous_gradient = latent_gradient

    previous_graph = None
    for t in FRACTIONS:
        graph = RelaxedGraph(*(a.lerp(b, t).detach().requires_grad_(True)
                               for a, b in zip(_fields(low), _fields(high))))
        if t in endpoints:
            loss, aux, gradients = endpoints[t]
        else:
            loss, aux, gradients = _score(scorer, graph)
        relaxed_rows.append(dict(t=t, contact_loss=loss,
            path_derivative=sum(_dot(gradient, delta) for gradient, delta in zip(gradients, prob_chord)),
            native_aux=aux, **_observe(graph, previous_graph, active, model.spec)))
        previous_graph = RelaxedGraph(*(value.detach() for value in _fields(graph)))

    result = dict(name=case["name"], metadata={key: value for key, value in case.items() if key not in {"left", "right", "name"}},
        latent_displacement=float(step.double().norm()),
        endpoint_probability_change=_soft_deltas(low, high, active, model.spec),
        latent=latent_rows, relaxed=relaxed_rows, latent_summary=_summarize(latent_rows),
        relaxed_summary=_summarize(relaxed_rows),
        native_calls=2 * len(FRACTIONS) - len(endpoints))
    if "saved_contact" in case:
        original = case["saved_contact"]
        result["saved_endpoint_residual"] = [row["contact_loss"] - value for row, value in
                                              zip((latent_rows[0], latent_rows[-1]), original)]
    if "edge_intervention" in case:
        i, j = case["edge_intervention"]
        if i == j or not bool(active[i] and active[j]):
            raise ValueError("Edge intervention requires distinct occupied slots")
        scores = []
        for base, donor, t in ((low, high, 0.0), (high, low, 1.0)):
            bonds = base.bonds.clone()
            bonds[:, i, j], bonds[:, j, i] = donor.bonds[:, i, j], donor.bonds[:, j, i]
            edited = RelaxedGraph(*(value.detach().requires_grad_(True)
                                    for value in (base.atoms, base.charges, bonds)))
            contact, _, _ = _score(scorer, edited)
            scores.append(dict(base=t, contact_loss=contact, delta=contact - endpoints[t][0]))
        result["edge_intervention"] = scores
        result["native_calls"] += len(scores)
    return result


def run_replay(model, scorer, design, active, cases, output):
    """Replay the same endpoint pair with and without the VAE on the interior path."""
    if design.temperature_initial != 1.0 or design.temperature_final != 1.0:
        raise ValueError("This replay compares fixed T=1 endpoint graphs")
    reference = next(model.parameters())
    active = active.detach().to(device=reference.device)
    if (active.shape != (model.spec.max_nodes,) or active.dtype != torch.bool
            or int(active.sum()) != design.occupied_atoms):
        raise ValueError("Expected the saved fixed active-slot mask")
    if len({case["name"] for case in cases}) != len(cases):
        raise ValueError("Spike case names must be unique")
    report = dict(temperature=1.0, active_slots=active.nonzero(as_tuple=True)[0].tolist(),
        native_calls=0, cases=[],
        interpretation="Both chords use relaxed graphs with fixed atom slots and fixed Protenix context. "
            "Direct probability interpolation bypasses the VAE between the same endpoint graphs. "
            "Endpoint losses are identical by construction. The interior loss, direction, and jumps are the comparison.")
    with torch.enable_grad():
        for case in cases:
            result = _replay_case(model, scorer, active, case, reference)
            report["native_calls"] += result["native_calls"]
            report["cases"].append(result)
    if not all(math.isfinite(row["latent_displacement"]) for row in report["cases"]):
        raise ValueError("Nonfinite replay displacement")
    write_json(Path(output), report)
    return report

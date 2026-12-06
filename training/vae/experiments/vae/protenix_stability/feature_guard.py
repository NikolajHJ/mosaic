"""Limit movement in the soft features transmitted to the fixed-slot Protenix scorer."""

import math

import torch

from latentmol.graph_policy import graph_from_decoder
from .replay import _soft_deltas


# Per occupied atom or undirected pair. Expected charge is in elementary charges.
FEATURE_LIMITS = {"atom_total_variation": .05, "bond_presence": .05, "expected_charge": .10}
MAX_BACKTRACKS = 12
MIN_LATENT_STEP = 1e-6


@torch.no_grad()
def restrict_feature_change(model, center, delta, active, temperature):
    """Try the full displacement, then halves, using only the frozen decoder.

    Each proposal starts from the current center. Bounds apply to the largest
    change in each effective scorer input. The guard measures the two endpoints
    of a proposed step and makes no assumption about monotonicity on the chord.
    The caller scores only the accepted endpoint. An unresolved proposal returns
    None so the caller can retain the current point and report a stall.
    """
    point = center["point"]
    norm = float(delta.norm())
    if not math.isfinite(norm):
        raise FloatingPointError("Nonfinite latent proposal for feature guard")
    info = dict(decoder_evaluations=0, scale=None, last_tried_scale=None,
                initial_changes=None, last_changes=None, status="floor")
    for backtracks in range(MAX_BACKTRACKS + 1):
        scale = .5 ** backtracks
        candidate = point + scale * delta
        if scale * norm < MIN_LATENT_STEP or torch.equal(candidate, point):
            break
        graph = graph_from_decoder(model.decode(candidate), model.spec, temperature=temperature,
                                   fixed_active=active)
        info["decoder_evaluations"] += 1
        info["last_tried_scale"] = scale
        changes = {key: values["max"] for key, values in
                   _soft_deltas(center["graph"], graph, active, model.spec).items()}
        if not all(math.isfinite(value) for value in changes.values()):
            raise FloatingPointError("Nonfinite soft feature change in decoder-only proposal")
        if backtracks == 0:
            info["initial_changes"] = changes
        info["last_changes"] = changes
        if all(changes[key] <= limit for key, limit in FEATURE_LIMITS.items()):
            info.update(scale=scale, status="accepted")
            return scale * delta, info
    return None, info

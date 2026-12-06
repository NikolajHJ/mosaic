"""An attention budget for reducing redundant bonds in a single decoder."""

import torch

from latentmol.models.competing_bond_head import CompetingBondHead
from latentmol.models.path_bond_head import resistance
from latentmol.representation import DecoderOutput


def backup_strength(raw):
    """Continuous alternate-path evidence on a conservative graph.

    Each conductance is at most one. It vanishes whenever absence wins.
    For an edge of conductance w and effective resistance R, w*(1-wR)
    vanishes at a bridge without grounding. With grounding it is bounded
    there by the total grounding conductance. Subtract that bound.
    """
    b = raw.symmetric_bond_logits
    a = raw.atoms
    n = b.size(1)
    live = (10 * (a[..., 1:].amax(-1) - a[..., 0])).clamp(0, 1)
    strength = (10 * (b[..., 1:].amax(-1) - b[..., 0])).clamp(0, 1)
    w = (
        strength
        * live[:, None, :]
        * live[:, :, None]
        * (1 - torch.eye(n, device=b.device))
    )
    ground = 1e-6
    return (w * (1 - w * resistance(w, ground)) - 2 * n * ground).clamp_min(0)


class SelectiveTopology(CompetingBondHead):
    """Use the fitted edge scorer but budget NO_BOND increments jointly.

    No discrete selection or molecule inspection. Require more than half
    of the shared attention mass to overtake a winning label. As mass
    sums to at most one, at most one winner can change per pass
    (apart from numerical ties). A second pass recomputes the context.
    """

    def forward(self, raw, temperature=0.35):
        b, _, i, j, logp = self.attention(raw, temperature)
        mass = logp[:, :-1].exp().reshape(len(b), len(i), b.size(-1))[..., 0]
        alt = backup_strength(raw)[:, i, j]
        gap = b[:, i, j].amax(-1) - b[:, i, j, 0]
        delta = torch.zeros_like(b)
        delta[:, i, j, 0] = 2 * gap * mass * (alt / (alt + 0.001))
        return DecoderOutput(raw.atoms, raw.charges, b + delta + delta.transpose(1, 2))

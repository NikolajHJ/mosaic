"""Learn how strongly to recycle one frozen bond correction from soft graph features."""

import torch
from torch import nn

from latentmol.representation import DecoderOutput

from .path_bond_head import resistance


class BondRiskGate(nn.Module):
    """A shared molecule-level update gate. Never uses hard labels at inference.

    Weighted degrees, effective resistances and pooled atom features indicate
    coordination errors. Train a logit for an invalid graph. The training
    prevalence is deliberately elevated. Interpret the score as an update
    gate, not a calibrated probability of chemical validity.
    """

    def __init__(self, spec):
        super().__init__()
        self.aromatic = spec.bond_names.index("AROMATIC")
        features = (
            len(spec.atomic_numbers)
            + len(spec.formal_charges)
            + 2 * (len(spec.bond_names) - 1)
            + 6
        )
        self.node = nn.Sequential(
            nn.Linear(features, 64), nn.SiLU(), nn.Linear(64, 32), nn.SiLU()
        )
        self.out = nn.Sequential(nn.Linear(65, 48), nn.SiLU(), nn.Linear(48, 1))

    def features(self, raw):
        a = (24 * raw.atoms).softmax(-1)
        c = (24 * raw.charges).softmax(-1)
        occ = 1 - a[..., 0]
        m = (
            occ.unsqueeze(1)
            * occ.unsqueeze(-1)
            * (1 - torch.eye(occ.shape[1], device=occ.device))
        )
        b = raw.symmetric_bond_logits
        weights = (32 * b).softmax(-1) * m.unsqueeze(-1)
        evidence = b.softmax(-1) * m.unsqueeze(-1)
        adj = weights[..., 1:].sum(-1)
        ar = weights[..., self.aromatic]
        r = resistance(adj, 0.001)
        ra = resistance(ar, 0.001)
        # A large r to another occupied atom indicates a weakly connected pair.
        # ra*ar indicates whether alternate aromatic paths exist for this edge.
        features = torch.stack(
            (
                (r * m).amax(-1).log1p(),
                (r * adj).amax(-1),
                (ra * ar).amax(-1),
                (r * ar).amax(-1),
                (adj * (1 - adj)).sum(-1),
                (ar * (1 - ar)).sum(-1),
            ),
            -1,
        )
        x = torch.cat(
            (a, c, weights[..., 1:].sum(2), evidence[..., 1:].sum(2), features), -1
        )
        return x

    def forward(self, x):
        occ = 1 - x[..., 0:1]
        h = self.node(x) * occ
        size = occ.sum(1).clamp_min(1e-6)
        return self.out(
            torch.cat((h.amax(1), h.sum(1) / size, size / 50), -1)
        ).flatten()

    def step(self, raw, proposal, offset=0.0):
        strength = (self(self.features(raw)) + offset).sigmoid()
        value = torch.lerp(
            raw.symmetric_bond_logits,
            proposal.symmetric_bond_logits,
            strength[:, None, None, None],
        )
        return DecoderOutput(raw.atoms, raw.charges, value)

"""Soft pair attention for missing connections, with learned endpoint capacity."""

import torch
from torch import nn
from torch.nn import functional as F

from latentmol.representation import DecoderOutput

from .path_bond_head import resistance


class BridgeAttention(nn.Module):
    """Update SINGLE logits without selecting components or hardening bonds.

    Pair scores compete with a no-update option. Optional training-only
    supervision estimates whether each endpoint can replace a hydrogen.
    The inference map uses only differentiable tensor operations.
    """

    def __init__(self, spec):
        super().__init__()
        self.single = spec.bond_names.index("SINGLE")
        self.none = spec.bond_names.index("NONE")
        if self.none != 0:
            raise ValueError("Expected NONE first")
        dim = (
            len(spec.atomic_numbers)
            + len(spec.formal_charges)
            + len(spec.bond_names)
            - 1
        )
        self.capacity = nn.Sequential(
            nn.Linear(dim, 48),
            nn.SiLU(),
            nn.Linear(48, 48),
            nn.SiLU(),
            nn.Linear(48, 1),
        )
        self.edge = nn.Sequential(
            nn.Linear(4, 32), nn.SiLU(), nn.Linear(32, 32), nn.SiLU(), nn.Linear(32, 1)
        )
        self.capacity_scale = nn.Parameter(torch.zeros(()))

    def attention(self, raw, temp=1.0):
        b = raw.symmetric_bond_logits
        a = (32 * raw.atoms).softmax(-1)
        c = (32 * raw.charges).softmax(-1)
        occ = 1 - a[..., 0]
        m = (
            occ[:, :, None]
            * occ[:, None, :]
            * (1 - torch.eye(b.size(1), device=b.device))
        )
        x = (64 * b).softmax(-1) * m[..., None]
        capacities = self.capacity(torch.cat((a, c, x[..., 1:].sum(2)), -1)).squeeze(-1)
        r = resistance(x[..., 1:].sum(-1), 1e-4)
        w = (b * 2).softmax(-1)[..., 1:].sum(-1) * m
        tree = w * resistance(w, 1e-7)
        gap = b.amax(-1) - b[..., self.single]
        features = torch.stack(
            (r.log1p(), tree, gap / 4, b.softmax(-1)[..., self.single]), -1
        )
        logcap = F.logsigmoid(capacities)
        score = (
            self.edge(features).squeeze(-1)
            - 6
            + (logcap[:, :, None] + logcap[:, None, :])
            * F.softplus(self.capacity_scale)
        )
        score += x[..., self.none].clamp_min(1e-15).log()
        i, j = torch.triu_indices(b.size(1), b.size(2), offset=1, device=b.device)
        logits = torch.cat((score[:, i, j], torch.zeros_like(score[:, :1, 0])), dim=-1)
        return i, j, (logits / temp).log_softmax(-1), capacities, gap, m

    def objective(self, raw, target, h_labels, strength):
        i, j, logp, capacity, _, _ = self.attention(raw)
        good = h_labels >= 0
        aux = F.binary_cross_entropy_with_logits(
            capacity, h_labels.clamp_min(0).float(), reduction="none"
        )
        aux = (aux * good).sum() / good.sum().clamp_min(1)
        added = target[:, i, j]
        count = added.sum(-1)
        hits = (logp[:, :-1] * added).sum(-1) / count.clamp_min(1)
        return -torch.where(count > 0, hits, logp[:, -1]).mean() + strength * aux

    def forward(self, raw):
        i, j, logp, _, gap, m = self.attention(raw, 0.45)
        mass = torch.zeros_like(gap)
        mass[:, i, j] = logp[:, :-1].exp()
        mass = mass + mass.transpose(1, 2)
        shift = -torch.expm1(-4 * mass) * (1 + gap).clamp_max(12) * m
        bonds = raw.symmetric_bond_logits.clone()
        bonds[..., self.single] += shift
        return DecoderOutput(raw.atoms, raw.charges, bonds)

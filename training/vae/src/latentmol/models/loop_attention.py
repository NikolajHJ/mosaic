"""Continuous bond-to-atom attention using the covariance of conserved edge flows."""

import torch
from torch import nn

from latentmol.representation import DecoderOutput


def loop_kernel(w, i, j, ground=1e-5):
    """Squared edge coupling, summed over each atom's incident edges.

    With oriented incidence D, diagonal weights W and L=D W D^T, form
    C=W-W D^T (L+gI)^-1 D W. At g=0 (pseudoinverse), C is the covariance
    of independent zero-mean Gaussian edge flows conditioned on conservation.
    Squaring removes orientation dependence. In an isolated cycle every edge
    attends to the same atoms. Bridges carry zero flow in the ungrounded limit.

    Expand the square before summing so that memory is O(N^3), not O(N^4).
    Double precision limits cancellation near disconnections.
    """
    w = w.double()
    eye = torch.eye(w.shape[-1], device=w.device, dtype=w.dtype)
    inv = torch.linalg.inv(torch.diag_embed(w.sum(-1) + ground) - w)
    voltage = inv[:, i] - inv[:, j]
    we = w[:, i, j, None]
    # Premultiply by we to avoid large squared voltages across disconnected pairs.
    u = we * voltage
    squares = w.square()
    s = (
        u.square() * squares.sum(-1)[:, None]
        + u.square() @ squares
        - 2 * u * (u @ squares)
    )
    resistance_scaled = (u * (eye[i] - eye[j])).sum(-1, keepdim=True)
    return (
        s + we.square() * (1 - 2 * resistance_scaled) * (eye[i] + eye[j])
    ).clamp_min(0)


class Preference(nn.Module):
    """Hold a calibrated offset fixed during decoding."""

    def __init__(self, layer, offset):
        super().__init__()
        self.layer, self.offset = layer, offset

    def forward(self, x):
        return self.layer(x, self.offset)


class ParallelPreferences(nn.Module):
    """Apply residuals learned from the same input without changing that input."""

    def __init__(self, loop, amide):
        super().__init__()
        self.loop, self.amide = loop, amide

    def forward(self, x):
        delta = self.amide(x).bonds - x.symmetric_bond_logits
        return DecoderOutput(x.atoms, x.charges, self.loop(x).bonds + delta)


class BondPreference(nn.Module):
    """Lift one bond category continuously in proportion to its current logit gap."""

    def from_features(self, x, data, mass, offset=0.0):
        b = x.symmetric_bond_logits
        i, j = self.edges
        scale = (
            2
            * (self.net(data).squeeze(-1) - offset).sigmoid()
            * (mass / (mass + 0.001))
        )
        gap = b[:, i, j].amax(-1) - b[:, i, j, self.category]
        delta = torch.zeros_like(b)
        delta[:, i, j, self.category] = scale * gap
        return DecoderOutput(x.atoms, x.charges, b + delta + delta.transpose(1, 2))

    def forward(self, x, offset=0.0):
        return self.from_features(x, *self.features(x), offset=offset)


class LoopAttention(BondPreference):
    """Infer correlated aromatic preferences. Never enumerate actual rings at inference."""

    def __init__(self, spec):
        super().__init__()
        self.category = self.ar = spec.bond_names.index("AROMATIC")
        self.register_buffer(
            "edges",
            torch.triu_indices(spec.max_nodes, spec.max_nodes, 1),
            persistent=False,
        )
        na, nc, nb = (
            len(spec.atomic_numbers),
            len(spec.formal_charges),
            len(spec.bond_names) - 1,
        )
        # Expected composition, bond use, joint environment, valence-free degree basis.
        features = na + nc + nb + na * (nb + 6) + 4 + 6
        self.net = nn.Sequential(
            nn.Linear(features, 96),
            nn.SiLU(),
            nn.Linear(96, 64),
            nn.SiLU(),
            nn.Linear(64, 1),
        )
        nn.init.constant_(self.net[-1].bias, -5.0)

    def features(self, x):
        i, j = self.edges
        a = (12 * x.atoms.float()).softmax(-1)
        q = (12 * x.charges.float()).softmax(-1)
        logits = x.symmetric_bond_logits.float()
        p = (24 * logits).softmax(-1)
        live = 1 - a[..., 0]
        mask = (
            live[:, :, None]
            * live[:, None, :]
            * (1 - torch.eye(a.size(1), device=a.device))
        )
        w = (1 - p[..., 0]) * mask
        flow = loop_kernel(w, i, j).float()
        total = flow.sum(-1, keepdim=True)
        weights = flow / total.clamp_min(1e-5)
        edge_count = (p[..., 1:] * mask[..., None]).sum(2)
        degree = w.sum(-1, keepdim=True)
        basis = (-4 * (degree - torch.arange(1, 7, device=w.device)).square()).exp()
        joint = (
            a[..., None] * torch.cat((edge_count, basis), dim=-1)[:, :, None, :]
        ).flatten(-2)
        atom = torch.cat((a, q, edge_count, joint), dim=-1)
        local = weights @ atom
        # These size and concentration statistics are shared by all edges
        # in a simple loop. No hard length or element condition is applied.
        peak = weights.amax(-1, keepdim=True)
        concentration = weights.square().sum(-1, keepdim=True)
        stats = torch.cat((total, peak, concentration, peak - concentration), -1)
        confidence = torch.stack(
            (
                live.sum(-1) / 50,
                (x.atoms.softmax(-1).amax(-1) * live).sum(-1)
                / live.sum(-1).clamp_min(1),
                ((1 - logits.softmax(-1).amax(-1)) * w).sum((1, 2))
                / w.sum((1, 2)).clamp_min(1),
                (p[..., self.ar] * mask).sum((1, 2)) / 10,
                flow.sum((1, 2)) / 10,
                (logits.amax(-1) * w).sum((1, 2)) / (10 * w.sum((1, 2)).clamp_min(1)),
            ),
            -1,
        )
        data = torch.cat(
            (5 * local, 10 * stats, confidence[:, None, :].expand(-1, len(i), -1)), -1
        )
        return data, total.squeeze(-1)


class LocalOrderAttention(BondPreference):
    """Predict double bond preferences from unordered local atomic environments."""

    def __init__(self, spec):
        super().__init__()
        self.category = spec.bond_names.index("DOUBLE")
        self.register_buffer(
            "edges",
            torch.triu_indices(spec.max_nodes, spec.max_nodes, 1),
            persistent=False,
        )
        na, nc, nb = (
            len(spec.atomic_numbers),
            len(spec.formal_charges),
            len(spec.bond_names),
        )
        self.net = nn.Sequential(
            nn.Linear(2 * (2 * na + nc + nb - 1) + nb + 5, 64),
            nn.SiLU(),
            nn.Linear(64, 32),
            nn.SiLU(),
            nn.Linear(32, 1),
        )
        nn.init.constant_(self.net[-1].bias, -5.0)

    def features(self, x):
        i, j = self.edges
        a = (12 * x.atoms.float()).softmax(-1)
        q = (12 * x.charges.float()).softmax(-1)
        b = x.symmetric_bond_logits.float()
        live = 1 - a[..., 0]
        mask = (
            live[:, :, None]
            * live[:, None, :]
            * (1 - torch.eye(a.size(1), device=a.device))
        )
        p = (16 * b).softmax(-1)
        w = p[..., 1:] * mask[..., None]
        adj = w.sum(-1)
        atom = torch.cat((a, q, w.sum(2), adj @ a), -1)
        stats = torch.stack(
            (
                live.sum(1) / 50,
                ((1 - b.softmax(-1).amax(-1)) * adj).sum((1, 2))
                / adj.sum((1, 2)).clamp_min(1),
                (b.amax(-1) * adj).sum((1, 2)) / (10 * adj.sum((1, 2)).clamp_min(1)),
                (p[..., self.category] * mask).sum((1, 2)) / 4,
                (a * x.atoms).sum((1, 2)) / (10 * a.size(1)),
            ),
            -1,
        )
        left, right = atom[:, i], atom[:, j]
        return torch.cat(
            (
                left + right,
                (left - right).abs(),
                p[:, i, j],
                stats[:, None].expand(-1, len(i), -1),
            ),
            -1,
        ), adj[:, i, j]

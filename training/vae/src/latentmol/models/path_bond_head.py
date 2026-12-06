"""Bond residuals with a differentiable measure of competition between paths."""

import torch
from torch import nn

from latentmol.representation import DecoderOutput


def resistance(weights, ground):
    """Pair resistance on a weighted graph with a small edge to ground at each node.

    Use doubles for nearly separated components. Weight times resistance
    is an edge inclusion probability over trees of the augmented graph.
    It is only a feature. No edge is selected or added by this calculation.
    """
    w = weights.double()
    lap = torch.diag_embed(w.sum(-1) + ground) - w
    inverse = torch.linalg.inv(lap)
    d = inverse.diagonal(dim1=1, dim2=2)
    r = d.unsqueeze(-2) + d.unsqueeze(-1) - inverse - inverse.transpose(1, 2)
    return r.clamp_min(0).to(weights.dtype)


class PathBondHead(nn.Module):
    """One shared correction uses competing paths, ring context and endpoint messages.

    No explicit valence table, ring-size rule, graph search or inference checker.
    All logits are differentiable up to the optional downstream hardening step.
    """

    def __init__(self, spec, width=48):
        super().__init__()
        labels = len(spec.bond_names)
        self.aromatic = spec.bond_names.index("AROMATIC")
        self.atom = nn.Sequential(
            nn.Linear(
                len(spec.atomic_numbers) + len(spec.formal_charges) + 2 * (labels - 1),
                width,
            ),
            nn.SiLU(),
            nn.Linear(width, width),
        )
        self.pair = nn.Sequential(
            nn.Linear(3 * labels + 8, width), nn.SiLU(), nn.Linear(width, width)
        )
        self.message = nn.Sequential(
            nn.Linear(width * 4, width), nn.SiLU(), nn.Linear(width, width)
        )
        self.pred = nn.Sequential(
            nn.Linear(3 * width, 96),
            nn.SiLU(),
            nn.Linear(96, width),
            nn.SiLU(),
            nn.Linear(width, labels),
        )
        nn.init.zeros_(self.pred[-1].weight)
        nn.init.zeros_(self.pred[-1].bias)

    def proposal(self, raw):
        b = raw.symmetric_bond_logits.float()
        a = (8 * raw.atoms.float()).softmax(-1)
        c = (8 * raw.charges.float()).softmax(-1)
        occ = 1 - a[..., 0]
        m = (
            occ[:, :, None]
            * occ[:, None, :]
            * (1 - torch.eye(b.shape[1], device=b.device))
        )
        soft = b.softmax(-1)
        hard = (10 * b).softmax(-1)
        adj = m * hard[..., 1:].sum(-1)
        ar = m * hard[..., self.aromatic]
        r = resistance(adj, 0.005)
        plausible = (2 * b).softmax(-1)[..., 1:].sum(-1) * m
        tree = (resistance(plausible, 1e-7) * plausible).clamp(0, 1)
        # Edge inclusion in the aromatic-only graph distinguishes dependent
        # edges from an aromatic label with alternate support.
        ra = resistance(ar, 0.005)
        paths = torch.stack(
            (
                r.log1p(),
                adj * r,
                (r / (1 - adj * r).clamp_min(0.001)).log1p(),
                tree,
                ra.log1p(),
                ar * ra,
                (adj @ adj).log1p(),
                (ar @ ar).log1p(),
            ),
            -1,
        )
        gap = (b - b.amax(-1, keepdim=True)).clamp_min(-16) / 4
        pair = self.pair(torch.cat((soft, hard, gap, paths), -1))
        sums = [(x[..., 1:] * m.unsqueeze(-1)).sum(2) for x in (soft, hard)]
        h = self.atom(torch.cat((a, c, *sums), -1))
        h = h + self.message(
            torch.cat((h, adj @ h, ar @ h, (tree.unsqueeze(-1) * pair).sum(2)), -1)
        )
        x, y = h.unsqueeze(2), h.unsqueeze(1)
        delta = self.pred(torch.cat((x + y, (x - y).abs(), pair), -1))
        return b, m, delta

    def forward(self, raw):
        b, m, delta = self.proposal(raw)
        logits = b + 6 * m.unsqueeze(-1) * (delta / 6).tanh()
        return DecoderOutput(
            raw.atoms, raw.charges, (logits + logits.transpose(1, 2)) * 0.5
        )

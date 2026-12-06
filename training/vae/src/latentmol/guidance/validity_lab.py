"""Optional training strategies for a frozen VAE. Checkers never run in forward."""

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils import parameters_to_vector

from latentmol.models.bond_attention_correction import BondCorrection


class SharedBondCorrection(BondCorrection):
    """Shared vectors read atoms and unordered pairs, interact, and write to pairs."""

    def __init__(self, spec, registers=6):
        super().__init__(spec)
        self.slots = nn.Parameter(torch.randn(registers, 64) * 0.1)
        self.edge = nn.Linear(160, 64)
        self.read = nn.MultiheadAttention(64, 4, batch_first=True)
        self.exchange = nn.MultiheadAttention(64, 4, batch_first=True)
        self.write = nn.MultiheadAttention(64, 4, batch_first=True)
        self.norm = nn.LayerNorm(64)
        self.project = nn.Linear(64, len(spec.bond_names))
        nn.init.zeros_(self.project.weight)
        nn.init.zeros_(self.project.bias)

    def pair_delta(self, node, pair, occ, mask):
        delta = super().pair_delta(node, pair, occ, mask)
        i, j = torch.triu_indices(node.size(1), node.size(1), 1, device=node.device)
        x, y = node[:, i], node[:, j]
        edges = self.edge(torch.cat((x + y, (x - y).abs(), pair[:, i, j]), -1))
        context = torch.cat((node, edges), 1)
        bias = torch.cat((occ, mask[:, i, j]), 1).clamp_min(1e-9).log()
        slots = self.slots.expand(len(node), -1, -1)
        slots = self.norm(
            slots + self.read(slots, context, context, key_padding_mask=bias, need_weights=False)[0]
        )
        slots = slots + self.exchange(slots, slots, slots, need_weights=False)[0]
        shared = self.project(self.write(edges, slots, slots, need_weights=False)[0])
        extra = torch.zeros_like(delta)
        extra[:, i, j] = shared
        extra[:, j, i] = shared
        return delta + extra


def margins(logits, targets):
    """Winning margin for each candidate label. targets has shape B x K x N x N."""
    best = logits.topk(2, dim=-1)
    requested = logits.gather(-1, targets.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
    other = torch.where(
        targets == best.indices[:, None, ..., 0], best.values[:, None, ..., 1], best.values[:, None, ..., 0]
    )
    return requested - other


def whole_target_loss(raw, prediction, targets):
    """Select a single *complete* assignment per graph, including unedited edges.

    Duplicate the first candidate to pad short lists. A hard minimum with first
    tie winner routes gradients through one assignment, never averaged labels.
    """
    base = raw.symmetric_bond_logits
    live = raw.atoms.argmax(-1) != 0
    pairs = (live[:, :, None] & live[:, None, :]).triu(1)[:, None]
    edit = pairs & (targets != base.argmax(-1)[:, None])
    gap = margins(prediction.symmetric_bond_logits, targets)
    best = base.topk(2, dim=-1).values
    keep = (0.5 * (best[..., 0] - best[..., 1])).clamp_max(0.25)[:, None]
    cost = (F.relu(0.5 - gap) * edit).flatten(2).amax(-1)
    cost = cost + (F.relu(keep - gap) * (pairs & ~edit)).sum((-2, -1))
    return cost.min(1).values.mean()


def anchor_gradients(raw, prediction, aromatic, params):
    """Protect the most vulnerable margins in two rotating valid cohorts."""
    base = raw.symmetric_bond_logits
    live = raw.atoms.argmax(-1) != 0
    pairs = (live[:, :, None] & live[:, None, :]).triu(1)
    gap = margins(prediction.symmetric_bond_logits, base.argmax(-1)[:, None])[:, 0]
    # Focus on links or non-links whose original label is near being lost.
    weak = pairs & (gap.detach() < 0.5)
    gradients = []
    for cohort in (aromatic, ~aromatic):
        selected = weak & cohort[:, None, None]
        if selected.any():
            loss = F.softplus(-gap[selected] * 4).mean() / 4
            g = torch.autograd.grad(loss, params, retain_graph=True)
            gradients.append(parameters_to_vector(g).detach())
    return gradients


@torch.no_grad()
def safe_delta(delta, gradients):
    """Project the proposed AdamW displacement onto up to two half-spaces.

    Test the original vector, each single active plane, their intersection
    and zero. Choose the closest feasible candidate. Moments are retained.
    """
    if not gradients:
        return delta
    g = torch.stack(gradients).double()
    if len(g) > 2 or not torch.isfinite(g).all() or not torch.isfinite(delta).all():
        raise ValueError("Invalid update constraints")
    d = delta.double()
    g = F.normalize(g, dim=1)
    conflict = g @ d
    if (conflict <= 0).all():
        return delta
    single = d - conflict[:, None] * g
    both = d - g.T @ (torch.linalg.pinv(g @ g.T) @ conflict)
    choices = torch.cat((single, both[None], torch.zeros_like(d)[None]))
    feasible = (choices @ g.T <= 1e-10).all(1)
    cost = (choices - d).square().sum(1).masked_fill(~feasible, torch.inf)
    return choices[cost.argmin()].to(delta.dtype)

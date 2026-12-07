"""Learn to propose and score connected bond-edit groups on a decoded graph."""

import torch
from torch import nn
from torch.nn import functional as F


def graph_context(raw, spec):
    """Keep live probabilities alongside the current graph's incident labels."""
    hard = raw.harden(spec)
    bonds = raw.symmetric_bond_logits
    labels = F.one_hot(hard.bonds, len(spec.bond_names))[..., 1:]
    incident = labels.sum(2)
    state = torch.cat(
        (raw.atoms.softmax(-1), raw.charges.softmax(-1), incident.float().log1p()), -1
    )
    return hard, bonds, incident, state


def ordered_edges(paths):
    """Convert fixed-width vertex sequences to padded perimeter edge lists."""
    keep = paths.ge(0)
    left = paths.clamp_min(0)
    size = keep.sum(-1)
    end = (
        torch.arange(paths.shape[-1], device=paths.device)[None, :] == size[:, None] - 1
    )
    right = torch.where(end, left[:, :1], left.roll(-1, dims=1))
    previous = torch.where(
        torch.arange(paths.shape[-1], device=paths.device)[None, :] == 0,
        left.gather(1, (size - 1)[:, None]),
        left.roll(1, dims=1),
    )
    return left, right, previous, keep, size


def group_features(context, ids, paths, spec, *, enriched=False):
    """Generic before/after edge context, with no atom or ring-size eligibility rules."""
    hard, logits, incident, state = context
    left, right, previous, keep, size = ordered_edges(paths)
    row = ids[:, None]
    current = hard.bonds[row, left, right]
    incoming = hard.bonds[row, left, previous]
    count = len(spec.bond_names)
    outside = (
        incident[row, left]
        - F.one_hot(current, count)[..., 1:]
        - F.one_hot(incoming, count)[..., 1:]
    ).clamp_min(0)
    arc = logits[row, left, right]
    shifted = (arc - arc.amax(dim=-1, keepdim=True)).clamp_min(-24) / 4
    columns = [state[row, left], outside.float().log1p(), shifted, arc.softmax(-1)]
    if enriched:
        elements = state[..., : len(spec.atomic_numbers)]
        adjacency = 1 - logits.softmax(-1)[..., 0]
        first = adjacency @ elements
        second = adjacency @ first
        for node, neighborhood in ((elements, first), (first, second)):
            along = (
                adjacency[row, left, previous, None] * node[row, previous]
                + adjacency[row, left, right, None] * node[row, right]
            )
            columns.append((neighborhood[row, left] - along).clamp_min(0).log1p())
    values = torch.cat(columns, -1)
    # Encode the local edit environment. The observed outcomes determine which
    # fingerprints are reliable. The signature itself carries no veto rules.
    code = hard.atoms[row, left] * len(spec.formal_charges) + hard.charges[row, left]
    for channel in outside.unbind(-1):
        code = code * 64 + channel
    code = (code + 1).masked_fill(~keep, 0)
    mult = 1_003 + 103 * torch.arange(paths.shape[-1], device=paths.device).pow(3)
    signature = (
        (code.sort(dim=-1).values * mult).sum(-1) * 127
        + size * 9
        + ((current == 0) & keep).sum(-1)
    )
    return values, keep, signature, (ids, left, right, keep)


class GroupScorer(nn.Module):
    """Score each member and pool its weakest link together with global context."""

    def __init__(self, spec, width=64, rounds=0, enriched=False):
        super().__init__()
        labels = len(spec.bond_names)
        node_width = len(spec.atomic_numbers) + len(spec.formal_charges) + labels - 1
        group_width = node_width + 3 * labels - 1
        if enriched:
            group_width += 2 * len(spec.atomic_numbers)
        self.enriched = enriched
        self.member = nn.Sequential(
            nn.Linear(group_width, width),
            nn.SiLU(),
            nn.Linear(width, width),
            nn.LayerNorm(width),
            nn.SiLU(),
        )
        self.group = nn.Sequential(
            nn.Linear(3 * width + 1, width),
            nn.SiLU(),
            nn.Linear(width, 2),
        )
        self.start = nn.Sequential(
            nn.Linear(node_width, width), nn.SiLU(), nn.Linear(width, 1)
        )
        self.mixers = nn.ModuleList(
            nn.Sequential(
                nn.LayerNorm(2 * width), nn.Linear(2 * width, width), nn.SiLU()
            )
            for _ in range(rounds)
        )

    def forward(self, values, keep):
        h = self.member(values)
        size = keep.sum(-1, keepdim=True)
        if self.mixers:
            i = torch.arange(h.shape[1], device=h.device)[None]
            left = (i - 1).remainder(size)
            right = (i + 1).remainder(size)
            for block in self.mixers:
                a = h.gather(1, left[..., None].expand_as(h))
                b = h.gather(1, right[..., None].expand_as(h))
                h = h + block(torch.cat((h, (a + b) / 2), -1))
        mask = keep[..., None]
        pooled = torch.cat(
            (
                h.masked_fill(~mask, 0).sum(1) / size,
                h.masked_fill(~mask, -torch.inf).amax(1),
                h.masked_fill(~mask, torch.inf).amin(1),
                size / values.shape[1],
            ),
            -1,
        )
        return self.group(pooled)

    def node_scores(self, context):
        return self.start(context[-1]).squeeze(-1)


def learned_walks(hard, utility, width, max_size):
    """Find connected simple paths using only the learned node ranks and graph topology."""
    batch, n = hard.atoms.shape
    width = min(width, n**2)
    starts = min(width, n)
    score, end = utility.masked_fill(hard.atoms.eq(0), -torch.inf).topk(starts, dim=-1)
    paths = end[..., None]
    graph_rows = torch.arange(batch, device=utility.device)[:, None]
    neighbors = hard.bonds.ne(0)
    all_paths, owners = [], []
    for n_vertices in range(2, max_size + 1):
        adjacent = neighbors[graph_rows, paths[..., -1]]
        allowed = adjacent.scatter(2, paths, False)
        gains = F.logsigmoid(utility)
        possible = (score[..., None] + gains[:, None]).masked_fill(~allowed, -torch.inf)
        score, picked = possible.flatten(1).topk(
            min(width, possible[0].numel()), dim=-1
        )
        prev, nxt = torch.div(picked, n, rounding_mode="floor"), picked % n
        paths = torch.cat(
            (
                paths.gather(1, prev[..., None].expand(-1, -1, paths.shape[-1])),
                nxt[..., None],
            ),
            -1,
        )
        if n_vertices >= 3:
            valid = score.isfinite()
            all_paths.append(F.pad(paths[valid], (0, max_size - n_vertices), value=-1))
            owners.append(graph_rows.expand_as(score)[valid])
    return torch.cat(owners), torch.cat(all_paths)


def empirical_support(signatures, safe):
    """Retain the training support and adverse outcomes per group signature."""
    keys, inverse, total = torch.unique(
        signatures, return_inverse=True, return_counts=True, sorted=True
    )
    failures = torch.zeros_like(keys).scatter_add(0, inverse, (~safe.bool()).long())
    return keys, total, failures


def supported(signature, support, min_examples):
    """Use training evidence to screen unfamiliar or previously failing patterns."""
    keys, total, failures = support
    i = torch.searchsorted(keys, signature).clamp_max(len(keys) - 1)
    return keys[i].eq(signature) & total[i].ge(min_examples) & failures[i].eq(0)

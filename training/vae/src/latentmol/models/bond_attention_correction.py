"""Differentiable final bond head. No graph edits or checker at inference."""
import torch
from torch import nn
from torch.nn import functional as F

from latentmol.representation import DecoderOutput


class BondCorrection(nn.Module):
    """Four attention heads exchange messages conditioned on proposed edges.

    A sharp and a soft view distinguish near-ties from confident decisions.
    Regularized graph resistance summarizes alternative connectivity, including
    paths longer than a single attention hop. All inputs are slot-equivariant.
    """

    def __init__(self, spec):
        super().__init__()
        labels = len(spec.bond_names)
        nodes = len(spec.atomic_numbers) + len(spec.formal_charges) + 2*(labels-1)
        self.node = nn.Linear(nodes, 64)
        self.pair = nn.Sequential(nn.Linear(3*labels + 3, 32), nn.SiLU())
        self.bias = nn.Linear(32, 4)
        self.qkv = nn.Linear(64, 192)
        self.update = nn.Sequential(nn.Linear(64, 64), nn.SiLU(), nn.Linear(64, 64))
        self.readout = nn.Sequential(nn.Linear(160, 64), nn.SiLU(), nn.Linear(64, labels))
        nn.init.zeros_(self.readout[-1].weight)
        nn.init.zeros_(self.readout[-1].bias)

    def pair_delta(self, node, pair, occ, mask):
        x, y = node[:, :, None], node[:, None, :]
        return self.readout(torch.cat((x+y, (x-y).abs(), pair), -1))

    def forward(self, raw):
        logits = raw.symmetric_bond_logits.float()
        b, n = logits.shape[:2]
        atom = raw.atoms.float().softmax(-1)
        charge = raw.charges.float().softmax(-1)
        occ = 1 - (raw.atoms.float()*12).softmax(-1)[..., 0]
        eye = torch.eye(n, device=logits.device)
        mask = occ[:, :, None] * occ[:, None, :] * (1-eye)
        soft, sharp = logits.softmax(-1), (12*logits).softmax(-1)
        incident = [(x[..., 1:]*mask[..., None]).sum(2) for x in (soft, sharp)]
        node = self.node(torch.cat([atom, charge, *incident], -1))
        adj = (1-sharp[..., 0])*mask
        lap = torch.diag_embed(adj.sum(-1)) - adj
        inv = torch.linalg.inv(lap + .02*eye)
        d = inv.diagonal(dim1=1, dim2=2)
        r = (d[:, :, None]+d[:, None, :]-(inv+inv.transpose(1, 2))).clamp_min(0)
        other = r/(1-adj*r).clamp_min(.001)
        paths = torch.stack((r, other, adj@adj), -1).log1p()
        gaps = (logits-logits.amax(-1, keepdim=True)).clamp_min(-12)/4
        pair = self.pair(torch.cat((soft, sharp, gaps, paths), -1))
        q, k, v = self.qkv(node).reshape(b, n, 3, 4, 16).permute(2, 0, 3, 1, 4)
        scores = q@k.transpose(-1, -2)/4 + self.bias(pair).permute(0, 3, 1, 2)
        weights = (scores+occ.clamp_min(1e-9).log()[:, None, None, :]).softmax(-1)
        node = node + self.update((weights@v).transpose(1, 2).reshape(b, n, 64))
        delta = self.pair_delta(node, pair, occ, mask)
        return DecoderOutput(raw.atoms, raw.charges, logits+mask[..., None]*4*(delta/4).tanh())


def correction_loss(raw, corrected, targets):
    """Fit the weakest edited edge of each whole repair and protect other edges."""
    base = raw.symmetric_bond_logits
    scores = corrected.symmetric_bond_logits
    live = raw.atoms.argmax(-1) != 0
    pairs = (live[:, :, None] & live[:, None, :]).triu(1)
    changed = pairs & (base.argmax(-1) != targets)
    selected = F.one_hot(targets, scores.shape[-1]).bool()
    gap = scores.gather(-1, targets[..., None]).squeeze(-1) - scores.masked_fill(selected, -torch.inf).amax(-1)
    best = base.topk(2, dim=-1).values
    # Allow a small shift without penalizing every safe near-tie immediately.
    keep = (.5*(best[..., 0]-best[..., 1])).clamp_max(.25)
    edit = (F.relu(.5-gap)*changed).flatten(1).amax(1)
    preserve = (F.relu(keep-gap)*(pairs & ~changed)).sum((1, 2))
    return (edit+preserve).mean()

"""Learned symmetric readout before argmax. All features are differentiable."""

import torch
from torch import nn

from latentmol.representation import DecoderOutput


class BondContext(nn.Module):
    """Share endpoint and alternate-path information across tentative bonds."""

    def __init__(self, spec):
        super().__init__()
        labels = len(spec.bond_names)
        node_width = len(spec.atomic_numbers) + len(spec.formal_charges) + labels - 1
        self.net = nn.Sequential(nn.Linear(2*node_width + labels + 4, 48), nn.SiLU(),
                                 nn.Linear(48, 48), nn.SiLU(), nn.Linear(48, labels))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, decoded):
        logits = decoded.symmetric_bond_logits.float()
        # Approximate the winning categorical label at a smooth boundary.
        atoms = (decoded.atoms.float() * 2).softmax(-1)
        charges = (decoded.charges.float() * 2).softmax(-1)
        edges = (logits * 2).softmax(-1)
        eye = torch.eye(logits.size(1), device=logits.device)
        occ = 1 - atoms[..., 0]
        mask = occ[:, :, None] * occ[:, None, :] * (1-eye)
        occupied = edges[..., 1:] * mask[..., None]
        adjacency = occupied.sum(-1)
        node = torch.cat((atoms, charges, occupied.sum(2)), -1)
        left, right = node[:, :, None], node[:, None, :]
        # Regularization keeps the inverse defined even for multiple components.
        # Removing a rank-one edge gives R_without = R / (1 - weight * R).
        laplacian = torch.diag_embed(adjacency.sum(-1)) - adjacency
        inv = torch.linalg.inv(laplacian + .02*eye)
        diag = inv.diagonal(dim1=-2, dim2=-1)
        resistance = (diag[:, :, None] + diag[:, None, :] - (inv + inv.transpose(1,2))).clamp_min(0)
        alternate = resistance / (1-adjacency*resistance).clamp_min(.001)
        local = torch.stack((resistance.log1p(), alternate.log1p(), adjacency,
                             (adjacency @ adjacency).log1p()), -1)
        features = torch.cat((left+right, (left-right).abs(),
                              (logits-logits.amax(-1,keepdim=True)).clamp_min(-12)/4, local), -1)
        shift = 4 * (self.net(features)/4).tanh()
        return DecoderOutput(decoded.atoms, decoded.charges, logits + shift)

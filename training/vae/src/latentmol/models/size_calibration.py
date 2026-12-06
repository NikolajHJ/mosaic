"""Smooth correction of the no-bond score using expected atom count."""

import torch
from torch import nn

from latentmol.representation import DecoderOutput


class SizeCalibratedPresence(nn.Module):
    """Raise NONE scores continuously for larger graphs.

    Uses only the decoder's relaxed occupancy. There is one output graph
    for each latent, with symmetry and the ordering among bonded labels intact.
    """

    def __init__(self, shift=1.2, midpoint=31.0, width=0.8):
        super().__init__()
        if width <= 0:
            raise ValueError("The size transition width must be positive")
        self.shift = shift
        self.midpoint = midpoint
        self.width = width

    def weight(self, logits):
        occupancy = 1 - logits.atoms.softmax(-1)[..., 0]
        return torch.sigmoid((occupancy.sum(-1) - self.midpoint) / self.width)

    def forward(self, logits):
        weight = self.weight(logits)
        b = logits.symmetric_bond_logits
        none = b[..., :1] + self.shift * weight[:, None, None, None]
        return DecoderOutput(
            logits.atoms, logits.charges, torch.cat((none, b[..., 1:]), dim=-1)
        )

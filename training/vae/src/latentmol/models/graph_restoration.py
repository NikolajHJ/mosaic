"""Extend bond restoration to coupled atom identities and formal charges."""

import torch
from torch import nn

from latentmol.models.bond_attention_correction import BondCorrection
from latentmol.representation import DecoderOutput


class GraphRestoration(nn.Module):
    """Predict local categorical changes with a fixed set of occupied slots."""

    def __init__(self, spec):
        super().__init__()
        self.bonds = BondCorrection(spec)
        atoms, charges, bonds = (
            len(spec.atomic_numbers),
            len(spec.formal_charges),
            len(spec.bond_names),
        )
        self.features = nn.Linear(atoms + charges + 2 * (bonds - 1), 48)
        self.message = nn.Sequential(nn.Linear(96, 48), nn.SiLU(), nn.Linear(48, 48))
        self.atom = nn.Linear(48, atoms - 1)
        self.charge = nn.Linear(48, charges)
        for layer in (self.atom, self.charge):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    def forward(self, logits):
        corrected = self.bonds(logits)
        a = logits.atoms.softmax(-1)
        c = logits.charges.softmax(-1)
        present = 1 - a[..., 0]
        pair = present[:, :, None] * present[:, None, :]
        before = logits.symmetric_bond_logits.softmax(-1)[..., 1:] * pair[..., None]
        after = corrected.symmetric_bond_logits.softmax(-1)[..., 1:] * pair[..., None]
        h = self.features(torch.cat((a, c, before.sum(2), after.sum(2)), -1))
        edges = after.sum(-1)
        neighbors = (edges @ h) / edges.sum(-1, keepdim=True).clamp_min(1)
        h = h + self.message(torch.cat((h, neighbors), -1))
        atom = (
            logits.atoms[..., 1:] + present[..., None] * 4 * (self.atom(h) / 4).tanh()
        )
        # Preserve the winning occupied-class margin to the no-atom category.
        atom = (
            atom
            + logits.atoms[..., 1:].amax(-1, keepdim=True)
            - atom.amax(-1, keepdim=True)
        )
        return DecoderOutput(
            torch.cat((logits.atoms[..., :1], atom), -1),
            logits.charges + present[..., None] * 4 * (self.charge(h) / 4).tanh(),
            corrected.bonds,
        )

"""Learn per-atom degree targets and coordinate the associated bond scores."""

import torch
from torch import nn

from latentmol.representation import DecoderOutput


class DegreePresence(nn.Module):
    """Update presence logits using a fixed number of continuous degree updates."""

    def __init__(self, atom_width, *, width=64, passes=4):
        super().__init__()
        self.passes = passes
        self.degree_delta = nn.Sequential(
            nn.LayerNorm(atom_width + 3),
            nn.Linear(atom_width + 3, width),
            nn.SiLU(),
            nn.Linear(width, 1),
        )
        nn.init.zeros_(self.degree_delta[-1].weight)
        nn.init.zeros_(self.degree_delta[-1].bias)

    @staticmethod
    def degree(margin, weight):
        return ((4 * margin).sigmoid() * weight).sum(-1)

    def forward(self, margin, occ, h, strength):
        n = occ.size(1)
        weight = (
            occ[:, :, None] * occ[:, None, :] * (1 - torch.eye(n, device=occ.device))
        )
        degree = self.degree(margin, weight)
        total = occ.sum(1, keepdim=True).expand_as(occ) / n
        x = torch.cat((h, torch.stack((occ, degree / 4, total), -1)), dim=-1)
        offset = self.degree_delta(x).squeeze(-1)
        target = degree + strength[:, None] * 3 * (offset / 3).tanh()
        corrected = margin
        for _ in range(self.passes):
            excess = self.degree(corrected, weight) - target
            update = 0.75 * excess.tanh() * occ
            corrected = corrected - update[:, :, None] - update[:, None, :]
        return corrected, target

    @staticmethod
    def apply(calibrated, before, after, strength=1.0):
        """Change only the absent-bond logit to realize the presence margins."""
        b = calibrated.symmetric_bond_logits
        none = b[..., 0] + strength * (before - after)
        return DecoderOutput(
            calibrated.atoms,
            calibrated.charges,
            torch.cat((none[..., None], b[..., 1:]), dim=-1),
        )

    def decode(self, parent, atom_states, calibration, strength=1.0):
        """Use the same frozen calibration and degree layers in one forward pass."""
        calibrated = calibration(parent)
        logits = calibrated.symmetric_bond_logits
        margin = logits[..., 1:].amax(-1) - logits[..., 0]
        occ = 1 - parent.atoms.softmax(-1)[..., 0]
        updated, _ = self(margin, occ, atom_states, calibration.weight(parent))
        return self.apply(calibrated, margin, updated, strength)


class DegreeCalibratedDecoder(nn.Module):
    """Run the original decoder and its frozen refinements as one map."""

    def __init__(self, base, tail, degree, calibration):
        super().__init__()
        self.base = base
        self.tail = tail
        self.degree = degree
        self.calibration = calibration

    def forward(self, z):
        with torch.autocast(device_type=z.device.type, enabled=False):
            output, states = self.base.decode_with_features(z.float())
            parent = self.tail(output)
            return self.degree.decode(parent, states.atom_hidden, self.calibration)

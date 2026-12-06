"""An optional decoder layer that changes edge existence while retaining bond order."""

import torch
from torch import nn

from latentmol.representation import DecoderOutput


class PresenceHead(nn.Module):
    """Use frozen pair states and the corrected graph to predict NO_BOND logits."""

    def __init__(
        self, atom_classes, bond_classes, pair_width, *, width=48, path_context=False
    ):
        super().__init__()
        self.path_context = path_context
        features = pair_width + 3 * bond_classes + 2 * atom_classes + 5
        if path_context:
            features += 2
        self.readout = nn.Sequential(
            nn.Linear(features, width),
            nn.SiLU(),
            nn.Linear(width, width),
            nn.SiLU(),
            nn.Linear(width, 1),
        )
        nn.init.zeros_(self.readout[-1].weight)
        nn.init.zeros_(self.readout[-1].bias)

    def inputs(self, decoded, pair_state, base_logits):
        b = decoded.symmetric_bond_logits
        p = b.softmax(-1)
        a = decoded.atoms.softmax(-1)
        occ = 1 - a[..., 0]
        m = occ[:, :, None] * occ[:, None, :]
        adj = (1 - p[..., 0]) * m * (1 - torch.eye(b.size(1), device=b.device))
        degree = adj.sum(-1)
        degree_sum = degree[:, :, None] + degree[:, None, :]
        degree_diff = (degree[:, :, None] - degree[:, None, :]).abs()
        common_neighbors = adj @ adj
        global_degree = degree.mean(-1)[:, None, None].expand_as(m)
        statistics = [
            m,
            degree_sum,
            degree_diff,
            common_neighbors.log1p(),
            global_degree,
        ]
        if self.path_context:
            strongest_two_hop = (adj[:, :, None, :] * adj[:, None, :, :]).amax(-1)
            squared_degree = adj.square().sum(-1)
            backtracking = adj * (
                squared_degree[:, :, None] + squared_degree[:, None, :] - adj.square()
            )
            indirect_three_hop = (common_neighbors @ adj - backtracking).clamp_min(0)
            statistics.extend([strongest_two_hop, indirect_three_hop.log1p()])
        paired = a[:, :, None] + a[:, None, :]
        different = (a[:, :, None] - a[:, None, :]).abs()
        # A final head retains the symmetry required by the hardening contract.
        edges = (pair_state + pair_state.transpose(1, 2)) * 0.5
        diff = (b - base_logits).clamp(-8, 8) / 4
        gaps = (b - b.amax(-1, keepdim=True)).clamp_min(-16) / 4
        return torch.cat(
            (edges, p, gaps, diff, paired, different, torch.stack(statistics, -1)), -1
        )

    def apply_delta(self, decoded, delta, strength=1.0):
        b = decoded.symmetric_bond_logits
        delta = (delta + delta.transpose(1, 2)) * 0.5
        # Adapt presence alone. Preserve exact order rankings among bonded classes.
        none = b[..., 0] + strength * 4 * (delta / 4).tanh()
        return DecoderOutput(
            decoded.atoms, decoded.charges, torch.cat((none[..., None], b[..., 1:]), -1)
        )

    def forward(self, decoded, pair_state, base_logits, strength=1.0):
        x = self.inputs(decoded, pair_state, base_logits)
        return self.apply_delta(decoded, self.readout(x).squeeze(-1), strength)

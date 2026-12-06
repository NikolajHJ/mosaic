"""Graph-wide attention over possible changes, with a shared no-change option."""

import torch

from latentmol.representation import DecoderOutput

from .path_bond_head import PathBondHead


class CompetingBondHead(PathBondHead):
    """Let each pair and proposed label compete for one pool of residual mass.

    There is no filtering, discrete move, or teacher call during decoding.
    Repeated passes share weights. This differs from ordinary independent
    residual logits even though the final output is still categorical.
    """

    def attention(self, raw, temperature):
        b, mask, energy = self.proposal(raw)
        energy = (energy + energy.transpose(1, 2)) * 0.5
        # Suppress messages to padded pairs and the incumbent category.
        incumbent = (12 * b).softmax(-1)
        eligible = mask[..., None] * (1 - incumbent)
        energy = energy + eligible.clamp_min(1e-12).log() - 6
        i, j = torch.triu_indices(b.size(1), b.size(2), 1, device=b.device)
        edits = energy[:, i, j].flatten(1)
        logits = torch.cat((edits, edits.new_zeros((len(b), 1))), dim=-1)
        return b, mask, i, j, (logits / temperature).log_softmax(-1)

    def supervision(self, raw, target):
        b, _, i, j, logp = self.attention(raw, 1.0)
        live = raw.atoms.argmax(-1) != 0
        labels = target[:, i, j]
        changed = live[:, i] & live[:, j] & (labels != b[:, i, j].argmax(-1))
        selected = (
            logp[:, :-1]
            .reshape(len(b), len(i), b.size(-1))
            .gather(-1, labels.unsqueeze(-1))
            .squeeze(-1)
        )
        count = changed.sum(-1)
        positive = (selected * changed).sum(-1) / count.clamp_min(1)
        return -torch.where(count > 0, positive, logp[:, -1]).mean()

    def forward(self, raw, temperature=0.5, scale=4.0):
        b, m, i, j, logp = self.attention(raw, temperature)
        mass = torch.zeros_like(b)
        mass[:, i, j] = logp[:, :-1].exp().reshape(len(b), len(i), b.size(-1))
        mass = mass + mass.transpose(1, 2)
        # A fixed delta cap can waste a confident update on a wide margin.
        # Normalize by a smooth approximation to the incumbent gap.
        gap = torch.logsumexp(4 * b, -1, keepdim=True) / 4 - b
        influence = -torch.expm1(-scale * mass)
        delta = (gap + 1.0).clamp_max(12.0) * m[..., None] * influence
        return DecoderOutput(raw.atoms, raw.charges, b + delta)

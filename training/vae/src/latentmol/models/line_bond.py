"""Residual line-graph decoder head with a shared, repeatable message step."""

import torch
from torch import nn
from latentmol.representation import DecoderOutput


class LineBondHead(nn.Module):
    """For query i-j, aggregate messages from i-k through the shared atom i.

    A row of the pair tensor is one endpoint neighborhood. Combining both
    orientations makes the readout symmetric. The null sender has unit
    mass and zero value, so a neighborhood of unlikely edges stays quiet.
    """

    def __init__(self, spec, passes=1):
        super().__init__()
        if type(passes) is not int or passes < 0:
            raise ValueError("Expected a nonnegative shared pass count")
        self.passes = passes
        labels = len(spec.bond_names)
        nodes = len(spec.atomic_numbers) + len(spec.formal_charges)
        self.encode = nn.Sequential(nn.Linear(2 * nodes + 4 * labels - 2, 48), nn.SiLU(), nn.LayerNorm(48))
        self.qkv = nn.Linear(48, 3 * 32)
        self.update = nn.Sequential(nn.Linear(80, 48), nn.SiLU(), nn.Linear(48, 48))
        self.out = nn.Sequential(nn.Linear(96, 48), nn.SiLU(), nn.Linear(48, labels))
        nn.init.zeros_(self.out[-1].weight)
        nn.init.zeros_(self.out[-1].bias)

    def messages(self, h, mass):
        """Four heads. Exclude the query itself and self-bonds (zero mass)."""
        b, n = h.shape[:2]
        q, k, v = self.qkv(h).reshape(b * n, n, 3, 4, 8).permute(2, 0, 3, 1, 4)
        score = (q @ k.transpose(-1, -2)) / (8**0.5)
        attn = (3 * (score / 3).tanh()).exp() * mass.reshape(b * n, 1, 1, n)
        attn = attn.masked_fill(torch.eye(n, device=h.device, dtype=torch.bool), 0)
        attn = attn / (1 + attn.sum(-1, keepdim=True))
        return (attn @ v).transpose(1, 2).reshape(b, n, n, 32)

    def forward(self, raw):
        logits = raw.symmetric_bond_logits.float()
        n = logits.size(1)
        node = torch.cat((raw.atoms.float().softmax(-1), raw.charges.float().softmax(-1)), -1)
        occ = 1 - node[..., 0]
        mask = occ[:, :, None] * occ[:, None, :] * (1 - torch.eye(n, device=node.device))
        shared = node[:, :, None].expand(-1, -1, n, -1)
        memory = 0.0
        steps = max(1, self.passes)
        for _ in range(steps):
            probs = logits.softmax(-1)
            present = mask[..., None] * probs[..., 1:]
            count = present.sum(2, keepdim=True) - present
            gaps = (logits - logits.amax(-1, keepdim=True)).clamp_min(-12) / 4
            features = torch.cat(
                (shared, shared.transpose(1, 2), probs, gaps, count, count.transpose(1, 2)), -1
            )
            h = self.encode(features) + memory
            incoming = (
                self.messages(h, present.sum(-1))
                if self.passes
                else torch.zeros_like(h[..., :32])
            )
            updated = h + self.update(torch.cat((h, incoming), -1))
            other = updated.transpose(1, 2)
            memory = (updated + other) * 0.5
            delta = self.out(torch.cat((memory, (updated - other).abs()), -1))
            # Keep the maximum cumulative correction identical across arms.
            # Receiver gating depends only on occupancy, never on bond existence.
            logits = logits + mask[..., None] * (4 / steps) * (delta / 4).tanh()
            # Remove roundoff differences between orientations before recycling.
            logits = (logits + logits.transpose(1, 2)) * 0.5
        return DecoderOutput(raw.atoms, raw.charges, logits)

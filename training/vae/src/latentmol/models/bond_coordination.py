"""Exchange information between all candidate bonds through persistent graph tokens."""

import torch
from torch import nn
from torch.nn import functional as F


class BondTokenExchange(nn.Module):
    """Eight molecule-wide tokens read undirected pairs, then each pair reads the tokens."""

    def __init__(self, pair_width, width=96, heads=4):
        super().__init__()
        self.heads = heads
        self.edge_norm = nn.LayerNorm(pair_width)
        self.token_norm = nn.LayerNorm(width)
        self.token_query = nn.Linear(width, width)
        self.edge_kv = nn.Linear(pair_width, 2 * width)
        self.token_output = nn.Linear(width, width)
        self.token_mlp = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 144), nn.SiLU(),
                                       nn.Linear(144, width))
        self.edge_query = nn.Linear(pair_width, width)
        self.token_kv = nn.Linear(width, width * 2)
        self.edge_output = nn.Linear(width, pair_width)
        nn.init.zeros_(self.edge_output.weight)
        nn.init.zeros_(self.edge_output.bias)

    def attend(self, q, k, v, bias=None):
        def split(x):
            return x.reshape(*x.shape[:2], self.heads, -1).transpose(1, 2)
        result = F.scaled_dot_product_attention(split(q), split(k), split(v), attn_mask=bias)
        return result.transpose(1, 2).reshape_as(q)

    def forward(self, tokens, edge, occupancy, bond_logits):
        n = edge.shape[1]
        i, j = torch.triu_indices(n, n, 1, device=edge.device)
        pairs = self.edge_norm(edge[:, i, j])
        present = occupancy[:, i] * occupancy[:, j]
        bonded = 1 - bond_logits[:, i, j].softmax(-1)[..., 0]
        # A prospective bond retains a finite read weight. An absent pair sends no update back.
        prior = (present * (0.05 + 0.95 * bonded)).clamp_min(1e-8).log()
        k, v = self.edge_kv(pairs).chunk(2, dim=-1)
        message = self.attend(self.token_query(self.token_norm(tokens)), k, v, prior[:, None, None, :])
        tokens = tokens + self.token_output(message)
        tokens = tokens + self.token_mlp(tokens)
        k, v = self.token_kv(self.token_norm(tokens)).chunk(2, dim=-1)
        delta = self.edge_output(self.attend(self.edge_query(pairs), k, v)) * present[..., None]
        upper = torch.zeros_like(edge)
        upper[:, i, j] = delta
        return tokens, edge + upper + upper.transpose(1, 2)

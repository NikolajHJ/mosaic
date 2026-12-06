"""Single-pass, matched placements for local bond attention in a frozen VAE."""

from torch import nn

from .autoencoder import GraphAutoencoder
from .bond_attention import IncidentBondAttention
from .bond_attention_correction import BondCorrection


class LocalBondAdapter(nn.Module):
    """Freeze both supplied modules in place and learn only the local residual.

    Split placement precedes the last two typed updates and can therefore
    change atom and charge predictions. Late placement acts on the final
    pair features. Both apply the same frozen correction to the new logits.
    Save placement and attention dimensions with the local state dict.
    """

    def __init__(
        self,
        base: GraphAutoencoder,
        correction: BondCorrection,
        placement: str,
        heads: int = 4,
        head_dim: int = 16,
    ):
        super().__init__()
        if placement not in ("split", "late"):
            raise ValueError("Expected split or late placement")
        group = getattr(base.decoder, "coordination", None)
        if (
            group is None
            or int(group.transition_updates) < 128
            or len(group.final_typed) != 2
        ):
            raise ValueError(
                "Expected a fully coordinated decoder with two final typed updates"
            )
        self.placement = placement
        self.spec, self.config = base.spec, base.config
        self.local = IncidentBondAttention(base.config.pair_hidden, heads, head_dim)
        self.local.to(base.decoder.atom_head.weight)
        self.base = base.eval().requires_grad_(False)
        self.correction = correction.eval().requires_grad_(False)

    def train(self, mode=True):
        super().train(mode)
        self.base.eval()
        self.correction.eval()
        return self

    @property
    def encoder(self):
        return self.base.encoder

    def encode(self, graph):
        return self.base.encode(graph)

    def decode(self, z):
        # Keep downstream frozen layers on the autograd path for both local
        # training and latent derivatives. There is only one decoder traversal.
        raw = self.base.decoder(z, pair_pass=self.local, placement=self.placement)
        return self.correction(raw)

    def forward(self, graph, sample_latent=False, *, from_canonical_cache=False):
        return GraphAutoencoder.forward(
            self, graph, sample_latent, from_canonical_cache=from_canonical_cache
        )

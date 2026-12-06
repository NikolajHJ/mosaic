"""Optional trainable correction to the posterior mean, with a fixed base encoder."""

from torch import nn


class MeanCorrection(nn.Module):
    """Predict an offset from the same pooled graph state used for the VAE mean."""

    def __init__(self, features, latent, *, width=384, radius=4.0):
        super().__init__()
        self.radius = radius
        self.residual = nn.Sequential(
            nn.LayerNorm(features),
            nn.Linear(features, width),
            nn.SiLU(),
            nn.Linear(width, latent),
        )
        nn.init.zeros_(self.residual[-1].weight)
        nn.init.zeros_(self.residual[-1].bias)

    def forward(self, pooled, mu):
        offset = self.residual(pooled)
        norm = offset.norm(dim=-1, keepdim=True)
        return mu + offset / (1 + norm.square() / self.radius**2).sqrt()

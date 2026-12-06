"""Invertible coordinates for a frozen VAE with a fitted aggregate prior."""

import math

import torch
from torch import Tensor, nn


class _AffineCoupling(nn.Module):
    """Keep one block fixed and let it predict the other block's affine map."""

    def __init__(self, dim: int, hidden: int, swap: bool, scale_limit: float):
        super().__init__()
        self.split = dim // 2
        self.swap = swap
        self.scale_limit = scale_limit
        fixed = dim - self.split if swap else self.split
        self.net = nn.Sequential(
            nn.Linear(fixed, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, 2 * (dim - fixed)),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x: Tensor, *, inverse: bool) -> tuple[Tensor, Tensor]:
        left, right = x[..., : self.split], x[..., self.split :]
        fixed, changed = (right, left) if self.swap else (left, right)
        shift, raw = self.net(fixed).chunk(2, dim=-1)
        log_scale = self.scale_limit * torch.tanh(raw / self.scale_limit)
        if inverse:
            log_scale = -log_scale
            changed = (changed - shift) * log_scale.exp()
        else:
            changed = changed * log_scale.exp() + shift
        parts = (changed, fixed) if self.swap else (fixed, changed)
        return torch.cat(parts, dim=-1), log_scale.sum(-1)


class PriorTransport(nn.Module):
    """Map standard Gaussian noise through a flow and then a Gaussian affine map.

    Fit the fixed moments first. Optional alternating affine couplings start at
    identity and can be trained by minimizing -log_prob on original VAE draws.
    Keep the module in float32 or float64 for triangular solves.
    """

    def __init__(self, latent_dim: int, layers: int = 0, hidden_dim: int = 256, scale_limit: float = 1.5):
        super().__init__()
        if latent_dim < 1 or layers < 0 or (layers and latent_dim < 2):
            raise ValueError("Expected positive dimension, nonnegative depth and D >= 2 for a flow")
        if hidden_dim < 1 or not 0 < scale_limit < math.inf:
            raise ValueError("Expected positive hidden width and finite positive scale limit")
        self.latent_dim = latent_dim
        self.register_buffer("mean", torch.zeros(latent_dim))
        self.register_buffer("cholesky", torch.eye(latent_dim))
        self.layers = nn.ModuleList(
            _AffineCoupling(latent_dim, hidden_dim, bool(i % 2), scale_limit) for i in range(layers)
        )

    @torch.no_grad()
    def fit_gaussian(self, samples: Tensor, *, ridge: float = 1e-5):
        """Fit population covariance + ridge * I on training posterior draws."""
        if samples.ndim != 2 or samples.shape[1] != self.latent_dim or len(samples) < 2:
            raise ValueError("Expected training draws of shape [N, latent_dim] with N >= 2")
        if not 0 <= ridge < math.inf:
            raise ValueError("ridge must be finite and nonnegative")
        mean = samples.mean(0, dtype=torch.float64)
        covariance = mean.new_zeros(self.latent_dim, self.latent_dim)
        for chunk in samples.split(8192):
            centered = chunk.double() - mean
            covariance.addmm_(centered.T, centered)
        covariance.div_(len(samples)).diagonal().add_(ridge)
        factor = torch.linalg.cholesky(covariance)
        self.mean.copy_(mean)
        self.cholesky.copy_(factor)
        return self

    def forward(self, noise: Tensor) -> Tensor:
        """Return original decoder coordinates for inputs of shape [..., D]."""
        with torch.autocast(noise.device.type, enabled=False):
            x = noise.to(dtype=self.mean.dtype)
            for layer in self.layers:
                x, _ = layer(x, inverse=False)
            return x @ self.cholesky.T + self.mean

    def inverse_with_logdet(self, z: Tensor) -> tuple[Tensor, Tensor]:
        """Return noise coordinates and log absolute determinant of d(noise)/dz."""
        if z.ndim == 0 or z.shape[-1] != self.latent_dim:
            raise ValueError("Expected decoder coordinates of shape [..., latent_dim]")
        with torch.autocast(z.device.type, enabled=False):
            centered = z.to(dtype=self.mean.dtype) - self.mean
            rhs = centered.reshape(-1, self.latent_dim).T
            x = torch.linalg.solve_triangular(self.cholesky, rhs, upper=False).T.reshape(z.shape)
            logdet = (-self.cholesky.diagonal().log().sum()).expand(z.shape[:-1])
            for layer in reversed(self.layers):
                x, delta = layer(x, inverse=True)
                logdet = logdet + delta
            return x, logdet

    def inverse(self, z: Tensor) -> Tensor:
        return self.inverse_with_logdet(z)[0]

    def log_prob(self, z: Tensor) -> Tensor:
        """Log prior density in the original VAE coordinates, in nats per draw."""
        noise, logdet = self.inverse_with_logdet(z)
        return logdet - 0.5 * (noise.square().sum(-1) + self.latent_dim * math.log(2 * math.pi))


class TransportedVAE(nn.Module):
    """Freeze the supplied VAE in place and expose its new latent coordinates.

    A nonlinear inverse generally gives a non-Gaussian posterior. Deterministic
    encoding maps the original posterior mean, which need not equal the mean
    in the new coordinates. Stochastic encoding maps an original posterior draw.
    """

    def __init__(self, vae: nn.Module, transport: PriorTransport):
        super().__init__()
        self.vae = vae.eval().requires_grad_(False)
        self.transport = transport

    def train(self, mode: bool = True):
        super().train(mode)
        self.vae.eval()
        return self

    def encode(
        self,
        graph,
        sample_latent: bool = False,
        *,
        from_canonical_cache: bool = False,
        noise: Tensor | None = None,
    ) -> Tensor:
        if from_canonical_cache:
            mu, logvar = self.vae.encoder(graph, from_canonical_cache=True)
        else:
            mu, logvar = self.vae.encode(graph)
        if noise is not None and (not sample_latent or noise.shape != mu.shape):
            raise ValueError("Explicit posterior noise requires sample_latent=True and the mean's shape")
        if sample_latent:
            eps = torch.randn_like(mu) if noise is None else noise
            return self.transport.inverse(mu + eps * (0.5 * logvar).exp())
        return self.transport.inverse(mu)

    def decode(self, noise: Tensor):
        return self.vae.decode(self.transport(noise))

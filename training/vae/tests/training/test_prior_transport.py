import torch

from latentmol.models import GraphAutoencoder, ModelConfig
from latentmol.models.prior_transport import PriorTransport, TransportedVAE
from test_models import small_graph


def test_gaussian_density_and_identity_flow_initialization():
    torch.manual_seed(10)
    samples = torch.randn(32, 5, dtype=torch.float64) + 1.5
    samples[:, 1] = samples[:, 0]  # rank deficient without regularization
    covariance = torch.cov(samples.T, correction=0) + 0.01 * torch.eye(5, dtype=samples.dtype)
    gaussian = torch.distributions.MultivariateNormal(samples.mean(0), covariance)
    noise = torch.randn(3, 2, 5, dtype=samples.dtype)
    for depth in (0, 3):
        prior = PriorTransport(5, depth, 12).double().fit_gaussian(samples, ridge=0.01)
        z = prior(noise)
        torch.testing.assert_close(z, gaussian.loc + noise @ gaussian.scale_tril.T)
        torch.testing.assert_close(prior.inverse(z), noise)
        torch.testing.assert_close(prior.log_prob(z), gaussian.log_prob(z))


def test_flow_learning_inverse_jacobian_and_reload():
    torch.manual_seed(11)
    samples = torch.randn(48, 5, dtype=torch.float64)
    samples[:, 0] += samples[:, -1].square()
    prior = PriorTransport(5, 4, 12).double().fit_gaussian(samples)
    optimizer = torch.optim.SGD(prior.parameters(), lr=0.05)
    loss = -prior.log_prob(samples).mean()
    loss.backward()
    optimizer.step()
    assert -prior.log_prob(samples).mean() < loss
    z = samples[0]
    x, logdet = prior.inverse_with_logdet(z)
    torch.testing.assert_close(prior(x), z)
    jacobian = torch.autograd.functional.jacobian(prior, x)
    torch.testing.assert_close(logdet, -torch.linalg.slogdet(jacobian).logabsdet)
    restored = PriorTransport(5, 4, 12).double()
    restored.load_state_dict(prior.state_dict())
    torch.testing.assert_close(restored.log_prob(samples), prior.log_prob(samples))


def test_frozen_vae_mean_and_sample_keep_original_decoder_outputs():
    torch.manual_seed(12)
    spec, graph = small_graph()
    vae = GraphAutoencoder(spec, ModelConfig(hidden=16, latent=8, layers=1, encoder_pooling="canonical"))
    prior = PriorTransport(8, 2, 12).fit_gaussian(torch.randn(64, 8))
    with torch.no_grad():
        for layer in prior.layers:
            layer.net[-1].weight.normal_(std=0.1)
    model = TransportedVAE(vae, prior).train()
    assert not vae.training and not any(p.requires_grad for p in vae.parameters())
    mu, logvar = vae.encoder(graph, from_canonical_cache=True)
    eps = torch.randn_like(mu)
    for noise, z in ((None, mu), (eps, mu + eps * (0.5 * logvar).exp())):
        x = model.encode(graph, sample_latent=noise is not None, noise=noise, from_canonical_cache=True)
        torch.testing.assert_close(prior(x), z)
        actual, expected = model.decode(x), vae.decode(z)
        for field in ("atoms", "charges", "bonds"):
            torch.testing.assert_close(getattr(actual, field), getattr(expected, field))

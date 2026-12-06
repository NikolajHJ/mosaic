"""Estimate a latent distribution from training molecules, never from holdouts."""

import random
from collections import Counter

import torch
from torch import nn

from experiments.vae.validity_lab_audit import aromatic
from latentmol.datasets.data import collate_graphs
from latentmol.models.prior_transport import PriorTransport
from latentmol.experiments import write_json


TRAIN_SEED, FIT_ROWS = 26120631, 65536


def training_rows(training):
    """Fixed uniform sample without replacement, sorted for sparse disk access."""
    return sorted(random.Random(TRAIN_SEED).sample(range(len(training)), FIT_ROWS))


@torch.no_grad()
def posterior(model, split, rows, seed):
    generator = torch.Generator().manual_seed(seed)
    device = next(model.parameters()).device
    samples = []
    for i in range(0, len(rows), 32):
        batch = collate_graphs([split[r] for r in rows[i : i + 32]]).to(device)
        mu, lv = model.encoder(batch, from_canonical_cache=True)
        eps = torch.randn(mu.shape, generator=generator).to(device)
        samples.append((mu + eps * (0.5 * lv).exp()).cpu())
    result = torch.cat(samples)
    if not result.isfinite().all():
        raise ValueError("Invalid posterior")
    return result


class EvaluationView(nn.Module):
    """OccupancyMonitor uses only the deterministic inverse mean for reconstruction."""

    def __init__(self, base, transport):
        super().__init__()
        self.base, self.transport = base, transport
        self.config, self.spec = base.config, base.spec

    def encoder(self, graph, **kw):
        mu, _ = self.base.encoder(graph, **kw)
        return self.transport.inverse(mu), None

    def decode(self, z):
        return self.base.decode(self.transport(z))

    @property
    def decoder(self):
        return self.base.decoder


def fit_transport(model, training, out, flow, *, steps=3000):
    torch.manual_seed(TRAIN_SEED + 1)
    device = next(model.parameters()).device
    rows = training_rows(training)
    z = posterior(model, training, rows, TRAIN_SEED + 2)
    settings = dict(latent_dim=model.config.latent, layers=6 if flow else 0)
    transport = PriorTransport(**settings).fit_gaussian(z).to(device)
    if flow:
        opt = torch.optim.AdamW(transport.parameters(), lr=0.0003, weight_decay=0.0001)
        generator = torch.Generator().manual_seed(TRAIN_SEED + 3)
        for step in range(1, steps + 1):
            idx = torch.randint(len(z), (256,), generator=generator)
            loss = -transport.log_prob(z[idx].to(device)).mean() / model.config.latent
            if not torch.isfinite(loss):
                raise FloatingPointError("Invalid density")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(transport.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            if step % 100 == 0:
                print("flow", step, loss.item(), flush=True)
    transport.eval().requires_grad_(False)
    probe = z[:256].to(device)
    recovered = transport(transport.inverse(probe))
    torch.testing.assert_close(recovered, probe, rtol=1e-4, atol=1e-4)
    write_json(
        out / "transport.json",
        dict(
            settings=settings,
            rows=len(rows),
            seed=TRAIN_SEED,
            steps=steps if flow else 0,
            max_roundtrip_error=(recovered - probe).abs().max().item(),
        ),
    )
    torch.save(dict(settings=settings, state=transport.state_dict()), out / "transport.pt")
    return EvaluationView(model, transport).eval()


def standardize(draws):
    """One common exact-size distribution from the smallest counts at each size."""
    hist = {}
    for name, d in draws.items():
        size, valid, rings = Counter(), Counter(), Counter()
        for n, s in zip(d["argmax_atom_counts"], d["argmax"], strict=True):
            size[n] += 1
            valid[n] += int(s is not None)
            rings[n] += int(aromatic(s))
        hist[name] = size, valid, rings
    common = next(iter(hist.values()))[0].copy()
    for size, _, _ in hist.values():
        common &= size
    mass = sum(common.values())
    results = {}
    for name, (size, valid, rings) in hist.items():

        def rate(c):
            return sum(w * c[n] / size[n] for n, w in common.items()) / mass if mass else None

        results[name] = dict(
            valid=rate(valid),
            aromatic=rate(rings),
            draws=sum(size.values()),
            counts={n: [size[n], valid[n], rings[n]] for n in size},
        )
    return dict(common_counts=dict(common), matched_mass=mass, results=results)

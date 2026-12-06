"""Round-trip and relaxed-gradient checks for a fixed, single decoded graph."""

from collections import Counter

import numpy as np
import torch
from experiments.vae.research_panel import entry, models, write_json
from experiments.vae.research_sequence import assemble, extra
from latentmol.training.generated_roundtrip import canonical_generated_parents
from latentmol.training.occupancy_monitor import _generated_roundtrip_metrics


class View:
    def __init__(self, model, tail, name):
        self.encoder = model.encoder
        self.spec = model.spec
        self.model, self.tail, self.name = model, tail, name

    def decode(self, z):
        raw = self.model.decode(z)
        return self.tail.layers["g"](raw) if self.name == "global" else self.tail(raw)


@torch.no_grad()
def roundtrip(view, z):
    parents = []
    rejected = Counter()
    for batch in z.split(16):
        hard = view.decode(batch).harden(view.spec)
        graphs, stats = canonical_generated_parents(
            hard, view.spec, include_smiles=True
        )
        rejected.update(stats["rejections"])
        if graphs is not None:
            parents.append((graphs, stats["smiles"]))
    return parents, dict(rejected)


def quantiles(x):
    x = torch.cat(x).detach().cpu().double()
    if not torch.isfinite(x).all():
        raise FloatingPointError("Nonfinite gradient probe")
    return dict(
        zip(
            ("median", "p95", "p99", "maximum"),
            np.quantile(x, [0.5, 0.95, 0.99, 1.0]).tolist(),
        )
    )


def gradients(view, z, seed):
    """Rademacher projections of occupied, upper-triangle relaxed bond probabilities.

    Same projection and displacement for each arm. This tests the decoder's
    Jacobian, without assuming a binding objective or a gradient through argmax.
    """
    gen = torch.Generator(device="cuda").manual_seed(seed)
    norms = []
    jumps = []
    cos = []
    for batch in z.split(4):
        step = torch.randn(batch.shape, device="cuda", generator=gen)
        step = step / step.norm(dim=1, keepdim=True) * 0.01

        def probabilities(y):
            occ = 1 - y.atoms.softmax(-1)[..., 0]
            return (occ[:, None, :] * occ[:, :, None]).triu(1)[
                ..., None
            ] * y.symmetric_bond_logits.softmax(-1)[..., 1:]

        def project(z, projection=None):
            z = z.detach().requires_grad_(True)
            p = probabilities(view.decode(z))
            if projection is None:
                projection = (
                    2 * torch.randint(2, p.shape, device="cuda", generator=gen) - 1
                )
            (d,) = torch.autograd.grad((projection * p).sum(), z)
            return p.detach(), d.detach(), projection

        p, g, u = project(batch)
        q, g2, _ = project(batch + step, u)
        norms.append(g.norm(dim=-1))
        jumps.append((p - q).abs().flatten(1).amax(-1))
        cos.append(torch.nn.functional.cosine_similarity(g, g2, dim=1))
    cosine = torch.cat(cos)
    return {
        "points": len(z),
        "gradient_norm": quantiles(norms),
        "largest_coordinate_change": quantiles(jumps),
        "min_cosine": cosine.min().item(),
        "median_cosine": cosine.median().item(),
        "negative_cosines": int((cosine < 0).sum()),
        "zeros": int((torch.cat(norms) == 0).sum()),
        "displacement_l2": 0.01,
    }


def main(args, cfg):
    model, head = models(cfg)
    tail = assemble(args, model, head)
    z = torch.randn(
        args.count,
        model.config.latent,
        generator=torch.Generator().manual_seed(args.seed),
    ).cuda()
    reference = None
    results = {}
    for key in ["global", *args.sequences]:
        if key != "global":
            tail.sequence = key
        view = View(model, tail, key)
        parents, rejected = roundtrip(view, z)
        if reference is None:
            reference = parents
        with torch.no_grad():
            own = _generated_roundtrip_metrics(
                view, parents, "cuda", len(z), cycle_bins=True
            )
            fixed = (
                own
                if key == "global"
                else _generated_roundtrip_metrics(
                    view, reference, "cuda", len(z), cycle_bins=True
                )
            )
        results[key] = {
            "own": own,
            "fixed": fixed,
            "rejected": rejected,
            "gradients": gradients(view, z[:128], args.seed + 1),
        }
    write_json(args.output / "quality.json", results)


if __name__ == "__main__":
    entry(main, extra)

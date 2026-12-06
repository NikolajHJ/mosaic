"""Exploratory coordinate changes. Do not compare these as fixed-prior decoder gains."""

import random

import torch
from experiments.vae.research_panel import entry, evaluate, models
from experiments.vae.validity_lab_prior import posterior
from latentmol.datasets.bulk_view import BalancedSparseCorpus


def main(args, cfg):
    model, head = models(cfg)
    training = BalancedSparseCorpus(
        cfg["data"], expected_sha256=cfg["data_sha256"]
    ).split("train")
    rows = sorted(random.Random(args.seed + 1).sample(range(len(training)), 4096))
    p = posterior(model, training, rows, args.seed + 2).cuda().double()
    mean = p.mean(0).float()
    d, v = torch.linalg.eigh(torch.cov(p.T))
    root = (v @ torch.diag(d.clamp_min(1e-5).sqrt()) @ v.T).float()
    torch.save(
        {"mean": mean.cpu(), "root": root.cpu(), "rows": rows},
        args.output / "moments.pt",
    )

    def outputs(z, raw):
        first = head(raw)
        yield "global", first
        yield "global-repeat", head(first)
        for scale in (0.75, 1.25):
            yield f"radius{scale}", head(model.decode(z * scale))
        for t in (0.15, 0.5, 1.0):
            yield f"push{t}", head(model.decode(torch.lerp(z, mean + z @ root, t)))
        yield "shift", head(model.decode(z + mean))

    evaluate(cfg, model, outputs, args.output, args.count, args.seed, "prior")


if __name__ == "__main__":
    entry(main)

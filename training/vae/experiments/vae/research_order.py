"""Diagnostic only. Compare canonical encoding with preserving the original slots.

The noncanonical views intentionally bypass the encoder's canonicalization.
They are ordering probes, not production VAE or benchmark changes.
"""

from collections import Counter

import torch
from experiments.vae.research_panel import entry, models, write_json
from experiments.vae.research_quality import View
from experiments.vae.research_sequence import assemble, extra
from latentmol.representation import HardGraphBatch
from latentmol.training.generated_roundtrip import canonical_generated_parents
from latentmol.training.occupancy_monitor import _inspect


def permute(graph, idx):
    r = torch.arange(len(idx), device=idx.device)
    return HardGraphBatch(
        graph.atoms[r[:, None], idx],
        graph.charges[r[:, None], idx],
        graph.bonds[r[:, None, None], idx[:, :, None], idx[:, None, :]],
    )


@torch.inference_mode()
def main(args, cfg):
    model, head = models(cfg)
    tail = assemble(args, model, head)
    gen = torch.Generator().manual_seed(args.seed)
    z = torch.randn(args.count, model.config.latent, generator=gen).cuda()
    results = {}
    for key in ["global", *args.sequences]:
        if key != "global":
            tail.sequence = key
        view = View(model, tail, key)
        counts = Counter()
        for batch in z.split(16):
            raw = view.decode(batch).harden(model.spec)
            canon, stats = canonical_generated_parents(
                raw, model.spec, include_smiles=True
            )
            counts["eligible"] += stats["selected"]
            if canon is None:
                continue
            ix = stats["rows"]
            original = HardGraphBatch(raw.atoms[ix], raw.charges[ix], raw.bonds[ix])
            packed = permute(
                original, (original.atoms == 0).int().argsort(dim=1, stable=True)
            )
            shuffle = torch.rand(canon.atoms.shape, generator=gen).cuda()
            shuffled = permute(canon, (shuffle + (canon.atoms == 0)).argsort(dim=1))
            views = [
                ("canonical", canon),
                ("original", original),
                ("packed", packed),
                ("shuffled", shuffled),
            ]
            # Exclude any atom-order-dependent chemical interpretations equally.
            ok = [True] * len(ix)
            for _, x in views:
                for j, v in enumerate(_inspect(x, model.spec)):
                    ok[j] &= v.smiles == stats["smiles"][j]
            counts["comparable"] += sum(ok)
            for name, x in views:
                mu, _ = view.encoder(x, from_canonical_cache=True)
                observed = _inspect(view.decode(mu).harden(model.spec), model.spec)
                counts[name + "_valid"] += sum(
                    v.smiles is not None and good for v, good in zip(observed, ok)
                )
                counts[name + "_exact"] += sum(
                    v.smiles == s and good
                    for v, s, good in zip(observed, stats["smiles"], ok)
                )
        results[key] = dict(attempts=len(z), **counts)
    write_json(args.output / "order.json", results)


if __name__ == "__main__":
    entry(main, extra)

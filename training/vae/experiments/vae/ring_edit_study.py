"""Paired aromatic edit-budget evaluation on the saved trajectory and fresh priors."""

import argparse
import gzip
import json
import os
from pathlib import Path

from rdkit import rdBase

from experiments.vae.ring_edit_opportunities import classify, summarize


SEEDS = (30112641, 30112651, 30112661)


def evaluate(samples, output):
    """Keep one result per original draw, including failures and unchanged graphs."""
    with gzip.open(output.with_suffix('.jsonl.gz'), 'wt') as rows, rdBase.BlockLogs():
        for smiles in samples:
            result = classify(smiles)
            options = result[2] if result else []
            selected = options[0] if options else None
            rows.write(json.dumps(dict(raw=smiles, checked_raw=result[0] if result else None,
                                       options=[(x.cost, len(x.ring), x.product) for x in options],
                                       three=selected.product if selected and selected.cost <= 3 else smiles,
                                       four=selected.product if selected else smiles)) + '\n')
        summary = summarize(samples)
    output.write_text(json.dumps(summary, indent=2))
    return summary


def fresh(study, index, outdir, draws):
    import torch
    from experiments.vae.aromatic_blend import endpoint
    from latentmol.chemistry import inspect_graph
    from latentmol.sampling import sample_hard_graph

    seed = SEEDS[index]
    model = endpoint(study, 'fixed')
    z = torch.randn(draws, model.config.latent, generator=torch.Generator().manual_seed(seed))
    rng = torch.Generator().manual_seed(seed + 1)
    samples = []
    with rdBase.BlockLogs(), torch.inference_mode():
        for batch in z.split(16):
            graph = sample_hard_graph(model.decode(batch), model.spec, generator=rng)
            for a, c, b in zip(graph.atoms, graph.charges, graph.bonds, strict=True):
                samples.append(inspect_graph(a, c, b, model.spec).smiles)
    return evaluate(samples, outdir / f'fresh-{seed}.json')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('outdir', type=Path)
    parser.add_argument('study', type=Path)
    parser.add_argument('--draws', type=int, default=8192)
    args = parser.parse_args()
    index = int(os.environ['LSB_JOBINDEX']) - 1
    if index < 0 or index > 5:
        raise ValueError('Expected six panel shards')
    if index < 3:
        # Same validation latents through time. These panels are not independent replicates.
        offset = (0, 512, 2000)[index]
        path = args.study / 'fixed' / 'motif-panel' / f'draws-{offset}.json'
        samples = json.loads(path.read_bytes())['categorical']
        if len(samples) != 16384:
            raise ValueError('Truncated trajectory panel')
        result = evaluate(samples, args.outdir / f'trajectory-{offset}.json')
    else:
        result = fresh(args.study, index-3, args.outdir, args.draws)
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()

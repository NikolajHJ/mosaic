"""Teach one optional residual to predict the normalized labels of accepted molecules."""

from pathlib import Path

import numpy as np
import torch
from experiments.vae.research_compete import fit
from experiments.vae.research_panel import (
    entry,
    evaluate,
    file_sha256,
    models,
    normalizations,
    write_json,
)
from experiments.vae.research_refine import build
from experiments.vae.research_refine import extra as ref_args
from experiments.vae.research_residual import bank
from experiments.vae.research_sequence import assemble
from latentmol.chemistry import _label_molecule, inspect_graph
from latentmol.models.competing_bond_head import CompetingBondHead
from rdkit import Chem


def normalized(a, c, b, spec):
    """Aromatic relabeling only when the exact original product is retained."""
    # Skip ordinary saturated graphs for which no aromatic transition is possible.
    if not (
        np.any(b == spec.bond_names.index("AROMATIC"))
        or np.count_nonzero(b == spec.bond_names.index("DOUBLE")) >= 4
    ):
        return None
    live = np.flatnonzero(a)
    m = _label_molecule(a, c, b[np.ix_(live, live)], spec, live)
    Chem.SanitizeMol(m)
    y = b.copy()
    for edge in m.GetBonds():
        i, j = live[edge.GetBeginAtomIdx()], live[edge.GetEndAtomIdx()]
        label = str(edge.GetBondType())
        if label not in spec.bond_names:
            return None
        y[i, j] = y[j, i] = spec.bond_names.index(label)
    if np.array_equal(y, b):
        return None
    before = Chem.MolToSmiles(m, canonical=True, isomericSmiles=False)
    if inspect_graph(a, c, y, spec).smiles == before and not normalizations(
        (a, c, y), spec
    ):
        return y
    return None


def main(args, cfg):
    model, head = models(cfg)
    base = assemble(args, model, head)
    blocks, hashes = build(model.spec, args)
    blocks["compete"] = base.layers["a"]
    tail = (
        torch.nn.Sequential(base, *(blocks[k] for k in args.order))
        .cuda()
        .eval()
        .requires_grad_(False)
    )
    hashes["a"] = file_sha256(args.compete)
    mu = torch.load(args.origin, map_location="cpu", weights_only=True)
    context = {
        "origin": file_sha256(args.origin),
        "scale": args.scale,
        "order": args.order,
        "loop": args.loop_offset,
        "amide": args.amide_offset,
        "hashes": hashes,
        "teacher": "same-identity normalization plus verified repair",
    }
    write_json(args.output / "context.json", context)

    def move(z):
        z[::3] = mu + args.scale * z[::3]
        return z

    if not args.bank:
        bank(
            model,
            tail,
            cfg,
            args.output,
            args.seed,
            args.train,
            transform=move,
            context=context,
            normalize=normalized,
        )
        args.bank = args.output / "bank.pt"
    torch.manual_seed(args.seed)
    layer = CompetingBondHead(model.spec).cuda()
    fit(args, model, tail, layer, context=context)
    layer.eval().requires_grad_(False)

    def outputs(z, raw):
        x = tail(raw)
        yield "base", x
        for k in range(1, 4):
            x = layer(x)
            yield f"labels{k}", x

    for which in args.sets:
        evaluate(
            cfg,
            model,
            outputs,
            args.output,
            args.count,
            args.seed + 5000,
            which,
            audit=which == "prior",
        )


def extra(p):
    ref_args(p)
    p.add_argument("--bank", type=Path)
    p.add_argument("--train", type=int, default=24576)
    p.add_argument("--limit", type=int, default=3072)
    p.add_argument("--steps", type=int, default=2500)


if __name__ == "__main__":
    entry(main, extra)

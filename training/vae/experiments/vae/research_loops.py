"""Train a coordinated bond residual on independently verified aromatic opportunities."""

from collections import Counter
from pathlib import Path

import numpy as np
import torch
from experiments.vae.research_panel import (
    AMIDE,
    entry,
    evaluate,
    file_sha256,
    models,
    write_json,
)
from experiments.vae.research_sequence import assemble
from experiments.vae.research_sequence import extra as sequence_args
from experiments.vae.ring_edit_opportunities import opportunities
from latentmol.chemistry import _label_molecule, inspect_graph
from latentmol.guidance.motif_completion import _completion_targets
from latentmol.models.loop_attention import LocalOrderAttention, LoopAttention
from rdkit import Chem, rdBase
from torch.nn import functional as F


def target(a, c, b, spec, kind="loop"):
    """Map a training-only opportunity to explicit aromatic labels in native slots."""
    active = np.flatnonzero(a)
    changed = np.zeros_like(b, dtype=bool)
    if not inspect_graph(a, c, b, spec).smiles:
        return changed
    if kind == "amide":
        _, proposals = _completion_targets(a, c, b, spec, False, True)
        for i, j, label in proposals:
            cand = b.copy()
            cand[i, j] = cand[j, i] = label
            if inspect_graph(a, c, cand, spec).smiles:
                changed[i, j] = changed[j, i] = True
        return changed
    m = _label_molecule(a, c, b[np.ix_(active, active)], spec, active)
    Chem.SanitizeMol(m)
    for option in opportunities(m):
        ring = active[list(option.ring)]
        prev = np.roll(ring, 1)
        cand = b.copy()
        cand[ring, prev] = cand[prev, ring] = spec.bond_names.index("AROMATIC")
        if inspect_graph(a, c, cand, spec).smiles != option.product:
            continue
        if m.HasSubstructMatch(AMIDE) and not Chem.MolFromSmiles(
            option.product
        ).HasSubstructMatch(AMIDE):
            continue
        changed[ring, prev] = changed[prev, ring] = True
        break
    return changed


@torch.no_grad()
def cache(args, model, tail, layer):
    bank = torch.load(args.bank, weights_only=True, map_location="cpu")
    rng = torch.Generator().manual_seed(args.seed)
    x, y = [], []
    counts = Counter()
    i, j = layer.edges
    for label, points in (
        ("prior", torch.randn(args.train, model.config.latent, generator=rng)),
        ("real", torch.stack([row[0] for row in bank["groups"]["real"][: args.train]])),
    ):
        for z in points.split(16):
            raw = tail(model.decode(z.cuda()))
            data, mass = layer.features(raw)
            keep = mass > 0.001
            mask = torch.zeros_like(mass, dtype=torch.bool)
            if label == "prior":
                hard = raw.harden(model.spec).to("cpu")
                with rdBase.BlockLogs():
                    wanted = [
                        target(a.numpy(), c.numpy(), b.numpy(), model.spec, args.kind)
                        for a, c, b in zip(hard.atoms, hard.charges, hard.bonds)
                    ]
                mask = torch.as_tensor(np.stack(wanted), device="cuda")[:, i, j]
                counts["positive_graphs"] += int(mask.any(1).sum())
                counts["missing_edges"] += int((mask & ~keep).sum())
            counts[label] += len(z)
            x.append(data[keep])
            y.append(mask[keep])
    return torch.cat(x), torch.cat(y), counts


def main(args, cfg):
    model, head = models(cfg)
    tail = assemble(args, model, head)
    torch.manual_seed(args.seed)
    layer = (LoopAttention if args.kind == "loop" else LocalOrderAttention)(
        model.spec
    ).cuda()
    if args.saved:
        layer.load_state_dict(torch.load(args.saved, weights_only=True))
        write_json(
            args.output / (args.kind + "-sha.json"),
            {"sha256": file_sha256(args.saved)},
        )
    else:
        x, y, counts = cache(args, model, tail, layer)
        pos, neg = y.nonzero().flatten(), (~y).nonzero().flatten()
        counts.update(
            {
                "positive_edges": len(pos),
                "negative_edges": len(neg),
                "parameters": sum(p.numel() for p in layer.parameters()),
            }
        )
        opt = torch.optim.AdamW(layer.parameters(), lr=0.002, weight_decay=0.0001)
        for step in range(1, args.steps + 1):
            idx = torch.cat(
                [
                    v[torch.randint(len(v), (k,), device="cuda")]
                    for v, k in ((pos, 128), (neg, 896))
                ]
            )
            opt.zero_grad(set_to_none=True)
            energy = layer.net(x[idx]).flatten()
            loss = F.binary_cross_entropy_with_logits(energy, y[idx].float())
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                layer.parameters(), 1, error_if_nonfinite=True
            )
            opt.step()
            if step % 250 == 0:
                print(step, loss.item(), flush=True)
        torch.save(layer.state_dict(), args.output / (args.kind + ".pt"))
        write_json(args.output / "training.json", dict(**counts, last_loss=loss.item()))
    layer.eval().requires_grad_(False)

    def outputs(z, raw):
        base = tail(raw)
        yield "compete", base
        data, mass = layer.features(base)
        for v in args.offsets:
            yield f"{args.kind}{v}", layer.from_features(base, data, mass, v)

    for which in args.sets:
        evaluate(cfg, model, outputs, args.output, args.count, args.seed + 5000, which)


def extra(p):
    sequence_args(p)
    p.add_argument("--kind", choices=("loop", "amide"), default="loop")
    p.add_argument("--bank", type=Path)
    p.add_argument("--train", type=int, default=8192)
    p.add_argument("--steps", type=int, default=2500)
    p.add_argument("--saved", type=Path)
    p.add_argument("--offsets", type=float, nargs="+", default=[0.0, 2.0, 4.0, 6.0])


if __name__ == "__main__":
    entry(main, extra)

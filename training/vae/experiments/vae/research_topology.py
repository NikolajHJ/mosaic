"""Exploratory weak-edge supervision. Ring-size preference is training-only.

An uncommon ring can be legitimate. Test a removal only on prior examples.
Require reduced excess, retained aromatic/amide motifs, readable validity and
retention of the number of five- and six-membered rings. Real examples protect
the current reconstruction. Inference is the same learned competing-label head.
"""

from collections import Counter
from pathlib import Path

import numpy as np
import torch
from experiments.vae.research_panel import AMIDE, entry, evaluate, models, write_json
from experiments.vae.research_sequence import assemble
from experiments.vae.research_sequence import extra as seq_args
from latentmol.chemistry import _label_molecule, inspect_graph
from latentmol.models.competing_bond_head import CompetingBondHead
from latentmol.representation import DecoderOutput
from rdkit import Chem, rdBase
from rdkit.Chem.rdMolDescriptors import CalcNumAromaticRings


def measures(m):
    sizes = [len(r) for r in m.GetRingInfo().AtomRings()]
    return (
        sum(n == 3 or n >= 9 for n in sizes),
        sum(n in (5, 6) for n in sizes),
        CalcNumAromaticRings(m),
        m.HasSubstructMatch(AMIDE),
    )


def target(a, c, b, logits, spec):
    slots = np.flatnonzero(a)
    if not inspect_graph(a, c, b, spec).smiles:
        return b
    mol = _label_molecule(a, c, b[np.ix_(slots, slots)], spec, slots)
    Chem.SanitizeMol(mol)
    old = measures(mol)
    edges = set()
    for ring in mol.GetRingInfo().BondRings():
        if len(ring) != 3 and len(ring) < 9:
            continue
        for k in ring:
            edge = mol.GetBondWithIdx(k)
            if edge.GetBondType() == Chem.BondType.SINGLE:
                i, j = slots[edge.GetBeginAtomIdx()], slots[edge.GetEndAtomIdx()]
                edges.add((float(logits[i, j, b[i, j]] - logits[i, j, 0]), i, j))
    for _, i, j in sorted(edges)[:4]:
        t = b.copy()
        t[i, j] = t[j, i] = 0
        smi = inspect_graph(a, c, t, spec).smiles
        m = Chem.MolFromSmiles(smi) if smi else None
        if m is None:
            continue
        new = measures(m)
        if new[0] < old[0] and all(x >= y for x, y in zip(new[1:], old[1:])):
            return t
    return b


@torch.no_grad()
def examples(args, model, tail):
    bank = torch.load(args.bank, weights_only=True, map_location="cpu")
    rng = torch.Generator().manual_seed(args.seed)
    values = []
    groups = []
    for name, points in (
        ("prior", torch.randn(args.train, model.config.latent, generator=rng)),
        ("real", torch.stack([x[0] for x in bank["groups"]["real"]])),
    ):
        for z in points.split(16):
            x = tail(model.decode(z.cuda()))
            h = x.harden(model.spec).to("cpu")
            ts = []
            with rdBase.BlockLogs():
                for a, c, b, r in zip(h.atoms, h.charges, h.bonds, x.bonds.cpu()):
                    y = (
                        target(a.numpy(), c.numpy(), b.numpy(), r.numpy(), model.spec)
                        if name == "prior"
                        else b.numpy()
                    )
                    groups.append("remove" if (y != b.numpy()).any() else name)
                    ts.append(y)
            values.append(
                (
                    x.atoms,
                    x.charges,
                    x.bonds,
                    torch.tensor(np.stack(ts), device="cuda", dtype=torch.long),
                )
            )
    return [torch.cat(v) for v in zip(*values)], groups


def main(args, cfg):
    model, head = models(cfg)
    tail = assemble(args, model, head)
    torch.manual_seed(args.seed)
    layer = CompetingBondHead(model.spec).cuda()
    data, groups = examples(args, model, tail)
    schedule = {"remove": 8, "prior": 4, "real": 4}
    strata = {
        k: torch.as_tensor(np.where(np.array(groups) == k)[0], device="cuda")
        for k in schedule
    }
    opt = torch.optim.AdamW(layer.parameters(), lr=0.002, weight_decay=0.0001)
    for step in range(args.steps):
        ix = torch.cat(
            [
                v[torch.randint(len(v), (schedule[k],), device="cuda")]
                for k, v in strata.items()
            ]
        )
        a, c, b, t = [v[ix] for v in data]
        opt.zero_grad(set_to_none=True)
        loss = layer.supervision(DecoderOutput(a, c, b), t)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(layer.parameters(), 1, error_if_nonfinite=True)
        opt.step()
    torch.save(layer.state_dict(), args.output / "topology.pt")
    write_json(
        args.output / "training.json",
        {"batch": schedule, "counts": Counter(groups), "loss": loss.item()},
    )
    layer.eval().requires_grad_(False)

    def outputs(z, raw):
        x = tail(raw)
        yield "AAA", x
        for k in range(1, 4):
            x = layer(x)
            yield f"remove{k}", x
        yield "remove3A", tail.layers["a"](x)

    for which in args.sets:
        evaluate(cfg, model, outputs, args.output, args.count, args.seed + 5000, which)


def extra(p):
    seq_args(p)
    p.add_argument("--bank", type=Path, required=True)
    p.add_argument("--steps", type=int, default=2500)
    p.add_argument("--train", type=int, default=8192)


if __name__ == "__main__":
    entry(main, extra)

"""Controlled capacity-label ablation for differentiable bridge attention."""

from pathlib import Path

import numpy as np
import torch
from experiments.vae.research_compete import samples
from experiments.vae.research_panel import (
    CORRECTION,
    entry,
    evaluate,
    models,
    write_json,
)
from latentmol.chemistry import _label_molecule
from latentmol.models.bridge_attention import BridgeAttention
from latentmol.models.recurrent_bond_gate import BondRiskGate
from latentmol.models.recycled_bonds import RecycledBonds
from latentmol.representation import DecoderOutput
from rdkit import Chem, rdBase


def labels(spec, atoms, charges, bonds, target):
    """Derive hydrogen presence from native slots, only on sanitizable graphs.

    The bridge label is restricted to an already verified bond-addition-only
    repair. Graphs requiring some other edit have the no-update label.
    """
    live = np.flatnonzero(atoms)
    h = np.full_like(atoms, -1, dtype=np.float32)
    added = np.zeros_like(bonds, dtype=np.float32)
    mol = _label_molecule(atoms, charges, bonds[np.ix_(live, live)], spec, live)
    try:
        with rdBase.BlockLogs():
            Chem.SanitizeMol(mol)
    except (RuntimeError, ValueError):
        return h, added
    for pos, node in zip(live, mol.GetAtoms(), strict=True):
        h[pos] = float(node.GetTotalNumHs() > 0)
    changes = bonds != target
    if len(Chem.GetMolFrags(mol)) > 1 and np.all(
        (bonds[changes] == 0) & (target[changes] == spec.bond_names.index("SINGLE"))
    ):
        added[changes] = 1
    return h, added


def fit(model, head, args):
    data = torch.load(args.bank, weights_only=True)
    assert data["correction"] == CORRECTION
    xs, _ = samples(model, head, data, args.limit)
    obs = DecoderOutput(*xs[:3]).harden(model.spec).to("cpu")
    targets = xs[3].cpu()
    labs = [
        labels(model.spec, *[v.numpy() for v in row])
        for row in zip(obs.atoms, obs.charges, obs.bonds, targets)
    ]
    h, moves = [torch.from_numpy(np.stack(v)).cuda() for v in zip(*labs)]
    mask = moves.flatten(1).any(-1)
    pools = [(mask == i).nonzero().ravel() for i in (True, False)]
    result = {}
    for name, strength in (("b", 1.0), ("n", 0.0)):
        torch.manual_seed(args.seed)
        layer = BridgeAttention(model.spec).cuda()
        opt = torch.optim.AdamW(layer.parameters(), lr=0.003, weight_decay=0.0001)
        gen = torch.Generator(device="cuda").manual_seed(args.seed + 1)
        for step in range(1, args.steps + 1):
            ids = torch.cat(
                [
                    pool[torch.randint(len(pool), (n,), generator=gen, device="cuda")]
                    for pool, n in zip(pools, (6, 10))
                ]
            )
            opt.zero_grad(set_to_none=True)
            loss = layer.objective(
                DecoderOutput(*(x[ids] for x in xs[:3])), moves[ids], h[ids], strength
            )
            if not loss.isfinite():
                raise FloatingPointError("Nonfinite bridge objective")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                layer.parameters(), 1, error_if_nonfinite=True
            )
            opt.step()
        print(name, step, loss.item(), flush=True)
        torch.save(layer.state_dict(), args.output / f"{name}.pt")
        result[name] = layer
    write_json(
        args.output / "training.json",
        {
            "verified_bridges": len(pools[0]),
            "unchanged": len(pools[1]),
            "hydrogen_labels": int((h >= 0).sum()),
            "parameters": sum(p.numel() for p in layer.parameters()),
        },
    )
    return result


def main(args, cfg):
    model, head = models(cfg)
    layers = fit(model, head, args)
    layers["g"] = head
    gate = BondRiskGate(model.spec)
    gate.load_state_dict(torch.load(args.gate, weights_only=True, map_location="cpu"))
    tail = RecycledBonds(layers, gate).cuda().eval().requires_grad_(False)

    def outputs(z, raw):
        yield from tail.matched(raw, args.sequences)

    for which in ("prior", "recon"):
        evaluate(cfg, model, outputs, args.output, args.count, args.seed + 4000, which)


def extra(p):
    p.add_argument("--gate", type=Path, required=True)
    p.add_argument("--bank", type=Path, required=True)
    p.add_argument("--steps", type=int, default=1500)
    p.add_argument("--limit", type=int, default=2048)
    p.add_argument(
        "--sequences",
        nargs="+",
        default=["ggg", "B", "N", "Bggg", "Nggg", "gggB", "gggN", "BgggB"],
    )


if __name__ == "__main__":
    entry(main, extra)

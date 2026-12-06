"""Learn recurrent correction strength using offline validity labels only."""

from pathlib import Path

import torch
from experiments.vae.research_panel import (
    CORRECTION,
    entry,
    evaluate,
    models,
    write_json,
)
from latentmol.chemistry import inspect_graph
from latentmol.models.recurrent_bond_gate import BondRiskGate
from torch.nn import functional as F


@torch.no_grad()
def observations(model, head, gate, groups, limit):
    z = torch.stack(
        [
            item[0]
            for key in ("repair", "aromatic", "amide", "valid", "real")
            for item in groups[key][:limit]
        ]
    )
    xs, ys = [], []
    for buf in z.split(16):
        raw = model.decode(buf.cuda())
        for _ in range(3):
            raw = head(raw)
            xs.append(gate.features(raw))
            h = raw.harden(model.spec).to("cpu")
            for a, c, b in zip(h.atoms, h.charges, h.bonds):
                ys.append(
                    float(
                        inspect_graph(
                            a.numpy(), c.numpy(), b.numpy(), model.spec
                        ).smiles
                        is None
                    )
                )
    return torch.cat(xs), torch.tensor(ys, device="cuda")


def fit(model, head, gate, args):
    data = torch.load(args.bank, weights_only=True)
    if data["correction"] != CORRECTION:
        raise ValueError("Wrong parent for the training bank")
    x, y = observations(model, head, gate, data["groups"], args.limit)
    opt = torch.optim.AdamW(gate.parameters(), lr=0.002, weight_decay=0.001)
    gen = torch.Generator(device="cuda").manual_seed(args.seed + 1)
    pools = [(y == i).nonzero().ravel() for i in (1.0, 0.0)]
    for step in range(args.steps):
        idx = torch.cat(
            [
                pool[torch.randint(len(pool), (n,), device="cuda", generator=gen)]
                for pool, n in zip(pools, (32, 96))
            ]
        )
        opt.zero_grad(set_to_none=True)
        loss = F.binary_cross_entropy_with_logits(gate(x[idx]), y[idx])
        if not loss.isfinite():
            raise FloatingPointError("Gate objective")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(gate.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
    torch.save(gate.state_dict(), args.output / "gate.pt")
    write_json(
        args.output / "training.json",
        {
            "points": len(y),
            "positive": int(y.sum()),
            "steps": args.steps,
            "parameters": sum(p.numel() for p in gate.parameters()),
            "last_loss": loss.item(),
        },
    )


def main(args, cfg):
    model, head = models(cfg)
    torch.manual_seed(args.seed)
    gate = BondRiskGate(model.spec).cuda()
    if args.saved:
        gate.load_state_dict(torch.load(args.saved, weights_only=True))
    else:
        fit(model, head, gate, args)
    gate.eval().requires_grad_(False)

    def outputs(z, raw):
        first = head(raw)
        yield "global", first
        second = head(first)
        yield "global2", second
        for offset in args.offsets:
            y = first
            for step in range(2, max(args.passes) + 1):
                y = gate.step(y, second if step == 2 else head(y), offset)
                if step in args.passes:
                    yield f"gate{step}_{offset}", y

    for which in ("prior", "recon"):
        evaluate(cfg, model, outputs, args.output, args.count, args.seed + 2000, which)


def extra(p):
    p.add_argument("--saved", type=Path)
    p.add_argument("--bank", type=Path)
    p.add_argument("--limit", type=int, default=1024)
    p.add_argument("--steps", type=int, default=1500)
    p.add_argument("--passes", type=int, nargs="+", default=[2, 4])
    p.add_argument("--offsets", type=float, nargs="+", default=[0.0, -2.0])


if __name__ == "__main__":
    entry(main, extra)

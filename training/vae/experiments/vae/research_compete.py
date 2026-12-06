"""Train a shared bond attention layer with a no-change logit and one pool of mass."""

from pathlib import Path

import torch
from experiments.vae.research_panel import (
    CORRECTION,
    entry,
    evaluate,
    models,
    write_json,
)
from latentmol.models.competing_bond_head import CompetingBondHead
from latentmol.representation import DecoderOutput


@torch.no_grad()
def samples(model, head, data, limit):
    """Cache only training examples whose predictions still match the teacher input."""
    xs = []
    ranges = {}
    start = 0
    for name, rows in data["groups"].items():
        rows = rows[:limit]
        for j in range(0, len(rows), 16):
            z, t, b, a, c = (torch.stack(x).cuda() for x in zip(*rows[j : j + 16]))
            ref = head(model.decode(z))
            out = ref.harden(model.spec)
            stable = (
                (out.atoms == a).all(1)
                & (out.charges == c).all(1)
                & (out.bonds == b).flatten(1).all(1)
            )
            xs.append(
                [
                    v[stable]
                    for v in [
                        ref.atoms,
                        ref.charges,
                        ref.symmetric_bond_logits,
                        t.long(),
                    ]
                ]
            )
        end = sum(len(entry[0]) for entry in xs)
        ranges[name] = (start, end)
        start = end
    return [torch.cat(v) for v in zip(*xs)], ranges


def fit(args, model, head, layer, *, context=None):
    data = torch.load(args.bank, weights_only=True)
    if data["correction"] != CORRECTION or data.get("context") != context:
        raise ValueError("The training bank belongs to a different model or prior")
    xs, ranges = samples(model, head, data, args.limit)
    opt = torch.optim.AdamW(layer.parameters(), lr=0.002, weight_decay=0.0001)
    gen = torch.Generator(device="cuda").manual_seed(args.seed + 1)
    schedule = {"repair": 6, "valid": 4, "aromatic": 2, "amide": 1, "real": 3}
    for step in range(1, args.steps + 1):
        ids = torch.cat(
            [
                torch.randint(*ranges[k], (n,), generator=gen, device="cuda")
                for k, n in schedule.items()
            ]
        )
        a, c, b, t = [v[ids] for v in xs]
        opt.zero_grad(set_to_none=True)
        loss = layer.supervision(DecoderOutput(a, c, b), t)
        if not loss.isfinite():
            raise FloatingPointError("Nonfinite training loss")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(layer.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        if step % 250 == 0:
            print(step, loss.item(), flush=True)
    torch.save(layer.state_dict(), args.output / "compete.pt")
    write_json(
        args.output / "training.json",
        {
            "batch": schedule,
            "points": {k: v - u for k, (u, v) in ranges.items()},
            "parameters": sum(p.numel() for p in layer.parameters()),
            "last_loss": loss.item(),
        },
    )


def main(args, cfg):
    model, head = models(cfg)
    torch.manual_seed(args.seed)
    layer = CompetingBondHead(model.spec).cuda()
    if args.saved:
        layer.load_state_dict(torch.load(args.saved, weights_only=True))
    else:
        fit(args, model, head, layer)
    layer.eval().requires_grad_(False)

    def outputs(z, raw):
        first = head(raw)
        yield "global", first
        for scale in args.scales:
            y = first
            for i in range(1, max(args.passes) + 1):
                y = layer(y, scale=scale)
                if i in args.passes:
                    yield f"compete{i}_{scale}", y

    for which in ("prior", "recon"):
        evaluate(cfg, model, outputs, args.output, args.count, args.seed + 3000, which)


def extra(p):
    p.add_argument("--saved", type=Path)
    p.add_argument("--bank", type=Path)
    p.add_argument("--steps", type=int, default=2000)
    p.add_argument("--limit", type=int, default=4096)
    p.add_argument("--scales", type=float, nargs="+", default=[4.0, 8.0])
    p.add_argument("--passes", type=int, nargs="+", default=[1, 3])


if __name__ == "__main__":
    entry(main, extra)

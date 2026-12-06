"""Train one more shared graph-wide residual for a declared, shifted Gaussian prior."""

from pathlib import Path

import torch
from experiments.vae.research_compete import fit
from experiments.vae.research_panel import (
    entry,
    evaluate,
    file_sha256,
    models,
    write_json,
)
from experiments.vae.research_residual import bank
from experiments.vae.research_sequence import assemble
from experiments.vae.research_sequence import extra as seq_args
from latentmol.models.competing_bond_head import CompetingBondHead


def main(args, cfg):
    model, head = models(cfg)
    if args.sequences != ["AAA"] or args.scale <= 0 or min(args.passes) < 1:
        raise ValueError(
            "Require a positive scale and pass count and the frozen AAA schedule"
        )
    tail = assemble(args, model, head)
    context = {
        "origin": file_sha256(args.origin),
        "scale": args.scale,
        "schedule": "AAA",
        "compete": file_sha256(args.compete),
    }
    mu = torch.load(args.origin, weights_only=True, map_location="cpu").float()
    write_json(args.output / "context.json", context)
    torch.manual_seed(args.seed)
    layer = CompetingBondHead(model.spec).cuda()
    if args.saved:
        layer.load_state_dict(torch.load(args.saved, weights_only=True))
    else:
        if not args.bank:
            bank(
                model,
                tail,
                cfg,
                args.output,
                args.seed,
                args.train,
                transform=lambda z: mu + args.scale * z,
                context=context,
            )
            args.bank = args.output / "bank.pt"
        fit(args, model, tail, layer, context=context)
    mu = mu.cuda()
    layer.eval().requires_grad_(False)
    for which in args.sets:

        def outputs(z, raw, which=which):
            x = tail(raw)
            yield "standard", x
            if which == "prior":
                x = tail(model.decode(mu + args.scale * z))
                yield "shifted", x
            for k in range(max(args.passes)):
                x = layer(x)
                if k + 1 in args.passes:
                    yield "specialist" + str(k + 1), x

        evaluate(cfg, model, outputs, args.output, args.count, args.seed + 6000, which)


def extra(p):
    seq_args(p)
    p.add_argument("--origin", type=Path, required=True)
    p.add_argument("--scale", type=float, required=True)
    p.add_argument("--bank", type=Path)
    p.add_argument("--saved", type=Path)
    p.add_argument("--steps", type=int, default=2500)
    p.add_argument("--passes", type=int, nargs="+", default=[1, 3])
    p.add_argument("--train", type=int, default=24576)
    p.add_argument("--limit", type=int, default=4096)


if __name__ == "__main__":
    entry(main, extra)

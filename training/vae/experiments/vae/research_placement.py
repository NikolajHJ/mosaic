"""Matched development-only comparison of motif and selective attention placement."""

from experiments.vae.research_panel import entry, evaluate, models, write_json
from experiments.vae.research_refine import build, extra
from experiments.vae.research_sequence import assemble
from latentmol.models.loop_attention import ParallelPreferences, Preference


def main(args, cfg):
    if args.sets != ["prior", "recon"]:
        raise ValueError("Use only development data for recipe selection")
    model, g = models(cfg)
    base = assemble(args, model, g)
    layers, sha = build(model.spec, args)
    write_json(args.output / "extras.json", sha)
    for layer in layers.values():
        layer.cuda().eval().requires_grad_(False)
    s = layers["selective"]
    a = base.layers["a"]
    both = layers["parallel"]

    def softer(v, w):
        return ParallelPreferences(
            Preference(layers["loop"].layer, v), Preference(layers["amide"].layer, w)
        )

    def outputs(z, raw):
        y = base(raw)
        yield "AAA", y
        early = a(both(y))
        yield "MAS", s(early)
        yield "MASS", s(s(early))
        y1 = s(y)
        y2 = s(y1)
        for num, x in [(1, y1), (2, y2)]:
            mid = softer(4.6, 5.0)(x)
            yield str(num) + "mid", mid
            mid = a(mid)
            yield str(num) + "A", mid
            yield str(num) + "AS", s(mid)
        if "special" in layers:
            yield "1L", layers["special"](softer(4.6, 5.0)(y1))

    for split in args.sets:
        evaluate(
            cfg,
            model,
            outputs,
            args.output,
            args.count,
            args.seed,
            split,
            audit=args.audit and split == "prior",
        )


if __name__ == "__main__":
    entry(main, extra)

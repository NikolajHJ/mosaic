"""Evaluate successive passes of one shared graph-aware layer without fitting."""

from experiments.vae.research_panel import entry, evaluate, models


def main(args, cfg):
    model, head = models(cfg)

    def outputs(z, raw):
        y = raw
        for i in range(1, max(args.passes) + 1):
            y = head(y)
            if i in args.passes:
                yield "pass" + str(i), y

    for which in ("prior", "recon"):
        evaluate(cfg, model, outputs, args.output, args.count, args.seed, which)


def extra(p):
    p.add_argument("--passes", type=int, nargs="+", default=[1, 2, 3, 4, 6])


if __name__ == "__main__":
    entry(main, extra)

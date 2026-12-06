"""Score a prespecified sequence of optional motif layers after the competing decoder."""

import json
import statistics
import time
from pathlib import Path

import torch
from experiments.vae.research_panel import (
    entry,
    evaluate,
    file_sha256,
    models,
    write_json,
)
from experiments.vae.research_quality import View, gradients, roundtrip
from experiments.vae.research_sequence import assemble
from experiments.vae.research_sequence import extra as seq_args
from latentmol.models.competing_bond_head import CompetingBondHead
from latentmol.models.loop_attention import (
    LocalOrderAttention,
    LoopAttention,
    ParallelPreferences,
    Preference,
)
from latentmol.models.selective_topology import SelectiveTopology
from latentmol.training.occupancy_monitor import _generated_roundtrip_metrics
from torch import nn


def build(spec, args):
    hashes = {}
    blocks = {}
    for name, path, cls, offset in (
        ("loop", args.loop, LoopAttention, args.loop_offset),
        ("amide", args.amide, LocalOrderAttention, args.amide_offset),
        ("special", args.special, CompetingBondHead, None),
        ("topology", args.topology, CompetingBondHead, None),
        ("selective", args.selective, SelectiveTopology, None),
    ):
        if path is None:
            continue
        hashes[name] = file_sha256(path)
        layer = cls(spec)
        layer.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
        blocks[name] = layer if offset is None else Preference(layer, offset)
    if {"loop", "amide"}.issubset(blocks):
        blocks["parallel"] = ParallelPreferences(blocks["loop"], blocks["amide"])
    return blocks, hashes


@torch.inference_mode()
def latency(model, tails, z):
    """Matched end-to-end forward timing. Excludes inspection and SMILES conversion."""
    durations = {k: [] for k in tails}
    for i in range(25):
        names = list(tails) if i % 2 else list(reversed(tails))
        for name in names:
            torch.cuda.synchronize()
            t = time.perf_counter()
            tails[name](model.decode(z))
            torch.cuda.synchronize()
            if i >= 5:
                durations[name].append(time.perf_counter() - t)
    return {
        "batch": len(z),
        "median_ms": {k: statistics.median(v) * 1000 for k, v in durations.items()},
        "tail_params": {
            k: sum(p.numel() for p in v.parameters()) for k, v in tails.items()
        },
    }


def main(args, cfg):
    model, head = models(cfg)
    if args.sequences != ["AAA"]:
        raise ValueError("Expected competing decoder")
    tail = assemble(args, model, head)
    blocks, hashes = build(model.spec, args)
    blocks["compete"] = tail.layers["a"]
    arm = (
        nn.Sequential(*(blocks[k] for k in args.order))
        .eval()
        .requires_grad_(False)
        .cuda()
    )
    candidate = nn.Sequential(tail, arm)
    hashes["a"] = file_sha256(args.compete)
    origin = 0
    if args.origin:
        hashes["origin"] = file_sha256(args.origin)
        origin = torch.load(args.origin, map_location="cuda", weights_only=True)
    context = {
        "order": args.order,
        "loop": args.loop_offset,
        "amide": args.amide_offset,
        "scale": args.scale,
        "hashes": hashes,
        "seed": args.seed,
        "points": args.count,
        "sets": args.sets,
        "reference_seed": args.reference_seed,
    }
    write_json(args.output / "context.json", context)
    if args.plan and json.loads(args.plan.read_text())["context"] != context:
        raise ValueError("Confirmation plan mismatch")
    for which in args.sets:

        def outputs(z, raw, which=which):
            if args.controls:
                yield "raw", raw
                yield "global", head(raw)
            base = tail(raw)
            yield "AAA", base
            if which == "prior" and (args.origin or args.scale != 1):
                base = tail(model.decode(origin + args.scale * z))
                yield "alternate", base
            for j, layer in enumerate(arm):
                base = layer(base)
                if args.prefixes and j < len(arm) - 1:
                    yield f"prefix{j + 1}", base
            yield "candidate", base

        exclude = (args.reference_seed, 50000) if which == "test" else None
        evaluate(
            cfg,
            model,
            outputs,
            args.output,
            args.count,
            args.seed,
            which,
            exclude=exclude,
            audit=args.audit and which == "prior",
        )
    if args.diagnostics:
        z = torch.randn(
            1024,
            model.config.latent,
            generator=torch.Generator().manual_seed(args.seed + 1),
        ).cuda()
        report = {
            "latency": latency(
                model,
                {
                    "raw": nn.Identity(),
                    "graph": head,
                    "AAA": tail,
                    "candidate": candidate,
                },
                z[:16],
            )
        }
        for name, net, points in [
            ("AAA", tail, z),
            ("candidate", candidate, origin + args.scale * z),
        ]:
            view = View(model, net, name)
            parents, reject = roundtrip(view, points)
            with torch.no_grad():
                r = _generated_roundtrip_metrics(
                    view, parents, "cuda", len(z), cycle_bins=True
                )
            report[name] = {
                "rejected": reject,
                "own": r,
                "gradients": gradients(view, points[:128], args.seed + 2),
            }
        write_json(args.output / "quality.json", report)


def extra(p):
    seq_args(p)
    p.add_argument("--loop", type=Path)
    p.add_argument("--amide", type=Path)
    p.add_argument("--special", type=Path)
    p.add_argument("--topology", type=Path)
    p.add_argument("--selective", type=Path)
    p.add_argument("--origin", type=Path)
    p.add_argument("--scale", type=float, default=1.0)
    p.add_argument("--order", nargs="*", default=[])
    p.add_argument("--loop-offset", type=float, default=0.0)
    p.add_argument("--amide-offset", type=float, default=0.0)
    p.add_argument("--reference-seed", type=int, default=26120691)
    p.add_argument("--plan", type=Path)
    p.add_argument("--prefixes", action="store_true")
    p.add_argument("--controls", action="store_true")
    p.add_argument("--audit", action="store_true")
    p.add_argument("--diagnostics", action="store_true")


if __name__ == "__main__":
    entry(main, extra)

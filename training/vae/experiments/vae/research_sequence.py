"""Probe fixed, differentiable schedules of a single decoder's learned graph layers."""

from pathlib import Path

import torch
from experiments.vae.research_panel import (
    entry,
    evaluate,
    file_sha256,
    models,
    write_json,
)
from latentmol.models.bridge_attention import BridgeAttention
from latentmol.models.competing_bond_head import CompetingBondHead
from latentmol.models.path_bond_head import PathBondHead
from latentmol.models.recurrent_bond_gate import BondRiskGate
from latentmol.models.recycled_bonds import RecycledBonds


def assemble(args, model, head):
    layers = {"g": head}
    hashes = {}
    for key, path, builder in [
        ("a", args.compete, CompetingBondHead),
        ("p", args.path, PathBondHead),
        ("b", args.bridge, BridgeAttention),
        ("gate", args.gate, BondRiskGate),
    ]:
        if path is None:
            continue
        layer = builder(model.spec)
        hashes[key] = file_sha256(path)
        layer.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        layers[key] = layer
    gate = layers.pop("gate", None)
    write_json(args.output / "weights.json", hashes)
    return (
        RecycledBonds(layers, gate, args.sequences[0], args.offset)
        .eval()
        .requires_grad_(False)
        .cuda()
    )


def main(args, cfg):
    model, head = models(cfg)
    tail = assemble(args, model, head)

    def outputs(z, raw):
        yield from tail.matched(raw, args.sequences)

    for which in args.sets:
        evaluate(cfg, model, outputs, args.output, args.count, args.seed, which)


def extra(p):
    p.add_argument("--gate", type=Path)
    p.add_argument("--compete", type=Path)
    p.add_argument("--path", type=Path)
    p.add_argument("--bridge", type=Path)
    p.add_argument("--sequences", nargs="+", required=True)
    p.add_argument(
        "--sets",
        nargs="+",
        choices=("prior", "recon", "test", "legacy"),
        default=["prior", "recon"],
    )
    p.add_argument("--offset", type=float, default=0.0)


if __name__ == "__main__":
    entry(main, extra)

"""Export a DBMol graph VAE to Mosaic's portable, differentiable inference format.

Run in the environment that supplied the original latentmol checkpoint.
Optimization with the resulting archive requires only PyTorch and Mosaic.
"""

import argparse
import hashlib
import json
from pathlib import Path

import torch
from latentmol.evaluation.evaluate import load_model
from latentmol.representation import HardGraphBatch


class Runtime(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.encoder = model.encoder
        self.decoder = model.decoder
        self.spec = model.spec

    def encode(self, atoms, charges, bonds):
        graph = HardGraphBatch(atoms, charges, bonds)
        if self.encoder.pooling == "canonical":
            # The caller has already converted the input to canonical SMILES order.
            return self.encoder(graph, from_canonical_cache=True)[0]
        return self.encoder(graph.to_relaxed(self.spec))[0]

    def decode(self, z):
        output = self.decoder(z)
        return output.atoms, output.symmetric_bond_logits


def create_runtime(checkpoint, head):
    if head == "base":
        model, _ = load_model(checkpoint, "cpu")
    else:
        from experiments.vae.portable import load_control, load_degree_decoder
        from latentmol.models.confirmed_tail import load_refinement

        model = load_control(checkpoint, "cpu")
        if head == "motifs-degree":
            model.decoder = load_degree_decoder(model, checkpoint.parent, "cpu")
        else:
            model.decoder = torch.nn.Sequential(
                model.decoder, load_refinement(model.spec, "motifs", checkpoint.parent)
            )
    return Runtime(model).eval().requires_grad_(False), model.config.latent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--head", choices=("base", "motifs", "motifs-degree"), default="base"
    )
    args = parser.parse_args()
    torch.set_float32_matmul_precision("highest")
    runtime, dims = create_runtime(args.checkpoint, args.head)
    spec = runtime.spec
    n = spec.max_nodes
    atoms = torch.ones((1, n), dtype=torch.long)
    charges = torch.full_like(atoms, spec.formal_charges.index(0))
    bonds = torch.zeros((1, n, n), dtype=torch.long)
    example = torch.zeros((1, dims))
    traced = torch.jit.trace_module(
        runtime, {"encode": (atoms, charges, bonds), "decode": (example,)}
    )
    metadata = {
        "format": "mosaic-graph-vae-v1",
        "latent_dim": dims,
        "max_nodes": n,
        "atomic_numbers": spec.atomic_numbers,
        "formal_charges": spec.formal_charges,
        "bond_names": spec.bond_names,
        "head": args.head,
        "source_sha256": hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
    }
    with args.output.open("xb") as stream:
        torch.jit.save(traced, stream, _extra_files={"vae.json": json.dumps(metadata)})


if __name__ == "__main__":
    main()

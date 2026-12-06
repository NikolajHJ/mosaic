"""Verify a saved Mosaic runtime against its eager source checkpoint."""

import argparse
import json
from pathlib import Path

import torch
from export import create_runtime
from latentmol.chemistry import encode_canonical_smiles
from latentmol.experiments import file_sha256


def verify(checkpoint, archive, head, smiles):
    eager, dims = create_runtime(checkpoint, head)
    extra = {"vae.json": ""}
    saved = torch.jit.load(str(archive), map_location="cpu", _extra_files=extra).eval()
    metadata = json.loads(extra["vae.json"])
    if metadata["head"] != head or metadata["source_sha256"] != file_sha256(checkpoint):
        raise ValueError(
            "The runtime receipt differs from the requested source or head"
        )
    rng = torch.Generator().manual_seed(613)
    points = [torch.randn((1, dims), generator=rng) for _ in range(4)]
    for text in smiles:
        labels = encode_canonical_smiles(text, eager.spec)
        graph = tuple(
            torch.as_tensor(labels[field], dtype=torch.long)[None]
            for field in ("atom_types", "charges", "bond_types")
        )
        with torch.no_grad():
            center = eager.encode(*graph)
            torch.testing.assert_close(
                saved.encode(*graph), center, rtol=2e-5, atol=2e-6
            )
            points.extend(
                [center, center + 0.1 * torch.randn(center.shape, generator=rng)]
            )
    for point in points:
        z, replay = (point.detach().clone().requires_grad_() for _ in range(2))
        expect = eager.decode(z)
        actual = saved.decode(replay)
        for lhs, rhs in zip(expect, actual, strict=True):
            torch.testing.assert_close(lhs, rhs, rtol=2e-5, atol=2e-6)
            if not torch.equal(lhs.argmax(-1), rhs.argmax(-1)):
                raise ValueError("The exported labels differ")
        # Probe both probability fields. A sum of softmax probabilities would
        # give a zero gradient regardless of whether the export is attached.
        directions = [torch.randn(t.shape, generator=rng) for t in expect]

        def loss(values):
            return sum(
                (value.softmax(-1) * d).sum()
                for value, d in zip(values, directions, strict=True)
            )

        (lhs,) = torch.autograd.grad(loss(expect), z)
        (rhs,) = torch.autograd.grad(loss(actual), replay)
        torch.testing.assert_close(lhs, rhs, rtol=3e-4, atol=3e-5)
        if not (torch.isfinite(rhs).all() and rhs.norm() > 0):
            raise FloatingPointError("The exported probability gradient is unusable")
    return {
        "head": head,
        "archive_sha256": file_sha256(archive),
        "encoded_inputs": len(smiles),
        "decode_and_gradient_inputs": len(points),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "archive", "config", "receipt"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--head", choices=("motifs", "motifs-degree"), required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    smiles = [r["smiles"] for r in json.loads(args.config.read_text())["starts"]]
    result = verify(args.checkpoint, args.archive, args.head, smiles)
    with args.receipt.open("x", encoding="utf-8") as file:
        json.dump(result, file, indent=2)
        file.write("\n")
    print(json.dumps(result))

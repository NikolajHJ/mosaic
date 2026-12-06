"""Pinned experimental bond tails for the update-650422 coordinated decoder."""

import hashlib
from pathlib import Path

import torch

from ..representation import DecoderOutput, GraphSpec
from .bond_attention_correction import BondCorrection
from .bridge_attention import BridgeAttention
from .competing_bond_head import CompetingBondHead
from .loop_attention import (
    LocalOrderAttention,
    LoopAttention,
    ParallelPreferences,
    Preference,
)
from .recurrent_bond_gate import BondRiskGate
from .recycled_bonds import RecycledBonds
from .selective_topology import SelectiveTopology

CENTER_SHA = "e8c1e0f5c142f2acc22e1624e72729f754e13c67cfb710aeb201f405d3591108"


def _frozen(path, expected):
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != expected:
            raise ValueError(f"Wrong frozen refinement at {path}")
        f.seek(0)
        return torch.load(f, map_location="cpu", weights_only=True)


def sampling_center(directory, device="cpu"):
    """Optional shift for generation only. Never shift a posterior mean."""
    return _frozen(Path(directory) / "sampling-center.pt", CENTER_SHA).to(device)


# The first comparison and the later motif test used disjoint test panels.
SCHEDULES = {"graph": "", "competition": "AAA", "gated": "Bggggg", "motifs": "AAAMASS"}
WEIGHTS = {
    "loop": (
        "loop-2500.pt",
        "f3e603767e1c18ab1f499db5b0f26d3ec152e334464cbbe6961a4f3d6628417c",
        LoopAttention,
    ),
    "amide": (
        "amide-2500.pt",
        "2bf272b5aae7462ba6923f9ace34a757bf28368285818709607f0fdf55533f9e",
        LocalOrderAttention,
    ),
    "s": (
        "topology-2500.pt",
        "59c9c7848532ecea3504bbc41a84b19fc5324f0192ace41c49e950b43cbc3cdc",
        SelectiveTopology,
    ),
    "g": (
        "graph-3000.pt",
        "a15a26d33b1066e65d102ed9d22cd3f73c7ed7104a3f316551a9cd473652f83f",
        BondCorrection,
    ),
    "a": (
        "compete-2500.pt",
        "d5d4f453e572c56c876b4a6176959b365378f33d5fcef8f3a04d72a4d8463013",
        CompetingBondHead,
    ),
    "b": (
        "bridge-400.pt",
        "7e48402daa925686ad76cd182eebaa1356ccec338f4d49b0c372f122e8427c5c",
        BridgeAttention,
    ),
    "gate": (
        "risk-2500.pt",
        "f4fcd0bb3edbcebaac8b7cee276fb75a130bb582f65a7f3f897d6c16d2b841f5",
        BondRiskGate,
    ),
}


class FrozenRefinement(RecycledBonds):
    """Retain the confirmation precision at the public inference boundary."""

    def forward(self, raw):
        with torch.autocast(device_type=raw.atoms.device.type, enabled=False):
            inputs = DecoderOutput(
                raw.atoms.float(), raw.charges.float(), raw.bonds.float()
            )
            return super().forward(inputs)


def load_refinement(spec, kind, directory, device="cpu"):
    """Load a frozen differentiable tail. Pair only with the verified base model."""
    if spec != GraphSpec():
        raise ValueError(
            "Expected the ordered update-650422 vocabulary and slot capacity"
        )
    sequence = SCHEDULES[kind]
    keys = {"g", *sequence.lower()}
    if "m" in keys:
        keys.remove("m")
        keys.update(("loop", "amide"))
    if any(k.islower() for k in sequence):
        keys.add("gate")
    layers = {}
    for key in sorted(keys):
        name, sha, builder = WEIGHTS[key]
        path = Path(directory) / name
        weights = _frozen(path, sha)
        layer = builder(spec)
        layer.load_state_dict(weights, strict=True)
        layers[key] = layer
    gate = layers.pop("gate", None)
    if "loop" in layers:
        layers["m"] = ParallelPreferences(
            Preference(layers.pop("loop"), 4.0), Preference(layers.pop("amide"), 4.4)
        )
    return (
        FrozenRefinement(layers, gate, sequence).to(device).eval().requires_grad_(False)
    )

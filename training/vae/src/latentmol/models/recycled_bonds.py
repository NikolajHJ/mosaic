"""One decoder's continuous output layers. No graph checker is used here."""

from torch import nn


class RecycledBonds(nn.Module):
    """Apply the graph correction once and optionally recycle trained residuals.

    Each lower-case letter is one soft-gated pass. Upper-case letters
    apply the corresponding residual unconditionally for ablation.
    g: global correction, a: competing edits, p: path correction.
    Weights are shared across passes. No classifier sees a hard graph.
    """

    def __init__(self, layers, gate, sequence="", offset=0.0):
        super().__init__()
        if "g" not in layers or any(s.lower() not in layers for s in sequence):
            raise ValueError("Missing layer for requested sequence")
        if gate is None and any(s.islower() for s in sequence):
            raise ValueError("Missing soft gate")
        self.layers = nn.ModuleDict(layers)
        self.gate = gate
        self.sequence = sequence
        self.offset = offset

    def step(self, x, key):
        proposal = self.layers[key.lower()](x)
        return self.gate.step(x, proposal, self.offset) if key.islower() else proposal

    def forward(self, raw):
        x = self.layers["g"](raw)
        for s in self.sequence:
            x = self.step(x, s)
        return x

    def matched(self, raw, sequences):
        """Share identical prefix computations only in evaluation."""
        cache = {"": self.layers["g"](raw)}
        yield "global", cache[""]
        for name in sequences:
            for j, s in enumerate(name):
                if name[: j + 1] not in cache:
                    cache[name[: j + 1]] = self.step(cache[name[:j]], s)
            yield name, cache[name]

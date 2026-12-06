"""Diagnose disconnection regressions without interpreting a missing SMILES as a cut."""

from collections import Counter

import torch
from experiments.vae.research_panel import entry, models, write_json
from experiments.vae.research_refine import build, extra
from experiments.vae.research_sequence import assemble


def connected(adj, live):
    if not live:
        return False
    seen = {min(live)}
    todo = list(seen)
    while todo:
        for node in adj[todo.pop()]:
            if node not in seen:
                seen.add(node)
                todo.append(node)
    return seen == live


def diagnose(atoms, x, y, total):
    live = {i for i, v in enumerate(atoms) if v}

    def neighbors(m):
        return {i: set(m[i].nonzero()[0]) & live for i in live}

    old, new = neighbors(x), neighbors(y)
    total["attempts"] += 1
    if not connected(old, live):
        return
    total["connected_before"] += 1
    cuts = [(i, j) for i in live for j in old[i] - new[i] if i < j]
    total["multiple_cuts"] += int(len(cuts) > 1)
    total["cuts"] += len(cuts)
    if connected(new, live):
        return
    total["new_disconnected"] += 1
    for i, j in cuts:
        old[i].remove(j)
        old[j].remove(i)
        was_bridge = not connected(old, live)
        old[i].add(j)
        old[j].add(i)
        if was_bridge:
            total["lost_original_bridge"] += 1
            return
    total["coincident_cuts"] += 1


@torch.inference_mode()
def main(args, cfg):
    base, g = models(cfg)
    tail = assemble(args, base, g)
    layers, hashes = build(base.spec, args)
    if hashes["selective"] != hashes["topology"]:
        raise ValueError("Identical learned weights required")
    result = {}
    z = torch.randn(
        args.count,
        base.config.latent,
        generator=torch.Generator().manual_seed(args.seed),
    )
    for points in z.split(16):
        x = tail(base.decode(points.cuda()))
        raw = x.harden(base.spec).to("cpu")
        for name in ("topology", "selective"):
            layer = layers[name].cuda().eval()
            y = layer(x).harden(base.spec).to("cpu")
            assert torch.equal(raw.atoms, y.atoms)
            counts = result.setdefault(name, Counter())
            for a, b, c in zip(raw.atoms.numpy(), raw.bonds.numpy(), y.bonds.numpy()):
                diagnose(a, b, c, counts)
    write_json(args.output / "cuts.json", {"counts": result, "weights": hashes})


if __name__ == "__main__":
    entry(main, extra)

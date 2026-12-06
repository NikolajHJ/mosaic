"""Measure the extent of one fixed argmax graph near the corrected JQ1 encoding."""

import json
import os
from pathlib import Path
import sys

import numpy as np
import torch
from latentmol.chemistry import encode_smiles
from latentmol.representation import HardGraphBatch
from latentmol.evaluation.evaluate import load_model
from .argmax_blend import read_state, decode, write_json, file_sha256
from .trajectory import _observe, check_model


def run(out, checkpoint, manifest, panel):
    torch.set_num_threads(2)
    model, _ = load_model(checkpoint, "cpu")
    model.eval().requires_grad_(False)
    ref = read_state(out.parent / "20261204-base-gap-01" / "base-17" / "contract.json")
    assert file_sha256(checkpoint) == ref["checkpoint"]
    check_model(model, ref["vae"])
    items = {
        t["name"]: r
        for r in read_state(panel)
        for t in r["labels"]
        if t.get("name", "").startswith("JQ1")
    }
    recon = out / "reconstruction" / "scores.jsonl"
    data = {r["id"]: r for r in map(json.loads, recon.read_bytes().splitlines())}
    a, b = (data[items[k]["id"]] for k in ("JQ1", "JQ1-inverted"))
    assert a["target"] == b["target"] and a["exact_z"] == b["exact_z"]
    r = encode_smiles(items["JQ1"]["smiles"], model.spec)
    hard = HardGraphBatch(
        *(torch.from_numpy(r[k])[None].long() for k in ("atom_types", "charges", "bond_types"))
    )
    active = hard.atoms[0] != 0
    mu, _ = model.encode(hard.to_relaxed(model.spec))
    z = mu.flatten().numpy()
    fixed = np.asarray(a["exact_z"], dtype=np.float32)

    def check(point):
        g = decode(model, active, point.astype(np.float32))
        v = _observe(g, None, active, model.spec)
        return dict(
            valid=v["valid"], same=v["valid"] and v["smiles"] == a["target"], smiles=v["smiles"]
        )

    points = [z + (fixed - z) * t for t in np.linspace(0, 1, 21)]
    checks = [check(p) for p in points]
    first = next(i for i, r in enumerate(checks) if r["same"])
    rng = np.random.default_rng(60610)
    vs = rng.normal(size=(16, 256))
    vs /= np.linalg.norm(vs, axis=1, keepdims=True)
    vs = np.vstack([vs, -vs])
    result = {}
    for name, p in [("mean", z), ("first_exact", points[first]), ("fit40", fixed)]:
        result[name] = [
            dict(radius=h, draws=[check(p + h * v) for v in vs]) for h in (0.10, 0.50, 2.0)
        ]
    dest = out / "jq1-plateau"
    dest.mkdir()
    np.savez_compressed(
        dest / "anchors.npz",
        mean=z,
        first_exact=points[first].astype(np.float32),
        fit40=fixed,
        active=active.numpy(),
        target=a["target"],
        checkpoint=ref["checkpoint"],
    )
    write_json(
        dest / "plateau.json",
        dict(checks=checks, results=result, first=first, distance=float(np.linalg.norm(fixed - z))),
    )
    check_model(model, ref["vae"])
    write_json(
        dest / "finished.json",
        dict(
            job=os.environ["LSB_JOBID"],
            source=manifest,
            checkpoint=ref["checkpoint"],
            reconstruction=file_sha256(recon),
            anchor=file_sha256(dest / "anchors.npz"),
        ),
    )


if __name__ == "__main__":
    run(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], Path(sys.argv[4]))

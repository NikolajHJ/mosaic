"""Select exact saved latent transitions for a paired, fixed-path two-model replay."""

import argparse
import json
from pathlib import Path
import random

import numpy as np


def build_panel(sweep):
    meta = json.loads((sweep / "sweep.json").read_text())
    rng = random.Random(20261126)
    intervals, calibration = [], []
    founder = None
    for arm in (meta["arms"][0], meta["arms"][3], meta["arms"][6]):
        folder = sweep / arm["path"] / "arms" / "latent"
        records = [json.loads(line) for line in (folder / "metrics.jsonl").read_text().splitlines()]
        latent = {}
        for file in sorted((folder / "raw-blocks").glob("states-*.npz")):
            with np.load(file, allow_pickle=False) as block:
                for step, z in zip(block["steps"], block["latent"]):
                    if int(step) in latent:
                        raise ValueError("Repeated saved state")
                    latent[int(step)] = z.tolist()
        if sorted(latent) != list(range(501)) or [r["step"] for r in records] != list(range(501)):
            raise ValueError("Expected every saved step of a completed 500-update sweep arm")
        if founder is None:
            founder = latent[0]
        if latent[0] != founder or not records[0]["raw_valid"]:
            raise ValueError("Expected the same valid founder across trajectories")
        contact = [r["score"]["binding_loss"] for r in records]
        deltas = [b-a for a, b in zip(contact, contact[1:])]
        # Draw the representative sample before consulting scores. Calibration
        # points are disjoint from every evaluated endpoint within this arm.
        uniform = sorted(rng.sample(range(1, 500), 20))
        order = sorted(range(1, 500), key=deltas.__getitem__, reverse=True)
        spikes = [n for n in order if n not in uniform][:3]
        quiet = [n for n in sorted(order, key=lambda k: abs(deltas[k]))
                 if n not in {*uniform, *spikes}][:2]
        used = {0}
        for group, indices in (("uniform", uniform), ("spike", spikes), ("quiet", quiet)):
            for k in indices:
                used.update((k, k + 1))
                intervals.append(dict(id=f"{arm['path']}-{k}-{k+1}", group=group, lr=arm["rate"],
                                      step=k, left=latent[k], right=latent[k+1], saved_delta=deltas[k]))
        for k in sorted(rng.sample(sorted(set(range(1, 501)) - used), 4)):
            calibration.append(dict(id=f"{arm['path']}-{k}", lr=arm["rate"], step=k, z=latent[k]))
    return dict(seed=17, founder=founder, calibration=calibration, intervals=intervals,
                selection_seed=20261126, checkpoint_update=633116,
                strata="Within each LR, uniform without observing scores, highest remaining uphill and quietest remaining transitions. Report these strata separately.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sweep", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    with args.output.open("x", encoding="utf-8") as out:
        json.dump(build_panel(args.sweep), out, allow_nan=False, separators=(",", ":"))

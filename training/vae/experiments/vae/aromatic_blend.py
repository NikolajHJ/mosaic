"""Evaluate raw graphs from interpolation between two matched trained checkpoints."""

import argparse
import hashlib
import json
from pathlib import Path
import torch

from latentmol.datasets.bulk_view import BalancedSparseCorpus
from latentmol.evaluation.evaluate import load_model
from latentmol.training.occupancy_monitor import OccupancyMonitor


def endpoint(study, arm):
    directory = study / arm
    end = json.loads((directory / "summary.json").read_bytes())
    receipt = end["latest"]
    path = Path(receipt["checkpoint"])
    with path.open("rb") as handle:
        if hashlib.file_digest(handle, "sha256").hexdigest() != receipt["sha256"]:
            raise ValueError("Endpoint identity mismatch")
    if end["segment_updates"] != 2000 or end["updates"] != 649862:
        raise ValueError("Expected the matched 2000-update endpoint")
    return load_model(path, "cpu")[0].eval()


@torch.no_grad()
def interpolate(fixed, refreshed, fraction):
    if not 0 <= fraction <= 1 or fixed.config != refreshed.config or fixed.spec != refreshed.spec:
        raise ValueError("Incompatible interpolation")
    source = refreshed.state_dict()
    for name, tensor in fixed.state_dict().items():
        if tensor.is_floating_point():
            tensor.copy_(torch.lerp(tensor, source[name], fraction))
        elif not torch.equal(tensor, source[name]):
            raise ValueError(f"Nonfloating buffer differs: {name}")


def evaluate(study, output, fraction, seed, draws, real):
    model = endpoint(study, "refresh" if fraction == 1 else "fixed")
    if 0 < fraction < 1:
        interpolate(model, endpoint(study, "refresh"), fraction)
    config = json.loads(Path("experiments/vae/epoch48-seven-round-generated-roundtrip.json").read_bytes())
    data = BalancedSparseCorpus(config["data"], expected_sha256=config["data_sha256"])
    policy = dict(seed=seed, prior_points=draws, validation_points=real, batch_size=16,
                  interval_updates=10000, early_updates=[], monitor_motifs=True,
                  monitor_ring_sizes=True, count_distinct_motifs=True)
    output.mkdir(parents=True, exist_ok=False)
    monitor = OccupancyMonitor(policy, data.split("val"), model, output, 649862)
    monitor.record(model, {"updates": 649862}, force=True, draws_path=output / "draws.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("fraction", type=float, choices=(0, 0.25, 0.5, 0.75, 1))
    parser.add_argument("--seed", type=int, default=29112637)
    parser.add_argument("--draws", type=int, default=2048)
    parser.add_argument("--real", type=int, default=512)
    evaluate(**vars(parser.parse_args()))

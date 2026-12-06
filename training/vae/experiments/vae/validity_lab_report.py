"""Matched comparisons from saved raw outputs only. No VAE inference."""

import argparse
from pathlib import Path
from experiments.vae.frozen_correction import paired
from experiments.vae.replay_factorial_report import effect
from experiments.vae.submit_bridge_confirmation import read
from experiments.vae.submit_validity_lab import DEPENDENCIES
from experiments.vae.validity_lab_audit import aromatic
from latentmol.experiments import write_json


def report(root, points=50000):
    identity = read(root / "audit/summary.json")["identity"]
    draws, rings, results, unfinished, pairs = {}, {}, {}, {}, {}
    for arm, parent in DEPENDENCIES.items():
        path = root / arm
        if not (path / "summary.json").exists():
            inconclusive = path / "inconclusive.json"
            unfinished[arm] = read(inconclusive) if inconclusive.exists() else "No final summary"
            continue
        record = read(path / "summary.json")
        result = record["results"]["fresh"]
        rows = read(path / "fresh/draws.json")
        if (
            record["identity"] != identity
            or rows["seed"] != 26120642
            or len(rows["argmax"]) != points
            or result["points"] != points
            or sum(s is not None for s in rows["argmax"]) != result["valid"]
        ):
            raise ValueError("Mismatched confirmation in " + arm)
        results[arm] = result
        draws[arm] = rows
        rings[arm] = [int(aromatic(s)) for s in rows["argmax"]]
        if sum(rings[arm]) != result["yields"]["all"]["motifs"]["aromatic"]["count"]:
            raise ValueError("Aromatic count mismatch")
        if parent:
            for baseline in sorted({"audit", parent}):
                delta = [b - a for a, b in zip(rings[baseline], rings[arm], strict=True)]
                pairs[arm + " vs " + baseline] = dict(
                    validity=paired(draws[baseline], rows),
                    aromatic_yield=effect(delta),
                    aromatic_gains=delta.count(1),
                    aromatic_losses=delta.count(-1),
                )
    return dict(identity=identity, results=results, pairs=pairs, unfinished=unfinished)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    root = p.parse_args().root
    write_json(root / "comparison.json", report(root))

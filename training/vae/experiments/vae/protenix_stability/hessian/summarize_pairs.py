"""Audit the realized lengths and one-sided decisions in a saved paired trajectory."""

import argparse
import json
from pathlib import Path

import numpy as np

from .paired_search import ARMS, REL_TOL


def load(path):
    return json.loads(path.read_bytes())


def summarize(root):
    founder = load(root / "founder.json")
    previous = dict.fromkeys(ARMS, founder)
    steps = sorted((root / "pairs").glob("step-*.json"))
    lengths = {a:[] for a in ARMS}
    only = dict.fromkeys(ARMS, 0)
    max_gap = 0.
    accepted = 0
    for i, path in enumerate(steps, 1):
        pair = load(path)
        if pair["step"] != i or path.name != f"step-{i:04d}.json":
            raise ValueError("Gap in paired history")
        committed = [t for t in pair["trials"] if t["accepted"]]
        if len(committed) != int(pair["accepted"]) or (committed and committed[0] != pair["trials"][-1]):
            raise ValueError("Commit differs from the scored ladder")
        for t in pair["trials"]:
            if t["resolved"]:
                eligible = [a for a in ARMS if t["arms"][a]["individually_acceptable"]]
                if len(eligible) == 1:
                    only[eligible[0]] += 1
        current = pair["arms"]
        for a in ARMS:
            distance = np.linalg.norm(np.asarray(current[a]["latent"])-previous[a]["latent"])
            if not np.isclose(distance, current[a]["displacement"], rtol=1e-10, atol=1e-15):
                raise ValueError("Stored displacement differs from the committed latent")
            if bool(distance) != pair["accepted"] or current[a]["accepted"] != pair["accepted"]:
                raise ValueError("Unpaired accepted move")
            if committed and not np.isclose(distance, committed[0]["lengths"][a], rtol=1e-10, atol=1e-15):
                raise ValueError("Committed distance differs from scored distance")
            lengths[a].append(float(distance))
        if committed:
            accepted += 1
            x, y = [lengths[a][-1] for a in ARMS]
            gap = abs(x-y) / min(x,y)
            if gap > REL_TOL:
                raise ValueError("Accepted steps exceed the relative matching bound")
            max_gap = max(max_gap, gap)
        previous = current
    return dict(iterations=len(steps), accepted_pairs=accepted, joint_stalls=len(steps)-accepted,
                maximum_relative_accepted_gap=max_gap if accepted else None,
                individually_acceptable_one_sided_trials=only,
                arms={a:dict(path_length=sum(lengths[a]), final_contact=previous[a]["contact"],
                             final_hard_contact=previous[a]["hard_contact"], smiles=previous[a]["smiles"])
                      for a in ARMS})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    print(json.dumps(summarize(parser.parse_args().root), indent=2, allow_nan=False))

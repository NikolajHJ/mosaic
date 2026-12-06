"""Select every distinct valid saved endpoint without referring to either fresh score."""

import argparse
import hashlib
import json
from pathlib import Path

from .records import key


def build(cases, saved):
    sources, identities, states = {}, {}, {}
    for interval in cases["intervals"]:
        arm, s, end = interval["id"].rsplit("-", 2)
        if int(s) != interval["step"] or int(end) != int(s) + 1:
            raise ValueError("Unexpected saved sweep step")
        if arm not in sources:
            path = saved / arm / "arms/latent/candidates.jsonl"
            raw = path.read_bytes()
            sources[arm] = {r["step"]: r for r in map(json.loads, raw.splitlines())}
            identities[arm] = hashlib.sha256(raw).hexdigest()
        for side, step in (("left", int(s)), ("right", int(end))):
            row = sources[arm][step]
            state = dict(valid=row["valid"], smiles=row["smiles"], failure=row["failure"])
            identifier = key(interval[side])
            if identifier in states and states[identifier] != state:
                raise ValueError("Saved argmax disagrees for identical latent")
            states[identifier] = state
    founders = {source[0]["smiles"] for source in sources.values()}
    if len(founders) != 1 or None in founders:
        raise ValueError("Inconsistent saved founder identity")
    founder = founders.pop()
    names = sorted({r["smiles"] for r in states.values() if r["valid"]} - {founder})
    return dict(founder=founder, states=states, source_sha256=identities, candidates=[
        dict(smiles=smiles, start="seed17", arm="shared", role="initial" if i == 0 else "edit")
        for i, smiles in enumerate([founder, *names])])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("cases", "sweep", "output"):
        parser.add_argument("--" + name, required=True, type=Path)
    args = parser.parse_args()
    with args.output.open("x", encoding="utf-8") as out:
        json.dump(build(json.loads(args.cases.read_bytes()), args.sweep), out, allow_nan=False)

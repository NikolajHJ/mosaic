"""Select one archived latent for each docked identity, reserving seed 18 for testing."""
import json
from pathlib import Path
import re
import sys


def export(report, output):
    cache = report / "records"
    data = json.loads(re.search(r'id="payload">([\s\S]+?)</script>', (report / "index.html").read_text("utf8"))[1])
    view = data["moleculeView"]
    labels = json.loads((cache / "vina.json").read_bytes())
    cases = {k: r.get("initialization_seed") or 17 for k, r in data["runs"].items()}
    cases.update({r["key"]: 17 for r in data["rateSweep"]})
    selected = {}
    for key, seed in cases.items():
        for arm, frames in view["studies"][key]["arms"].items():
            for i, (identity, *_) in enumerate(frames):
                smiles = view["structures"][identity]["smiles"]
                if labels["molecules"].get(smiles, {}).get("score") is None:
                    continue
                candidate = (seed != 18, i, key, arm, seed)
                selected[smiles] = min(selected.get(smiles, candidate), candidate)
    rows = []
    for smiles, (_, i, key, arm, seed) in sorted(selected.items()):
        root = cache / key
        sub = "pairs" if (root / "pairs").exists() else arm
        path = root / (f"{sub}/step-{i:04d}.json" if i else "founder.json")
        record = json.loads(path.read_bytes())
        row = record["arms"][arm] if "arms" in record else record
        rows.append(dict(smiles=smiles, seed=seed, latent=row["latent"],
                         score=labels["molecules"][smiles]["score"], record=str(path.relative_to(cache)), arm=arm))
    with output.open("x") as f:
        json.dump(dict(protocol=labels["protocol"], report=data["sourceSha256"], rows=rows), f, allow_nan=False)
    print(len(rows), "unique labels,", sum(r["seed"] == 18 for r in rows), "held out")


if __name__ == "__main__":
    export(Path(sys.argv[1]), Path(sys.argv[2]))

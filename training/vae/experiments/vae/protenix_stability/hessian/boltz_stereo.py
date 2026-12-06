"""Repeat the two stereo controls with stock pose potentials on and off."""

from pathlib import Path
import argparse
import json
import hashlib
import subprocess
import sys
import os


def run(args):
    base = args.output / "boltz"
    assert (base / "finished.json").exists()
    ref = json.loads((base / "config.json").read_bytes())
    panel = json.loads((args.control / "panel.json").read_bytes())
    cmd = ref["argv"]
    assert cmd[:4] == [sys.executable, "-m", "boltz.main", "predict"]
    cache = Path(cmd[cmd.index("--cache") + 1])
    for filename, h in ref["weights"].items():
        with (cache / filename).open("rb") as f:
            assert hashlib.file_digest(f, "sha256").hexdigest() == h
    root = args.output / "stereo"
    root.mkdir()
    inputs = root / "inputs"
    inputs.mkdir()
    for item in panel:
        if not any(t.get("name", "").startswith("JQ1") for t in item["labels"]):
            continue
        name = item["id"] + ".yaml"
        y = (base / "inputs" / name).read_bytes()
        assert json.loads(y)["sequences"][1]["ligand"]["smiles"] == item["smiles"]
        (inputs / name).write_bytes(y)
    assert len(list(inputs.glob("*.yaml"))) == 2
    status = []
    for seed in (101, 202, 303):
        for potentials in (False, True):
            d = root / f"{seed}-{int(potentials)}"
            d.mkdir()
            argv = cmd.copy()
            argv[4] = str(inputs)
            argv[argv.index("--out_dir") + 1] = str(d)
            argv[argv.index("--seed") + 1] = str(seed)
            if potentials:
                argv.append("--use_potentials")
            (d / "config.json").write_text(
                json.dumps(dict(argv=argv, job=os.environ["LSB_JOBID"], manifest=args.manifest))
            )
            subprocess.run(argv, check=True)
            scores = {p.parent.name: json.loads(p.read_bytes()) for p in d.rglob("affinity_*.json")}
            assert len(scores) == 2
            (d / "scores.json").write_text(json.dumps(scores, allow_nan=False))
            status.append(d.name)
    (root / "finished.json").write_text(json.dumps(dict(runs=status)))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("control", "output", "plan"):
        p.add_argument("--" + key, type=Path, required=True)
    for key in ("manifest", "plan-sha256"):
        p.add_argument("--" + key, required=True)
    run(p.parse_args())

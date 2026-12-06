"""Reuse the pinned DTU launcher, with one idempotent submission for all arms."""

import argparse
import hashlib
import json
from pathlib import Path
import sys
import tarfile


def main(args):
    root = args.root.resolve()
    archive = root / "source.tar.gz"
    if hashlib.sha256(archive.read_bytes()).hexdigest() != args.digest:
        raise ValueError("Archive mismatch")
    with tarfile.open(archive) as t:
        if t.extractfile("experiments/vae/submit_line_bond.py").read() != Path(__file__).read_bytes():
            raise ValueError("Script mismatch")
    argv = json.loads((args.bridge / "control0.submission.json").read_bytes())["argv"]
    if "-w" in argv or argv[argv.index("-q") + 1] != "gpuv100":
        raise ValueError("Unexpected template")
    for flag, value in {
        "-J": "vae-line-bond-matched",
        "-W": "08:00",
        "-oo": root / "matched.%J.out",
        "-eo": root / "matched.%J.err",
        "--archive": archive,
        "--archive-sha256": args.digest,
        "--release": root / "release",
        "--receipt": root / "matched.launch.json",
        "--run-seconds": 27000,
        "--variant": "matched",
        "--output": root / "matched",
    }.items():
        argv[argv.index(flag) + 1] = str(value)
    argv[argv.index("LATENTMOL_EVALUATION_MODULE=experiments.vae.bridge_confirmation")] = (
        "LATENTMOL_EVALUATION_MODULE=experiments.vae.line_bond_study"
    )
    if args.submit:
        sys.path.insert(0, str(Path.home() / "dbmol-control/vae-margin-benchmark-20261126a"))
        from submit_margin_benchmark import submit_once

        print("matched", submit_once(root, "matched", argv))
    else:
        print(json.dumps(argv))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("digest")
    p.add_argument("bridge", type=Path)
    p.add_argument("--submit", action="store_true")
    main(p.parse_args())

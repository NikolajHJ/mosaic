"""Prepare a staged DTU study. No jobs are submitted without --submit."""

import argparse
import hashlib
import json
from pathlib import Path
import sys
import tarfile

DEPENDENCIES = dict(
    audit=None,
    prior="audit",
    flow="prior",
    head="audit",
    scratchpad="head",
    transition="scratchpad",
    protected="head",
    alternatives="head",
    corrupt="head",
)


def plan(arms):
    required = set()
    for arm in arms:
        while arm:
            required.add(arm)
            arm = DEPENDENCIES[arm]
    return [arm for arm in DEPENDENCIES if arm in required]


def main(args):
    root = args.root.resolve()
    archive = root / "source.tar.gz"
    if hashlib.sha256(archive.read_bytes()).hexdigest() != args.digest:
        raise ValueError("Release checksum mismatch")
    with tarfile.open(archive) as tar:
        if tar.extractfile("experiments/vae/submit_validity_lab.py").read() != Path(__file__).read_bytes():
            raise ValueError("Unsealed submitter")
    template = json.loads((args.bridge / "control0.submission.json").read_bytes())["argv"]
    if "-w" in template or template[template.index("-q") + 1] != "gpuv100":
        raise ValueError("Unexpected scheduler template")
    sys.path.insert(0, str(Path.home() / "dbmol-control/vae-margin-benchmark-20261126a"))
    from submit_margin_benchmark import submit_once

    ids = {}
    for arm in plan(args.arms):
        receipt = root / (arm + ".submission.json")
        if receipt.exists():
            previous = json.loads(receipt.read_bytes())
            argv = previous["argv"]
            if (
                argv[argv.index("--archive-sha256") + 1] != args.digest
                or argv[argv.index("--variant") + 1] != arm
            ):
                raise ValueError("Conflicting prior submission")
            ids[arm] = previous["job"]
            launch = root / (arm + ".launch.json")
            if launch.exists():
                rc = json.loads(launch.read_bytes()).get("returncode")
                if rc is not None and rc != 0:
                    raise ValueError("Failed predecessor, inspect " + str(launch))
            print("existing", arm, ids[arm])
            continue
        hours = 6 if arm in ("audit", "scratchpad", "transition") else 4
        args_for = {
            "-J": "vae-lab-" + arm,
            "-W": "%02d:00" % hours,
            "-oo": root / (arm + ".%J.out"),
            "-eo": root / (arm + ".%J.err"),
            "--archive": archive,
            "--archive-sha256": args.digest,
            "--receipt": root / (arm + ".launch.json"),
            "--release": root / ("release-" + arm),
            "--variant": arm,
            "--output": root / arm,
            "--run-seconds": 3600 * hours - 1800,
        }
        argv = template.copy()
        for flag, value in args_for.items():
            argv[argv.index(flag) + 1] = str(value)
        old = "LATENTMOL_EVALUATION_MODULE=experiments.vae.bridge_confirmation"
        argv[argv.index(old)] = "LATENTMOL_EVALUATION_MODULE=experiments.vae.validity_lab"
        parent = DEPENDENCIES[arm]
        if parent:
            done = root / (parent + ".launch.json")
            if not done.exists() or json.loads(done.read_bytes()).get("returncode") != 0:
                argv[1:1] = ["-w", "done(%s)" % ids[parent]]
            elif not (root / parent / "summary.json").exists():
                raise ValueError("Missing predecessor results")
        if args.submit:
            ids[arm] = submit_once(root, arm, argv)
            print(arm, ids[arm], flush=True)
        else:
            ids[arm] = len(ids) + 1
            print(json.dumps(argv))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("digest")
    p.add_argument("bridge", type=Path)
    p.add_argument("--arms", nargs="+", choices=DEPENDENCIES, default=["audit", "prior"])
    p.add_argument("--submit", action="store_true")
    main(p.parse_args())

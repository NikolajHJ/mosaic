"""Submit independent scratch continuations, using the verified production V100 command."""

import hashlib
import json
from pathlib import Path
from shlex import quote
import sys


def submit(root, digest):
    old = root.parent / "vae-aromatic-continuation-20261127a"
    sys.path.insert(0, str(root.parent / "vae-margin-benchmark-20261126a"))
    from submit_margin_benchmark import read, submit_once

    archive = root / "source.tar.gz"
    if hashlib.sha256(archive.read_bytes()).hexdigest() != digest:
        raise RuntimeError("Release mismatch")
    template = read(old / "worker-command.json")["argv"]
    if read(old / "worker.launch.json")["returncode"] or template[template.index("-q") + 1] != "gpuv100":
        raise RuntimeError("Missing verified production launcher")
    jobs = {}
    for arm in ("base", "fixed", "refresh", "refresh_amide"):
        argv = template[:]
        for key, value in {
            "-J": "motif28-" + arm, "-W": "05:00", "-oo": root / (arm + ".%J.out"),
            "-eo": root / (arm + ".%J.err"), "--archive": archive, "--archive-sha256": digest,
            "--release": root / ("release-" + arm), "--receipt": root / (arm + ".launch.json"),
            "--run-seconds": "17400", "--output": root / arm,
        }.items():
            argv[argv.index(key) + 1] = str(value)
        env = "LATENTMOL_EVALUATION_MODULE=experiments.vae."
        argv[argv.index(env + "aromatic_continuation")] = env + "motif_refresh_pilot"
        argv.extend(["--arm", arm])
        jobs[arm] = submit_once(root, arm, argv)
    # A guarded run has a valid partial result. The report verifies the saved stop.
    deps = " && ".join(f"ended({j})" for j in jobs.values())
    command = (
        "set -eu; module load python3/3.11.9; unset PYTHONPATH PYTHONHOME; "
        'scratch=$(mktemp -d); trap \'rm -rf -- "$scratch"\' EXIT; '
        f'cd "$scratch"; tar -xzf {quote(str(archive))}; export PYTHONPATH="$PWD/src"; '
        f"/work3/s234818/latentmol/env/boltz311/bin/python -m experiments.vae.motif_refresh_comparison {quote(str(root))}"
    )
    # LSF reparses the command after bsub, which breaks nested trap quoting.
    # Pass a script path as one argument so only the worker shell parses it.
    worker = root / "motif-report-worker.sh"
    worker.write_text("#!/bin/bash -l\n" + command + "\n")
    jobs["compare"] = submit_once(root, "compare", [
        "bsub", "-q", "hpc", "-n", "1", "-R", "rusage[mem=4096]", "-W", "00:30", "-w", deps,
        "-J", "motif28-compare", "-oo", str(root / "compare.%J.out"), "-eo", str(root / "compare.%J.err"),
        "/bin/bash", "-l", str(worker)])
    print(json.dumps(jobs))


if __name__ == "__main__":
    submit(Path(__file__).resolve().parent, sys.argv[1])

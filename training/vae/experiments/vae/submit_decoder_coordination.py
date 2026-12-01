"""Submit independent DTU A40 jobs using the known working A40 launch template."""

import argparse
import hashlib
import json
from pathlib import Path
import sys
import tarfile


def command(template, root, digest, arm):
    argv = template.copy()
    dependency = argv.index("-w")
    del argv[dependency:dependency + 2]
    if argv[argv.index("-q") + 1] != "gpua40" or argv[argv.index("-n") + 1] != "4":
        raise ValueError("Unexpected scheduler template")
    settings = {"-J": "vae6k-" + arm, "-oo": root / (arm + ".%J.out"), "-eo": root / (arm + ".%J.err"),
                "-W": "23:55", "--archive": root / "source.tar.gz", "--archive-sha256": digest,
                "--release": root / ("release-" + arm), "--receipt": root / (arm + ".launch.json"),
                "--run-seconds": "84400", "--arm": arm, "--output": root / arm,
                "--policy": "experiments/vae/decoder-coordination-6000.json"}
    for key, value in settings.items():
        argv[argv.index(key) + 1] = str(value)
    argv[argv.index("LATENTMOL_EVALUATION_MODULE=experiments.vae.motif_refresh_pilot")] = (
        "LATENTMOL_EVALUATION_MODULE=experiments.vae.decoder_coordination_pilot")
    return argv


def main(root, digest):
    root = root.resolve(strict=True)
    archive = root / "source.tar.gz"
    if hashlib.sha256(archive.read_bytes()).hexdigest() != digest:
        raise ValueError("Uploaded archive SHA-256 differs from local release")
    template = json.loads(Path("/work3/s234818/latentmol/ring-recovery-20261201a/fixed.submission.json").read_bytes())["argv"]
    control = Path.home() / "dbmol-control"
    sys.path.insert(0, str(control / "vae-margin-benchmark-20261126a"))
    from submit_margin_benchmark import submit_once
    with tarfile.open(archive, "r:gz") as tar:
        policy = json.load(tar.extractfile("experiments/vae/decoder-coordination-6000.json"))
        base = json.load(tar.extractfile(template[template.index("--config") + 1]))
    source = Path(template[template.index("--source-dir") + 1])
    expanded = Path(template[template.index("--resume-expanded-from") + 1])
    latest = json.loads((expanded / "latest.json").read_bytes())
    if (latest["updates"], latest["sha256"]) != (policy["checkpoint_updates"], policy["checkpoint_sha256"]):
        raise ValueError("Checkpoint does not match the paired protocol")
    parent = json.loads((source / "fork.json").read_bytes())["parent"]
    for path in (parent["checkpoint"], latest["checkpoint"], base["data"], base["prior_only"]["guidance"]["reference"]["path"],
                 base["hpc_cuda_ownership_helper"], "/work3/s234818/latentmol/env/boltz311/bin/python",
                 str(source / "latest.json"), str(source.parent / "cutover.json")):
        if not Path(path).exists():
            raise FileNotFoundError(path)
    for arm in ("current", "coordinated"):
        print(arm, submit_once(root, arm, command(template, root, digest, arm)), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("sha256")
    args = parser.parse_args()
    main(args.root, args.sha256)

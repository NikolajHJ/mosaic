"""Submit matched V100 jobs using the successful joint-repair launch receipt."""

import argparse
import hashlib
import json
from pathlib import Path
import sys
import tarfile


ARMS = ("control", "eval16", "wide64", "balanced", "degree", "orders", "retention", "no_projection")
PARENT_SHA = "d7a753221e0f22850a0a14cf79dd4f23526709dea64d73f185ffb3369fdccb14"


def command(template, root, parent, digest, arm):
    argv = template.copy()
    if argv[argv.index("-q") + 1] != "gpuv100" or argv[argv.index("-n") + 1] != "4":
        raise ValueError("Unexpected V100 launch template")
    repair = argv.index("--repair-mode")
    del argv[repair:repair + 2]
    argv[argv.index("--arm")] = "--variant"
    settings = {
        "-J": f"vae-valid-sh-{arm}", "-oo": root / (arm + ".%J.out"),
        "-eo": root / (arm + ".%J.err"), "-W": "05:00",
        "--archive": root / "source.tar.gz", "--archive-sha256": digest,
        "--release": root / ("release-" + arm), "--receipt": root / (arm + ".launch.json"),
        "--startup-seconds": "1800", "--run-seconds": "16100",
        "--variant": arm, "--output": root / arm, "--parent": parent,
    }
    for key, value in settings.items():
        argv[argv.index(key) + 1] = str(value)
    argv[argv.index("LATENTMOL_EVALUATION_MODULE=experiments.vae.coordinated_bundle")] = (
        "LATENTMOL_EVALUATION_MODULE=experiments.vae.coordinated_validity_sweep"
    )
    return argv


def main(root, digest, previous, dry_run):
    root = root.resolve(strict=True)
    archive = root / "source.tar.gz"
    if hashlib.sha256(archive.read_bytes()).hexdigest() != digest:
        raise ValueError("Uploaded archive differs from the sealed source")
    template = json.loads((previous / "joint.submission.json").read_bytes())["argv"]
    parent = previous / "joint"
    latest = json.loads((parent / "latest.json").read_bytes())
    if (latest["updates"], latest["sha256"]) != (649910, PARENT_SHA):
        raise ValueError("Unexpected start checkpoint")
    if hashlib.sha256(Path(latest["checkpoint"]).read_bytes()).hexdigest() != PARENT_SHA:
        raise ValueError("Start checkpoint checksum failed")
    with tarfile.open(archive, "r:gz") as tar:
        base = json.load(tar.extractfile(template[template.index("--config") + 1]))
        for name in ("experiments/vae/coordinated_validity_sweep.py",
                     "src/latentmol/guidance/prior_validity.py"):
            tar.getmember(name)
    for path in (base["data"], base["prior_only"]["guidance"]["reference"]["path"],
                 base["hpc_cuda_ownership_helper"], str(parent / "fork.json"),
                 template[template.index("--source-dir") + 1],
                 template[template.index("--resume-expanded-from") + 1]):
        if not Path(path).exists():
            raise FileNotFoundError(path)
    if not dry_run:
        sys.path.insert(0, str(Path.home() / "dbmol-control" / "vae-margin-benchmark-20261126a"))
        from submit_margin_benchmark import submit_once
    for arm in ARMS:
        argv = command(template, root, parent, digest, arm)
        if dry_run:
            print(json.dumps(argv), flush=True)
        else:
            print(arm, submit_once(root, arm, argv), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("sha256")
    parser.add_argument("previous", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    main(args.root, args.sha256, args.previous, args.dry_run)

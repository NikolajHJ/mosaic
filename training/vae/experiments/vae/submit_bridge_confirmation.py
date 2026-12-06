"""DTU submission and one completion-gated selection for the bridge study."""

import argparse
import hashlib
import json
from pathlib import Path
import sys
import tarfile


PARENTS = {
    "control": "f0d9c843460f81227c5a4e2a9e55e07570efdad0208d70ed2fa0752dcf308859",
    "wide64": "f1aa5a3795cc166f1a43524dc5ddc6c93725832458cea1c04434461d44694a5f",
    "degree": "7c15d6dd69b027b8dac06ce207388d775ff12a7213191f37ca02836aed9eb28d",
}
START, STEPS = 650422, 1500
WEIGHTS = {"control": 0., "weak": .01, "strong": .03}


def read(path):
    return json.loads(path.read_bytes())


def checkpoint(directory, update, digest=None):
    receipt = read(directory / "latest.json")
    path = directory / ("checkpoint-%09d.pt" % update)
    if (receipt["updates"] != update or path.resolve() != Path(receipt["checkpoint"]).resolve()
            or receipt["sha256"] != hashlib.sha256(path.read_bytes()).hexdigest()
            or (digest and receipt["sha256"] != digest)):
        raise ValueError("Unexpected checkpoint: " + str(directory))
    return path


def endpoint(root, name):
    arm = root / name
    if (read(root / (name + ".launch.json"))["returncode"] != 0
            or read(arm / "summary.json")["segment_updates"] != STEPS):
        raise ValueError("Incomplete training arm: " + name)
    panel = arm / "motif-panel"
    events = [json.loads(line) for line in (panel / "quality-panel.jsonl").read_text().splitlines()]
    if [e["updates"] - START for e in events] != [0, 256, 512, 1000, STEPS]:
        raise ValueError("Missing planned evaluation: " + name)
    return events[-1]


def select(root):
    scores = {}
    for arm in WEIGHTS:
        event = endpoint(root, arm + "0")
        scores[arm] = (event["prior_valid"], event["reconstruction_exact"])
    # Selection uses the fixed panel only. Ties favor the weaker coefficient.
    winner = max(("weak", "strong"), key=lambda arm: scores[arm])
    return dict(challenger=winner, fixed_panel_scores=scores)


def main(args):
    root, previous = args.root.resolve(), args.previous.resolve()
    archive = root / "source.tar.gz"
    if hashlib.sha256(archive.read_bytes()).hexdigest() != args.digest:
        raise ValueError("Unverified experiment archive")
    with tarfile.open(archive) as tar:
        source = tar.extractfile("experiments/vae/submit_bridge_confirmation.py").read()
        if source != Path(__file__).read_bytes():
            raise ValueError("Callback differs from sealed release")
    for arm, sha in PARENTS.items():
        checkpoint(previous / arm, START, sha)
    template = read(previous / "control.submission.json")["argv"]
    if template[template.index("-q") + 1] != "gpuv100" or "-w" in template:
        raise ValueError("Unexpected scheduler template")
    sys.path.insert(0, str(Path.home() / "dbmol-control/vae-margin-benchmark-20261126a"))
    from submit_margin_benchmark import submit_once, write

    def submit(name, argv, dependencies=()):
        if dependencies:
            argv[1:1] = ["-w", " && ".join("done(%s)" % job for job in dependencies)]
        if args.dry_run:
            print(json.dumps(argv))
            return 1
        job = submit_once(root, name, argv)
        print(name, job, flush=True)
        return job

    def gpu(name, dependencies=()):
        argv = template.copy()
        hours = 3 if name == "fallback" else 8
        changes = {
            "-J": "vae-bridge-" + name, "-W": "%02d:00" % hours,
            "-oo": root / (name + ".%J.out"), "-eo": root / (name + ".%J.err"),
            "--archive": archive, "--archive-sha256": args.digest,
            "--release": root / ("release-" + name), "--receipt": root / (name + ".launch.json"),
            "--run-seconds": hours * 3600 - 1800, "--parent": previous / "control",
            "--output": root / name, "--variant": name,
        }
        for key, value in changes.items():
            argv[argv.index(key) + 1] = str(value)
        argv[argv.index("LATENTMOL_EVALUATION_MODULE=experiments.vae.coordinated_validity_sweep")] = (
            "LATENTMOL_EVALUATION_MODULE=experiments.vae.bridge_confirmation")
        return submit(name, argv, dependencies)

    if args.replicate:
        decision = select(root)
        write(root / "selection.json", decision)
        jobs = [gpu(arm + str(seed)) for seed in (1, 2) for arm in ("control", decision["challenger"])]
        gpu("holdout", jobs)
    else:
        gpu("fallback")
        jobs = [gpu(arm + "0") for arm in WEIGHTS]
        submit("select", ["bsub", "-J", "vae-bridge-select", "-q", "hpc", "-n", "1",
                          "-R", "rusage[mem=1024]", "-W", "00:10",
                          "-oo", str(root / "select.%J.out"), "-eo", str(root / "select.%J.err"),
                          "/usr/bin/python3", str(root / "submit.py"), str(root), args.digest,
                          str(previous), "--replicate"], jobs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("digest")
    parser.add_argument("previous", type=Path)
    parser.add_argument("--replicate", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    main(parser.parse_args())

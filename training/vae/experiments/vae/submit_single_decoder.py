"""Reuse the bridge study control and its pinned DTU launcher for six tests."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import tarfile

FACTORIAL = {
    "base_full": (False, .375),
    "base_quarter": (False, .09375),
    "replay_full": (True, .375),
    "replay_quarter": (True, .09375),
}

def main(args):
    root = args.root.resolve()
    archive = root/"source.tar.gz"
    if hashlib.sha256(archive.read_bytes()).hexdigest() != args.digest:
        raise ValueError("Archive checksum changed")
    with tarfile.open(archive) as tar:
        if tar.extractfile("experiments/vae/submit_single_decoder.py").read() != Path(__file__).read_bytes():
            raise ValueError("Submission script differs from the release")
    template = json.loads((args.bridge/"control0.submission.json").read_bytes())["argv"]
    if "-w" in template or template[template.index("-q")+1] != "gpuv100":
        raise ValueError("Unexpected scheduler template")
    sys.path.insert(0, str(Path.home()/"dbmol-control/vae-margin-benchmark-20261126a"))
    from submit_margin_benchmark import submit_once
    arms = FACTORIAL if args.factorial else (
        "context_control","context_wide64","teacher_off","teacher_low","projection_off","margin_low")
    jobs = []
    for arm in arms:
        argv = template.copy()
        hours = 4 if arm.startswith("context_") else 8
        changes = {"-J": "vae-single-"+arm, "-W": "%02d:00" % hours,
                   "-oo": root/(arm+".%J.out"), "-eo": root/(arm+".%J.err"),
                   "--archive": archive, "--archive-sha256": args.digest,
                   "--receipt": root/(arm+".launch.json"), "--release": root/("release-"+arm),
                   "--run-seconds": hours*3600-1800, "--variant": arm, "--output": root/arm}
        for flag, value in changes.items():
            argv[argv.index(flag)+1] = str(value)
        argv[argv.index("LATENTMOL_EVALUATION_MODULE=experiments.vae.bridge_confirmation")] = (
            "LATENTMOL_EVALUATION_MODULE=experiments.vae.single_decoder")
        if args.dry_run:
            print(json.dumps(argv))
        else:
            job = submit_once(root, arm, argv)
            jobs.append(job)
            print(arm, job, flush=True)
    if args.factorial and not args.dry_run:
        with tarfile.open(archive) as tar:
            script = tar.extractfile("experiments/vae/replay_factorial_report.py").read()
        report = root/"report.py"
        report.write_bytes(script)
        argv = ["bsub", "-J", "vae-factorial-report", "-q", "hpc", "-n", "1", "-W", "00:10",
                "-R", "rusage[mem=1024]", "-w", " && ".join("done(%s)" % j for j in jobs),
                "-oo", str(root/"report.%J.out"), "-eo", str(root/"report.%J.err"),
                "/usr/bin/python3", str(report), str(root)]
        print("report", submit_once(root, "report", argv), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("digest")
    parser.add_argument("bridge", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--factorial", action="store_true")
    main(parser.parse_args())

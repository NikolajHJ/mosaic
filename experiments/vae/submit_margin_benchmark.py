"""Submit one V100 screen; small LSF callbacks allocate follow-ups only when justified.

Deploy beside margin_decisions.py, margin-benchmark.json and the verified release
manifest. Each GPU stage uses a separate extraction, launch receipt and output.
"""

import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess

if __package__:
    from .margin_decisions import select_combination, select_confirmation
else:
    from margin_decisions import select_combination, select_confirmation


def read(path):
    return json.loads(path.read_text())


def write(path, data):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n")
    tmp.replace(path)


def submit_once(root, stage, argv):
    import fcntl

    receipt = root / (stage + ".submission.json")
    intent = root / (stage + ".intent.json")
    with (root / (stage + ".lock")).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if receipt.exists():
            saved = read(receipt)
            if saved["argv"] != argv:
                raise ValueError("Different command already submitted for " + stage)
            return saved["job"]
        if intent.exists():
            raise RuntimeError("Previous submission attempt needs reconciliation with LSF: " + str(intent))
        write(intent, argv)
        run = subprocess.run(argv, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        match = re.search(r"Job <(\d+)>", run.stdout)
        if run.returncode or not match:
            write(root / (stage + ".error.json"), {"returncode": run.returncode, "output": run.stdout})
            raise RuntimeError(run.stdout)
        job = int(match.group(1))
        write(receipt, dict(job=job, argv=argv, response=run.stdout))
        return job


def gpu_command(root, manifest, stage):
    old = read(Path(manifest["template_submission"]))
    argv = old["argv"][:]
    # The verified launcher and source checkpoint arguments are borrowed from
    # the earlier V100 diagnostic. Keep its single-device CUDA ownership check.
    if old["parent"]["sha256"] != read(root / "margin-benchmark.json")["checkpoint_sha256"]:
        raise ValueError("Wrong immutable checkpoint template")
    hours = {"screen": 6, "confirm": 8, "combined": 5}[stage]
    replacements = {
        "-J": "e48-amarg-" + stage,
        "-oo": str(root / (stage + ".%J.out")),
        "-eo": str(root / (stage + ".%J.err")),
        "-n": "4",
        "-R": "select[gpu32gb] span[hosts=1] rusage[mem=8192]",
        "-W": f"{hours:02}:00",
        "--archive": str(root / "source.tar.gz"),
        "--archive-sha256": manifest["sha256"],
        "--release": str(root / ("release-" + stage)),
        "--receipt": str(root / (stage + ".launch.json")),
        "--run-seconds": str(hours * 3600 - 1800),
        "--pilot": "experiments/vae/margin-benchmark.json",
        "--output": str(root / stage),
    }
    for key, value in replacements.items():
        argv[argv.index(key) + 1] = value
    argv[argv.index("LATENTMOL_EVALUATION_MODULE=experiments.vae.whole_ring_pilot")] = (
        "LATENTMOL_EVALUATION_MODULE=experiments.vae.margin_benchmark"
    )
    argv.extend(["--stage", stage])
    if stage != "screen":
        argv.extend(["--screen", str(root / "screen")])
    if stage == "combined":
        argv.extend(["--amide-result", manifest["amide_result"]])
    return argv


def main(root, action):
    manifest = read(root / "release.json")
    for file in (
        "source.tar.gz",
        "submit_margin_benchmark.py",
        "margin_decisions.py",
        "margin-benchmark.json",
    ):
        expected = manifest["sha256"] if file == "source.tar.gz" else manifest["files"][file]
        if hashlib.sha256((root / file).read_bytes()).hexdigest() != expected:
            raise ValueError("Sealed study input changed: " + file)
    if action == "submit":
        screen = submit_once(root, "screen", gpu_command(root, manifest, "screen"))
        jobs = {"screen": screen}
        for name in ("confirm", "combined"):
            dependency = f"ended({screen})"
            if name == "combined":
                dependency += f" && ended({manifest['amide_job']})"
            stage = "gate-" + name
            argv = [
                "bsub",
                "-J",
                "e48-amarg-" + stage,
                "-q",
                "hpc",
                "-n",
                "1",
                "-R",
                "rusage[mem=512]",
                "-W",
                "00:05",
                "-w",
                dependency,
                "-oo",
                str(root / (stage + ".%J.out")),
                "-eo",
                str(root / (stage + ".%J.err")),
                "/usr/bin/python3",
                str(Path(__file__).resolve()),
                name,
            ]
            jobs[stage] = submit_once(root, stage, argv)
        print(json.dumps(jobs))
        return
    screen_path = root / "screen/comparison.json"
    recipe = read(root / "margin-benchmark.json")
    if not screen_path.is_file():
        raise RuntimeError("Screen ended without a complete comparison")
    screen = read(screen_path)
    if (
        screen["stage"] != "screen"
        or screen["recipe"] != recipe
        or screen["checkpoint"]["sha256"] != recipe["checkpoint_sha256"]
    ):
        raise ValueError("Screen identity mismatch")
    if action == "confirm":
        selected = select_confirmation(screen["comparisons"])
    else:
        direct = read(Path(manifest["amide_result"]))
        if direct["arms"]["control"]["start"] != recipe["checkpoint_updates"]:
            raise ValueError("Amide study start differs")
        selected = select_combination(screen["comparisons"], direct, recipe["max_overhead_fraction"])
    decision = {"selected": selected, "stage": action}
    if selected is not None:
        decision["job"] = submit_once(root, action, gpu_command(root, manifest, action))
    write(root / (action + ".decision.json"), decision)
    print(json.dumps(decision))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("submit", "confirm", "combined"))
    main(Path(__file__).resolve().parent, parser.parse_args().action)

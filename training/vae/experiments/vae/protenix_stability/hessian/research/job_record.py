"""Collect final LSF runtimes, including failed starts, from local logs."""

from pathlib import Path
import sys
import json
import re
import hashlib

# Only this session's dispatched jobs. Array suffixes are LSF indices.
JOBS = {
    "30616565": ("confidence", 0),
    "30616543": ("stress", 0),
    "30616477": ("adaptive", 0),
    "30616404": ("gap", 0),
    "30616406": ("gapnewton", 0),
    "30616054": ("winners", 0),
    "30612869": ("dock", 5),
    "30613040": ("fresh", 0),
    "30613063": ("paired", 0),
    "30613085": ("paired", 0),
    "30613087": ("paired", 0),
    "30613088": ("cross", 0),
    "30613206": ("bpanel", 0),
    "30613271": ("decode", 0),
    "30614086": ("nearby", 3),
    "30614728": ("bolt", 0),
    "30615267": ("cheap", 3),
    "30615335": ("reconstruct", 0),
    "30615392": ("anchors", 0),
    "30615413": ("deriv", 0),
    "30615608": ("plateau", 0),
    "30615874": ("nearby", 3),
    "30615918": ("cheap2", 3),
    "30615920": ("stereo", 0),
}
CPU = {"dock", "plateau", "decode", "reconstruct"}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(root):
    jobs = []
    for number, (package, n) in JOBS.items():
        labels = [f"{number}-{i + 1}" for i in range(n)] if n else [number]
        for label in labels:
            stdout = (root / "logs" / f"{label}.out").read_text(encoding="utf8")
            duration = int(re.findall(r"Run time\s*:\s+(\d+) sec", stdout)[-1])
            failed = "Successfully completed." not in stdout
            assert not failed or "Exited with" in stdout
            jobs.append(
                dict(
                    job=label,
                    package=package,
                    queue="hpc" if package in CPU else "gpul40s",
                    status="EXIT" if failed else "DONE",
                    seconds=duration,
                )
            )
    dispatched = {r["package"] for r in jobs}
    return dict(
        jobs=jobs,
        allocated_gpu_hours=sum(r["seconds"] for r in jobs if r["queue"] != "hpc") / 3600,
        source_manifests={k: sha(root / k / "sources.sha256") for k in sorted(dispatched)},
        panel_sha256=sha(root / "panel.json"),
        query_pages={p.name: sha(p) for p in sorted((root / "chembl").glob("page-*.json"))},
    )


if __name__ == "__main__":
    Path(sys.argv[2]).write_text(
        json.dumps(run(Path(sys.argv[1])), indent=2) + "\n", encoding="utf8"
    )

"""Read-only DTU collector, also runnable by streaming this file to the login shell."""

import base64
from datetime import datetime, timezone
import io
import json
from pathlib import Path
import subprocess
import sys
import zipfile


RUNS = {
    "original": ("20261127-vae-hessian500-01", 500, "30414167", ("hessian", "gradient")),
    "matched": ("20261127-vae-equalstep200-01", 200, "30416735", ("pairs",)),
    "backtrack60": ("20261128-vae-backtrack60-01", 100, "30447510", ("hessian", "gradient")),
    "block-krylov16": ("20261129-vae-krylov16b4-seed17-01", 100, "30470001", ("hessian",)),
    "block-krylov16-sgd": ("20261129-vae-krylov16-sgd-seed17-01", 100, "30470827", ("gradient",)),
}
MULTISTART_JOB = "30447841"
MULTISTART_CONTROL = "protenix-vae-hessian-multistart-20261128a"
INITIALIZATION_ARRAYS = (
    ("init", "20261128-vae-hessian-multistart-01", 75, ((MULTISTART_JOB, "L40S"),) * 3),
    ("krylov", "20261128-vae-hessian-krylov8-01", 75,
     (("30459703", "V100"), ("30460986", "A100"), ("30460987", "A40"))),
    ("br60", "20261129-vae-backtrack60-multistart-01", 100,
     (("30466025", "L40S"), ("30466026", "V100"), ("30466027", "A40"))),
)
VARIANTS = {"saddle-free": ("30466380[3]", "A40"), "trust-region": ("30466381[3]", "L40S")}
for prefix, folder, target, allocations in INITIALIZATION_ARRAYS:
    for index, (job, _) in enumerate(allocations, 1):
        RUNS[f"{prefix}{index}"] = (f"{folder}/initial-{index}", target, f"{job}[{index}]", ("hessian", "gradient"))
for method, (job, _) in VARIANTS.items():
    RUNS[method] = (f"20261129-vae-curvature-seed29-01/initial-3/{method}", 100, job, ("hessian",))
RATE_ARRAYS = (
    (range(1, 6), 200, "30423040", "20261127-vae-proplr-01", "protenix-vae-proplr-20261127a"),
    (range(6, 8), 200, "30423153", "20261127-vae-proplr-high-01", "protenix-vae-proplr-high-20261127a"),
    (range(8, 9), 500, "30423636", "20261127-vae-proplr60-01", "protenix-vae-proplr60-20261127a"),
)
BENCHMARK_FOLDER = "20261127-vae-hessian-benchmark-01"
BENCHMARK_FILES = (
    "screen.json", "native/finished.json", "native/hardware.json", "native/setup.json",
    "native/serial.json", "native/batch-2.json", "native/batch-4.json",
    "native/center-0001.json", "native/center-0008.json", "native/center-0080.json",
)
for indices, target, job, folder, _ in RATE_ARRAYS:
    for index in indices:
        RUNS[f"rate{index}"] = (f"{folder}/level-{index}", target, f"{job}[{index}]", ("pairs",))


def main():
    cursors = list(map(int, sys.argv[1:]))
    if len(cursors) != len(RUNS) or min(cursors) < 0:
        raise ValueError("Expected one cached prefix length per run")
    base = Path("/work3/s234818/mosaic/runs")
    raw = io.BytesIO()
    meta = {"captured": datetime.now(timezone.utc).isoformat(), "runs": {}}
    with zipfile.ZipFile(raw, "w", zipfile.ZIP_DEFLATED, compresslevel=3) as bundle:
        founders = (Path.home() / "dbmol-control" / MULTISTART_CONTROL / "founders/founders.json").read_bytes()
        bundle.writestr("init1/founders.json", founders)
        founder_cases = json.loads(founders)["cases"]
        cases = {f"{prefix}{case['index']}": {**case, "gpu_family": allocations[case["index"] - 1][1]}
                 for prefix, _, _, allocations in INITIALIZATION_ARRAYS for case in founder_cases}
        cases.update({method: {**founder_cases[2], "gpu_family": gpu} for method, (_, gpu) in VARIANTS.items()})
        rate_metadata = {}
        for indices, _, _, _, control in RATE_ARRAYS:
            plan_bytes = (Path.home() / "dbmol-control" / control / "rate-plan.json").read_bytes()
            plan = json.loads(plan_bytes)
            path = f"rate{indices.start}/rate-plan.json"
            bundle.writestr(path, plan_bytes)
            for index in indices:
                rate_metadata[f"rate{index}"] = dict(rates=plan["rates"][index - 1], rate_plan=path)

        def include(label, root, path):
            bundle.writestr(label + "/" + path.relative_to(root).as_posix(), path.read_bytes())

        benchmark = base / BENCHMARK_FOLDER
        for name in BENCHMARK_FILES:
            path = benchmark / name
            if path.is_file():
                include("benchmark", benchmark, path)

        for (label, (folder, target, job, streams)), cursor in zip(RUNS.items(), cursors):
            root = base / folder
            sweep = label.startswith("rate")
            initialization = cases.get(label)
            histories = {}
            for stream in streams:
                files = sorted((root / stream).glob("step-*.json"))
                if [x.name for x in files] != [f"step-{i:04d}.json" for i in range(1, len(files) + 1)]:
                    raise ValueError("Gap in " + str(root / stream))
                histories[stream] = files
            n = min(map(len, histories.values()))
            if n < cursor or max(map(len, histories.values())) > target:
                raise ValueError("Recorded prefix regressed or exceeded the planned run")
            if label in ("original", "matched") or n or (root / "founder.json").is_file():
                for name in ["contract.json", "founder.json"] + (
                    ["same-center.json"] if label == "matched" else []
                ):
                    include(label, root, root / name)
            for fs in histories.values():
                for p in fs[max(0, cursor - 1) : n]:
                    include(label, root, p)
            hws = sorted((root / "segments").glob("*/hardware.json"))
            for p in hws:
                include(label, root, p)
            recent = list(histories.values())[-1][:n]
            ticks = [p.stat().st_mtime for p in recent[-21:]]
            seconds = (ticks[-1] - ticks[0]) / (len(ticks) - 1) if len(ticks) > 1 else None
            scheduler_id = hws[-1].parent.name if hws and not (sweep or initialization) else job
            status = subprocess.run(
                ["bjobs", "-a", "-noheader", "-o", "stat", scheduler_id],
                capture_output=True,
                text=True,
                timeout=15,
            )
            meta["runs"][label] = dict(
                n=n,
                target=target,
                job=scheduler_id,
                source=str(root),
                observed={k: len(v) for k, v in histories.items()},
                scheduler=status.stdout.strip() if status.returncode == 0 else "UNKNOWN",
                last=ticks[-1] if ticks else None,
                seconds_per_iteration=seconds,
                eta=ticks[-1] + seconds * (target - n) if seconds and n < target else None,
            )
            if sweep:
                meta["runs"][label].update(rate_metadata[label])
            if label == "block-krylov16":
                meta["runs"][label].update(krylov_rank=16, hessian_proposal=label, gpu_family="A100")
            if label == "block-krylov16-sgd":
                meta["runs"][label]["gpu_family"] = "A100"
            if initialization:
                meta["runs"][label]["initialization_seed"] = initialization["seed"]
                meta["runs"][label]["gpu_family"] = initialization["gpu_family"]
                if label.startswith("krylov"):
                    meta["runs"][label]["krylov_rank"] = 8
                if label in VARIANTS:
                    meta["runs"][label]["hessian_proposal"] = label
        bundle.writestr("capture.json", json.dumps(meta))
    sys.stdout.write(base64.b64encode(raw.getvalue()).decode("ascii"))


if __name__ == "__main__":
    main()

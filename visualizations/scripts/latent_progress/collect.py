"""Read-only DTU collector, also runnable by streaming this file to the login shell."""

import base64
from datetime import datetime, timezone
import io
import json
import math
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
SADDLE_CONTINUATION = "saddle-free-200"
SADDLE_RESUME_UPDATE = 100
RANK16_REPEATS = {"block-krylov16-18": (1, "30482612[1]", "A100"), "block-krylov16-29": (3, "30482613[3]", "L40S")}
ARGMAX_RUNS = {"block-krylov16", "block-krylov16-sgd", *RANK16_REPEATS}
ARGMAX_FOLDER = "20261202-vae-rank16-argmax-01"
for prefix, folder, target, allocations in INITIALIZATION_ARRAYS:
    for index, (job, _) in enumerate(allocations, 1):
        RUNS[f"{prefix}{index}"] = (f"{folder}/initial-{index}", target, f"{job}[{index}]", ("hessian", "gradient"))
for method, (job, _) in VARIANTS.items():
    RUNS[method] = (f"20261129-vae-curvature-seed29-01/initial-3/{method}", 100, job, ("hessian",))
RUNS[SADDLE_CONTINUATION] = (
    "20261202-vae-saddlefree-continue-01/initial-3/saddle-free", 200, "30541648[3]", ("hessian",)
)
for label, (index, job, _) in RANK16_REPEATS.items():
    RUNS[label] = (f"20261130-vae-krylov16-multistart-01/initial-{index}/block-krylov16", 100, job, ("hessian", "gradient"))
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


def scheduler_status(job):
    status = subprocess.run(["bjobs", "-a", "-noheader", "-o", "stat", job],
                            capture_output=True, text=True, timeout=15)
    return status.stdout.strip() or "UNKNOWN"


def retry_jobs():
    root = Path.home() / "dbmol-control/protenix-vae-retries-20261201a"
    jobs = {}
    for arm in ("seed23", "reuse", "serial", "sgd", "batch2_rank16", "batch2_dense"):
        path = root / f"{arm}.receipt.json"
        if path.is_file():
            job = json.loads(path.read_bytes())["job"]
            if isinstance(job, str) and job.isdecimal():
                jobs[arm] = job
    for arm, receipt in (("sgd", "sgd-v100"), ("batch2_rank16", "batch2_rank16-v100"),
                         ("sgd", "sgd-v100-quota"), ("sgd", "sgd-a100-fallback"),
                         ("batch2_rank16", "batch2-rank16-l40s"), ("sgd", "sgd-a100-followup"),
                         ("reuse", "reuse-v100-fast"), ("serial", "serial-rank16-l40s-profile"),
                         ("batch2_rank16", "batch2-rank16-l40s-profile")):
        path = root / f"{receipt}.release.json"
        if path.is_file():
            moved = json.loads(path.read_bytes())
            for index in moved["indices"]:
                jobs[f"{arm}[{index}]"] = moved["job"]
    if (root / "nesso-dense-deferred.json").is_file():
        jobs["dense_deferred"] = True
    return jobs


def identities(path, rows):
    founder = path / "founder.json"
    first = json.loads(founder.read_bytes()) if founder.is_file() else {}
    return [[r.get("smiles") if r.get("valid") else None, r.get("accepted"), r.get("clipped")]
            for r in [first, *rows]]


def blend_pairs(base):
    control = Path.home() / "dbmol-control/protenix-vae-hardmix-20261204a"
    pairs = {}
    for seed in (17, 18, 29):
        registration = control / f"{seed}.receipt.json"
        if not registration.is_file():
            continue
        receipt = json.loads(registration.read_bytes())
        root = base / f"20261204-vae-hardmix-01/seed-{seed}"
        if receipt["output"] != str(root):
            raise ValueError("Unexpected argmax blend registration")
        settings = None
        if (root / "contract.json").is_file():
            settings = json.loads((root / "contract.json").read_bytes())
            if (settings["source"], settings["initialization_seed"], settings["updates"]) != (receipt["manifest"], seed, 100):
                raise ValueError("Unexpected argmax blend contract")
            first = json.loads((root / "founder.json").read_bytes())
            settings.update(founder_loss=first["contact"], founder_hard=first["hard_contact"])
        status = "DONE" if (root / "finished.json").is_file() else scheduler_status(receipt["job"])
        for policy in ("fixed", "blended"):
            pair = dict(status=status, gpu=receipt["gpu"], seed=seed, policy=policy)
            for arm, method in (("hessian", "rank16"), ("gradient", "sgd")):
                rows = []
                for file in sorted((root / f"{arm}-{policy}").glob("step-*.json")) if settings else ():
                    row = json.loads(file.read_bytes())
                    if row["step"] != len(rows)+1 or row["arm"] != arm:
                        raise ValueError(f"Invalid blend update at {file}")
                    rows.append(row)
                pair[method] = dict(job=receipt["job"], width=4, settings=settings, identities=identities(root, rows),
                    points=[[r["step"], r["contact"], r["valid"], r["hard_contact"], r["warm_contact"],
                             r["hard_fraction"]] for r in rows])
            pairs[f"{seed}-{policy}"] = pair
    return pairs


def vina_pairs(base):
    control = Path.home() / "dbmol-control/protenix-vina-balance-20261204a"
    if not (control / "opt.receipt.json").exists():
        return {}
    def optional(path):
        return json.loads(path.read_bytes()) if path.exists() else {}
    receipt = optional(control / "opt.receipt.json")
    root = base / "20261204-vae-vina-balance-01/seed-18"
    if receipt["output"] != str(root):
        raise ValueError("Unexpected Vina run registration")
    founder = optional(root / "founder.json")
    settings = optional(root / "contract.json") if founder else None
    if settings and (settings["source"], settings["seed"], settings["updates"]) != (receipt["manifest"], 18, 100):
        raise ValueError("Vina pilot contract differs from receipt")
    docking = optional(root / "docking.json")
    dock_job = optional(control / "dock.receipt.json").get("job")
    status = "DONE" if (root / "finished.json").exists() else scheduler_status(receipt["job"])
    dock_status = "DONE" if docking else scheduler_status(dock_job) if dock_job else "Unregistered"
    validation = optional(root / "validation.json").get("metrics")
    locked = optional(root / "locked.json").get("weights")
    def point(r):
        actual = docking.get("molecules", {}).get(r["smiles"], {}).get("score") if r["valid"] else None
        return [r["step"], r["protenix"], r["valid"], r["hard_contact"], r["vina_proxy"], r["hard_proxy"],
                actual, r.get("weighted_ratio"), r.get("cosine"), r.get("weights", [None,None])[1]]
    if settings:
        settings.update(founder_loss=founder["protenix"], initial_point=point(founder))
    result = {}
    for policy in ("joint", "control"):
        pair = dict(status=status, seed=18, policy=policy, validation=validation, locked=locked, dockStatus=dock_status)
        for arm, method in (("hessian", "rank16"), ("gradient", "sgd")):
            rows = []
            for file in sorted((root / f"{policy}-{arm}").glob("step-*.json")) if settings else ():
                r = json.loads(file.read_bytes())
                if r["step"] != len(rows)+1 or r["arm"] != arm:
                    raise ValueError(f"Invalid Vina pilot update at {file}")
                rows.append(r)
            pair[method] = dict(job=receipt["job"], width=4, settings=settings, identities=identities(root, rows),
                                points=[point(r) for r in rows])
        result["18-"+policy] = pair
    return result


def compute_benchmarks(base, retries):
    root = base / "20261130-vae-timed20-01"

    def run(path, job, method, seed, width):
        contract = path / "contract.json"
        settings = json.loads(contract.read_bytes()) if contract.is_file() else None
        history = path / "steps.jsonl"
        rows = []
        if history.is_file():
            # Ignore a possible partial final line while the worker is appending.
            rows = [json.loads(line) for line in history.read_bytes().split(b"\n")[:-1]]
        if any(r["update"] != i for i, r in enumerate(rows, 1)):
            raise ValueError(f"Nonconsecutive attempted updates in {history}")
        if rows:
            if settings is None or settings["method"] != method:
                raise ValueError("Timed trajectory differs from its registered method")
            if settings["scorer"] == "protenix" and "seed" not in settings:
                if settings["founder_sha256"] != "81a5ae7fa4050ecbf8a3217a6aeb81f03b0c6b11f8fca92800e77b7a7595f165":
                    raise ValueError("Unexpected original timed Protenix founder")
            elif settings["seed"] != seed or settings["batch_width"] != width:
                raise ValueError("Timed trajectory differs from its registered founder or batch width")
        return dict(job=job, status="DONE" if (path / "finished.json").is_file() else scheduler_status(job),
                    method=method, seed=seed, width=width, settings=settings,
                    identities=identities(path, rows) if settings and settings.get("updates") == 100 else [],
                    points=[[r["update"], r["relaxed_loss"], r["valid"]] for r in rows])

    methods = ("rank16", "dense", "sgd")
    timed = {}
    for name, array in (("protenix", "30488871"), ("nesso", "30489002")):
        if (root / name).is_dir():
            timed[name] = [run(root / name / method, f"{array}[{i}]", method, 17, 4 if method != "sgd" else None)
                           for i, method in enumerate(methods, 1)]
    alternatives = Path.home() / "dbmol-control/protenix-vae-timed20-alternatives-20261130a/submission.receipt.json"
    if "protenix" in timed and alternatives.is_file():
        receipt = json.loads(alternatives.read_bytes())
        if receipt["job"] and receipt["methods"] == ["lbfgs", "rank16-reuse"]:
            output = base / "20261130-vae-timed20-alternatives-01"
            for i, (method, width) in enumerate((("lbfgs", None), ("rank16-reuse", 4)), 1):
                job = retries.get("reuse[2]", retries.get("reuse", receipt["job"])) if method == "rank16-reuse" else receipt["job"]
                arm = run(output / method, f"{job}[{i}]", method, 17, width)
                arm["queued_gpu"] = "V100" if method == "rank16-reuse" and "reuse[2]" in retries else "A100"
                timed["protenix"].append(arm)
    serial_receipt = Path.home() / "dbmol-control/protenix-vae-timed20-nesso-serial-20261130a/submission.receipt.json"
    failed_methods = ()
    if "nesso" in timed and serial_receipt.is_file():
        receipt = json.loads(serial_receipt.read_bytes())
        if receipt["job"] and receipt["predecessor"] == "30489002" and receipt["methods"] == ["rank16", "dense"]:
            failed_methods = ("rank16", "dense")
            output = base / "20261130-vae-timed20-nesso-serial-01"
            for i, method in enumerate(failed_methods, 1):
                timed["nesso"][i - 1].update(status="EXIT", outcome="GPU out of memory")
                new = retries.get(f"serial[{i}]")
                arm = run(output / method, f"{new or retries.get('serial', receipt['job'])}[{i}]", method, 17, 1)
                arm["queued_gpu"] = "L40S" if new else "A100"
                if method == "dense" and retries.get("dense_deferred"):
                    arm["outcome"] = "Deferred"
                timed["nesso"].append(arm)
    control = Path.home() / "dbmol-control/protenix-vae-update100-20261202a"
    update_root = base / "20261202-vae-update100-01"
    for scorer, method, width in (("protenix", "rank16", 4), ("protenix", "dense", 4), ("nesso", "rank16", 1)):
        receipt_path = control / f"{scorer}-{method}.receipt.json"
        if not receipt_path.is_file():
            continue
        receipt = json.loads(receipt_path.read_bytes())
        path = update_root / scorer / method
        if (receipt["seed"], receipt["updates"], receipt["output"]) != (17, 100, str(path)):
            raise ValueError(f"Unexpected update-run registration in {receipt_path}")
        job = f"{receipt['job']}[{receipt['index']}]"
        new = run(path, job, method, 17, width)
        settings = new["settings"]
        if settings and (settings["source"], settings["scorer"], settings["budget_unit"], settings["updates"]) != (
                receipt["manifest"], scorer, "attempted_updates", 100):
            raise ValueError(f"Update-run contract differs from receipt for {job}")
        new["queued_gpu"] = receipt["gpu"]
        original = next(r for r in timed[scorer] if (r["method"], r["width"]) == (method, width))
        original["replacement"] = new
    standard = []
    if (root / "nesso100").is_dir():
        for method, array in zip(methods, ("30489003", "30489004", "30489005")):
            retry_key = method if method == "sgd" else "batch2_" + method
            for i, seed in enumerate((17, 18, 29), 1):
                retry = retries.get(f"{retry_key}[{i}]", retries.get(retry_key))
                arm = run(root / "nesso100" / f"seed-{seed}" / method, f"{retry or array}[{i}]", method, seed,
                          2 if method != "sgd" else None)
                if method in failed_methods and arm["status"] == "PEND":
                    if not retry:
                        arm["outcome"] = "Blocked by original pilot"
                    elif not (base / "20261130-vae-timed20-nesso-serial-01" / method / "finished.json").is_file():
                        arm["outcome"] = "Waiting for serial pilot"
                if method == "dense" and retries.get("dense_deferred"):
                    arm["outcome"] = "Deferred"
                standard.append(arm)
    replication = Path.home() / "dbmol-control/protenix-vae-nesso-seeds100-20261203a"
    replication_root = base / "20261203-vae-nesso-seeds100-01"
    pairs = {}
    if replication.is_dir():
        sgd = {r["seed"]: r for r in standard if r["method"] == "sgd"}
        newton = {17: r["replacement"] for r in timed.get("nesso", [])
                  if r["method"] == "rank16" and "replacement" in r}
        for seed, method in ((18, "rank16"), (23, "rank16"), (23, "sgd"), (29, "rank16")):
            receipt_path = replication / f"seed-{seed}-{method}.receipt.json"
            if not receipt_path.is_file():
                continue
            receipt = json.loads(receipt_path.read_bytes())
            path = replication_root / f"seed-{seed}" / method
            if (receipt["seed"], receipt["method"], receipt["updates"], receipt["output"]) != (
                    seed, method, 100, str(path)):
                raise ValueError(f"Unexpected Nesso seed registration in {receipt_path}")
            width = receipt["width"]
            fallback = (path / "batch-oom.json").is_file()
            if fallback:
                path, width = path / "serial-retry", 1
            job = f"{receipt['job']}[{receipt['index']}]"
            arm = run(path, job, method, seed, width)
            settings = arm["settings"]
            if settings and (settings["source"], settings["founder_sha256"], settings["budget_unit"],
                             settings["updates"], settings["scorer"]) != (
                    receipt["manifest"], receipt["founder_sha256"], "attempted_updates", 100, "nesso"):
                raise ValueError(f"Nesso seed contract differs from receipt for {job}")
            arm.update(queued_gpu=receipt["gpu"], serial_retry=fallback)
            (sgd if method == "sgd" else newton)[seed] = arm
        for seed in sorted(sgd.keys() & newton.keys()):
            n, g = newton[seed], sgd[seed]
            if n["settings"] and g["settings"] and any(n["settings"][k] != g["settings"][k] for k in (
                    "founder_sha256", "checkpoint", "learning_rates", "radius", "updates", "scorer")):
                raise ValueError(f"Different founders or optimizer protocols for Nesso seed {seed}")
            pairs[seed] = dict(newton=n, sgd=g)
    return dict(point_axis="update", timed=timed, standard=standard, replicationPairs=pairs,
                jointPairs=joint_pairs(base), blendPairs=blend_pairs(base), vinaPairs=vina_pairs(base))


def joint_pairs(base):
    control = Path.home() / "dbmol-control/protenix-vae-joint25-20261203a"
    pairs = {}
    for seed in (18, 29):
        registration = control / f"seed-{seed}.receipt.json"
        if not registration.is_file():
            continue
        receipt = json.loads(registration.read_bytes())
        root = base / f"20261203-vae-joint25-01/seed-{seed}/paired"
        if (receipt["seed"], receipt["output"], receipt["updates"]) != (seed, str(root), 100):
            raise ValueError(f"Unexpected joint registration in {registration}")
        job = f"{receipt['job']}[{receipt['index']}]"
        contract = root / "contract.json"
        settings = json.loads(contract.read_bytes()) if contract.is_file() else None
        if settings and (settings["source"], settings["founder_sha256"], settings["calibration"],
                        settings["target_ratio"], settings["updates"]) != (
                receipt["manifest"], receipt["founder_sha256"], "fixed_at_founder", 2.5, 100):
            raise ValueError(f"Joint objective contract differs from receipt for {job}")
        pair = dict(gpu=receipt["gpu"], status="DONE" if (root / "finished.json").is_file() else scheduler_status(job))
        for method in ("sgd", "rank16"):
            path = root / method
            history = path / "steps.jsonl"
            rows = ([json.loads(line) for line in history.read_bytes().split(b"\n")[:-1]]
                    if history.is_file() else [])
            if rows and (not settings or len(rows) > 100 or
                         any(r["update"] != i for i, r in enumerate(rows, 1))):
                raise ValueError(f"Invalid joint update sequence in {history}")
            finish = path / "finished.json"
            endpoint = json.loads(finish.read_bytes())["endpoint"] if finish.is_file() else {}
            points = []
            for i, row in enumerate(rows):
                # Row i+1 measured its input gradient. The final state is measured separately.
                metrics = rows[i+1]["center"] if i+1 < len(rows) else endpoint
                points.append([row["update"], row["relaxed_loss"], row["valid"], row["protenix_loss"],
                               row["nesso_loss"], metrics.get("weighted_nesso_to_protenix")])
            pair[method] = dict(method=method, width=1 if method == "rank16" else None,
                                points=points, settings=settings, job=job, identities=identities(root, rows))
        pairs[seed] = pair
    return pairs


def initialization_studies(base):
    def read(path):
        return json.loads(path.read_bytes())

    def history(root, arm):
        return [read(p) for p in sorted((root / arm).glob("step-*.json"))]

    home = Path.home() / "dbmol-control"
    noise = []
    panel = home / "protenix-vae-initial-noise-20261129a/founders/founders.json"
    if panel.is_file():
        config = read(panel)
        for case in config["cases"]:
            index = case["index"]
            job = f"{'30467622' if index <= 2 else '30467623'}[{index}]"
            status = scheduler_status(job)
            root = base / "20261129-vae-initial-noise-01" / f"initial-{index}"
            for arm in ("hessian", "gradient"):
                rows = history(root, arm)
                latest = rows[-1] if rows else None
                clean_path = base / "20261128-vae-backtrack60-01" / arm / f"step-{len(rows):04d}.json"
                control = read(clean_path) if latest else None
                noise.append(dict(draw=case["draw"], radius=case["requested_l2"], arm=arm, job=job,
                                  n=len(rows), target=config["updates"], scheduler=status,
                                  loss=latest["contact"] if latest else None,
                                  distance_ratio=math.dist(latest["latent"], control["latent"]) / case["realized_l2"]
                                  if latest else None))

    recovery = None
    control = home / "protenix-vae-jq1-recovery-20261130a"
    if (control / "submission.receipt.json").is_file():
        config = read(control / "ligand-recovery.json")
        receipt = read(control / "submission.receipt.json")
        root = base / "20261130-vae-jq1-recovery-01/study"
        contract = read(root / "contract.json") if (root / "contract.json").is_file() else None
        cases = [(0, 0.)] + [(draw, radius) for draw in range(1, config["directions"] + 1) for radius in config["radii"]]
        recovery = dict(job=receipt["job"], scheduler=scheduler_status(receipt["job"]), target=config["updates"], rows=[])
        for i, (draw, radius) in enumerate(cases):
            case_root = root / f"initial-{i}"
            start_path = case_root / "founder.json"
            start = read(start_path) if start_path.is_file() else None
            for arm in ("hessian", "gradient"):
                rows = history(case_root, arm)
                latest = rows[-1] if rows else start
                target = contract["target_smiles"] if contract else None
                recovery["rows"].append(dict(
                    draw=draw, radius=radius, arm=arm, n=len(rows), start_valid=start["valid"] if start else None,
                    loss=latest["contact"] if latest else None,
                    distance=math.dist(latest["latent"], contract["encoded_latent"]) if latest else None,
                    first_match=next((row["step"] for row in rows if row["smiles"] == target), None),
                    starts_at_target=start["smiles"] == target if start else None,
                    endpoint_match=latest["smiles"] == target if latest else None,
                ))
    return dict(noise=noise, recovery=recovery)


def main():
    cursors = list(map(int, sys.argv[1:]))
    if len(cursors) != len(RUNS) or min(cursors) < 0:
        raise ValueError("Expected one cached prefix length per run")
    base = Path("/work3/s234818/mosaic/runs")
    retries = retry_jobs()
    raw = io.BytesIO()
    meta = {"captured": datetime.now(timezone.utc).isoformat(), "runs": {},
            "initializationStudies": initialization_studies(base), "computeBenchmarks": compute_benchmarks(base, retries)}
    with zipfile.ZipFile(raw, "w", zipfile.ZIP_DEFLATED, compresslevel=3) as bundle:
        founders = (Path.home() / "dbmol-control" / MULTISTART_CONTROL / "founders/founders.json").read_bytes()
        bundle.writestr("init1/founders.json", founders)
        founder_cases = json.loads(founders)["cases"]
        cases = {f"{prefix}{case['index']}": {**case, "gpu_family": allocations[case["index"] - 1][1]}
                 for prefix, _, _, allocations in INITIALIZATION_ARRAYS for case in founder_cases}
        cases.update({method: {**founder_cases[2], "gpu_family": gpu} for method, (_, gpu) in VARIANTS.items()})
        cases[SADDLE_CONTINUATION] = cases["saddle-free"]
        cases.update({label: {**founder_cases[index - 1], "gpu_family": gpu}
                      for label, (index, _, gpu) in RANK16_REPEATS.items()})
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
            if label == SADDLE_CONTINUATION:
                recent = recent[SADDLE_RESUME_UPDATE:]
            ticks = [p.stat().st_mtime for p in recent[-21:]]
            seconds = (ticks[-1] - ticks[0]) / (len(ticks) - 1) if len(ticks) > 1 else None
            scheduler_id = hws[-1].parent.name if hws and not (sweep or initialization) else job
            if label == "br602" and "seed23" in retries:
                scheduler_id = retries["seed23"] + "[2]"
            meta["runs"][label] = dict(
                n=n,
                target=target,
                job=scheduler_id,
                source=str(root),
                observed={k: len(v) for k, v in histories.items()},
                scheduler=scheduler_status(scheduler_id),
                last=ticks[-1] if ticks else None,
                seconds_per_iteration=seconds,
                eta=ticks[-1] + seconds * (target - n) if seconds and n < target else None,
            )
            if label == "br602" and "seed23" in retries and hws:
                meta["runs"][label]["hardware_job"] = hws[-1].parent.name
            if label == SADDLE_CONTINUATION:
                meta["runs"][label].update(hardware_job=hws[-1].parent.name, resume_at=SADDLE_RESUME_UPDATE)
            if sweep:
                meta["runs"][label].update(rate_metadata[label])
            if label == "block-krylov16":
                meta["runs"][label].update(krylov_rank=16, hessian_proposal=label, gpu_family="A100")
            if label == "block-krylov16-sgd":
                meta["runs"][label]["gpu_family"] = "A100"
            replay = base / ARGMAX_FOLDER / f"{label}.json"
            if label in ARGMAX_RUNS and replay.is_file():
                bundle.writestr(f"{label}/argmax.json", replay.read_bytes())
            if initialization:
                meta["runs"][label]["initialization_seed"] = initialization["seed"]
                meta["runs"][label]["gpu_family"] = initialization["gpu_family"]
                if label.startswith("krylov"):
                    meta["runs"][label]["krylov_rank"] = 8
                if label in VARIANTS:
                    meta["runs"][label]["hessian_proposal"] = label
                if label == SADDLE_CONTINUATION:
                    meta["runs"][label]["hessian_proposal"] = "saddle-free"
                if label in RANK16_REPEATS:
                    meta["runs"][label].update(krylov_rank=16, hessian_proposal="block-krylov16")
        bundle.writestr("capture.json", json.dumps(meta))
    sys.stdout.write(base64.b64encode(raw.getvalue()).decode("ascii"))


if __name__ == "__main__":
    main()

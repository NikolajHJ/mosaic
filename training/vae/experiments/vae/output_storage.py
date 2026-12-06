"""Quota admission for cooperating VAE jobs on DTU LSF. Standard library only."""

from contextlib import contextmanager
from datetime import datetime
from decimal import Decimal
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
from uuid import uuid4

GIB = 1 << 30
JOB = re.compile(r"[1-9]\d*(?:\[[1-9]\d*\])?")
WORK3 = Path("/work3")


def _amount(field, *, upper=False):
    """Allow one last displayed digit of rounding in each human-readable field."""
    match = re.fullmatch(r"\s*(\d+(?:\.\d+)?)\s*(Byte|[KMGT]iB|[KMGT])\s*", field)
    if not match:
        raise ValueError(f"Invalid or unbounded quota field {field!r}")
    number, unit = match.groups()
    value = Decimal(number)
    if unit == "Byte":
        return value
    step = Decimal(1).scaleb(value.as_tuple().exponent)
    base = 1024 if unit.endswith("iB") else 1000
    return (value + step if upper else value - step) * base ** ("KMGT".index(unit[0]) + 1)


def work3_quota(text, account, pool):
    sections = re.split(r"storagepool\s+(\d+)", text)
    rows = [line.strip().split("||")
            for number, body in zip(sections[1::2], sections[2::2]) if int(number) == pool
            for line in body.splitlines() if line.strip().startswith(account + "|")]
    if len(rows) != 1 or len(rows[0]) != 3:
        raise ValueError(f"Cannot verify work3 quota for {account} in pool {pool}")
    used, limit = rows[0][1].split("|")
    files, file_limit = rows[0][2].strip().split("|")
    if file_limit.strip() != "unlimited" and int(files) >= int(file_limit):
        raise ValueError("Work3 file quota exhausted")
    return max(0, int(_amount(limit) - _amount(used, upper=True)))


def home_quota(text, now):
    rows = re.findall(r"You are using (\S+) of (\S+) quota", text)
    stamps = re.findall(r"Last Update:\s*(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d)", text)
    if len(rows) != 1 or len(stamps) != 1:
        raise ValueError("Cannot verify zhome quota and update time")
    updated = datetime.fromisoformat(stamps[0]).timestamp()
    if not 0 <= now - updated <= 6 * 3600:
        raise ValueError("Stale or future zhome quota report")
    used, limit = rows[0]
    return max(0, int(_amount(limit) - _amount(used, upper=True))), updated


def _quota(command):
    return subprocess.run([command], check=True, capture_output=True, text=True, timeout=30).stdout


def _finished(job):
    if not JOB.fullmatch(job):
        raise ValueError("Invalid reservation job ID")
    try:
        reply = subprocess.run(["bjobs", "-a", "-noheader", "-o", "stat", job],
                               capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.TimeoutExpired):
        return False
    status, error = reply.stdout.strip(), reply.stderr.strip()
    return ((reply.returncode == 0 and not error and status in ("DONE", "EXIT"))
            or (not status and error == f"Job <{job}> is not found"))


@contextmanager
def _locked(directory, job):
    # Atomic mkdir works across nodes even where flock is local to one client.
    lock = directory / "lock"
    deadline = time.monotonic() + 120
    while True:
        try:
            lock.mkdir()
            break
        except FileExistsError:
            if time.monotonic() >= deadline:
                raise TimeoutError(f"Storage reservation lock remains held at {lock}")
            time.sleep(0.1)
    owner = lock / "job"
    try:
        owner.write_text(job)
        yield
    finally:
        owner.unlink(missing_ok=True)
        lock.rmdir()


def _save(path, records):
    stage = path.with_suffix(".tmp")
    with stage.open("w") as stream:
        json.dump(records, stream, allow_nan=False)
        stream.flush()
        os.fsync(stream.fileno())
    stage.replace(path)


@contextmanager
def reserve(output, root, job, peak, margin, quota):
    """Hold a reservation until exit. quota() returns free bytes and report time."""
    if not JOB.fullmatch(job) or peak <= 0 or margin <= 0:
        raise ValueError("Expected LSF job ID and positive storage budgets")
    output, root = Path(output).resolve(), Path(root).resolve(strict=True)
    existing = next(p for p in (output, *output.parents) if p.exists())
    if not output.is_relative_to(root) or existing.stat().st_dev != root.stat().st_dev:
        raise ValueError(f"Output {output} is outside quota filesystem {root}")
    directory = root / ".mosaic-vae-storage"
    if output == root or output.is_relative_to(directory):
        raise ValueError("Specify a dedicated job output")
    directory.mkdir(mode=0o700, exist_ok=True)
    path = directory / "reservations.json"
    token = uuid4().hex
    with _locked(directory, job):
        records = json.loads(path.read_text()) if path.exists() else {}
        for row in records.values():
            old = row["job"]
            if row["peak"] <= 0 or row["margin"] <= 0:
                raise ValueError(f"Invalid reservation for job {old}")
            if row["end"] is None and old != job and _finished(old):
                row["end"] = time.time()
        headroom, updated = quota()
        records = {k: r for k, r in records.items() if r["end"] is None or r["end"] >= updated}
        reserved = sum(r["peak"] for r in records.values())
        floor = max([margin, *(r["margin"] for r in records.values())])
        free = shutil.disk_usage(existing).free
        sufficient = min(free, headroom) >= reserved + peak + floor
        conflict = any(
            r["end"] is None and r["output"] == str(output) for r in records.values())
        admitted = sufficient and not conflict
        if admitted:
            records[token] = dict(job=job, output=str(output), peak=peak, margin=margin, end=None)
        _save(path, records)
        print(json.dumps(dict(event="output_storage_check", admitted=admitted, output=str(output),
                              root=str(root), job=job, filesystem_free_bytes=free,
                              quota_free_bytes=headroom, quota_as_of=updated, reserved_bytes=reserved,
                              peak_bytes=peak, margin_bytes=floor)), flush=True)
        if conflict:
            raise RuntimeError(f"Output already reserved in {path}")
        if not sufficient:
            raise RuntimeError(f"Insufficient quota or filesystem space for {output}")
    try:
        yield
    finally:
        try:
            with _locked(directory, job):
                records = json.loads(path.read_text())
                records[token]["end"] = time.time()
                _save(path, records)
        except (OSError, ValueError, KeyError) as error:
            # Preserve the application failure. LSF status can retire this entry later.
            print(f"Could not mark storage reservation complete: {error}", file=sys.stderr)


def _budget(key, default):
    value = Decimal(os.environ.get(key, default))
    if not value.is_finite() or value <= 0:
        raise ValueError(f"{key} must be finite and positive")
    return int((value * GIB).to_integral_value(rounding="ROUND_CEILING"))


def output_reservation(arguments):
    """Choose the account ledger and quota probe from the actual output target."""
    import pwd

    # Require the full option. Reject abbreviated aliases that argparse might
    # otherwise accept as a second output and silently use instead.
    keys = [arg.split("=")[0] for arg in arguments if arg.startswith("--")]
    if [key for key in keys if "--output".startswith(key)] != ["--output"]:
        raise ValueError("Specify exactly one --output")
    index = next(i for i, arg in enumerate(arguments) if arg.split("=")[0] == "--output")
    _, equals, value = arguments[index].partition("=")
    if not equals and index + 1 < len(arguments):
        value = arguments[index + 1]
    if not value or value.startswith("--"):
        raise ValueError("Missing --output path")
    output = Path(value).resolve()
    account = pwd.getpwuid(os.getuid())
    work = (WORK3 / account.pw_name).resolve()
    home = Path(account.pw_dir).resolve()
    if output.is_relative_to(work):
        root = work
        pool = int(os.environ.get("LATENTMOL_WORK3_POOL", "6"))

        def quota():
            free = work3_quota(_quota("getquota_work3.sh"), account.pw_name, pool)
            return free, time.time() - 600  # allow for delayed BeeGFS accounting

    elif output.is_relative_to(home):
        root = home

        def quota():
            return home_quota(_quota("getquota_zhome.sh"), time.time())

    else:
        raise ValueError(f"No account quota probe for output {output}")
    job = os.environ["LSB_JOBID"]
    index = int(os.environ.get("LSB_JOBINDEX", "0"))
    if index:
        job += f"[{index}]"
    return reserve(output, root, job, _budget("LATENTMOL_OUTPUT_GIB", "0.5"),
                   _budget("LATENTMOL_MARGIN_GIB", "1"), quota)

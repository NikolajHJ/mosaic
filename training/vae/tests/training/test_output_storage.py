from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import hashlib
import json
from pathlib import Path
import runpy
import sys
from threading import Barrier, Event
import time
from types import SimpleNamespace

import pytest

from experiments.vae import output_storage as storage


def test_actual_dtu_quota_formats_and_staleness():
    text = """old storagepool 4):
        alice|42|| 0 Byte| unlimited|| 0| unlimited
    new storagepool 6):
        alice|42|| 84.78 GiB| 100.00 GiB|| 857451| 20000000"""
    assert storage.work3_quota(text, "alice", 6) == int(15.20 * storage.GIB)
    for account, pool in (("bob", 6), ("alice", 4)):
        with pytest.raises(ValueError):
            storage.work3_quota(text, account, pool)
    text = "You are using 29.82G of 30.00G quota\n(Last Update: 2026-12-06 10:04:10)"
    at = datetime(2026, 12, 6, 10, 4, 10).timestamp()
    assert storage.home_quota(text, at + 3600) == (160_000_000, at)
    with pytest.raises(ValueError, match="Stale"):
        storage.home_quota(text, at + 21601)


def test_two_simultaneous_jobs_cannot_spend_same_headroom(tmp_path, monkeypatch):
    monkeypatch.setattr(storage, "_finished", lambda job: False)
    ready, rejected = Barrier(2), Event()

    def launch(job):
        ready.wait(timeout=5)
        try:
            with storage.reserve(tmp_path / job, tmp_path, job, 50, 10, lambda: (100, time.time())):
                assert rejected.wait(5)
                return True
        except RuntimeError as exc:
            assert "Insufficient" in str(exc)
            rejected.set()
            return False

    with ThreadPoolExecutor(2) as workers:
        assert sum(workers.map(launch, ("101", "102"))) == 1


def test_completed_and_abandoned_jobs_wait_for_new_report(tmp_path, monkeypatch):
    at = time.time() - 100

    def launch(job):
        return storage.reserve(tmp_path / job, tmp_path, job, 50, 10, lambda: (100, at))

    with launch("1"):
        pass
    with pytest.raises(RuntimeError, match="Insufficient"), launch("2"):
        pass
    path = tmp_path / ".mosaic-vae-storage" / "reservations.json"
    rows = json.loads(path.read_text())
    token, = rows
    rows[token]["end"] = None  # emulate a killed worker
    path.write_text(json.dumps(rows))
    monkeypatch.setattr(storage, "_finished", lambda job: True)
    with pytest.raises(RuntimeError, match="Insufficient"), launch("2"):
        pass
    assert json.loads(path.read_text())[token]["end"] > at
    at = time.time() + 1
    with launch("2"):
        pass
    assert [row["job"] for row in json.loads(path.read_text()).values()] == ["2"]


@pytest.mark.parametrize("status,error,finished", [
    ("DONE", "", True), ("EXIT", "", True), ("", "Job <12[3]> is not found", True),
    ("", "Job <4> is not found", False), ("RUN", "", False), ("UNKWN", "", False),
    ("", "LSF unavailable", False),
])
def test_terminal_scheduler_evidence(monkeypatch, status, error, finished):
    reply = SimpleNamespace(stdout=status, stderr=error, returncode=int(bool(error)))
    monkeypatch.setattr(storage.subprocess, "run", lambda *a, **kw: reply)
    assert storage._finished("12[3]") is finished


def test_actual_launcher_blocks_low_quota_then_runs_inside_reservation(tmp_path, monkeypatch):
    launcher = Path(storage.__file__).with_name("run_checkpoint_comparison.sh")
    code = launcher.read_text().split("<<'PY'\n")[1].rsplit("\nPY", 1)[0]
    helper = tmp_path / "helper.py"
    helper.write_text('def resolve_visibility(env): return {"selected_cuda_visible_devices": "0"}')
    config = tmp_path / "config"
    config.write_text(json.dumps(dict(hpc_cuda_ownership_helper=str(helper),
                                      hpc_cuda_ownership_sha256=hashlib.sha256(helper.read_bytes()).hexdigest())))
    user = SimpleNamespace(pw_dir=str(tmp_path), pw_name="alice")
    monkeypatch.setitem(sys.modules, "pwd", SimpleNamespace(getpwuid=lambda uid: user))
    monkeypatch.setattr(storage.os, "getuid", lambda: 42, raising=False)
    monkeypatch.setenv("LSB_JOBID", "123")
    monkeypatch.setenv("LSB_JOBINDEX", "0")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monkeypatch.setenv("LATENTMOL_OUTPUT_GIB", "0.5")
    monkeypatch.setenv("LATENTMOL_MARGIN_GIB", "1")
    monkeypatch.setattr(storage.shutil, "disk_usage", lambda _: SimpleNamespace(free=20 * storage.GIB))
    monkeypatch.setattr(sys, "argv", ["-", "--config", str(config), "--output", str(tmp_path / "out")])
    stamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    used = "29.82"
    calls = []

    def probe(command):
        assert command == "getquota_zhome.sh"
        return f"You are using {used}G of 30.00G quota\nLast Update: {stamp}"

    def run(*args, **kwargs):
        path = tmp_path / ".mosaic-vae-storage" / "reservations.json"
        calls.extend(json.loads(path.read_text()).values())

    monkeypatch.setattr(storage, "_quota", probe)
    monkeypatch.setattr(runpy, "run_module", run)
    with pytest.raises(RuntimeError, match="Insufficient"):
        exec(code, {})
    assert not calls
    used = "22.00"
    exec(code, {})
    assert len(calls) == 1 and calls[0]["end"] is None


def test_sequential_work3_runs_from_home_share_a_ledger(tmp_path, monkeypatch):
    home, work = tmp_path / "home", tmp_path / "work" / "alice"
    home.mkdir()
    work.mkdir(parents=True)
    monkeypatch.chdir(home)
    user = SimpleNamespace(pw_dir=str(home), pw_name="alice")
    monkeypatch.setitem(sys.modules, "pwd", SimpleNamespace(getpwuid=lambda uid: user))
    monkeypatch.setattr(storage.os, "getuid", lambda: 42, raising=False)
    monkeypatch.setattr(storage, "WORK3", work.parent)
    monkeypatch.setenv("LSB_JOBID", "123")
    monkeypatch.setenv("LATENTMOL_OUTPUT_GIB", "0.5")
    monkeypatch.setenv("LATENTMOL_MARGIN_GIB", "1")
    monkeypatch.setenv("LATENTMOL_WORK3_POOL", "4")

    def probe(command):
        assert command == "getquota_work3.sh"
        return "storagepool 4):\nalice|42|| 84.78 GiB| 100.00 GiB|| 123| 20000000"

    monkeypatch.setattr(storage, "_quota", probe)
    monkeypatch.setattr(storage.shutil, "disk_usage", lambda _: SimpleNamespace(free=2 * storage.GIB))
    for output in ("first", "second"):
        with storage.output_reservation(["--output", str(work / output)]):
            pass
    with pytest.raises(RuntimeError, match="Insufficient"), storage.output_reservation(
            ["--output", str(work / "third")]):
        pass
    with pytest.raises(ValueError, match="No account quota probe"):
        storage.output_reservation(["--output", str(work / ".." / "bob")])

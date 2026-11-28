"""Collect committed DTU step records incrementally, preserving the immutable prefix."""

import base64
import io
import json
import os
from pathlib import Path, PurePosixPath
import subprocess
import tempfile
import zipfile

from collect import BENCHMARK_FILES, RUNS


def atomic(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        pending = Path(stream.name)
        stream.write(data)
    try:
        os.replace(pending, path)
    finally:
        pending.unlink(missing_ok=True)


def read(path):
    return json.loads(path.read_bytes())


def fetch(cache):
    receipt = cache / "capture.json"
    previous = read(receipt)["runs"] if receipt.exists() else {}
    cursor = [previous.get(k, {}).get("n", 0) for k in RUNS]
    connector = os.environ.get("DTU_HPC", str(Path.home() / "DTU-HPC/helper-v1/dtu-hpc.exe"))
    command = "bash -lc 'python3 - " + " ".join(str(int(n)) for n in cursor) + "'"
    result = subprocess.run(
        [connector, "exec", "--timeout", "120", command],
        input=Path(__file__).with_name("collect.py").read_bytes(),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        timeout=145,
    )
    if result.returncode:
        raise RuntimeError(result.stderr.decode(errors="replace")[-1500:] or "DTU connector failed")
    with zipfile.ZipFile(io.BytesIO(base64.b64decode(result.stdout.strip(), validate=True))) as bundle:
        capture = json.loads(bundle.read("capture.json"))
        incoming = {}
        benchmark_paths = {"benchmark/" + item for item in BENCHMARK_FILES}
        for name in bundle.namelist():
            parts = PurePosixPath(name).parts
            if name == "capture.json":
                continue
            if (not parts or (parts[0] not in RUNS and name not in benchmark_paths)
                    or ".." in parts or "\\" in name):
                raise ValueError("Unexpected receipt path")
            path = cache.joinpath(*parts)
            data = bundle.read(name)
            json.loads(data)
            if path.exists():
                if data != path.read_bytes():
                    raise ValueError("Archived evidence changed: " + name)
            else:
                incoming[path] = data
        for path, data in incoming.items():
            atomic(path, data)
        atomic(receipt, json.dumps(capture, indent=2).encode())
    return capture

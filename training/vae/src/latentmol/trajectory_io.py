"""Lossless storage for optimization logs and batches of saved states."""

import gzip
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np


def _trace_paths(path):
    path = Path(path)
    if path.suffix == ".gz":
        path = path.with_suffix("")
    if path.suffix != ".jsonl":
        raise ValueError("Expected .jsonl or .jsonl.gz")
    return path, path.with_suffix(".jsonl.gz")


def create_trace(path):
    """Create a gzip stream exclusively, retaining the optimizer's flush calls."""
    old, compressed = _trace_paths(path)
    if old.exists():
        raise FileExistsError(old)
    return gzip.open(compressed, "xt", encoding="utf-8", compresslevel=4)


def read_trace(path):
    """Stream decoded records from either generation of the log."""
    plain, compressed = _trace_paths(path)
    if plain.exists() and compressed.exists():
        raise ValueError(f"Ambiguous trace: both {plain} and {compressed} exist")
    if compressed.exists():
        stream = gzip.open(compressed, "rt", encoding="utf-8")
    else:
        stream = plain.open(encoding="utf-8")
    with stream:
        for line in stream:
            yield json.loads(line)


def write_states(directory, *, steps, metadata=None, **arrays):
    """Publish one compressed states-*.npz block, readable by ordinary np.load.

    Each array has a leading row per step. Pass shared indices and other
    static fields in metadata. Preserve dtypes without pickle.
    The destination filesystem must support hard links for exclusive publication.
    """
    steps = np.asarray(steps)
    if (steps.ndim != 1 or not steps.size or steps.dtype.kind not in "iu"
            or steps[0] < 0 or np.any(steps[1:] <= steps[:-1])):
        raise ValueError("Expected a strictly increasing vector of nonnegative integer steps")
    batch = {name: np.asarray(value) for name, value in arrays.items()}
    if not batch or any(array.ndim == 0 or len(array) != len(steps) for array in batch.values()):
        raise ValueError("Expected one row per step")
    for name, value in (metadata or {}).items():
        if name in batch:
            raise ValueError(f"Metadata shadows state array {name}")
        batch[name] = np.asarray(value)
    if any(not name.isidentifier() or name in ("steps", "file", "allow_pickle")
           or array.dtype.hasobject for name, array in batch.items()):
        raise ValueError("Expected named non-object arrays")
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"states-{steps[0]:06d}-{steps[-1]:06d}.npz"
    if path.exists():
        raise FileExistsError(path)
    stage = NamedTemporaryFile(dir=directory, suffix=".tmp", delete=False)
    try:
        with stage:
            np.savez_compressed(stage, steps=steps, **batch)
            stage.flush()
            os.fsync(stage.fileno())
        os.link(stage.name, path)
    finally:
        Path(stage.name).unlink(missing_ok=True)
    return path

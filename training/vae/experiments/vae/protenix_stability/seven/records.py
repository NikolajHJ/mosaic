"""Join model outputs by the exact FP32 latent bytes used by the decoder."""

import hashlib
import os
from pathlib import Path

import numpy as np


MODELS = {
    "tiny": ("contact", "protenix"),
    "mini_default": ("contact", "protenix"),
    "base_v1": ("contact", "protenix"),
    "mini_esm": ("contact", "protenix"),
    "boltz_contact": ("contact", "boltz"),
    "boltz_affinity": ("affinity", "boltz"),
    "nesso": ("affinity", "nesso"),
}


def key(point):
    vector = np.asarray(point, dtype="<f4").reshape(-1)
    if vector.shape != (256,) or not np.isfinite(vector).all():
        raise ValueError("Expected 256 finite latent coordinates")
    return hashlib.sha256(vector.tobytes()).hexdigest()


def panel_points(cases):
    """Preserve acquisition order and score a shared endpoint just once."""
    calibration = {key(row["z"]): row["z"] for row in cases["calibration"]}
    endpoints = {key(row[name]): row[name] for row in cases["intervals"] for name in ("left", "right")}
    if calibration.keys() & endpoints.keys() or len(calibration) != len(cases["calibration"]):
        raise ValueError("Calibration and evaluation points must be distinct")
    return {**calibration, **endpoints}


def save_records(path, records, model, checkpoint_sha, cases_sha):
    if model not in MODELS or not records:
        raise ValueError("Require a named scorer and its observations")
    ids = list(records)
    scores = np.asarray([records[k][0] for k in ids], dtype=np.float64)
    gradients = np.asarray([np.asarray(records[k][1]).reshape(-1) for k in ids], dtype=np.float32)
    if gradients.shape != (len(ids), 256) or not (np.isfinite(gradients).all() and np.isfinite(scores).all()):
        raise ValueError("Missing or nonfinite native scores or gradients")
    path = Path(path)
    tmp = path.with_suffix(".npz.tmp")
    with tmp.open("xb") as stream:
        np.savez_compressed(stream, ids=ids, scores=scores, gradients=gradients, model=model,
                            checkpoint_sha=checkpoint_sha, cases_sha=cases_sha)
    os.replace(tmp, path)

"""Calibrate constant learning-rate pairs on saved, same-center gradient and Hessian arrays."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import zipfile

import numpy as np

from .curvature import newton_direction, PROPORTIONAL_EIGEN_FLOOR

SGD_RATES = (0.01, 0.0774264, 0.599484, 4.64159, 12.9155, 50., 100.)


def distribution(values):
    values = np.asarray(values, dtype=float)
    return dict(mean=float(values.mean()), q10=float(np.quantile(values, .1)),
                median=float(np.median(values)), q90=float(np.quantile(values, .9)),
                minimum=float(values.min()), maximum=float(values.max()))


def calibrate(archive):
    selected = []
    seen = set()
    with zipfile.ZipFile(archive) as bundle:
        records = json.loads(bundle.read("rows.json"))
        for record in records:
            def array(name):
                return np.load(io.BytesIO(bundle.read(f"{record['prefix']}/{name}.npy")), allow_pickle=False)

            z = array("z")
            key = (record["study"], hashlib.sha256(z.tobytes()).hexdigest())
            if key in seen:
                continue
            seen.add(key)
            g = array("gradient")
            direction, _, _, _ = newton_direction(array("hessian_raw"), g, radius=None,
                                                  minimum_eigenvalue=PROPORTIONAL_EIGEN_FLOOR)
            norm_g, norm_h = float(np.linalg.norm(g)), float(np.linalg.norm(direction))
            if not (norm_g > 0 and norm_h > 0):
                raise ValueError("Undefined calibration ratio")
            selected.append(dict(**record, center_sha256=key[1], gradient=norm_g, newton=norm_h,
                                 local_ratio=norm_g/norm_h))
    profiles = {}
    for study in ("independent", "matched"):
        rows = [r for r in selected if r["study"] == study]
        profiles[study] = dict(centers=len(rows), **{k:distribution([r[k] for r in rows])
                                                     for k in ("gradient","newton","local_ratio")})
    # Give each historical trajectory half the weight. This exactly matches its mixture's mean length.
    g = float(np.mean([p["gradient"]["mean"] for p in profiles.values()]))
    h = float(np.mean([p["newton"]["mean"] for p in profiles.values()]))
    ratio = g/h
    plan = dict(method="proportional-damped-newton-v1", updates=200, fd_step=0.0025,
                eigenvalue_floor_fraction=0.001, minimum_eigenvalue=PROPORTIONAL_EIGEN_FLOOR,
                trust_radius=None, gradient_mean=g, newton_mean=h,
                hessian_lr_over_sgd_lr=ratio, profiles=profiles, candidate_records=len(records),
                calibration_input_sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),
                rates=[dict(gradient=lr,hessian=lr*ratio) for lr in SGD_RATES])
    return plan, selected


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    plan, selected = calibrate(args.archive)
    for name, value in (("rate-plan.json", plan), ("calibration-centers.json", selected)):
        (args.output / name).write_text(json.dumps(value, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    print(json.dumps(plan, indent=2))

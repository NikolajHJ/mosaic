"""Fixed realized latent L2 comparisons on the relaxed contact objective."""
import os
import time

import numpy as np
import torch

from latentmol.design.latent_protenix import evaluate_point
from latentmol.experiments import file_sha256, write_json
from .curvature import dense_hessian, newton_direction
from .one_update import STEP
from .trajectory import ARMS, read_state

LENGTHS = (0.001, 0.01, 0.05, 0.20, 0.75)
UPDATES = 200
REL_TOL = 0.005
NO_REPAIR = (None, {"status": "disabled_for_relaxed_contact"})


def endpoint(point, direction, length):
    direction = np.asarray(direction, dtype=np.float64)
    norm = np.linalg.norm(direction)
    if not np.isfinite(norm) or norm == 0:
        raise FloatingPointError("Cannot normalize a zero or nonfinite direction")
    candidate = (point + (length / norm) * direction).astype(np.float32)
    displacement = candidate.astype(np.float64) - point
    actual = float(np.linalg.norm(displacement))
    if not np.isclose(actual, length, rtol=REL_TOL, atol=0.):
        raise ValueError("FP32 endpoint misses the requested length")
    return candidate, displacement, actual


def one_pair(previous, step, length, model, scorer, active, design, segment):
    start = time.monotonic()
    z = {a: np.asarray(previous[a]["latent"], dtype=np.float32) for a in ARMS}

    def score(point):
        value = evaluate_point(model, scorer, torch.from_numpy(point[None]), active, design, step-1,
                               target_bundle=NO_REPAIR)
        return float(value["binding"]), value["binding_gradient"].numpy().ravel().astype(float)

    centers = {a: score(z[a]) for a in ARMS}
    if step == 1:
        print(f"Both frozen centers scored at L2 {length:g}. Starting 512 Hessian probes.", flush=True)

    def probe(p):
        loss, gradient = score(p)
        return gradient, loss

    t0 = time.monotonic()
    raw, probes = dense_hessian(z["hessian"], probe, STEP)
    t1 = time.monotonic()
    direction, symmetric, spectrum, info = newton_direction(raw, centers["hessian"][1], design.max_step_norm)
    t2 = time.monotonic()
    directions = {"hessian": direction, "gradient": -centers["gradient"][1]}
    arms = {}
    for a in ARMS:
        center, gradient = centers[a]
        point, delta, distance = endpoint(z[a], directions[a], length)
        loss, _ = score(point)
        predicted = float(gradient @ delta)
        if a == "hessian":
            predicted += .5 * float(delta @ symmetric @ delta)
        arms[a] = dict(step=step, latent=point.tolist(), center=center, contact=loss,
                       center_replay_delta=center-previous[a]["contact"],
                       change=loss-previous[a]["contact"], local_change=loss-center,
                       displacement=distance, path=previous[a].get("path", 0.)+distance,
                       gradient_norm=float(np.linalg.norm(gradient)), predicted=predicted,
                       calls=dict(center=1, probes=512 if a=="hessian" else 0, endpoint=1))
    h, g = (arms[a]["displacement"] for a in ARMS)
    gap = abs(h-g)/min(h,g)
    if gap > REL_TOL:
        raise ValueError("Mismatch between the realized arm displacements")
    archive = segment / f"hessian-{step:04d}.npz"
    with archive.open("xb") as f:
        np.savez_compressed(f, raw=raw, eigenvalues=spectrum, direction=direction,
                            hessian_gradient=centers["hessian"][1], gradient=centers["gradient"][1],
                            hessian_center=z["hessian"], gradient_center=z["gradient"],
                            offsets=probes["offsets"], probe_losses=probes["probe_losses"])
    return dict(step=step, length=length, relative_gap=gap, arms=arms, curvature=info,
                job=os.environ["LSB_JOBID"], index=os.environ.get("LSB_JOBINDEX"),
                matrix_file=str(archive.relative_to(segment.parent.parent)), matrix_sha256=file_sha256(archive),
                seconds=dict(construction=t1-t0, solve=t2-t1, total=time.monotonic()-start))


def run_fixed(args, founder, model, scorer, active, design, segment, check_frozen):
    pairs = args.output / "pairs"
    pairs.mkdir(exist_ok=True)
    files = sorted(pairs.glob("step-*.json"))
    if len(files)>UPDATES or [p.name for p in files] != [f"step-{i:04d}.json" for i in range(1,len(files)+1)]:
        raise ValueError("Noncontiguous fixed-length history")
    previous = read_state(files[-1])["arms"] if files else dict.fromkeys(ARMS, founder)
    for i in range(len(files)+1, UPDATES+1):
        pair = one_pair(previous, i, args.fixed_length, model, scorer, active, design, segment)
        write_json(pairs / f"step-{i:04d}.json", pair)
        previous = pair["arms"]
        print(f"paired step {i}/{UPDATES} · L2 {args.fixed_length:g} · relaxed loss "
              f"{previous['hessian']['contact']:.7f}/{previous['gradient']['contact']:.7f}", flush=True)
        if i % 50 == 0:
            check_frozen()
    return previous

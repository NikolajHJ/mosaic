"""Coupled line search for two trajectories with matched realized latent L2 distances."""

from collections import Counter
import os
import time

import numpy as np
import torch

from latentmol.design.latent_protenix import evaluate_point, hard_from_graph
from latentmol.experiments import file_sha256, write_json
from experiments.vae.protenix_stability.replay import _observe
from .curvature import dense_hessian, newton_direction
from .direction_panel import run_panel
from .one_update import SCALES, STEP, losses


from .paired_search import ARMS, REL_TOL, matched_search


UPDATES = 200


def one_pair(previous, step, model, scorer, active, design, segment):
    start = time.monotonic()
    radius = previous["hessian"]["next_radius"]
    if radius != previous["gradient"]["next_radius"]:
        raise ValueError("Unequal trust radii")
    calls = {a:Counter() for a in ARMS}
    z = {a:np.array(previous[a]["latent"], dtype=np.float32) for a in ARMS}

    def evaluate(a, point, phase, target=None):
        calls[a][phase] += 1
        return evaluate_point(model, scorer, torch.from_numpy(point[None]), active, design, step-1,
                              target_bundle=target)

    centers = {a:evaluate(a, z[a], "center") for a in ARMS}
    if any(v["repair"]["status"] != "already_valid" or v["target_bundle"][0] is not None for v in centers.values()):
        raise ValueError("Unexpected repair objective at committed center")
    gradients = {a:v["gradient"].numpy().ravel().astype(float) for a,v in centers.items()}
    base = {a:losses(centers[a])["total"] for a in ARMS}

    def probe(point):
        v = evaluate("hessian", point, "probes", centers["hessian"]["target_bundle"])
        return v["gradient"].numpy().ravel(), losses(v)["total"]

    build_start = time.monotonic()
    raw, probes = dense_hessian(z["hessian"], probe, STEP)
    build_seconds = time.monotonic() - build_start
    d, symmetric, spectrum, curvature = newton_direction(raw, gradients["hessian"], radius)
    g = gradients["gradient"]
    norm = np.linalg.norm(g)
    steepest = -g * min(design.learning_rate, radius/norm) if norm else np.zeros_like(g)

    def assess(a, p):
        v = evaluate(a, p, "trial", centers[a]["target_bundle"])
        obs = _observe(v["graph"], centers[a]["graph"], active, model.spec)
        terms = losses(v)
        change = terms["total"] - base[a]
        delta = p.astype(float) - z[a]
        linear = float(gradients[a] @ delta)
        predicted = linear + (.5 * float(delta @ symmetric @ delta) if a=="hessian" else 0.)
        return v, dict(actual=change, linear=linear, predicted=predicted, **terms, **obs,
                       individually_acceptable=bool(obs["valid"] and change < -1e-7))

    trials, selected = matched_search(z, dict(hessian=d, gradient=steepest), assess, SCALES)
    accepted = selected is not None
    next_radius = min(design.max_step_norm, 2*radius) if accepted else max(1e-6, radius/4)
    arms = {}
    for a in ARMS:
        p, v = selected[a] if accepted else (z[a], centers[a])
        obs = _observe(v["graph"], centers[a]["graph"], active, model.spec)
        hard_score = previous[a]["hard_contact"]
        if any(obs["hard_changes_from_previous"].values()):
            with torch.no_grad():
                calls[a]["hard"] += 1
                hard_score = float(scorer(hard_from_graph(v["graph"]).to_relaxed(model.spec))[0])
        arms[a] = dict(arm=a, step=step, accepted=accepted, accepted_updates=previous[a]["accepted_updates"]+int(accepted),
                       **losses(v), **obs, hard_contact=hard_score, latent=p.tolist(), next_radius=next_radius,
                       center_loss=base[a], center_replay_delta=base[a]-previous[a]["total"],
                       displacement=float(np.linalg.norm(p.astype(float)-z[a])), calls=dict(calls[a]))
    if calls["hessian"]["probes"] != 512:
        raise ValueError("Incomplete Hessian")
    path = segment / f"hessian-{step:04d}.npz"
    with path.open("xb") as stream:
        np.savez_compressed(stream, z=z["hessian"], gradient=gradients["hessian"], hessian_raw=raw,
                            eigenvalues=spectrum, direction=d, endpoint=np.array(arms["hessian"]["latent"], np.float32),
                            **probes)
    return dict(step=step, job=os.environ["LSB_JOBID"], accepted=accepted, radius=radius,
                proposed_norms=dict(hessian=float(np.linalg.norm(d)), gradient=float(np.linalg.norm(steepest))),
                trials=trials, arms=arms, curvature=curvature, matrix_file=str(path.relative_to(segment.parent.parent)),
                matrix_sha256=file_sha256(path), construction_seconds=build_seconds, seconds=time.monotonic()-start)


def run_pairs(args, state, model, scorer, active, design, segment, check_frozen):
    from .trajectory import read_state

    directory = args.output / "pairs"
    directory.mkdir(exist_ok=True)
    files = sorted(directory.glob("step-*.json"))
    if [p.name for p in files] != [f"step-{i:04d}.json" for i in range(1,len(files)+1)] or len(files)>UPDATES:
        raise ValueError("Noncontiguous paired history")
    current = read_state(files[-1])["arms"] if files else dict.fromkeys(ARMS, state)
    if not (args.output/"same-center.json").exists():
        panel = read_state(args.equal_length_panel)
        write_json(args.output/"same-center.json", run_panel(model, active, panel, args.panel_matrices, scorer, design))
    for step in range(len(files)+1, UPDATES+1):
        pair = one_pair(current, step, model, scorer, active, design, segment)
        path = directory / f"step-{step:04d}.json"
        if path.exists():
            raise FileExistsError(path)
        write_json(path, pair)
        current = pair["arms"]
        print(f"paired {step}/{UPDATES}, moves={current['hessian']['accepted_updates']}, "
              f"L2={current['hessian']['displacement']:.8g}/{current['gradient']['displacement']:.8g}, "
              f"loss={current['hessian']['total']:.7f}/{current['gradient']['total']:.7f}", flush=True)
        if step % 50 == 0:
            check_frozen()
    return current

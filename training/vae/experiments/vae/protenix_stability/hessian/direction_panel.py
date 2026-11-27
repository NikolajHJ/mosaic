"""Same-center, equal-length slices along saved Hessian and steepest descent directions."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from latentmol.design.latent_protenix import evaluate_point
from latentmol.evaluation.evaluate import load_model
from latentmol.experiments import file_sha256
from latentmol.graph_policy import graph_from_decoder
from .curvature import newton_direction


def cosine(x, y):
    x, y = np.ravel(x).astype(float), np.ravel(y).astype(float)
    nx, ny = float(np.linalg.norm(x)), float(np.linalg.norm(y))
    if not np.isfinite(nx + ny) or x.shape != y.shape:
        raise ValueError("Invalid direction comparison")
    return dict(cosine=float(np.clip((x @ y) / (nx * ny), -1., 1.)) if nx and ny else None,
                hessian_norm=nx, gradient_norm=ny)


@torch.no_grad()
def native_features(model, point, active):
    decoded = model.decode(torch.from_numpy(point[None]))
    graph = graph_from_decoder(decoded, model.spec, temperature=1., fixed_active=active)
    atoms = graph.atoms[0, active, 1:]
    q = graph.charges[0, active] @ atoms.new_tensor(model.spec.formal_charges)
    absence = graph.bonds[0, active][:, active, 0]
    bonds = 1 - .5 * (absence + absence.T)
    bonds.fill_diagonal_(0)
    return {k: v.numpy().astype(float).ravel() for k, v in
            (("element", atoms), ("expected_charge", q), ("bond_presence", bonds))}


def run_panel(model, active, panel, source, scorer=None, design=None):
    answers = []
    for entry in panel["centers"]:
        path = source / entry["matrix"]
        if file_sha256(path) != entry["sha256"]:
            raise ValueError(f"Saved matrix changed at {path}")
        with np.load(path, allow_pickle=False) as data:
            z, g, d = [data[k] for k in ("z", "gradient", "direction")]
            replay = newton_direction(data["hessian_raw"], g, entry["radius"])[0]
            np.testing.assert_allclose(d, replay, rtol=1e-7, atol=1e-10)
        directions = [v / np.linalg.norm(v) for v in (d, -g)]
        center = native_features(model, z, active)
        row = dict(step=entry["step"], latent=cosine(d, -g), slices=[])
        if scorer is not None:
            def score(point, target=None):
                return evaluate_point(model, scorer, torch.from_numpy(point[None]), active,
                                      design, entry["step"]-1, target_bundle=target)
            base = score(z)
            if base["repair"]["status"] != "already_valid":
                raise ValueError("Expected a valid saved center")
            row["center_contact"] = float(base["binding"])
            row["saved_center_contact"] = entry["center_contact"]
            row["native_gradient_replay_cosine"] = cosine(base["gradient"].numpy(), g)["cosine"]
        for radius in panel["radii"]:
            points = [(z + radius * u).astype(np.float32) for u in directions]
            deltas = [p.astype(float) - z for p in points]
            displacements = cosine(*deltas)
            if max(abs(displacements[k] / radius - 1) for k in ("hessian_norm", "gradient_norm")) > .0025:
                raise ValueError("Unresolved equal-length slice")
            features = [native_features(model, p, active) for p in points]
            h, g_features = [{k:v[k]-center[k] for k in center} for v in features]
            metrics = {k:cosine(h[k], g_features[k]) for k in center}
            metrics["combined"] = cosine(np.concatenate(list(h.values())), np.concatenate(list(g_features.values())))
            trial = dict(radius=radius, latent=displacements, features=metrics)
            if scorer is not None:
                values = [score(p, base["target_bundle"]) for p in points]
                trial["contact_delta"] = dict(zip(("hessian","gradient"),
                    [float(v["binding"])-row["center_contact"] for v in values]))
            row["slices"].append(trial)
        answers.append(row)
    return dict(centers=answers, native_calls=len(answers)*(1+2*len(panel["radii"])) if scorer is not None else 0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("panel", "matrices", "checkpoint", "output"):
        parser.add_argument("--" + name, required=True, type=Path)
    args = parser.parse_args()
    panel = json.loads(args.panel.read_bytes())
    if file_sha256(args.checkpoint) != panel["checkpoint_sha256"]:
        raise ValueError("Checkpoint differs from the saved panel")
    torch.set_num_threads(4)
    model, _ = load_model(args.checkpoint, "cpu")
    model.eval().requires_grad_(False)
    active = torch.zeros(model.spec.max_nodes, dtype=torch.bool)
    active[panel["active"]] = True
    with args.output.open("x") as out:
        json.dump(run_panel(model, active, panel, args.matrices), out, indent=2, allow_nan=False)

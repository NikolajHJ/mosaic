"""Acquire matched fixed-context scores and decoder-to-latent gradients, one frozen model at a time."""

import argparse
import json
import os
from pathlib import Path
import time

import numpy as np
import torch

from latentmol.design.latent_protenix import choose_active
from latentmol.evaluation.evaluate import load_model
from latentmol.experiments import file_sha256, write_json
from ..ensemble_replay import founder_record
from ..replay import _decode
from .records import MODELS, key, panel_points, save_records


def evaluate(model, scorer, active, point):
    z = torch.as_tensor(point, dtype=torch.float32).reshape(1, -1).clone().requires_grad_()
    loss, _ = scorer(_decode(model, z, active))
    if loss.ndim or not torch.isfinite(loss):
        raise ValueError("Expected one finite native loss")
    gradient, = torch.autograd.grad(loss, z)
    if not gradient.isfinite().all():
        raise ValueError("Nonfinite latent derivative")
    return float(loss.detach()), gradient.detach().reshape(-1)


def check_derivative(model, scorer, active, z):
    """Confirm local slope by repeatable central differences along the latent gradient."""
    center, gradient = evaluate(model, scorer, active, z)
    magnitude = float(gradient.double().norm())
    if magnitude <= 1e-8:
        raise ValueError("Native calibration gradient is unresolved")
    direction = gradient / magnitude
    repeat, _ = evaluate(model, scorer, active, z)
    repeat_noise = abs(repeat - center)
    if repeat_noise > 1e-5 * max(1., abs(center)):
        raise ValueError("Frozen scorer did not repeat its calibration score")
    # Require displacement large enough to clear numerical noise and two
    # consecutive epsilon values that recover the signed analytic slope.
    floor = max(repeat_noise * 4, 2 * np.finfo(np.float32).eps * max(.1, abs(center)))
    trace = []
    for h in (.032, .016, .008, .004, .002, .001):
        up, _ = evaluate(model, scorer, active, z + h * direction)
        down, _ = evaluate(model, scorer, active, z - h * direction)
        slope = (up - down) / (2 * h)
        passed = bool(abs(up - down) > floor and abs(slope - magnitude) <= .15 * magnitude)
        trace.append(dict(h=h, plus=up, minus=down, slope=slope, passed=passed))
        if len(trace) > 1 and trace[-2]["passed"] and passed:
            break
    return dict(center=center, analytic=magnitude, repeat_noise=repeat_noise, differences=trace,
                passed=len(trace) > 1 and trace[-1]["passed"] and trace[-2]["passed"])


def run(args):
    job = os.environ.get("LSB_JOBID", "")
    if not job.isdigit() or file_sha256(args.plan) != args.plan_sha256:
        raise ValueError("Require an allocated job and the sealed plan")
    plan = json.loads(args.plan.read_bytes())
    for path, sha in ((args.cases, "cases_sha256"), (args.checkpoint, "checkpoint_sha256"),
                      (args.native, "mosaic_config_sha256")):
        if file_sha256(path) != plan[sha]:
            raise ValueError(f"Changed input {path}")
    cases = json.loads(args.cases.read_bytes())
    native = json.loads(args.native.read_bytes())
    torch.set_num_threads(4)
    model, meta = load_model(args.checkpoint, "cpu")
    model.eval().requires_grad_(False)
    if meta["continuation"]["updates"] != cases["checkpoint_update"]:
        raise ValueError("Unexpected VAE checkpoint")
    z = torch.tensor(cases["founder"], dtype=torch.float32).reshape(1, -1)
    with torch.no_grad():
        active = choose_active(model.decode(z), model.spec, 25)
    founder = founder_record(model, z, active)
    points = panel_points(cases)
    report = dict(model=args.model, status="starting", job=job, cases_sha=plan["cases_sha256"],
                  checkpoint_sha=plan["checkpoint_sha256"], active_slots=active.nonzero().flatten().tolist(),
                  founder=founder["smiles"], n_points=len(points), acquired=0, larger_is_better=False,
                  derivative_diagnostic="not_requested", derivative_checks=[])
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    receipt = out / "summary.json"
    write_json(receipt, report)
    started = time.monotonic()
    try:
        if args.model in ("boltz_contact", "boltz_affinity"):
            from .boltz import open_scorer
        else:
            from .protenix import open_scorer
        with open_scorer(args.model, plan=plan, native=native, model=model, active=active,
                         founder=founder, out=out) as scorer:
            report["status"] = "scoring"
            write_json(receipt, report)
            marker = os.environ.get("DBMOL_LAUNCH_READY")
            if marker and not Path(marker).exists():
                write_json(Path(marker), dict(status="models_and_inputs_ready", job_id=job,
                                              nonce=os.environ["DBMOL_LAUNCH_NONCE"]))
            rows = {}
            for identifier, point in points.items():
                value, grad = evaluate(model, scorer, active, point)
                rows[identifier] = value, grad.numpy()
                if len(rows) % 10 == 0:
                    report["acquired"] = len(rows)
                    write_json(receipt, report)
            if getattr(args, "derivative_diagnostic", False):
                # Optional probe on one calibration state after all requested
                # panel gradients have been acquired. A mismatch is telemetry.
                strongest = max(cases["calibration"], key=lambda row: np.linalg.norm(rows[key(row["z"])][1]))
                state_id = strongest["id"]
                try:
                    check = check_derivative(model, scorer, active, torch.tensor(strongest["z"]))
                except (ValueError, RuntimeError) as exc:
                    check = dict(passed=False, error=f"{type(exc).__name__}: {exc}")
                report["derivative_diagnostic"] = "recorded"
                report["derivative_checks"].append(dict(state_id=state_id, **check))
        if any(param.grad is not None for param in model.parameters()):
            raise RuntimeError("Frozen VAE accumulated parameter gradients")
        save_records(out / (args.model + ".npz"), rows, args.model, plan["checkpoint_sha256"], plan["cases_sha256"])
        report.update(status="completed", acquired=len(rows), seconds=time.monotonic() - started)
    except Exception as exc:
        report.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        write_json(receipt, report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("plan", "cases", "checkpoint", "native", "output"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--plan-sha256", required=True)
    parser.add_argument("--model", choices=[k for k in MODELS if k not in ("tiny", "nesso")], required=True)
    parser.add_argument("--derivative-diagnostic", action="store_true",
                        help="Record a finite-difference probe after scoring without applying a pass threshold")
    run(parser.parse_args())

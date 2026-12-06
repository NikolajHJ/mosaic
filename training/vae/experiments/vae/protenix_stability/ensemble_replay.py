"""Paired native contact and affinity replay on frozen, preselected latent chords.

The Nesso worker and its complete Python source come from the independently
sealed BRD4 blend release. It checks the actual founder atom permutation,
reference crop and discrete-score parity. Subsequent calls evaluate relaxed
probabilities using that same fixed crop and founder conformer.
"""

import argparse
from collections import Counter
from importlib.util import module_from_spec, spec_from_file_location
import json
import math
import os
from pathlib import Path
from statistics import median

import torch

from latentmol.chemistry import inspect_graph
from latentmol.design.latent_protenix import choose_active, hard_from_graph
from latentmol.evaluation.evaluate import load_model
from latentmol.experiments import file_sha256, write_json
from latentmol.guidance.mosaic_protenix import MosaicProtenixScorer
from latentmol.representation import GraphSpec
from .replay import _cosine, _decode, _dot


def founder_record(model, z, active):
    with torch.no_grad():
        hard = hard_from_graph(_decode(model, z, active))
    obs = inspect_graph(hard.atoms[0], hard.charges[0], hard.bonds[0], model.spec)
    spec = GraphSpec(max_nodes=25)
    if (not obs.smiles or int(active.sum()) != 25 or
            any(getattr(model.spec, k) != getattr(spec, k)
                for k in ("atomic_numbers", "formal_charges", "bond_names"))):
        raise ValueError("Nesso needs a valid, connected 25-slot founder in the shared schema")
    return dict(spec=spec.to_dict(), smiles=obs.smiles, atoms=hard.atoms[0, active].tolist(),
                charges=hard.charges[0, active].tolist(), bonds=hard.bonds[0, active][:, active].tolist())


def nesso_worker(root):
    # Load only the lightweight JSON-RPC client into the controller. It starts
    # a separate Python process with its archived native code and environment.
    path = root / "experiments/latent-design/direct-jump/combined_native.py"
    spec = spec_from_file_location("fixed_founder_nesso_client", path)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.NessoWorker


def score_pair(model, protenix, nesso, z, active):
    """Exact decoder VJPs on both native branches at one identical relaxed graph."""
    point = z.detach().clone().requires_grad_()
    graph = _decode(model, point, active)
    contact, _ = protenix(graph)
    pg, = torch.autograd.grad(contact, point, retain_graph=True)
    matrix = graph.bonds[0, active][:, active]
    i, j = torch.triu_indices(matrix.shape[0], matrix.shape[1], 1, device=point.device)
    rows = (graph.atoms[0, active, 1:], graph.charges[0, active], matrix[i, j])
    # The schema worker expands each unordered edge in both directions before
    # computing dL/drow, so the upper-triangle derivative is counted once.
    affinity, derivatives = nesso.schema_gradient(*(row.detach().cpu().numpy() for row in rows))
    cotangents = tuple(torch.as_tensor(deriv, device=row.device, dtype=row.dtype)
                       for row, deriv in zip(rows, derivatives, strict=True))
    ng, = torch.autograd.grad(rows, point, grad_outputs=cotangents)
    if not (torch.isfinite(contact) and math.isfinite(affinity) and pg.isfinite().all() and ng.isfinite().all()):
        raise FloatingPointError("Nonfinite paired native loss or gradient")
    return (float(contact.detach()), pg.detach()), (affinity, ng.detach())


def calibrate(pairs, share):
    """Frozen coefficients fitted using only gradients on held-out calibration states.

    Equal share uses a median paired ratio of latent gradient magnitudes.
    The common multiplier restores the median Protenix-only gradient norm.
    The silent-second-model null uses precisely the mixture's contact weight.
    """
    if not 0 < share < 1:
        raise ValueError("Nesso share must lie in (0,1)")
    norms = [(float(p.norm()), float(n.norm())) for p, n in pairs]
    if not norms or any(min(pair) <= 0 or not all(map(math.isfinite, pair)) for pair in norms):
        raise ValueError("Calibration needs finite nonzero latent derivatives from both models on every point")
    ratio = median(p / n for p, n in norms) * share / (1 - share)
    length = median(float((p + ratio*n).norm() / p.norm()) for p, n in pairs)
    if not math.isfinite(length) or length < .1:
        raise ValueError("Calibration directions cancel too strongly to match the reference step scale")
    return dict(contact=1 / length, affinity=ratio / length,
                affinity_in_contact_gradient_units=ratio, mixture_norm_before_rescaling=length,
                affinity_share=share)


def paired_interval(left, right, step, weights):
    (p0, pg0), (n0, ng0) = left
    (p1, pg1), (n1, ng1) = right
    wp, wn, ratio = (weights[key] for key in ("contact", "affinity", "affinity_in_contact_gradient_units"))
    p, n = p1 - p0, n1 - n0
    combined = wp*p + wn*n
    models = {}
    for name, delta, before, after in (
            ("contact", p, pg0, pg1), ("affinity", n, ng0, ng1),
            ("scaled_affinity", ratio*n, ratio*ng0, ratio*ng1),
            ("mixture", combined, wp*pg0 + wn*ng0, wp*pg1 + wn*ng1),
            ("silent_second_model", wp*p, wp*pg0, wp*pg1)):
        pred = _dot(step, before)
        models[name] = dict(delta=delta, first_order=pred, actual_minus_first_order=delta-pred,
                            left_grad_norm=float(before.norm()), right_grad_norm=float(after.norm()),
                            gradient_rotation_cosine=_cosine(before, after),
                            left_grad_to_move_cosine=_cosine(before, step))
    denom = abs(wp*p) + abs(wn*n)
    return dict(models=models, raw_left=[p0,n0], raw_right=[p1,n1],
                left_gradient_agreement_cosine=_cosine(pg0, ng0), right_gradient_agreement_cosine=_cosine(pg1, ng1),
                fractional_cancellation=None if denom == 0 else 1. - abs(combined) / denom)


def summarize(rows):
    def p95(values):
        return float(torch.tensor(values, dtype=torch.float64).quantile(.95))

    result = {}
    for group in sorted({r["group"] for r in rows}):
        subset = [r for r in rows if r["group"] == group]
        models = {}
        for name in subset[0]["models"]:
            values = [r["models"][name]["delta"] for r in subset]
            models[name] = dict(median_delta=median(values), p95_abs_delta=p95(list(map(abs, values))),
                                largest_uphill=max(0., max(values)), uphill=sum(v > 0 for v in values))
        # Raw affinity/contact sign is scale independent. A second summary
        # excludes deltas within 1e-6 in contact-gradient-equivalent units.
        signs = Counter()
        for row in subset:
            p, n = (row["models"][name]["delta"] for name in ("contact", "scaled_affinity"))
            label = ("unresolved" if min(abs(p), abs(n)) <= 1e-6 else
                     "same" if (p > 0) == (n > 0) else "opposite")
            signs[label] += 1
        comparable = [r["fractional_cancellation"] for r in subset if r["fractional_cancellation"] is not None]
        result[group] = dict(count=len(subset), models=models, sign_counts=dict(signs),
            median_fractional_cancellation=median(comparable) if comparable else None,
            mixture_smaller_than_silent=sum(abs(r["models"]["mixture"]["delta"]) <
                                             abs(r["models"]["silent_second_model"]["delta"]) for r in subset))
    return result


def _point(values, width):
    z = torch.tensor(values, dtype=torch.float32)
    if z.shape != (width,) or not z.isfinite().all():
        raise ValueError("Malformed saved latent")
    return z[None]


def run(args):
    job = os.environ.get("LSB_JOBID", "")
    if not job.isdigit() or file_sha256(args.plan) != args.plan_sha256:
        raise ValueError("Expected allocated GPU and matching plan digest")
    plan = json.loads(args.plan.read_bytes())
    if file_sha256(args.cases) != plan["cases_sha256"] or file_sha256(args.checkpoint) != plan["checkpoint_sha256"]:
        raise ValueError("Cases or checkpoint digest differs from the sealed plan")
    cases = json.loads(args.cases.read_bytes())
    settings = plan["nesso_blend"]
    native = json.loads(args.mosaic_config.read_bytes())
    torch.set_num_threads(4)
    model, checkpoint = load_model(args.checkpoint, "cpu")
    model.eval().requires_grad_(False)
    width = model.config.latent
    seed = cases["seed"]
    initial = _point(cases["founder"], width)
    expected = torch.randn((1, width), generator=torch.Generator().manual_seed(seed))
    # Saved FP32 Linux endpoints can differ by one ULP from a Windows seed
    # replay. Always evaluate the saved latent itself.
    if not torch.allclose(initial, expected, atol=2e-7, rtol=1e-7) or cases["checkpoint_update"] != checkpoint["continuation"]["updates"]:
        raise ValueError("Saved founder or checkpoint update differs from experiment")
    with torch.no_grad():
        active = choose_active(model.decode(initial), model.spec, 25)
    record = founder_record(model, initial, active)
    calibration = cases["calibration"]
    intervals = cases["intervals"]
    if set(tuple(row["z"]) for row in calibration) & {tuple(row[k]) for row in intervals for k in ("left","right")}:
        raise ValueError("Calibration states overlap evaluation endpoints")
    if (not calibration or not intervals or len({r["id"] for r in intervals}) != len(intervals) or
            len({tuple(row["z"]) for row in calibration}) != len(calibration)):
        raise ValueError("Expected distinct calibration points and unique interval identifiers")
    out = args.output
    out.mkdir(exist_ok=False, parents=True)
    report = dict(status="initializing", job_id=job, checkpoint=cases["checkpoint_update"],
                  checkpoint_sha256=plan["checkpoint_sha256"], cases_sha256=plan["cases_sha256"],
                  founder=record, active_slots=active.nonzero(as_tuple=True)[0].tolist(),
                  calibration=[], intervals=[])
    write_json(out / "summary.json", report)
    Worker = nesso_worker(Path("nesso_runtime"))
    try:
        with Worker(settings["seed"], None, out / "nesso-worker", Path(settings["assets_dir"]),
                    schema_founder=record) as worker, MosaicProtenixScorer(
                    model.spec, active, command=[plan["mosaic_python"], "-m", "latentmol.guidance.mosaic_protenix_worker"],
                    config=native, stderr_path=out / "protenix.log", startup_timeout=420, timeout=180) as protenix:
            report.update(status="calibrating", native_identities=dict(protenix=protenix.identity, nesso=worker.identity))
            marker = os.environ.get("DBMOL_LAUNCH_READY")
            if marker:
                write_json(Path(marker), dict(status="models_and_inputs_ready", job_id=job,
                                              nonce=os.environ["DBMOL_LAUNCH_NONCE"]))
            pairs = []
            export = getattr(args, "export_vectors", False)
            if export:
                from .seven.records import key as latent_key, save_records
                vectors = {"tiny": {}, "nesso": {}}
            for row in calibration:
                (p, pg), (n, ng) = score_pair(model, protenix, worker, _point(row["z"], width), active)
                if export:
                    vectors["tiny"][latent_key(row["z"])] = p, pg.numpy()
                    vectors["nesso"][latent_key(row["z"])] = n, ng.numpy()
                pairs.append((pg.double(), ng.double()))
                report["calibration"].append(dict(id=row["id"], contact=p, affinity=n, pg_norm=float(pg.norm()),
                                                  ng_norm=float(ng.norm()), cosine=_cosine(pg, ng)))
            weights = calibrate(pairs, settings["affinity_share"])
            report.update(status="replaying", weights=weights)
            write_json(out / "summary.json", report)
            cache = {}
            for row in intervals:
                points = [_point(row[key], width) for key in ("left", "right")]
                keys = [tuple(row[k]) for k in ("left", "right")]
                for key,z in zip(keys,points):
                    if key not in cache:
                        cache[key] = score_pair(model, protenix, worker, z, active)
                pair = paired_interval(cache[keys[0]], cache[keys[1]], points[1]-points[0], weights)
                pair.update({k:v for k,v in row.items() if k not in ("left","right")})
                pair["saved_contact_delta_error"] = pair["models"]["contact"]["delta"] - row["saved_delta"]
                report["intervals"].append(pair)
                report["native_state_calls_per_model"] = len(calibration) + len(cache)
                write_json(out / "summary.json", report)
            if getattr(args, "hard_panel", None):
                hard = json.loads(args.hard_panel.read_bytes())
                if hard["founder"] != record["smiles"]:
                    raise ValueError("Fresh evaluation founder disagrees with the replay")
                rescored = {}
                for candidate in hard["candidates"]:
                    smiles = candidate["smiles"]
                    rescored[smiles] = worker.fresh(smiles)
                    write_json(out / "fresh-nesso.json", rescored)
        if any(p.grad is not None for p in model.parameters()):
            raise RuntimeError("Frozen VAE accumulated a parameter gradient")
        report["native_audits"] = dict(nesso=worker.audit, protenix=protenix.shutdown_status)
        report["groups"] = summarize(report["intervals"])
        report["max_abs_saved_contact_delta_error"] = max(abs(r["saved_contact_delta_error"]) for r in report["intervals"])
        if report["max_abs_saved_contact_delta_error"] > plan.get("saved_delta_tolerance", .001):
            raise ValueError("Replayed Protenix loss changes fail the saved-trajectory parity check")
        if export:
            for latent, ((p, pg), (n, ng)) in cache.items():
                vectors["tiny"][latent_key(latent)] = p, pg.numpy()
                vectors["nesso"][latent_key(latent)] = n, ng.numpy()
            for name, rows in vectors.items():
                save_records(out / (name + ".npz"), rows, name, plan["checkpoint_sha256"], plan["cases_sha256"])
        report["status"] = "completed"
    except Exception as exc:
        report.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        write_json(out / "summary.json", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("plan", "cases", "checkpoint", "mosaic-config", "output"):
        parser.add_argument(f"--{field}", type=Path, required=True)
    parser.add_argument("--plan-sha256", required=True)
    parser.add_argument("--export-vectors", action="store_true",
                        help="Retain native scores and latent gradients for the seven-model replay")
    parser.add_argument("--hard-panel", type=Path, help="Freshly score preselected valid endpoint molecules")
    run(parser.parse_args())

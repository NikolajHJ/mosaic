"""Base pilot. Separate moving to a better hard graph from fitting a selected graph."""

import argparse
from collections import Counter
import os
from pathlib import Path
from time import monotonic

import numpy as np
import torch
from torch.nn.functional import cross_entropy
from latentmol.chemistry import MoleculeRejected, encode_smiles
from latentmol.evaluation.evaluate import load_model
from latentmol.representation import HardGraphBatch
from .argmax_blend import (
    FIELDS,
    SCALES,
    RelaxedGraph,
    decode,
    file_sha256,
    graph_id,
    graph_from_decoder,
    hard_from_graph,
    read_state,
    write_json,
)
from .trust_pilot import SEEDS, permute
from .trajectory import check_model, _observe
from .timed_benchmark import TimedProtenix


FRACTIONS = (0.0, 0.5, 0.8, 0.95, 1.0)
MAX_GAP = 0.005


def blend(soft, hard, alpha):
    # Freeze the forward interpolation but preserve the full soft Jacobian.
    # This deliberately rescales the local derivative and becomes STE at 1.
    fields = []
    for k in FIELDS:
        x, y = getattr(soft, k), getattr(hard, k)
        mix = torch.lerp(x.detach(), y.detach(), alpha)
        fields.append(mix + (x - x.detach()))
    return RelaxedGraph(*fields)


def fixed_anchor_transform(anchor, weight):
    def transform(graph):
        return RelaxedGraph(
            *(torch.lerp(getattr(graph, k), getattr(anchor, k), weight) for k in FIELDS)
        )

    return transform


def choose_blend(model, scorer, mask, row, calls):
    soft = decode(model, mask, row["latent"])
    hard = hard_from_graph(soft).to_relaxed(model.spec)
    target = row["hard_contact"]
    for alpha in FRACTIONS:
        if alpha == 0:
            value = row["contact"]
        elif alpha == 1:
            value = target
        else:
            value = scorer.value(blend(soft, hard, alpha))
            calls["calibration"] += 1
        if abs(value - target) <= MAX_GAP:
            return alpha, value
    raise ValueError("Nonfinite hard loss")


def gradient(model, scorer, mask, z, straight=False, temp=1.0, alpha=0.0, transform=None):
    x = torch.as_tensor(z, dtype=torch.float32).reshape(1, -1).clone().requires_grad_(True)
    soft = graph_from_decoder(model.decode(x), model.spec, temperature=temp, fixed_active=mask)
    g = soft
    if straight or alpha:
        hard = hard_from_graph(soft).to_relaxed(model.spec)
        g = blend(soft, hard, 1.0 if straight else alpha)
    if transform is not None:
        g = transform(g)
    loss, _ = scorer(g)
    (v,) = torch.autograd.grad(loss, x)
    if not torch.isfinite(v).all():
        raise FloatingPointError("Nonfinite direction")
    return float(loss.detach()), v.flatten().numpy().astype(float)


def walk(
    model,
    scorer,
    mask,
    first,
    straight,
    out,
    newton_rate=None,
    adaptive=False,
    *,
    steps=15,
    anchor_weight=0.0,
):
    if adaptive and (straight or newton_rate is not None):
        raise ValueError("Use the adaptive blend only with first-order proposals")
    if anchor_weight and (straight or adaptive or newton_rate is None or not 0 < anchor_weight < 1):
        raise ValueError("Frozen-anchor blending requires rank-16 Newton and a weight in (0, 1)")
    rows = [first]
    scores = {graph_id(decode(model, mask, first["latent"])): first["hard_contact"]}
    radius = 0.5
    previous_proposal = None
    diagnostics = {}
    for step in range(1, steps + 1):
        t = monotonic()
        prev = rows[-1]
        calls = Counter(center=1)
        z = np.array(prev["latent"], dtype=np.float32)
        alpha, expected = (
            choose_blend(model, scorer, mask, prev, calls)
            if adaptive
            else (1.0 if straight else 0.0, prev["hard_contact" if straight else "contact"])
        )
        transform = None
        derivative_scale = 1.0
        if anchor_weight:
            center_soft = decode(model, mask, z)
            anchor = hard_from_graph(center_soft).to_relaxed(model.spec)

            transform = fixed_anchor_transform(anchor, anchor_weight)
            alpha = anchor_weight
            expected = scorer.value(transform(center_soft))
            calls["calibration"] += 1
            derivative_scale = 1.0 / (1.0 - anchor_weight)
            loss, v = gradient(model, scorer, mask, z, transform=transform)
        else:
            loss, v = gradient(model, scorer, mask, z, straight=straight, alpha=alpha)
        if abs(loss - expected) > 2e-5 or not np.isfinite(loss):
            raise ValueError("Center mismatch or nonfinite score")
        v *= derivative_scale
        length = np.linalg.norm(v)
        delta = -v * min(60.0, radius / max(length, 1e-15))
        if newton_rate is not None and length:
            from .approximate import block_krylov16, batch_scorer
            from .curvature import newton_direction, PROPORTIONAL_EIGEN_FLOOR

            if previous_proposal is None or prev["accepted"]:

                def probes(group):
                    for g, value in batch_scorer(model, scorer, mask, group, transform=transform):
                        yield g * derivative_scale, value * derivative_scale

                basis, raw, audit = block_krylov16(z, v, probes, 0.0025)
                calls["probes"] += 2 * basis.shape[1]
                subgradient = basis.T @ v
                small, _, _, diagnostics = newton_direction(
                    raw, subgradient, None, minimum_eigenvalue=PROPORTIONAL_EIGEN_FLOOR
                )
                width = np.diff(audit["offsets"], axis=1).ravel()
                scalar_slope = np.diff(audit["probe_losses"], axis=1).ravel() / width
                diagnostics.update(
                    rank=basis.shape[1],
                    slope_error=float(np.linalg.norm(scalar_slope - subgradient) / length),
                )
                previous_proposal = (basis @ small) * newton_rate
            delta = previous_proposal * min(
                1.0, radius / max(np.linalg.norm(previous_proposal), 1e-15)
            )
        options = []
        for fraction in SCALES:
            point = (z + fraction * delta).astype(np.float32)
            soft = decode(model, mask, point)
            obs = _observe(soft, None, mask, model.spec)
            if not obs["valid"]:
                continue
            key = graph_id(soft)
            if key not in scores:
                scores[key] = scorer.value(hard_from_graph(soft).to_relaxed(model.spec))
                calls["hard"] += 1
            options.append(
                dict(
                    step=step,
                    smiles=obs["smiles"],
                    valid=True,
                    digest=key,
                    hard_contact=scores[key],
                    latent=point.tolist(),
                    fraction=fraction,
                )
            )
        # Prioritize the best hard improvement. On a plateau allow relaxed progress
        # inside the same labeled graph. No negative change in the incumbent allowed.
        chosen = None
        best = min(options, key=lambda r: r["hard_contact"], default=None)
        improved = best is not None and best["hard_contact"] < prev["hard_contact"] - 1e-7
        current = graph_id(decode(model, mask, z))
        fallback = [r for r in options if r["digest"] == current]
        for candidate in [best] if improved else fallback:
            candidate["contact"] = scorer.value(decode(model, mask, candidate["latent"]))
            calls["trial"] += 1
            if improved or candidate["contact"] < prev["contact"] - 1e-7:
                chosen = candidate
                break
        row = dict(prev if chosen is None else chosen)
        row.update(
            step=step,
            accepted=chosen is not None,
            improved=improved,
            radius=radius,
            n_valid_trials=len(options),
            center_hard_fraction=alpha,
            center_scored_gap=prev["hard_contact"] - loss,
            gradient_norm=float(length),
            curvature=diagnostics,
            step_norm=float(np.linalg.norm(np.subtract(chosen["latent"], z))) if chosen else 0.0,
            calls=dict(calls),
            seconds=monotonic() - t,
        )
        radius = min(0.5, radius * 2) if chosen is not None else max(1e-6, radius * 0.25)
        rows.append(row)
        write_json(out, rows)
    return rows


def project(model, scorer, mask, r):
    """Fit the actual slot labels. Select solely by decoder CE with hard graph fixed."""
    z = torch.tensor([r["latent"]], dtype=torch.float32)
    y = z.clone().requires_grad_(True)
    graph = decode(model, mask, z)
    key = graph_id(graph)
    hard = hard_from_graph(graph)
    a = hard.atoms[:, mask] - 1
    c = hard.charges[:, mask]
    pairs = torch.triu(mask[:, None] & mask[None, :], diagonal=1)
    b = hard.bonds[:, pairs]
    opt = torch.optim.Adam([y], lr=0.015)
    pick = None
    for i in range(31):
        p = model.decode(y)
        terms = (
            (p.atoms[:, mask, 1:], a),
            (p.charges[:, mask], c),
            (p.symmetric_bond_logits[:, pairs], b),
        )
        ce = (
            sum(cross_entropy(v.transpose(1, 2), w, reduction="sum") for v, w in terms) / mask.sum()
        )
        if (pick is None or float(ce.detach()) < pick[0]) and graph_id(
            decode(model, mask, y.detach())
        ) == key:
            pick = (float(ce.detach()), i, y.detach().clone())
        if i < 30:
            opt.zero_grad()
            ce.backward()
            opt.step()
            with torch.no_grad():
                d = y - z
                y.copy_(z + d * min(1.0, 2.0 / max(float(d.norm()), 1e-12)))
    rng = np.random.default_rng(80014)
    vs = rng.normal(size=(8, 256))
    vs /= np.linalg.norm(vs, axis=1, keepdims=True)
    vs = np.vstack([vs, -vs])
    stats = {}
    hard_score = scorer.value(hard.to_relaxed(model.spec))
    assert abs(hard_score - r["hard_contact"]) < 2e-5
    for name, point, temp in [
        ("original", z, 1.0),
        ("cool", z, 0.25),
        ("fit", pick[2], 1.0),
        ("fit_cool", pick[2], 0.25),
    ]:
        assert graph_id(decode(model, mask, point, temp)) == key
        loss, v = gradient(model, scorer, mask, point, temp=temp)
        retained = sum(
            graph_id(decode(model, mask, point.numpy() + 0.1 * u, temp)) == key for u in vs
        )
        stats[name] = dict(
            loss=loss,
            hard=hard_score,
            gap=hard_score - loss,
            norm=float(np.linalg.norm(v)),
            retained=retained,
        )
    return dict(
        key=key,
        step=r["step"],
        smiles=r["smiles"],
        checks=stats,
        chosen=pick[1],
        displacement=float((pick[2] - z).norm()),
        z=pick[2].flatten().tolist(),
    )


def run(args):
    torch.set_num_threads(4)
    plan = read_state(args.plan)
    assert file_sha256(args.plan) == args.plan_sha256
    assert file_sha256(args.checkpoint) == plan["checkpoint_sha256"]
    model, _ = load_model(args.checkpoint, "cpu")
    model.eval().requires_grad_(False)
    out = args.output
    original = read_state(out / "paired-17/contract.json")
    check_model(model, original["vae"])
    mask = torch.arange(model.spec.max_nodes) < 25
    config = read_state(Path("experiments/latent-design/protenix-vae/native-dtu.json"))
    config["expected_model_digest"] = original["native"]["model_digest"]
    config["cache_dir"] = str(args.control.parent / "cache")
    if args.stress:
        folder, arms = "gap-stress", ("sgd", "newton")
    elif args.adaptive:
        folder, arms = "gap-adaptive", ("adaptive",)
    elif args.newton:
        folder, arms = "gap-newton", ("hardnewton",)
    else:
        folder, arms = "gap", ("sgd", "newton", "hard", "straight")
    dest = out / folder
    rate = (
        read_state(out.parent / "20261129-vae-krylov16b4-seed17-01/contract.json")[
            "learning_rates"
        ]["hessian"]
        if args.newton
        else None
    )
    dest.mkdir()
    rng = np.random.default_rng(7102612)
    orders = [rng.permutation(25) for _ in range(12)]
    independent = {}
    fits = {}
    with TimedProtenix(
        model.spec,
        mask,
        command=[plan["mosaic_python"], "-m", __package__ + ".base_native"],
        config=config,
        stderr_path=dest / "native.log",
        startup_timeout=600,
        timeout=900,
    ) as scorer:
        assert scorer.identity == original["native"]
        write_json(
            dest / "contract.json",
            dict(
                job=os.environ["LSB_JOBID"],
                checkpoint=plan["checkpoint_sha256"],
                manifest=args.manifest,
                native=scorer.identity,
                orders=[v.tolist() for v in orders],
                lr=rate or 60,
                steps=30 if args.stress else 15,
                blend_grid=FRACTIONS if args.adaptive else None,
                gap_tolerance=MAX_GAP if args.adaptive else None,
            ),
        )
        for seed in SEEDS:
            pair = out / f"paired-{seed}"
            assert read_state(pair / "contract.json")["active_slots"] == list(range(25))
            f = read_state(pair / "founder.json")
            for k in arms:
                label = f"{seed}-{k}"
                if args.stress:
                    source = out.parent / "20261204-base-gap-01" / f"base-{seed}" / k
                    rows = [read_state(source / f"step-{i:04d}.json") for i in range(31)]
                    target = max(
                        (r for r in rows if r["valid"]),
                        key=lambda r: r["hard_contact"] - r["contact"],
                    )
                    fit = project(model, scorer, mask, target)
                    assert abs(fit["checks"]["original"]["loss"] - target["contact"]) < 2e-5
                    fit["source"] = file_sha256(source / ("step-%04d.json" % target["step"]))
                    fits[label] = fit
                    write_json(dest / "projection.json", fits)
                    print(label, fit["checks"], flush=True)
                    continue
                if k not in ("sgd", "newton"):
                    path = walk(
                        model,
                        scorer,
                        mask,
                        f,
                        k == "straight",
                        dest / (label + ".json"),
                        newton_rate=rate,
                        adaptive=args.adaptive,
                    )
                else:
                    path = [f] + [read_state(pair / k / f"step-{i:04d}.json") for i in range(1, 16)]
                # Match the earliest best graph used by the other benchmark.
                best = min((r for r in path if r["valid"]), key=lambda r: r["hard_contact"])
                digest = graph_id(decode(model, mask, best["latent"]))
                # Quantify the optimistic gap at the lowest relaxed loss visited
                # for that *same slot graph*. This does not affect graph selection.
                winner = min(
                    (
                        r
                        for r in path
                        if r["valid"]
                        and r["smiles"] == best["smiles"]
                        and graph_id(decode(model, mask, r["latent"])) == digest
                    ),
                    key=lambda r: r["contact"],
                )
                fits[label] = project(model, scorer, mask, winner)
                write_json(dest / "projection.json", fits)
                print(label, fits[label]["checks"], flush=True)
                for smi in (f["smiles"], best["smiles"]):
                    if smi in independent:
                        continue
                    try:
                        labels = encode_smiles(smi, model.spec)
                    except MoleculeRejected as exc:
                        independent[smi] = dict(error=str(exc))
                        continue
                    hard = HardGraphBatch(
                        *(
                            torch.from_numpy(labels[k])[None].long()
                            for k in ("atom_types", "charges", "bond_types")
                        )
                    )
                    g = hard.to_relaxed(model.spec)
                    assert _observe(g, None, mask, model.spec)["smiles"] == smi
                    independent[smi] = dict(
                        values=[scorer.value(permute(g, mask, o)) for o in orders]
                    )
                write_json(dest / "scores.json", independent)
        check_model(model, original["vae"])
    write_json(
        dest / "finished.json", dict(nfits=len(fits), native_shutdown=scorer.shutdown_status)
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("plan", "checkpoint", "output", "control"):
        p.add_argument("--" + key, type=Path, required=True)
    for key in ("plan-sha256", "manifest"):
        p.add_argument("--" + key, required=True)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--newton", action="store_true")
    mode.add_argument("--adaptive", action="store_true")
    mode.add_argument("--stress", action="store_true")
    run(p.parse_args())

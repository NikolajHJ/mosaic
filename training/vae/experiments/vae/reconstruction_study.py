"""Audit exact reconstruction with the frozen coordinated decoder and latent inversion."""

import argparse
import gzip
import json
import os
import random
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from experiments.vae.portable import ASSETS, load_control
from latentmol.chemistry import encode_canonical_smiles, inspect_graph
from latentmol.experiments import file_sha256, write_json
from latentmol.models.confirmed_tail import load_refinement
from latentmol.models.degree_presence import DegreeCalibratedDecoder, DegreePresence
from latentmol.models.size_calibration import SizeCalibratedPresence
from latentmol.representation import HardGraphBatch
from latentmol.training.losses import LossConfig
from latentmol.training.matching import align_targets
from rdkit import rdBase


def size_bin(n):
    return str(((n - 1) // 10 + 1) * 10)


def read_rows(path):
    with gzip.open(path, "rt") as file:
        yield from map(json.loads, file)


def make_panel(args):
    """Choose from saved real targets using true size before inspecting predictions."""
    from rdkit import Chem

    bins = {}
    seen = set()
    for rec in read_rows(args.saved):
        smi = rec["target"]
        if smi in seen:
            continue
        seen.add(smi)
        m = Chem.MolFromSmiles(smi)
        if m is None:
            raise ValueError(f"Unreadable target at {rec['index']}")
        n = m.GetNumHeavyAtoms()
        if n > 10:
            bins.setdefault(size_bin(n), []).append(
                {"index": rec["index"], "smiles": smi, "atoms": n}
            )
    rng = random.Random(args.seed)
    panel = [
        r
        for k in sorted(bins)
        for r in rng.sample(bins[k], min(len(bins[k]), args.per_bin))
    ]
    write_json(
        args.output,
        {
            "seed": args.seed,
            "source_sha256": file_sha256(args.saved),
            "source": "legacy test, mechanism diagnosis only",
            "rows": panel,
        },
    )


def packed(rows, spec, device):
    labels = [encode_canonical_smiles(r["smiles"], spec) for r in rows]
    fields = [
        torch.as_tensor(
            np.stack([v[k] for v in labels]), device=device, dtype=torch.long
        )
        for k in ("atom_types", "charges", "bond_types")
    ]
    return HardGraphBatch(*fields)


def inspect_batch(graph, spec):
    g = graph.to("cpu")
    return [
        inspect_graph(a, q, b, spec)
        for a, q, b in zip(
            g.atoms.numpy(), g.charges.numpy(), g.bonds.numpy(), strict=True
        )
    ]


def oracle_graphs(predicted, target, bond_logits):
    """Swap semantic groups in one declared slot mapping. Never used in inference."""
    is_edge = target.bonds != 0
    existed = predicted.bonds != 0
    # Topology-only drops extras and restores missing pairs with the model's best
    # non-NONE label. It preserves an already occupied pair's predicted label.
    best_type = bond_logits[..., 1:].argmax(-1) + 1
    topology = torch.where(is_edge, best_type, 0)
    order = torch.where(existed & is_edge, target.bonds, predicted.bonds)
    remove_extra = torch.where(~is_edge, 0, predicted.bonds)
    restore_missing = torch.where(is_edge & ~existed, best_type, predicted.bonds)
    yield "baseline", predicted
    yield "atoms", HardGraphBatch(target.atoms, predicted.charges, predicted.bonds)
    yield "charge", HardGraphBatch(predicted.atoms, target.charges, predicted.bonds)
    yield "nodes", HardGraphBatch(target.atoms, target.charges, predicted.bonds)
    yield "topology", HardGraphBatch(predicted.atoms, predicted.charges, topology)
    yield (
        "remove_extras",
        HardGraphBatch(predicted.atoms, predicted.charges, remove_extra),
    )
    yield (
        "restore_missing",
        HardGraphBatch(predicted.atoms, predicted.charges, restore_missing),
    )
    yield "orders", HardGraphBatch(predicted.atoms, predicted.charges, order)
    yield "bonds", HardGraphBatch(predicted.atoms, predicted.charges, target.bonds)
    yield "nodes_topology", HardGraphBatch(target.atoms, target.charges, topology)
    yield "nodes_orders", HardGraphBatch(target.atoms, target.charges, order)
    yield "all", target


def label_hinge(logits, labels, mask, weights=None):
    target = logits.gather(-1, labels[..., None]).squeeze(-1)
    competitors = logits.masked_fill(
        torch.nn.functional.one_hot(labels, logits.shape[-1]).bool(), -torch.inf
    ).amax(-1)
    error = (0.25 + competitors - target).relu()
    effective = mask if weights is None else mask * weights
    return (error * effective).flatten(1).sum(-1) / effective.flatten(1).sum(
        -1
    ).clamp_min(1)


def inversion_cost(logits, target):
    live = target.atoms.ne(0)
    pair = (live[:, :, None] & live[:, None, :]).triu(1)
    atoms = label_hinge(logits.atoms, target.atoms, torch.ones_like(live))
    charge = label_hinge(logits.charges, target.charges, live)
    bonds = label_hinge(
        logits.symmetric_bond_logits,
        target.bonds,
        pair,
        torch.where(target.bonds.ne(0), 1.0, 0.25),
    )
    return atoms + charge + 2 * bonds


def count_errors(pred, target):
    active = target.atoms.ne(0)
    pair = (active[:, :, None] & active[:, None, :]).triu(1)
    p, y = pred.bonds, target.bonds
    fields = {
        "atom": ((pred.atoms != target.atoms) & active).sum(-1),
        "charge": ((pred.charges != target.charges) & active).sum(-1),
        "extra": ((p != 0) & (y == 0) & pair).sum((1, 2)),
        "missing": ((p == 0) & (y != 0) & pair).sum((1, 2)),
        "order": ((p != 0) & (y != 0) & (p != y) & pair).sum((1, 2)),
    }
    return [{k: int(v[i]) for k, v in fields.items()} for i in range(len(active))]


def invert(fn, z0, targets, spec, rows, steps, trust, name):
    z = z0.detach().clone().requires_grad_()
    opt = torch.optim.Adam([z], lr=0.045)
    seen = np.zeros(len(rows), dtype=bool)
    checkpoints = {0, 8, 24, 48, 96, steps}
    solved = z0.detach().clone()
    for step in range(steps + 1):
        output = fn(z)
        if step in checkpoints:
            with torch.no_grad():
                results = inspect_batch(output.harden(spec), spec)
                dist = (z - z0).norm(dim=-1).tolist()
                for j, (row, result) in enumerate(zip(rows, results, strict=True)):
                    hit = result.smiles == row["smiles"]
                    if hit and not seen[j]:
                        solved[j] = z[j].detach()
                    seen[j] |= hit
                    row[name][str(step)] = {
                        "exact": hit,
                        "ever": bool(seen[j]),
                        "valid": result.smiles is not None,
                        "distance": dist[j],
                    }
        if step == steps:
            break
        loss = inversion_cost(output, targets)
        if not loss.isfinite().all():
            raise FloatingPointError("Nonfinite latent inversion")
        opt.zero_grad(set_to_none=True)
        loss.sum().backward()
        torch.nn.utils.clip_grad_norm_([z], 10.0, error_if_nonfinite=True)
        opt.step()
        if trust:
            with torch.no_grad():
                delta = z - z0
                z.copy_(
                    z0
                    + delta
                    * (trust / delta.norm(dim=-1, keepdim=True).clamp_min(trust))
                )
    return seen, solved


def diagnose_batch(model, tail, rows, args):
    targets = packed(rows, model.spec, args.device)
    fn = lambda z: tail(model.decode(z))
    with torch.no_grad():
        mu, lv = model.encoder(targets, from_canonical_cache=True)
        output = fn(mu)
        hard = output.harden(model.spec)
        aligned, _ = align_targets(output, targets, LossConfig(), preserve_exact=True)
        errors = count_errors(hard, aligned)
        for row, e in zip(rows, errors, strict=True):
            row.update(errors=e, oracle={}, canonical={}, aligned={}, posterior={})
        for name, graph in oracle_graphs(hard, aligned, output.symmetric_bond_logits):
            for row, res in zip(rows, inspect_batch(graph, model.spec), strict=True):
                row["oracle"][name] = {
                    "exact": res.smiles == row["smiles"],
                    "valid": res.smiles is not None,
                    "failure": res.detail or res.failure_reason,
                }
        # The same per-row Gaussian draws are independent of device and batch.
        for j in range(args.posterior):
            noise = torch.stack(
                [
                    torch.randn(
                        mu.shape[-1],
                        generator=torch.Generator().manual_seed(
                            args.seed + 65537 * row["index"] + j
                        ),
                    )
                    for row in rows
                ]
            ).to(mu)
            h = fn(mu + lv.mul(0.5).exp() * noise).harden(model.spec)
            for row, p in zip(rows, inspect_batch(h, model.spec), strict=True):
                row["posterior"][str(j)] = p.smiles == row["smiles"]
    if args.steps:
        invert(fn, mu, targets, model.spec, rows, args.steps, args.trust, "canonical")
        if args.aligned:
            invert(fn, mu, aligned, model.spec, rows, args.steps, args.trust, "aligned")
    return rows


def summary(rows):
    groups = {}
    for r in rows:
        hit = r["oracle"]["baseline"]["exact"]
        for key in ("all", size_bin(r["atoms"])):
            c = groups.setdefault(key, Counter())
            c["attempts"] += 1
            c["baseline_misses"] += int(not hit)
            c["posterior_any_on_miss"] += int(not hit and any(r["posterior"].values()))
            for k, outcome in r["oracle"].items():
                c[k + "_exact"] += int(outcome["exact"])
                c[k + "_valid"] += int(outcome["valid"])
                c[k + "_fix"] += int(not hit and outcome["exact"])
                c[k + "_loss"] += int(hit and not outcome["exact"])
            if not hit:
                for k, e in r["errors"].items():
                    c[k + "_wrong"] += e
                    c[k + "_affected"] += int(e > 0)
            for name in ("canonical", "aligned"):
                for step, values in r[name].items():
                    c[f"{name}_{step}_exact"] += int(values["exact"])
                    c[f"{name}_{step}_fixed"] += int(values["ever"] and not hit)
    return groups


def diagnose(args):
    if os.environ.get("LSB_JOBID") and args.device == "cuda":
        from experiments.vae.cuda_ownership import resolve_visibility

        os.environ["CUDA_VISIBLE_DEVICES"] = resolve_visibility(os.environ)[
            "selected_cuda_visible_devices"
        ]
        if torch.cuda.device_count() != 1:
            raise RuntimeError("Expected one GPU in the LSF allocation")
    args.output.mkdir(exist_ok=False)
    panel = json.loads(args.panel.read_text())
    rows = panel["rows"]
    if args.per_bin is not None:
        groups = {}
        for row in rows:
            groups.setdefault(size_bin(row["atoms"]), []).append(row)
        rng = random.Random(args.seed)
        rows = [
            r
            for key in sorted(groups)
            for r in rng.sample(groups[key], min(args.per_bin, len(groups[key])))
        ]
    if not rows or len({r["index"] for r in rows}) != len(rows):
        raise ValueError("Missing or repeated panel members")
    model = load_control(args.assets / "checkpoint.pt", args.device)
    tail = load_refinement(model.spec, args.head, args.assets, args.device)
    if args.degree:
        payload = torch.load(args.degree, map_location="cpu", weights_only=True)
        net = DegreePresence(payload["features"])
        net.load_state_dict(payload["state"])
        model.decoder = (
            DegreeCalibratedDecoder(
                model.decoder,
                tail,
                net,
                SizeCalibratedPresence(*payload["calibration"]),
            )
            .to(args.device)
            .eval()
            .requires_grad_(False)
        )
        tail = torch.nn.Identity()
    torch.set_float32_matmul_precision("highest")
    write_json(
        args.output / "inputs.json",
        {
            "args": {k: str(v) for k, v in vars(args).items()},
            "torch": torch.__version__,
            "rdkit": rdBase.rdkitVersion,
            "panel_sha256": file_sha256(args.panel),
            "degree_sha256": file_sha256(args.degree) if args.degree else None,
            "gpu": torch.cuda.get_device_name() if args.device == "cuda" else None,
        },
    )
    with gzip.open(args.output / "per-graph.jsonl.gz", "xt") as f:
        for i in range(0, len(rows), args.batch):
            for row in diagnose_batch(model, tail, rows[i : i + args.batch], args):
                print(json.dumps(row, separators=(",", ":")), file=f)
            if i % (args.batch * 4) == 0:
                f.flush()
                print(i + len(rows[i : i + args.batch]), "/", len(rows), flush=True)
    data = summary(rows)
    if data["all"]["all_exact"] != len(rows):
        raise ValueError("Target substitutions failed to restore some exact identities")
    write_json(args.output / "summary.json", data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    panel = sub.add_parser("panel")
    panel.add_argument("--saved", type=Path, required=True)
    panel.add_argument("--output", type=Path, required=True)
    panel.add_argument("--seed", type=int, required=True)
    panel.add_argument("--per-bin", type=int, default=128)
    run = sub.add_parser("diagnose")
    run.add_argument("--panel", type=Path, required=True)
    run.add_argument("--output", type=Path, required=True)
    run.add_argument("--assets", type=Path, default=ASSETS)
    run.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    run.add_argument("--head", choices=("competition", "motifs"), default="motifs")
    run.add_argument("--degree", type=Path)
    run.add_argument("--seed", type=int, default=26120639)
    run.add_argument("--batch", type=int, default=8)
    run.add_argument("--steps", type=int, default=96)
    run.add_argument("--per-bin", type=int)
    run.add_argument("--trust", type=float, default=5.0)
    run.add_argument("--posterior", type=int, default=4)
    run.add_argument("--aligned", action="store_true")
    args = parser.parse_args()
    if args.command == "panel":
        make_panel(args)
    else:
        diagnose(args)


if __name__ == "__main__":
    main()

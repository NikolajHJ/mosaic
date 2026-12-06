"""Allocated DTU entry point for independent single-decoder validity trials."""

import argparse
from collections import Counter
import gzip
import json
import os
from pathlib import Path

import torch

from experiments.vae.bridge_confirmation import GPU, wilson
from experiments.vae.decoder_coordination_pilot import motif_yield
from experiments.vae.frozen_correction import finite, paired
from experiments.vae.submit_bridge_confirmation import START, PARENTS, checkpoint, read
from experiments.vae.validity_lab_audit import audit, aromatic
from experiments.vae.validity_lab_heads import HEADS, fit_head
from experiments.vae.validity_lab_prior import training_rows, posterior, fit_transport, standardize
from latentmol.datasets.bulk_view import BalancedSparseCorpus
from latentmol.evaluation.evaluate import load_model
from latentmol.experiments import write_json
from latentmol.training.combined_continuation import _check_cuda_requirement
from latentmol.training.occupancy_monitor import OccupancyMonitor, _inspect

SCREEN, FRESH = 26120641, 26120642
ARMS = ("audit", "prior", "flow", *HEADS)


@torch.no_grad()
def transition_probe(model, out):
    """Measure invalid width by trapezoidal quadrature on held-out segments."""
    audit_dir = out.parent / "audit"
    spans = torch.load(audit_dir / "transition-holdout.pt", map_location="cpu", weights_only=True)
    original = None if out == audit_dir else read(audit_dir / "transition-probe.json")["paths"]
    device = next(model.parameters()).device
    paths = []
    for idx, (left, center, right) in enumerate(spans):
        t = torch.linspace(0, 1, 9)[:, None]
        z = torch.cat((torch.lerp(left, center, t)[:-1], torch.lerp(center, right, t)))
        smi = []
        for zz in z.split(16):
            padded = torch.cat((zz, zz[:1].expand(16 - len(zz), -1)))
            raw = model.decode(padded.to(device))
            finite(None, None, raw)
            smi.extend([r.smiles for r in _inspect(raw.harden(model.spec), model.spec)][: len(zz)])
        old = smi if original is None else original[idx]["smiles"]
        if not old[0] or not old[-1] or old[8] is not None:
            raise ValueError("Transition holdout failed to reproduce baseline")
        width = (z[1:] - z[:-1]).square().mean(-1).sqrt()
        bad = torch.tensor([s is None for s in smi], dtype=torch.float)
        invalid = (width * (bad[1:] + bad[:-1]) * 0.5).sum()
        paths.append(
            dict(
                smiles=smi,
                distinct_endpoints=old[0] != old[-1],
                preserved=(old[0] == smi[0] and old[-1] == smi[-1]),
                invalid_rms_width=float(invalid),
                invalid_fraction=float(invalid / width.sum()),
            )
        )
    groups = {}
    for group in ("all", "distinct"):
        rows = [p for p in paths if group == "all" or p["distinct_endpoints"]]
        groups[group] = dict(
            n=len(rows),
            preserved=sum(p["preserved"] for p in rows),
            mean_invalid_fraction=sum(p["invalid_fraction"] for p in rows) / len(rows) if rows else None,
        )
    write_json(out / "transition-probe.json", dict(groups=groups, paths=paths))


def edit_probe(model, out, points=256, steps=8):
    """Probe local editability at each model's weakest occupied bond decision.

    Optimize one fixed runner-up versus original winner per point. Count valid
    edits by canonical identity, not just a changed label. No protein scorer.
    """
    generator = torch.Generator().manual_seed(26120643)
    device = next(model.parameters()).device
    counts = [Counter() for _ in range(steps + 1)]
    with gzip.open(out / "edit-probe.jsonl.gz", "wt") as f:
        for start in range(0, points, 8):
            z = torch.randn(min(8, points - start), model.config.latent, generator=generator).to(device)
            row = torch.arange(len(z), device=device)
            for step in range(steps + 1):
                z = z.detach().requires_grad_(True)
                raw = model.decode(z)
                finite(None, None, raw)
                scores = raw.symmetric_bond_logits
                hard = raw.harden(model.spec)
                smi = [x.smiles for x in _inspect(hard, model.spec)]
                live = hard.atoms != 0
                if step == 0:
                    initial = smi
                    pairs = (live[:, :, None] & live[:, None, :]).triu(1)
                    eligible = pairs.flatten(1).any(-1)
                    best = scores.detach().topk(2, dim=-1)
                    gaps = best.values[..., 0] - best.values[..., 1]
                    index = gaps.masked_fill(~pairs, torch.inf).flatten(1).argmin(-1)
                    i, j = index // live.size(1), index % live.size(1)
                    edge = scores.detach()[row, i, j]
                    old = edge.argmax(-1)
                    new = edge.scatter(1, old[:, None], -torch.inf).argmax(-1)
                score = scores[row, i, j, new] - scores[row, i, j, old]
                hit = eligible & live[row, i] & live[row, j] & (hard.bonds[row, i, j] == new)
                counts[step].update(
                    points=len(z),
                    eligible=int(eligible.sum()),
                    valid=sum(s is not None for s in smi),
                    aromatic=sum(aromatic(s) for s in smi),
                    valid_edits=sum(bool(a and b and a != b) for a, b in zip(initial, smi)),
                    target_won=int(hit.sum()),
                    valid_target_won=sum(bool(s and h) for s, h in zip(smi, hit.tolist())),
                    regressions=sum(bool(a and not b) for a, b in zip(initial, smi)),
                )
                f.write(
                    json.dumps(
                        dict(
                            start=start,
                            step=step,
                            smiles=smi,
                            gap=score.detach().tolist(),
                            sites=torch.stack((i, j, old, new), 1).tolist(),
                            eligible=eligible.tolist(),
                            hit=hit.tolist(),
                        )
                    )
                    + "\n"
                )
                if step < steps:
                    (grad,) = torch.autograd.grad((score * eligible).sum(), z)
                    if not grad.isfinite().all():
                        raise FloatingPointError("Nonfinite edit gradient")
                    rms = grad.square().mean(-1, keepdim=True).sqrt()
                    z = z + 0.005 * grad / rms.clamp_min(1e-10)
    write_json(out / "edit-probe.json", dict(steps=counts))


class Panels:
    def __init__(self, model, policy, validation, out, reference):
        self.model, self.validation, self.out, self.reference = model, validation, out, reference
        self.policy = dict(
            policy,
            monitor_motifs=False,
            failure_details=True,
            generated_roundtrip_points=0,
            batch_size=16,
            validation_points=2048,
        )
        self.records = {}

    def measure(self, name, *, fresh=False, posterior_draws=False):
        directory = self.out / name
        directory.mkdir()
        n, seed = (50000, FRESH) if fresh else (8192, SCREEN)
        monitor = OccupancyMonitor(
            dict(self.policy, seed=seed, prior_points=n), self.validation, self.model, directory, 0
        )
        if posterior_draws:
            # Exclude both reconstruction panels and use only validation encodings.
            from random import Random

            start = self.validation.manifest["provenance"]["source_counts"]["val"]
            available = range(start, len(self.validation))
            exclude = set(monitor.rows) | set(Random(FRESH).sample(available, 2048))
            rows = Random(26120644).sample([r for r in available if r not in exclude], n)
            monitor.prior = posterior(self.model, self.validation, rows, 26120645)
            write_json(directory / "posterior-rows.json", dict(rows=rows, noise_seed=26120645))
        path = directory / "draws.json"
        hook = self.model.decoder.register_forward_hook(finite)
        try:
            event = monitor.record(self.model, dict(updates=0), force=True, draws_path=path)
        finally:
            hook.remove()
        draws = read(path)
        yields = motif_yield(path)
        valid = event["prior_valid"]
        assert n == len(draws["argmax"]) and valid == yields["all"]["motifs"]["valid"]["count"]
        result = dict(
            points=n,
            seed=seed,
            valid=valid,
            wilson95=wilson(valid, n),
            yields=yields,
            failures=event["prior_failure_details"],
            exact=event["reconstruction_exact"],
            reconstruction_valid=event["reconstruction_valid"],
            mean_atoms=event["prior_hard_count_mean"],
            reference_size=len(self.reference),
            distinct_absent_from_reference=len(set(draws["argmax"]) - self.reference - {None}),
        )
        if self.out.name != "audit" and not posterior_draws:
            baseline = self.out.parent / "audit" / ("fresh" if fresh else "screen") / "draws.json"
            result["paired"] = paired(read(baseline), draws)
        self.records[name] = result
        write_json(directory / "summary.json", result)
        print(name, "valid", valid, "aromatic", yields["all"]["motifs"]["aromatic"]["count"], flush=True)


def run(args):
    _check_cuda_requirement(dict(execution=dict(gpu_cpus=4), cuda_requirement=GPU))
    torch.set_float32_matmul_precision("highest")
    path = checkpoint(args.parent, START, PARENTS["control"])
    model = load_model(path, "cpu")[0].cuda().eval().requires_grad_(False)
    config = read(args.config)
    corpus = BalancedSparseCorpus(config["data"], expected_sha256=config["data_sha256"])
    train, val = corpus.split("train"), corpus.split("val")
    out, arm = args.output, args.variant
    if out.name != arm:
        raise ValueError("Output path must name the variant")
    out.mkdir(exist_ok=False)
    write_json(
        Path(os.environ["DBMOL_LAUNCH_READY"]),
        dict(
            status="models_and_inputs_ready",
            job_id=os.environ["LSB_JOBID"],
            nonce=os.environ["DBMOL_LAUNCH_NONCE"],
        ),
    )
    baseline = out.parent / "audit"
    identity = dict(
        parent=PARENTS["control"],
        dataset=config["data_sha256"],
        source=read(out.parent / (arm + ".submission.json"))["argv"],
    )
    argv = identity["source"]
    identity["source"] = argv[argv.index("--archive-sha256") + 1]
    if arm == "audit":
        with gzip.open(baseline / "reference.json.gz", "wt") as f:
            json.dump([train.smiles[r] for r in training_rows(train)], f)
    elif read(baseline / "summary.json")["identity"] != identity:
        raise ValueError("Training bank or release identity differs")
    with gzip.open(baseline / "reference.json.gz", "rt") as f:
        reference = set(json.load(f))
    panels = Panels(model, read(args.policy)["panel"], val, out, reference)
    if arm == "audit":
        audit(model, out)
        panels.measure("screen")
    elif arm in ("prior", "flow"):
        if arm == "prior":
            panels.measure("posterior", posterior_draws=True)
        panels.model = fit_transport(model, train, out, flow=arm == "flow")
        panels.measure("screen")
        files = dict(
            gaussian=baseline / "screen",
            posterior=out.parent / "prior/posterior",
            covariance=out.parent / "prior/screen",
        )
        if arm == "flow":
            files["flow"] = out / "screen"
        write_json(
            out / "matched-sizes.json", standardize({k: read(p / "draws.json") for k, p in files.items()})
        )
    else:
        if not fit_head(model, out, arm, panels.measure):
            return
    panels.measure("fresh", fresh=True)
    if arm == "audit" or arm in HEADS:
        transition_probe(panels.model, out)
    edit_probe(panels.model.eval().requires_grad_(False), out)
    write_json(out / "summary.json", dict(identity=identity, results=panels.records))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("config", "source-dir", "resume-expanded-from", "output", "policy", "parent"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--resume-sha256", required=True)
    p.add_argument("--variant", choices=ARMS, required=True)
    run(p.parse_args())

"""Matched bridge-only continuation and independent raw argmax confirmation."""

import argparse
from collections import Counter
import math
import os
from pathlib import Path

import torch

from experiments.vae.attention_next_leg import run
from experiments.vae.coordinated_bundle import Bundle
from experiments.vae.decoder_coordination_pilot import motif_yield
from experiments.vae.submit_bridge_confirmation import (
    PARENTS, START, STEPS, WEIGHTS, checkpoint, endpoint, read, select,
)
from latentmol.chemistry import inspect_graph
from latentmol.evaluation.evaluate import load_model
from latentmol.experiments import write_json
from latentmol.guidance.bridge_supervision import bridge_backward
from latentmol.guidance.prior_validity import hard_arrays
from latentmol.training.combined_continuation import _check_cuda_requirement


GPU = dict(name_contains="V100", minimum_gib=30, maximum_gib=34)
N = 50_000


class BridgeStudy(Bundle):
    def update(self, config, model, reference, optimizer, hard, training, composition, teacher,
               generators, absolute, epoch, microbatch):
        replicate = self.policy["replicate"]
        if replicate and absolute == self.initial:
            generators["fresh_prior"].manual_seed(26120410 + replicate)
        weight = self.policy["bridge_weight"]
        if weight:
            # Preserve the original 16-row train-mode margin in every arm.
            # Use distinct rows of the same prior batch for the extra signal.
            config = dict(config, verified_repair_mode="joint", verified_repair_weight=.1,
                          prior_auxiliary=lambda m, z: bridge_backward(
                              m, z[16:80], weight=weight, batch=microbatch))
        return super().update(config, model, reference, optimizer, hard, training, composition,
                              teacher, generators, absolute, epoch, microbatch)


def train(args, study_class=BridgeStudy, overrides=None):
    arm, replicate = args.variant[:-1], int(args.variant[-1])
    ancestor = read(args.policy)
    settings = dict(
        ancestor, study="verified-bridge-confirmation-v1", arm="bundle", variant=args.variant,
        coordinated_sha256=PARENTS["control"], replicate=replicate, bridge_weight=WEIGHTS[arm],
        graft_seed=ancestor["graft_seed"] + 100000 * replicate, bank_seed=26120232,
        repair_mode="joint", updates=STEPS, wall_seconds=25500, allocation_queue="gpuv100",
        cuda_requirement=GPU, fresh_seed=26120422,
        panel=dict(ancestor["panel"], seed=26120421, prior_points=8192, failure_details=True,
                   early_updates=[256, 512, 1000, STEPS]))
    settings.update(overrides or {})
    args.arm = "bundle"
    study = study_class(dict(settings, checkpoint_updates=START), args)
    result = run(args, continuation=settings, configure_student=study.configure, resume_study=study.resume,
                 update_fn=study.update, evaluation_guard_factory=study.prepare)
    if result["segment_updates"] != STEPS:
        raise RuntimeError("Incomplete bridge continuation")


def wilson(valid, n):
    z = 1.959963984540054
    center = (valid + z*z/2) / (n + z*z)
    radius = z * math.sqrt(valid * (1 - valid/n) + z*z/4) / (n + z*z)
    return [center - radius, center + radius]


def fallback(rows):
    """Select a whole unedited prediction at the same latent coordinate."""
    for choices in zip(*rows, strict=True):
        yield next((row for row in choices if row[0] is not None), choices[0])


def summarize(output, name, rows, seed):
    smiles, sizes, reasons, sources = zip(*rows)
    path = output / (name + ".json")
    write_json(path, dict(seed=seed, argmax=smiles, argmax_atom_counts=sizes,
                          argmax_failure_detail=reasons, decoder=sources))
    valid = sum(s is not None for s in smiles)
    return dict(valid=valid, n=len(rows), wilson95=wilson(valid, len(rows)),
                failures=dict(Counter(r for r in reasons if r)), sizes=dict(Counter(sizes)),
                selected=dict(Counter(source for s, source in zip(smiles, sources) if s)),
                yields=motif_yield(path))


def paired(before, after):
    changes = Counter((a[0] is not None, b[0] is not None) for a, b in zip(before, after, strict=True))
    gains, losses = changes[False, True], changes[True, False]
    n = len(before)
    delta = (gains - losses) / n
    radius = 1.96 * math.sqrt(((gains + losses)/n - delta**2) / (n-1))
    return dict(gains=gains, losses=losses, difference=delta, paired95=[delta-radius, delta+radius])


@torch.inference_mode()
def evaluate(args):
    if os.environ.get("LSB_QUEUE") != "gpuv100":
        raise RuntimeError("Requires a V100 allocation")
    _check_cuda_requirement(dict(execution=dict(gpu_cpus=4), cuda_requirement=GPU))
    legacy = args.variant == "fallback"
    root = args.output.parent
    if legacy:
        seed = 26120431
        paths = {name: checkpoint(args.parent.parent/name, START, sha) for name, sha in PARENTS.items()}
    else:
        seed = 26120441
        winner = read(root/"selection.json")["challenger"]
        if winner != select(root)["challenger"]:
            raise ValueError("Selection changed after the screen")
        paths = {}
        for rep in range(3):
            for arm in ("control", winner):
                name = arm + str(rep)
                endpoint(root, name)
                paths[name] = checkpoint(root/name, START + STEPS)
    args.output.mkdir(exist_ok=False)
    results, draws = {}, {}
    z = None
    for name, path in paths.items():
        model, payload = load_model(path, "cpu")
        del payload
        model.cuda().eval()
        if z is None:
            spec = model.spec
            z = torch.randn(N, model.config.latent, generator=torch.Generator().manual_seed(seed))
            write_json(Path(os.environ["DBMOL_LAUNCH_READY"]), dict(status="models_and_inputs_ready",
                       job_id=os.environ["LSB_JOBID"], nonce=os.environ["DBMOL_LAUNCH_NONCE"]))
        if model.spec != spec or model.config.latent != z.shape[1]:
            raise ValueError("Unmatched graph vocabulary or latent width")
        rows = []
        for block in z.split(16):
            decoded = model.decode(block.cuda())
            if not all(t.isfinite().all() for t in (decoded.atoms, decoded.charges, decoded.bonds)):
                raise FloatingPointError("Nonfinite evaluation logits")
            for a, c, b in hard_arrays(decoded, spec):
                verdict = inspect_graph(a, c, b, spec)
                rows.append((verdict.smiles, int((a != 0).sum()), verdict.detail or verdict.failure_reason, name))
        draws[name] = rows
        results[name] = summarize(args.output, name, rows, seed)
        results[name]["checkpoint"] = read(path.parent/"latest.json")
        if not legacy:
            panel = path.parent/"motif-panel"/"fresh"/"draws.json"
            recon = read(panel)
            results[name]["reconstruction"] = dict(
                n=len(recon["targets"]), valid=sum(s is not None for s in recon["reconstruction"]),
                exact=sum(a == b for a,b in zip(recon["targets"], recon["reconstruction"], strict=True)))
        print(name, results[name]["valid"], flush=True)
        del model
    if legacy:
        for limit in (2, 3):
            name = "fallback" + str(limit)
            rows = list(fallback([draws[k] for k in list(PARENTS)[:limit]]))
            results[name] = summarize(args.output, name, rows, seed)
        pairs = {k: paired(draws["control"], draws[k]) for k in ("wide64", "degree")}
    else:
        pairs = {str(i): paired(draws["control"+str(i)], draws[winner+str(i)]) for i in range(3)}
    write_json(args.output/"summary.json", dict(seed=seed, results=results, paired=pairs))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("config", "source-dir", "resume-expanded-from", "output", "policy", "parent"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--resume-sha256", required=True)
    variants = [arm + str(i) for arm in WEIGHTS for i in range(3)]
    parser.add_argument("--variant", required=True, choices=["fallback", "holdout", *variants])
    args = parser.parse_args()
    if args.variant in variants:
        train(args)
    else:
        evaluate(args)

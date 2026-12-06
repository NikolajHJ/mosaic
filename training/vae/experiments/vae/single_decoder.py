"""Individual loss ablations and a frozen-backbone bond readout experiment."""
import argparse
from collections import Counter
import os
from pathlib import Path

import torch
from torch.nn import functional as F

from experiments.vae.bridge_confirmation import BridgeStudy, GPU, train, wilson
from experiments.vae.decoder_coordination_pilot import motif_yield
from experiments.vae.submit_bridge_confirmation import PARENTS, START, checkpoint, read
from experiments.vae.submit_single_decoder import FACTORIAL
from latentmol.datasets.bulk_view import BalancedSparseCorpus
from latentmol.evaluation.evaluate import load_model
from latentmol.experiments import write_json
from latentmol.guidance.verified_validity import repair_target
from latentmol.guidance.repair_replay import RepairReplay
from latentmol.models.bond_context import BondContext
from latentmol.training.combined_continuation import _check_cuda_requirement
from latentmol.training.occupancy_monitor import OccupancyMonitor


ABLATIONS = {
    "teacher_off": dict(conditional=0.),
    "teacher_low": dict(conditional=.25),
    "projection_off": dict(projection=0.),
    "margin_low": dict(verified_weight=.025),
}


class LossStudy(BridgeStudy):
    def configure(self, model, optimizer, output):
        super().configure(model, optimizer, output)
        if self.policy.get("repair_replay"):
            self.replay = RepairReplay()

    def record(self, model, cursor, *, force=False):
        previous = self.last_recorded
        passed = super().record(model, cursor, force=force)
        baseline = self.last_recorded == 0 and self.policy.get("ablation") == "base_full"
        if previous != self.last_recorded and (baseline or self.last_recorded == self.policy["updates"]):
            directory = self.directory / ("holdout-parent" if baseline else "holdout")
            directory.mkdir()
            policy = dict(self.policy["panel"], seed=self.policy.get("holdout_seed", 26120441),
                          prior_points=50000, monitor_motifs=False)
            monitor = OccupancyMonitor(policy, self.validation, model, directory, START)
            event = monitor.record(model, cursor, force=True, draws_path=directory/"draws.json")
            write_json(directory/"summary.json", dict(
                valid=event["prior_valid"], failures=event["prior_failure_details"],
                wilson95=wilson(event["prior_valid"], 50000), yields=motif_yield(directory/"draws.json")))
        return passed

    def update(self, config, *args):
        config = dict(config)
        if "conditional" in self.policy:
            prior = config["prior_only"]
            guide = dict(prior["guidance"], conditional_weight=self.policy["conditional"])
            config["prior_only"] = dict(prior, guidance=guide)
        if "projection" in self.policy:
            config["projection"] = dict(config["projection"], weight=self.policy["projection"])
        if self.policy.get("repair_replay"):
            # Bundle omits the sparse train-mode margin when a prior hook
            # is supplied. All other losses and the optimizer are shared.
            config["prior_auxiliary"] = self.replay
        return super().update(config, *args)


def context_loss(raw, predicted, spec, counts):
    """Use verified edits, protecting all other occupied edges of the target."""
    hard = raw.harden(spec).to("cpu")
    scores = raw.symmetric_bond_logits.detach().cpu().numpy()
    target = hard.bonds.clone()
    mask = hard.atoms != 0
    for k in range(len(target)):
        reason, edits, _ = repair_target(hard.atoms[k].numpy(), hard.charges[k].numpy(),
                                         hard.bonds[k].numpy(), scores[k], spec, "joint")
        counts[reason or "valid"] += 1
        if reason and not edits:
            mask[k] = False
            counts["unresolved"] += 1
        for i, j, label in edits:
            target[k,i,j] = target[k,j,i] = label
    logits = predicted.symmetric_bond_logits
    pairs = (mask[:,:,None] & mask[:,None,:]).triu(1).to(logits.device)
    changed = (target != hard.bonds).to(logits.device)
    labels = target.to(logits.device)
    competing = logits.masked_fill(F.one_hot(labels, logits.size(-1)).bool(), -torch.inf).amax(-1)
    gap = logits.gather(-1, labels[...,None]).squeeze(-1) - competing
    original = raw.symmetric_bond_logits.topk(2, dim=-1).values
    keep = (original[...,0] - original[...,1]).clamp(max=.25)
    margin = torch.where(changed, .5, keep)
    return (F.relu(margin-gap) * pairs).sum() / len(target)


def context_study(args):
    name = args.variant.removeprefix("context_")
    _check_cuda_requirement(dict(execution=dict(gpu_cpus=4), cuda_requirement=GPU))
    parent = args.parent.parent / name
    path = checkpoint(parent, START, PARENTS[name])
    model, _ = load_model(path, "cpu")
    model.cuda().eval().requires_grad_(False)
    torch.manual_seed(26120460)
    base = model.decoder
    head = BondContext(model.spec).cuda()
    model.decoder = torch.nn.Sequential(base, head).eval()
    optimizer = torch.optim.AdamW(head.parameters(), lr=.001, weight_decay=.0001)
    generator = torch.Generator().manual_seed(26120461)
    config = read(args.config)
    validation = BalancedSparseCorpus(config["data"], expected_sha256=config["data_sha256"]).split("val")
    args.output.mkdir(exist_ok=False)
    write_json(Path(os.environ["DBMOL_LAUNCH_READY"]), dict(status="models_and_inputs_ready",
               job_id=os.environ["LSB_JOBID"], nonce=os.environ["DBMOL_LAUNCH_NONCE"]))
    policy = dict(read(args.policy)["panel"], seed=26120421, prior_points=8192,
                  monitor_motifs=False, failure_details=True)
    fixed = OccupancyMonitor(policy, validation, model, args.output, 0)
    results = {}

    def measure(monitor, step, tag):
        draws = args.output / (tag + ".json")
        event = monitor.record(model, dict(updates=step), force=True, draws_path=draws)
        results[tag] = dict(yields=motif_yield(draws), failures=event["prior_failure_details"],
                            valid=event["prior_valid"], points=event["prior_points"],
                            reconstruction_exact=event["reconstruction_exact"],
                            reconstruction_valid=event["reconstruction_valid"],
                            wilson95=wilson(event["prior_valid"],event["prior_points"]))
        print(tag, results[tag]["valid"], flush=True)

    measure(fixed, 0, "start")
    counts = Counter()
    for step in range(1, 2501):
        optimizer.zero_grad(set_to_none=True)
        for z in torch.randn(64, model.config.latent, generator=generator).split(16):
            with torch.no_grad():
                raw = base(z.cuda())
            loss = context_loss(raw, head(raw), model.spec, counts) / 4
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite readout loss")
            loss.backward()
        torch.nn.utils.clip_grad_norm_(head.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
        if step in (500, 1500, 2500):
            torch.save(dict(parent=read(parent/"latest.json"), head=head.state_dict(),
                            step=step), args.output/f"head-{step}.pt")
            measure(fixed, step, f"step-{step}")
            write_json(args.output/"progress.json", dict(results=results, counts=dict(counts)))
    destination = args.output/"holdout"
    destination.mkdir()
    holdout = OccupancyMonitor(dict(policy, seed=26120462, prior_points=50000),
                               validation, model, destination, 0)
    model.decoder = base
    measure(holdout, 0, "holdout-base")
    model.decoder = torch.nn.Sequential(base, head).eval()
    measure(holdout, 2500, "holdout-context")
    write_json(args.output/"summary.json",dict(results=results, counts=dict(counts)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("config", "source-dir", "resume-expanded-from", "output", "policy", "parent"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--resume-sha256", required=True)
    parser.add_argument("--variant", choices=[*ABLATIONS,*FACTORIAL,"context_control","context_wide64"], required=True)
    args = parser.parse_args()
    if args.variant in FACTORIAL:
        replay, projection = FACTORIAL[args.variant]
        options = dict(study="repair-replay-factorial-v1", ablation=args.variant,
                       repair_replay=replay, projection=projection, holdout_seed=26120571)
        args.variant = "control0"
        train(args, LossStudy, options)
    elif args.variant in ABLATIONS:
        options = dict(ABLATIONS[args.variant], ablation=args.variant, study="single-decoder-loss-v1")
        args.variant = "control0"
        train(args, LossStudy, options)
    else:
        context_study(args)

"""Long matched diagnostic from the parent of the failed aromatic continuation."""

import argparse
import json
from pathlib import Path

import torch

from experiments.vae.amide_retention import amide_backward, build_amides
from experiments.vae.aromatic_continuation import compare_panel
from experiments.vae.aromatic_margin import MarginProtocol
from experiments.vae.attention_next_leg import run
from experiments.vae.motif_bank_fates import site_fates
from experiments.vae.whole_ring import build_sites
from latentmol.experiments import write_json
from latentmol.training.occupancy_monitor import OccupancyMonitor
from latentmol.training.projected_continuation import projected_update


ARMS = ("base", "fixed", "refresh", "refresh_amide", "teacher_mask", "refresh_quarter", "refresh_kekule")
SWITCH = 512
CADENCE = 256
AMIDE_WEIGHT = 0.03


class MatchedPilot:
    def __init__(self, policy, arm):
        self.policy = policy
        self.arm = arm
        self.passed = True
        self.last_recorded = None

    def prepare(self, validation, model, output, initial):
        self.initial = initial
        if initial != self.policy["checkpoint_updates"]:
            raise ValueError("Unexpected parent")
        self.directory = output / "motif-panel"
        self.directory.mkdir()
        self.monitor = OccupancyMonitor(self.policy["panel"], validation, model, self.directory, initial)
        mode = model.training
        model.eval()
        try:
            if self.arm != "base":
                self.protocol = MarginProtocol(model, seed=self.policy["bank_seed"])
                self.parent_sites = self.protocol.sites
                write_json(self.directory / "bank-initial.json", self.protocol.audit)
            if self.arm == "refresh_amide":
                self.amides = build_amides(model, 4096, self.policy["bank_seed"] + 20000)
                write_json(self.directory / "amide-bank.json", {"sites": len(self.amides)})
        finally:
            model.train(mode)
        return self

    def record(self, model, cursor, *, force=False):
        offset = cursor["updates"] - self.initial
        if offset == self.last_recorded:
            return self.passed
        panel = self.monitor.record(model, cursor, force=force, draws_path=self.directory / f"draws-{offset}.json")
        if panel is None:
            return self.passed
        self.last_recorded = offset
        if offset == 0:
            self.baseline = panel
        change = compare_panel(self.baseline, panel, self.policy["tolerances"])
        self.passed = all(change["quality"].values())
        if self.arm != "base":
            change["parent_sites"] = site_fates(model, self.parent_sites)
            if self.protocol.sites is not self.parent_sites:
                change["current_sites"] = site_fates(model, self.protocol.sites)
        write_json(self.directory / f"decision-{offset}.json", dict(passed=self.passed, **change))
        return self.passed

    def update(self, config, model, reference, optimizer, hard, training, composition, teacher,
               generators, absolute, epoch, microbatch):
        step = absolute - self.initial
        refresh = self.arm in ("refresh", "refresh_amide", "refresh_quarter", "refresh_kekule") and step >= SWITCH
        if refresh and (step - SWITCH) % CADENCE == 0:
            # Refresh only the edit sites. Positive and background replay stay pinned to the parent.
            mode = model.training
            model.eval()
            try:
                before = site_fates(model, self.protocol.sites)
                seed = self.policy["bank_seed"] + 1000 + step
                self.protocol.sites, counts = build_sites(model, 4096, seed)
            finally:
                model.train(mode)
            write_json(self.directory / f"bank-{step}.json", dict(previous=before, seed=seed, new=counts))
        edit_scale = 0.25 if refresh and self.arm == "refresh_quarter" else 1.0
        objective = "kekule" if refresh and self.arm == "refresh_kekule" else "margin"
        ring = None if self.arm == "base" else self.protocol.auxiliary(
            objective, model, step, weight=self.policy["weight"], edit_scale=edit_scale)
        auxiliary = ring
        if refresh and self.arm == "refresh_amide" and ring is not None:
            rng = torch.Generator().manual_seed(self.policy["bank_seed"] + 30000 + step)
            batch = [self.amides[i] for i in torch.randint(len(self.amides), (8,), generator=rng).tolist()]

            def auxiliary():
                value, stats = ring()
                amide_value, reasons = amide_backward(model, batch, AMIDE_WEIGHT)
                return value + amide_value, dict(stats, amide_loss=amide_value, amide_sites=reasons)

        kwargs = {}
        if "additional_auxiliary" in config:
            original = auxiliary
            def auxiliary():
                value, stats = original() if original else (0., {})
                extra, detail = config["additional_auxiliary"]()
                return value + extra, dict(stats, selective=detail)
        if self.arm == "teacher_mask" and step >= config.get("amide_mask_after", SWITCH):
            from experiments.vae.amide_teacher_conflicts import conditional_without_amide_conflicts
            kwargs["conditional_override"] = conditional_without_amide_conflicts
        return projected_update(config, model, reference, optimizer, hard, training, composition, teacher,
                                generators, absolute, epoch, microbatch, auxiliary_before_clip=auxiliary, **kwargs)


def main(args):
    policy = json.loads(args.policy.read_bytes())
    if policy["checkpoint_sha256"] != args.resume_sha256 or policy["updates"] != 2000:
        raise ValueError("Unmatched checkpoint or horizon")
    experiment = MatchedPilot(policy, args.arm)
    # Use the original production monitors, RNG restoration, data order, and optimizer.
    # Each diagnostic arm has its own checkpoint history and output directory.
    recipe = dict(policy, study="motif-refresh-v1", arm=args.arm, refresh_interval=CADENCE,
                  switch=SWITCH, amide_weight=AMIDE_WEIGHT, wall_seconds=16500)
    report = run(args, continuation=recipe, update_fn=experiment.update, evaluation_guard_factory=experiment.prepare)
    if report["segment_updates"] != policy["updates"] or not experiment.passed:
        raise RuntimeError(f"Arm {args.arm} stopped at {report['segment_updates']}: {report['stop_reason']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("config", "source-dir", "resume-expanded-from", "output", "policy"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--arm", choices=ARMS, required=True)
    parser.add_argument("--resume-sha256", required=True)
    main(parser.parse_args())

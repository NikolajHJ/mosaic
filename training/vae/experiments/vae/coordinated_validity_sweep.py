"""Screen matched changes to prior validity supervision on the coordinated decoder."""

import argparse
from dataclasses import replace
from functools import partial
import json
from pathlib import Path

from experiments.vae.attention_next_leg import run
from experiments.vae.coordinated_bundle import Bundle
from experiments.vae.decoder_coordination_pilot import DecoderStudy
from latentmol.guidance.prior_validity import repair_prior_backward
from latentmol.models import GraphAutoencoder
from latentmol.training.projected_continuation import _read_resume


PARENT_UPDATE = 649910
PARENT_SHA = "d7a753221e0f22850a0a14cf79dd4f23526709dea64d73f185ffb3369fdccb14"
UPDATES = 512
ARMS = {
    "control": {},
    "eval16": {"points": 16},
    "wide64": {"points": 64},
    "balanced": {"points": 64, "balanced": True},
    "degree": {"points": 64, "balanced": True, "budget": "degree"},
    "orders": {"points": 64, "balanced": True, "budget": "order"},
    "retention": {"points": 64, "balanced": True, "retain": True},
    "no_projection": {"points": 64, "balanced": True, "projection": False},
}


class ValiditySweep(Bundle):
    def resume(self, template, parent, source, payload, size, identity):
        directory = self.args.parent
        layout = replace(template.config, coordinated_bonds=True)
        template = GraphAutoencoder(template.spec, layout)
        fork = json.loads((directory / "fork.json").read_bytes())
        receipt, state = _read_resume(directory / "latest.json", fork["config_sha256"],
                                      dict(source, microbatch=16), template, payload, 3, size)
        if (receipt["updates"], receipt["sha256"]) != (PARENT_UPDATE, PARENT_SHA):
            raise ValueError("The validity sweep requires the pinned joint checkpoint")
        return template, state

    def update(self, config, model, reference, optimizer, hard, training, composition, teacher,
               generators, absolute, epoch, microbatch):
        options = ARMS[self.args.variant]
        if not options:
            return super().update(config, model, reference, optimizer, hard, training, composition,
                                  teacher, generators, absolute, epoch, microbatch)
        # Keep the identical aromatic, amide masking, and periodic selective
        # objectives while replacing only the legacy first-microbatch margin.
        config = dict(config)
        config["prior_auxiliary"] = partial(self.prior_backward, options=options, batch=microbatch)
        if not options.get("projection", True):
            config["projection"] = dict(config["projection"], weight=0.)
        return super().update(config, model, reference, optimizer, hard, training, composition,
                              teacher, generators, absolute, epoch, microbatch)

    def prior_backward(self, model, prior, *, options, batch):
        return repair_prior_backward(
            model, prior[:options["points"]], batch=batch,
            balanced=options.get("balanced", False), budget=options.get("budget"),
            frozen=self.teacher if options.get("retain") else None)


def main(args):
    ancestor = json.loads(args.policy.read_bytes())
    settings = dict(
        ancestor, study="coordinated-prior-validity-sweep-v1", variant=args.variant,
        prior_repair=ARMS[args.variant], arm="bundle", coordinated_sha256=PARENT_SHA,
        repair_mode="joint", updates=UPDATES, wall_seconds=15700, allocation_queue="gpuv100",
        cuda_requirement=dict(name_contains="V100", minimum_gib=30, maximum_gib=34),
        fresh_seed=26120372, bank_seed=26120232,
        panel=dict(ancestor["panel"], early_updates=[256, UPDATES], prior_points=8192,
                   seed=26120371, failure_details=True))
    args.arm = "bundle"
    study = ValiditySweep(dict(settings, checkpoint_updates=PARENT_UPDATE), args)
    report = run(args, continuation=settings, configure_student=study.configure, resume_study=study.resume,
                 update_fn=study.update, evaluation_guard_factory=study.prepare)
    if report["segment_updates"] != UPDATES:
        raise RuntimeError(f"Incomplete validity sweep arm: {report['segment_updates']}/{UPDATES} updates")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("config", "source-dir", "resume-expanded-from", "output", "policy", "parent"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--variant", choices=ARMS, required=True)
    parser.add_argument("--resume-sha256", required=True)
    main(parser.parse_args())

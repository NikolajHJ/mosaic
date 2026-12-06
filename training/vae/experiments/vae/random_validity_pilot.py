"""V100 comparison of frozen-encoder control, component bridges and bond-order repairs."""

import argparse
from collections import Counter
import json
from pathlib import Path

import torch

from experiments.vae.attention_next_leg import run
from experiments.vae.decoder_coordination_pilot import DecoderStudy
from latentmol.experiments import write_json
from latentmol.guidance.verified_validity import verified_margin


class Study(DecoderStudy):
    def __init__(self, policy, variant):
        super().__init__(policy, "current")
        self.variant = variant

    def prepare(self, validation, model, output, initial):
        super().prepare(validation, model, output, initial)
        if self.variant == "combined":
            counts = Counter()
            device = next(model.parameters()).device
            with torch.inference_mode():
                model.eval()
                for z in self.monitor.prior.split(16):
                    _, result = verified_margin(model.decode(z.to(device)), model.spec, "combined")
                    counts.update(result)
                model.train()
            write_json(output / "starting-repair-coverage.json", counts)
        return self

    def update(self, config, *args):
        if self.variant != "control":
            config = dict(config, verified_repair_mode=self.variant, verified_repair_weight=0.1)
        return super().update(config, *args)

    def record(self, model, cursor, *, force=False):
        super().record(model, cursor, force=force)
        return True  # Preserve all quality decisions for the matched fixed-horizon comparison.


def main(args):
    policy = json.loads(args.policy.read_bytes())
    policy.update(study="v100-verified-bond-margin-v1", updates=1536, allocation_queue="gpuv100",
                  cuda_requirement=dict(name_contains="V100", minimum_gib=30, maximum_gib=34),
                  architecture="current", variant=args.arm, repair_weight=0.1,
                  fresh_seed=2026120217, wall_seconds=60000)
    policy["panel"]["early_updates"] = [512, 1536]
    experiment = Study(policy, args.arm)
    report = run(args, continuation=policy, configure_student=experiment.configure,
                 update_fn=experiment.update, evaluation_guard_factory=experiment.prepare)
    if report["segment_updates"] != policy["updates"]:
        raise RuntimeError(f"Incomplete validity study: {report['stop_reason']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("config", "source-dir", "resume-expanded-from", "output", "policy"):
        parser.add_argument("--" + option, type=Path, required=True)
    parser.add_argument("--arm", choices=("control","bridges","combined"), required=True)
    parser.add_argument("--resume-sha256", required=True)
    main(parser.parse_args())

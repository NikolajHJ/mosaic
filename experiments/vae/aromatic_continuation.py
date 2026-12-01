"""Continue the production VAE with sparse aromatic-margin guidance."""

import argparse
import json
from pathlib import Path

from experiments.vae.aromatic_margin import MarginProtocol
from experiments.vae.attention_next_leg import run
from latentmol.experiments import write_json
from latentmol.training.occupancy_monitor import OccupancyMonitor
from latentmol.training.projected_continuation import projected_update


def compare_panel(baseline, panel, tolerances):
    """Compare counts on the same generation and reconstruction panel."""
    for field in ("seed", "categorical_seed", "validation_rows", "prior_points", "validation_points"):
        if baseline[field] != panel[field]:
            raise ValueError(f"Evaluation membership changed: {field}")
    categorical = panel["prior_categorical_motifs"]
    start_categorical = baseline["prior_categorical_motifs"]
    delta = dict(
        sampled_validity=(categorical["valid"] - start_categorical["valid"]) / panel["prior_points"],
        argmax_validity=(panel["prior_valid"] - baseline["prior_valid"]) / panel["prior_points"],
        reconstruction=(panel["reconstruction_exact"] - baseline["reconstruction_exact"])
        / panel["validation_points"],
        aromatic=categorical["distinct_valid_aromatic"] - start_categorical["distinct_valid_aromatic"],
        amide=categorical["distinct_valid_amide"] - start_categorical["distinct_valid_amide"],
        scaffolds=categorical["distinct_nonempty_scaffolds"] - start_categorical["distinct_nonempty_scaffolds"],
    )
    quality = {key: delta[key] >= -tolerance for key, tolerance in tolerances.items()}
    return dict(delta=delta, quality=quality, both_motifs_improved=delta["aromatic"] > 0 and delta["amide"] > 0)


class AromaticContinuation:
    """Build verified targets from the parent and evaluate independent fixed draws."""

    def __init__(self, recipe):
        self.recipe = recipe
        self.baseline = self.monitor = self.protocol = None
        self.keep_training = True

    def prepare(self, validation, model, output, initial_update):
        if initial_update != self.recipe["checkpoint_updates"]:
            raise ValueError("Unexpected guard starting update")
        self.initial_update = initial_update
        self.directory = output / "aromatic-panel"
        self.directory.mkdir()
        self.monitor = OccupancyMonitor(self.recipe["panel"], validation, model, self.directory, initial_update)
        was_training = model.training
        model.eval()
        try:
            self.protocol = MarginProtocol(model, seed=self.recipe["bank_seed"])
        finally:
            model.train(was_training)
        write_json(self.directory / "training-bank.json", self.protocol.audit)
        return self

    def record(self, model, cursor, *, force=False):
        offset = cursor["updates"] - self.initial_update
        event = self.monitor.record(model, cursor, force=force, draws_path=self.directory / f"draws-{offset}.json")
        if event is None:
            return self.keep_training
        if offset == 0:
            self.baseline = event
        change = compare_panel(self.baseline, event, self.recipe["tolerances"])
        final = offset == self.recipe["updates"]
        self.keep_training = all(change["quality"].values()) and (not final or change["both_motifs_improved"])
        write_json(self.directory / f"decision-{offset}.json",
                   dict(updates=cursor["updates"], offset=offset, final=final, passed=self.keep_training, **change))
        return self.keep_training

    def update(self, config, model, reference, optimizer, hard, training, composition, teacher,
               generators, absolute, epoch, microbatch):
        auxiliary = self.protocol.auxiliary("margin", model, absolute - self.initial_update,
                                            weight=self.recipe["weight"])
        return projected_update(config, model, reference, optimizer, hard, training, composition, teacher,
                                generators, absolute, epoch, microbatch, auxiliary_before_clip=auxiliary)


def main(args):
    recipe = json.loads(args.policy.read_bytes())
    bank_seeds = {recipe["bank_seed"] + offset for offset in (0, 2, 5)}
    panel_seed = recipe["panel"]["seed"]
    if (recipe["checkpoint_sha256"] != args.resume_sha256
            or bank_seeds.intersection((panel_seed, panel_seed + 1))
            or recipe["panel"]["early_updates"][-1] != recipe["updates"]):
        raise ValueError("Checkpoint, independent seed or final evaluation differs from the production recipe")
    extension = AromaticContinuation(recipe)
    report = run(args, continuation=recipe, update_fn=extension.update, evaluation_guard_factory=extension.prepare)
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("config", "policy", "source-dir", "resume-expanded-from", "output"):
        parser.add_argument("--" + arg, required=True, type=Path)
    parser.add_argument("--resume-sha256", required=True)
    main(parser.parse_args())

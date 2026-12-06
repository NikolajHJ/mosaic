"""Matched decoder-only forks from checkpoint 647862. Run each arm as an independent job."""

import argparse
from collections import Counter, defaultdict
from dataclasses import replace
import json
from pathlib import Path

import torch
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors
from rdkit.Chem.Scaffolds.MurckoScaffold import MurckoScaffoldSmiles

from experiments.vae.attention_next_leg import run
from experiments.vae.motif_refresh_pilot import MatchedPilot
from latentmol.experiments import write_json
from latentmol.guidance.motif_completion import AMIDE
from latentmol.training.occupancy_monitor import OccupancyMonitor
from latentmol.training.combined_continuation import state_digest
from latentmol.models import GraphAutoencoder
from latentmol.training.projected_continuation import _read_resume


def motif_yield(path, *, recover=None):
    """Keep failures in each atom-count denominator and separate unique products and scaffolds."""
    data = json.loads(path.read_bytes())
    groups = defaultdict(Counter)
    identities, scaffolds = defaultdict(set), defaultdict(set)
    for index, (smiles, size) in enumerate(zip(data["argmax"], data["argmax_atom_counts"], strict=True)):
        lower = 0 if size == 0 else (size - 1) // 10 * 10 + 1
        bins = ("all", "0" if not lower else f"{lower}-{lower+9}")
        mol = Chem.MolFromSmiles(smiles) if smiles else None
        if smiles and mol is None and recover is not None:
            mol = recover(index, smiles)
        labels = []
        if mol is not None:
            labels.append("valid")
            if rdMolDescriptors.CalcNumAromaticRings(mol):
                labels.append("aromatic")
            if mol.HasSubstructMatch(AMIDE):
                labels.append("amide")
            scaffold = MurckoScaffoldSmiles(mol=mol)
        for key in bins:
            groups[key]["draws"] += 1
            for label in labels:
                groups[key][label] += 1
                identities[key, label].add(smiles)
                if scaffold:
                    scaffolds[key, label].add(scaffold)
    return {key: dict(draws=counts["draws"], motifs={
        label: dict(count=counts[label], per_1000=1000 * counts[label] / counts["draws"],
                    distinct=len(identities[key, label]), nonempty_scaffolds=len(scaffolds[key, label]))
        for label in ("valid", "aromatic", "amide")}) for key, counts in groups.items()}


class DecoderStudy(MatchedPilot):
    def __init__(self, policy, architecture, previous=None, original_study=None):
        super().__init__(policy, "teacher_mask")
        self.architecture = architecture
        self.previous = previous
        self.original_study = original_study or previous

    def resume(self, template, parent, source, payload, size, identity):
        if json.loads((self.previous / "summary.json").read_bytes())["stop_reason"] != "quality_guard_failed":
            raise ValueError("Expected the original safeguard stop")
        self.parent_template, self.parent_state = template, parent["model_state"]
        template = GraphAutoencoder(template.spec, replace(template.config,
                                    coordinated_bonds=self.architecture == "coordinated"))
        recipe = dict(source, microbatch=self.policy["microbatch"])
        receipt, state = _read_resume(self.previous / "latest.json", identity, recipe, template, payload, 3, size)
        self.offset = receipt["updates"] - self.policy["checkpoint_updates"]
        if not 0 < self.offset < self.policy["updates"]:
            raise ValueError("Unexpected resume offset")
        return template, state

    @torch.no_grad()
    def configure(self, model, optimizer, output):
        model.encoder.requires_grad_(False)
        if self.previous is not None:
            self.encoder_sha = state_digest(model.encoder.state_dict())
            expected = json.loads((self.original_study / "architecture.json").read_bytes())["encoder_sha256"]
            if self.encoder_sha != expected:
                raise ValueError("Frozen encoder differs from the original run")
            return
        model.eval()
        device = next(model.parameters()).device
        z = torch.randn(16, model.config.latent, generator=torch.Generator().manual_seed(261201)).to(device)
        before = model.decode(z)
        self.encoder_sha = state_digest(model.encoder.state_dict())
        if self.architecture == "coordinated":
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(self.policy["graft_seed"])
                model.decoder.enable_coordination()
            model.config = replace(model.config, coordinated_bonds=True)
            optimizer.param_groups[0]["params"].extend(model.decoder.coordination.parameters())
        if len(optimizer.param_groups) != 1 or list(map(id, optimizer.param_groups[0]["params"])) != list(map(id, model.parameters())):
            raise RuntimeError("Checkpoint optimizer order was not preserved")
        after = model.decode(z)
        errors = {k: (getattr(before, k) - getattr(after, k)).abs().max().item()
                  for k in ("atoms", "charges", "bonds")}
        if any(value != 0 for value in errors.values()):
            raise RuntimeError(f"Decoder differs from the parent at initialization: {errors}")
        write_json(output / "architecture.json", dict(architecture=self.architecture, max_logit_error=errors,
                   encoder_sha256=self.encoder_sha, encoder_parameters=sum(p.numel() for p in model.encoder.parameters()),
                   decoder_parameters=sum(p.numel() for p in model.decoder.parameters())))
        model.train()

    def prepare(self, validation, model, output, initial):
        if self.previous is None:
            super().prepare(validation, model, output, initial)
        else:
            if initial != self.policy["checkpoint_updates"] + self.offset:
                raise ValueError("Unexpected continuation cursor")
            parent = self.parent_template
            parent.load_state_dict(self.parent_state)
            parent.to(next(model.parameters()).device).eval()
            super().prepare(validation, parent, output, self.policy["checkpoint_updates"])
            old = self.original_study / "motif-panel"
            name = "bank-initial.json"
            if json.loads((self.directory / name).read_bytes()) != json.loads((old / name).read_bytes()):
                raise ValueError("Fixed aromatic bank differs from the original run")
            self.baseline = json.loads((old / "quality-panel.jsonl").read_text().splitlines()[0])
            self.last_recorded = self.offset
            del self.parent_template, self.parent_state
        self.validation = validation
        return self

    def record(self, model, cursor, *, force=False):
        previous = self.last_recorded
        passed = super().record(model, cursor, force=force)
        if self.last_recorded == previous:
            return passed or self.previous is not None
        if state_digest(model.encoder.state_dict()) != self.encoder_sha:
            raise RuntimeError("Frozen encoder changed")
        offset = self.last_recorded
        write_json(self.directory / f"argmax-yield-{offset}.json",
                   motif_yield(self.directory / f"draws-{offset}.json"))
        if offset == self.policy["updates"]:
            destination = self.directory / "fresh"
            destination.mkdir()
            policy = dict(self.policy["panel"], seed=self.policy["fresh_seed"])
            monitor = OccupancyMonitor(policy, self.validation, model, destination, self.initial)
            draws = destination / "draws.json"
            monitor.record(model, cursor, force=True, draws_path=draws)
            write_json(destination / "argmax-yield.json", motif_yield(draws))
        return passed or self.previous is not None

    def update(self, config, model, reference, optimizer, hard, training, composition, teacher,
               generators, absolute, epoch, microbatch):
        if len(hard.atoms) != 240 or training.loss.atom_order != "graph":
            raise ValueError("Both arms require 240 real/240 random and graph-matched reconstruction")
        # A separate per-update stream makes posterior noise independent of how
        # many dropout calls the other architecture made on its previous update.
        torch.manual_seed(self.policy["graft_seed"] + absolute)
        model.encoder.eval()
        if self.architecture == "coordinated":
            model.decoder.coordination.transition_updates.fill_(min(128, absolute - self.initial + 1))
        recipe = {k: v for k, v in config.items() if k not in ("functional_groups", "generated_roundtrip", "direct_motif")}
        recipe["decoder_only"] = True
        return super().update(recipe, model, reference, optimizer, hard, training, composition, teacher,
                              generators, absolute, epoch, microbatch)


def main(args):
    policy = json.loads(args.policy.read_bytes())
    if args.resume_sha256 != policy["checkpoint_sha256"] or policy["updates"] != 6000:
        raise ValueError("Wrong checkpoint or comparison length")
    if args.original_study is not None and args.continue_stopped is None:
        raise ValueError("The original study is only needed when resuming")
    experiment = DecoderStudy(policy, args.arm, args.continue_stopped, args.original_study)
    target_update = policy["checkpoint_updates"] + policy["updates"]
    report = run(args, continuation=dict(policy, architecture=args.arm), configure_student=experiment.configure,
                 update_fn=experiment.update, evaluation_guard_factory=experiment.prepare,
                 resume_study=experiment.resume if args.continue_stopped else None,
                 target_update=target_update if args.continue_stopped else None)
    if report["updates"] != target_update or (
            args.continue_stopped is None and not experiment.passed):
        raise RuntimeError(f"{args.arm} completed {report['segment_updates']} updates: {report['stop_reason']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("config", "source-dir", "resume-expanded-from", "output", "policy"):
        parser.add_argument("--" + option, type=Path, required=True)
    parser.add_argument("--arm", choices=("current", "coordinated"), required=True)
    parser.add_argument("--resume-sha256", required=True)
    parser.add_argument("--continue-stopped", type=Path)
    parser.add_argument("--original-study", type=Path)
    main(parser.parse_args())

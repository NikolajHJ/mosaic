"""Verify composition of independently calibrated growth and fragment heads."""

import argparse
import ast
import json
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import NamedTuple

import torch
from experiments.vae.compact_aromatic_common import (
    add_common_arguments,
    matched_generation,
    matched_reconstruction,
    prepare_experiment,
)
from experiments.vae.compact_group_distribution import load_readout
from experiments.vae.compact_group_repeat import (
    add_locked_heads,
    fixed_pass,
    load_fixed_head,
    outputs,
    target_distance,
)
from experiments.vae.compact_motif_fragments import GROUPS as FRAGMENTS
from experiments.vae.compact_motif_fragments import (
    candidates as fragment_candidates,
)
from experiments.vae.compact_motif_fragments import (
    replay,
    select_edits,
)
from experiments.vae.compact_motif_growth import GROUPS as GROWTH
from experiments.vae.compact_motif_growth import (
    apply_action,
    growth_ranker,
    load_pair_catalog,
)
from experiments.vae.compact_motif_growth import candidates as growth_candidates
from latentmol.experiments import file_sha256, write_json
from latentmol.representation import DecoderOutput


def policy(path, groups):
    settings = json.loads((path / "inputs.json").read_text())["args"]
    record = json.loads((path / "selection.json").read_text())
    offset = record["selected"]
    if offset is None:
        raise ValueError(f"{path.name} has no selected policy")
    calibration = path / "calibrated-thresholds.json"
    if calibration.is_file():
        thresholds = json.loads(calibration.read_text())
    else:
        focus = (
            record.get("focus")
            or ast.literal_eval(settings.get("focus", "None"))
            or groups
        )
        thresholds = dict.fromkeys(focus, 0)
    return settings, {g: float(t) + offset for g, t in thresholds.items()}


class RankedEdits(NamedTuple):
    """Best score per molecule and class, and an application with shared candidates."""

    peaks: torch.Tensor
    apply: Callable[[dict[str, float], torch.Tensor], DecoderOutput]


def margins(scores, focus, thresholds):
    cols = [focus.index(g) for g in thresholds]
    return scores[..., cols] - scores.new_tensor(list(thresholds.values()))


def growth_rankings(exp, directory, head_sha, pair_sha):
    path = directory / "motif-head.pt"
    if file_sha256(path) != head_sha:
        raise ValueError("Wrong growth head")
    settings = json.loads((directory / "inputs.json").read_text())["args"]
    spec = exp.model.compact.spec
    content = torch.load(path, weights_only=True, map_location="cpu")
    width = content["0.weight"].shape[1]
    model = growth_ranker(width).to(exp.device)
    model.load_state_dict(content)
    model.eval().requires_grad_(False)
    pairs = None
    if settings.get("double") == "True":
        pairs = load_pair_catalog(
            directory / "terminal-pair-catalog.json",
            pair_sha,
            spec,
            exp.device,
        )

    def rank(raw, focus):
        _, plan, keep, x = growth_candidates(
            raw,
            spec,
            int(settings["per_element"]),
            ast.literal_eval(settings["modes"]),
            settings["joint"] == "True",
            pairs,
        )
        # The earlier single-terminal checkpoint predates the second-element
        # feature. Its candidate features match after removing that zero-action block.
        if pairs is None and x.shape[-1] == width + len(spec.atomic_numbers):
            x = torch.cat((x[..., : -len(spec.atomic_numbers) - 2], x[..., -2:]), -1)
        p = model(x)
        idx = [GROWTH.index(g) + 1 for g in focus]
        score = torch.minimum(p[..., :1], p[..., idx]).masked_fill(
            ~keep[..., None], -torch.inf
        )

        def apply(thresholds, gate):
            margin, where = margins(score, focus, thresholds).amax(-1).max(1)
            action = plan[torch.arange(len(where), device=where.device), where]
            return apply_action(raw, spec, action, margin, gate)

        return RankedEdits(score.amax(1), apply)

    return rank


def fragment_replay_options(directory, head_sha, catalog_sha, *, sites=None):
    source = json.loads((directory / "inputs.json").read_text())["args"]
    return SimpleNamespace(
        replay_head=directory / "fragment-head.pt",
        replay_head_sha=head_sha,
        replay_catalog=directory / "catalog.json",
        replay_catalog_sha=catalog_sha,
        sites=int(source["sites"]) if sites is None else sites,
        fragment_size=int(source["fragment_size"]),
        branch_context=source.get("branch_context") == "True",
    )


def fragment_rankings(exp, opts, catalog, options, net, edits):
    spec = exp.model.compact.spec

    def rank(raw, focus):
        proposal = fragment_candidates(raw, spec, catalog, options, opts)
        peaks = raw.atoms.new_full((len(raw.atoms), len(focus)), -torch.inf)
        if proposal is None:
            return RankedEdits(peaks, lambda thresholds, gate: raw)

        owner, parent, ids, side, x = proposal
        out = net(x, ids)
        idx = [FRAGMENTS.index(g) + 1 for g in focus]
        score = torch.minimum(out[:, :1], out[:, idx])
        peaks.scatter_reduce_(
            0, owner[:, None].expand_as(score), score, reduce="amax", include_self=True
        )

        def apply(thresholds, gate):
            return select_edits(
                raw,
                spec,
                owner,
                parent,
                ids,
                side,
                catalog,
                margins(score, focus, thresholds),
                gate,
                0,
                edits,
            )

        return RankedEdits(peaks, apply)

    return rank


def load_growth(args, exp):
    _, limit = policy(args.growth_dir, GROWTH)
    rank = growth_rankings(exp, args.growth_dir, args.growth_sha, args.pair_sha)
    return lambda raw, gate: rank(raw, tuple(limit)).apply(limit, gate)


def load_fragments(args, exp):
    settings, limit = policy(args.fragment_policy, FRAGMENTS)
    opts = fragment_replay_options(
        args.fragment_dir, args.fragment_sha, args.catalog_sha
    )
    opts.sites = int(settings["sites"])
    opts.fragment_size = int(settings["fragment_size"])
    catalog, options, net = replay(opts, exp)
    edits = int(settings.get("edits", 1))
    rank = fragment_rankings(exp, opts, catalog, options, net, edits)
    return lambda raw, gate: rank(raw, tuple(limit)).apply(limit, gate)


def add_stack_arguments(parser):
    add_locked_heads(parser)
    for key in ("growth-dir", "fragment-dir", "fragment-policy"):
        parser.add_argument("--" + key, type=Path, required=True)
    for key in ("growth-sha", "fragment-sha", "catalog-sha"):
        parser.add_argument("--" + key, required=True)
    parser.add_argument("--pair-sha")


def main(args):
    exp = prepare_experiment(args)
    if args.smoke:
        return
    spec = exp.model.compact.spec
    first = load_readout(args, exp)
    fixed = load_fixed_head(args, exp)
    growth = load_growth(args, exp)
    fragment = load_fragments(args, exp)
    rows = json.loads((args.cohorts / "train.json").read_text())["rows"]

    def run(z, prepared):
        gate = prepared[3]
        raw = fixed_pass(first(z, prepared), spec, fixed, gate)
        leaf = growth(raw, gate)
        parts = fragment(raw, gate)
        return {
            "fixed": raw,
            "growth": leaf,
            "fragment": parts,
            "growth-then-fragment": fragment(leaf, gate),
            "fragment-then-growth": growth(parts, gate),
        }

    matched_reconstruction(args, exp, "test", run)
    matched_generation(args, exp, args.screen, 901, "prior-screen", run)
    seen = outputs(args, exp, "prior-screen", rows)
    if args.target_profile:
        write_json(
            args.output / "stack-target-distance.json",
            target_distance(
                args.output / "prior-screen-groups-by-size.json",
                args.target_profile,
                seen,
                GROWTH,
            ),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_arguments(parser)
    add_stack_arguments(parser)
    parser.add_argument("--target-profile", type=Path)
    main(parser.parse_args())

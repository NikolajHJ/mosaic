"""Verify composition of independently calibrated growth and fragment heads."""

import argparse
import ast
import json
from pathlib import Path
from types import SimpleNamespace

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


def load_growth(args, exp):
    path = args.growth_dir / "motif-head.pt"
    if file_sha256(path) != args.growth_sha:
        raise ValueError("Wrong growth head")
    settings, limit = policy(args.growth_dir, GROWTH)
    spec = exp.model.compact.spec
    content = torch.load(path, weights_only=True, map_location="cpu")
    width = content["0.weight"].shape[1]
    model = growth_ranker(width).to(exp.device)
    model.load_state_dict(content)
    model.eval().requires_grad_(False)
    pairs = None
    if settings.get("double") == "True":
        pairs = load_pair_catalog(
            args.growth_dir / "terminal-pair-catalog.json",
            args.pair_sha,
            spec,
            exp.device,
        )

    def run(raw, gate):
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
        idx = [GROWTH.index(g) + 1 for g in limit]
        score = (
            torch.minimum(p[..., :1], p[..., idx]) - p.new_tensor(list(limit.values()))
        ).amax(-1)
        margin, where = score.masked_fill(~keep, -1e4).max(1)
        action = plan[torch.arange(len(where), device=where.device), where]
        return apply_action(raw, spec, action, margin, gate)

    return run


def load_fragments(args, exp):
    spec = exp.model.compact.spec
    settings, limit = policy(args.fragment_policy, FRAGMENTS)
    source = json.loads((args.fragment_dir / "inputs.json").read_text())["args"]
    opts = SimpleNamespace(
        replay_head=args.fragment_dir / "fragment-head.pt",
        replay_head_sha=args.fragment_sha,
        replay_catalog=args.fragment_dir / "catalog.json",
        replay_catalog_sha=args.catalog_sha,
        sites=int(settings["sites"]),
        fragment_size=int(settings["fragment_size"]),
        branch_context=source.get("branch_context") == "True",
    )
    catalog, options, net = replay(opts, exp)
    edits = int(settings.get("edits", 1))

    def run(raw, gate):
        proposal = fragment_candidates(raw, spec, catalog, options, opts)
        if proposal is None:
            return raw
        owner, parent, ids, side, x = proposal
        out = net(x, ids)
        idx = [FRAGMENTS.index(g) + 1 for g in limit]
        score = torch.minimum(out[:, :1], out[:, idx]) - out.new_tensor(
            list(limit.values())
        )
        return select_edits(
            raw, spec, owner, parent, ids, side, catalog, score, gate, 0, edits
        )

    return run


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
    add_locked_heads(parser)
    for key in ("growth-dir", "fragment-dir", "fragment-policy"):
        parser.add_argument("--" + key, type=Path, required=True)
    for key in ("growth-sha", "fragment-sha", "catalog-sha"):
        parser.add_argument("--" + key, required=True)
    parser.add_argument("--pair-sha")
    parser.add_argument("--target-profile", type=Path)
    main(parser.parse_args())

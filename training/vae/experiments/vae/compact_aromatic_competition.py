"""Compare hard ring selection with soft competition over complete perimeters."""

import argparse
import json
from pathlib import Path

import torch
from experiments.vae.compact_aromatic_common import (
    add_common_arguments,
    matched_generation,
    matched_reconstruction,
    prepare_experiment,
)
from experiments.vae.compact_aromatic_structured import (
    proposals,
    ring_scorer,
    shared_ring_output,
)
from latentmol.experiments import file_sha256, write_json
from latentmol.representation import DecoderOutput


def competitive_output(raw, spec, indices, score, threshold, route, temperature):
    """Make a perimeter eligible only when its soft weight exceeds one half."""
    ids, left, right, keep = indices
    largest = score.new_full((len(raw.atoms),), -torch.inf)
    largest.scatter_reduce_(0, ids, score.detach(), reduce="amax", include_self=True)
    relative = ((score - largest[ids]) / temperature).exp()
    normalizer = score.new_zeros(len(raw.atoms)).scatter_add(0, ids, relative)
    dominance = 4 * (relative / normalizer[ids] - 0.50001)
    expected_margin = torch.minimum(score - threshold, dominance)

    logits = raw.symmetric_bond_logits
    category = spec.bond_names.index("AROMATIC")
    owner = ids[:, None].expand_as(left)
    bond = logits[owner, left, right]
    original = bond[..., category]
    competitor = torch.cat((bond[..., :category], bond[..., category + 1 :]), -1).amax(
        -1
    )
    minimum = (original - competitor).masked_fill(~keep, torch.inf).amin(-1) - 1
    active = ((route[ids] - 0.60) / 0.38).clamp(0, 1)
    margin = torch.lerp(minimum.clamp_max(-1), expected_margin, active)
    values = (competitor + margin[:, None])[keep]

    n = logits.shape[1]
    owner, left, right = owner[keep], left[keep], right[keep]
    ij = (owner * n + left) * n + right
    ji = (owner * n + right) * n + left
    aromatic = (
        logits[..., category]
        .flatten()
        .scatter_reduce(
            0,
            torch.cat((ij, ji)),
            torch.cat((values, values)),
            "amax",
            include_self=True,
        )
    )
    bonds = torch.cat(
        (
            logits[..., :category],
            aromatic.view(*logits.shape[:-1], 1),
            logits[..., category + 1 :],
        ),
        -1,
    )
    return DecoderOutput(raw.atoms, raw.charges, bonds)


def predictors(experiment, spec, scorer, selection, temperatures):
    mode, threshold = selection["arm"]

    def predictions(z, prepared):
        joint = experiment.joint(prepared)
        output = {"joint": joint, "hard-ring": joint}
        output.update({f"soft-{t:g}": joint for t in temperatures})
        items = proposals(joint, spec, selection["limit"], selection["chemistry"])
        if items is None:
            return output
        x, indices, closed, _ = items
        considered = closed if mode == "order" else torch.ones_like(closed)
        part = tuple(v[considered] for v in indices)
        score = scorer(x[considered]).flatten()
        output["hard-ring"] = shared_ring_output(
            joint, spec, part, score, threshold, prepared[3]
        )
        for temp in temperatures:
            output[f"soft-{temp:g}"] = competitive_output(
                joint, spec, part, score, threshold, prepared[3], temp
            )
        return output

    return predictions


def main(args):
    experiment = prepare_experiment(args)
    if args.smoke:
        return
    spec = experiment.model.compact.spec
    selection = json.loads(args.selection.read_text())
    weights = args.selection.with_name("ring-scorer.pt")
    if file_sha256(weights) != selection["weights"] or selection.get("feature_sha256"):
        raise ValueError("This comparison needs one standalone ring scorer")
    weights = torch.load(weights, weights_only=True, map_location="cpu")
    scorer = ring_scorer(weights["0.weight"].shape[-1]).to(experiment.device)
    scorer.load_state_dict(weights)
    scorer.eval().requires_grad_(False)
    write_json(args.output / "source-selection.json", selection)
    predict = predictors(experiment, spec, scorer, selection, args.temperatures)
    prior = matched_generation(
        args, experiment, args.screen, 101, "prior-screen", predict
    )
    real = matched_reconstruction(args, experiment, "val", predict)
    options = [
        t
        for t in args.temperatures
        if (row := prior["results"][f"soft-{t:g}"])["valid"] / row["points"] > 0.99
        and row["aromatic"] / row["points"] > 0.20
        and real["pairs"][f"soft-{t:g} vs joint"]["exact"]["lost"] == 0
    ]
    winner = max(options, default=None)
    write_json(args.output / "selection.json", {"temperature": winner})
    if winner is not None and args.confirm:
        predict = predictors(experiment, spec, scorer, selection, [winner])
        matched_reconstruction(args, experiment, "test", predict)
        matched_generation(
            args, experiment, args.confirm, 701, "prior-confirm", predict
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_arguments(parser)
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument(
        "--temperatures", type=float, nargs="+", default=[0.004, 0.02, 0.08]
    )
    args = parser.parse_args()
    if any(t <= 0 for t in args.temperatures):
        parser.error("Competition temperatures must be positive")
    main(args)

"""Measure what the six padded encoder coordinates do during generation."""

import argparse

import torch
from experiments.vae.compact_aromatic_common import (
    add_common_arguments,
    matched_generation,
    matched_reconstruction,
    prepare_experiment,
    random_points,
)
from latentmol.experiments import write_json


def main(args):
    exp = prepare_experiment(args)
    model = exp.model
    slot_width = model.compact.decoder.slot_coordinates
    width = model.compact.latent_dim
    tail = width - slot_width
    if tail <= 0:
        raise ValueError("This checkpoint has no padding to audit")

    z = random_points(8, args.seed + 19).to(exp.device).requires_grad_(True)
    raw = exp.joint(model.prepare(z))
    probability = raw.probabilities()
    rng = torch.Generator(device=exp.device).manual_seed(args.seed + 23)
    readouts = (probability.atoms, probability.charges, probability.bonds)
    score = sum(
        (v * torch.randn(v.shape, generator=rng, device=exp.device)).flatten(1).mean(-1)
        for v in readouts
    )
    (grad,) = torch.autograd.grad(score.sum(), z)
    write_json(
        args.output / "input-sensitivity.json",
        {
            "width": width,
            "slot_width": slot_width,
            "points": len(z),
            "tail_gradient_rms": float(grad[:, slot_width:].square().mean().sqrt()),
            "slot_gradient_rms": float(grad[:, :slot_width].square().mean().sqrt()),
            "tail_gradient_norm_by_coordinate": grad[:, slot_width:]
            .norm(dim=0)
            .tolist(),
        },
    )
    if args.smoke:
        return

    def predictions(z, prepared):
        zero_tail = z.clone()
        zero_tail[:, slot_width:] = 0
        zero_first = z.clone()
        zero_first[:, :tail] = 0
        return {
            "joint": exp.joint(prepared),
            "zero-tail": exp.joint(model.prepare(zero_tail)),
            "same-width-first": exp.joint(model.prepare(zero_first)),
        }

    matched_generation(args, exp, args.screen, 101, "prior-screen", predictions)
    matched_reconstruction(args, exp, "val", predictions)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_arguments(parser)
    main(parser.parse_args())

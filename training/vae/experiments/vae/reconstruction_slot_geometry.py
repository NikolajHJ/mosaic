"""Measure slot routing and latent sensitivity around encoded and Gaussian inputs."""

import argparse
import os
from collections import Counter
from pathlib import Path

import torch
from experiments.vae.cuda_ownership import resolve_visibility
from experiments.vae.portable import load_control, load_degree_decoder
from experiments.vae.reconstruction_fit import take_cohort
from experiments.vae.reconstruction_study import inspect_batch, packed, size_bin
from latentmol.experiments import file_sha256, write_json
from latentmol.models.slot_latent import AugmentedGraphDecoder, SlotLatent


def quantiles(values):
    values = torch.cat(values).float().cpu()
    return torch.quantile(values, torch.tensor([0.05, 0.5, 0.95])).tolist()


def diagnose(decoder, global_codes, local_codes, rng, steps):
    b = len(global_codes)
    base = global_codes.detach().requires_grad_()
    local = local_codes.detach().requires_grad_()
    original = decoder.base(base)
    alternative = decoder.slot.decode(local)
    out = decoder.combine(original, alternative, local)
    relaxed = out.probabilities()
    route = decoder.route_weight(original, alternative, local).detach()
    ij = torch.triu_indices(local.size(1), local.size(1), 1, device=local.device)
    soft = relaxed.bonds[:, ij[0], ij[1]]
    # One fixed random projection for both paths, with no protein scorer.
    witness = torch.randn(soft.shape[1:], generator=rng).to(soft)
    value = (soft * witness).sum() / witness.numel() ** 0.5
    g_base, g_local = torch.autograd.grad(value, (base, local))
    norms = {
        "route": route.cpu(),
        "global_gradient": g_base.norm(dim=1).cpu(),
        "slot_gradient": g_local.flatten(1).norm(dim=1).cpu(),
    }
    counts = {}
    with torch.no_grad():
        start = inspect_batch(out.harden(decoder.slot.spec), decoder.slot.spec)
        direction = torch.randn(local.shape, generator=rng).to(local)
        direction /= direction.flatten(1).square().mean(1).sqrt()[:, None, None]
        for step in steps:
            perturbed = local + step * direction
            guess = decoder.combine(original, decoder.slot.decode(perturbed), perturbed)
            hard = inspect_batch(guess.harden(decoder.slot.spec), decoder.slot.spec)
            ok = [x.smiles is not None for x in hard]
            counts[str(step)] = Counter(
                points=b,
                source_valid=sum(x.smiles is not None for x in start),
                valid=sum(ok),
                valid_distinct=sum(
                    a and s.smiles is not None and h.smiles != s.smiles
                    for a, s, h in zip(ok, start, hard, strict=True)
                ),
                validity_lost=sum(
                    not a and s.smiles is not None
                    for a, s in zip(ok, start, strict=True)
                ),
            )
    return norms, counts


def main(args):
    if args.device == "cuda":
        os.environ["CUDA_VISIBLE_DEVICES"] = resolve_visibility(os.environ)[
            "selected_cuda_visible_devices"
        ]
        if torch.cuda.device_count() != 1:
            raise RuntimeError("Require one allocated GPU")
    else:
        torch.set_num_threads(4)
    rng = torch.Generator().manual_seed(args.seed)
    model = load_control(args.assets / "checkpoint.pt", args.device)
    base = load_degree_decoder(model, args.assets, args.device)
    payload = torch.load(args.slot, weights_only=True, map_location="cpu")
    slot = SlotLatent(
        model.spec,
        payload["width"],
        payload["hidden"],
        relative=payload.get("relative", False),
    )
    slot.load_state_dict(payload["state"])
    slot.to(args.device).eval().requires_grad_(False)
    decoder = AugmentedGraphDecoder(
        base,
        slot,
        model.config.latent,
        midpoint=0,
        gate_width=1,
        cycle_threshold=args.threshold,
        cycle_width=args.width,
        off_support_residual=args.off_support_residual,
    ).eval()
    rows = take_cohort(args.val, args.per_bin, args.seed, "val")
    groups = {
        name: [r for r in rows if size_bin(r["atoms"]) == name]
        for name in ("20", "30", "40", "50")
    }
    groups["gaussian"] = [None] * (4 * args.per_bin)
    values = {}
    for name, group in groups.items():
        norms = {key: [] for key in ("route", "global_gradient", "slot_gradient")}
        perturbations = {str(s): Counter() for s in args.steps}
        for i in range(0, len(group), 8):
            block = group[i : i + 8]
            with torch.no_grad():
                if name == "gaussian":
                    z = torch.randn(
                        (len(block), model.config.latent), generator=rng
                    ).to(args.device)
                    local = torch.randn(
                        (len(block), slot.spec.max_nodes, slot.width), generator=rng
                    ).to(args.device)
                else:
                    graph = packed(block, model.spec, args.device)
                    z, _ = model.encoder(graph, from_canonical_cache=True)
                    local, _ = slot.encode(graph)
            sample, counts = diagnose(decoder, z, local, rng, args.steps)
            for k, v in sample.items():
                norms[k].append(v)
            for k, v in counts.items():
                perturbations[k].update(v)
        values[name] = {
            "quantiles": {k: quantiles(v) for k, v in norms.items()},
            "perturbations": perturbations,
        }
    write_json(
        args.output,
        {
            "slot_sha256": file_sha256(args.slot),
            "val_sha256": file_sha256(args.val),
            "seed": args.seed,
            "threshold": args.threshold,
            "width": args.width,
            "off_support_residual": args.off_support_residual,
            "quantiles": [0.05, 0.5, 0.95],
            "groups": values,
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("assets", "val", "slot", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    p.add_argument("--per-bin", type=int, default=32)
    p.add_argument("--seed", type=int, default=26122944)
    p.add_argument("--threshold", type=float, required=True)
    p.add_argument("--width", type=float, required=True)
    p.add_argument("--off-support-residual", type=float, default=0.0)
    p.add_argument("--steps", type=float, nargs="+", default=[0.02, 0.10, 0.25])
    main(p.parse_args())

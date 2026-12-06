"""Test whether a learned slot-wise latent can restore large graph identity."""

import argparse
import json
import os
from pathlib import Path

import torch
from experiments.vae.cuda_ownership import resolve_visibility
from experiments.vae.portable import load_control, load_degree_decoder
from experiments.vae.reconstruction_continuation import (
    generation_rows,
    hard_error_loss,
    motif_counts,
)
from experiments.vae.reconstruction_fit import take_cohort
from experiments.vae.reconstruction_panels import matched_panel
from experiments.vae.reconstruction_study import inspect_batch, packed, size_bin
from latentmol.experiments import file_sha256, write_json
from latentmol.models.slot_latent import (
    AugmentedGraphDecoder,
    SharedGraphDecoder,
    SlotLatent,
    SlotReconstructionVAE,
)
from latentmol.representation import HardGraphBatch
from latentmol.training.losses import LossConfig, reconstruction_losses
from torch.nn import functional as F


def graph_cache(rows, spec):
    blocks = [packed(rows[i : i + 128], spec, "cpu") for i in range(0, len(rows), 128)]
    return tuple(
        torch.cat([getattr(pack, name).to(torch.uint8) for pack in blocks])
        for name in ("atoms", "charges", "bonds")
    )


def sampled(cache, indices):
    return HardGraphBatch(
        *(a[indices].to(device="cuda", dtype=torch.long) for a in cache)
    )


def load_slot_checkpoint(path, spec, device):
    """Restore the learned row representation without loading optimizer state."""
    payload = torch.load(path, weights_only=True, map_location="cpu")
    slot = SlotLatent(
        spec,
        payload["width"],
        payload["hidden"],
        relative=payload.get("relative", False),
    )
    slot.load_state_dict(payload["state"])
    return slot.to(device).eval().requires_grad_(False)


def load_slot_reconstruction(
    assets,
    path,
    *,
    device="cpu",
    shared_latent=False,
    cycle_threshold=0.25,
    cycle_width=0.035,
    off_support_residual=0.50,
):
    """Load the research VAE, defaulting to the locked width-32 preset."""
    model = load_control(assets / "checkpoint.pt", device)
    base = load_degree_decoder(model, assets, device)
    slot = load_slot_checkpoint(path, model.spec, device)
    decoder_type = SharedGraphDecoder if shared_latent else AugmentedGraphDecoder
    decoder = decoder_type(
        base,
        slot,
        model.config.latent,
        midpoint=0,
        gate_width=1,
        cycle_threshold=cycle_threshold,
        cycle_width=cycle_width,
        off_support_residual=off_support_residual,
    )
    return SlotReconstructionVAE(model.encoder, decoder).eval().requires_grad_(False)


def losses(out, labels):
    rec = reconstruction_losses(out, labels, LossConfig(no_bond_weight=0.3))[
        "reconstruction"
    ]
    live = labels.atoms.ne(0)
    pairs = (live[:, :, None] & live[:, None, :]).triu(1)
    hard = hard_error_loss(
        out.symmetric_bond_logits.flatten(1, 2),
        labels.bonds.flatten(1),
        pairs.flatten(1),
    )
    return rec + 0.25 * hard


@torch.no_grad()
def monitor(model, rows):
    counters = {}
    for i in range(0, len(rows), 16):
        batch = rows[i : i + 16]
        graph = packed(batch, model.spec, "cuda")
        mu, _ = model.encode(graph)
        for r, v in zip(
            batch,
            inspect_batch(model.decode(mu).harden(model.spec), model.spec),
            strict=True,
        ):
            c = counters.setdefault(size_bin(r["atoms"]), [0, 0, 0])
            c[0] += 1
            c[1] += v.smiles is not None
            c[2] += v.smiles == r["smiles"]
    return counters


def fit(args, spec):
    train = take_cohort(
        args.cohorts / "train.json", args.train_per_bin, args.seed, "train"
    )
    sample_val = take_cohort(args.cohorts / "val.json", 128, args.seed + 8, "val")
    graph = graph_cache(train, spec)
    torch.manual_seed(args.seed)
    rng = torch.Generator().manual_seed(args.seed + 5)
    slot = SlotLatent(
        spec, width=args.width, hidden=args.hidden, relative=args.relative_rows
    ).cuda()
    opt = torch.optim.AdamW(slot.parameters(), lr=args.lr, weight_decay=1e-4)
    start = 0
    if args.continue_from is not None:
        state = torch.load(args.continue_from, weights_only=True, map_location="cpu")
        if args.relative_rows != state.get("relative", False):
            raise ValueError("Continuation must preserve the slot row coordinates")
        slot.load_state_dict(state["state"])
        start = state["step"]
        if "optimizer" in state:
            opt.load_state_dict(state["optimizer"])
            rng.set_state(state["sampling_rng"])
        else:
            rng.manual_seed(args.seed + 5 + start)
        for group in opt.param_groups:
            group["lr"] = args.lr
        if start >= args.steps:
            raise ValueError("Continuation must have a later end step")
    for step in range(start + 1, args.steps + 1):
        index = torch.randint(len(train), (args.batch,), generator=rng)
        target = sampled(graph, index)
        opt.zero_grad(set_to_none=True)
        mean, lv = slot.encode(target)
        eps = torch.randn(mean.shape, generator=rng).to(mean)
        out = slot.decode(mean + lv.mul(0.5).exp() * eps)
        kl = 0.5 * (mean.square() + lv.exp() - lv - 1).mean()
        rec = losses(out, target)
        loss = rec + 0.003 * kl
        if not loss.isfinite():
            raise FloatingPointError("Nonfinite slot bottleneck loss")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(slot.parameters(), 1, error_if_nonfinite=True)
        opt.step()
        if step == 1 or step % 250 == 0:
            print(step, float(rec.detach()), float(kl.detach()), flush=True)
        if step in args.save_at or step == args.steps:
            metrics = monitor(slot, sample_val)
            print("validation", step, json.dumps(metrics), flush=True)
            torch.save(
                {
                    "width": args.width,
                    "hidden": args.hidden,
                    "relative": args.relative_rows,
                    "step": step,
                    "state": {
                        k: v.detach().cpu() for k, v in slot.state_dict().items()
                    },
                    "monitor": metrics,
                    "optimizer": opt.state_dict(),
                    "sampling_rng": rng.get_state(),
                },
                args.output / f"slot-{step}.pt",
            )
    return slot.eval().requires_grad_(False)


@torch.no_grad()
def evaluate(args, model, base, slot, split):
    seed = args.draw_seed if args.draw_seed is not None else args.seed + 51
    rng = torch.Generator().manual_seed(seed)
    decoder = SharedGraphDecoder if args.shared_latent else AugmentedGraphDecoder
    mixed = decoder(
        base,
        slot,
        model.config.latent,
        midpoint=args.blend_midpoint,
        gate_width=args.blend_width,
        cycle_threshold=args.cycle_threshold,
        cycle_width=args.cycle_width,
        off_support_residual=args.off_support_residual,
    ).eval()
    global_points, local_points = None, None
    cycle_by_size = {}
    if split == "prior":
        rows = generation_rows(args.prior)
        global_points = torch.randn(args.prior, model.config.latent, generator=rng)
        shape = (args.prior, slot.spec.max_nodes, slot.width)
        if args.shared_latent:
            local_points = global_points[:, : mixed.slot_coordinates].reshape(shape)
        else:
            local_points = torch.randn(shape, generator=rng)
    else:
        source = "val" if split == "posterior" else split
        rows = take_cohort(
            args.cohorts / (source + ".json"), args.eval_limit, args.seed + 20, source
        )

    def predict(batch, index):
        if global_points is None:
            graph = packed(batch, model.spec, "cuda")
            mu, lv = model.encoder(graph, from_canonical_cache=True)
            local, local_lv = slot.encode(graph)
            if split == "posterior":
                mu = mu + lv.mul(0.5).exp() * torch.randn(mu.shape, generator=rng).to(
                    mu
                )
                local = local + local_lv.mul(0.5).exp() * torch.randn(
                    local.shape, generator=rng
                ).to(local)
        else:
            mu = global_points[index : index + len(batch)].cuda()
            local = local_points[index : index + len(batch)].cuda()
        original = base(mu)
        alternative = slot.decode(local)
        parent = original
        if args.shared_latent and global_points is None:
            shared_code = F.pad(
                local.flatten(1), (0, mixed.latent_dim - mixed.slot_coordinates)
            )
            parent = base(shared_code)
        if args.diagnose_cycles:
            size = (1 - original.atoms.softmax(-1)[..., 0]).sum(-1).cpu().tolist()
            for row, count, error in zip(
                batch,
                size,
                slot.cycle_error(local, alternative).cpu().tolist(),
                strict=True,
            ):
                k = row["atoms"] if global_points is None else round(count)
                cycle_by_size.setdefault(size_bin(k), []).append(error)
        return {
            "parent": original,
            "augmented": mixed.combine(parent, alternative, local),
            "slot_only": alternative,
        }

    path = args.output / (split + ".jsonl.gz")
    data = matched_panel(path, rows, model.spec, predict, batch_size=args.eval_batch)
    data["motifs_by_size"] = motif_counts(path)
    if cycle_by_size:
        quantiles = torch.tensor([0.0, 0.01, 0.1, 0.5, 0.9, 0.99, 1.0])
        data["cycle_error_quantiles"] = {
            key: torch.quantile(torch.tensor(values), quantiles).tolist()
            for key, values in cycle_by_size.items()
        }
    write_json(args.output / (split + ".json"), data)


def main(args):
    if "test" in args.sets and (
        args.resume is None or args.locked_sha256 != file_sha256(args.resume)
    ):
        raise ValueError("Exact test requires frozen weights and their recorded digest")
    os.environ["CUDA_VISIBLE_DEVICES"] = resolve_visibility(os.environ)[
        "selected_cuda_visible_devices"
    ]
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Require one allocated GPU")
    torch.set_float32_matmul_precision("highest")
    model = load_control(args.assets / "checkpoint.pt", "cuda")
    base = load_degree_decoder(model, args.assets, "cuda")
    args.output.mkdir(exist_ok=False)
    write_json(
        args.output / "inputs.json",
        {
            "job": os.environ["LSB_JOBID"],
            "gpu": torch.cuda.get_device_name(),
            "cohorts": {
                s: file_sha256(args.cohorts / (s + ".json"))
                for s in ("train", "val", "test")
            },
            "args": {k: str(v) for k, v in vars(args).items()},
        },
    )
    if args.resume is None:
        slot = fit(args, model.spec)
    else:
        slot = load_slot_checkpoint(args.resume, model.spec, "cuda")
    for split in args.sets:
        evaluate(args, model, base, slot, split)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("assets", "cohorts", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--steps", type=int, default=6000)
    p.add_argument("--save-at", type=int, nargs="*", default=[500, 1500, 3000])
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--width", type=int, default=32)
    p.add_argument("--hidden", type=int, default=256)
    p.add_argument("--relative-rows", action="store_true")
    p.add_argument("--train-per-bin", type=int, default=8192)
    p.add_argument("--eval-limit", type=int, default=2048)
    p.add_argument("--eval-batch", type=int, default=16)
    p.add_argument("--prior", type=int, default=8192)
    p.add_argument("--lr", type=float, default=0.001)
    p.add_argument("--seed", type=int, default=26122935)
    p.add_argument("--draw-seed", type=int)
    p.add_argument("--blend-midpoint", type=float, default=31.0)
    p.add_argument("--blend-width", type=float, default=0.65)
    p.add_argument("--cycle-threshold", type=float)
    p.add_argument("--cycle-width", type=float, default=0.025)
    p.add_argument("--off-support-residual", type=float, default=0.0)
    p.add_argument("--shared-latent", action="store_true")
    p.add_argument("--diagnose-cycles", action="store_true")
    p.add_argument(
        "--sets",
        nargs="+",
        choices=("val", "prior", "posterior", "test"),
        default=["val", "prior"],
    )
    restore = p.add_mutually_exclusive_group()
    restore.add_argument("--resume", type=Path, help="Evaluate a frozen checkpoint")
    restore.add_argument("--continue-from", type=Path, help="Continue fitting weights")
    p.add_argument("--locked-sha256")
    main(p.parse_args())

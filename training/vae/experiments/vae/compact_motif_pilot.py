"""Matched aromatic and amide generation pilots for the frozen compact VAE."""

import argparse
import copy
import json
import os
import shutil
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from experiments.vae.cuda_ownership import resolve_visibility
from experiments.vae.reconstruction_continuation import generation_rows, motif_counts
from experiments.vae.reconstruction_fit import take_cohort
from experiments.vae.reconstruction_panels import matched_panel
from experiments.vae.reconstruction_slot_latent import load_slot_reconstruction
from experiments.vae.reconstruction_study import packed
from experiments.vae.research_loops import target
from latentmol.experiments import file_sha256, write_json
from latentmol.representation import DecoderOutput
from rdkit import rdBase
from torch import nn
from torch.nn import functional as F

COMPACT_SHA = "4bf39d6231109380f59abe0640a9bcd9251194183b3eebff2475cf8a34e28bbd"


@dataclass(frozen=True)
class Arm:
    loop_offset: float = 4.0
    amide_offset: float = 4.4
    refit: bool = False


def bond_order_update(original, proposal, weight):
    """Change bonded-category ranks while preserving the original presence margin."""
    old = original.symmetric_bond_logits
    proposed = proposal.symmetric_bond_logits
    orders = torch.lerp(old[..., 1:], proposed[..., 1:], weight[:, None, None, None])
    shift = old[..., 1:].amax(-1, keepdim=True) - orders.amax(-1, keepdim=True)
    orders = orders + shift
    bonds = torch.cat((old[..., :1], orders), dim=-1)
    bonds = (bonds + bonds.transpose(1, 2)) * 0.5
    return DecoderOutput(original.atoms, original.charges, bonds)


class CompactMotifs(nn.Module):
    """Share the frozen decoder prefix across arms and learn just the loop scorer."""

    def __init__(self, compact):
        super().__init__()
        self.compact = compact
        tail = compact.decoder.base.tail
        before, after = tail.sequence.split("M")
        self.before = before
        self.after = after
        self.refitted = copy.deepcopy(tail.layers["m"].loop.layer)

    @property
    def preferences(self):
        return self.compact.decoder.base.tail.layers["m"]

    def prepare(self, z):
        d = self.compact.decoder
        base = d.base
        raw, states = base.base.decode_with_features(z.float())
        prefix = base.tail.layers["g"](raw)
        for key in self.before:
            prefix = base.tail.step(prefix, key)
        local_z = z[:, : d.slot_coordinates].reshape(
            len(z), d.slot.spec.max_nodes, d.slot.width
        )
        local = d.slot.decode(local_z)
        features, mass = self.preferences.loop.layer.features(prefix)
        amide_features = self.preferences.amide.layer.features(prefix)
        context = prefix, states.atom_hidden, features, mass, amide_features
        parent = self.generation(context, Arm())
        control = d.combine(parent, local, local_z)
        weight = (1 - d.route_weight(parent, local, local_z)).pow(3)
        return context, control, parent, weight

    def generation(self, context, arm):
        prefix, atom_hidden, features, mass, amide_features = context
        base = self.compact.decoder.base
        loop = self.refitted if arm.refit else self.preferences.loop.layer
        aromatic = loop.from_features(prefix, features, mass, arm.loop_offset)
        amide = self.preferences.amide.layer.from_features(
            prefix, *amide_features, arm.amide_offset
        )
        delta = amide.bonds - prefix.symmetric_bond_logits
        out = DecoderOutput(prefix.atoms, prefix.charges, aromatic.bonds + delta)
        for key in self.after:
            out = base.tail.step(out, key)
        return base.degree.decode(out, atom_hidden, base.calibration)

    def candidate(self, prepared, arm):
        context, control, parent, weight = prepared
        proposal = self.generation(context, arm)
        # Carry only the change relative to the original generation branch.
        bonds = control.bonds + (proposal.bonds - parent.bonds)
        return bond_order_update(
            control, DecoderOutput(control.atoms, control.charges, bonds), weight
        )

    def forward(self, z, arm=Arm()):
        with torch.autocast(device_type=z.device.type, enabled=False):
            plan = self.prepare(z)
            return plan[1] if arm == Arm() else self.candidate(plan, arm)


@torch.no_grad()
def training_bank(model, points, chunk):
    spec = model.compact.spec
    loop = model.preferences.loop.layer
    ar = loop.category
    i, j = loop.edges
    positive = []
    anchors = []
    counts = Counter()
    for z in points.split(chunk):
        prepared = model.prepare(z.to(i.device))
        prefix, _, data, mass, _ = prepared[0]
        frozen = prepared[1].harden(spec).to("cpu")
        bond = prefix.symmetric_bond_logits[:, i, j]
        size = mass / (mass + 0.001)
        gap = bond.amax(-1) - bond[..., ar]
        with rdBase.BlockLogs():
            masks = [
                target(a.numpy(), c.numpy(), b.numpy(), spec)
                for a, c, b in zip(
                    frozen.atoms, frozen.charges, frozen.bonds, strict=True
                )
            ]
        mask = torch.as_tensor(np.stack(masks), device=i.device)[:, i, j]
        # Only train sites whose original ring still exists before the loop update.
        compatible = (bond.argmax(-1) != 0) & (size > 0.55)
        complete = mask.any(-1) & (~mask | compatible).all(-1)
        counts["verified"] += int(mask.any(-1).sum())
        counts["compatible"] += int(complete.sum())
        for idx in complete.nonzero().flatten().tolist():
            ring = mask[idx]
            pad = (0, 6 - int(ring.sum()))
            positive.append(
                (
                    F.pad(data[idx, ring], (0, 0, *pad)).cpu(),
                    F.pad(size[idx, ring], pad).cpu(),
                    F.pad(gap[idx, ring], pad).cpu(),
                )
            )
        old = loop.net(data).squeeze(-1)
        # Anchor edges with real cyclic support, especially near the decision boundary.
        retain = (~mask) & (mass > 0.001)
        rank = (old - 4.0).abs().masked_fill(~retain, torch.inf)
        values, idx = rank.topk(12, dim=-1, largest=False)
        group = torch.arange(len(z), device=i.device)[:, None].expand_as(idx)
        ok = values.isfinite()
        anchors.append((data[group[ok], idx[ok]].cpu(), old[group[ok], idx[ok]].cpu()))
    if not positive or not any(len(x[0]) for x in anchors):
        raise RuntimeError(f"Insufficient verified training or anchor sites: {counts}")
    rings = tuple(torch.stack(col).to(i.device) for col in zip(*positive, strict=True))
    protect = tuple(torch.cat(col).to(i.device) for col in zip(*anchors, strict=True))
    return (
        rings,
        protect,
        dict(counts, anchored_edges=len(protect[0]), draws=len(points)),
    )


def fit(model, args, device):
    rng = torch.Generator().manual_seed(args.seed)
    model.refitted.requires_grad_(True)
    rings, anchors, stats = training_bank(
        model, torch.randn(args.train, 256, generator=rng), args.batch
    )
    write_json(args.output / "bank.json", stats)
    print("bank", stats, flush=True)
    opt = torch.optim.AdamW(model.refitted.parameters(), lr=args.lr)
    for step in range(1, args.steps + 1):
        ids = torch.randint(len(rings[0]), (24,), generator=rng).to(device)
        guard = torch.randint(len(anchors[0]), (192,), generator=rng).to(device)
        x, mass, gap = (v[ids] for v in rings)
        score = model.refitted.net(x).squeeze(-1)
        margin = gap * (2 * (score - 4).sigmoid() * mass - 1)
        real = mass > 0
        cost = F.softplus(0.08 - margin).masked_fill(~real, 0)
        ring_loss = 0.5 * (cost.sum(-1) / real.sum(-1) + cost.amax(-1)).mean()
        drift = F.smooth_l1_loss(
            model.refitted.net(anchors[0][guard]).flatten(), anchors[1][guard]
        )
        loss = ring_loss + args.anchor_weight * drift
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            model.refitted.parameters(), 1, error_if_nonfinite=True
        )
        opt.step()
        if step == 1 or step % 100 == 0 or step == args.steps:
            print(
                "fit",
                step,
                float(ring_loss.detach()),
                float(drift.detach()),
                flush=True,
            )
    model.refitted.requires_grad_(False)
    torch.save(model.refitted.state_dict(), args.output / "refitted-loop.pt")


def panel(args, model, arms, split, device):
    compact = model.compact
    prior = split.startswith("prior")
    if prior:
        count = args.screen if split == "prior-screen" else args.confirm
        seed = args.seed + (101 if split == "prior-screen" else 701)
        points = torch.randn(count, 256, generator=torch.Generator().manual_seed(seed))
        rows = generation_rows(count)
    else:
        limit = args.val_limit if split == "val" else args.test_limit
        rows = take_cohort(args.cohorts / f"{split}.json", limit, args.seed + 11, split)

    def predict(batch, index):
        if prior:
            z = points[index : index + len(batch)].to(device)
        else:
            z = compact.encode_canonical(packed(batch, compact.spec, device))[0]
        plan = model.prepare(z)
        result = {"control": plan[1]}
        result.update({name: model.candidate(plan, arm) for name, arm in arms.items()})
        return result

    path = args.output / f"{split}.jsonl.gz"
    result = matched_panel(path, rows, compact.spec, predict, batch_size=args.batch)
    result["motifs_by_size"] = motif_counts(path)
    write_json(args.output / f"{split}.json", result)
    print(
        split,
        {
            k: [v[s] for s in ("points", "valid", "aromatic", "amide", "exact")]
            for k, v in result["results"].items()
        },
        flush=True,
    )
    return result


def choose(arms, prior, real, design, floor=0.99):
    previous = prior["results"]["control"]
    reference = real["results"]["control"]
    candidates = []
    for name in arms:
        g, r = prior["results"][name], real["results"][name]
        largest = real["target_size"].get("50", {})
        if (
            g["valid"] / g["points"] <= floor
            or g["aromatic"] <= previous["aromatic"]
            or g["amide"] < 0.98 * previous["amide"]
            or (design == "joint" and g["amide"] <= previous["amide"])
            or r["exact"] < reference["exact"]
            or (largest and largest[name]["exact"] < largest["control"]["exact"])
        ):
            continue
        benefit = g["aromatic"] + (0.25 * g["amide"] if design == "joint" else 0)
        candidates.append((benefit, g["valid"], name))
    return max(candidates)[2] if candidates else None


def confirm_selected(args, model, name, arm, result, device):
    selected = {name: arm}
    test = panel(args, model, selected, "test", device)
    generation = panel(args, model, selected, "prior-confirm", device)
    result["passed"] = choose(selected, generation, test, args.design) == name
    result["validity_ci_above_floor"] = (
        generation["results"][name]["valid_ci95"][0] > 0.99
    )
    write_json(args.output / "decision.json", result)


def main(args):
    torch.set_num_threads(4)
    if args.device == "cuda":
        os.environ["CUDA_VISIBLE_DEVICES"] = resolve_visibility(os.environ)[
            "selected_cuda_visible_devices"
        ]
        if torch.cuda.device_count() != 1:
            raise RuntimeError("Require one allocated GPU")
    if file_sha256(args.slot) != COMPACT_SHA:
        raise ValueError("Wrong compact checkpoint")
    device = torch.device(args.device)
    model = CompactMotifs(
        load_slot_reconstruction(
            args.assets,
            args.slot,
            device=device,
            shared_latent=True,
            cycle_threshold=0.17,
            cycle_width=0.02,
        )
    ).eval()
    args.output.mkdir(exist_ok=False)
    write_json(
        args.output / "inputs.json",
        {
            "args": {k: str(v) for k, v in vars(args).items()},
            "compact_sha256": COMPACT_SHA,
            "cohorts": {
                s: file_sha256(args.cohorts / f"{s}.json") for s in ("val", "test")
            },
            "job": os.environ.get("LSB_JOBID"),
            "gpu": torch.cuda.get_device_name() if device.type == "cuda" else None,
        },
    )
    rng = torch.Generator().manual_seed(args.seed + 1)
    z = torch.randn(4, 256, generator=rng).to(device).requires_grad_(True)
    with torch.no_grad():
        a = model.compact.decode(z)
        b = model(z)
        torch.testing.assert_close(a.bonds, b.bonds, atol=0, rtol=0)
    (w,) = torch.autograd.grad(
        model(z, Arm(3.75)).probabilities().bonds[..., -1].sum(), z
    )
    if not w.isfinite().all() or w.norm() == 0:
        raise RuntimeError("Aromatic probability gradient check failed")
    (args.output / "preflight.ok").touch()
    if args.smoke:
        return
    if args.use_selection is not None:
        result = json.loads(args.use_selection.read_text())
        if not result["candidate"] or args.confirm <= 0:
            raise ValueError(
                "An accepted screen and positive confirmation count are required"
            )
        arm = Arm(**result["arm"])
        if arm.refit:
            weights = args.use_selection.with_name("refitted-loop.pt")
            if file_sha256(weights) != result["refit_sha256"]:
                raise ValueError(
                    "Selected weights differ from the screening checkpoint"
                )
            model.refitted.load_state_dict(
                torch.load(weights, weights_only=True, map_location="cpu")
            )
        write_json(args.output / "selection.json", result)
        confirm_selected(args, model, result["candidate"], arm, result, device)
        return
    arms = {f"loop-{x:g}": Arm(x) for x in args.offsets}
    if args.design == "joint":
        arms = {
            "amide": Arm(4.0, args.amide_offset),
            **{f"joint-{x:g}": Arm(x, args.amide_offset) for x in args.offsets},
        }
    if args.steps:
        if args.refit_checkpoint is not None:
            raise ValueError("Set --steps 0 when evaluating saved refit weights")
        fit(model, args, device)
    elif args.refit_checkpoint is not None:
        if file_sha256(args.refit_checkpoint) != args.refit_sha256:
            raise ValueError("Saved refit digest mismatch")
        model.refitted.load_state_dict(
            torch.load(args.refit_checkpoint, weights_only=True, map_location="cpu")
        )
        shutil.copyfile(args.refit_checkpoint, args.output / "refitted-loop.pt")
    if args.steps or args.refit_checkpoint is not None:
        offset = args.amide_offset if args.design == "joint" else 4.4
        arms.update({f"refit-{x:g}": Arm(x, offset, True) for x in args.refit_offsets})
    write_json(args.output / "arms.json", {k: vars(v) for k, v in arms.items()})
    prior = panel(args, model, arms, "prior-screen", device)
    real = panel(args, model, arms, "val", device)
    name = choose(arms, prior, real, args.design, args.screen_floor)
    result = {
        "candidate": name,
        "arm": vars(arms[name]) if name else None,
        "refit_sha256": file_sha256(args.output / "refitted-loop.pt")
        if args.steps or args.refit_checkpoint is not None
        else None,
    }
    write_json(args.output / "selection.json", result)
    if name and args.confirm:
        confirm_selected(args, model, name, arms[name], result, device)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("assets", "slot", "cohorts", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    p.add_argument("--design", choices=("aromatic", "joint"), default="aromatic")
    p.add_argument("--offsets", nargs="+", type=float, default=[3.85, 3.65, 3.45])
    p.add_argument("--refit-offsets", nargs="+", type=float, default=[4.0, 4.4])
    p.add_argument("--refit-checkpoint", type=Path)
    p.add_argument("--refit-sha256")
    p.add_argument("--use-selection", type=Path)
    p.add_argument("--amide-offset", type=float, default=4.2)
    p.add_argument("--seed", type=int, default=26123701)
    p.add_argument("--train", type=int, default=4096)
    p.add_argument("--steps", type=int, default=400)
    p.add_argument("--lr", type=float, default=0.0002)
    p.add_argument("--anchor-weight", type=float, default=3.0)
    p.add_argument("--batch", type=int, default=40)
    p.add_argument("--screen", type=int, default=8192)
    p.add_argument("--screen-floor", type=float, default=0.99)
    p.add_argument("--val-limit", type=int, default=512)
    p.add_argument("--test-limit", type=int, default=2048)
    p.add_argument("--confirm", type=int, default=50000)
    p.add_argument("--smoke", action="store_true")
    main(p.parse_args())

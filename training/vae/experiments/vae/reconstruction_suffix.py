"""Fit the trained decoder suffix on frozen latent features and replay."""

import argparse
import copy
import json
import os
from pathlib import Path

import torch
from experiments.vae.cuda_ownership import resolve_visibility
from experiments.vae.portable import load_control, load_degree_decoder
from experiments.vae.reconstruction_continuation import (
    conditional_points,
    generation_rows,
    hard_error_loss,
    motif_counts,
)
from experiments.vae.reconstruction_fit import take_cohort
from experiments.vae.reconstruction_panels import matched_panel
from experiments.vae.reconstruction_study import packed
from latentmol.experiments import file_sha256, write_json
from latentmol.representation import DecoderOutput, HardGraphBatch
from latentmol.training.losses import LossConfig, reconstruction_losses
from latentmol.training.matching import align_targets

LOGITS = ("atoms", "charges", "bonds")
ARMS = ("ce", "focused")


def prefix(base, z):
    h, pair, context = base._initial_states(z)
    h, pair = base._coordinated_prefix(z, h, pair)
    return h, pair, context if context is not None else h.new_empty((len(z), 0))


def suffix(decoder, state, *, features=False):
    h, pair, context = state
    for layer in decoder.coordination.final_typed:
        h, pair = decoder._typed_update(layer, h, pair)
    atoms, charges, node_context = decoder._node_predictions(h)
    return decoder._readout(
        h,
        pair,
        context if context.size(-1) else None,
        atoms,
        charges,
        node_context,
        features,
    )


def tensors(logits):
    return tuple(getattr(logits, key) for key in LOGITS)


@torch.no_grad()
def reference(frozen, z):
    state = prefix(frozen.base, z)
    raw, features = suffix(frozen.base, state, features=True)
    parent = frozen.degree.decode(
        frozen.tail(raw), features.atom_hidden, frozen.calibration
    )
    return state, raw, parent, frozen.calibration.weight(parent)


def corrected(decoder, state, raw, parent, gate):
    candidate = suffix(decoder, state)
    values = []
    for new, old, baseline in zip(
        tensors(candidate), tensors(raw), tensors(parent), strict=True
    ):
        scale = gate.view((-1,) + (1,) * (new.ndim - 1))
        # Bound how far a finetune can move a frozen calibrated logit.
        values.append(baseline + scale * 5 * ((new - old) / 5).tanh())
    return DecoderOutput(*values)


def trainable(decoder):
    return {
        key: value
        for key, value in decoder.named_parameters()
        if key.startswith(
            ("coordination.final_typed.", "atom_head.", "charge_head.", "bond_head.")
        )
    }


def new_arm(base):
    model = copy.deepcopy(base).eval().requires_grad_(False)
    for param in trainable(model).values():
        param.requires_grad_(True)
    return model


def checkpoint(arms, path):
    torch.save(
        {
            name: {k: v.detach().cpu() for k, v in trainable(head).items()}
            for name, head in arms.items()
        },
        path,
    )


def resume(base, path):
    saved = torch.load(path, weights_only=True, map_location="cpu")
    arms = {}
    for name in ARMS:
        head = new_arm(base).requires_grad_(False)
        params = trainable(head)
        if params.keys() != saved[name].keys():
            raise ValueError(f"{name} suffix keys differ from the frozen checkpoint")
        with torch.no_grad():
            for key, value in params.items():
                value.copy_(saved[name][key])
        arms[name] = head
    return arms


@torch.no_grad()
def cache(model, frozen, rows, seed, *, guard=False):
    columns = []
    rng = torch.Generator().manual_seed(seed)
    for offset in range(0, len(rows), 16):
        block = rows[offset : offset + 16]
        graph = packed(block, model.spec, "cuda")
        mu, lv = model.encoder(graph, from_canonical_cache=True)
        if guard:
            eps = torch.randn(mu.shape, generator=rng).to(mu)
            sample = mu + 0.6 * lv.mul(0.5).exp() * eps
            mu = torch.cat((sample, torch.randn(sample.shape, generator=rng).to(mu)))
        state, raw, parent, gate = reference(frozen, mu)
        item = (*state, *tensors(raw), *tensors(parent), gate)
        if not guard:
            aligned, _ = align_targets(parent, graph, LossConfig(), preserve_exact=True)
            item += (aligned.atoms, aligned.charges, aligned.bonds)
        columns.append(tuple(value.cpu() for value in item))
        if offset % 2048 == 0:
            print(
                "guard cache" if guard else "train cache",
                offset + len(block),
                len(rows),
                flush=True,
            )
    return tuple(torch.cat(col) for col in zip(*columns, strict=True))


def sampled(cache, indices):
    h, pair, ctx, a, c, b, pa, pc, pb, gate, *labels = (
        x[indices].cuda() for x in cache
    )
    state = ((h, pair, ctx), DecoderOutput(a, c, b), DecoderOutput(pa, pc, pb), gate)
    return state, (HardGraphBatch(*labels) if labels else None)


def replay_cost(prediction, parent):
    terms = []
    for x, y in zip(tensors(prediction), tensors(parent), strict=True):
        change = x.log_softmax(-1) - y.log_softmax(-1)
        terms.append((y.softmax(-1) * change.square()).sum(-1).mean())
    return sum(terms)


def focusing_loss(output, labels):
    live = labels.atoms.ne(0)
    mask = (live[:, :, None] & live[:, None, :]).triu(1)
    return hard_error_loss(
        output.symmetric_bond_logits.flatten(1, 2),
        labels.bonds.flatten(1),
        mask.flatten(1),
    )


def fit(args, model, frozen, rows, guard_rows):
    data = cache(model, frozen, rows, args.seed)
    replay = cache(model, frozen, guard_rows, args.seed + 11, guard=True)
    arms = {k: new_arm(frozen.base) for k in ARMS}
    opts = {
        k: torch.optim.AdamW(trainable(v).values(), lr=args.lr, weight_decay=1e-4)
        for k, v in arms.items()
    }
    rng = torch.Generator().manual_seed(args.seed + 17)
    criterion = LossConfig()
    for step in range(1, args.steps + 1):
        ids = torch.randint(len(data[0]), (args.batch,), generator=rng)
        protect = torch.randint(len(replay[0]), (args.replay_batch,), generator=rng)
        state, labels = sampled(data, ids)
        guard, _ = sampled(replay, protect)
        stats = {}
        for name, head in arms.items():
            opts[name].zero_grad(set_to_none=True)
            pred = corrected(head, *state)
            regular = reconstruction_losses(pred, labels, criterion)["reconstruction"]
            replay_loss = replay_cost(corrected(head, *guard), guard[2])
            focus = focusing_loss(pred, labels)
            loss = (
                regular + 0.4 * replay_loss + (0.25 if name == "focused" else 0) * focus
            )
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Nonfinite {name} loss")
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(
                trainable(head).values(),
                1,
                error_if_nonfinite=True,
            )
            opts[name].step()
            stats[name] = tuple(
                float(v.detach()) for v in (regular, replay_loss, focus, norm)
            )
        if step == 1 or step % 100 == 0 or step == args.steps:
            print(step, json.dumps(stats), flush=True)
        if step in args.save_at or step == args.steps:
            checkpoint(arms, args.output / f"suffix-{step}.pt")
    return {k: v.requires_grad_(False) for k, v in arms.items()}


@torch.no_grad()
def evaluate(args, model, frozen, arms, split):
    rng = torch.Generator().manual_seed(args.seed + 41)
    points = None
    if split == "prior":
        points = torch.randn(args.prior, model.config.latent, generator=rng)
        rows = generation_rows(len(points))
    elif split == "posterior":
        anchors = take_cohort(
            args.cohorts / "val.json", args.eval_limit, args.seed + 25, "val"
        )
        anchors = [r for r in anchors if r["atoms"] > 30]
        points = conditional_points(model, anchors, rng)
        rows = generation_rows(len(points))
        write_json(args.output / "posterior_anchors.json", anchors)
    else:
        rows = take_cohort(
            args.cohorts / (split + ".json"), args.eval_limit, args.seed + 19, split
        )

    def predict(batch, index):
        z = (
            model.encoder(packed(batch, model.spec, "cuda"), from_canonical_cache=True)[
                0
            ]
            if points is None
            else points[index : index + len(batch)].cuda()
        )
        state = reference(frozen, z)
        return {"parent": state[2]} | {k: corrected(v, *state) for k, v in arms.items()}

    path = args.output / (split + ".jsonl.gz")
    data = matched_panel(path, rows, model.spec, predict)
    data["motifs_by_size"] = motif_counts(path)
    write_json(args.output / (split + ".json"), data)


def main(args):
    os.environ["CUDA_VISIBLE_DEVICES"] = resolve_visibility(os.environ)[
        "selected_cuda_visible_devices"
    ]
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Require one allocated GPU")
    torch.set_float32_matmul_precision("highest")
    model = load_control(args.assets / "checkpoint.pt", "cuda")
    frozen = load_degree_decoder(model, args.assets, "cuda")
    if int(model.decoder.coordination.transition_updates) < 128:
        raise ValueError("This suffix requires the trained coordinated routing")
    args.output.mkdir(exist_ok=False)
    identity = {
        s: file_sha256(args.cohorts / (s + ".json")) for s in ("train", "val", "test")
    }
    if "test" in args.sets and (
        args.resume is None or args.locked_sha256 != file_sha256(args.resume)
    ):
        raise ValueError("Exact test requires frozen weights and their recorded digest")
    write_json(
        args.output / "inputs.json",
        {
            "job": os.environ["LSB_JOBID"],
            "gpu": torch.cuda.get_device_name(),
            "cohorts": identity,
            "args": {k: str(v) for k, v in vars(args).items()},
            "trainable": sum(v.numel() for v in trainable(model.decoder).values()),
        },
    )
    if args.resume is not None:
        arms = resume(frozen.base, args.resume)
    else:
        train = take_cohort(
            args.cohorts / "train.json", args.train_per_bin, args.seed, "train"
        )
        large = [r for r in train if r["atoms"] > 30]
        guard = take_cohort(
            args.cohorts / "train.json", args.guard_per_bin, args.seed + 1, "train"
        )
        arms = fit(args, model, frozen, large, guard)
    for split in args.sets:
        evaluate(args, model, frozen, arms, split)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("assets", "cohorts", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--resume", type=Path)
    p.add_argument("--locked-sha256")
    p.add_argument("--steps", type=int, default=1600)
    p.add_argument("--save-at", type=int, nargs="*", default=[400, 900])
    p.add_argument("--batch", type=int, default=12)
    p.add_argument("--replay-batch", type=int, default=6)
    p.add_argument("--train-per-bin", type=int, default=4096)
    p.add_argument("--guard-per-bin", type=int, default=128)
    p.add_argument("--eval-limit", type=int, default=1024)
    p.add_argument("--prior", type=int, default=8192)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--seed", type=int, default=26122790)
    p.add_argument(
        "--sets",
        nargs="+",
        choices=("val", "prior", "posterior", "test"),
        default=["val", "prior"],
    )
    main(p.parse_args())

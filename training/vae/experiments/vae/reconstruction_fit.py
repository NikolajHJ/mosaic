"""Matched tests of hard-example supervision with a frozen VAE.

Encoder variants teach a zero-initialized posterior-mean residual from pooled
features. Bond variants train an additional zero-initialized path residual
while protecting original prior labels. Report saved per-draw identities.
"""

import argparse
import copy
import json
import os
import random
import time
from pathlib import Path

import torch
from experiments.vae.cuda_ownership import resolve_visibility
from experiments.vae.portable import load_control
from experiments.vae.reconstruction_panels import matched_panel
from experiments.vae.reconstruction_study import (
    inspect_batch,
    packed,
    size_bin,
)
from latentmol.experiments import file_sha256, write_json
from latentmol.models.confirmed_tail import load_refinement
from latentmol.models.path_bond_head import PathBondHead
from latentmol.models.reconstruction_adapter import MeanCorrection
from latentmol.representation import DecoderOutput, HardGraphBatch
from latentmol.training.losses import LossConfig, reconstruction_losses
from latentmol.training.matching import align_targets
from rdkit import rdBase


def hard_labels(target, indices, device):
    return HardGraphBatch(
        *(
            x[indices].long().to(device)
            for x in (target.atoms, target.charges, target.bonds)
        )
    )


def logit_slice(raw, indices, device):
    return DecoderOutput(
        *(x[indices].float().to(device) for x in (raw.atoms, raw.charges, raw.bonds))
    )


def strict_margin(x, label):
    y = x.gather(-1, label[..., None]).squeeze(-1)
    alt = x.masked_fill(
        torch.nn.functional.one_hot(label, x.shape[-1]).bool(), -torch.inf
    )
    return torch.nn.functional.softplus(alt.amax(-1) + 0.25 - y)


def critical_labels(logits, target):
    """Balance false connections, missed edges, and wrong existing bond categories."""
    live = target.atoms.ne(0)
    pairs = (live[:, :, None] & live[:, None, :]).triu(1)
    bonds = logits.symmetric_bond_logits
    chosen = bonds.argmax(-1)
    order_margin = strict_margin(bonds, target.bonds)
    strongest = bonds[..., 1:].amax(-1)
    absence = bonds[..., 0]
    existing = target.bonds.ne(0)

    def difficult(loss, mask):
        per_graph = (loss * mask).flatten(1)
        return per_graph.topk(min(per_graph.size(-1), 8), dim=-1).values.mean()

    extra = difficult(
        torch.nn.functional.softplus(strongest - absence + 0.25),
        pairs & ~existing & chosen.ne(0),
    )
    missing = difficult(
        torch.nn.functional.softplus(absence - strongest + 0.25),
        pairs & existing & chosen.eq(0),
    )
    typed = difficult(
        order_margin, pairs & existing & chosen.ne(0) & chosen.ne(target.bonds)
    )
    atom = difficult(
        strict_margin(logits.atoms, target.atoms),
        logits.atoms.argmax(-1).ne(target.atoms),
    )
    charge = difficult(
        strict_margin(logits.charges, target.charges),
        live & logits.charges.argmax(-1).ne(target.charges),
    )
    return extra + missing + typed + atom + charge


def take_cohort(path, per_bin, seed, expected=None, *, exclude=()):
    info = json.loads(path.read_text())
    if expected is not None and info["source"] != expected:
        raise ValueError(f"Expected {expected} cohort in {path}")
    buckets = {}
    excluded = set(exclude)
    for row in info["rows"]:
        if row["index"] in excluded:
            continue
        buckets.setdefault(size_bin(row["atoms"]), []).append(row)
    rng = random.Random(seed)
    return [x for a in buckets.values() for x in rng.sample(a, min(len(a), per_bin))]


@torch.no_grad()
def features(model, target):
    h = []
    # The graph encoder still uses its canonical input path.
    with model.encoder.mu.register_forward_pre_hook(
        lambda module, args: h.append(args[0])
    ):
        mu, lv = model.encoder(target, from_canonical_cache=True)
    if len(h) != 1:
        raise RuntimeError("Could not capture pooled features")
    return h[0], mu, lv


@torch.no_grad()
def train_cache(rows, model, tail, args):
    columns = []
    labels = []
    logits = []
    mistakes = []
    for i in range(0, len(rows), 16):
        batch = rows[i : i + 16]
        g = packed(batch, model.spec, "cuda")
        h, mu, lv = features(model, g)
        ref = tail(model.decode(mu))
        if args.target_order == "matched":
            g, _ = align_targets(ref, g, LossConfig(), preserve_exact=True)
        labels.append([x.cpu().byte() for x in (g.atoms, g.charges, g.bonds)])
        columns.append([x.cpu() for x in (h, mu, lv)])
        if args.kind == "bond":
            logits.append([x.cpu() for x in (ref.atoms, ref.charges, ref.bonds)])
        mistakes.extend(
            x.smiles != y["smiles"]
            for x, y in zip(
                inspect_batch(ref.harden(model.spec), model.spec), batch, strict=True
            )
        )
        if i % 2048 == 0:
            print("cache", i + len(batch), len(rows), flush=True)
    collapse = lambda batches: [torch.cat(a) for a in zip(*batches, strict=True)]
    return (
        collapse(columns),
        HardGraphBatch(*collapse(labels)),
        (DecoderOutput(*collapse(logits)) if logits else None),
        torch.tensor(mistakes, dtype=torch.bool),
    )


def build(model, kind, pooled, *, radius=4.0):
    if kind == "mean":
        return MeanCorrection(pooled, model.config.latent, radius=radius).cuda()
    return PathBondHead(model.spec).cuda()


def forward(net, kind, model, tail, pooled, mu, raw=None):
    if net is not None and kind == "mean":
        mu = net(pooled, mu)
    if raw is None:
        raw = tail(model.decode(mu))
    if net is not None and kind == "bond":
        return net(raw)
    return raw


def fit(rows, model, tail, args):
    cols, labels, raw, wrong = train_cache(rows, model, tail, args)
    h, mu, _ = [x.cuda() for x in cols]
    torch.manual_seed(args.seed)
    base = build(model, args.kind, h.shape[-1])
    nets = {k: copy.deepcopy(base) for k in args.arms}
    optimizers = {
        k: torch.optim.AdamW(v.parameters(), lr=args.lr, weight_decay=1e-4)
        for k, v in nets.items()
    }
    rng = torch.Generator().manual_seed(args.seed + 11)
    all_rows = torch.arange(len(rows))
    fail = wrong.nonzero().flatten()
    if not len(fail):
        raise ValueError("No failures in training cache")
    lc = LossConfig()
    print("training", len(rows), "misses", len(fail), flush=True)
    for step in range(1, args.steps + 1):
        hard = fail[torch.randint(len(fail), (args.batch // 2,), generator=rng)]
        uniform = all_rows[
            torch.randint(len(rows), (args.batch - len(hard),), generator=rng)
        ]
        ids = torch.cat((hard, uniform))
        target = hard_labels(labels, ids, "cuda")
        ref = logit_slice(raw, ids, "cuda") if raw is not None else None
        guard = None
        if args.kind == "bond":
            with torch.no_grad():
                z = torch.randn(8, model.config.latent, generator=rng).cuda()
                guard = tail(model.decode(z))
            # The reference categorical labels are detached, and are preserved
            # during the pilot regardless of whether a graph passes chemistry.
            random_target = guard.harden(model.spec)
        logs = {}
        for name, net in nets.items():
            optimizer = optimizers[name]
            optimizer.zero_grad(set_to_none=True)
            out = forward(net, args.kind, model, tail, h[ids], mu[ids], ref)
            loss = reconstruction_losses(out, target, lc)["reconstruction"]
            if name == "critical":
                loss = loss + 0.3 * critical_labels(out, target)
            if args.kind == "mean":
                loss = (
                    loss
                    + 0.02 * (net(h[ids], mu[ids]) - mu[ids]).square().sum(-1).mean()
                )
            elif guard is not None:
                protected = net(guard)
                # Penalize only movements that could change the winner.
                gb = guard.symmetric_bond_logits
                pb = protected.symmetric_bond_logits
                label = gb.argmax(-1)
                error = strict_margin(pb, label)
                prior_mask = (
                    random_target.atoms.ne(0)[:, None, :]
                    & random_target.atoms.ne(0)[:, :, None]
                ).triu(1)
                move = (pb - gb).square().mean()
                loss = (
                    loss
                    + 0.1 * (error * prior_mask).sum() / prior_mask.sum().clamp_min(1)
                    + 0.25 * move
                )
            if not torch.isfinite(loss):
                raise FloatingPointError(name)
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(
                net.parameters(), 1, error_if_nonfinite=True
            )
            if step == 1 and norm <= 0:
                raise RuntimeError("No gradient at identity initialization")
            optimizer.step()
            logs[name] = float(loss)
        if step == 1 or step % 100 == 0 or step == args.steps:
            print(step, logs, flush=True)
    torch.save(
        {
            "kind": args.kind,
            "features": h.shape[-1],
            "states": {k: v.state_dict() for k, v in nets.items()},
        },
        args.output / "adapters.pt",
    )
    write_json(
        args.output / "training.json",
        {
            "draws": len(rows),
            "misses": len(fail),
            "args": vars(args)
            | {k: str(v) for k, v in vars(args).items() if isinstance(v, Path)},
        },
    )
    return nets


@torch.no_grad()
def eval_panel(args, model, tail, nets, part):
    is_prior = part == "prior"
    data = args.cohorts / (part + ".json")
    if is_prior:
        z = torch.randn(
            args.prior,
            model.config.latent,
            generator=torch.Generator().manual_seed(args.seed + 990),
        )
        rows = [{"index": i, "smiles": None, "atoms": None} for i in range(len(z))]
    else:
        rows = take_cohort(data, args.eval_limit, args.seed + 1000, part)

    def predict(batch, i):
        if is_prior:
            h = None
            mu = z[i : i + len(batch)].cuda()
        else:
            h, mu, _ = features(model, packed(batch, model.spec, "cuda"))
        before = tail(model.decode(mu))
        results = {"parent": before}
        for k, net in nets.items():
            results[k] = (
                before
                if is_prior and args.kind == "mean"
                else forward(
                    net,
                    args.kind,
                    model,
                    tail,
                    h,
                    mu,
                    before if args.kind == "bond" else None,
                )
            )
        return results

    summary = matched_panel(
        args.output / (part + ".jsonl.gz"), rows, model.spec, predict
    )
    write_json(args.output / (part + ".json"), {"seed": args.seed, **summary})


def main(args):
    if not os.environ.get("LSB_JOBID"):
        raise RuntimeError(
            "Use an allocated DTU GPU for training and larger validation"
        )
    os.environ["CUDA_VISIBLE_DEVICES"] = resolve_visibility(os.environ)[
        "selected_cuda_visible_devices"
    ]
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Expected one GPU in the LSF allocation")
    torch.set_float32_matmul_precision("highest")
    args.output.mkdir(exist_ok=False)
    start = time.monotonic()
    model = load_control(args.assets / "checkpoint.pt", "cuda")
    tail = load_refinement(model.spec, args.head, args.assets, "cuda")
    paths = [args.cohorts / (x + ".json") for x in ("train", "val", "test")]
    write_json(
        args.output / "inputs.json",
        {
            "job": os.environ["LSB_JOBID"],
            "gpu": torch.cuda.get_device_name(),
            "torch": torch.__version__,
            "rdkit": rdBase.rdkitVersion,
            "cohorts": {p.stem: file_sha256(p) for p in paths},
            "args": {k: str(v) for k, v in vars(args).items()},
            "loaded_adapter": file_sha256(args.resume) if args.resume else None,
        },
    )
    if args.resume:
        payload = torch.load(args.resume, map_location="cpu", weights_only=True)
        if payload["kind"] != args.kind:
            raise ValueError("Wrong saved adapter type")
        nets = {
            k: build(
                model, args.kind, payload["features"], radius=payload.get("radius", 4.0)
            )
            for k in args.arms
        }
        for k, net in nets.items():
            net.load_state_dict(payload["states"][k], strict=True)
    else:
        if not set(args.arms) <= {"ce", "critical"}:
            raise ValueError("This trainer fits only ce and critical")
        if "test" in args.sets:
            raise ValueError("Preserve independent test for a frozen candidate")
        rows = take_cohort(paths[0], args.train_limit, args.seed, "train")
        nets = fit(rows, model, tail, args)
    for net in nets.values():
        net.eval().requires_grad_(False)
    for part in args.sets:
        if part == "prior" and args.kind == "mean":
            print("Posterior mean adapters are bypassed on prior draws", flush=True)
            continue
        eval_panel(args, model, tail, nets, part)
    write_json(args.output / "done.json", {"seconds": time.monotonic() - start})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--assets", type=Path, required=True)
    p.add_argument("--cohorts", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--kind", choices=("mean", "bond"), required=True)
    p.add_argument("--seed", type=int, default=26120744)
    p.add_argument("--head", choices=("competition", "motifs"), default="motifs")
    p.add_argument(
        "--arms",
        choices=("ce", "critical", "direct", "distilled"),
        nargs="+",
        default=["ce", "critical"],
    )
    p.add_argument("--steps", type=int, default=1200)
    p.add_argument("--lr", type=float, default=0.0005)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--train-limit", type=int, default=2048)
    p.add_argument("--eval-limit", type=int, default=1024)
    p.add_argument("--prior", type=int, default=8192)
    p.add_argument("--target-order", choices=("ordered", "matched"), default="matched")
    p.add_argument(
        "--sets", nargs="+", choices=("val", "test", "prior"), default=["val", "prior"]
    )
    p.add_argument("--resume", type=Path)
    main(p.parse_args())

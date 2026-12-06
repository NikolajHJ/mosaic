"""Train only bond presence using frozen hidden pair states and matched supervision."""

import argparse
import os
from pathlib import Path

import torch
from experiments.vae.cuda_ownership import resolve_visibility
from experiments.vae.portable import load_control
from experiments.vae.reconstruction_fit import features, take_cohort
from experiments.vae.reconstruction_panels import matched_panel
from experiments.vae.reconstruction_study import inspect_batch, packed
from latentmol.experiments import file_sha256, write_json
from latentmol.models.confirmed_tail import load_refinement
from latentmol.models.degree_presence import DegreePresence
from latentmol.models.presence_head import PresenceHead
from latentmol.models.size_calibration import SizeCalibratedPresence
from latentmol.training.losses import LossConfig
from latentmol.training.matching import align_targets
from torch.nn import functional as F


def presence_margin(decoded, i, j):
    b = decoded.symmetric_bond_logits[:, i, j]
    return b[..., 1:].amax(-1) - b[..., 0]


@torch.no_grad()
def collect(model, tail, layer, rows, args, i, j, calibration, degree):
    cache = []
    rng = torch.Generator().manual_seed(args.seed + 31)
    prior = torch.randn(args.guard, model.config.latent, generator=rng)
    wrong = []
    for group in ("training", "prior"):
        n = len(rows) if group == "training" else len(prior)
        for offset in range(0, n, 16):
            if group == "training":
                batch = rows[offset : offset + 16]
                target = packed(batch, model.spec, "cuda")
                _, z, _ = features(model, target)
            else:
                z = prior[offset : offset + 16].cuda()
            raw, states = model.decode_with_features(z)
            decoded = tail(raw)
            weight = torch.ones(len(z), device=z.device)
            if calibration is not None:
                weight = calibration.weight(decoded)
            if degree is not None:
                decoded = degree.decode(decoded, states.atom_hidden, calibration)
            x = layer.inputs(decoded, states.pair_hidden, raw.symmetric_bond_logits)[
                :, i, j
            ]
            if calibration is not None and degree is None:
                decoded = calibration(decoded)
            hard = decoded.harden(model.spec)
            if group == "training":
                wrong.extend(
                    r.smiles != y["smiles"]
                    for r, y in zip(inspect_batch(hard, model.spec), batch, strict=True)
                )
                target, _ = align_targets(
                    decoded, target, LossConfig(), preserve_exact=True
                )
            else:
                target = hard
            # Only keep upper-triangle features. Half precision here is an
            # offline cache compression choice. Inference uses live FP32.
            m = presence_margin(decoded, i, j)
            norm, valid = (
                target.bonds[:, i, j].ne(0),
                target.atoms[:, i].ne(0) & target.atoms[:, j].ne(0),
            )
            cache.append(
                (x.cpu().half(), m.cpu(), norm.cpu(), valid.cpu(), weight.cpu())
            )
            if offset % 2048 == 0:
                print("cache", group, offset + len(z), n, flush=True)
    return [torch.cat(a) for a in zip(*cache, strict=True)], torch.tensor(wrong)


def averaged(x, mask):
    return (x * mask).sum() / mask.sum().clamp_min(1)


def residual_scores(layer, features, direction):
    s = layer.readout(features).squeeze(-1)
    if direction == "add":
        # A negative increment to NONE can only promote an existing
        # bonded category. Near identity when the readout is zero.
        return -F.softplus(s - 4)
    return s


def presence_loss(before, after, exists, mask, mode):
    sign = 2 * exists.float() - 1
    penalty = F.softplus(-sign * after)
    if mode == "ce":
        weights = torch.where(exists, 1.0, 0.1)
        return (penalty * mask * weights).sum() / (mask * weights).sum().clamp_min(1)
    # Keep supervision for all cases. Add separate means for false-positive
    # and false-negative edges present when this panel was cached.
    extra = mask & (before > 0) & ~exists
    absent = mask & (before <= 0) & exists
    if mode == "missing":
        desired = torch.where(absent, (before - 0.20).clamp_min(-4), 0.0)
        deviation = F.smooth_l1_loss(
            before - after, desired, reduction="none", beta=0.20
        )
        return 0.6 * averaged(deviation, absent) + 0.4 * averaged(
            deviation, mask & ~absent
        )
    if mode == "gap":
        # A small signed target logit gap is sufficient to flip a mistake.
        # Correct decisions teach an identity residual, including near ties.
        desired = torch.where(extra | absent, (before - sign * 0.2).clamp(-4, 4), 0.0)
        deviation = F.smooth_l1_loss(
            before - after, desired, reduction="none", beta=0.20
        )
        return (
            0.25 * averaged(deviation, mask & ~(extra | absent))
            + 0.4 * averaged(deviation, extra)
            + 0.4 * averaged(deviation, absent)
        )
    if mode == "ranking":
        wanted = mask & exists
        unwanted = mask & ~exists
        lo = after.masked_fill(~unwanted, -torch.inf).amax(-1)
        hi = after.masked_fill(~wanted, torch.inf).amin(-1)
        usable = wanted.any(-1) & unwanted.any(-1)
        loss = 0.5 * averaged(penalty, wanted) + 0.5 * averaged(penalty, unwanted)
        return loss + 0.25 * averaged((lo - hi + 0.10).relu(), usable)
    return (
        0.25 * averaged(penalty, mask)
        + 0.25 * averaged(penalty, mask & exists)
        + 0.65 * averaged(penalty, extra)
        + 0.65 * averaged(penalty, absent)
    )


def train(model, tail, layer, rows, args, i, j, calibration, degree):
    import copy

    cache, wrong = collect(model, tail, layer, rows, args, i, j, calibration, degree)
    count = len(rows)
    misses = wrong.nonzero().flatten()
    if not len(misses):
        raise ValueError("No failures in the training cohort")
    rng = torch.Generator().manual_seed(args.seed + 7)
    layers = {a: copy.deepcopy(layer) for a in args.arms}
    optim = {
        k: torch.optim.AdamW(v.parameters(), lr=args.lr, weight_decay=0.0001)
        for k, v in layers.items()
    }
    for step in range(1, args.steps + 1):
        ids = torch.cat(
            (
                misses[torch.randint(len(misses), (args.batch // 2,), generator=rng)],
                torch.randint(count, (args.batch - args.batch // 2,), generator=rng),
                count + torch.randint(args.guard, (8,), generator=rng),
            )
        )
        x, m, y, mask, weight = (a[ids].to("cuda") for a in cache)
        details = {}
        for name, net in layers.items():
            optimizer = optim[name]
            optimizer.zero_grad(set_to_none=True)
            delta = 4 * (residual_scores(net, x.float(), args.direction) / 4).tanh()
            now = m - weight[:, None] * delta
            n = args.batch
            loss = presence_loss(m[:n], now[:n], y[:n], mask[:n], name)
            # Guard prior bond decisions with a signed hinge. Logit drift
            # penalty is nearly zero if the true graph does not need edits.
            old_sign = 2 * (m[n:] > 0).float() - 1
            keep = averaged(
                (0.5 * m[n:].abs().clamp_max(0.5) - old_sign * now[n:]).relu(), mask[n:]
            )
            loss = loss + args.guard_weight * keep + 0.01 * delta.square().mean()
            if not loss.isfinite():
                raise FloatingPointError(name)
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(
                net.parameters(), 1, error_if_nonfinite=True
            )
            if step == 1 and norm <= 0:
                raise RuntimeError("Zero gain gradient")
            optimizer.step()
            details[name] = float(loss)
        if step == 1 or step % 200 == 0 or step == args.steps:
            print(step, details, flush=True)
    write_json(
        args.output / "training.json",
        {
            "real": count,
            "misses": len(misses),
            "prior": args.guard,
            "parameters": sum(p.numel() for p in layer.parameters()),
        },
    )
    torch.save(
        {k: v.state_dict() for k, v in layers.items()}, args.output / "presence.pt"
    )
    return layers


@torch.no_grad()
def evaluate(part, model, tail, layers, args, calibration, degree):
    if part == "prior":
        codes = torch.randn(
            args.prior,
            model.config.latent,
            generator=torch.Generator().manual_seed(args.seed + 5303),
        )
        rows = [{"index": i, "smiles": None, "atoms": None} for i in range(len(codes))]
    else:
        rows = take_cohort(
            args.cohorts / (part + ".json"), args.eval_limit, args.seed + 19, part
        )

    def predict(batch, i):
        z = (
            codes[i : i + len(batch)].cuda()
            if part == "prior"
            else features(model, packed(batch, model.spec, "cuda"))[1]
        )
        raw, states = model.decode_with_features(z)
        parent = tail(raw)
        arms = {"parent": parent}
        starting = parent
        gain = 1.0
        if calibration is not None:
            starting = calibration(parent)
            gain = calibration.weight(parent)[:, None, None]
            arms["calibrated"] = starting
        context = parent
        if degree is not None:
            context = starting = degree.decode(parent, states.atom_hidden, calibration)
            arms["degree"] = starting
        for k, layer in layers.items():
            x = layer.inputs(context, states.pair_hidden, raw.symmetric_bond_logits)
            delta = residual_scores(layer, x, args.direction)
            for scale in args.strengths:
                arms[f"{k}_{scale}"] = layer.apply_delta(starting, delta, scale * gain)
        return arms

    summary = matched_panel(
        args.output / (part + ".jsonl.gz"), rows, model.spec, predict
    )
    write_json(args.output / (part + ".json"), {"seed": args.seed, **summary})


def main(args):
    if not os.environ.get("LSB_JOBID"):
        raise RuntimeError("Use an allocated GPU")
    os.environ["CUDA_VISIBLE_DEVICES"] = resolve_visibility(os.environ)[
        "selected_cuda_visible_devices"
    ]
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Wrong GPU allocation")
    torch.set_float32_matmul_precision("highest")
    model = load_control(args.assets / "checkpoint.pt", "cuda")
    tail = load_refinement(model.spec, args.head, args.assets, "cuda")
    calibration = (
        SizeCalibratedPresence(*args.calibration) if args.calibration else None
    )
    degree = None
    if args.degree:
        weights = torch.load(args.degree, map_location="cpu", weights_only=True)
        if args.calibration is None:
            calibration = SizeCalibratedPresence(*weights["calibration"])
        elif weights["calibration"] != args.calibration:
            raise ValueError("The fixed degree checkpoint requires its own calibration")
        degree = DegreePresence(weights["features"]).cuda().eval().requires_grad_(False)
        degree.load_state_dict(weights["state"], strict=True)
    args.output.mkdir(exist_ok=False)
    write_json(
        args.output / "inputs.json",
        {
            "job": os.environ["LSB_JOBID"],
            "gpu": torch.cuda.get_device_name(),
            "torch": str(torch.__version__),
            "args": {k: str(v) for k, v in vars(args).items()},
            "cohorts": {
                k: file_sha256(args.cohorts / (k + ".json"))
                for k in ("train", "val", "test")
            },
            "loaded_adapter": file_sha256(args.resume) if args.resume else None,
            "degree": file_sha256(args.degree) if args.degree else None,
        },
    )
    torch.manual_seed(args.seed)
    with torch.no_grad():
        raw, states = model.decode_with_features(
            torch.zeros(1, model.config.latent, device="cuda")
        )
        layer = PresenceHead(
            raw.atoms.shape[-1],
            raw.bonds.shape[-1],
            states.pair_hidden.shape[-1],
            path_context=args.path_context,
        ).cuda()
    if args.resume:
        import copy

        weights = torch.load(args.resume, map_location="cpu", weights_only=True)
        layers = {k: copy.deepcopy(layer) for k in args.arms}
        for k, v in layers.items():
            v.load_state_dict(weights[k], strict=True)
    else:
        if "test" in args.sets:
            raise ValueError("Freeze the adapter before running a test panel")
        i, j = torch.triu_indices(
            model.spec.max_nodes, model.spec.max_nodes, 1, device="cuda"
        )
        rows = take_cohort(
            args.cohorts / "train.json", args.train_limit, args.seed, "train"
        )
        layers = train(model, tail, layer, rows, args, i, j, calibration, degree)
    for k in layers.values():
        k.eval().requires_grad_(False)
    for part in args.sets:
        evaluate(part, model, tail, layers, args, calibration, degree)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--assets", type=Path, required=True)
    p.add_argument("--cohorts", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--head", choices=("competition", "motifs"), default="motifs")
    p.add_argument("--seed", type=int, default=26120744)
    p.add_argument("--steps", type=int, default=1800)
    p.add_argument("--batch", type=int, default=24)
    p.add_argument("--train-limit", type=int, default=1024)
    p.add_argument("--eval-limit", type=int, default=1024)
    p.add_argument("--guard", type=int, default=1024)
    p.add_argument("--guard-weight", type=float, default=1.0)
    p.add_argument("--lr", type=float, default=0.001)
    p.add_argument("--prior", type=int, default=8192)
    p.add_argument(
        "--sets", nargs="+", choices=("val", "test", "prior"), default=["val", "prior"]
    )
    p.add_argument("--strengths", type=float, nargs="+", default=[0.5, 1.0])
    p.add_argument(
        "--arms",
        nargs="+",
        choices=("ce", "balanced", "gap", "ranking", "missing"),
        default=["ce", "balanced"],
    )
    p.add_argument("--resume", type=Path)
    p.add_argument("--calibration", type=float, nargs=3)
    p.add_argument("--degree", type=Path)
    p.add_argument("--direction", choices=("both", "add"), default="both")
    p.add_argument("--path-context", action="store_true")
    main(p.parse_args())

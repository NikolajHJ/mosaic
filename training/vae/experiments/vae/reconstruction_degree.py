"""Train degree-aware coordination with a matched size-calibrated baseline."""

import argparse
import json
import os
from pathlib import Path

import torch
from experiments.vae.cuda_ownership import resolve_visibility
from experiments.vae.portable import load_control
from experiments.vae.reconstruction_fit import features, take_cohort
from experiments.vae.reconstruction_panels import matched_panel
from experiments.vae.reconstruction_presence import averaged, presence_loss
from experiments.vae.reconstruction_study import packed
from latentmol.experiments import file_sha256, write_json
from latentmol.models.confirmed_tail import load_refinement
from latentmol.models.degree_presence import DegreePresence
from latentmol.models.size_calibration import SizeCalibratedPresence
from latentmol.training.losses import LossConfig
from latentmol.training.matching import align_targets
from torch.nn import functional as F


@torch.no_grad()
def cache(model, tail, cal, records):
    items = []
    for i in range(0, len(records), 16):
        batch = records[i : i + 16]
        gold = packed(batch, model.spec, "cuda")
        _, z, _ = features(model, gold)
        raw, states = model.decode_with_features(z)
        parent = tail(raw)
        base = cal(parent)
        aligned, _ = align_targets(base, gold, LossConfig(), preserve_exact=True)
        a = parent.atoms.softmax(-1)
        b = base.symmetric_bond_logits
        margin = b[..., 1:].amax(-1) - b[..., 0]
        items.append(
            tuple(
                x.cpu()
                for x in (
                    margin,
                    1 - a[..., 0],
                    states.atom_hidden,
                    cal.weight(parent),
                    aligned.atoms,
                    aligned.bonds.ne(0),
                )
            )
        )
        if i % 2048 == 0:
            print("cache", i + len(batch), len(records), flush=True)
    return [torch.cat(a).cuda() for a in zip(*items, strict=True)]


def train(model, tail, cal, rows, args):
    before, occ, h, weight, a, b = cache(model, tail, cal, rows)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(args.seed)
        net = DegreePresence(h.shape[-1])
    net = net.cuda()
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=0.0001)
    rng = torch.Generator(device="cuda").manual_seed(args.seed + 13)
    for step in range(1, args.steps + 1):
        ids = torch.randint(len(rows), (args.batch,), generator=rng, device="cuda")
        orig = before[ids]
        live = a[ids].ne(0)
        pairs = (live[:, :, None] & live[:, None, :]).triu(1)
        target = b[ids]
        opt.zero_grad(set_to_none=True)
        after, degree = net(orig, occ[ids], h[ids], weight[ids])
        desired = target.sum(-1).float()
        row_weight = weight[ids, None]
        # Fit matched target degrees without needing fixed valence limits.
        node_loss = averaged(
            F.smooth_l1_loss(degree, desired, reduction="none") * row_weight, live
        )
        edge_loss = presence_loss(
            orig.flatten(1),
            after.flatten(1),
            target.flatten(1),
            pairs.flatten(1),
            "ranking",
        )
        loss = edge_loss + 0.4 * node_loss
        if not loss.isfinite():
            raise FloatingPointError("Nonfinite degree loss")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1, error_if_nonfinite=True)
        opt.step()
        if step == 1 or step % 200 == 0 or step == args.steps:
            print(step, float(loss), float(edge_loss), float(node_loss), flush=True)
    torch.save(
        {
            "calibration": args.calibration,
            "features": h.shape[-1],
            "state": net.state_dict(),
        },
        args.output / "degree.pt",
    )
    return net.eval().requires_grad_(False)


@torch.no_grad()
def evaluate(model, tail, cal, net, args, part):
    if part == "prior":
        z = torch.randn(
            args.prior,
            model.config.latent,
            generator=torch.Generator().manual_seed(args.seed + 91),
        )
        rows = [{"index": i, "smiles": None, "atoms": None} for i in range(len(z))]
    else:
        rows = take_cohort(
            args.cohorts / (part + ".json"), args.eval_limit, args.seed, part
        )

    def predict(batch, i):
        mu = (
            z[i : i + len(batch)].cuda()
            if part == "prior"
            else features(model, packed(batch, model.spec, "cuda"))[1]
        )
        raw, states = model.decode_with_features(mu)
        parent = tail(raw)
        base = cal(parent)
        b = base.symmetric_bond_logits
        margin = b[..., 1:].amax(-1) - b[..., 0]
        occ = 1 - parent.atoms.softmax(-1)[..., 0]
        after, _ = net(margin, occ, states.atom_hidden, cal.weight(parent))
        arms = {"parent": parent, "calibration": base}
        for scale in args.strengths:
            arms[str(scale)] = net.apply(base, margin, after, scale)
        return arms

    summary = matched_panel(
        args.output / (part + ".jsonl.gz"), rows, model.spec, predict
    )
    write_json(args.output / (part + ".json"), summary)


def main(args):
    os.environ["CUDA_VISIBLE_DEVICES"] = resolve_visibility(os.environ)[
        "selected_cuda_visible_devices"
    ]
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Single scheduler GPU required")
    model = load_control(args.assets / "checkpoint.pt", "cuda")
    tail = load_refinement(model.spec, args.head, args.assets, "cuda")
    torch.set_float32_matmul_precision("highest")
    args.output.mkdir(exist_ok=False)
    identities = {
        k: file_sha256(args.cohorts / (k + ".json")) for k in ("train", "val", "test")
    }
    plan = {
        "head": args.head,
        "calibration": args.calibration,
        "strengths": args.strengths,
        "seed": args.seed,
        "sets": args.sets,
        "cohorts": identities,
        "eval_limit": args.eval_limit,
        "prior": args.prior,
        "adapter_sha256": file_sha256(args.resume) if args.resume else None,
    }
    if "test" in args.sets and (
        args.plan is None or json.loads(args.plan.read_text())["plan"] != plan
    ):
        raise ValueError("Held-out evaluation requires a matching degree plan")
    write_json(args.output / "configuration.json", plan)
    write_json(
        args.output / "inputs.json",
        {
            "args": {k: str(v) for k, v in vars(args).items()},
            "cohorts": identities,
            "job": os.environ["LSB_JOBID"],
            "gpu": torch.cuda.get_device_name(),
        },
    )
    cal = SizeCalibratedPresence(*args.calibration)
    if args.resume:
        payload = torch.load(args.resume, map_location="cpu", weights_only=True)
        if payload["calibration"] != args.calibration:
            raise ValueError("Check calibration from checkpoint")
        net = DegreePresence(payload["features"]).cuda()
        net.load_state_dict(payload["state"])
        net.eval().requires_grad_(False)
    else:
        if "test" in args.sets:
            raise ValueError("Freeze the candidate before testing")
        train_path = args.cohorts / "train.json"
        excluded = []
        if args.exclude_training_seed is not None:
            excluded = [
                r["index"]
                for r in take_cohort(
                    train_path, args.train_limit, args.exclude_training_seed, "train"
                )
            ]
        rows = take_cohort(
            train_path, args.train_limit, args.seed, "train", exclude=excluded
        )
        if expected := len(excluded):
            if len(rows) != expected or {r["index"] for r in rows}.intersection(
                excluded
            ):
                raise ValueError(
                    "Replication cohort must be disjoint and equal in size"
                )
        write_json(
            args.output / "training_membership.json",
            {
                "selected": [r["index"] for r in rows],
                "excluded": excluded,
                "base_seed": args.exclude_training_seed,
            },
        )
        net = train(model, tail, cal, rows, args)
    for part in args.sets:
        evaluate(model, tail, cal, net, args, part)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--assets", type=Path, required=True)
    p.add_argument("--cohorts", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--seed", type=int, default=26120847)
    p.add_argument("--head", choices=("competition", "motifs"), default="motifs")
    p.add_argument("--calibration", type=float, nargs=3, default=[1.8, 31.0, 0.75])
    p.add_argument("--strengths", type=float, nargs="+", default=[0.4, 0.8, 1.0])
    p.add_argument("--train-limit", type=int, default=2048)
    p.add_argument("--eval-limit", type=int, default=1024)
    p.add_argument("--prior", type=int, default=8192)
    p.add_argument("--steps", type=int, default=1500)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--lr", type=float, default=0.001)
    p.add_argument(
        "--sets", nargs="+", choices=("val", "test", "prior"), default=["val", "prior"]
    )
    p.add_argument("--resume", type=Path)
    p.add_argument("--plan", type=Path)
    p.add_argument("--exclude-training-seed", type=int)
    main(p.parse_args())

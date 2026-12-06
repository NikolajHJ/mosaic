"""Continue the final NO_BOND readout on matched large graphs."""

import argparse
import gzip
import json
import os
from collections import Counter, defaultdict
from pathlib import Path

import torch
from experiments.vae.cuda_ownership import resolve_visibility
from experiments.vae.portable import load_control, load_degree_decoder
from experiments.vae.reconstruction_fit import take_cohort
from experiments.vae.reconstruction_panels import matched_panel
from experiments.vae.reconstruction_study import packed, size_bin
from latentmol.experiments import file_sha256, write_json
from latentmol.representation import DecoderOutput
from latentmol.training.losses import LossConfig
from latentmol.training.matching import align_targets
from rdkit import Chem, rdBase
from torch import nn
from torch.nn import functional as F

GROUPS = {
    name: Chem.MolFromSmarts(pattern)
    for name, pattern in {
        "urea": "[N][CX3](=[OX1])[N]",
        "cyclic_urea": "[N;R]@[CX3;R](=[OX1])@[N;R]",
        "sulfonamide": "S(=O)(=O)[N]",
        "ester": "[CX3](=[OX1])[OX2][#6]",
        "ether": "[#6;!$([#6]=[O])][OX2][#6;!$([#6]=[O])]",
        "nitrile": "[#6]C#N",
        "heteroaromatic": "[a;!#6]",
    }.items()
}


def large_rows(path, count, seed, split):
    return [r for r in take_cohort(path, count, seed, split) if r["atoms"] > 30]


@torch.no_grad()
def decode_features(model, frozen, codes):
    raw, states = model.decoder.decode_with_features(codes)
    hidden = model.decoder.bond_head[:-1](states.bond_input)
    hidden = (hidden + hidden.transpose(1, 2)) * 0.5
    logits = frozen.degree.decode(
        frozen.tail(raw), states.atom_hidden, frozen.calibration
    )
    return logits, hidden, frozen.calibration.weight(logits)


def change_absence(readout, original, hidden, weight):
    return (
        F.linear(
            hidden, readout.weight - original.weight, readout.bias - original.bias
        ).squeeze(-1)
        * weight
    )


def shifted_logits(bonds, shift):
    return torch.cat(((bonds[..., 0] + shift)[..., None], bonds[..., 1:]), dim=-1)


def hard_error_loss(bonds, labels, mask):
    gap = bonds[..., 1:].amax(-1) - bonds[..., 0]
    wanted = labels.ne(0)
    # Select the largest margin violations per graph in each direction.
    # Correct decisions near a tie still receive a small safety margin.
    add = (gap + 0.2).relu().masked_fill(~(mask & ~wanted), 0)
    miss = (0.2 - gap).relu().masked_fill(~(mask & wanted), 0)
    k = min(8, gap.shape[-1])
    return add.topk(k).values.mean() + miss.topk(k).values.mean()


@torch.no_grad()
def training_cache(model, frozen, rows, indices):
    i, j = indices
    columns = []
    for start in range(0, len(rows), 16):
        labels = packed(rows[start : start + 16], model.spec, "cuda")
        mu, lv = model.encoder(labels, from_canonical_cache=True)
        original, hidden, weight = decode_features(model, frozen, mu)
        aligned, _ = align_targets(original, labels, LossConfig(), preserve_exact=True)
        columns.append(
            (
                hidden[:, i, j].cpu().half(),
                original.symmetric_bond_logits[:, i, j].cpu(),
                weight.cpu(),
                aligned.bonds[:, i, j].cpu().byte(),
                (aligned.atoms[:, i].ne(0) & aligned.atoms[:, j].ne(0)).cpu(),
            )
        )
        if start % 2048 == 0:
            print("training cache", start + len(mu), len(rows), flush=True)
    return tuple(torch.cat(col) for col in zip(*columns, strict=True))


@torch.no_grad()
def guard_cache(model, frozen, rows, indices, count, rng):
    i, j = indices
    cache = []
    for offset in range(0, count, 16):
        batch = rows[offset : offset + 16]
        labels = packed(batch, model.spec, "cuda")
        mean, logvar = model.encoder(labels, from_canonical_cache=True)
        eps = torch.randn(mean.shape, generator=rng).to(mean)
        gaussian = torch.randn(mean.shape, generator=rng).to(mean)
        codes = torch.cat((gaussian, mean + logvar.mul(0.5).exp() * eps))
        logits, hidden, weight = decode_features(model, frozen, codes)
        live = logits.atoms.argmax(-1).ne(0)
        cache.append(
            (
                hidden[:, i, j].cpu().half(),
                weight.cpu(),
                (live[:, i] & live[:, j]).cpu(),
            )
        )
    return tuple(torch.cat(col) for col in zip(*cache, strict=True))


def fit(model, frozen, rows, args):
    rng = torch.Generator().manual_seed(args.seed)
    ij = torch.triu_indices(
        model.spec.max_nodes, model.spec.max_nodes, 1, device="cuda"
    )
    cache = training_cache(model, frozen, rows, ij)
    guard_ids = torch.randperm(len(rows), generator=rng)[: args.guard]
    replay = guard_cache(
        model, frozen, [rows[i] for i in guard_ids], ij, len(guard_ids), rng
    )
    base = model.decoder.bond_head[-1]
    original = nn.Linear(base.in_features, 1).cuda()
    with torch.no_grad():
        original.weight.copy_(base.weight[:1])
        original.bias.copy_(base.bias[:1])
    original.requires_grad_(False)
    readouts = {
        k: nn.Linear(base.in_features, 1).cuda() for k in ("control", "focused")
    }
    for head in readouts.values():
        head.load_state_dict(original.state_dict())
    opts = {
        k: torch.optim.AdamW(head.parameters(), lr=args.lr)
        for k, head in readouts.items()
    }
    ce_weights = torch.ones(len(model.spec.bond_names), device="cuda")
    ce_weights[0] = 0.1
    for step in range(1, args.steps + 1):
        ids = torch.randint(len(rows), (args.batch,), generator=rng)
        witness = torch.randint(len(replay[0]), (8,), generator=rng)
        h, b, w, y, mask = (x[ids].cuda() for x in cache)
        gh, gw, gm = (x[witness].cuda() for x in replay)
        losses = {}
        for name, head in readouts.items():
            opts[name].zero_grad(set_to_none=True)
            delta = change_absence(head, original, h.float(), w[:, None])
            out = shifted_logits(b, delta)
            labels = y[mask].long()
            ce = F.cross_entropy(out[mask], labels, weight=ce_weights)
            guard = change_absence(head, original, gh.float(), gw[:, None])
            protection = (guard.square() * gm).sum() / gm.sum().clamp_min(1)
            hard = hard_error_loss(out, y, mask)
            loss = ce + 0.1 * protection + (0.35 if name == "focused" else 0) * hard
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Nonfinite {name} continuation loss")
            loss.backward()
            grad = torch.nn.utils.clip_grad_norm_(
                head.parameters(), 1, error_if_nonfinite=True
            )
            opts[name].step()
            losses[name] = {"loss": float(loss.detach()), "grad": float(grad)}
        if step == 1 or step % 250 == 0 or step == args.steps:
            print(step, json.dumps(losses), flush=True)
    torch.save(
        {
            "original": original.state_dict(),
            "readouts": {k: head.state_dict() for k, head in readouts.items()},
        },
        args.output / "continuation.pt",
    )
    return original, readouts


def motif_counts(path):
    groups = defaultdict(Counter)
    with gzip.open(path, "rt") as source, rdBase.BlockLogs():
        for row in map(json.loads, source):
            for arm, out in row["outputs"].items():
                size = row.get("target_atoms") or out["atoms"]
                counts = groups[(arm, size_bin(size))]
                counts["attempts"] += 1
                smiles = out["smiles"]
                if smiles is None:
                    continue
                counts["valid"] += 1
                counts["exact"] += int(smiles == row["target"])
                counts["aromatic"] += int(out["rings"] > 0)
                counts["aromatic_rings"] += out["rings"]
                counts["amide"] += int(out["amide"])
                mol = Chem.MolFromSmiles(smiles)
                counts["readable"] += int(mol is not None)
                if mol is not None:
                    for name, pattern in GROUPS.items():
                        counts[name] += int(mol.HasSubstructMatch(pattern))
    return {f"{arm}/{size}": counts for (arm, size), counts in groups.items()}


@torch.no_grad()
def evaluate(args, model, frozen, original, readouts, rows, part, points=None):
    def predict(batch, index):
        z = (
            model.encoder(packed(batch, model.spec, "cuda"), from_canonical_cache=True)[
                0
            ]
            if points is None
            else points[index : index + len(batch)].cuda()
        )
        logits, hidden, weight = decode_features(model, frozen, z)
        arms = {"parent": logits}
        for name, head in readouts.items():
            delta = change_absence(head, original, hidden, weight[:, None, None])
            arms[name] = DecoderOutput(
                logits.atoms,
                logits.charges,
                shifted_logits(logits.symmetric_bond_logits, delta),
            )
        return arms

    path = args.output / (part + ".jsonl.gz")
    report = matched_panel(path, rows, model.spec, predict)
    report["motifs_by_size"] = motif_counts(path)
    write_json(args.output / (part + ".json"), report)


@torch.no_grad()
def conditional_points(model, rows, generator):
    points = []
    for i in range(0, len(rows), 16):
        y = packed(rows[i : i + 16], model.spec, "cuda")
        mu, lv = model.encoder(y, from_canonical_cache=True)
        eps = torch.randn(mu.shape, generator=generator).to(mu)
        points.append((mu + lv.mul(0.5).exp() * eps).cpu())
    return torch.cat(points)


def generation_rows(n):
    return [{"index": i, "smiles": None, "atoms": None} for i in range(n)]


def main(args):
    os.environ["CUDA_VISIBLE_DEVICES"] = resolve_visibility(os.environ)[
        "selected_cuda_visible_devices"
    ]
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Require one scheduled CUDA GPU")
    torch.set_float32_matmul_precision("highest")
    model = load_control(args.assets / "checkpoint.pt", "cuda")
    frozen = load_degree_decoder(model, args.assets, "cuda")
    args.output.mkdir(exist_ok=False)
    write_json(
        args.output / "inputs.json",
        {
            "job": os.environ["LSB_JOBID"],
            "gpu": torch.cuda.get_device_name(),
            "args": {k: str(v) for k, v in vars(args).items()},
            "cohorts": {
                s: file_sha256(args.cohorts / (s + ".json"))
                for s in ("train", "val", "test")
            },
            "finished_readout": "only final NO_BOND weight and bias, recurrent head frozen",
        },
    )
    train = large_rows(
        args.cohorts / "train.json", args.train_per_bin, args.seed, "train"
    )
    original, arms = fit(model, frozen, train, args)
    test = take_cohort(args.cohorts / "test.json", 4000, args.seed + 11, "test")
    evaluate(args, model, frozen, original, arms, test, "test")
    rng = torch.Generator().manual_seed(args.seed + 42)
    prior = torch.randn(args.prior, model.config.latent, generator=rng)
    evaluate(
        args, model, frozen, original, arms, generation_rows(len(prior)), "prior", prior
    )
    anchors = large_rows(args.cohorts / "val.json", 1024, args.seed + 19, "val")
    write_json(args.output / "conditional_anchors.json", anchors)
    for size in (31, 41):
        subset = [r for r in anchors if size <= r["atoms"] < size + 10]
        codes = conditional_points(model, subset, rng)
        part = f"conditional_{size}_{size + 9}"
        evaluate(
            args,
            model,
            frozen,
            original,
            arms,
            generation_rows(len(codes)),
            part,
            codes,
        )
    write_json(
        args.output / "complete.json",
        {"status": "complete", "job": os.environ["LSB_JOBID"]},
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("assets", "cohorts", "output"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--steps", type=int, default=2500)
    p.add_argument("--batch", type=int, default=24)
    p.add_argument("--train-per-bin", type=int, default=6144)
    p.add_argument("--guard", type=int, default=1024)
    p.add_argument("--prior", type=int, default=50000)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--seed", type=int, default=26122241)
    main(p.parse_args())

"""Fit matched masked bond-restoration heads with or without motif sampling."""

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from experiments.vae.compact_aromatic_common import (
    add_common_arguments,
    matched_generation,
    matched_reconstruction,
    prepare_experiment,
)
from experiments.vae.compact_group_distribution import (
    GROUPS,
    group_report,
    load_readout,
)
from experiments.vae.reconstruction_study import packed
from latentmol.chemistry import _label_molecule
from latentmol.experiments import write_json
from latentmol.models.bond_attention_correction import BondCorrection, correction_loss
from latentmol.models.graph_restoration import GraphRestoration
from latentmol.representation import DecoderOutput
from rdkit import Chem, rdBase
from torch.nn import functional as F


def training_graphs(args, exp):
    source = json.loads((args.cohorts / "train.json").read_text())
    if source["source"] != "train":
        raise ValueError("Restoration requires the training split")
    rows = [r for r in source["rows"] if 16 <= r["atoms"] <= 28]
    random.Random(args.seed + 8).shuffle(rows)
    rows = rows[: args.train_rows]
    spec = exp.model.compact.spec
    labels = packed(rows, spec, "cpu")
    motifs = torch.zeros_like(labels.bonds, dtype=torch.bool)
    queries = [Chem.MolFromSmarts(GROUPS[x]) for x in ("amide", "ester", "carboxyl")]
    counts = dict.fromkeys(("amide", "ester", "carboxyl"), 0)
    with rdBase.BlockLogs():
        for i, (atoms, charge, bonds) in enumerate(
            zip(
                labels.atoms.numpy(),
                labels.charges.numpy(),
                labels.bonds.numpy(),
                strict=True,
            )
        ):
            live = np.flatnonzero(atoms)
            mol = _label_molecule(atoms, charge, bonds[np.ix_(live, live)], spec, live)
            if Chem.SanitizeMol(mol, catchErrors=True):
                raise ValueError("Encountered an invalid training target")
            for name, query in zip(counts, queries, strict=True):
                hits = mol.GetSubstructMatches(query)
                counts[name] += bool(hits)
                for hit in hits:
                    for edge in query.GetBonds():
                        a, b = hit[edge.GetBeginAtomIdx()], hit[edge.GetEndAtomIdx()]
                        motifs[i, live[a], live[b]] = motifs[i, live[b], live[a]] = True
    write_json(args.output / "bank.json", {"molecules": len(rows), "groups": counts})
    return rows, labels.to(exp.device), motifs.to(exp.device)


def corrupt(labels, motifs, rng, spec, targeted, *, joint=False):
    """Mask up to three edges while preserving the original graph as supervision."""
    graph = labels.to_relaxed(spec)
    b = labels.bonds
    batch = len(b)
    draw = torch.rand(b.shape, device=b.device, generator=rng)
    candidate = b.ne(0).triu(1)
    priority = torch.rand((batch, 1, 1), device=b.device, generator=rng).lt(0.65)
    if targeted:
        draw = draw + (priority & motifs).float()
    chosen = draw.masked_fill(~candidate, -torch.inf).flatten(1).topk(3).indices
    mask = torch.zeros_like(b, dtype=torch.bool).flatten(1).scatter(1, chosen, True)
    mask = mask.reshape_as(b) & candidate
    category = torch.randint(
        len(spec.bond_names) - 1, b.shape, device=b.device, generator=rng
    )
    category = category + (category >= b).long()
    new = torch.where(mask, category, b)
    new = torch.where(mask.transpose(1, 2), new.transpose(1, 2), new)
    noise = torch.randn(graph.bonds.shape, device=b.device, generator=rng)
    bond = (
        F.one_hot(new, len(spec.bond_names))
        * torch.where(mask | mask.transpose(1, 2), 1.25, 4.0)[..., None]
        + noise * 0.3
    )
    atom, charge = graph.atoms * 6, graph.charges * 6
    if joint:
        live = labels.atoms.ne(0)
        node_priority = (priority.squeeze(-1) & motifs.any(-1)).float()

        def noisy_node(category, width, minimum):
            rank = torch.rand(category.shape, device=b.device, generator=rng)
            if targeted:
                rank = rank + node_priority
            picked = rank.masked_fill(~live, -torch.inf).argmax(-1, keepdim=True)
            mask = torch.zeros_like(category, dtype=torch.bool).scatter(1, picked, True)
            replacement = torch.randint(
                minimum, width - 1, category.shape, device=b.device, generator=rng
            )
            replacement = replacement + (replacement >= category).long()
            return (
                F.one_hot(torch.where(mask, replacement, category), width)
                * torch.where(mask, 1.25, 6.0)[..., None]
            )

        atom = noisy_node(labels.atoms, len(spec.atomic_numbers), 1)
        charge = noisy_node(labels.charges, len(spec.formal_charges), 0)
    return DecoderOutput(atom, charge, (bond + bond.transpose(1, 2)) * 0.5)


def fit(args, exp, labels, motifs, targeted):
    torch.manual_seed(args.seed)
    rng = torch.Generator(device=exp.device).manual_seed(args.seed + 21)
    spec = exp.model.compact.spec
    head = (GraphRestoration(spec) if args.joint else BondCorrection(spec)).to(
        exp.device
    )
    optimizer = torch.optim.AdamW(head.parameters(), lr=5e-4, weight_decay=1e-3)
    for i in range(1, args.steps + 1):
        ids = torch.randint(
            len(labels.atoms), (args.batch,), generator=rng, device=exp.device
        )
        y = type(labels)(labels.atoms[ids], labels.charges[ids], labels.bonds[ids])
        noisy = corrupt(y, motifs[ids], rng, spec, targeted, joint=args.joint)
        pred = head(noisy)
        loss = correction_loss(noisy, pred, y.bonds)
        if args.joint:
            for old, new, target in (
                (noisy.atoms, pred.atoms, y.atoms),
                (noisy.charges, pred.charges, y.charges),
            ):
                mask = y.atoms.ne(0) & old.argmax(-1).ne(target)
                term = F.cross_entropy(new.transpose(1, 2), target, reduction="none")
                focus = (term * mask).sum() / mask.sum().clamp_min(1)
                keep = y.atoms.ne(0) & ~mask
                loss = (
                    loss
                    + 0.25 * focus
                    + 0.15 * (term * keep).sum() / keep.sum().clamp_min(1)
                )
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(head.parameters(), 1, error_if_nonfinite=True)
        optimizer.step()
        if i == 1 or i == args.steps or i % 250 == 0:
            print("masked-fit", targeted, i, float(loss.detach()), flush=True)
    return head.eval()


def main(args):
    exp = prepare_experiment(args)
    if args.smoke:
        return
    readout = load_readout(args, exp)
    rows, labels, motifs = training_graphs(args, exp)
    heads = {
        name: fit(args, exp, labels, motifs, targeted)
        for name, targeted in (("uniform", False), ("motif", True))
    }
    for name, head in heads.items():
        torch.save(head.state_dict(), args.output / f"{name}.pt")

    def run(z, prepared):
        raw = readout(z, prepared)
        output = {"frozen": raw}
        bonds = raw.symmetric_bond_logits
        scale = prepared[3][:, None, None, None]
        # Bound the feature gaps seen by a head trained on softened categories.
        bounded = (bonds - bonds.amax(-1, keepdim=True)).clamp_min(-8)
        observed = DecoderOutput(raw.atoms, raw.charges, bounded)
        for name, head in heads.items():
            corrected = head(observed)
            shift = corrected.bonds - bounded
            for strength in args.strength:
                node_scale = strength * scale.squeeze(-1)
                atoms = raw.atoms[..., 1:] + node_scale * (
                    corrected.atoms[..., 1:] - observed.atoms[..., 1:]
                )
                atoms = atoms + (
                    raw.atoms[..., 1:].amax(-1, keepdim=True)
                    - atoms.amax(-1, keepdim=True)
                )
                output[f"{name}-{strength:g}"] = DecoderOutput(
                    torch.cat((raw.atoms[..., :1], atoms), -1),
                    raw.charges + node_scale * (corrected.charges - observed.charges),
                    bonds + strength * scale * shift,
                )
        return output

    matched_reconstruction(args, exp, "test", run)
    matched_generation(args, exp, args.screen, 701, "prior-screen", run)
    for sub in ("test", "prior-screen"):
        counts = group_report(args.output / (sub + ".jsonl.gz"), rows)
        write_json(args.output / (sub + "-groups.json"), counts)
        print(sub + "-groups", {k: dict(v) for k, v in counts.items()}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_arguments(parser)
    parser.add_argument("--head", required=True, type=Path)
    parser.add_argument("--head-sha", required=True)
    parser.add_argument("--train-rows", type=int, default=6144)
    parser.add_argument("--steps", type=int, default=600)
    parser.add_argument(
        "--joint",
        action="store_true",
        help="Restore atom and charge labels as well as bonds.",
    )
    parser.add_argument("--strength", nargs="+", type=float, default=[0.35, 0.75])
    main(parser.parse_args())

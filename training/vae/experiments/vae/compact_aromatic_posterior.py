"""Screen an aromatic posterior-neighborhood prior and measure training replay."""

import argparse
import gzip
import json
import random
from collections import Counter

import torch
from experiments.vae.compact_aromatic_common import (
    add_common_arguments,
    matched_generation,
    prepare_experiment,
)
from experiments.vae.reconstruction_study import inspect_batch, packed
from latentmol.experiments import file_sha256, write_json
from latentmol.representation import DecoderOutput
from rdkit import Chem, rdBase
from rdkit.Chem.Scaffolds.MurckoScaffold import MurckoScaffoldSmiles


@torch.no_grad()
def bank(args, experiment):
    """Keep distinct training-only aromatic graphs with an exact center decode."""
    data = args.cohorts / "train.json"
    train = json.loads(data.read_text())
    if train["source"] != "train":
        raise ValueError(f"Expected training rows in {data}")
    training = {row["smiles"] for row in train["rows"]}
    forbidden = {
        row["smiles"]
        for split in ("val", "test")
        for row in json.loads((args.cohorts / f"{split}.json").read_text())["rows"]
    }
    candidates = train["rows"]
    random.Random(args.seed + 27).shuffle(candidates)
    chosen, seen, by_scaffold = [], set(), Counter()
    compact = experiment.model.compact
    with rdBase.BlockLogs():
        for row in candidates:
            smi = row["smiles"]
            if (
                smi in seen
                or smi in forbidden
                or not args.min_atoms <= row["atoms"] <= args.max_atoms
            ):
                continue
            molecule = Chem.MolFromSmiles(smi)
            if molecule is None or not any(
                b.GetIsAromatic() for b in molecule.GetBonds()
            ):
                continue
            scaffold = MurckoScaffoldSmiles(mol=molecule)
            if by_scaffold[scaffold] >= args.scaffold_cap:
                continue
            chosen.append(row)
            seen.add(smi)
            by_scaffold[scaffold] += 1
            if len(chosen) == args.bank:
                break

        centers, widths, names, atoms = [], [], [], []
        for i in range(0, len(chosen), args.batch):
            batch = chosen[i : i + args.batch]
            graph = packed(batch, compact.spec, experiment.device)
            mean, logvar = compact.encode_canonical(graph)
            ir = inspect_batch(compact.decode(mean).harden(compact.spec), compact.spec)
            keep = [
                k
                for k, (p, r) in enumerate(zip(ir, batch, strict=True))
                if p.smiles == r["smiles"]
            ]
            if keep:
                centers.append(mean[keep])
                widths.append((0.5 * logvar[keep]).exp())
                names.extend(batch[k]["smiles"] for k in keep)
                atoms.extend(batch[k]["atoms"] for k in keep)
    if not centers:
        raise RuntimeError("The aromatic training bank had no exact center decodes")
    mean, sd = torch.cat(centers), torch.cat(widths)
    active = compact.decoder.slot_coordinates
    sd[:, active:] = 0
    write_json(
        args.output / "bank.json",
        {
            "candidates": len(chosen),
            "exact_centers": len(mean),
            "scaffolds": len(by_scaffold),
            "atoms": Counter(atoms),
            "mean_posterior_sd": float(sd[:, :active].mean()),
            "train_cohort_sha256": file_sha256(data),
        },
    )
    return mean, sd, names, torch.tensor(atoms, device=mean.device), training


def nearest_center(mean, sizes):
    """Use only the closest distinct center at the same occupied atom count."""
    nearest = torch.arange(len(mean), device=mean.device)
    for size in sizes.unique():
        ix = (sizes == size).nonzero().flatten()
        if len(ix) < 2:
            continue
        distances = torch.cdist(mean[ix], mean[ix])
        distances.fill_diagonal_(torch.inf)
        nearest[ix] = ix[distances.argmin(-1)]
    return nearest


def mixed_output(reference, posterior, selected):
    """Replace only the selected rows after decoding those latents."""
    return DecoderOutput(
        *(
            base.index_copy(0, selected, new)
            for base, new in zip(
                (reference.atoms, reference.charges, reference.bonds),
                (posterior.atoms, posterior.charges, posterior.bonds),
                strict=True,
            )
        )
    )


def measure_training_overlap(path, training):
    result = {}
    with gzip.open(path, "rt") as source:
        for line in source:
            for name, row in json.loads(line)["outputs"].items():
                stats = result.setdefault(name, Counter())
                stats["points"] += 1
                if row["smiles"] is not None:
                    same = row["smiles"] in training
                    stats["seen"] += same
                    stats["novel_aromatic"] += not same and row["rings"] > 0
                    stats["aromatic"] += row["rings"] > 0
    return result


def evaluate(args, experiment, centers, scales, sizes, training, arms, split):
    nearest = nearest_center(centers, sizes)

    def predictions(z, prepared):
        joint = experiment.joint(prepared)
        # Two coordinates unused by the compact slot encoder select mixture and center.
        center = (torch.special.ndtr(z[:, -1]) * len(centers)).long()
        center = center.clamp_max(len(centers) - 1)
        switch = torch.special.ndtr(z[:, -2])
        results = {"joint": joint}
        for name, sigma, neighborhood, mixture in arms:
            origin = centers[center]
            if neighborhood:
                origin = torch.lerp(origin, centers[nearest[center]], neighborhood)
            latent = origin + sigma * scales[center] * z
            selected = (switch < mixture).nonzero().flatten()
            if len(selected):
                posterior = experiment.model.compact.decode(latent[selected])
                results[name] = mixed_output(joint, posterior, selected)
            else:
                results[name] = joint
        return results

    count = args.screen if split == "prior-screen" else args.confirm
    offset = 101 if split == "prior-screen" else 701
    panel = matched_generation(args, experiment, count, offset, split, predictions)
    novel = measure_training_overlap(args.output / f"{split}.jsonl.gz", training)
    write_json(args.output / f"{split}-overlap.json", novel)
    return panel["results"], novel


def main(args):
    experiment = prepare_experiment(args)
    if args.smoke:
        return
    centers, sd, names, sizes, training = bank(args, experiment)
    torch.save(
        {
            "centers": centers.cpu(),
            "sd": sd.cpu(),
            "smiles": names,
            "atoms": sizes.cpu(),
        },
        args.output / "centers.pt",
    )
    arms = [(f"jitter-{sigma:g}", sigma, 0.0, args.mixture) for sigma in args.jitter]
    arms.extend(
        (f"neighbor-{weight:g}", args.blend_jitter, weight, args.mixture)
        for weight in args.blend
    )
    quality, overlap = evaluate(
        args, experiment, centers, sd, sizes, training, arms, "prior-screen"
    )

    def rank(arm):
        return overlap[arm]["novel_aromatic"]

    suitable = [
        a
        for a, _sigma, _b, _mix in arms
        if quality[a]["valid"] / quality[a]["points"] > 0.99 and rank(a) > rank("joint")
    ]
    winner = max(suitable, key=rank, default=None)
    write_json(args.output / "selection.json", {"screen_winner": winner})
    if winner and args.confirm:
        evaluate(
            args,
            experiment,
            centers,
            sd,
            sizes,
            training,
            [arm for arm in arms if arm[0] == winner],
            "prior-confirm",
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_arguments(parser)
    parser.add_argument("--bank", type=int, default=6144)
    parser.add_argument("--min-atoms", type=int, default=14)
    parser.add_argument("--max-atoms", type=int, default=30)
    parser.add_argument("--scaffold-cap", type=int, default=8)
    parser.add_argument("--mixture", type=float, default=0.25)
    parser.add_argument(
        "--jitter", type=float, nargs="+", default=[0.35, 0.7, 1.0, 1.4]
    )
    parser.add_argument("--blend", type=float, nargs="+", default=[0.15, 0.35, 0.5])
    parser.add_argument("--blend-jitter", type=float, default=0.35)
    main(parser.parse_args())

"""Audit sampling support near size-stratified encoded training molecules."""

import argparse
import gzip
import json
import os
from collections import Counter
from pathlib import Path

import torch
from experiments.vae.cuda_ownership import resolve_visibility
from experiments.vae.portable import DEGREE_SHA256, load_control, load_degree_decoder
from experiments.vae.reconstruction_fit import take_cohort
from experiments.vae.reconstruction_study import packed
from experiments.vae.research_panel import score
from latentmol.experiments import file_sha256, write_json
from latentmol.models.confirmed_tail import load_refinement


def sample_latents(mu, logvar, noise, reference):
    """Use training codes only to fit the size-conditioned Gaussian proposals."""
    mean = mu.mean(0)
    centered = mu - mean
    posterior_variance = logvar.exp().mean(0)
    covariance = centered.T @ centered / (len(mu) - 1)
    covariance += posterior_variance.diag()
    diagonal = covariance.diag().clamp_min(1e-6)
    chol = torch.linalg.cholesky(0.9 * covariance + 0.1 * diagonal.diag())
    return {
        "standard": noise,
        "diagonal_gaussian": mean + noise * diagonal.sqrt(),
        "full_gaussian": mean + noise @ chol.T,
        "anchor_mean": mu[reference],
        "half_posterior": mu[reference]
        + noise * logvar[reference].mul(0.5).exp() * 0.5,
        "posterior": mu[reference] + noise * logvar[reference].mul(0.5).exp(),
    }


def counts_for(values, known):
    n = Counter()
    unique = set()
    for value, reference in values:
        s = value["smiles"]
        n["draws"] += 1
        n["target_bin"] += int(value["target_bin"])
        n["same_anchor"] += int(s == reference)
        if s is None:
            continue
        n["valid"] += 1
        n["valid_aromatic"] += int(value["rings"] > 0)
        n["valid_amide"] += int(value["amide"])
        n["valid_target_bin"] += int(value["target_bin"])
        n["valid_target_bin_not_in_train_cohort"] += int(
            value["target_bin"] and s not in known
        )
        if value["target_bin"] and s not in known:
            unique.add(s)
    n["unique_target_bin_not_in_train_cohort"] = len(unique)
    return n


@torch.no_grad()
def main(args):
    os.environ["CUDA_VISIBLE_DEVICES"] = resolve_visibility(os.environ)[
        "selected_cuda_visible_devices"
    ]
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Single scheduler GPU required")
    torch.set_float32_matmul_precision("highest")
    model = load_control(args.assets / "checkpoint.pt", "cuda")
    if args.head == "degree":
        decode = load_degree_decoder(model, args.assets, "cuda")
    else:
        tail = load_refinement(model.spec, "motifs", args.assets, "cuda")

        def decode(z):
            return tail(model.decode(z))

    panel = args.cohorts / "train.json"
    rows = take_cohort(panel, args.per_bin, args.seed, "train")
    known = {r["smiles"] for r in json.loads(panel.read_text())["rows"]}
    rng = torch.Generator().manual_seed(args.seed + 1)
    args.output.mkdir(exist_ok=False)
    write_json(
        args.output / "inputs.json",
        {
            "args": {k: str(v) for k, v in vars(args).items()},
            "gpu": torch.cuda.get_device_name(),
            "torch": str(torch.__version__),
            "job": os.environ["LSB_JOBID"],
            "degree": DEGREE_SHA256 if args.head == "degree" else None,
            "train_cohort": file_sha256(panel),
        },
    )
    summaries = {}
    with gzip.open(
        args.output / "size_prior.jsonl.gz", "wt", compresslevel=1
    ) as stream:
        for lo, hi in ((31, 40), (41, 50)):
            bins = [r for r in rows if lo <= r["atoms"] <= hi]
            encoded = [
                model.encoder(
                    packed(bins[i : i + 16], model.spec, "cuda"),
                    from_canonical_cache=True,
                )
                for i in range(0, len(bins), 16)
            ]
            mu, lv = (torch.cat(field) for field in zip(*encoded, strict=True))
            noise = torch.randn(args.points, model.config.latent, generator=rng).cuda()
            reference = torch.randint(len(mu), (args.points,), generator=rng)
            anchors = [bins[i]["smiles"] for i in reference.tolist()]
            arms = sample_latents(mu, lv, noise, reference.cuda())
            scope = f"{lo}-{hi}"
            summary = summaries.setdefault(scope, {})
            for label, z in arms.items():
                values = []
                for i, batch in enumerate(z.split(16)):
                    hard = decode(batch).harden(model.spec).to("cpu")
                    graphs = zip(hard.atoms, hard.charges, hard.bonds, strict=True)
                    for j, labels in enumerate(graphs):
                        data = score(tuple(t.numpy() for t in labels), model.spec)
                        data["target_bin"] = lo <= data["atoms"] <= hi
                        index = i * 16 + j
                        src = anchors[index]
                        values.append((data, src))
                        row = {
                            "bin": scope,
                            "arm": label,
                            "index": index,
                            "anchor": src,
                            "result": data,
                        }
                        print(json.dumps(row, separators=(",", ":")), file=stream)
                summary[label] = counts_for(values, known)
            print(scope, json.dumps(summary), flush=True)
    write_json(args.output / "size_prior.json", summaries)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--assets", type=Path, required=True)
    p.add_argument("--cohorts", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--seed", type=int, default=26121823)
    p.add_argument("--per-bin", type=int, default=2048)
    p.add_argument("--points", type=int, default=2048)
    p.add_argument("--head", choices=("degree", "motifs"), default="degree")
    main(p.parse_args())

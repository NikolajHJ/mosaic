"""Train local consistency on sensitive directions with a frozen center teacher."""

import argparse
from pathlib import Path
import time

import torch
from rdkit import rdBase
from torch.nn import functional as F

from experiments.vae.relaxed_consistency_pilot import Validation, score
from experiments.vae.relaxed_local_geometry import (
    decode_batches, encoded_centers, graph_batch, maxima, output_row, read_json, soft_changes,
)
from latentmol.evaluation.evaluate import load_model
from latentmol.experiments import file_sha256, write_json
from latentmol.training.occupancy_monitor import _inspect


def top_change_loss(changes, tolerance):
    return sum(F.relu(x.topk(min(4, x.shape[-1]), dim=-1).values - tolerance).square().mean()
               for x in changes.values())


@torch.no_grad()
def sampling_bank(model, seed, device):
    generator = torch.Generator().manual_seed(seed)
    prior = torch.randn(160, model.config.latent, generator=generator).to(device)
    reference = decode_batches(model, prior)
    with rdBase.BlockLogs():
        good = [i for i, row in enumerate(_inspect(reference.harden(model.spec), model.spec)) if row.smiles]
    prior, reference = prior[good], output_row(reference, good)
    directions = F.normalize(torch.randn(len(prior), 4, prior.shape[-1], generator=generator), dim=-1)
    candidates = prior[:, None, :] + .15 * directions.to(device)
    neighbor = decode_batches(model, candidates.flatten(0, 1))
    reference_rows = torch.arange(len(prior), device=device).repeat_interleave(4)
    distance = maxima(soft_changes(output_row(reference, reference_rows), neighbor)).amax(-1).view(len(prior), 4)
    strongest = directions[torch.arange(len(prior)), distance.argmax(-1).cpu()].to(device)
    order = torch.argsort(distance.amax(-1), descending=True)
    if len(order) < 48:
        raise ValueError("Insufficient valid centers for the targeted panel")
    return prior, reference, strongest, order[:len(order)//2]


def train(args):
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model, _ = load_model(args.checkpoint, args.device)
    model.eval()
    args.output.mkdir(exist_ok=False)
    dataset = file_sha256(args.heldout)
    smiles = [r[2] for r in read_json(args.heldout)["rows"]]
    validation = Validation(graph_batch(smiles, model.spec), smiles, dataset)
    points, teacher, direction, targets = sampling_bank(model, 662701, args.device)
    center_set = dict(
        prior=torch.randn(64, model.config.latent, generator=torch.Generator().manual_seed(628112)).to(args.device),
        encoded=encoded_centers(model, smiles[256:320]),
    )
    cases = [x for x in read_json(args.cases)["intervals"] if x["group"] == "uniform"]
    a = torch.tensor([x["left"] for x in cases], device=args.device)
    b = torch.tensor([x["right"] for x in cases], device=args.device)
    retain = (a - b).norm(dim=-1) <= .10
    trajectories = (a[retain], b[retain])
    result = dict(checkpoint=file_sha256(args.checkpoint), train_centers=len(points), updates=args.updates)
    result["parent"] = score(model, validation, center_set, trajectories, args.output / "parent")

    optimizer = torch.optim.AdamW(model.decoder.parameters(), lr=2e-5, weight_decay=0.)
    rng = torch.Generator().manual_seed(662702)
    started = time.monotonic()
    for step in range(args.updates):
        chosen = targets[torch.randint(len(targets), (2,), generator=rng).to(targets.device)]
        reference_ids = torch.randint(len(points), (2,), generator=rng).to(targets.device)
        references = torch.cat([chosen, reference_ids])
        delta = .15 * direction[chosen]
        z = points[chosen]
        pred = model.decode(torch.cat([points[references], z + delta, z - delta]))
        anchor = soft_changes(output_row(teacher, references), output_row(pred, slice(0, 4)))
        local = soft_changes(output_row(teacher, chosen.repeat(2)), output_row(pred, slice(4, None)))
        loss = 4 * top_change_loss(anchor, 0.0) + top_change_loss(local, .035)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.decoder.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
        if (step + 1) % 16 == 0:
            print("distillation", step + 1, float(loss.detach()), flush=True)
    result["seconds_per_update"] = (time.monotonic() - started) / args.updates
    result["distilled"] = score(model, validation, center_set, trajectories, args.output / "distilled")
    write_json(args.output / "pilot.json", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "heldout", "cases", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--updates", type=int, default=48)
    parser.add_argument("--device", default="cuda")
    train(parser.parse_args())

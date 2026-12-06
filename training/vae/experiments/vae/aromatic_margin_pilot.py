"""Run one reduced, isolated 64-update aromatic-margin comparison arm from saved panels."""

import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean
import time

import torch

from experiments.vae.aromatic_margin import MarginProtocol
from experiments.vae.attention_next_leg import PILOT_RECIPE, inherited_config
from latentmol.chemistry import encode_smiles
from latentmol.datasets.data import collate_graphs
from latentmol.evaluation.evaluate import load_model
from latentmol.experiments import write_json
from latentmol.sampling import sample_hard_graph
from latentmol.training.occupancy_monitor import _inspect, _motif_panel
from latentmol.training.projected_continuation import _student, projected_update


SEED = 2026112619


def graphs(smiles, spec):
    rows = []
    for s in smiles:
        g = encode_smiles(s, spec)
        rows.append(
            dict(
                atoms=torch.tensor(g["atom_types"]).long(),
                charges=torch.tensor(g["charges"]).long(),
                bonds=torch.tensor(g["bond_types"]).long(),
            )
        )
    return collate_graphs(rows)


@torch.inference_mode()
def evaluate(net, validation, targets, panel_seed, points, output):
    net.eval()
    generator = torch.Generator(device="cuda").manual_seed(panel_seed + 1)
    prior = torch.randn(points, net.config.latent, generator=torch.Generator().manual_seed(panel_seed))
    argmax, categorical, reconstruction = [], [], []
    for chunk in prior.split(16):
        out = net.decode(chunk.cuda())
        argmax.extend(x.smiles for x in _inspect(out.harden(net.spec), net.spec))
        categorical.extend(
            x.smiles for x in _inspect(sample_hard_graph(out, net.spec, generator=generator), net.spec)
        )
    for batch in validation:
        mu, _ = net.encoder(batch, from_canonical_cache=True)
        reconstruction.extend(x.smiles for x in _inspect(net.decode(mu).harden(net.spec), net.spec))
    write_json(
        output / f"draws-{panel_seed}.json",
        dict(argmax=argmax, categorical=categorical, reconstruction=reconstruction),
    )
    return dict(
        argmax=_motif_panel(argmax, count_distinct_motifs=True, monitor_ring_sizes=True),
        categorical=_motif_panel(categorical, count_distinct_motifs=True, monitor_ring_sizes=True),
        exact=sum(a == b for a, b in zip(reconstruction, targets, strict=True)),
        reconstructed_valid=sum(s is not None for s in reconstruction),
        reconstruction_n=len(targets),
    )


def run(args):
    torch.set_num_threads(2)
    if hashlib.sha256(args.checkpoint.read_bytes()).hexdigest() != args.sha256:
        raise ValueError("Checkpoint digest mismatch")
    args.output.mkdir(parents=True, exist_ok=False)
    parent, resume = load_model(args.checkpoint, "cpu")
    predecessor = torch.load(args.predecessor, map_location="cpu", weights_only=True)
    recipe = json.loads(PILOT_RECIPE.read_text())
    base = PILOT_RECIPE.with_name(recipe["source_recipe"])
    source = json.loads(base.read_text())
    cfg = inherited_config(base, recipe, source, predecessor, json.loads(args.fork.read_text()))
    cfg["functional_groups"] = dict(cfg["functional_groups"], draws=16, score_draws=32)
    reference, _ = load_model(args.reference, "cuda")
    reference.requires_grad_(False).eval()
    targets = [r[2] for r in json.loads(args.validation.read_text())["rows"]]
    heldout = set(targets)
    training = json.loads(args.train.read_text())
    if training["split"] != "train" or len(targets) < 512:
        raise ValueError("Need the training panel and 512 held-out validation molecules")
    train = graphs([r[2] for r in training["rows"] if r[2] not in heldout], parent.spec)
    targets = targets[:512]
    val = [graphs(targets[i : i + 16], parent.spec).to("cuda") for i in range(0, len(targets), 16)]
    protocol = None
    if args.arm != "control":
        protocol = MarginProtocol(parent.cuda().eval())
        write_json(args.output / "bank.json", protocol.audit)
        parent.cpu()
        torch.cuda.empty_cache()
    net, opt, training_cfg, gens = _student(
        parent,
        predecessor,
        None,
        32,
        "cuda",
        resume,
        count=3,
        seed=source["extension_seed"],
        atom_order=source["atom_order"],
    )
    torch.manual_seed(SEED)
    seq = torch.Generator().manual_seed(SEED + 2)
    times = []
    sites = inspected = 0
    with (args.output / f"local-{args.arm}.jsonl").open("x") as log:
        for step in range(64):
            idx = torch.randint(len(train.atoms), (32,), generator=seq)
            batch = type(train)(*(getattr(train, k)[idx] for k in ("atoms", "charges", "bonds")))
            t0 = time.perf_counter()
            extra = protocol.auxiliary(args.arm, net, step) if protocol else None
            metrics = projected_update(
                cfg,
                net,
                reference,
                opt,
                batch,
                training_cfg,
                None,
                None,
                gens,
                resume["continuation"]["updates"] + step,
                48,
                16,
                auxiliary_before_clip=extra,
            )
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - t0
            log.write(json.dumps(dict(step=step + 1, seconds=elapsed, **metrics), allow_nan=False) + "\n")
            log.flush()
            sites += metrics.get("auxiliary", {}).get("sites", 0)
            inspected += metrics.get("auxiliary", {}).get("inspected", 0)
            if step >= 8:
                times.append(elapsed)
    torch.save(net.state_dict(), args.output / "weights.pt")
    panels = {
        str(s): evaluate(net, val, targets, s, n, args.output) for s, n in ((SEED, 1024), (2026112691, 4096))
    }
    write_json(
        args.output / "summary.json",
        dict(
            checkpoint=resume["continuation"]["updates"],
            arm=args.arm,
            steps=64,
            sites=sites,
            inspected=inspected,
            seconds_per_update=mean(times),
            panels=panels,
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "predecessor", "fork", "reference", "train", "validation", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--arm", choices=("control", "margin", "margin_head"), required=True)
    run(parser.parse_args())

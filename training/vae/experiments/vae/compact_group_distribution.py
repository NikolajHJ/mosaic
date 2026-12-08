"""Compare existing Gaussian starts with priors fitted to compact encodings."""

import argparse
import gzip
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from types import SimpleNamespace

import torch
from experiments.vae.compact_aromatic_common import (
    _panel,
    add_common_arguments,
    matched_generation,
    prepare_experiment,
    random_points,
)
from experiments.vae.compact_learned_ring import predictions
from experiments.vae.reconstruction_fit import take_cohort
from experiments.vae.reconstruction_study import packed
from latentmol.experiments import file_sha256, write_json
from latentmol.models.learned_group import GroupScorer
from latentmol.models.prior_transport import PriorTransport
from rdkit import Chem, rdBase
from torch.nn import functional as F

GROUPS = {
    "amide": "[CX3](=[OX1])-[NX3,NX4+]",
    "ester": "[CX3;H1,$([C]-[#6])](=[OX1])-[OX2;H0]-[#6;!$([#6]=[O,S,N])]",
    "carboxyl": "[CX3;H1,$([C]-[#6])](=[OX1])-[OX2H1,OX1-]",
    "amine": "[N;X3,X4;H0,H1,H2,H3;!$([N+;H0]);!$(N-[C,S,P]=[O,N,S]);!$(N-[N,O,F,Cl,Br,I]);!$(N=*);!$(N#*);+0,+1]-[#6]",
    "sulfonamide": "[SX4](=[OX1])(=[OX1])-[NX3]",
    "nitrile": "[CX2](#[NX1])-[#6]",
    "heteroaromatic_atom": "[a;!#6]",
}


def group_report(path, training_rows, *, queries=None):
    """Count all attempts by size and compare against real graphs and the fit bank."""
    patterns = GROUPS if queries is None else queries
    queries = {k: Chem.MolFromSmarts(x) for k, x in patterns.items()}
    seen = {r["smiles"] for r in training_rows}
    out = defaultdict(Counter)
    sizes = defaultdict(Counter)
    target_hits = defaultdict(Counter)
    with rdBase.BlockLogs(), gzip.open(path, "rt") as source:
        for line in source:
            row = json.loads(line)
            target = Chem.MolFromSmiles(row["target"]) if row["target"] else None
            expected = (
                {k: target.HasSubstructMatch(q) for k, q in queries.items()}
                if target is not None
                else {}
            )
            for name, result in row["outputs"].items():
                smiles = result["smiles"]
                mol = Chem.MolFromSmiles(smiles) if smiles else None
                entry = Counter(
                    draws=1,
                    atoms_sum=result["atoms"],
                    aromatic=result["rings"] > 0,
                    fit_bank_repeats=smiles in seen,
                    readable=mol is not None,
                )
                if mol is not None:
                    for label, query in queries.items():
                        entry[label] += mol.HasSubstructMatch(query)
                out[name].update(entry)
                sizes[f"{name}/{result['atoms']}"].update(entry)
                for label, present in expected.items():
                    if present:
                        target_hits[name][f"{label}/expected"] += 1
                        target_hits[name][f"{label}/recovered"] += bool(entry[label])
    write_json(
        path.with_name(path.name.removesuffix(".jsonl.gz") + "-groups-by-size.json"),
        {"counts": sizes, "target_recovery": target_hits},
    )
    return out


def load_readout(args, exp):
    """Restore the locked aromatic comparator and keep identical arms on all starts."""
    if file_sha256(args.head) != args.head_sha:
        raise ValueError("Wrong learned head weights")
    state = torch.load(args.head, map_location="cpu", weights_only=True)
    net = GroupScorer(
        exp.model.compact.spec, state["width"], state["rounds"], state["enriched"]
    ).to(exp.device)
    net.load_state_dict(state["head"])
    net.eval().requires_grad_(False)
    arm = next(iter(state["arms"]))
    options = SimpleNamespace(
        beam=state["beam"], max_size=state["max_size"], audit_tail=False
    )
    decode = predictions(options, exp, net, None, {arm: state["arms"][arm]}, None)

    def run(z, prepared):
        return decode(z, prepared)[arm]

    return run


@torch.no_grad()
def encode_rows(rows, model, batch, device):
    posterior = [
        model.encode_canonical(packed(rows[i : i + batch], model.spec, device))
        for i in range(0, len(rows), batch)
    ]
    return tuple(torch.cat(x) for x in zip(*posterior, strict=True))


def fit_flow(args, center, sigma):
    rng = torch.Generator(device=center.device).manual_seed(args.seed + 22)
    posterior = center + sigma * torch.randn(
        center.shape, device=center.device, generator=rng
    )
    prior = PriorTransport(center.shape[-1], layers=args.layers, hidden_dim=128).to(
        center.device
    )
    prior.fit_gaussian(posterior, ridge=1e-4)
    if args.layers:
        opt = torch.optim.AdamW(prior.parameters(), lr=5e-4, weight_decay=1e-3)
        for i in range(args.steps):
            ids = torch.randint(
                len(center), (256,), generator=rng, device=center.device
            )
            values = center[ids] + sigma[ids] * torch.randn(
                center[ids].shape, generator=rng, device=center.device
            )
            loss = -prior.log_prob(values).mean() / center.shape[-1]
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                prior.parameters(), 1, error_if_nonfinite=True
            )
            opt.step()
            if i == 0 or (i + 1) % 500 == 0:
                print("prior-fit", i + 1, float(loss.detach()), flush=True)
    return prior.eval()


def main(args):
    if args.steps < 1 or args.train_rows < 32 or args.jitter <= 0:
        raise ValueError("Invalid training budget or jitter")
    exp = prepare_experiment(args)
    if args.smoke:
        return
    torch.manual_seed(args.seed)
    decoder = exp.model.compact
    readout = load_readout(args, exp)
    width = decoder.decoder.slot_coordinates
    rows = json.loads((args.cohorts / "train.json").read_text())
    if rows["source"] != "train":
        raise ValueError("Prior fitting requires the training split")
    rows = [r for r in rows["rows"] if args.min_atoms <= r["atoms"] <= args.max_atoms]
    random.Random(args.seed + 5).shuffle(rows)
    rows = rows[: args.train_rows]
    if len(rows) < 32:
        raise ValueError("Insufficient training examples in range")
    centers, lv = encode_rows(rows, decoder, args.batch, exp.device)
    centers, sigma = centers[:, :width], (lv[:, :width] * 0.5).exp()
    prior = fit_flow(args, centers, sigma)
    torch.save(prior.state_dict(), args.output / "fitted-prior.pt")
    width_pad = decoder.latent_dim - width

    def decode(z):
        prepared = exp.model.prepare(z)
        return readout(z, prepared)

    def generation(z, prepared):
        noise = z[:, :width]
        gaussian = noise @ prior.cholesky.T + prior.mean
        # A normal CDF is uniform. Use a reserved Gaussian coordinate for anchor choice.
        index = (
            (torch.special.ndtr(z[:, width]) * len(centers))
            .long()
            .clamp_max(len(centers) - 1)
        )
        return {
            "joint": exp.joint(prepared),
            "gaussian": readout(z, prepared),
            "moment-fit": decode(F.pad(gaussian, (0, width_pad))),
            "learned-prior": decode(F.pad(prior(noise), (0, width_pad))),
            **{
                f"posterior-mixture-{jitter:g}": decode(
                    F.pad(
                        centers[index] + jitter * sigma[index] * noise, (0, width_pad)
                    )
                )
                for jitter in dict.fromkeys((args.jitter, *args.extra_jitter))
            },
        }

    test = take_cohort(
        args.cohorts / "test.json", args.test_limit, args.seed + 11, "test"
    )
    test_mean, test_lv = encode_rows(test, decoder, args.batch, exp.device)
    test_draw = test_mean + (test_lv * 0.5).exp() * random_points(
        len(test), args.seed + 600
    ).to(test_mean)
    for sub, codes in (("posterior-mean", test_mean), ("posterior-sample", test_draw)):

        def latents(batch, index, codes=codes):
            return codes[index : index + len(batch)]

        def predict(z, prepared, sub=sub):
            return {sub: readout(z, prepared)}

        _panel(args, exp, test, sub, latents, predict)
    matched_generation(args, exp, args.screen, 701, "prior-screen", generation)
    for sub in ("posterior-mean", "posterior-sample", "prior-screen"):
        counts = group_report(args.output / (sub + ".jsonl.gz"), rows)
        write_json(args.output / (sub + "-groups.json"), counts)
        print(sub + "-groups", {k: dict(v) for k, v in counts.items()}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_arguments(parser)
    parser.add_argument("--head", required=True, type=Path)
    parser.add_argument("--head-sha", required=True)
    parser.add_argument("--train-rows", type=int, default=6144)
    parser.add_argument("--min-atoms", type=int, default=16)
    parser.add_argument("--max-atoms", type=int, default=28)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--jitter", type=float, default=1.5)
    parser.add_argument("--extra-jitter", type=float, nargs="+", default=())
    main(parser.parse_args())

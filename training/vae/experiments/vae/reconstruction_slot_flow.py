"""Fit an invertible prior around frozen compact slot codes on CPU."""

import argparse
import json
from pathlib import Path

import torch
from experiments.vae.reconstruction_fit import take_cohort
from experiments.vae.reconstruction_slot_latent import load_slot_checkpoint
from experiments.vae.reconstruction_slot_prior import evaluate
from experiments.vae.reconstruction_study import packed
from latentmol.experiments import file_sha256, write_json
from latentmol.representation import GraphSpec
from torch import nn


class Coupling(nn.Module):
    """Split features into a fixed and an invertibly transformed subset."""

    def __init__(self, perm, hidden):
        super().__init__()
        self.register_buffer("perm", perm)
        self.register_buffer("unperm", perm.argsort())
        half = len(perm) // 2
        self.params = nn.Sequential(
            nn.Linear(half, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, 2 * half),
        )
        nn.init.zeros_(self.params[-1].weight)
        nn.init.zeros_(self.params[-1].bias)

    def forward(self, x, *, inverse=False):
        left, right = x[:, self.perm].chunk(2, dim=-1)
        shift, logscale = self.params(left).chunk(2, dim=-1)
        logscale = logscale.tanh() * 1.5
        if inverse:
            right = (right - shift) * torch.exp(-logscale)
            logscale = -logscale
        else:
            right = right * torch.exp(logscale) + shift
        return torch.cat((left, right), dim=-1)[:, self.unperm], logscale.sum(-1)


class SlotFlow(nn.Module):
    """Map a standard Gaussian to the encoded graph coordinates."""

    def __init__(self, points, layers, hidden, rng):
        super().__init__()
        self.register_buffer("mean", points.mean(0))
        self.register_buffer("std", points.std(0).clamp_min(0.05))
        self.layers = nn.ModuleList(
            Coupling(torch.randperm(points.size(-1), generator=rng), hidden)
            for _ in range(layers)
        )

    def decode(self, noise):
        x = noise
        for layer in self.layers:
            x, _ = layer(x)
        return x * self.std + self.mean

    def encode(self, points):
        x = (points - self.mean) / self.std
        logdet = -self.std.log().sum()
        for layer in reversed(self.layers):
            x, update = layer(x, inverse=True)
            logdet = logdet + update
        return x, logdet

    def nll_per_coordinate(self, points):
        """Negative log likelihood up to the fixed normalizing constant."""
        noise, logdet = self.encode(points)
        return (0.5 * noise.square().sum(-1) - logdet).mean() / noise.shape[-1]


@torch.no_grad()
def codes(slot, rows):
    return torch.cat(
        [
            slot.encode(packed(rows[start : start + 64], slot.spec, "cpu"))[0].flatten(
                1
            )
            for start in range(0, len(rows), 64)
        ]
    )


def main(args):
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    rng = torch.Generator().manual_seed(args.seed + 11)
    slot = load_slot_checkpoint(args.slot, GraphSpec(), "cpu")
    train = take_cohort(args.train, args.fit_per_bin, args.seed + 5, "train")
    val = take_cohort(args.val, args.val_per_bin, args.seed + 7, "val")
    source, witness = codes(slot, train), codes(slot, val)
    if source.shape[1] % 2:
        raise ValueError("Affine coupling requires an even slot width after flattening")
    sigma = slot.logvar.detach().clamp(-8, 2).mul(0.5).exp().repeat(slot.spec.max_nodes)
    flow = SlotFlow(source, args.layers, args.hidden, rng)
    opt = torch.optim.AdamW(flow.parameters(), lr=args.lr, weight_decay=1e-4)
    args.output.mkdir(exist_ok=False)
    fixed_noise = torch.randn(witness.shape, generator=rng)
    witness = witness + args.noise_scale * sigma * fixed_noise
    history = []
    best = None
    for step in range(1, args.steps + 1):
        indices = torch.randint(len(source), (args.batch,), generator=rng)
        mean = source[indices]
        noise = torch.randn(mean.shape, generator=rng)
        loss = flow.nll_per_coordinate(mean + args.noise_scale * sigma * noise)
        opt.zero_grad(set_to_none=True)
        if not loss.isfinite():
            raise FloatingPointError(f"Non-finite flow loss at step {step}")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(flow.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        if step == 1 or step % 500 == 0 or step == args.steps:
            with torch.no_grad():
                row = [step, float(loss), float(flow.nll_per_coordinate(witness))]
            print(*row, flush=True)
            history.append(row)
            if args.keep_best and (best is None or row[2] < best[0][2]):
                best = (
                    row,
                    {k: v.detach().clone() for k, v in flow.state_dict().items()},
                )
    if best is not None:
        flow.load_state_dict(best[1])
    with torch.no_grad():
        flow.eval()
        latent, _ = flow.encode(witness)
        check = flow.decode(latent)
        torch.testing.assert_close(check, witness, atol=1e-3, rtol=1e-3)
        key = {r["smiles"] for r in json.loads(args.train.read_text())["rows"]}
        noise = torch.randn((args.draws, source.shape[-1]), generator=rng)
        result = {
            "standard": evaluate(slot, noise, key),
            "transformed": evaluate(slot, flow.decode(noise), key),
        }
        write_json(
            args.output / "summary.json",
            {
                "history_step_training_heldout_nll": history,
                "selected_step": best[0][0] if best is not None else args.steps,
                "roundtrip_max_abs": float((check - witness).abs().max()),
                "slot_sha256": file_sha256(args.slot),
                "fit_points": len(train),
                "validation_points": len(val),
                "seed": args.seed,
                "results": result,
            },
        )
        torch.save(flow.state_dict(), args.output / "flow.pt")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("slot", "train", "val", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--seed", type=int, default=26123183)
    p.add_argument("--fit-per-bin", type=int, default=4096)
    p.add_argument("--val-per-bin", type=int, default=256)
    p.add_argument("--draws", type=int, default=4096)
    p.add_argument("--steps", type=int, default=6000)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--layers", type=int, default=8)
    p.add_argument("--hidden", type=int, default=256)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--lr", type=float, default=0.0007)
    p.add_argument("--noise-scale", type=float, default=0.5)
    p.add_argument(
        "--keep-best",
        action="store_true",
        help="Select weights by held-out density loss",
    )
    main(p.parse_args())

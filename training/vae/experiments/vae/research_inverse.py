"""How much generated-graph information can a fixed decoder recover from its encoded mean?"""

from collections import Counter

import torch
from experiments.vae.research_panel import entry, models, write_json
from experiments.vae.research_sequence import assemble, extra
from latentmol.representation import HardGraphBatch
from latentmol.training.generated_roundtrip import canonical_generated_parents
from latentmol.training.occupancy_monitor import _inspect
from torch.nn import functional as F


def label_cost(x, label, mask):
    pick = F.one_hot(label, x.size(-1)).bool()
    true = x.gather(-1, label.unsqueeze(-1)).squeeze(-1)
    best = x.masked_fill(pick, -torch.inf).amax(-1)
    return ((0.2 + best - true).relu() * mask).flatten(1).sum(-1)


def objective(x, hard):
    live = hard.atoms != 0
    pair = (live[:, :, None] & live[:, None, :]).triu(1)
    return (
        label_cost(x.atoms, hard.atoms, torch.ones_like(live))
        + label_cost(x.charges, hard.charges, live)
        + label_cost(x.symmetric_bond_logits, hard.bonds, pair)
    ) / live.sum(-1).clamp_min(1)


def recover(model, tail, target, smiles, counts):
    with torch.no_grad():
        mu, _ = model.encoder(target, from_canonical_cache=True)
    z = mu.clone().requires_grad_(True)
    opt = torch.optim.Adam([z], lr=0.025)
    for i in range(33):
        y = tail(model.decode(z))
        if i in (0, 4, 16, 32):
            with torch.no_grad():
                hard = y.harden(model.spec)
                rows = _inspect(hard, model.spec)
                at = counts.setdefault(str(i), Counter())
                at["points"] += len(rows)
                at["exact"] += sum(v.smiles == t for v, t in zip(rows, smiles))
                at["valid"] += sum(v.smiles is not None for v in rows)
                at["extra"] += int(
                    ((hard.bonds != 0) & (target.bonds == 0)).triu(1).sum()
                )
                at["missing"] += int(
                    ((hard.bonds == 0) & (target.bonds != 0)).triu(1).sum()
                )
        if i == 32:
            break
        opt.zero_grad(set_to_none=True)
        objective(y, target).sum().backward()
        if not z.grad.isfinite().all():
            raise FloatingPointError("Refinement")
        z.grad.div_(z.grad.norm(dim=1, keepdim=True).clamp_min(1))
        opt.step()


def main(args, cfg):
    model, head = models(cfg)
    tail = assemble(args, model, head)
    gen = torch.Generator().manual_seed(args.seed)
    draws = torch.randn(args.count, model.config.latent, generator=gen).cuda()
    result = {"prior": args.count, "canonical": {}, "emitted": {}}
    for z in draws.split(8):
        with torch.no_grad():
            raw = tail(model.decode(z)).harden(model.spec)
            canonical, stats = canonical_generated_parents(
                raw, model.spec, include_smiles=True
            )
            if canonical is None:
                continue
            ix = stats["rows"]
            emitted = HardGraphBatch(raw.atoms[ix], raw.charges[ix], raw.bonds[ix])
        recover(model, tail, canonical, stats["smiles"], result["canonical"])
        recover(model, tail, emitted, stats["smiles"], result["emitted"])
        print(result["canonical"]["32"], flush=True)
    write_json(args.output / "inverse.json", result)


if __name__ == "__main__":
    entry(main, extra)

"""Matched single-decoder refinement on residual failures. No test set used."""

import random
from collections import Counter
from pathlib import Path

import torch
from experiments.vae.research_panel import (
    CORRECTION,
    BalancedSparseCorpus,
    collate_graphs,
    entry,
    evaluate,
    finite,
    models,
    score,
    write_json,
)
from latentmol.chemistry import inspect_graph
from latentmol.guidance.verified_validity import repair_target
from latentmol.models.bond_attention_correction import correction_loss
from latentmol.models.local_bond_adapter import LocalBondAdapter
from latentmol.models.path_bond_head import PathBondHead
from torch.nn import functional as F


@torch.no_grad()
def bank(
    model, head, cfg, out, seed, n, *, transform=None, context=None, normalize=None
):
    """Retain raw generated graphs or a verified complete bond repair.

    Training molecules supervise only protection of *already exact*
    reconstructions, never the wrong slot order. Prior categories are
    sampled by stratum, including a dedicated aromatic stratum.
    """
    gen = torch.Generator().manual_seed(seed)
    z = torch.randn(n, model.config.latent, generator=gen)
    if transform is not None:
        if not context:
            raise ValueError("Record the prior and teacher identity for a custom bank")
        z = transform(z)
    groups = {k: [] for k in ("aromatic", "amide", "valid", "repair", "real")}
    counts = Counter()
    spec = model.spec

    def collect(latent, targets=None):
        raw = head(model.decode(latent.cuda()))
        finite(None, None, raw)
        hard = raw.harden(spec).to("cpu")
        bond = raw.symmetric_bond_logits.cpu()
        for i in range(len(latent)):
            labels = a, c, b = [
                x[i].numpy() for x in (hard.atoms, hard.charges, hard.bonds)
            ]
            target = b.copy()
            r = inspect_graph(*labels, spec)
            if targets is not None:
                if r.smiles != targets[i]:
                    continue
                group = "real"
            elif not r.smiles:
                key = r.detail or r.failure_reason
                counts[key] += 1
                _, edits, family = repair_target(
                    a, c, b, bond[i].numpy(), spec, "joint", observed=r
                )
                if not edits:
                    continue
                gaps = []
                for j, k, t in edits:
                    target[j, k] = target[k, j] = t
                    gaps.append(float(bond[i, j, k, int(b[j, k])] - bond[i, j, k, t]))
                recovered = score((a, c, target), spec)
                if recovered["smiles"] is None:
                    raise ValueError("Unverified teacher")
                if not recovered["readable"]:
                    continue
                counts["verified_" + key] += 1
                counts["family_" + str(family)] += 1
                counts["max_gap_above_8"] += int(max(gaps) > 8)
                counts["repaired_aromatic"] += int(recovered["rings"] > 0)
                group = "repair"
            else:
                # Classify without a second RDKit round-trip for ordinary draws.
                from latentmol.guidance.motif_completion import AMIDE
                from rdkit import Chem, rdBase
                from rdkit.Chem.rdMolDescriptors import CalcNumAromaticRings

                with rdBase.BlockLogs():
                    mol = Chem.MolFromSmiles(r.smiles)
                if mol is None:
                    continue
                group = (
                    "aromatic"
                    if CalcNumAromaticRings(mol)
                    else "amide"
                    if mol.HasSubstructMatch(AMIDE)
                    else "valid"
                )
            if normalize is not None and targets is None:
                normalized = normalize(a, c, target, spec)
                if normalized is not None:
                    counts["normalized_" + group] += 1
                    target = normalized
                    group = "repair"
            if group != "repair" and len(groups[group]) >= 4096:
                continue
            groups[group].append(
                (
                    latent[i].cpu().clone(),
                    torch.from_numpy(target).byte(),
                    torch.from_numpy(b.copy()).byte(),
                    torch.from_numpy(a.copy()).byte(),
                    torch.from_numpy(c.copy()).byte(),
                )
            )

    for batch in z.split(16):
        collect(batch)
    training = BalancedSparseCorpus(
        cfg["data"], expected_sha256=cfg["data_sha256"]
    ).split("train")
    indices = sorted(
        random.Random(seed + 1).sample(range(len(training)), min(n // 2, 2048))
    )
    for j in range(0, len(indices), 16):
        ix = indices[j : j + 16]
        batch = collate_graphs([training[r] for r in ix]).to("cuda")
        mu, _ = model.encoder(batch, from_canonical_cache=True)
        collect(mu, [training.smiles[r] for r in ix])
    payload = {
        "groups": groups,
        "seed": seed,
        "prior": n,
        "train_indices": indices,
        "correction": CORRECTION,
    }
    if context:
        payload["context"] = context
    if not all(groups.values()):
        raise ValueError("Empty supervision stratum")
    torch.save(payload, out / "bank.pt")
    info = {
        "prior": n,
        "groups": {k: len(v) for k, v in groups.items()},
        "counts": dict(counts),
    }
    print("bank", info, flush=True)
    write_json(out / "bank.json", info)
    return groups


def preserve_labels(base, scores, mask):
    label = base.argmax(-1)
    win = scores.gather(-1, label[..., None]).squeeze(-1)
    other = scores.masked_fill(
        F.one_hot(label, base.shape[-1]).bool(), -torch.inf
    ).amax(-1)
    top = base.topk(2, dim=-1).values
    keep = (0.5 * (top[..., 0] - top[..., 1])).clamp_max(0.25)
    return ((keep - win + other).relu() * mask).sum(-1).mean()


def block(model, head, name):
    if name == "path":
        layer = PathBondHead(model.spec).cuda()
        return layer, lambda z, ref: layer(ref)
    adapted = LocalBondAdapter(model, head, placement=name).eval()
    return adapted.local, lambda z, ref: adapted.decode(z)


def fit(args, model, head, groups):
    # All arms see the same inputs and targets on every update.
    rng = random.Random(args.seed + 3)
    batch = {"repair": 4, "aromatic": 2, "amide": 1, "valid": 5, "real": 4}
    arms = {}
    for name in args.arms:
        torch.manual_seed(args.seed + 4)
        layer, decode = block(model, head, name)
        optimizer = torch.optim.AdamW(
            layer.parameters(), lr=args.lr, weight_decay=0.0001
        )
        arms[name] = (layer, decode, optimizer)
    changes = 0
    for step in range(1, args.steps + 1):
        rows = [item for k, v in batch.items() for item in rng.choices(groups[k], k=v)]
        z, t, b, a, c = (torch.stack(tensors).cuda() for tensors in zip(*rows))
        with torch.no_grad():
            ref = head(model.decode(z))
            hard = ref.harden(model.spec)
            stable = (
                (hard.atoms == a).all(1)
                & (hard.charges == c).all(1)
                & (hard.bonds == b).flatten(1).all(1)
            )
            changes += int((~stable).sum())
            if not stable.all():
                # Do not train toward a stale target after a numerical tie flip.
                t[~stable] = hard.bonds[~stable].byte()
        for name, (layer, decode, opt) in arms.items():
            opt.zero_grad(set_to_none=True)
            y = decode(z, ref)
            if step == 1:
                torch.testing.assert_close(y.atoms, ref.atoms)
                torch.testing.assert_close(y.charges, ref.charges)
                torch.testing.assert_close(
                    y.symmetric_bond_logits, ref.symmetric_bond_logits
                )
            loss = correction_loss(ref, y, t.long())
            loss += preserve_labels(ref.atoms, y.atoms, torch.ones_like(a))
            loss += preserve_labels(ref.charges, y.charges, a != 0)
            if not torch.isfinite(loss):
                raise FloatingPointError(name)
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(
                layer.parameters(), 1.0, error_if_nonfinite=True
            )
            if step == 1 and norm <= 0:
                raise ValueError("Missing latent refinement gradient")
            opt.step()
            if step == 1 or step % 250 == 0 or step == args.steps:
                print(name, step, float(loss), float(norm), flush=True)
            if step == args.steps:
                torch.save(layer.state_dict(), args.output / (name + ".pt"))
    write_json(
        args.output / "training.json",
        {
            "steps": args.steps,
            "lr": args.lr,
            "parameters": {
                k: sum(p.numel() for p in v[0].parameters()) for k, v in arms.items()
            },
            "batch": batch,
            "stale_targets": changes,
        },
    )
    return {k: v[1] for k, v in arms.items()}


def main(args, cfg):
    model, head = models(cfg)
    if args.saved:
        arms = {}
        for k in args.arms:
            layer, decode = block(model, head, k)
            layer.load_state_dict(
                torch.load(args.saved / (k + ".pt"), weights_only=True)
            )
            arms[k] = decode
    else:
        if args.bank:
            payload = torch.load(args.bank, weights_only=True)
            assert payload["correction"] == CORRECTION
            groups = payload["groups"]
        else:
            groups = bank(model, head, cfg, args.output, args.seed, args.points)
        arms = fit(args, model, head, groups)

    def outputs(z, raw):
        ref = head(raw)
        yield "global", ref
        for k, decode in arms.items():
            yield k, decode(z, ref)

    for which in ("prior", "recon"):
        evaluate(cfg, model, outputs, args.output, args.count, args.seed + 1000, which)


def extra(p):
    p.add_argument("--lr", type=float, default=0.0003)
    p.add_argument("--steps", type=int, default=1500)
    p.add_argument("--points", type=int, default=32768)
    p.add_argument(
        "--arms",
        nargs="+",
        choices=("split", "late", "path"),
        default=["split", "late", "path"],
    )
    p.add_argument("--bank", type=Path)
    p.add_argument("--saved", type=Path)


if __name__ == "__main__":
    entry(main, extra)

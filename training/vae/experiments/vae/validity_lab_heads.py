"""Matched head trials on the same frozen decoder and training bank."""

from collections import Counter, defaultdict
import gzip
import json
import random

import numpy as np
import torch
from torch.nn.utils import parameters_to_vector, vector_to_parameters

from experiments.vae.validity_lab_audit import signature
from experiments.vae.frozen_correction import finite
from latentmol.chemistry import inspect_graph
from latentmol.experiments import write_json
from latentmol.guidance.joint_bond_repair import _apply
from latentmol.guidance.validity_lab import (
    SharedBondCorrection,
    anchor_gradients,
    safe_delta,
    whole_target_loss,
)
from latentmol.models.bond_attention_correction import BondCorrection
from latentmol.representation import DecoderOutput

HEADS = ("head", "scratchpad", "transition", "protected", "alternatives", "corrupt")


def edge_key(a, c, i, j, label):
    ends = sorted(((int(a[i]), int(c[i])), (int(a[j]), int(c[j]))))
    return (*ends, int(label))


def corruptions(valid, donors, spec, limit=4096):
    """Transplant observed competing logits into matched valid edges.

    Match element/charge at both ends and the intended bond label. Keep
    only induced native failures; the receiver's whole graph is the target.
    """
    rng = random.Random(26120624)
    samples, counts = [], Counter()
    for features, targets, _ in valid:
        atoms, charges, logits = features
        a, c = atoms.argmax(-1).numpy(), charges.argmax(-1).numpy()
        b = targets[0].numpy()
        # Probe existing and absent pairs separately to avoid NO_BOND dominance.
        ii, jj = np.where(np.triu((a[:, None] != 0) & (a[None, :] != 0), 1))
        positive, absent = [], []
        for i, j in zip(ii.tolist(), jj.tolist()):
            (positive if b[i, j] else absent).append((i, j))
        sites = rng.sample(positive, min(len(positive), 12)) + rng.sample(absent, min(len(absent), 12))
        rng.shuffle(sites)
        for i, j in sites:
            pool = donors.get(edge_key(a, c, i, j, b[i, j]))
            if not pool:
                continue
            bad = rng.choice(pool)
            trial = _apply(b, [(i, j, int(bad.argmax()))])
            observed = inspect_graph(a, c, trial, spec)
            if observed.smiles:
                continue
            shifted = logits.clone()
            shifted[i, j] = shifted[j, i] = bad
            samples.append(((atoms, charges, shifted), targets, False))
            counts[observed.detail or observed.failure_reason] += 1
            break
        if len(samples) >= limit:
            break
    return samples, counts


@torch.no_grad()
def materialize(model, path, arm):
    """Recreate proposals in host RAM. Refuse changed labels or stale targets."""
    device = next(model.parameters()).device
    z = torch.load(path / "latents.pt", map_location="cpu", weights_only=True)
    with gzip.open(path / "bank.jsonl.gz", "rt") as f:
        records = [json.loads(line) for line in f]
    if len(records) != len(z):
        raise ValueError("Inconsistent training bank")
    pools, donors = defaultdict(list), defaultdict(list)
    counts = Counter()
    for start in range(0, len(z), 16):
        zz = z[start : start + 16]
        padded = torch.cat((zz, zz[:1].expand(16 - len(zz), -1)))
        y = model.decode(padded.to(device))
        finite(None, None, y)
        hard = y.harden(model.spec).to("cpu")
        values = [x.cpu().float() for x in (y.atoms, y.charges, y.symmetric_bond_logits)]
        for k, r in enumerate(records[start : start + 16]):
            a, c, b = (t[k].numpy() for t in (hard.atoms, hard.charges, hard.bonds))
            if signature(a, c, b) != r["signature"]:
                raise ValueError("Changed frozen graph at " + str(r["index"]))
            features = tuple(t[k] for t in values)

            def targets(edits):
                labels = []
                for changes in edits:
                    trial = _apply(b, changes)
                    if not inspect_graph(a, c, trial, model.spec).smiles:
                        raise ValueError("Unverified bank target")
                    labels.append(torch.from_numpy(trial).to(torch.uint8))
                return labels

            if r["repairs"]:
                group = r["repairs"] if arm == "alternatives" else r["repairs"][:1]
                pools["repair"].append((features, targets(group), False))
                if arm == "corrupt":
                    for i, j, label in r["repairs"][0]:
                        donors[edge_key(a, c, i, j, label)].append(features[-1][i, j].clone())
            if r["transition"] and arm == "transition":
                pools["transition"].append((features, targets(r["transition"]), False))
            if not r["transition"] and not r["repairs"]:
                row = (features, [hard.bonds[k].to(torch.uint8)], r["aromatic"])
                pools["valid"].append(row)
                if r["aromatic"]:
                    pools["aromatic"].append(row)
    if arm == "corrupt":
        pools[arm], counts = corruptions(pools["valid"], donors, model.spec)
    return pools, dict(counts)


def stack(rows, device):
    raw = DecoderOutput(*(torch.stack([r[0][i] for r in rows]).to(device) for i in range(3)))
    length = max(len(r[1]) for r in rows)
    labels = torch.stack([torch.stack(t + [t[0]] * (length - len(t))) for _, t, _ in rows]).to(
        device, torch.long
    )
    aromatic = torch.tensor([r[2] for r in rows], device=device)
    return raw, labels, aromatic


def make_head(spec, arm):
    return (SharedBondCorrection if arm in ("scratchpad", "transition") else BondCorrection)(spec)


def fit_head(model, out, arm, screen, *, steps=3000):
    pools, counts = materialize(model, out.parent / "audit", arm)
    stats = dict(pools={k: len(v) for k, v in pools.items()}, synthetic_failures=counts)
    write_json(out / "training.json", stats)
    if arm in ("transition", "corrupt") and not pools[arm]:
        write_json(out / "inconclusive.json", dict(reason="No eligible examples", **stats))
        return False
    device = next(model.parameters()).device
    torch.manual_seed(26120621)
    head = make_head(model.spec, arm).to(device)
    params = list(head.parameters())
    model.decoder = torch.nn.Sequential(model.decoder, head).eval()
    opt = torch.optim.AdamW(params, lr=0.001, weight_decay=0.0001)
    rng = random.Random(26120622)
    aux = random.Random(26120623)
    projected = 0
    for step in range(1, steps + 1):
        rows = rng.choices(pools["repair"], k=8) + rng.choices(pools["valid"], k=24)
        if arm in ("transition", "corrupt"):
            rows[:4] = aux.choices(pools[arm], k=4)
        raw, t, _ = stack(rows, device)
        opt.zero_grad(set_to_none=True)
        loss = whole_target_loss(raw, head(raw), t)
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite repair loss")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        if arm == "protected":
            anchors = rows[8:] + aux.choices(pools["aromatic"] or pools["valid"], k=8)
            features, _, arom = stack(anchors, device)
            guards = anchor_gradients(features, head(features), arom, params)
            before = parameters_to_vector(params).detach().clone()
        opt.step()
        if arm == "protected":
            delta = parameters_to_vector(params).detach() - before
            safe = safe_delta(delta, guards)
            projected += int(not torch.equal(safe, delta))
            vector_to_parameters(before + safe, params)
        if step % 100 == 0:
            print(arm, step, loss.item(), projected, flush=True)
        if step in (500, 1500, steps):
            torch.save(head.state_dict(), out / f"head-{step}.pt")
            screen("step-" + str(step))
    write_json(
        out / "training.json",
        dict(
            stats, projected_updates=projected, steps=steps, head_parameters=sum(p.numel() for p in params)
        ),
    )
    return True

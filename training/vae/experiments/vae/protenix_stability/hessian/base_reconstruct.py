"""Can known bond/atom labels be recovered with a frozen encoder and decoder?"""

from collections import defaultdict
from pathlib import Path
import json
import os
import sys
import torch
from torch.nn.functional import cross_entropy
from latentmol.chemistry import encode_smiles, MoleculeRejected
from latentmol.representation import HardGraphBatch
from latentmol.evaluation.evaluate import load_model
from latentmol.design.latent_protenix import _model_identity
from .argmax_blend import read_state, decode, write_json, file_sha256
from .trajectory import _observe, check_model


def fit(model, group):
    hard = HardGraphBatch(
        *(
            torch.stack([torch.from_numpy(r[k]).long() for _, r in group])
            for k in ("atom_types", "charges", "bond_types")
        )
    )
    active = hard.atoms[0] != 0
    assert torch.all((hard.atoms != 0) == active)
    pairs = torch.triu(active[:, None] & active[None, :], diagonal=1)
    with torch.no_grad():
        mu, _ = model.encode(hard.to_relaxed(model.spec))
    z = mu.clone().requires_grad_(True)
    opt = torch.optim.Adam([z], lr=0.03)
    rows = [dict(id=i, target=r["smiles"], checks=[]) for i, r in group]
    for step in range(41):
        g = model.decode(z)
        terms = [
            (g.atoms[:, active, 1:], hard.atoms[:, active] - 1),
            (g.charges[:, active], hard.charges[:, active]),
            (g.symmetric_bond_logits[:, pairs], hard.bonds[:, pairs]),
        ]
        loss = (
            sum(cross_entropy(x.transpose(1, 2), y, reduction="none").sum(1) for x, y in terms)
            / active.sum()
        )
        if step in (0, 10, 40):
            for i, row in enumerate(rows):
                point = z[i].detach().numpy()
                graph = decode(model, active, point)
                obs = _observe(graph, None, active, model.spec)
                row["checks"].append(
                    dict(
                        step=step,
                        loss=float(loss.detach()[i]),
                        valid=obs["valid"],
                        smiles=obs["smiles"],
                        errors=[int((x[i].argmax(-1) != y[i]).sum()) for x, y in terms],
                        displacement=float((z[i] - mu[i]).norm().detach()),
                    )
                )
                if obs["valid"] and obs["smiles"] == row["target"]:
                    row["exact_z"] = point.tolist()
        if step < 40:
            opt.zero_grad()
            loss.sum().backward()
            opt.step()
    return rows


def run(out, checkpoint, manifest, panel):
    torch.set_num_threads(2)
    model, _ = load_model(checkpoint, "cpu")
    model.eval().requires_grad_(False)
    identity = _model_identity(model)
    digest = file_sha256(checkpoint)
    ref = read_state(out.parent / "20261204-base-gap-01" / "base-17" / "contract.json")
    assert digest == ref["checkpoint"] and identity == ref["vae"]
    dest = out / "reconstruction"
    dest.mkdir()
    groups = defaultdict(list)
    with (dest / "scores.jsonl").open("x") as f:
        for r in read_state(panel):
            try:
                groups[r["heavy"]].append((r["id"], encode_smiles(r["smiles"], model.spec)))
            except MoleculeRejected as exc:
                print(json.dumps(dict(id=r["id"], error=str(exc))), file=f)
        for group in groups.values():
            for i in range(0, len(group), 4):
                for row in fit(model, group[i : i + 4]):
                    print(json.dumps(row, allow_nan=False), file=f, flush=True)
    check_model(model, identity)
    write_json(
        dest / "finished.json",
        dict(
            job=os.environ["LSB_JOBID"],
            source=manifest,
            checkpoint=digest,
            panel=file_sha256(panel),
            steps=40,
            adam=0.03,
        ),
    )


if __name__ == "__main__":
    run(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], Path(sys.argv[4]))

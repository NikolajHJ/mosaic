"""Choose a terminal temperature using an off-argmax probability budget."""

import argparse
from pathlib import Path
import os
import torch
from latentmol.evaluation.evaluate import load_model
from .argmax_blend import decode, graph_id, read_state, write_json, file_sha256
from .trajectory import check_model
from .timed_benchmark import TimedProtenix
from .discrete_first import gradient


def choose(logits, budget):
    """Warmest T<=1 satisfying sum of marginal off-argmax masses <= budget."""
    values = [(u - u.max(dim=-1, keepdim=True).values).double() for u in logits]

    def mass(t):
        return float(sum((1 - 1 / (u / t).exp().sum(dim=-1)).sum() for u in values))

    lo, hi = 1e-6, 1.0
    if mass(lo) > budget:
        return None
    if mass(hi) <= budget:
        return hi
    for _ in range(32):
        mid = (lo + hi) / 2
        if mass(mid) <= budget:
            lo = mid
        else:
            hi = mid
    return lo


def run(args):
    torch.set_num_threads(4)
    plan = read_state(args.plan)
    assert file_sha256(args.plan) == args.plan_sha256
    assert file_sha256(args.checkpoint) == plan["checkpoint_sha256"]
    model, _ = load_model(args.checkpoint, "cpu")
    model.eval().requires_grad_(False)
    out = args.output
    ref = read_state(out / "paired-17/contract.json")
    check_model(model, ref["vae"])
    mask = torch.arange(model.spec.max_nodes) < 25
    pairs = torch.triu(mask[:, None] & mask[None, :], diagonal=1)
    config = read_state(Path("experiments/latent-design/protenix-vae/native-dtu.json"))
    config["expected_model_digest"] = ref["native"]["model_digest"]
    config["cache_dir"] = str(args.control.parent / "cache")
    dest = out / "confidence"
    dest.mkdir()
    scores = {}
    with TimedProtenix(
        model.spec,
        mask,
        command=[plan["mosaic_python"], "-m", __package__ + ".base_native"],
        config=config,
        stderr_path=dest / "native.log",
        startup_timeout=600,
        timeout=900,
    ) as scorer:
        assert scorer.identity == ref["native"]
        write_json(
            dest / "contract.json",
            dict(
                job=os.environ["LSB_JOBID"],
                checkpoint=plan["checkpoint_sha256"],
                native=scorer.identity,
                manifest=args.manifest,
                budgets=[0.05, 0.005],
            ),
        )
        for folder in ("gap", "gap-newton", "gap-adaptive", "gap-stress"):
            d = out / folder
            assert (d / "finished.json").exists()
            for key, r in read_state(d / "projection.json").items():
                seed, arm = key.split("-")
                step = r["step"]
                if folder == "gap-stress":
                    p = (
                        out.parent
                        / "20261204-base-gap-01"
                        / f"base-{seed}"
                        / arm
                        / f"step-{step:04d}.json"
                    )
                    assert file_sha256(p) == r["source"]
                    z = read_state(p)["latent"]
                    key = "stress-" + key
                elif arm in ("sgd", "newton"):
                    base = out / f"paired-{seed}"
                    z = read_state(
                        base / arm / f"step-{step:04d}.json" if step else base / "founder.json"
                    )["latent"]
                else:
                    z = read_state(d / (key + ".json"))[step]["latent"]
                rows = []
                for state, point in (("original", z), ("fit", r["z"])):
                    y = model.decode(torch.tensor([point], dtype=torch.float32))
                    logits = [
                        y.atoms[0, mask, 1:],
                        y.charges[0, mask],
                        y.symmetric_bond_logits[0, pairs],
                    ]
                    for budget in (0.05, 0.005):
                        t = choose(logits, budget)
                        row = dict(state=state, budget=budget, temp=t)
                        if t is not None:
                            g = decode(model, mask, point, t)
                            assert graph_id(g) == r["key"]
                            fields = [g.atoms[0, mask], g.charges[0, mask], g.bonds[0, pairs]]
                            mass = sum(
                                (v.double().sum(-1) - v.double().max(dim=-1).values).sum()
                                for v in fields
                            ).item()
                            val, vec = gradient(model, scorer, mask, point, temp=t)
                            row.update(
                                mass=mass,
                                gap=r["checks"]["original"]["hard"] - val,
                                norm=float(vec @ vec) ** 0.5,
                            )
                        rows.append(row)
                scores[key] = rows
                write_json(dest / "scores.json", scores)
                print(key, flush=True)
        check_model(model, ref["vae"])
    write_json(
        dest / "finished.json", dict(cases=len(scores), native_shutdown=scorer.shutdown_status)
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("plan", "checkpoint", "output", "control"):
        p.add_argument("--" + key, type=Path, required=True)
    for key in ("plan-sha256", "manifest"):
        p.add_argument("--" + key, required=True)
    run(p.parse_args())

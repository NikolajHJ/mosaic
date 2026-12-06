"""Offline decoder-only check of representation distance at fixed graph identity."""

from pathlib import Path
import sys
import torch
from latentmol.evaluation.evaluate import load_model
from .cooling_pilot import feature_errors
from .argmax_blend import decode, graph_id, hard_from_graph, file_sha256, read_state, write_json
from .trajectory import check_model


def run(out, checkpoint):
    torch.set_num_threads(2)
    ref = read_state(out / "paired-17/contract.json")
    assert file_sha256(checkpoint) == ref["checkpoint"]
    model, _ = load_model(checkpoint, "cpu")
    model.eval().requires_grad_(False)
    check_model(model, ref["vae"])
    mask = torch.arange(model.spec.max_nodes) < 25
    results = {}
    for folder in ("gap", "gap-newton", "gap-adaptive", "gap-stress"):
        d = out / folder
        for key, r in read_state(d / "projection.json").items():
            seed, arm = key.split("-")
            step = r["step"]
            if folder == "gap-stress":
                key = "stress-" + key
                q = (
                    out.parent
                    / "history"
                    / "20261204-base-gap-01"
                    / f"base-{seed}"
                    / arm
                    / f"step-{step:04d}.json"
                )
                assert file_sha256(q) == r["source"]
                z = read_state(q)["latent"]
            elif arm in ("newton", "sgd"):
                base = out / f"paired-{seed}"
                q = base / arm / f"step-{step:04d}.json" if step else base / "founder.json"
                z = read_state(q)["latent"]
            else:
                z = read_state(d / f"{key}.json")[step]["latent"]
            values = {}
            for k, t, x in (
                ("original", 1.0, z),
                ("cool", 0.25, z),
                ("fit", 1.0, r["z"]),
                ("fit_cool", 0.25, r["z"]),
            ):
                g = decode(model, mask, x, t)
                assert graph_id(g) == r["key"]
                hard = hard_from_graph(g).to_relaxed(model.spec)
                a = feature_errors(g, hard, mask, model.spec)
                values[k] = dict(
                    atom_mass=25 * a["element_mean_tv"],
                    charge_l1=25 * a["charge_mean_abs"],
                    bond_mass=300 * a["bond_presence_mean_abs"],
                )
            results[key] = values
    check_model(model, ref["vae"])
    write_json(out / "features.json", results)


if __name__ == "__main__":
    run(Path(sys.argv[1]), Path(sys.argv[2]))

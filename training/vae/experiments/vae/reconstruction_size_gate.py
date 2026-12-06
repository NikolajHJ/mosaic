"""Match smooth size-sensitive topology calibration on reconstruction and generation."""

import argparse
import gzip
import json
import os
from collections import Counter
from pathlib import Path

import torch
from experiments.vae.cuda_ownership import resolve_visibility
from experiments.vae.portable import load_control
from experiments.vae.reconstruction_fit import features, take_cohort
from experiments.vae.reconstruction_study import packed, size_bin
from experiments.vae.research_panel import score, summarize
from latentmol.experiments import file_sha256, write_json
from latentmol.models.confirmed_tail import load_refinement
from latentmol.models.size_calibration import SizeCalibratedPresence


@torch.no_grad()
def main(args):
    os.environ["CUDA_VISIBLE_DEVICES"] = resolve_visibility(os.environ)[
        "selected_cuda_visible_devices"
    ]
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Single scheduler GPU required")
    if len(args.settings) % 3 or not args.settings:
        raise ValueError("Specify shift, midpoint and width for each candidate")
    layers = {}
    for i in range(0, len(args.settings), 3):
        triple = args.settings[i : i + 3]
        name = "/".join(map(str, triple))
        layers[name] = SizeCalibratedPresence(*triple)
    torch.set_float32_matmul_precision("highest")
    model = load_control(args.assets / "checkpoint.pt", "cuda")
    tail = load_refinement(model.spec, args.head, args.assets, "cuda")
    args.output.mkdir(exist_ok=False)
    plan = {
        "settings": args.settings,
        "head": args.head,
        "seed": args.seed,
        "sets": args.sets,
        "count": args.prior,
        "per_bin": args.per_bin,
        "cohorts": {
            k: file_sha256(args.cohorts / (k + ".json"))
            for k in ("train", "val", "test")
        },
    }
    if "test" in args.sets and (
        args.plan is None or json.loads(args.plan.read_text())["plan"] != plan
    ):
        raise ValueError("Test requires a fixed confirmation plan")
    write_json(
        args.output / "inputs.json",
        {
            "args": {k: str(v) for k, v in vars(args).items()},
            "job": os.environ["LSB_JOBID"],
            "gpu": torch.cuda.get_device_name(),
            "torch": str(torch.__version__),
            "cohorts": plan["cohorts"],
        },
    )
    for part in args.sets:
        if part == "prior":
            z = torch.randn(
                args.prior,
                model.config.latent,
                generator=torch.Generator().manual_seed(args.seed + 5),
            )
            rows = [{"index": i, "smiles": None, "atoms": None} for i in range(len(z))]
        else:
            rows = take_cohort(
                args.cohorts / (part + ".json"), args.per_bin, args.seed, part
            )
        path = args.output / (part + ".jsonl.gz")
        sizes = {}
        changed = Counter()
        with gzip.open(path, "wt", compresslevel=1) as stream:
            for i in range(0, len(rows), 16):
                batch = rows[i : i + 16]
                mu = (
                    z[i : i + 16].cuda()
                    if part == "prior"
                    else features(model, packed(batch, model.spec, "cuda"))[1]
                )
                raw = tail(model.decode(mu))
                rec = [
                    {
                        "index": r["index"],
                        "target": r["smiles"],
                        "target_atoms": r["atoms"],
                        "outputs": {},
                    }
                    for r in batch
                ]
                arms = {"parent": raw}
                for k, layer in layers.items():
                    arms[k] = layer(raw)
                parent = raw.harden(model.spec).bonds
                cache = {}
                for k, out in arms.items():
                    hard = out.harden(model.spec)
                    changed[k] += int((hard.bonds != parent).flatten(1).any(1).sum())
                    hard = hard.to("cpu")
                    for row, sample in zip(
                        rec, zip(hard.atoms, hard.charges, hard.bonds), strict=True
                    ):
                        a, c, b = (x.numpy() for x in sample)
                        key = (a.tobytes(), c.tobytes(), b.tobytes())
                        if key not in cache:
                            cache[key] = score((a, c, b), model.spec)
                        value = cache[key]
                        row["outputs"][k] = value
                        if part != "prior":
                            counts = sizes.setdefault(
                                size_bin(row["target_atoms"]), {}
                            ).setdefault(k, Counter())
                            counts["exact"] += int(value["smiles"] == row["target"])
                            counts["valid"] += int(value["smiles"] is not None)
                            counts["points"] += 1
                for row in rec:
                    print(json.dumps(row, separators=(",", ":")), file=stream)
                if i % 4096 == 0:
                    print(part, i + len(batch), len(rows), flush=True)
        write_json(
            args.output / (part + ".json"),
            {
                "seed": args.seed,
                "target_size": sizes,
                "changed_raw_graph": changed,
                **summarize(path),
            },
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cohorts", type=Path, required=True)
    p.add_argument("--assets", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--head", choices=("competition", "motifs"), default="motifs")
    p.add_argument("--seed", type=int, default=26120744)
    p.add_argument("--per-bin", type=int, default=1024)
    p.add_argument("--prior", type=int, default=8192)
    p.add_argument("--settings", type=float, nargs="+", required=True)
    p.add_argument(
        "--sets", nargs="+", choices=("val", "test", "prior"), default=["val", "prior"]
    )
    p.add_argument("--plan", type=Path)
    main(p.parse_args())

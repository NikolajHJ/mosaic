"""Sample the coordinated control, confirm saved heads, or repeat their matched training."""

import argparse
import json
import os
import platform
from contextlib import nullcontext
from pathlib import Path

import rdkit
import torch
from experiments.vae.frozen_correction import finite
from experiments.vae.line_bond_study import STEPS, run_study
from experiments.vae.submit_bridge_confirmation import PARENTS
from experiments.vae.validation_bundle import ValidationBundle
from latentmol.evaluation.evaluate import load_model
from latentmol.experiments import file_sha256, write_json
from latentmol.models.confirmed_tail import SCHEDULES, load_refinement
from latentmol.models.degree_presence import DegreeCalibratedDecoder, DegreePresence
from latentmol.models.line_bond import LineBondHead
from latentmol.models.size_calibration import SizeCalibratedPresence
from latentmol.training.occupancy_monitor import _inspect

ASSETS = Path(__file__).resolve().parents[4] / "models" / "vae" / "coordinated_control"
PASSES = {"one": 1, "two": 2}
BUNDLED = {
    "validation.pt.gz": "5164d25c69e60a9ad3ebee29f266bf3066d608b5f819ddafd5d3e4461eb3823b",
    "one-3000.pt": "dce4d22d3f3d71de95c1c23d3ca418d74e1974aedc7d800a0ae8bf235060a2ee",
    "two-3000.pt": "02829d058282fba00902d8b9c8030bc8e6904e435de6af7eeb8e2977efb95960",
}
DEGREE_SHA256 = "bbec56dba72083f5b1f960528e18cd26f896a7f0287c8b9163ea1f00bd1a8b04"


def load_degree_decoder(model, directory, device):
    """Assemble the degree study candidate on the pinned motif parent."""
    path = Path(directory) / "degree-1500.pt"
    if file_sha256(path) != DEGREE_SHA256:
        raise ValueError(f"{path} differs from the frozen degree candidate")
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if saved["calibration"] != [1.8, 31.0, 0.75]:
        raise ValueError("Calibration differs from the frozen recipe")
    degree = DegreePresence(saved["features"])
    degree.load_state_dict(saved["state"], strict=True)
    return DegreeCalibratedDecoder(
        model.decoder,
        load_refinement(model.spec, "motifs", directory, device),
        degree,
        SizeCalibratedPresence(*saved["calibration"]),
    ).to(device).eval().requires_grad_(False)


def check_asset(path):
    digest = file_sha256(path)
    if path.parent.resolve() == ASSETS.resolve() and digest != BUNDLED.get(path.name):
        raise ValueError(f"{path} differs from the bundled file")
    return digest


def load_control(path, device):
    if file_sha256(path) != PARENTS["control"]:
        raise ValueError(f"{path} differs from the pinned coordinated control at update 650422")
    return load_model(path, "cpu")[0].eval().requires_grad_(False).to(device)


def load_head(spec, path, name, device):
    check_asset(path)
    payload = torch.load(path, weights_only=True, map_location="cpu")
    if (payload["passes"], payload["step"], payload["parent"]) != (PASSES[name], STEPS, PARENTS["control"]):
        raise ValueError(f"Expected {name} final head for the pinned control")
    head = LineBondHead(spec, passes=PASSES[name])
    head.load_state_dict(payload["state"])
    return head.eval().requires_grad_(False).to(device)


@torch.no_grad()
def sample(model, count, seed):
    device = next(model.parameters()).device
    z = torch.randn(count, model.config.latent, generator=torch.Generator().manual_seed(seed))
    for batch in z.split(16):
        raw = model.decode(batch.to(device))
        finite(None, None, raw)
        for result in _inspect(raw.harden(model.spec), model.spec):
            yield {"smiles": result.smiles, "failure": result.detail or result.failure_reason}


def run(args):
    if args.device == "cuda" and os.environ.get("LSB_JOBID"):
        # Resolve scheduler task variables before the first CUDA query.
        from experiments.vae.cuda_ownership import resolve_visibility

        routing = resolve_visibility(os.environ)
        os.environ["CUDA_VISIBLE_DEVICES"] = routing["selected_cuda_visible_devices"]
    torch.set_float32_matmul_precision("highest")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable. Check the GPU allocation and PyTorch build.")
    if (
        args.device == "cuda"
        and os.environ.get("LSB_JOBID")
        and (not os.environ.get("CUDA_VISIBLE_DEVICES") or torch.cuda.device_count() != 1)
    ):
        raise RuntimeError("LSF must expose the single allocated GPU via CUDA_VISIBLE_DEVICES.")
    model = load_control(args.checkpoint, args.device)

    def head_path(name):
        return args.head_dir / f"{name}-{STEPS}.pt"

    if args.command == "infer":
        if args.head == "motifs-degree":
            model.decoder = load_degree_decoder(model, args.head_dir, args.device)
        elif args.head in SCHEDULES:
            head = load_refinement(model.spec, args.head, args.head_dir, args.device)
            model.decoder = torch.nn.Sequential(model.decoder, head).eval()
        elif args.head != "control":
            head = load_head(model.spec, head_path(args.head), args.head, args.device)
            model.decoder = torch.nn.Sequential(model.decoder, head).eval()
        rows = list(sample(model, args.count, args.seed))
        print(
            json.dumps(
                {
                    "head": args.head,
                    "seed": args.seed,
                    "attempts": len(rows),
                    "valid": sum(r["smiles"] is not None for r in rows),
                    "draws": rows,
                }
            )
        )
        return

    record = {
        "command": args.command,
        "parent": PARENTS["control"],
        "validation": check_asset(args.validation),
        "python": platform.python_version(),
        "torch": str(torch.__version__),
        "rdkit": rdkit.__version__,
        "device": torch.cuda.get_device_name() if args.device == "cuda" else "cpu",
    }
    bundle = ValidationBundle(args.validation, model.spec)
    heads = None
    if args.command == "compare":
        heads = {k: load_head(model.spec, head_path(k), k, args.device) for k in PASSES}
        record["heads"] = {k: file_sha256(head_path(k)) for k in PASSES}
    args.output.mkdir(parents=True, exist_ok=False)
    write_json(args.output / "inputs.json", record)
    run_study(model, bundle, {"interval_updates": 1, "early_updates": []}, args.output, heads=heads)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name, description in (
        ("infer", "Print first-argmax Gaussian draws as JSON"),
        ("compare", "Evaluate saved one-pass and two-pass heads against the control"),
        ("study", "Train both heads from scratch and evaluate the fixed endpoints"),
    ):
        sub = commands.add_parser(name, help=description)
        sub.add_argument("--checkpoint", type=Path, default=ASSETS / "checkpoint.pt")
        sub.add_argument(
            "--device",
            choices=("cuda",) if name == "study" else ("cpu", "cuda"),
            default="cpu" if name == "infer" else "cuda",
        )
        if name != "study":
            sub.add_argument("--head-dir", type=Path, default=ASSETS)
        if name == "infer":
            sub.add_argument(
                "--head", choices=("control", *PASSES, *SCHEDULES, "motifs-degree"), default="control"
            )
            sub.add_argument("--count", type=int, default=8)
            sub.add_argument("--seed", type=int, default=42)
        else:
            sub.add_argument("--validation", type=Path, default=ASSETS / "validation.pt.gz")
            sub.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == "infer" and args.count < 1:
        parser.error("--count must be positive")
    reservation = nullcontext()
    if os.environ.get("LSB_JOBID") and Path("/work3").is_dir() and args.command != "infer":
        from experiments.vae.output_storage import output_reservation

        reservation = output_reservation(["--output", str(args.output)])
    with reservation:
        run(args)


if __name__ == "__main__":
    main()

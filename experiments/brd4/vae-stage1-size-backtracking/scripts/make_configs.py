"""Generate the size study's paired arm configs for a fresh source release."""

import argparse
from pathlib import Path

import yaml


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--template", required=True, type=Path)
    parser.add_argument("--release", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    protocol_path = Path(__file__).resolve().parents[1] / "configs/protocol.yaml"
    protocol = yaml.safe_load(protocol_path.read_text())
    baseline = yaml.safe_load(args.template.read_text())
    checkpoint = baseline.pop("vae")
    common_stage = protocol["stage"]
    vae = {**checkpoint, **common_stage["vae"]}

    config_root = args.release / "configs/vae-size"
    config_root.mkdir(parents=True)
    arms = []
    for label, size in protocol["policies"].items():
        for seed in protocol["seeds"]:
            arm = f"{label}-seed-{seed}"
            arms.append(arm)
            path = config_root / arm
            path.mkdir()
            stage = {**common_stage, "vae": vae, "vae_size": size}
            general = {
                **baseline, "seed": seed,
                "output_dir": str(args.output.resolve() / arm / "stage1"),
            }
            (path / "VAE.yaml").write_text(yaml.safe_dump(stage, sort_keys=False))
            (path / "general.yaml").write_text(yaml.safe_dump(general, sort_keys=False))
    (config_root / "arms.txt").write_text("\n".join(arms) + "\n")


if __name__ == "__main__":
    main()

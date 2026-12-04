"""Run the main-branch VAE optimizer against the archived BRD4 pocket on a PC."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
INPUTS = HERE / "inputs"
sys.path.insert(0, str(HERE.parents[1] / "src"))


def read(name):
    return json.loads((INPUTS / name).read_bytes())


def verify_inputs():
    for line in (INPUTS / "SHA256SUMS").read_text().splitlines():
        expected, name = line.split()
        if hashlib.sha256((INPUTS / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Changed BRD4 input {name}")


def load_context():
    import jax.numpy as jnp
    import numpy as np

    from mosaic.small_molecule.core.contracts import PreparedContext, validate_context
    from mosaic.small_molecule.core.pocket import map_protenix_pocket

    meta = read("context/prepared_context.json")
    with np.load(INPUTS / "context/prepared_context.npz", allow_pickle=False) as arrays:

        def features(name):
            return {
                k: jnp.asarray(arrays[ref["array"]])
                for k, ref in meta[name]["dict"].items()
            }

        context = PreparedContext(
            base_features=features("base_features"),
            native_features=features("native_features"),
            reference_geometry_mask=jnp.asarray(
                arrays[meta["reference_geometry_mask"]["array"]]
            ),
            identities=meta["identities"],
            geometry_mode=meta["geometry_mode"],
            atom_names=tuple(meta["atom_names"]),
            ligand_atom_indices=tuple(meta["ligand_atom_indices"]),
            ligand_token_indices=tuple(meta["ligand_token_indices"]),
            protein_token_indices=tuple(meta["protein_token_indices"]),
        )
    validate_context(context)
    pocket = map_protenix_pocket(context, read("pocket_definition.json"))
    if context.n_atoms != 25 or len(pocket) != 19:
        raise ValueError("Expected 25 ligand slots and 19 pocket residues")
    return context, pocket


def make_loss(args, context, pocket):
    from mosaic.small_molecule.core.features import ASSET_REVISION, ASSET_SHA256, BASE, TINY, assets_for

    if args.smoke:

        def toy(graph, *, key):
            return -graph.X[:, 1].mean() - graph.E_upper[:, 1].mean(), {}

        return toy

    import jax

    from mosaic.small_molecule.core.losses import NativeContactLoss
    from mosaic.small_molecule.core.protenix import load_scorer

    if not any(d.platform == "gpu" for d in jax.devices()):
        raise RuntimeError(
            "JAX needs a visible GPU. Use --smoke for the CPU installation check."
        )
    alias = BASE if args.protenix == "base" else TINY
    if args.download_assets:
        from huggingface_hub import snapshot_download

        snapshot_download(
            "nickrb/protenij",
            revision=ASSET_REVISION,
            local_dir=args.cache,
            allow_patterns=list(assets_for(alias, ASSET_SHA256)),
        )
    jax.config.update("jax_default_matmul_precision", "highest")
    model = load_scorer("protenix-" + args.protenix, cache_dir=args.cache)
    if alias == TINY and model.identities != read("contract.json")["native"]["model"]:
        raise ValueError("Protenix model differs from the research contract")
    return model.build_loss(context=context, loss=NativeContactLoss(8.0, pocket))


def run(args):
    import jax
    import numpy as np
    import torch

    from mosaic.small_molecule.core.features import inject_graph
    from mosaic.small_molecule.core.optimizers import evaluate_graph
    from mosaic.small_molecule.Stage1.diagnostics import raw_readout
    from mosaic.small_molecule.VAE.optimization import LatentOptimization

    torch.set_num_threads(4)
    context, pocket = load_context()
    protocol = read("cohort.json")
    options = {"optimizer": args.optimizer}
    if args.rank is not None:
        options["rank"] = args.rank
    if args.checkpoint:
        options["checkpoint"] = str(args.checkpoint.expanduser().resolve())
    rate = protocol["newton_lr" if args.optimizer == "hessian" else "sgd_lr"]
    general = {
        "seed": args.seed,
        "learning_rate": args.lr if args.lr is not None else rate,
        "vae": options,
    }
    session = LatentOptimization.create(general, __file__, context.n_atoms)
    inject_graph(context, session.graph())
    loss = make_loss(args, context, pocket)
    identity = None if args.smoke else loss.model.identities
    key = jax.random.key(read("contract.json")["native"]["model_key"])

    def evaluate(graph):
        return evaluate_graph(loss, graph, key)

    print(
        json.dumps(
            {
                "objective": "analytic CPU check"
                if args.smoke
                else "BRD4 Protenix contact",
                "scorer": identity,
                "pocket_tokens": pocket,
                "seed": args.seed,
                "optimizer": session.optimizer_record,
            }
        ),
        flush=True,
    )
    current = evaluate(session.graph())
    for step in range(args.updates + 1):
        if step:
            current = evaluate(session.step(current, evaluate))
        hard, obs = raw_readout(session.graph())
        print(
            json.dumps(
                {
                    "update": step,
                    "relaxed_loss": float(current.value),
                    "argmax_loss": float(loss(hard, key=key)[0]),
                    "valid": obs["rdkit_sanitized"] and obs["fragment_count"] == 1,
                    "smiles": obs["canonical_smiles"],
                    "move": session.last_update,
                },
                allow_nan=False,
            ),
            flush=True,
        )
    if args.save:
        with args.save.open("xb") as f:
            np.savez_compressed(
                f,
                X=session.graph().X,
                E_upper=session.graph().E_upper,
                state=args.updates,
                scorer=json.dumps(identity),
                **session.arrays(),
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--smoke", action="store_true", help="CPU check with an analytic loss"
    )
    parser.add_argument(
        "--checkpoint", type=Path, help="Trusted Mosaic TorchScript VAE with vae.json"
    )
    parser.add_argument(
        "--cache", type=Path, default=Path.home() / ".cache/mosaic/protenix"
    )
    parser.add_argument(
        "--download-assets",
        action="store_true",
        help="Fetch the five pinned Protenix assets",
    )
    parser.add_argument("--protenix", choices=["base", "tiny"], default="base")
    parser.add_argument("--optimizer", choices=["hessian", "sgd"], default="hessian")
    parser.add_argument(
        "--rank", type=int, help="Defaults to 16 or the latent dimension if smaller"
    )
    parser.add_argument("--lr", type=float)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--updates", type=int, default=1)
    parser.add_argument(
        "--save", type=Path, help="New NPZ file for the final latent and graph"
    )
    args = parser.parse_args()
    if args.updates < 1:
        parser.error("--updates must be positive")
    if args.save and (args.save.exists() or not args.save.parent.is_dir()):
        parser.error("--save requires a new file in an existing directory")
    if args.smoke:
        if args.download_assets:
            parser.error("Use --download-assets with the native scorer")
        import os

        os.environ["JAX_PLATFORMS"] = "cpu"
    verify_inputs()
    run(args)


if __name__ == "__main__":
    main()

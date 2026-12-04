"""Score JQ1 and the optimized graphs and overlay them on the prior plots."""

import csv
import json
import math
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import matplotlib
import numpy as np
import yaml

from mosaic.small_molecule.core.experiment import pocket_token_indices, resolve_configured_target
from mosaic.small_molecule.core.features import prepare_context
from mosaic.small_molecule.core.losses import NativeContactLoss
from mosaic.small_molecule.core.protenix import FrozenProtenixTiny
from mosaic.small_molecule.core.state import RelaxedGraph
from score_contact import contact_components

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def score(selected, config, structure, cache):
    jax.config.update("jax_default_matmul_precision", "highest")
    settings = yaml.safe_load(config.read_text())
    target = resolve_configured_target(structure, settings["protein"]["chain"], settings["pocket"])
    chains = (target["protein_sequence"],)
    model = FrozenProtenixTiny.load(cache_dir=cache)
    _, key = jax.random.split(jax.random.key(17))

    def loss_for(context):
        tokens = pocket_token_indices(context, target)
        return model.build_loss(
            context=context,
            loss=NativeContactLoss(cutoff_angstrom=8, pocket_token_indices=tokens, residue_percent=50),
        )

    def add_contact(row, graph, loss):
        atom, residue = map(float, contact_components(loss, graph, key))
        if not (math.isfinite(atom) and math.isfinite(residue)):
            raise ValueError(f"Nonfinite contact scores for {row}")
        return row | {"atom_contact": atom, "residue_contact": residue}

    jq1 = selected["jq1"]
    jq1_context, jq1_graph = prepare_context(
        jq1["smiles"], protein_chains=chains, cache_dir=cache, input_name="jq1-control",
    )
    selected["jq1"] = add_contact(jq1, jq1_graph, loss_for(jq1_context))
    print("Scored JQ1", flush=True)

    if not selected["optimized"]:
        return
    context, _ = prepare_context(
        "C" * settings["n_atoms"], protein_chains=chains, cache_dir=cache, input_name="stage1",
    )
    loss = loss_for(context)
    optimized = []
    for row in selected["optimized"]:
        with np.load(Path(row["stage"]) / "trajectory.npz", allow_pickle=False) as data:
            state = row["state"]
            graph = RelaxedGraph(jnp.asarray(data["X"][state]), jnp.asarray(data["E_upper"][state]))
        optimized.append(add_contact(row, graph, loss))
    selected["optimized"] = optimized


def plot(background, selected, output):
    with background.open(newline="") as stream:
        samples = list(csv.DictReader(stream))
    if len(samples) != 1000 or len(selected["optimized"]) > 10:
        raise ValueError("Expected 1,000 prior samples and up to 10 optimized overlays")

    axes_spec = (
        ("vina_kcal_mol", "atom_contact", "Vina (kcal/mol)", "Atom contact probability"),
        ("vina_kcal_mol", "residue_contact", "Vina (kcal/mol)", "Residue contact probability"),
        ("atom_contact", "residue_contact", "Atom contact probability", "Residue contact probability"),
    )
    fig, panels = plt.subplots(1, 3, figsize=(13.2, 4.65), layout="constrained")
    fig.suptitle("BRD4 JQ1 pocket", fontsize=15, fontweight="bold")
    for ax, (x, y, x_label, y_label) in zip(panels, axes_spec, strict=True):
        ax.scatter([float(row[x]) for row in samples], [float(row[y]) for row in samples],
                   s=12, alpha=0.36, color="#006680", linewidths=0, label="1,000 VAE prior samples")
        optimized = selected["optimized"]
        if optimized:
            ax.scatter([row[x] for row in optimized], [row[y] for row in optimized],
                       s=68, color="#d97706", edgecolors="#562800", linewidths=0.75,
                       zorder=3, label=f"{len(optimized)} optimized molecules above 0.40")
        control = selected["jq1"]
        ax.scatter(control[x], control[y], s=138, color="#a61b62", edgecolors="#4a0828",
                   linewidths=1.1, zorder=4, label="JQ1")
        ax.set(xlabel=x_label, ylabel=y_label)
        ax.grid(alpha=0.2)
        ax.spines[["top", "right"]].set_visible(False)
    handles, labels = panels[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=3, frameon=False)
    fig.savefig(output, dpi=210)
    plt.close(fig)


def run(selection_path, attempt, background, config, structure, cache):
    selected = json.loads(selection_path.read_text())
    optimized = selected["optimized"]
    selected["highest_dockable_logged_atom_contact"] = optimized[0]["logged_atom_contact"]
    selected["optimized_cutoff"] = 0.40
    selected["optimized"] = [row for row in optimized if row["logged_atom_contact"] > 0.40]
    score(selected, config, structure, cache)
    plot(background / "paired-scores.csv", selected, attempt / "paired-plots-highlighted.png")
    (attempt / "highlights.json").write_text(json.dumps(selected, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))

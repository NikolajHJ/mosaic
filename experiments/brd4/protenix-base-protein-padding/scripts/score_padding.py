"""Probe protein token or ligand atom and token padding with the grouped scorer."""

import argparse
from contextlib import ExitStack
import csv
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import jax
import jax.numpy as jnp
import numpy as np
import yaml

import score_panel
from score_base import METRICS, load_base
from score_panel import save
from mosaic.small_molecule.core import protenix as native
from mosaic.small_molecule.core.experiment import resolve_configured_target


PADS = {"protein": (0, 1, 5, 50), "ligand": (0, 1, 5, 20)}
original_trunk = native._native_trunk


def masked_trunk(model, features, key):
    """Keep the original single recycle and RNG, routing masks through all stacks."""
    from protenix.protenij import TrunkEmbedding
    from protenix.token_padding import token_pair_mask

    mask = token_pair_mask(features)
    if mask is None:
        return original_trunk(model, features, key)
    initial = model.embed_inputs(input_feature_dict=features)
    z = initial.z_init + model.linear_no_bias_z_cycle(
        model.layernorm_z_cycle(jnp.zeros_like(initial.z_init)))
    if model.template_embedder.n_blocks > 0:
        z = z + model.template_embedder(features, z, pair_mask=mask, key=key)
    z = model.msa_module(features, z, initial.s_inputs, pair_mask=mask, key=key)
    s = initial.s_init + model.linear_no_bias_s(
        model.layernorm_s(jnp.zeros_like(initial.s_init)))
    s, z = model.pairformer_stack(s, z, pair_mask=mask, key=jax.random.fold_in(key, 1))
    return initial, TrunkEmbedding(s=s, z=z)


def protein_padding(base, n):
    from protenix.token_padding import TOKEN_FEATURE_AXES, pad_token_features

    if not n:
        return base
    feat, ligand, pocket, frames, reps, residues, indices, elements, slots = base
    length = len(residues)
    total = length + len(ligand)
    np.testing.assert_array_equal(ligand, np.arange(length, total))
    if len(reps) != total or max(pocket) >= length or max(frames) >= length:
        raise ValueError("Unexpected BRD4 token layout")

    # Move the new empty positions between the protein and JQ1. Retain the
    # real token_index/residue_index values used for relative position encoding.
    padded = pad_token_features(feat, token_count=total + n)
    order = np.r_[0:length, total:total+n, length:total]
    keep = np.flatnonzero(order < total)
    for name, axes in TOKEN_FEATURE_AXES.items():
        if name not in padded:
            continue
        x = padded[name]
        for axis in axes:
            x = np.take(x, order, axis=axis)
        padded[name] = x
        if name in feat:
            for axis in axes:
                x = np.take(x, keep, axis=axis)
            np.testing.assert_array_equal(x, feat[name])
    np.testing.assert_array_equal(np.flatnonzero(padded["token_pad_mask"]), keep)
    owner = np.asarray(feat["atom_to_token_idx"])
    padded["atom_to_token_idx"] = keep[owner].astype(owner.dtype)
    np.testing.assert_array_equal(padded["atom_to_token_idx"][slots], ligand + n)
    # No dummy atoms. The presence mask enables safe averaging for empty tokens.
    padded["atom_pad_mask"] = np.ones(owner.shape, dtype=bool)
    reps = np.insert(reps, length, np.zeros(n, dtype=reps.dtype))
    return (jax.tree.map(jnp.asarray, padded), ligand + n, pocket, frames, reps,
            residues, indices, elements, slots)


def ligand_padding(base, n):
    """Append one absent atom and one absent token per ligand padding slot."""
    from mosaic.small_molecule.core.native_hook import GEOMETRY_FEATURE
    from protenix.atom_padding import pad_atom_features
    from protenix.token_padding import pad_token_features

    if not n:
        return base
    feat, ligand, pocket, frames, reps, residues, indices, elements, slots = base
    atoms = len(feat["atom_to_token_idx"])
    tokens = len(reps)
    np.testing.assert_array_equal(slots, np.arange(atoms - len(slots), atoms))
    np.testing.assert_array_equal(ligand, np.arange(tokens - len(ligand), tokens))
    padded = pad_token_features(feat, token_count=tokens + n)
    padded = pad_atom_features(padded, atom_count=atoms + n,
                               extra_atom_axes={GEOMETRY_FEATURE: (0,)})
    np.testing.assert_array_equal(padded["atom_pad_mask"], np.arange(atoms + n) < atoms)
    np.testing.assert_array_equal(padded["token_pad_mask"], np.arange(tokens + n) < tokens)
    for name, value in feat.items():
        original = tuple(slice(0, length) for length in value.shape)
        np.testing.assert_array_equal(padded[name][original], np.asarray(value))
    np.testing.assert_array_equal(padded["atom_to_token_idx"][slots], ligand)
    # Masked representatives point at a safe index. Scoring indices contain
    # only real JQ1 atoms, so dummy slots cannot enter the means or maxima.
    return (jax.tree.map(jnp.asarray, padded), ligand, pocket, frames,
            np.pad(reps, (0, n)), residues, indices, elements, slots)


def fixed_noise_sampler(sample, native_atoms):
    """Draw the original noise sequence before padding its atom axis."""
    def controlled(**kwargs):
        size = kwargs["input_feature_dict"]["atom_to_token_idx"].shape[0]
        if size == native_atoms:
            return sample(**kwargs)
        shape = (*kwargs["s_inputs"].shape[:-2], kwargs["N_sample"], native_atoms, 3)

        def draw(key):
            noise = jax.random.normal(key, shape)
            return jnp.pad(noise, [(0, 0)] * (noise.ndim - 2) +
                           [(0, size - native_atoms), (0, 0)])

        def step(key, _):
            key = jax.random.fold_in(key, 1)
            return key, draw(key)

        key = kwargs["key"]
        _, steps = jax.lax.scan(step, key, None, length=len(kwargs["noise_schedule"]) - 1)
        return sample(**kwargs, initial_noise=draw(key), step_noise=steps)

    return controlled


def main(output, release, highlights, checkpoint, axis):
    settings = yaml.safe_load((release / "experiments/brd4/vae-stage1-pocket-lr-sweep/configs/lr-1.yaml").read_text())
    target = resolve_configured_target(release / "tests/data/brd4_3mxf/3MXF.pdb",
                                       settings["protein"]["chain"], settings["pocket"])
    pocket = {r["sequence_position"]: r for r in target["residues"]}
    chain = [dict(pocket.get(i, {}), letter=letter, pocket=i in pocket)
             for i, letter in enumerate(target["protein_sequence"], 1)]
    prepared = dict(pair_id="BRD4_JQ1", smiles=json.loads(highlights.read_text())["jq1"]["smiles"],
                    chains=[chain])
    save(output / "target.json", target)
    pads = PADS[axis]
    pairs = [f"pad-{n}" for n in pads]
    for pair, n in zip(pairs, pads, strict=True):
        (output / pair).mkdir()
        save(output / pair / "prepared.json", prepared | {"padding": n, "padding_axis": axis})

    jax.config.update("jax_default_matmul_precision", "highest")
    model = load_base((release / "cache/protenix").resolve(), checkpoint.resolve())
    base = score_panel.native_features(prepared)
    print("BRD4 residues, pocket residues, JQ1 atoms:", len(chain), len(pocket), len(base[1]))
    pad = ligand_padding if axis == "ligand" else protein_padding
    with ExitStack() as stack:
        stack.enter_context(patch.object(native, "_native_trunk", masked_trunk))
        stack.enter_context(patch.object(score_panel, "native_features",
                                         lambda row: pad(base, row["padding"])))
        if axis == "ligand":
            from protenix import protenij
            sampler = fixed_noise_sampler(protenij.sample_diffusion, len(base[0]["atom_to_token_idx"]))
            stack.enter_context(patch.object(protenij, "sample_diffusion", sampler))
        score_panel.protenix(SimpleNamespace(output=output), pairs,
                             model_loader=lambda: model, prepared_root=output, result_root=output)

    results = [json.loads((output / pair / "protenix.json").read_text()) for pair in pairs]
    for pair, res in zip(pairs, results, strict=True):
        if any(key not in res for key in METRICS):
            raise RuntimeError(f"{pair}: {[v for k, v in res.items() if k.endswith('_error')]}")
    with (output / "scores.tsv").open("x", newline="") as stream:
        writer = csv.writer(stream, delimiter="\t")
        writer.writerow([axis + "_padding", *METRICS, *["delta_" + k for k in METRICS]])
        for n, res in zip(pads, results, strict=True):
            writer.writerow([n, *(res[k] for k in METRICS),
                             *(res[k] - results[0][k] for k in METRICS)])
    print((output / "scores.tsv").read_text())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("output", "release", "highlights", "checkpoint"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--axis", choices=PADS, default="protein")
    main(**vars(parser.parse_args()))

"""One fixed-shape Protenix-Base executable per size-sorted scoring shard."""

import json
from pathlib import Path
import time

from score_panel import native_features, save, error_text
from score_base import load_base


def pad_features(base, tokens, atoms, msa_depth):
    import numpy as np
    from protenix.token_padding import pad_token_features
    from protenix.atom_padding import pad_atom_features
    from mosaic.small_molecule.core.native_hook import GEOMETRY_FEATURE

    features, ligand, pocket, frames, reps, residues, indices, elements, slots = base
    rows = len(features["msa"])
    if rows < 2:
        raise ValueError("MSA must include homologs")
    # There is no native MSA-row mask. Retain the query and distribute the
    # available homologs evenly when the alignment has fewer rows than the
    # fixed depth. The actual unreplicated alignment supplies the profile.
    selection = np.r_[0, 1 + np.arange(msa_depth - 1) % (rows - 1)]
    features = dict(features)
    for name in ("msa", "has_deletion", "deletion_value"):
        features[name] = features[name][selection]
    features = pad_token_features(features, token_count=tokens)
    features = pad_atom_features(features, atom_count=atoms, extra_atom_axes={GEOMETRY_FEATURE: (0,)})
    reps = np.pad(reps, (0, tokens - len(reps)))
    # Supply the same atom index and ligand-local reference-space rules as the
    # unpadded PAE calculation, with masked dummy rows after the real atoms.
    spaces = features["ref_space_uid"].copy()
    spaces[slots] = spaces.max() + 1 + np.arange(len(slots))
    return features, reps, spaces


def score_shard(args, assignments):
    if not assignments:
        return
    import equinox as eqx
    import jax
    import jax.numpy as jnp
    import numpy as np
    from mosaic.losses.structure_prediction import PAE_BINS
    from mosaic.small_molecule.core.protenix import native_distogram_bins
    from benchmark_triangle_chunks import install_triangle_chunks
    from score_padding import masked_trunk
    from score import DEPTH

    jax.config.update("jax_default_matmul_precision", "highest")
    model = load_base(args.assets.resolve(), args.checkpoint.resolve())
    install_triangle_chunks(32)

    @eqx.filter_jit
    @eqx.debug.assert_max_traces(max_traces=1)
    def evaluate(model, features, reps, spaces):
        _, key = jax.random.split(jax.random.key(17))
        initial, trunk = masked_trunk(model, features, key)
        logits = model.distogram_head(trunk.z)
        contact = (jax.nn.softmax(logits, axis=-1) * (native_distogram_bins() < 8)).sum(-1)
        confidence_features = features | {"atom_rep_atom_idx": reps, "ref_space_uid": spaces}
        _, sample_key, confidence_key = jax.random.split(jax.random.key(1717), 3)
        coordinates = model.sample_structures(initial_embedding=initial, trunk_embedding=trunk,
                                              input_feature_dict=confidence_features, N_samples=1, N_steps=20,
                                              key=sample_key)
        confidence = model.confidence_metrics(initial_embedding=initial, trunk_embedding=trunk,
                                              input_feature_dict=confidence_features, coordinates=coordinates,
                                              key=confidence_key)
        logits = confidence.pae_logits[0]
        pae = (jax.nn.softmax(logits, axis=-1) * jnp.asarray(PAE_BINS, dtype=logits.dtype)).sum(-1)
        return contact, pae

    pending = []
    for target, pair in assignments:
        folder = args.output / "targets" / target / "pairs" / pair
        dest = folder / "protenix.json"
        if dest.exists():
            continue
        prepared = json.loads((folder / "prepared.json").read_text())
        try:
            paths = [Path(path) for path in prepared["msa_paths"]]
            base = native_features(prepared, paths)
            base = (jax.device_get(base[0]), *base[1:])
            pending.append((target, pair, dest, prepared, base))
        except Exception as error:
            save(dest, {"contact_error": error_text(error), "protein_msa_policy": "unpaired"})
    if not pending:
        return
    tokens = max(len(base[4]) for *_, base in pending)
    atoms = max(len(base[0]["atom_to_token_idx"]) for *_, base in pending)
    shape = {"tokens": tokens, "atoms": atoms, "msa_rows": DEPTH, "triangle_chunk": 32,
             "assignments": len(pending)}
    save(args.output / f"protenix-shape-{args.index:02d}.json", shape)
    print("Fixed JIT shape", shape, flush=True)
    for target, pair, dest, prepared, base in pending:
        start = time.monotonic()
        _, ligand, pocket, frames, _, residues, indices, elements, _ = base
        result = {"protein_msa_policy": "unpaired", "protein_msa_paths": prepared["msa_paths"],
                  "protein_msa_rows": len(base[0]["msa"]), "padded_shape": shape}
        try:
            features, reps, spaces = pad_features(base, tokens, atoms, DEPTH)
            contact, pae_matrix = evaluate(model, jax.tree.map(jnp.asarray, features),
                                           jnp.asarray(reps), jnp.asarray(spaces))
            matrix = np.asarray(contact)[np.ix_(ligand, pocket)]
            if not np.isfinite(matrix).all():
                raise ValueError("Nonfinite contacts")
            by_atom, by_residue = matrix.max(axis=1), matrix.max(axis=0)
            result.update(atom_contact=float(by_atom.mean()), residue_contact=float(by_residue.mean()),
                          per_atom_contact=[dict(smiles_atom_index=i, element=element, probability=float(value))
                                            for i, (element, value) in enumerate(zip(elements, by_atom, strict=True))],
                          per_residue_contact=[residues[i] | {"probability": float(value)}
                                               for i, value in zip(indices, by_residue, strict=True)])
        except Exception as error:
            result["contact_error"] = error_text(error)
        else:
            try:
                values = np.asarray(pae_matrix)[np.ix_(frames, ligand)].mean(axis=1)
                pocket_frames = np.isin(frames, pocket)
                if not pocket_frames.any() or not np.isfinite(values).all():
                    raise ValueError("Missing or nonfinite valid PAE frames")
                result.update(protenix_interface_pae_angstrom=float(values.mean()),
                              protenix_pocket_pae_angstrom=float(values[pocket_frames].mean()))
            except Exception as error:
                result["pae_error"] = error_text(error)
        result["runtime_seconds"] = time.monotonic() - start
        save(dest, result)
        print(target, pair, result["runtime_seconds"], result.get("contact_error", "scored"), flush=True)

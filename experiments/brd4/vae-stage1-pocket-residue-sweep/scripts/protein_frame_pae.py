"""Use Protenix-Tiny's confidence head to score ligand placement.

PAE asks how far a position might be from its true location after aligning
on a chosen frame. The soft ligand has no trustworthy reference frames.
We use protein frames and measure the predicted error at each ligand slot.
"""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from mosaic.losses.structure_prediction import PAE_BINS
from mosaic.small_molecule.core.features import inject_graph
from mosaic.small_molecule.core.protenix import _native_trunk


@eqx.filter_jit
def _score(
    model, context, graph, representative_atoms, frames, sampling_steps, weighted, key,
    diffusion_noise,
):
    features = inject_graph(context, graph)
    # The native diffuser uses reference space IDs to decide which atoms
    # share a conformer. Give zeroed ligand slots separate spaces so it
    # cannot interpret their coincident placeholders as ligand distances.
    slots = jnp.asarray(context.ligand_atom_indices, dtype=jnp.int32)
    spaces = features["ref_space_uid"]
    features["ref_space_uid"] = spaces.at[slots].set(spaces.max() + 1 + jnp.arange(slots.size))
    features["atom_rep_atom_idx"] = representative_atoms

    trunk_key, sample_key, confidence_key = jax.random.split(key, 3)
    initial, trunk = _native_trunk(model, features, trunk_key)
    if diffusion_noise is None:
        coordinates = model.sample_structures(
            initial_embedding=initial, trunk_embedding=trunk, input_feature_dict=features,
            N_samples=1, N_steps=sampling_steps, key=sample_key,
        )
    else:
        from protenix.protenij import sample_diffusion

        initial_noise, step_noise = diffusion_noise
        coordinates = sample_diffusion(
            denoise_net=model.diffusion_module, input_feature_dict=features,
            s_inputs=initial.s_inputs, s_trunk=trunk.s, z_trunk=trunk.z,
            noise_schedule=model.inference_noise_scheduler(N_step=sampling_steps),
            N_sample=1, gamma0=model.gamma0, gamma_min=model.gamma_min,
            noise_scale_lambda=model.noise_scale_lambda, step_scale_eta=model.step_scale_eta,
            key=sample_key, initial_noise=initial_noise, step_noise=step_noise,
        )
    confidence = model.confidence_metrics(
        initial_embedding=initial, trunk_embedding=trunk, input_feature_dict=features,
        coordinates=coordinates, key=confidence_key,
    )
    ligand = jnp.asarray(context.ligand_token_indices, dtype=jnp.int32)
    logits = confidence.pae_logits[0, frames[:, None], ligand[None, :], :]
    bins = jnp.asarray(PAE_BINS, dtype=logits.dtype)
    pair_pae = (jax.nn.softmax(logits, axis=-1) * bins).sum(axis=-1)
    slot_pae = pair_pae.mean(axis=0)

    if weighted:
        occupancy = graph.X.sum(axis=-1)
        mass = occupancy.sum()
        safe_mass = jnp.maximum(mass, 1e-6)
        # A vanishing ligand should not report a perfect (zero-error) score.
        value = ((occupancy * slot_pae).sum() + (safe_mass - mass) * bins[-1]) / safe_mass
    else:
        value = slot_pae.mean()
    return value, {
        "pae_logits": logits, "sampled_coordinates": coordinates, "per_slot_pae": slot_pae, "protein_frame_pair_pae": pair_pae,
    }


def build_pae_loss(
    model, context, *, sampling_steps, weighted, protein_tokens=None, diffusion_noise=None,
):
    """Select the real protein frames and the native confidence atom per token."""
    base = context.base_features
    has_frame = np.asarray(base["has_frame"])
    partners = context.protein_token_indices if protein_tokens is None else protein_tokens
    if not set(partners).issubset(context.protein_token_indices):
        raise ValueError("PAE alignment frames must belong to the protein.")
    frames = [index for index in partners if has_frame[index]]
    if not frames:
        raise ValueError("The PAE objective requires at least one valid protein frame.")

    representatives = np.flatnonzero(np.asarray(base["distogram_rep_atom_mask"]))
    atom_tokens = np.asarray(base["atom_to_token_idx"])[representatives]
    order = np.argsort(atom_tokens)
    if not np.array_equal(atom_tokens[order], np.arange(context.n_tokens)):
        raise ValueError("The PAE objective requires one representative atom per token.")
    representative_atoms = jnp.asarray(representatives[order], dtype=jnp.int32)
    frame_tokens = jnp.asarray(frames, dtype=jnp.int32)

    def loss(graph, *, key):
        return _score(
            model.model, context, graph, representative_atoms, frame_tokens,
            sampling_steps, weighted, key, diffusion_noise,
        )

    return loss

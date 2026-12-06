"""Native PyTorch distogram derivatives for the three additional Protenix weights.

Each checkpoint sees the same fixed BRD4 tokens, geometry mask, 25 ligand
slots, pocket, single query MSA, one trunk recycle and conservative 8 Å bin
convention as the Tiny replay. ESM supplies only fixed protein features.
"""

from contextlib import contextmanager
import copy
import importlib
import json
import os
from pathlib import Path
import random
import sys
import types

import numpy as np
import torch
from torch.nn import functional as F

from .protenix_assets import CACHE, DEPS, SOURCE, VARIANTS, atomic_json, protein_embedding, sha256, stage_variant


def _module(name):
    return importlib.import_module(name)


def _load_network(name, cache):
    from latentmol.multimodel.external import native_source_sha256
    from latentmol.protenix_occupancy import native as audited

    root = SOURCE.resolve()
    if native_source_sha256(root, "protenix") != audited.SOURCE_SHA256:
        raise ValueError("Unexpected native Protenix source")
    audited._config_sources(root)
    os.environ["LAYERNORM_TYPE"] = "torch"
    sys.path[:0] = [str(root), str(DEPS)]
    variant = VARIANTS[name][0]
    merged = copy.deepcopy({**_module("configs.configs_base").configs,
                            "data": _module("configs.configs_data").data_configs,
                            **_module("configs.configs_inference").inference_configs})
    audited._deep_update(merged, _module("configs.configs_model_type").model_configs[variant])
    settings = (f"--model_name {variant} --load_strict true --dtype fp32 --enable_tf32 false "
                "--triangle_multiplicative torch --triangle_attention torch --enable_efficient_fusion false "
                "--enable_diffusion_shared_vars_cache false --blocks_per_ckpt None --train_confidence_only false")
    cfg = _module("protenix.config.config").parse_configs(merged, arg_str=settings, fill_required_with_null=True)
    if (cfg.model_name != variant or cfg.esm.enable != (name == "mini_esm")
            or cfg.model.pairformer.n_blocks != (48 if name == "base_v1" else 16)):
        raise ValueError("Wrong native model architecture")
    net = _module("protenix.model.protenix").Protenix(cfg)
    audited._check_imports(root)
    path, receipt = stage_variant(name, cache)
    state = torch.load(path, map_location="cpu", weights_only=True)["model"]
    if all(key.startswith("module.") for key in state):
        state = {key.removeprefix("module."): value for key, value in state.items()}
    legacy = None
    if set(state) - set(net.state_dict()) == {"input_embedder.linear_esm.weight"}:
        # Earlier default checkpoints retained an unused, exactly zero ESM projection.
        legacy = audited._register_dormant_checkpoint_esm(net, state)
    net.load_state_dict(state, strict=True)
    del state
    net = net.float().cuda().eval().requires_grad_(False)
    attached = audited._make_attached_pairformer(net.get_pairformer_output)
    return net, attached, dict(variant=variant, source_commit=audited.SOURCE_COMMIT, source_sha256=audited.SOURCE_SHA256,
                               weight=receipt, architecture_blocks=cfg.model.pairformer.n_blocks,
                               msa_blocks=cfg.model.msa_module.n_blocks, legacy_zero_projection=legacy)


def _verified_json(path, expected):
    path = Path(path)
    if sha256(path) != expected:
        raise ValueError(f"Changed native input {path}")
    return json.loads(path.read_bytes())


def _prepare_context(net, native, cache):
    ready = _verified_json(native["context_ready"], native["context_ready_sha256"])
    pocket = _verified_json(native["pocket_path"], native["pocket_sha256"])
    context = Path(native["context_ready"]).parent / "context"
    files = ready["context_files"]
    meta = _verified_json(context / "prepared_context.json", files["prepared_context.json"])
    features = context / "prepared_context.npz"
    if sha256(features) != files[features.name] or meta["geometry_mode"] != "off":
        raise ValueError("Native feature archive or geometry scope changed")
    with np.load(features, allow_pickle=False) as archive:
        base = {k: torch.from_numpy(archive[v["array"]]).cuda() for k, v in meta["base_features"]["dict"].items()}
        geometry = torch.from_numpy(archive[meta["reference_geometry_mask"]["array"]]).bool().cuda()
    ai = torch.tensor(meta["ligand_atom_indices"], device="cuda")
    ti = torch.tensor(meta["ligand_token_indices"], device="cuda")
    pt = torch.tensor(meta["protein_token_indices"], device="cuda")
    seq = meta["identities"]["protein_sequence"]
    residues = base["residue_index"][pt].long()
    if (len(ai) != 25 or len(ti) != 25 or len(seq) != 127 or seq != pocket["protein_sequence"]
            or base["asym_id"][pt].unique().numel() != 1 or len(pt) != len(seq)
            or sorted(residues.tolist()) != list(range(1, len(seq) + 1))
            or not torch.equal(base["atom_to_token_idx"][ai].long(), ti)
            or geometry[ai].any() or geometry.sum().item() != len(geometry) - 25):
        raise ValueError("Unexpected ligand, protein token or geometry mapping")
    mapping = dict(zip(residues.tolist(), pt.tolist()))
    partners = torch.tensor([mapping[r["sequence_position"]] for r in pocket["residues"]], device="cuda")
    for field in ("atom_to_token_idx", "msa", "residue_index", "asym_id", "entity_id", "sym_id", "token_index"):
        base[field] = base[field].long()
    for field in ("ref_mask", "ref_charge", "ref_element", "token_bonds"):
        base[field] = base[field].float()
    if base["msa"].shape != (1, len(pt) + len(ti)):
        raise ValueError("Require the fixed query-only MSA")
    esm_info = None
    if net.configs.esm.enable:
        embedding, esm_info = protein_embedding(seq, cache)
        all_tokens = embedding.new_zeros((len(pt) + len(ti), 2560)).cuda()
        all_tokens[pt] = embedding.cuda()[residues - 1]
        base["esm_token_embedding"] = all_tokens
    base["ref_pos"] = base["ref_pos"].clone()
    base["ref_pos"][ai] = 0
    with torch.no_grad():
        base = net.relative_position_encoding.generate_relp(base)
        base = _module("protenix.model.protenix").update_input_feature_dict(base)
        q, k, _ = _module("protenix.model.modules.transformer").rearrange_qk_to_dense_trunk(
            q=[geometry.float()], k=[geometry.float()], dim_q=[-1], dim_k=[-1],
            n_queries=32, n_keys=128, compute_mask=True)
        # The native geometry paths all multiply by v_lm. Gate both endpoints;
        # retain ref_mask so ligand element, charge and name are still visible.
        base["v_lm"] = base["v_lm"] & (q[0][..., :, None].bool() & k[0][..., None, :].bool()).unsqueeze(-1)
    return base, ai, ti, partners, esm_info


def _differentiable_msa(self, m, z, chunk_size=2048):
    """Same two eval operations as native inference_forward, without writes to a saved view."""
    chunks = []
    for item in m.split(chunk_size, dim=0):
        updated = item + self.msa_pair_weighted_averaging(item, z)
        chunks.append(updated + self.transition_m(updated))
    return torch.cat(chunks, dim=0)


def _set_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)


@contextmanager
def open_scorer(name, *, plan, native, model, active, founder, out):
    """Yield a frozen, differentiable native scorer on shared VAE probability tensors."""
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise ValueError("A single allocated CUDA GPU is required")
    cache = Path(plan.get("protenix_cache", str(CACHE)))
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    net, attached, metadata = _load_network(name, cache)
    base, ai, ti, pi, esm = _prepare_context(net, native, cache)
    numbers = torch.tensor(model.spec.atomic_numbers[1:], device="cuda") - 1
    charge_labels = torch.tensor(model.spec.formal_charges, device="cuda", dtype=torch.float32)
    seed = int(native["model_key"])
    edges = torch.cat((torch.linspace(2.3125, 21.6875, 63, device="cuda"), torch.tensor([torch.inf], device="cuda")))
    args = dict(N_cycle=1, inplace_safe=False, chunk_size=None, mc_dropout=False)

    def inject(elements, charges, presence):
        return base | dict(ref_element=base["ref_element"].index_copy(0, ai, elements),
                           ref_charge=base["ref_charge"].index_copy(0, ai, charges),
                           token_bonds=base["token_bonds"].index_put((ti[:, None], ti[None, :]), presence))

    def soft_features(atoms, charges, bonds):
        elements = atoms.new_zeros((len(ti), 128)).index_copy(1, numbers, atoms)
        presence = 1 - .5 * (bonds[..., 0] + bonds[..., 0].T)
        return inject(elements, charges @ charge_labels, presence.fill_diagonal_(0))

    def logits(method, features):
        _set_seed(seed)
        _, _, z = method(features, **args)
        return net.distogram_head(z)[ti[:, None], pi[None, :]]

    def loss(value):
        return -value.softmax(-1)[..., edges < 8.].sum(-1).max(-1).values.mean()

    # Independent hard-graph construction versus categorical injection. Evaluate
    # the original unmodified official inference code before replacing MSA eval
    # slice writes with their functional equivalents for reverse-mode autograd.
    a = torch.tensor(founder["atoms"], device="cuda") - 1
    c = torch.tensor(founder["charges"], device="cuda")
    b = torch.tensor(founder["bonds"], device="cuda")
    if a.shape != ti.shape or a.min().item() < 0 or not torch.equal(b, b.T) or b.diagonal().any():
        raise ValueError("Founder atom ordering or topology differs")
    hard = inject(F.one_hot(numbers[a], 128).float(), charge_labels[c], b.ne(0).float())
    onehot = soft_features(F.one_hot(a, len(numbers)).float(), F.one_hot(c, len(charge_labels)).float(),
                           F.one_hot(b, len(model.spec.bond_names)).float())
    for key in ("ref_element", "ref_charge", "token_bonds"):
        torch.testing.assert_close(onehot[key], hard[key], rtol=0, atol=0)
    with torch.no_grad():
        reference = logits(net.get_pairformer_output, hard)
    for block in net.msa_module.blocks:
        if not block.is_last_block:
            stack = block.msa_stack
            stack.inference_forward = types.MethodType(_differentiable_msa, stack)
    # Use official non-reentrant recomputation for gradients through all blocks.
    net.pairformer_stack.blocks_per_ckpt = 1
    net.msa_module.blocks_per_ckpt = 1
    with torch.no_grad():
        candidate = logits(attached, onehot)
        native_loss, attached_loss = loss(reference), loss(candidate)
        if (candidate.shape != reference.shape or not torch.isfinite(candidate).all()
                or not torch.isfinite(reference).all() or not torch.isfinite(attached_loss)
                or not torch.isfinite(native_loss)):
            raise ValueError("Invalid native or attached hard-graph score")
        # Report the numerical differences. One-hot feature equality above
        # still enforces the shared graph mapping exactly.
        max_logit_difference = float((reference - candidate).abs().max())
        logits_within_tolerance = torch.allclose(candidate, reference, rtol=2e-5, atol=2e-5)
        score_within_tolerance = torch.allclose(attached_loss, native_loss, rtol=1e-5, atol=1e-6)
    metadata.update(esm=esm, native_score=float(native_loss), attached_score=float(attached_loss),
                    max_logit_difference=max_logit_difference,
                    absolute_score_difference=abs(float(native_loss) - float(attached_loss)),
                    logits_within_tolerance=logits_within_tolerance, score_within_tolerance=score_within_tolerance,
                    hard_parity=logits_within_tolerance and score_within_tolerance, numerical_parity_gates_run=False,
                    geometry="ligand geometry off", reference_geometry_masked=True, recycles=1, query_msa_rows=1,
                    pocket=native["pocket_sha256"], context_ready=native["context_ready_sha256"],
                    fwd_reference="unchanged upstream eval trunk and head",
                    inference_device=torch.cuda.get_device_name(0), activation_checkpoint_blocks=1)
    atomic_json(Path(out) / "native_identity.json", metadata)
    del reference, candidate, onehot, hard

    def score(graph):
        atoms = graph.atoms[0, active, 1:].cuda()
        charges = graph.charges[0, active].cuda()
        bonds = graph.bonds[0, active][:, active].cuda()
        result = loss(logits(attached, soft_features(atoms, charges, bonds)))
        return result.cpu(), {}

    try:
        yield score
    finally:
        if any(param.requires_grad or param.grad is not None for param in net.parameters()):
            raise RuntimeError("Native checkpoint accumulated parameter gradients")

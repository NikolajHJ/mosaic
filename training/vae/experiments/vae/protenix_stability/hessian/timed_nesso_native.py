"""Loss-only and true batched VJPs for the archived Nesso fixed-crop worker."""

import argparse
import json
import os
from pathlib import Path
import sys
import traceback

import torch
from torch.nn import functional as F

from _archived_nesso_worker import Scorer


def batch_affinity(branch, atom, charge, bond, left, right):
    model, bundle = branch.model, branch.bundle
    width = atom.shape[0]
    features = {
        key: value.expand(width, *value.shape[1:]).contiguous()
        if isinstance(value, torch.Tensor) and value.ndim and value.shape[0] == 1 else value
        for key, value in bundle.features.items()
    }
    active = bundle.active
    ai, ti = bundle.slot_to_atom[active], bundle.slot_to_token[active]
    elements = F.one_hot(bundle.element_index[1:], 128).to(atom)
    features["ref_element"] = features["ref_element"].float().index_copy(1, ai, atom @ elements)
    if branch.charge_enabled:
        expected = charge @ charge.new_tensor(branch.spec.formal_charges)
        features["ref_charge"] = features["ref_charge"].float().index_copy(1, ai, expected)

    # Fill both orientations of each unordered ligand edge. Keep diagonal and all
    # protein and inter-chain entries from the frozen native features.
    n_tokens = features["token_pad_mask"].shape[-1]
    left_token, right_token = ti[left], ti[right]
    slots = torch.cat((left_token * n_tokens + right_token, right_token * n_tokens + left_token))
    present = 1 - bond[..., 0]
    bond_presence = features["token_bonds"].float()
    bond_presence = bond_presence.reshape(width, n_tokens*n_tokens, -1)
    first = bond_presence[..., 0].index_copy(1, slots, torch.cat((present, present), dim=1))
    features["token_bonds"] = torch.cat((first[..., None], bond_presence[..., 1:]), -1).reshape(
        width, n_tokens, n_tokens, -1)
    typed = model.token_bonds_type(features["type_bonds"].long())
    encoded = bond @ model.token_bonds_type.weight[branch.bond_ids]
    typed = typed.reshape(width, n_tokens*n_tokens, -1).index_copy(1, slots, torch.cat((encoded, encoded), dim=1))
    typed = typed.reshape(width, n_tokens, n_tokens, -1)

    s = model.input_embedder(features)
    z_init = (model.z_init_1(s)[:, :, None] + model.z_init_2(s)[:, None, :] + model.rel_pos(features)
              + model.token_bonds(features["token_bonds"]) + typed)
    z = torch.zeros_like(z_init)
    mask = features["token_pad_mask"].float()
    pair_mask = mask[:, :, None] * mask[:, None, :]
    for _ in range(branch.recycling_steps + 1):
        z = z_init + model.z_recycle(model.z_norm(z))
        z = model.esm_module(z, s_inputs=s, s_esm=features["s_esm"], pair_mask=pair_mask, use_kernels=False)
        z = model.pairformer_module(z, pair_mask=pair_mask, use_kernels=False)
    keep = branch.keep
    sf, zf = s[:, keep].float(), z[:, keep][:, :, keep].float()
    pf = model.distogram_head(z + z.transpose(1, 2))[:, keep][:, :, keep].softmax(-1).float()
    for key in ("mol_type", "token_pad_mask", "s_esm", "affinity_token_mask", "asym_id", "residue_index"):
        if key in features:
            features[key] = features[key][:, keep].contiguous()
    one = model.affinity_module(s_inputs=sf, z=zf, pdistogram=pf, feats=features, use_kernels=False)
    two = model.affinity_module2(s_inputs=sf, z=zf, pdistogram=pf, feats=features, use_kernels=False)
    return ((one["affinity_pred_value"] + two["affinity_pred_value"]) / 2).reshape(width)


def score(scorer, request, value_only):
    backend = scorer.backend
    arrays = [torch.tensor(request[k], device=backend.device, dtype=torch.float32)
              for k in ("atom", "charge", "bond")]
    width = len(arrays[0])
    expected = [(width, 25, len(backend.spec.atomic_numbers) - 1),
                (width, 25, len(backend.spec.formal_charges)), (width, 300, len(backend.spec.bond_names))]
    if width not in (1, 2, 4) or any(
            a.shape != shape or not a.isfinite().all() or (a < 0).any()
            or not torch.allclose(a.sum(-1), torch.ones_like(a[..., 0]), atol=2e-5, rtol=0)
            for a, shape in zip(arrays, expected)):
        raise ValueError("Invalid Nesso graph batch")
    if value_only:
        with torch.no_grad():
            values = batch_affinity(backend.branch, *arrays, backend._left, backend._right)
        gradients = []
    else:
        for a in arrays:
            a.requires_grad_()
        values = batch_affinity(backend.branch, *arrays, backend._left, backend._right)
        if backend.branch.charge_enabled:
            gradients = torch.autograd.grad(values.sum(), arrays)
        else:
            da, db = torch.autograd.grad(values.sum(), (arrays[0], arrays[2]))
            gradients = (da, torch.zeros_like(arrays[1]), db)
    if any(not x.isfinite().all() for x in (values, *gradients)):
        raise FloatingPointError("Nonfinite Nesso affinity or derivative")
    return [values.detach().tolist(), *(g.detach().tolist() for g in gradients)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()
    protocol = os.fdopen(os.dup(sys.stdout.fileno()), "w", encoding="utf-8", buffering=1)
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
    scorer = None
    for line in sys.stdin:
        req = json.loads(line)
        op = req["op"]
        try:
            if op == "init_schema":
                if scorer is not None:
                    raise ValueError("Nesso worker already initialized")
                scorer = Scorer(args.seed, args.work, args.assets, None, schema_founder=req["founder"])
                result = scorer.identity
            elif op == "schema_gradient":
                value, *grad = scorer.backend.schema_gradient(req["atom"], req["charge"], req["bond"])
                result = [value, *(g.tolist() for g in grad)]
            elif op in ("batch_gradient", "batch_loss"):
                result = score(scorer, req, value_only=op == "batch_loss")
            elif op == "close":
                result = scorer.close()
            else:
                raise ValueError(f"Unexpected Nesso command {op!r}")
            protocol.write(json.dumps(dict(op=op, result=result), separators=(",", ":"), allow_nan=False) + "\n")
        except Exception as exc:
            traceback.print_exc()
            protocol.write(json.dumps(dict(op=op, error=f"{type(exc).__name__}: {exc}")) + "\n")
            raise
        if op == "close":
            break


if __name__ == "__main__":
    main()

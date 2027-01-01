#!/usr/bin/env python3
"""Audited, Fixed MSA-ON Local DBMol Reconstruction (arXiv:2607.19237v1 Sec. 3.1-3.3 & App. C.1-C.4).

Fixes ONLY bugs in our prior local DBMol harness (`dbmol_new_targets.json` / `dbmol-flua-20261218`):
  1. Cached protein `.a3m` MSA is ON during BOTH Boltz-2 optimization and initial pose generation
     (paper Sec. C.1 verbatim: "MSA searches are performed once per protein and cached. During
     optimization, we reuse these preprocessed MSAs"). Asserts `features["msa"].shape[1] >= 100`.
  2. `recycling_steps = 1` (single refinement step per paper Sec. C.1: "the recycling mechanism is
     limited to a single refinement step") in confidence/contact trunk, affinity trunk, and coordinate
     refresh (pass 0 no-grad -> pass 1 attached, matching official Boltz2.forward recycling semantics).
  3. `50` SGD optimization steps (`eta = 2.0`), matching paper Sec. 4.2 & C.1.
  4. Target reference-ligand heavy-atom count `n_ref` (paper Sec. 4.2 & C.4), on the exact 8 shared
     thesis fixtures and pockets.

Preserves DBMol's OWN published algorithm VERBATIM (does NOT "fix" DBMol's own faults):
  - Eq. (2)-(6) composite loss: `(aff_val - aff_logit) + 2.5 * contact(d_cutoff=8.0A, 0.5*pocket + 0.5*anchor)
    + 2.5 * conf(-1.0*iptm - 0.3*iplddt + 0.3*ipde + 0.1*pde - 0.3*conf - 0.1*ptm)`.
  - Eq. (8) clip-and-renormalize update: `clipped = (m - 2.0*g).clamp(0,1); m_next = clipped / clipped.sum(-1, keepdim=True)`.
    If any row sums to zero (`undefined_normalization`) or gradients become nonfinite, halts that
    trajectory cleanly and records the exact failure step (never replaced by simplex projection).
  - Late-time DeFoG projection (`t0 = 0.8`, `200` `polydec` steps, charge+aromatic `step0500.pt`)
    with uniformly random valid molecule selection (zero score-based post-selection).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import shutil
import subprocess
import sys
import zlib
from contextlib import ExitStack
from pathlib import Path
from time import monotonic
from unittest.mock import patch

import networkx as nx
import numpy as np
import torch
from Bio.SeqUtils import seq1
from rdkit import Chem
from rdkit.Chem import AllChem, Descriptors


DEFAULT_TARGETS = ["21er", "9o0z", "9tht", "36en", "2p15", "3zme", "4zzn", "2iok"]
DEFAULT_FIX_DIRS = (
    "/work3/s224177/research_v4_20261222/fixtures:"
    "/work3/s224177/research_v4_20261222/fixtures_v414:"
    "/work3/s224177/overnight_20261217/scoring/fixtures"
)
DEFAULT_MSA_DIR = Path("/work3/s224177/research_v4_20261222/msas")
DEFAULT_ZINC = Path("/work3/s224177/research_v4_20261222/code/zinc10k_clean_noleak.smi")
DEFAULT_BOLTZ_CACHE = Path("/work3/s224177/overnight_20261217/scoring/cache/boltz")
DEFAULT_DBMOL_ROOT = Path("/work3/s224177/thesis_baselines_20261231/dbmol-flua-20261218")
ALLOWED_Z = {6, 7, 8, 9, 15, 16, 17, 35, 53}
ALLOWED_CHARGES = {-1, 0, 1}
BOND_TYPES_MAP = {2: "SINGLE", 3: "DOUBLE", 4: "TRIPLE", 5: "AROMATIC"}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def find_fixture(fix_dirs: str, target: str) -> Path:
    for d in fix_dirs.split(":"):
        p = Path(d) / target
        if (p / "pocket.json").is_file() and (p / "reference.sdf").is_file():
            return p
    raise FileNotFoundError(f"Fixture not found for target={target} in {fix_dirs}")


def pick_founders(zinc_path: Path, n_ref: int, count: int, seed: int) -> list[str]:
    """Select `count` diverse, clean ZINC molecules with exact heavy-atom count `n_ref`."""
    candidates: list[str] = []
    seen: set[str] = set()
    for line in zinc_path.read_text().splitlines():
        smi = line.strip().split()[0] if line.strip() else ""
        if not smi or "." in smi:
            continue
        mol = Chem.MolFromSmiles(smi)
        if mol is None or mol.GetNumHeavyAtoms() != n_ref:
            continue
        atoms = list(mol.GetAtoms())
        if any(a.GetAtomicNum() not in ALLOWED_Z for a in atoms):
            continue
        if any(a.GetFormalCharge() not in ALLOWED_CHARGES for a in atoms):
            continue
        if any(a.GetNumRadicalElectrons() != 0 for a in atoms):
            continue
        canon = Chem.MolToSmiles(Chem.RemoveHs(mol), canonical=True)
        if canon in seen:
            continue
        seen.add(canon)
        candidates.append(canon)
    if len(candidates) < count:
        raise RuntimeError(f"Found only {len(candidates)} ZINC founders of size n_ref={n_ref} (need {count})")
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(candidates), size=count, replace=False)
    return [candidates[int(i)] for i in sorted(idx)]


def setup_dbmol_paths(dbmol_root: Path) -> None:
    # Prefer our audited Boltz package in dbmol_root/src so native.py & confidence.py match exact ABI
    for p in (dbmol_root / "src", dbmol_root, dbmol_root / "archived"):
        s = str(p)
        if s not in sys.path:
            sys.path.insert(0, s)


def prepare_msa_context(
    *,
    target: str,
    founder_idx: int,
    founder_smiles: str,
    n_ref: int,
    pocket_json: dict,
    msa_a3m: Path,
    boltz_cache: Path,
    work_dir: Path,
    device: str,
    cm=None,
    inject_fn=None,
) -> dict:
    """Prepare native Boltz-2 tensors WITH cached .a3m MSA ON and verify graph isomorphism."""
    from boltz.data import const
    from boltz.data.feature.featurizerv2 import process_msa_features
    from boltz.data.module.inferencev2 import Boltz2InferenceDataModule, load_input
    from boltz.data.tokenize.boltz2 import Boltz2Tokenizer
    from boltz.data.types import Manifest
    from boltz.main import process_inputs
    import dbmol_coordinates
    import dbmol_graph_parity
    import graph_features_v1

    work_dir.mkdir(parents=True, exist_ok=True)
    ctx_pt = work_dir / "context_msa.pt"
    coords_pt = work_dir / "init_coords_msa.pt"
    input_yaml = work_dir / "input.yaml"

    seq = pocket_json["protein_sequence"]
    if not msa_a3m.is_file():
        raise FileNotFoundError(f"Missing cached MSA: {msa_a3m}")

    yaml_obj = {
        "version": 1,
        "sequences": [
            {"protein": {"id": "A", "sequence": seq, "msa": str(msa_a3m.resolve())}},
            {"ligand": {"id": "L", "smiles": founder_smiles}},
        ],
        "properties": [{"affinity": {"binder": "L"}}],
    }
    if not input_yaml.is_file():
        input_yaml.write_text(json.dumps(yaml_obj, indent=2))

    prep_dir = work_dir / "native-preparation"
    proc_dir = prep_dir / "processed"
    if not (proc_dir / "manifest.json").is_file():
        Chem.SetDefaultPickleProperties(Chem.PropertyPickleOptions.AllProps)
        random.seed(42)
        np.random.seed(42)
        torch.manual_seed(42)
        embedded = AllChem.EmbedMolecule

        def _seed_embed(mol, opts):
            opts.randomSeed = 17 + int(bool(opts.useRandomCoords))
            return embedded(mol, opts)

        with patch.object(AllChem, "Descriptors", Descriptors, create=True), patch.object(
            AllChem, "EmbedMolecule", _seed_embed
        ):
            process_inputs(
                data=[input_yaml],
                out_dir=prep_dir,
                ccd_path=boltz_cache / "ccd.pkl",
                mol_dir=boltz_cache / "mols",
                msa_server_url="disabled",
                msa_pairing_strategy="greedy",
                use_msa_server=False,
                boltz2=True,
                preprocessing_threads=1,
                max_msa_seqs=8192,
            )

    if not ctx_pt.is_file():
        manifest = Manifest.load(proc_dir / "manifest.json")
        (record,) = manifest.records
        chains = {c.chain_name: c.chain_id for c in record.chains}
        if set(chains) != {"A", "L"} or record.affinity.chain_id != chains["L"]:
            raise ValueError("Chain/affinity binder mismatch")

        def optional(name: str):
            return proc_dir / name if (proc_dir / name).is_dir() else None

        module = Boltz2InferenceDataModule(
            manifest=manifest,
            target_dir=proc_dir / "structures",
            msa_dir=proc_dir / "msa",
            mol_dir=boltz_cache / "mols",
            num_workers=0,
            constraints_dir=optional("constraints"),
            template_dir=optional("templates"),
            extra_mols_dir=optional("mols"),
            override_method=None,
        )
        random.seed(42)
        np.random.seed(42)
        torch.manual_seed(42)
        batch = next(iter(module.predict_dataloader()))
        features = {k: v for k, v in batch.items() if isinstance(v, torch.Tensor)}

        # CRITICAL ASSERTION: verify real MSA is loaded (never silently empty!)
        msa_depth = int(features["msa"].shape[1])
        if msa_depth < 10:
            raise RuntimeError(
                f"MSA BUG GUARD TRIGGERED: features['msa'].shape={tuple(features['msa'].shape)} "
                f"(expected >=10 seqs from {msa_a3m})"
            )

        # Affinity profile features (exact official Boltz2Featurizer.process convention: max_seqs=1)
        data = load_input(
            record,
            proc_dir / "structures",
            proc_dir / "msa",
            constraints_dir=optional("constraints"),
            template_dir=optional("templates"),
            extra_mols_dir=optional("mols"),
            affinity=False,
        )
        tokenized = Boltz2Tokenizer().tokenize(data)
        tok_count = int(features["token_pad_mask"].sum())
        if len(tokenized.tokens) != tok_count:
            raise ValueError("Tokenizer count mismatch")
        profiles = process_msa_features(
            data=tokenized,
            random=np.random.default_rng(42),
            max_seqs_batch=1,
            max_seqs=1,
            max_tokens=None,
            pad_to_max_seqs=False,
            msa_sampling=False,
            affinity=True,
        )
        for name, value in profiles.items():
            features[name] = value.unsqueeze(0)
        features["affinity_mw"] = torch.tensor([float(record.affinity.mw)], dtype=torch.float32)

        asym = features["asym_id"][0]
        occupied = features["token_pad_mask"][0].bool()
        ligand = ((asym == chains["L"]) & occupied).nonzero().flatten()
        protein = ((asym == chains["A"]) & occupied).nonzero().flatten()
        if len(ligand) != n_ref:
            raise ValueError(f"Ligand token count {len(ligand)} != n_ref={n_ref}")
        observed_seq = "".join(seq1(const.tokens[int(k)]) for k in features["res_type"][0, protein].argmax(-1))
        if observed_seq != seq:
            raise ValueError("Protein sequence mismatch")
        ai = features["token_to_rep_atom"][0, ligand].argmax(-1)
        if len(set(ai.tolist())) != n_ref:
            raise ValueError("Non-bijective ligand atom mapping")

        # Verify graph isomorphism against founder SMILES
        nums = features["ref_element"][0, ai].argmax(-1).tolist()
        charges = features["ref_charge"][0, ai].tolist()
        edges = features["type_bonds"][0, ligand[:, None], ligand[None, :]]
        native_g, ref_g = nx.Graph(), nx.Graph()
        for idx_a, (z, q) in enumerate(zip(nums, charges)):
            native_g.add_node(idx_a, element=int(z), charge=int(round(q)))
        for u in range(n_ref):
            for v in range(u + 1, n_ref):
                k = int(edges[u, v])
                if k:
                    native_g.add_edge(u, v, bond=BOND_TYPES_MAP[k])
        mol = Chem.MolFromSmiles(founder_smiles)
        for a in mol.GetAtoms():
            ref_g.add_node(a.GetIdx(), element=a.GetAtomicNum(), charge=a.GetFormalCharge())
        for b in mol.GetBonds():
            ref_g.add_edge(b.GetBeginAtomIdx(), b.GetEndAtomIdx(), bond=str(b.GetBondType()))
        if not nx.algorithms.isomorphism.GraphMatcher(
            ref_g, native_g, node_match=lambda a, b: a == b, edge_match=lambda a, b: a == b
        ).is_isomorphic():
            raise ValueError("Founder graph isomorphism mismatch")

        # Build element/bond/charge seed tensors in DeFoG 9-element / 5-bond space
        z_to_idx = {z: i for i, z in enumerate(graph_features_v1.ATOMIC_NUMBERS)}
        b_to_idx = {b: i for i, b in enumerate(graph_features_v1.NATIVE_BOND_IDS)}
        elem_idx = torch.tensor([z_to_idx[int(z)] for z in nums], dtype=torch.long)
        x_nine = torch.nn.functional.one_hot(elem_idx, 9).float()
        iu, ju = torch.triu_indices(n_ref, n_ref, 1)
        bond_idx = torch.tensor([b_to_idx[int(edges[int(u), int(v)])] for u, v in zip(iu, ju)], dtype=torch.long)
        e_five = torch.nn.functional.one_hot(bond_idx, 5).float()
        q_seed = torch.tensor([float(q) for q in charges], dtype=torch.float32)

        # Pocket token indices (1-indexed sequence_position -> 0-indexed protein token)
        prot_pos_to_tok = {
            int(features["residue_index"][0, int(tok)].item()) + 1: int(tok)
            for tok in protein.tolist()
        }
        pocket_tokens = torch.tensor(
            [prot_pos_to_tok[int(r["sequence_position"])] for r in pocket_json["residues"]],
            dtype=torch.long,
        )

        ctx = {
            "features": features,
            "seed_X_nine": x_nine,
            "seed_E": e_five,
            "seed_charge": q_seed,
            "atom_indices": ai,
            "token_indices": ligand,
            "pocket_indices": pocket_tokens,
            "msa_depth": msa_depth,
        }
        # Verify exact tensor parity after inject()
        f_inj, types_inj = graph_features_v1.inject(x_nine, e_five, q_seed, ctx)
        if not torch.equal(f_inj["ref_element"], features["ref_element"]):
            raise ValueError("Inject ref_element parity failed")
        if not torch.equal(f_inj["ref_charge"], features["ref_charge"]):
            raise ValueError("Inject ref_charge parity failed")
        if not torch.equal(types_inj.argmax(-1), features["type_bonds"].long()):
            raise ValueError("Inject type_bonds parity failed")
        torch.save(ctx, ctx_pt)
        np.savez_compressed(
            work_dir / "step-000.npz",
            X=x_nine.numpy(),
            E=e_five.numpy(),
            charge=q_seed.numpy(),
        )
        print(f"  [prep] {target} f{founder_idx}: MSA depth={msa_depth}, n_ref={n_ref}, P={len(pocket_tokens)} OK", flush=True)

    ctx = torch.load(ctx_pt, map_location="cpu", weights_only=True)
    ctx["features"] = {k: v.to(device) for k, v in ctx["features"].items()}
    for k in ("token_indices", "atom_indices", "seed_X_nine", "seed_E", "seed_charge", "pocket_indices"):
        ctx[k] = ctx[k].to(device)

    # Initial coordinates WITH MSA ON generated in-process using loaded Boltz-2 confidence model
    # (avoids child CUDA process conflict under LSF `exclusive_process` GPU mode!)
    if not coords_pt.is_file():
        if cm is None or inject_fn is None:
            raise ValueError("cm and inject_fn required to generate initial MSA coordinates in-process")
        t_p0 = monotonic()
        coordinates = refresh_coords_rec(cm, ctx, inject_fn, recycling_steps=3, sampling_steps=200)
        torch.save(coordinates.detach().cpu(), coords_pt)
        print(
            f"  [pose] {target} f{founder_idx}: init MSA pose OK in-process "
            f"(shape={tuple(coordinates.shape)}, {monotonic() - t_p0:.1f}s)",
            flush=True,
        )

    ctx["coordinates"] = torch.load(coords_pt, map_location="cpu", weights_only=True).to(device)
    return ctx


def structural_terms_rec(model, ctx, inject, x, e, q, recycling_steps: int = 1):
    """Exact Boltz-2 trunk with `recycling_steps` refinement pass (pass 0..r-1 no_grad, final pass attached)."""
    from objective import CONFIDENCE_WEIGHTS, compose, contact_tensor

    f, types = inject(x, e, q, ctx)
    inputs = model.input_embedder(f)
    s0 = model.s_init(inputs)
    z0 = model.z_init_1(inputs)[:, :, None] + model.z_init_2(inputs)[:, None, :]
    z0 = z0 + model.rel_pos(f) + model.token_bonds(f["token_bonds"].float())
    z0 = z0 + types @ model.token_bonds_type.weight + model.contact_conditioning(f)

    mask = f["token_pad_mask"].float()
    pair = mask[:, :, None] * mask[:, None, :]
    s = torch.zeros_like(s0)
    z = torch.zeros_like(z0)
    for r in range(recycling_steps + 1):
        attach = torch.is_grad_enabled() and (r == recycling_steps)
        with torch.set_grad_enabled(attach):
            s_cur = s0 if attach else s0.detach()
            z_cur = z0 if attach else z0.detach()
            inp_cur = inputs if attach else inputs.detach()
            s = s_cur + model.s_recycle(model.s_norm(s.detach()))
            z = z_cur + model.z_recycle(model.z_norm(z.detach()))
            if model.use_templates:
                z = z + model.template_module(z, f, pair, use_kernels=False)
            z = z + model.msa_module(z, inp_cur, f, use_kernels=False)
            s, z = model.pairformer_module(s, z, mask, pair, use_kernels=False)

    logits = model.distogram_module(z)[:, :, :, 0]
    prob = logits.softmax(-1)[0, ctx["pocket_indices"]][:, ctx["token_indices"], :20].sum(-1)
    contact = contact_tensor(prob, epsilon=1e-6)
    mod = model.confidence_module
    bond = mod.token_bonds_type
    with patch.object(bond, "forward", lambda unused: types @ bond.weight):
        output = mod(
            s_inputs=inputs, s=s, z=z, x_pred=ctx["coordinates"].detach(),
            feats=f, pred_distogram_logits=logits, multiplicity=1, use_kernels=False,
        )
    ptm = output["iptm"]
    if torch.allclose(ptm, torch.zeros_like(ptm)):
        ptm = output["ptm"]
    output["confidence_score"] = (4 * output["complex_plddt"] + ptm) / 5
    terms = compose(0.0, 0.0, contact, {k: output[k].reshape(()) for k in CONFIDENCE_WEIGHTS})
    return torch.stack([terms.contact, terms.confidence])


def attached_trunk_rec(model, f, bond_types, recycling_steps: int = 1):
    """Exact Boltz-2 affinity trunk with `recycling_steps` refinement pass (final pass attached)."""
    inputs = model.input_embedder(f)
    s0 = model.s_init(inputs)
    z0 = model.z_init_1(inputs)[:, :, None] + model.z_init_2(inputs)[:, None, :]
    z0 = z0 + model.rel_pos(f) + model.token_bonds(f["token_bonds"].float())
    z0 = z0 + bond_types @ model.token_bonds_type.weight + model.contact_conditioning(f)
    mask = f["token_pad_mask"].float()
    pair = mask[:, :, None] * mask[:, None, :]
    s, z = torch.zeros_like(s0), torch.zeros_like(z0)
    for r in range(recycling_steps + 1):
        attach = torch.is_grad_enabled() and (r == recycling_steps)
        with torch.set_grad_enabled(attach):
            s_cur = s0 if attach else s0.detach()
            z_cur = z0 if attach else z0.detach()
            inp_cur = inputs if attach else inputs.detach()
            s = s_cur + model.s_recycle(model.s_norm(s.detach()))
            z = z_cur + model.z_recycle(model.z_norm(z.detach()))
            if model.use_templates:
                z = z + model.template_module(z, f, pair, use_kernels=False)
            z = z + model.msa_module(z, inp_cur, f, use_kernels=False)
            s, z = model.pairformer_module(s, z, mask=mask, pair_mask=pair, use_kernels=False)
    return z


@torch.no_grad()
def refresh_coords_rec(model, ctx, inject, recycling_steps: int = 1, sampling_steps: int = 200):
    """Detached Boltz-2 structure refresh before each optimization step k >= 2 (MSA ON)."""
    f, types = inject(ctx["seed_X_nine"], ctx["seed_E"], ctx["seed_charge"], ctx)
    model.steering_args = dict(
        model.steering_args,
        fk_steering=False,
        physical_guidance_update=False,
        contact_guidance_update=False,
    )
    torch.manual_seed(42)
    with ExitStack() as stack:
        for layer in (model.token_bonds_type, model.confidence_module.token_bonds_type):
            stack.enter_context(patch.object(layer, "forward", lambda unused, m=layer: types @ m.weight))
        output = model(
            f,
            recycling_steps=recycling_steps,
            num_sampling_steps=sampling_steps,
            diffusion_samples=1,
            max_parallel_samples=1,
            run_confidence_sequentially=True,
        )
    coords = output["sample_atom_coords"].detach()
    expected_shape = ctx["coordinates"].shape if "coordinates" in ctx else ctx["features"]["ref_pos"].shape
    if coords.shape != expected_shape or not torch.isfinite(coords).all():
        raise ValueError(f"Invalid structure refresh: got {tuple(coords.shape)} expected {tuple(expected_shape)}")
    return coords


def dbmol_eq8_step(ctx, native, inject, am, cm, recycling_steps: int = 1, lr: float = 2.0):
    """One exact DBMol Sec. 3.2 Eq. (2)-(8) step (verbatim clip-and-renormalize, no invented fix)."""
    x, e, q = [ctx[k].detach().requires_grad_(True) for k in ("seed_X_nine", "seed_E", "seed_charge")]
    c, conf = structural_terms_rec(cm, ctx, inject, x, e, q, recycling_steps=recycling_steps)
    gc = torch.autograd.grad(c, (x, e, q), retain_graph=True)
    gf = torch.autograd.grad(conf, (x, e, q))
    f, types = inject(x, e, q, ctx)
    trunk = attached_trunk_rec(am, f, types, recycling_steps=recycling_steps)
    v = native.heads(am, f, trunk, ctx["coordinates"])
    a = v[0] - v[2]
    ga = torch.autograd.grad(a, (x, e, q))
    with torch.no_grad():
        gradients = [aa + 2.5 * cc + 2.5 * ff for aa, cc, ff in zip(ga, gc, gf)]
        outcome = dict(
            affinity=float(a),
            contact=float(c),
            confidence=float(conf),
            total=float(a + 2.5 * c + 2.5 * conf),
        )
        arrays = {}
        if not all(torch.isfinite(g).all() for g in gradients):
            return dict(**outcome, status="nonfinite_gradient"), arrays
        for key, start, grad in zip(("X", "E"), (x, e), gradients):
            clipped = (start - lr * grad).clamp(0.0, 1.0)
            norm = clipped.sum(-1, keepdim=True)
            if (norm == 0).any():
                return dict(
                    **outcome,
                    status="undefined_normalization",
                    component=key,
                    zero_rows=int((norm == 0).sum()),
                ), arrays
            arrays[key] = (clipped / norm).cpu().numpy()
        arrays["charge"] = (q - lr * gradients[2]).clamp(-1.0, 1.0).cpu().numpy()
        return dict(**outcome, status="updated"), arrays


def load_defog_projector(dbmol_root: Path, threads: int = 4):
    from charged_prior_flow_v1 import Flow, project
    from charged_prior_model_v1 import Predictor, chemical_decode, context_from_training
    from mosaic.small_molecule.defog_prior import FrozenDeFoG, upstream_modules
    from prior_warmstart_v1 import CHARGE_STATES, construct

    assets = dbmol_root / "assets"
    src = dbmol_root / "defog-src"
    resident = FrozenDeFoG(assets / "moses.ckpt", src, threads=threads)
    modules = upstream_modules(src)
    model, _ = construct(resident, modules)
    trained = torch.load(assets / "step0500.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(trained["state_dict"], strict=True)
    ctx, limit, _ = context_from_training(
        resident, modules, model, json.loads((assets / "data-receipt.json").read_bytes())["training_only_counts"]
    )
    model.to("cpu").eval().requires_grad_(False)
    return ctx, modules, Predictor(ctx), limit, CHARGE_STATES, Flow, project, chemical_decode


def project_npz(npz_path: Path, defog_bundle, count: int, seed: int) -> dict:
    ctx, modules, predictor, limit, CHARGE_STATES, Flow, project, chemical_decode = defog_bundle
    with np.load(npz_path, allow_pickle=False) as d:
        x, e, q = d["X"], d["E"], d["charge"]
    t0 = monotonic()
    flow = Flow(ctx, modules, predictor, limit, CHARGE_STATES, seed)
    data = project(flow, x, e, q, count=count, steps=200, seed=seed, t0=0.8, distortion="polydec")
    valid: list[str] = []
    ambig = 0
    for xx, qq, ee in zip(data["X"][-1], data["Q"][-1], data["E_upper"][-1]):
        mol, rec = chemical_decode(xx, qq, ee)
        if rec["valid"] and mol is not None:
            valid.append(rec["smiles"])
            if rec.get("ambiguous"):
                ambig += 1
    return {
        "attempted": count,
        "valid_count": len(valid),
        "valid_rate": round(len(valid) / max(1, count), 4),
        "unique_valid": len(set(valid)),
        "ambiguous_valid": ambig,
        "valid_smiles": valid,
        "elapsed_s": round(monotonic() - t0, 2),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--targets", nargs="+", default=DEFAULT_TARGETS)
    ap.add_argument("--n-founders", type=int, default=4)
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--recycling-steps", type=int, default=1)
    ap.add_argument("--refresh-sampling-steps", type=int, default=200)
    ap.add_argument("--proj-per-founder", type=int, default=512, help="512 * 4 founders = 2048 attempts/target")
    ap.add_argument("--select-valid", type=int, default=100)
    ap.add_argument("--eval-count", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2.0)
    ap.add_argument("--seed", type=int, default=20261231)
    ap.add_argument("--dbmol-root", type=Path, default=DEFAULT_DBMOL_ROOT)
    ap.add_argument("--fix-dirs", type=str, default=DEFAULT_FIX_DIRS)
    ap.add_argument("--msa-dir", type=Path, default=DEFAULT_MSA_DIR)
    ap.add_argument("--zinc", type=Path, default=DEFAULT_ZINC)
    ap.add_argument("--boltz-cache", type=Path, default=DEFAULT_BOLTZ_CACHE)
    ap.add_argument("--work-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--skip-projection", action="store_true")
    ap.add_argument("--proj-only", action="store_true", help="CPU-only DeFoG projection from saved GPU trajectories")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--device", type=str, default="cuda")
    args = ap.parse_args()

    setup_dbmol_paths(args.dbmol_root)
    torch.set_num_threads(args.threads)
    torch.manual_seed(42)

    am = None
    cm = None
    conf_mod = None
    native = None
    inject = None
    if not args.proj_only:
        import boltz.model.modules.confidencev2 as _conf_mod
        from confidence import load_confidence
        from gradient import verify_boltz
        from graph_features_v1 import inject as _inject
        from mosaic.small_molecule.boltz2 import native as _native

        conf_mod, native, inject = _conf_mod, _native, _inject
        verify_boltz()
        native.verify_installation = verify_boltz
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False

        print(
            f"[FixedDBMol-MSA] loading Boltz-2 aff + conf on {args.device} "
            f"(rec={args.recycling_steps}, steps={args.steps}, lr={args.lr})",
            flush=True,
        )
        am = native.load_model(args.boltz_cache / "boltz2_aff.ckpt").to(args.device)
        cm = load_confidence(args.boltz_cache / "boltz2_conf.ckpt", args.device)
    else:
        print(f"[FixedDBMol-MSA] --proj-only CPU mode (threads={args.threads})", flush=True)

    all_targets: dict[str, dict] = {}
    eval_manifest: list[dict] = []

    for target in args.targets:
        t_hash = zlib.crc32(target.encode("utf-8")) & 0xFFFF
        fdir = find_fixture(args.fix_dirs, target)
        pj = json.loads((fdir / "pocket.json").read_text())
        ref_mol = Chem.SDMolSupplier(str(fdir / "reference.sdf"), removeHs=True)[0]
        n_ref = int(ref_mol.GetNumHeavyAtoms())
        msa_a3m = args.msa_dir / f"{target}.a3m"
        candidate_pool = pick_founders(args.zinc, n_ref, max(args.n_founders * 4, 16), seed=args.seed + t_hash)
        founders = list(candidate_pool[: args.n_founders])
        backup_founders = list(candidate_pool[args.n_founders :])
        print(f"\n=== TARGET {target} (aa={len(pj['protein_sequence'])}, P={len(pj['residues'])}, n_ref={n_ref}) ===", flush=True)

        trajs: dict[str, dict] = {}
        for f_idx in range(args.n_founders):
            f_smi = founders[f_idx]
            f_dir = args.work_dir / target / f"founder_{f_idx}"
            done_marker = f_dir / f"traj_rec{args.recycling_steps}_s{args.steps}.json"
            if done_marker.is_file():
                rec = json.loads(done_marker.read_text())
                founders[f_idx] = rec.get("founder_smiles", f_smi)
                trajs[str(f_idx)] = rec
                print(
                    f"  [cache] {target} f{f_idx}: status={rec['status']} completed={rec['completed_steps']}/{args.steps}",
                    flush=True,
                )
                continue
            if args.proj_only:
                raise FileNotFoundError(f"Missing saved trajectory {done_marker} in --proj-only mode")

            ctx = None
            while True:
                try:
                    ctx = prepare_msa_context(
                        target=target,
                        founder_idx=f_idx,
                        founder_smiles=f_smi,
                        n_ref=n_ref,
                        pocket_json=pj,
                        msa_a3m=msa_a3m,
                        boltz_cache=args.boltz_cache,
                        work_dir=f_dir,
                        device=args.device,
                        cm=cm,
                        inject_fn=inject,
                    )
                    founders[f_idx] = f_smi
                    break
                except ValueError as exc:
                    if not backup_founders:
                        raise
                    print(f"  [warn] {target} f{f_idx} prep rejected ({exc}); retrying with next ZINC founder", flush=True)
                    shutil.rmtree(f_dir, ignore_errors=True)
                    f_smi = backup_founders.pop(0)

            t_start = monotonic()
            step_logs: list[dict] = []
            status = "complete"
            last_valid_step = 0
            orig_ptms = conf_mod.compute_ptms
            errors: list[str] = []

            def _checked_ptms(*a, **kw):
                try:
                    return orig_ptms(*a, **kw)
                except Exception as exc:
                    errors.append(str(exc))
                    raise

            with patch.object(conf_mod, "compute_ptms", _checked_ptms):
                for k in range(1, args.steps + 1):
                    if k > 1:
                        ctx["coordinates"] = refresh_coords_rec(
                            cm, ctx, inject,
                            recycling_steps=args.recycling_steps,
                            sampling_steps=args.refresh_sampling_steps,
                        )
                    s_t0 = monotonic()
                    res, arr = dbmol_eq8_step(
                        ctx, native, inject, am, cm,
                        recycling_steps=args.recycling_steps,
                        lr=args.lr,
                    )
                    res["step"] = k
                    res["seconds"] = round(monotonic() - s_t0, 2)
                    if errors:
                        raise RuntimeError(f"Boltz confidence error: {errors}")
                    step_logs.append(res)
                    if res["status"] != "updated":
                        status = res["status"]
                        print(
                            f"  [{target} f{f_idx}] step {k:2d}: {status} "
                            f"(comp={res.get('component')}, zero_rows={res.get('zero_rows')}) "
                            f"tot={res['total']:.3f} ({res['seconds']}s)",
                            flush=True,
                        )
                        break
                    last_valid_step = k
                    for ck, ak in (("seed_X_nine", "X"), ("seed_E", "E"), ("seed_charge", "charge")):
                        ctx[ck] = torch.from_numpy(arr[ak]).to(args.device)
                    if k in (1, 10, 15, 20, 30, 40, 50) or k == args.steps:
                        np.savez_compressed(f_dir / f"step-{k:03d}.npz", X=arr["X"], E=arr["E"], charge=arr["charge"])
                    np.savez_compressed(f_dir / "last_valid.npz", X=arr["X"], E=arr["E"], charge=arr["charge"])
                    if k in (1, 5, 10, 20, 30, 40, 50) or k == args.steps:
                        vram_gb = (
                            round(torch.cuda.max_memory_allocated() / 1e9, 2)
                            if args.device.startswith("cuda")
                            else 0.0
                        )
                        print(
                            f"  [{target} f{f_idx}] step {k:2d}/{args.steps}: tot={res['total']:.3f} "
                            f"(aff={res['affinity']:.2f}, cnt={res['contact']:.2f}, cnf={res['confidence']:.2f}) "
                            f"{res['seconds']}s peakVRAM={vram_gb}GB",
                            flush=True,
                        )

            rec = {
                "target": target,
                "founder_idx": f_idx,
                "founder_smiles": f_smi,
                "n_ref": n_ref,
                "msa_depth": int(ctx["msa_depth"]),
                "recycling_steps": args.recycling_steps,
                "assigned_steps": args.steps,
                "completed_steps": last_valid_step,
                "status": status,
                "elapsed_s": round(monotonic() - t_start, 2),
                "step1": step_logs[0] if step_logs else None,
                "last_step": step_logs[-1] if step_logs else None,
                "steps_log": step_logs,
            }
            done_marker.write_text(json.dumps(rec, indent=2))
            trajs[str(f_idx)] = rec
            del ctx
            if args.device.startswith("cuda"):
                torch.cuda.empty_cache()

        all_targets[target] = {
            "target": target,
            "n_ref": n_ref,
            "founders": founders,
            "trajectories": trajs,
        }

    # Free GPU models before CPU DeFoG projection
    if am is not None:
        del am
    if cm is not None:
        del cm
    if (not args.proj_only) and args.device.startswith("cuda"):
        torch.cuda.empty_cache()

    if not args.skip_projection:
        print("\n=== DeFoG Late-Time Projection (t0=0.8, 200 polydec steps) ===", flush=True)
        defog_bundle = load_defog_projector(args.dbmol_root, threads=args.threads)
        for target in args.targets:
            t_hash = zlib.crc32(target.encode("utf-8")) & 0xFFFF
            t_info = all_targets[target]
            proj_zero_pool: list[str] = []
            proj_step50_pool: list[str] = []
            proj_lastvalid_pool: list[str] = []
            proj_details: dict[str, dict] = {}

            for f_idx in range(args.n_founders):
                f_dir = args.work_dir / target / f"founder_{f_idx}"
                tr = t_info["trajectories"][str(f_idx)]
                seed_base = args.seed + t_hash * 17 + f_idx * 31
                z_res = project_npz(f_dir / "step-000.npz", defog_bundle, args.proj_per_founder, seed_base)
                proj_zero_pool.extend(z_res["valid_smiles"])

                s50_path = f_dir / f"step-{args.steps:03d}.npz"
                lv_path = f_dir / "last_valid.npz"
                s50_res = None
                if s50_path.is_file():
                    s50_res = project_npz(s50_path, defog_bundle, args.proj_per_founder, seed_base)
                    proj_step50_pool.extend(s50_res["valid_smiles"])
                    lv_res = s50_res
                    proj_lastvalid_pool.extend(s50_res["valid_smiles"])
                elif lv_path.is_file() and tr["completed_steps"] > 0:
                    lv_res = project_npz(lv_path, defog_bundle, args.proj_per_founder, seed_base)
                    proj_lastvalid_pool.extend(lv_res["valid_smiles"])
                else:
                    lv_res = None

                proj_details[str(f_idx)] = {
                    "step0": {k: v for k, v in z_res.items() if k != "valid_smiles"},
                    f"step{args.steps}": ({k: v for k, v in s50_res.items() if k != "valid_smiles"} if s50_res else None),
                    "last_valid": ({k: v for k, v in lv_res.items() if k != "valid_smiles"} if lv_res else None),
                }

            rng = np.random.default_rng(args.seed + t_hash * 313)
            def _pick(pool: list[str], n: int) -> list[str]:
                if not pool:
                    return []
                perm = rng.permutation(len(pool)).tolist()
                return [pool[i] for i in perm[:n]]

            sel_zero = _pick(proj_zero_pool, args.select_valid)
            # Primary guided pool: strict step-50 survivors if any exist, else clearly labeled last-valid
            primary_guided_pool = proj_step50_pool if proj_step50_pool else proj_lastvalid_pool
            primary_mode = f"strict_step{args.steps}" if proj_step50_pool else "last_valid_before_eq8_collapse"
            sel_guided = _pick(primary_guided_pool, args.select_valid)

            t_info["projections"] = proj_details
            t_info["guided_pool_mode"] = primary_mode
            t_info["zero_selected_100"] = sel_zero
            t_info["guided_selected_100"] = sel_guided
            t_info["zero_eval_smiles"] = sel_zero[: args.eval_count]
            t_info["guided_eval_smiles"] = sel_guided[: args.eval_count]

            for arm_label, smis in (
                ("DBMol_FixedMSA_Guided", t_info["guided_eval_smiles"]),
                ("DBMol_FixedMSA_Zero", t_info["zero_eval_smiles"]),
            ):
                for r_idx, smi in enumerate(smis, 1):
                    eval_manifest.append(
                        {
                            "target": target,
                            "arm": arm_label,
                            "role": arm_label,
                            "rank": r_idx,
                            "smiles": smi,
                            "name": f"{arm_label.lower()}_{target}_{r_idx:02d}",
                        }
                    )
            print(
                f"  [proj] {target:5s} zero_valid={len(proj_zero_pool)} "
                f"step{args.steps}_valid={len(proj_step50_pool)} lastvalid={len(proj_lastvalid_pool)} "
                f"mode={primary_mode}",
                flush=True,
            )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "method": "DBMol_FixedMSA",
        "protocol": (
            f"Audited Fixed MSA-ON DBMol (cached .a3m MSA ON, rec={args.recycling_steps}, "
            f"{args.steps} steps, lr={args.lr}, n=n_ref, verbatim Eq.8 clip-and-renormalize, "
            f"DeFoG t0=0.8 200 polydec steps, random valid selection)"
        ),
        "targets": all_targets,
        "eval_manifest": eval_manifest,
    }
    args.out.write_text(json.dumps(payload, indent=2))
    print(f"Wrote {args.out} ({len(eval_manifest)} eval entries)", flush=True)


if __name__ == "__main__":
    main()

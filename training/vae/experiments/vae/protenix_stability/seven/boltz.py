"""Boltz-2 structural contact and affinity on the shared BRD4 latent panel.

Both checkpoints receive the same element, expected charge, connectivity and
typed-bond marginals. Each uses its own native trunk. The contact reduction
matches Mosaic's NativeContactLoss on Boltz's own distance bins. Affinity is
the checkpoint's ensemble-mean continuous value at a fixed predicted pose.
All other native atom features, crop and token mappings are held fixed.
"""

from contextlib import contextmanager
import math
from pathlib import Path

import torch

from latentmol.boltz.adapter import adapt_graph
from latentmol.boltz.contact_projection import contact_distogram_float64
from latentmol.boltz.contracts import AFFINITY_SHA256, BOLTZ_COMMIT, PreparedComplex
from latentmol.boltz.dbmol_model import load_confidence_model, one_distogram
from latentmol.boltz.model import attached_trunk, install_eval_checkpoints, load_affinity_model, native_heads
from latentmol.experiments import file_sha256, write_json
from latentmol.representation import GraphSpec, HardGraphBatch, RelaxedGraph


CONTEXT = Path("/zhome/95/e/206121/mosaic-runs/20261021-brd4-jq1-25-01/prepare/payload/prepared/context.pt")
CONTEXT_SHA = "a18a331269170aac3281b0a2ecad313aab81756c9b77e048d7e2cbaa4d8f1093"
POCKET_SHA = "9376c715eaf5b48689fb3e995b00d7820601a7776970df66bd7e7cff3b13ee43"
WEIGHTS = Path("/work3/s234818/latentmol/cache/boltz2")
CONFIDENCE_SHA = "090e82ac8c92f5e943fa1b39e7410a44027bea7243c0bbb3caa67a77fc1428e1"


def make_complex(context, spec, active):
    """Restore the chain-order atom correspondence, including noncontiguous VAE slots."""
    if (context["version"] != "mosaic-boltz-fixed-pose-v1" or context["n_atoms"] != 25
            or active.shape != (spec.max_nodes,) or active.dtype != torch.bool or int(active.sum()) != 25):
        raise ValueError("Require 25 occupied slots and the native 25-slot BRD4 pose")
    active = active.cpu()
    slots = active.nonzero().flatten()
    native_pocket = context["pocket"]
    audit = native_pocket["pocket_pose_audit"]
    if (native_pocket["pocket_definition_sha256"] != POCKET_SHA or audit["status"] != "passed"
            or native_pocket["diffusion_gradient"] is not False or audit["coordinates_detached"] is not True):
        raise ValueError("Pocket identity or native pose audit differs")
    pocket = torch.as_tensor(audit["native_pocket_token_indices"], dtype=torch.long)
    f = context["features"]
    if (pocket.numel() != 19 or pocket.unique().numel() != 19 or not f["token_pad_mask"][0, pocket].bool().all()
            or (f["mol_type"][0, pocket] != 0).any()
            or (f["residue_index"][0, pocket] + 1).tolist() != audit["protein_sequence_positions"]):
        raise ValueError("Pocket indices must select the same 19 protein residues after native cropping")

    ai = torch.full((spec.max_nodes,), -1, dtype=torch.long)
    ti = ai.clone()
    ai[active], ti[active] = context["atom_indices"], context["token_indices"]
    atoms = torch.zeros((1, spec.max_nodes), dtype=torch.long)
    atoms[0, active] = spec.atomic_numbers.index(6)
    charges = torch.full_like(atoms, spec.formal_charges.index(0))
    bonds = torch.zeros((1, spec.max_nodes, spec.max_nodes), dtype=torch.long)
    bonds[0, slots[:-1], slots[1:]] = bonds[0, slots[1:], slots[:-1]] = spec.bond_names.index("SINGLE")
    value = PreparedComplex(f, context["coordinates"], ai, ti, HardGraphBatch(atoms, charges, bonds),
                            spec, {"boltz_commit": BOLTZ_COMMIT})
    # Checks native protein/ligand separation, all integer typed bonds, charges,
    # elements and connectivity against the original, independently prepared C25.
    value.validate()
    return value, pocket


def hard_founder(founder, context):
    """Assemble the separately saved 25-atom hard founder in decoder slot order."""
    fixed = context.spec
    fs = GraphSpec.from_dict(founder["spec"])
    if fs.max_nodes != 25 or any(getattr(fs, field) != getattr(fixed, field)
                                 for field in ("atomic_numbers", "formal_charges", "bond_names")):
        raise ValueError("Founder graph vocabulary differs from the frozen VAE")
    ids = context.active.nonzero().flatten()
    hard = HardGraphBatch(*(v.clone() for v in (context.seed.atoms, context.seed.charges, context.seed.bonds)))
    hard.atoms[0, ids] = torch.as_tensor(founder["atoms"])
    hard.charges[0, ids] = torch.as_tensor(founder["charges"])
    hard.bonds[0, ids[:, None], ids[None, :]] = torch.as_tensor(founder["bonds"])
    if (not torch.equal(hard.atoms[0] != 0, context.active)
            or not torch.equal(hard.bonds, hard.bonds.transpose(1, 2))
            or hard.bonds.diagonal(dim1=1, dim2=2).any()):
        raise ValueError("Malformed fixed-slot founder")
    return hard.to_relaxed(fixed)


def contact_loss(logits, ligand, pocket):
    """Use only whole distance bins with upper edge strictly below 8 angstrom."""
    logits = one_distogram(logits)
    if logits.shape[-1] != 64:
        raise ValueError("Expected the pinned 64-class Boltz distogram")
    upper = torch.linspace(2., 22., 63, dtype=logits.dtype, device=logits.device)
    n_under = int((upper < 8.).sum().item())
    rows = logits[0, ligand[:, None], pocket[None, :], :]
    contacts = rows.softmax(-1)[..., :n_under].sum(-1)
    return -contacts.amax(-1).mean()


@torch.no_grad()
def integer_trunk(network, features):
    """Run the original integer lookup at identical features and detached geometry."""
    flags = ("skip_run_structure", "confidence_prediction", "affinity_prediction")
    saved = [getattr(network, flag) for flag in flags]
    try:
        network.skip_run_structure, network.confidence_prediction, network.affinity_prediction = True, False, False
        return network(features, recycling_steps=0)
    finally:
        for flag, previous in zip(flags, saved, strict=True):
            setattr(network, flag, previous)


@contextmanager
def open_scorer(name, *, plan, native, model, active, founder, out):
    """Yield a differentiable Torch objective with hard-graph parity recorded for reference."""
    if name not in ("boltz_contact", "boltz_affinity") or not torch.cuda.is_available():
        raise ValueError("Require a native Boltz scorer in an allocated CUDA process")
    if native["pocket_sha256"] != POCKET_SHA or file_sha256(CONTEXT) != CONTEXT_SHA:
        raise ValueError("Boltz pose and shared pocket must match their archived identities")
    # Each worker owns one checkpoint. Use the FP32 matmul policy from the
    # archived native gradient checks at both sides of every latent difference.
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    context, pocket = make_complex(torch.load(CONTEXT, map_location="cpu", weights_only=True), model.spec, active)
    founder_graph = hard_founder(founder, context)
    device = torch.device("cuda")
    context = context.to(device)
    pocket = pocket.to(device)
    ligand = context.slot_to_token[context.active]
    structural = name == "boltz_contact"
    weight = WEIGHTS / ("boltz2_conf.ckpt" if structural else "boltz2_aff.ckpt")
    sha = CONFIDENCE_SHA if structural else AFFINITY_SHA256
    network = (load_confidence_model(dict(path=str(weight), sha256=sha)) if structural
               else load_affinity_model(weight)).to(device)
    rematerialization = install_eval_checkpoints(network)

    def features(graph):
        on_gpu = RelaxedGraph(*(v.to(device=device, dtype=torch.float32)
                                for v in (graph.atoms, graph.charges, graph.bonds)))
        return adapt_graph(on_gpu, context)

    def score(graph):
        f, bonds = features(graph)
        _, _, pair = attached_trunk(network, f, bonds, recycling_steps=0)
        if structural:
            logits = contact_distogram_float64(network.distogram_module, pair)
            loss = contact_loss(logits, ligand, pocket)
        else:
            loss = native_heads(network, f, pair, context.coordinates)["affinity_pred_value"].reshape(())
        # Torch copy keeps the GPU VJP connected to the CPU decoder.
        return loss.to(graph.atoms.device), {}

    receipt = dict(model=name, weights_path=str(weight), weights_sha256=sha, boltz_commit=BOLTZ_COMMIT,
                   context_path=str(CONTEXT), context_sha256=CONTEXT_SHA, pocket_sha256=POCKET_SHA,
                   native_pocket_tokens=pocket.tolist(), ligand_tokens=ligand.tolist(), recycling_steps=0,
                   tf32_matmul=False, tf32_cudnn=False,
                   fixed_geometry="native predicted C25 pose; shared founder chemistry mapped to its frozen slots",
                   diffusion_gradient=False, checkpointing=rematerialization, graph_spec=context.spec.to_dict(),
                   objective=("negative mean per-ligand best pocket contact P(whole bin upper edge < 8 A)"
                              if structural else "continuous native affinity_pred_value, no molecular-weight correction"),
                   hard_parity={}, numerical_parity_gates_run=False)
    with torch.no_grad():
        for label, graph in (("prep_carbon_chain", context.seed.to_relaxed(model.spec)), ("founder", founder_graph)):
            f, types = features(graph)
            f["type_bonds"] = types.argmax(-1).to(context.features["type_bonds"])
            native_out = integer_trunk(network, f)
            reference = (contact_loss(native_out["pdistogram"].double(), ligand, pocket) if structural
                         else native_heads(network, f, native_out["z"], context.coordinates)["affinity_pred_value"])
            expected = float(reference.reshape(()))
            actual = float(score(graph)[0])
            if not math.isfinite(expected) or not math.isfinite(actual):
                raise ValueError(f"Nonfinite native or attached hard {label} score for {name}")
            difference = abs(expected - actual)
            receipt["hard_parity"][label] = dict(integer=expected, relaxed_one_hot=actual,
                                                 absolute_difference=difference,
                                                 passed=difference <= 1e-4 + 1e-4 * abs(expected))
            write_json(Path(out) / "boltz_identity.json", receipt)
    yield score

"""Depict recorded hard molecules and replay the frozen VAE for latent-only records."""

from contextlib import ExitStack, contextmanager
import hashlib
import json
from pathlib import Path
import sys
import tarfile
import tempfile

import numpy as np
from rdkit import Chem
from rdkit.Chem import rdDepictor
from rdkit.Chem.Draw import rdMolDraw2D

from source import atomic, read


def saved_decodes(cache, contract):
    replay_cache = cache.parent / "molecule-replay.json"
    protocol = {k: contract[k] for k in ("archive", "checkpoint", "block")}
    prior = read(replay_cache) if replay_cache.exists() else {}
    return prior["states"] if prior.get("protocol") == protocol else {}


def decode_key(latent, block, reference_block):
    key = hashlib.sha256(np.asarray(latent, dtype="<f4").tobytes()).hexdigest()
    return key if block == reference_block else f"{block}:{key}"


def circular_layout(mol):
    # Degenerate invalid graphs can defeat RDKit's layout. Keep every atom and bond.
    count = mol.GetNumAtoms()
    conformer = Chem.Conformer(count)
    conformer.Set3D(False)
    radius = max(1., count / 5.)
    for index, angle in enumerate(np.linspace(0., 2. * np.pi, count, endpoint=False)):
        conformer.SetAtomPosition(index, (radius * np.cos(angle), radius * np.sin(angle), 0.))
    mol.RemoveAllConformers()
    mol.AddConformer(conformer)


@contextmanager
def frozen_decoder(contract, founder):
    """Use the same checkpoint, graph policy and 25-slot mask as the queued worker."""
    import torch

    artifacts = Path.home() / "mosaic-artifacts"
    sweep = artifacts / "protenix-vae-lr-sweep-20261126a"
    source = artifacts / "protenix-vae-stability-20261126a/source.tar.gz"
    checkpoint = sweep / "checkpoint-000633116.pt"
    block = sweep / "saved-trajectory/arm-07/arms/latent/raw-blocks/states-000000-000099.npz"
    if case := contract.get("initialization_case"):
        block = artifacts / "protenix-vae-hessian-multistart-20261128a" / "founders" / f"initial-{case}.npz"
    for path, field in ((source, "archive"), (checkpoint, "checkpoint"), (block, "block")):
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != contract[field]:
                raise ValueError(f"Molecule replay input differs from the run: {path}")
    with tempfile.TemporaryDirectory() as temp, tarfile.open(source) as archive:
        package = [m for m in archive if m.isfile() and m.name.startswith("src/latentmol/") and m.name.endswith(".py")]
        archive.extractall(temp, members=package, filter="data")
        sys.path.insert(0, str(Path(temp) / "src"))
        try:
            from latentmol.chemistry import inspect_graph, _label_molecule
            from latentmol.evaluation.evaluate import load_model
            from latentmol.graph_policy import graph_from_decoder

            torch.set_num_threads(4)
            model, _ = load_model(checkpoint, "cpu")
            model.eval().requires_grad_(False)
            design = contract["design"]
            if design["temperature_initial"] != 1 or design["temperature_final"] != 1:
                raise ValueError("Unexpected temperature for molecule replay")
            with np.load(block, allow_pickle=False) as saved:
                active = torch.from_numpy(saved["atoms"][0] != 0)
                if active.sum().item() != 25 or not np.array_equal(saved["latent"][0], founder["latent"]):
                    raise ValueError("Unexpected molecule replay founder or occupied slots")
            slots = active.nonzero().flatten().tolist()

            @torch.inference_mode()
            def decode(z):
                point = torch.tensor(z, dtype=torch.float32).reshape(1, 256)
                graph = graph_from_decoder(model.decode(point), model.spec, temperature=1., fixed_active=active)
                atoms, charges, bonds = (v[0].argmax(-1).numpy() for v in (graph.atoms, graph.charges, graph.bonds))
                result = inspect_graph(atoms, charges, bonds, model.spec)
                if result.smiles:
                    return {"smiles": result.smiles}
                mol = _label_molecule(atoms, charges, bonds[np.ix_(slots, slots)], model.spec, slots)
                mol.UpdatePropertyCache(strict=False)
                try:
                    rdDepictor.Compute2DCoords(mol)
                except RuntimeError:
                    circular_layout(mol)
                return {"reason": result.failure_reason, "molblock": Chem.MolToMolBlock(mol, kekulize=False)}

            if decode(founder["latent"]).get("smiles") != founder["smiles"]:
                raise ValueError("Replayed founder differs from its recorded molecule")
            yield decode
        finally:
            sys.path.pop(0)


def draw_structure(mol, prepare):
    drawer = rdMolDraw2D.MolDraw2DSVG(440, 250)
    drawer.drawOptions().prepareMolsBeforeDrawing = prepare
    drawer.DrawMolecule(mol)
    drawer.FinishDrawing()
    return drawer.GetDrawingText()


def structure_svg(record):
    if "smiles" in record:
        mol = Chem.MolFromSmiles(record["smiles"])
    else:
        mol = Chem.MolFromMolBlock(record["molblock"], sanitize=False, removeHs=False)
    if mol is None:
        raise ValueError("Cannot depict a saved molecular graph")
    mol.UpdatePropertyCache(strict=False)
    if "smiles" in record:
        rdDepictor.Compute2DCoords(mol)
        return draw_structure(mol, prepare=True)
    try:
        return draw_structure(mol, prepare=False)
    except RuntimeError:
        circular_layout(mol)
        return draw_structure(mol, prepare=False)


def molecule_view(cache, data):
    """Share one depiction per structure and save latent replays across refreshes."""
    structures, images = {}, {}

    def frame(record, loss):
        identity = record.get("smiles") or record["molblock"]
        key = hashlib.sha256(identity.encode()).hexdigest()
        if key not in structures:
            filename = f"molecule-{key}.svg"
            images[filename] = structure_svg(record)
            structures[key] = dict(image=filename, smiles=record.get("smiles"), reason=record.get("reason"))
        return [key, loss]

    studies = {}
    replay_cache = cache.parent / "molecule-replay.json"
    contract = read(cache / "original/contract.json")
    protocol = {k: contract[k] for k in ("archive", "checkpoint", "block")}
    decoded = saved_decodes(cache, contract)
    previous_count = len(decoded)
    with ExitStack() as stack:
        decoders = {}

        def validate_replay(root):
            arm_contract = read(root / "contract.json")
            if (any(arm_contract[k] != contract[k] for k in ("archive", "checkpoint", "design"))
                    or (not arm_contract.get("initialization_case") and arm_contract["block"] != contract["block"])):
                raise ValueError("Latent replay inputs differ between trajectories")
            return arm_contract

        def replay(arm_contract, founder, latent):
            block = arm_contract["block"]
            key = decode_key(latent, block, contract["block"])
            if key not in decoded:
                if block not in decoders:
                    decoders[block] = stack.enter_context(frozen_decoder(arm_contract, founder))
                decoded[key] = decoders[block](latent)
            return decoded[key]

        for key, run in data["runs"].items():
            trajectories = {arm: [] for arm in run["rows"]}
            studies[key] = dict(title=run["title"], arms=trajectories)
            if run["founder"] is None:
                continue
            root = cache / key
            replay_inputs = None
            start = frame({"smiles": run["founderSmiles"]}, run["founder"])
            for arm, rows in run["rows"].items():
                trajectories[arm].append(start)
                for row in rows:
                    structure = {"smiles": row["smiles"]}
                    if row["smiles"] is None:
                        if replay_inputs is None:
                            replay_inputs = (validate_replay(root), read(root / "founder.json"))
                        saved = read(root / arm / f"step-{row['step']:04d}.json")
                        structure = replay(*replay_inputs, saved["latent"])
                    trajectories[arm].append(frame(structure, row["loss"]))

        for run in data["rateSweep"]:
            root = cache / run["key"]
            arms = {"hessian": [], "gradient": []}
            studies[run["key"]] = dict(title=f"Uncapped · SGD {run['rates']['gradient']:g} / Hessian {run['rates']['hessian']:.5g}",
                                       arms=arms, replayed=True)
            if run["founder"] is None:
                continue
            arm_contract = validate_replay(root)
            founder = read(root / "founder.json")
            start = frame({"smiles": founder["smiles"]}, founder["contact"])
            for frames in arms.values():
                frames.append(start)
            for step in range(1, run["n"] + 1):
                pair = read(root / "pairs" / f"step-{step:04d}.json")
                for arm, frames in arms.items():
                    row = pair["arms"][arm]
                    frames.append(frame(replay(arm_contract, founder, row["latent"]), row["contact"]))
    compute = data.get("computeBenchmarks") or {}
    vina = read(cache / "vina.json")["molecules"] if (cache / "vina.json").exists() else {}
    for group, prefix in (("replicationPairs", "nesso"), ("jointPairs", "joint"), ("blendPairs", "blend"),
                          ("vinaPairs", "dock")):
        for case, pair in compute.get(group, {}).items():
            trajectories = {}
            studies[f"{prefix}-{case}"] = dict(arms=trajectories)
            for method, arm in (("newton" if prefix == "nesso" else "rank16", "hessian"), ("sgd", "gradient")):
                run = pair[method]
                settings = run["settings"]
                frames = trajectories[arm] = []
                if not settings:
                    continue
                losses = [settings["founder_loss"], *(row[1] for row in run["points"])]
                ids = run.get("identities") or [[None]] * len(losses)
                for identity, loss in zip(ids, losses, strict=True):
                    smiles = identity[0]
                    picture = frame(dict(smiles=smiles), loss) if smiles else [None, loss]
                    frames.append([*picture, vina.get(smiles, {}).get("score")])
    if len(decoded) != previous_count:
        atomic(replay_cache, json.dumps(dict(protocol=protocol, states=decoded), allow_nan=False).encode())
    return dict(studies=studies, structures=structures), images

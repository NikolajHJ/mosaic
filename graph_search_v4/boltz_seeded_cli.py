"""Deterministic seeded wrapper around official Boltz CLI (fixes unseeded RDKit ETKDG conformers)."""
import os
from unittest.mock import patch
from rdkit.Chem import AllChem, Descriptors
from boltz.main import cli

_orig_embed = AllChem.EmbedMolecule


def _embed_seeded(mol, *args, **kwargs):
    seed = int(os.environ.get("BOLTZ_CASE_SEED", "29"))
    if args and hasattr(args[0], "randomSeed"):
        opts = args[0]
        opts.randomSeed = seed + int(bool(getattr(opts, "useRandomCoords", False)))
        return _orig_embed(mol, *args, **kwargs)
    kwargs["randomSeed"] = seed + int(bool(kwargs.get("useRandomCoords", False)))
    return _orig_embed(mol, *args, **kwargs)


if __name__ == "__main__":
    with patch.object(AllChem, "Descriptors", Descriptors, create=True), patch.object(
        AllChem, "EmbedMolecule", _embed_seeded
    ):
        cli()

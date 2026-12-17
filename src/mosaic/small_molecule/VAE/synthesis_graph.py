"""Project Mosaic's compact neutral graph into the frozen scorers' tensor schema."""

from dataclasses import dataclass

import torch

from mosaic.small_molecule.core.state import BOND_STATES, ELEMENTS


@dataclass(frozen=True)
class GraphSpec:
    atomic_numbers: tuple[int, ...]
    formal_charges: tuple[int, ...]
    bond_names: tuple[str, ...]


@dataclass(frozen=True)
class TorchGraph:
    atoms: torch.Tensor
    charges: torch.Tensor
    bonds: torch.Tensor


_NUMBERS = {"C": 6, "N": 7, "O": 8, "S": 16, "F": 9, "Cl": 17}
SPEC = GraphSpec(
    (0, *(_NUMBERS[element] for element in ELEMENTS)),
    (0,),
    ("NONE", *BOND_STATES[1:]),
)


def from_compact(atoms, upper):
    """Expand shared undirected bond probabilities and add constant channels."""
    count = len(atoms)
    i, j = torch.triu_indices(count, count, offset=1, device=upper.device)
    bonds = upper.new_zeros((count, count, len(SPEC.bond_names)))
    bonds[..., 0] = 1
    bonds[i, j] = upper
    bonds[j, i] = upper
    occupied = torch.nn.functional.pad(atoms, (1, 0))
    charges = atoms.new_ones((1, count, 1))
    active = torch.ones(count, dtype=torch.bool, device=atoms.device)
    return TorchGraph(occupied[None], charges, bonds[None]), active

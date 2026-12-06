"""Bounded, probability-ranked repair proposals for invalid hard argmax graphs."""

from itertools import combinations

import numpy as np
from rdkit import Chem, rdBase

from latentmol.chemistry import _label_molecule, inspect_graph
from latentmol.guidance.regularization import ALLOWED_VALENCES


def _components(bonds, slots):
    seen = {}
    for i in slots:
        if i in seen:
            continue
        pending = [i]
        seen[i] = i
        while pending:
            for j in np.flatnonzero(bonds[pending.pop()]):
                if j not in seen:
                    seen[j] = i
                    pending.append(int(j))
    return seen


def _apply(bonds, edits):
    edited = bonds.copy()
    for i, j, label in edits:
        edited[i, j] = edited[j, i] = label
    return edited


class BondRepair:
    """Keep atom identities, charges and occupancy fixed; verify every accepted graph."""

    def __init__(self, atoms, charges, bonds, logits, spec):
        self.atoms, self.charges, self.bonds, self.logits = atoms, charges, bonds, logits
        self.spec = spec
        self.slots = np.flatnonzero(atoms).tolist()
        self.single, self.double, self.triple, self.aromatic = (
            spec.bond_names.index(name) for name in ("SINGLE", "DOUBLE", "TRIPLE", "AROMATIC"))
        orders = {"NONE": 0, "SINGLE": 1, "DOUBLE": 2, "TRIPLE": 3, "AROMATIC": 1}
        self.orders = np.array([orders[name] for name in spec.bond_names])
        self.capacity = np.zeros(len(atoms))
        for i in self.slots:
            element = spec.atomic_numbers[int(atoms[i])]
            charge = spec.formal_charges[int(charges[i])]
            allowed = ALLOWED_VALENCES.get(element, {}).get(charge)
            self.capacity[i] = max(allowed) if allowed else np.inf

    def cost(self, edits):
        # All costs are relative to the original winning labels. Symmetry is
        # guaranteed by the caller's unordered logits.
        return sum(float(self.logits[i, j, self.bonds[i, j]] - self.logits[i, j, label])
                   for i, j, label in edits)

    def bridges(self, bonds, limit=8):
        components = _components(bonds, self.slots)
        if len(set(components.values())) < 2:
            return []
        room = self.capacity - self.orders[bonds].sum(-1)
        candidates = [(i, j, self.single) for i, j in combinations(self.slots, 2)
                      if components[i] != components[j] and room[i] >= 1 and room[j] >= 1]
        return sorted(candidates, key=lambda e: self.cost((e,)))[:limit]

    def valence(self, flagged):
        repairs = []
        degrees = np.count_nonzero(self.bonds, axis=-1)
        excess_degree = degrees > self.capacity
        affected = set(flagged) | set(np.flatnonzero(excess_degree))
        if not affected:
            return repairs
        incident = [(i,j) for i,j in combinations(self.slots,2)
                    if self.bonds[i,j] and (i in affected or j in affected)]
        deletion = sorted(((i,j,0) for i,j in incident),key=lambda e:self.cost((e,)))[:10]
        for i,j,_ in deletion:
            edit = (i,j,0)
            repairs.append(("deleted_edge",(edit,)))
            edited = _apply(self.bonds,(edit,))
            for bridge in self.bridges(edited,limit=3):
                if bridge[:2] != edit[:2]:
                    repairs.append(("rerouted_edge",(edit,bridge)))
        for i,j in incident:
            old = self.bonds[i,j]
            if old in (self.double,self.triple) and not (excess_degree[i] or excess_degree[j]):
                repairs.append(("lowered_order",((i,j,self.single),)))
                if old == self.triple:
                    repairs.append(("lowered_order",((i,j,self.double),)))
        return repairs

    def aromatic_patterns(self, raw):
        """Propose coherent edge assignments on small aromatic ring systems."""
        Chem.GetSymmSSSR(raw)
        cycles = [set(tuple(sorted((self.slots[a], self.slots[b])))
                      for a,b in zip(ring, ring[1:]+ring[:1]))
                  for ring in raw.GetRingInfo().AtomRings()]
        aromatic = {tuple(sorted((self.slots[e.GetBeginAtomIdx()],self.slots[e.GetEndAtomIdx()])))
                    for e in raw.GetBonds() if e.GetIsAromatic()}
        outside = aromatic - set().union(*cycles)
        moves = [("aromatic_off_cycle", tuple((i,j,self.single) for i,j in sorted(outside)))] if outside else []
        groups = [cycle for cycle in cycles if cycle & aromatic]
        # Shared edges identify a fused ring system. Its pair labels need one
        # joint assignment, even when the cycle basis contains several rings.
        systems = []
        while groups:
            system = groups.pop()
            intersecting = [group for group in groups if group & system]
            while intersecting:
                for group in intersecting:
                    system |= group
                    groups.remove(group)
                intersecting = [group for group in groups if group & system]
            systems.append(system)
        for system in systems:
            if len(system) > 14:
                continue
            pairs = sorted(system)
            uniform = tuple((i,j,self.aromatic) for i,j in pairs if self.bonds[i,j] != self.aromatic)
            if uniform:
                moves.append(("aromatic_ring",uniform))
            sigma = _apply(self.bonds,[(i,j,self.single) for i,j in pairs])
            room = self.capacity - self.orders[sigma].sum(-1)
            states = [(frozenset(),frozenset())]
            for i,j in pairs:
                if room[i] >= 1 and room[j] >= 1:
                    states += [(used|{i,j},double|{(i,j)}) for used,double in states
                               if i not in used and j not in used]
            patterns = []
            for _, doubled in states:
                edits = tuple((i,j,label) for i,j in pairs
                              if (label := self.double if (i,j) in doubled else self.single) != self.bonds[i,j])
                if edits:
                    patterns.append((-len(doubled),self.cost(edits),edits))
            moves.extend(("aromatic_ring",edits) for _,_,edits in sorted(patterns)[:7])
            if (saturated := tuple((i,j,self.single) for i,j in pairs if self.bonds[i,j] != self.single)):
                moves.append(("aromatic_saturation",saturated))
        return moves

    def search(self, reason, *, rings, max_checks=48):
        return next(self.verified_candidates(reason, rings=rings, max_checks=max_checks), ((), None))

    def verified_candidates(self, reason, *, rings, max_checks=48):
        """Yield complete verified alternatives in the original search order."""
        raw = _label_molecule(self.atoms,self.charges,self.bonds[np.ix_(self.slots,self.slots)],
                              self.spec,self.slots)
        with rdBase.BlockLogs():
            problems = Chem.DetectChemistryProblems(raw)
        flagged = {self.slots[p.GetAtomIdx()] for p in problems if p.GetType()=="AtomValenceException"}
        options = [("component_bridge",(e,)) for e in self.bridges(self.bonds)]
        options.extend(self.valence(flagged))
        if rings and reason=="sanitization" and any("Kekulize" in p.GetType() for p in problems):
            options.extend(self.aromatic_patterns(raw))
        if not options:
            return
        # Give each edit family a few single-move trials before pairing moves.
        # Paired candidates fix two causes in one target, never supervise a
        # partially repaired graph.
        families = {}
        for family, edits in options:
            families.setdefault(family,[]).append(edits)
        selected = [(family,edits) for family, group in families.items()
                    for edits in sorted(group,key=self.cost)[:8]]
        pairs = [(f"{a}+{b}", x+y) for (a,x),(b,y) in combinations(selected,2)
                 if {e[:2] for e in x}.isdisjoint(e[:2] for e in y)]
        key = lambda item: ("aromatic_saturation" in item[0], self.cost(item[1]), len(item[1]))
        seen = set()
        for family, edits in (sorted(selected,key=key)[:max_checks//2]
                              +sorted(pairs,key=key)[:max_checks//2]):
            edits = tuple(sorted(edits))
            if edits in seen:
                continue
            seen.add(edits)
            trial = _apply(self.bonds,edits)
            if inspect_graph(self.atoms,self.charges,trial,self.spec).smiles:
                yield edits, family


def joint_repair(atoms, charges, bonds, logits, spec, *, rings, observed=None):
    result = observed if observed is not None else inspect_graph(atoms, charges, bonds, spec)
    if result.failure_reason not in ("disconnected","sanitization"):
        return result.failure_reason, (), None
    proposal = BondRepair(atoms,charges,bonds,logits,spec)
    edits,family = proposal.search(result.failure_reason,rings=rings)
    return result.failure_reason,edits,family

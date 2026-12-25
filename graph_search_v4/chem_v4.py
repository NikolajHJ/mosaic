"""Clean Drug-Like Molecular Graph Grammar, Graph-GA Crossover, MedChem Hygiene, and 3D Geometry (v4).

Key fixes & upgrades over v3:
  1. Eliminates strained fused 3/4-membered ring exploits (e.g. aromatic cyclopropene/azirene
     `c5sc6nc5-6` observed in v3 Stage 11 & Stage 14) via explicit aromatic ring-size >= 5 check
     and `[r3,r4;R2]` prohibition.
  2. Caps total rings <= 5 (aromatic <= 4), heavy atoms <= 36, and blocks reactive exocyclic
     methylenes `[#6;H2]=[#6]` alongside standard PAINS/Brenk and unstable SMARTS.
  3. Adds textbook Jensen (2019) Graph GA ring/non-ring crossover + BRICS recombination so
     populations can combine complementary pharmacophores across scaffolds.
  4. Unified, target-agnostic medicinal-chemistry desirability multiplier shared across ALL
     search and evaluation scripts (prevents silent QED/LogP/ring penalty regressions).
  5. PoseBusters-grade 3D complex checks (bond lengths, bond angles, aromatic ring planarity,
     internal & protein-ligand vdW clashes) plus strict zero-leakage target-pocket occupancy
     (`in_pocket_atom_frac`, `pocket_res_hit_frac`) computed solely from `pocket.json`.
"""
from __future__ import annotations

import math
import os
import random
import sys
from pathlib import Path

import numpy as np
from rdkit import Chem, DataStructs, rdBase
from rdkit.Chem import (
    AllChem,
    BRICS,
    Descriptors,
    FilterCatalog,
    QED,
    RDConfig,
    rdMolDescriptors,
    rdMolTransforms,
)

rdBase.DisableLog("rdApp.*")
if os.path.join(RDConfig.RDContribDir, "SA_Score") not in sys.path:
    sys.path.append(os.path.join(RDConfig.RDContribDir, "SA_Score"))
import sascorer  # type: ignore

MAX_VALENCE = {"C": 4, "N": 3, "O": 2, "S": 6, "P": 5, "F": 1, "Cl": 1, "Br": 1}
BOND_ORDER_MAP = {
    1: Chem.BondType.SINGLE,
    2: Chem.BondType.DOUBLE,
    3: Chem.BondType.TRIPLE,
}

_PAINS_P = FilterCatalog.FilterCatalogParams()
_PAINS_P.AddCatalog(FilterCatalog.FilterCatalogParams.FilterCatalogs.PAINS)
PAINS_CAT = FilterCatalog.FilterCatalog(_PAINS_P)

_BRENK_P = FilterCatalog.FilterCatalogParams()
_BRENK_P.AddCatalog(FilterCatalog.FilterCatalogParams.FilterCatalogs.BRENK)
BRENK_CAT = FilterCatalog.FilterCatalog(_BRENK_P)

VDW_RADII = {
    "H": 1.20, "C": 1.70, "N": 1.55, "O": 1.52, "F": 1.47,
    "P": 1.80, "S": 1.80, "Cl": 1.75, "Br": 1.85, "I": 1.98,
    "B": 1.92, "Si": 2.10, "Se": 1.90,
}

# Strictly blocks chemically impossible, strained, or unstable moieties (verified NOT to block real drugs).
FORBIDDEN_SMARTS_STR = (
    "[#6]=[#6]=[#6]",                      # carbon allenes (allows O=S(=O))
    "[#6]=[#7]=[#6]",                      # carbodiimides
    "[#6]=[#6]=[#7,#8]",                   # ketenes / ketenimines
    "[#16;X3,X4;H1,H2]",                   # hypervalent [SH]/[SH2]
    "[r3,r4;R2]",                          # ANY 3- or 4-membered ring fused to another ring!
    "[r3,r4]=[r3,r4]",                     # cyclopropene / cyclobutene
    "[r3,r4,r5,r6,r7]#[r3,r4,r5,r6,r7]",   # cyclic alkyne
    "[#6;H2]=[#6]",                        # terminal reactive olefin / exocyclic methylene
    "[#8]-[#8]",                           # peroxide
    "[#16]-[#16]",                         # disulfide
    "[#7]-[#7]-[#7]",                      # triazene
    "[#8]-[#7;X3;+0]",                     # neutral hydroxylamine N-O (allows oxazole/isoxazole/nitro)
    "[#6]=[NH1]",                          # exposed unsubstituted imine
    "[#16X2H1]",                           # free reactive thiol
    "[#6](=[#8])-[#17,#9,#35]",            # acyl halide
    "[#6](=[#8])-[#8]-[#6](=[#8])",        # anhydride
    "[#17,#9,#35]-[!#6]",                  # halogen on heteroatom
    "[!#6]#[!#6]",                         # heteroatom triple bond
    "[#6;X4]([#7,#8,#16])([#7,#8,#16])[#7,#8,#16]",  # ortho-ester/amine
    "[#8]=[#6]=[#8]",                      # CO2-like
    "[#6]=[#6]([#16])[#16]",               # ketene dithioacetal (reactive/non-drug-like)
    "[#16;r7]-[#6;r7]=[#6,#7;r7]",         # unsaturated 7-membered thiepine/thiazepine artifact (allows JQ1)
    "[#6;r3]=[#8,#16,#7]",                 # cyclopropanone / cyclopropanimine (ultra-strained electrophile)
    "[#7;R;!a]=[#7;R;!a]",                 # non-aromatic cyclic azo / tetrazoline (allows aromatic triazoles/tetrazoles)
    "[#6;r5;!a]=[#6;!R]",                  # fulvene / exocyclic cyclopentadiene polyene (Michael/DA electrophile)
    "[#7;X2]=O",                           # C-nitroso / N-nitroso (mutagenic/reactive; allows nitro [N+](=O)[O-])
    "[CX3](=O)([OX2H1])[NX3]",             # free / N-acyl carbamic acid (spontaneously decarboxylates in water; allows carbamates/amides)
    "[#6;r6;!a]=[#6;r6;!a]-[#7;r6;!a;H1]-[#6;r6;!a;H2]-[#6;r6;!a]=[#6;r6;!a]",  # unstable 1,2-dihydropyridine (0/10000 ZINC FPs)
    "[#6;r7;!a]=[#6;r7;!a]-[#6;r7;!a]=[#6;r7;!a]-[#6;r7;!a]=[#6;r7;!a]",        # non-aromatic 1,3,5-cycloheptatriene polyene (0/10000 ZINC FPs)
    "[#16;X4](=[#8])=[#16]",               # thiosulfone S(=O)(=S) mutation artifact (0/10000 ZINC, 0/10 crystals)
    "[#16;X3](=[#8])[#7]",                 # unstable S(IV) sulfinamide / sulfinyl-urea from sulfonamide =O deletion (1/10000 ZINC, 0/10 crystals; allows sulfonamides S(=O)(=O)N and sulfoxides C-S(=O)-C)
    "[#16;X4;!$([#16]=[#8,#16])]",         # neutral tetravalent sulfurane R4S without =O (0/10000 ZINC, 0/10 crystals)
    "[#16;X4](=[#8])(=[#8])[#6]=[#6]",     # covalent Michael-acceptor vinyl sulfone / vinyl sulfonamide (0.15% ZINC, 0/8 crystals)
    "[#6;!R]=[#6;!R]-[#6](=[#8])",         # acyclic reactive Michael enone (0/10000 ZINC, 0/8 crystals)
    "[#6;!R]=[#6;!R]-[#6]#[#7]",           # acyclic reactive Michael acrylonitrile (0/10000 ZINC, 0/8 crystals)
    "C1=CCC=CC1",                          # unstable non-aromatic 1,4-cyclohexadiene (0/10000 ZINC, 0/8 crystals)
    "C1=CC=CCC1",                          # unstable non-aromatic 1,3-cyclohexadiene (0/10000 ZINC, 0/8 crystals)
    "C1=CC=CC1",                           # reactive Diels-Alder cyclopentadiene (0/10000 ZINC, 0/8 crystals; caught 21ER P12A dE=36.3)
    "[CX4]([OX2H1])[F,Cl,Br,I]",           # unstable gem-haloalcohol hydrate (0/10000 ZINC, 0/8 crystals; caught 9THT P12A C(O)(F)F)
    "[#16]=[#16]",                         # thiosulfinic acid / S=S double bond artifact (0/10000 ZINC; caught 9O0Z P15B r2)
    "[#8]-[#6;X4]-[#16](=[#8])",           # unstable hemithioacetal-sulfoxide (0/10000 ZINC; caught 9O0Z P15B GA dE=71.1)
)
FORBIDDEN_PATTERNS = tuple(Chem.MolFromSmarts(s) for s in FORBIDDEN_SMARTS_STR)

# Standard target-agnostic medicinal-chemistry fragments
STD_AROMATIC_RINGS = (
    ("c1ccccc1", 6),      # phenyl
    ("c1ccncc1", 6),      # pyridine
    ("c1cncnc1", 6),      # pyrimidine
    ("c1cnccn1", 6),      # pyrazine
    ("c1cn[nH]c1", 5),    # pyrazole
    ("c1c[nH]cn1", 5),    # imidazole
    ("c1cocn1", 5),       # oxazole
    ("c1cscn1", 5),       # thiazole
    ("c1ccsc1", 5),       # thiophene
    ("c1ccoc1", 5),       # furan
    ("c1cc[nH]c1", 5),    # pyrrole
    ("C1CCNCC1", 6),      # piperidine
    ("C1COCCN1", 6),      # morpholine
    ("C1CCNC1", 5),       # pyrrolidine
)

STD_FUNC_GROUPS = (
    ("C(=O)N", 0, 3),        # primary amide
    ("NC(=O)C", 0, 4),       # acetamide
    ("C(=O)NC", 0, 4),       # N-methylamide
    ("C(=O)OC", 0, 4),       # methyl ester
    ("OC", 0, 2),            # methoxy
    ("C(=O)C", 0, 3),        # acetyl
    ("C(F)(F)F", 0, 4),      # CF3
    ("C#N", 0, 2),           # nitrile
    ("C(=O)O", 0, 3),        # carboxylic acid
    ("S(=O)(=O)N", 0, 4),    # sulfonamide
    ("S(=O)(=O)C", 0, 4),    # methyl sulfone
    ("N1CCOCC1", 0, 6),      # morpholine
    ("O", 0, 1),             # hydroxyl
    ("N", 0, 1),             # amino
    ("F", 0, 1),             # fluoro
    ("Cl", 0, 1),            # chloro
    ("C(C)C", 0, 3),         # isopropyl
)

MUTATION_OPS = (
    "add_atom",
    "delete_leaf",
    "prune_chain",
    "swap_element",
    "bond_order",
    "ring_close",
    "ring_open",
    "add_ring",
    "fuse_ring",
    "add_group",
    "rewire",
    "replace_substituent",
)


def alert_counts(mol_or_smi: Chem.Mol | str) -> tuple[int, int]:
    m = Chem.MolFromSmiles(mol_or_smi) if isinstance(mol_or_smi, str) else mol_or_smi
    if m is None:
        return 99, 99
    return len(PAINS_CAT.GetMatches(m)), len(BRENK_CAT.GetMatches(m))


def has_forbidden_motif(
    mol: Chem.Mol,
    *,
    allow_charges: bool = False,
    max_ring_size: int = 7,
    max_total_rings: int = 5,
    max_arom_rings: int = 4,
    max_fused_comp: int = 3,
) -> bool:
    for patt in FORBIDDEN_PATTERNS:
        if patt is not None and mol.HasSubstructMatch(patt):
            return True
    if not allow_charges:
        if any(a.GetFormalCharge() != 0 for a in mol.GetAtoms()):
            return True
    else:
        chgs = [a.GetFormalCharge() for a in mol.GetAtoms() if a.GetFormalCharge() != 0]
        if len(chgs) > 2 or any(abs(c) > 1 for c in chgs) or abs(sum(chgs)) > 1:
            return True
        for a in mol.GetAtoms():
            if a.GetFormalCharge() != 0 and a.GetSymbol() not in ("N", "O", "S"):
                return True

    ri = mol.GetRingInfo()
    atom_rings = ri.AtomRings()
    if len(atom_rings) > max_total_rings:
        return True
    if rdMolDescriptors.CalcNumAromaticRings(mol) > max_arom_rings:
        return True
    for ring in atom_rings:
        if len(ring) < 3 or len(ring) > max_ring_size:
            return True
        # CRITICAL FIX: forbid aromatic rings smaller than 5 atoms (blocks aromatic 3/4-ring artifacts!)
        if len(ring) < 5 and any(mol.GetAtomWithIdx(i).GetIsAromatic() for i in ring):
            return True
        # v4.13: forbid strained non-aromatic >=7-membered rings with >=2 endocyclic non-aromatic double bonds
        # (0/10,000 ZINC FPs; allows real benzodiazepines like (+)-JQ1; blocks 4/4 55-67 kcal/mol 21ER strain monsters)
        if len(ring) >= 7:
            rset = set(ring)
            n_nonarom_db = 0
            for i in ring:
                for b in mol.GetAtomWithIdx(i).GetBonds():
                    j = b.GetOtherAtomIdx(i)
                    if j in rset and i < j and (not b.GetIsAromatic()) and b.GetBondTypeAsDouble() >= 2.0:
                        n_nonarom_db += 1
            if n_nonarom_db >= 2:
                return True
        # v4.14: forbid >=2 exocyclic =C double bonds on the same 5-membered ring (<=0.05% ZINC FP; allows
        # single-exocyclic drugs like sunitinib, blocks 102 kcal/mol 9O0Z quinodimethanes & 36EN S2 bis-exocyclic rhodanine variants)
        if len(ring) == 5:
            rset = set(ring)
            n_exo_c = 0
            for i in ring:
                for b in mol.GetAtomWithIdx(i).GetBonds():
                    j = b.GetOtherAtomIdx(i)
                    if (
                        j not in rset
                        and (not b.GetIsAromatic())
                        and b.GetBondTypeAsDouble() >= 2.0
                        and mol.GetAtomWithIdx(j).GetAtomicNum() == 6
                    ):
                        n_exo_c += 1
            if n_exo_c >= 2:
                return True
    if rdMolDescriptors.CalcNumBridgeheadAtoms(mol) > 0:
        return True
    if rdMolDescriptors.CalcNumSpiroAtoms(mol) > 0:
        return True
    for a in mol.GetAtoms():
        if ri.NumAtomRings(a.GetIdx()) >= 3:
            return True
    if len(atom_rings) > max_fused_comp:
        rsets = [set(r) for r in atom_rings]
        visited = [False] * len(rsets)
        for i in range(len(rsets)):
            if visited[i]:
                continue
            comp = 0
            stack = [i]
            visited[i] = True
            while stack:
                cur = stack.pop()
                comp += 1
                for j in range(len(rsets)):
                    if not visited[j] and (rsets[cur] & rsets[j]):
                        visited[j] = True
                        stack.append(j)
            if comp > max_fused_comp:
                return True
    return False


def sanitize_legal_smiles(
    mol: Chem.Mol | None,
    *,
    min_atoms: int = 6,
    max_atoms: int = 36,
    allow_charges: bool = False,
    require_clean_alerts: bool = False,
    parent_brenk: int = 0,
    max_sa: float | None = None,
) -> str:
    if mol is None:
        return ""
    try:
        m = Chem.Mol(mol)
        Chem.SanitizeMol(m)
        if len(Chem.GetMolFrags(m)) != 1:
            return ""
        if any(a.GetNumRadicalElectrons() != 0 for a in m.GetAtoms()):
            return ""
        n = m.GetNumHeavyAtoms()
        if not (min_atoms <= n <= max_atoms):
            return ""
        if has_forbidden_motif(m, allow_charges=allow_charges):
            return ""
        smi = Chem.MolToSmiles(m, canonical=True, isomericSmiles=False)
        m2 = Chem.MolFromSmiles(smi)
        if m2 is None:
            return ""
        if has_forbidden_motif(m2, allow_charges=allow_charges):
            return ""
        if require_clean_alerts:
            pn, bn = alert_counts(m2)
            if pn > 0 or bn > parent_brenk:
                return ""
        if max_sa is not None:
            if float(sascorer.calculateScore(m2)) > max_sa:
                return ""
        return Chem.MolToSmiles(m2, canonical=True, isomericSmiles=False)
    except Exception:
        return ""


def medchem_profile(smi: str) -> dict:
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return {"valid": False}
    qed = float(QED.qed(m))
    sa = float(sascorer.calculateScore(m))
    mw = float(Descriptors.MolWt(m))
    logp = float(Descriptors.MolLogP(m))
    hbd = int(rdMolDescriptors.CalcNumHBD(m))
    hba = int(rdMolDescriptors.CalcNumHBA(m))
    tpsa = float(rdMolDescriptors.CalcTPSA(m))
    rot = int(rdMolDescriptors.CalcNumRotatableBonds(m))
    rings = int(rdMolDescriptors.CalcNumRings(m))
    arom = int(rdMolDescriptors.CalcNumAromaticRings(m))
    atoms = int(m.GetNumHeavyAtoms())
    pn, bn = alert_counts(m)
    ro5_v = int(mw > 500.0) + int(logp > 5.0) + int(hbd > 5) + int(hba > 10)
    unspec_chiral = len(Chem.FindMolChiralCenters(m, includeUnassigned=True))
    return {
        "valid": True,
        "atoms": atoms,
        "mw": round(mw, 1),
        "logp": round(logp, 2),
        "hbd": hbd,
        "hba": hba,
        "tpsa": round(tpsa, 1),
        "rot_bonds": rot,
        "rings": rings,
        "arom_rings": arom,
        "qed": round(qed, 4),
        "ertl_sa": round(sa, 3),
        "pains_n": pn,
        "brenk_n": bn,
        "pains_brenk_ok": (pn == 0 and bn == 0),
        "ro5_violations": ro5_v,
        "ro5_pass": (ro5_v <= 1),
        "unspec_chiral": unspec_chiral,
        "net_charge": int(Chem.GetFormalCharge(m)),
    }


def medchem_multiplier(smi_or_prof: str | dict) -> float:
    """Smooth, bounded [0.15, 1.0] drug-likeness multiplier shared across ALL search scripts.

    Rewards genuine drug-like chemistry (QED >= 0.65, Ertl SA <= 3.4, LogP <= 4.8, MW <= 500,
    atoms in [14, 36], rings <= 5, zero PAINS/Brenk) while softly guiding small seeds (e.g. benzene)
    into the drug-like region without harsh cliff discontinuities.
    """
    prof = medchem_profile(smi_or_prof) if isinstance(smi_or_prof, str) else smi_or_prof
    if not prof.get("valid", False):
        return 0.05
    qed = prof["qed"]
    sa = prof["ertl_sa"]
    logp = prof["logp"]
    mw = prof["mw"]
    atoms = prof["atoms"]
    rings = prof["rings"]
    rot = prof.get("rot_bonds", 0)
    f_qed = min(1.0, max(0.20, (qed - 0.20) / 0.45))          # 1.0 at QED >= 0.65
    f_sa = min(1.0, max(0.20, (4.8 - sa) / 1.4))              # 1.0 at SA <= 3.4, 0.57 at 4.0
    f_logp = 1.0 if logp <= 4.8 else max(0.30, 1.0 - 0.22 * (logp - 4.8))
    f_mw = 1.0 if mw <= 500.0 else max(0.30, 1.0 - 0.005 * (mw - 500.0))
    f_sz = 1.0 if 14 <= atoms <= 36 else (max(0.55, 1.0 - 0.05 * (14 - atoms)) if atoms < 14 else max(0.30, 1.0 - 0.08 * (atoms - 36)))
    f_rng = 0.55 if rings == 0 else (1.0 if rings <= 4 else (0.90 if rings == 5 else 0.50))
    f_rot = 1.0 if rot <= 7 else max(0.45, 1.0 - 0.12 * (rot - 7))
    uchir = int(prof.get("unspec_chiral", 0))
    f_chir = 1.0 if uchir <= 1 else (0.92 if uchir == 2 else 0.80)
    f_alert = 1.0 if prof["pains_brenk_ok"] else (0.75 if prof["pains_n"] == 0 else 0.40)
    return float((f_qed ** 0.35) * (f_sa ** 0.35) * (f_logp ** 0.50) * (f_mw ** 0.15) * f_sz * f_rng * f_rot * f_chir * f_alert)


# ---------------------------------------------------------------------------
# Clean Legal-Graph Mutations
# ---------------------------------------------------------------------------

def _kekule_rw(source: str) -> Chem.RWMol | None:
    m = Chem.MolFromSmiles(source)
    if m is None:
        return None
    try:
        Chem.Kekulize(m, clearAromaticFlags=True)
    except Exception:
        return None
    return Chem.RWMol(m)


def _op_add_atom(source: str, rng: random.Random, max_atoms: int = 36) -> str:
    rw = _kekule_rw(source)
    if rw is None or rw.GetNumHeavyAtoms() >= max_atoms:
        return ""
    if rng.random() < 0.25:
        anchors = [
            a.GetIdx() for a in rw.GetAtoms()
            if (a.GetSymbol() == "C" and a.GetTotalNumHs() >= 2)
            or (a.GetSymbol() == "S" and sum(int(round(b.GetBondTypeAsDouble())) for b in a.GetBonds()) <= 4)
        ]
        if anchors:
            anchor = rng.choice(anchors)
            trial = _kekule_rw(source)
            idx = trial.AddAtom(Chem.Atom("O"))
            trial.AddBond(anchor, idx, Chem.BondType.DOUBLE)
            smi = sanitize_legal_smiles(trial.GetMol(), max_atoms=max_atoms)
            if smi and smi != source:
                return smi
    anchors = [a.GetIdx() for a in rw.GetAtoms() if a.GetTotalNumHs() >= 1]
    if not anchors:
        return ""
    rng.shuffle(anchors)
    for anchor in anchors[:8]:
        trial = _kekule_rw(source)
        a = trial.GetAtomWithIdx(anchor)
        elem = rng.choice(("C", "C", "N", "O", "F", "Cl", "S")) if a.GetSymbol() == "C" else "C"
        idx = trial.AddAtom(Chem.Atom(elem))
        trial.AddBond(anchor, idx, Chem.BondType.SINGLE)
        smi = sanitize_legal_smiles(trial.GetMol(), max_atoms=max_atoms)
        if smi and smi != source:
            return smi
    return ""


def _op_delete_leaf(source: str, rng: random.Random, max_atoms: int = 36) -> str:
    rw = _kekule_rw(source)
    if rw is None or rw.GetNumHeavyAtoms() <= 7:
        return ""
    leaves = [a.GetIdx() for a in rw.GetAtoms() if a.GetDegree() == 1]
    if not leaves:
        return ""
    rng.shuffle(leaves)
    for leaf in leaves[:8]:
        trial = _kekule_rw(source)
        trial.RemoveAtom(leaf)
        smi = sanitize_legal_smiles(trial.GetMol(), max_atoms=max_atoms)
        if smi and smi != source:
            return smi
    return ""


def _op_prune_chain(source: str, rng: random.Random, max_atoms: int = 36) -> str:
    m = Chem.MolFromSmiles(source)
    if m is None or m.GetNumHeavyAtoms() <= 11:
        return ""
    leaves = [a.GetIdx() for a in m.GetAtoms() if a.GetDegree() == 1 and not a.IsInRing()]
    rng.shuffle(leaves)
    for leaf in leaves[:6]:
        chain = [leaf]
        cur, prev = leaf, -1
        target_len = rng.choice((2, 3))
        while len(chain) < target_len:
            nbrs = [nb.GetIdx() for nb in m.GetAtomWithIdx(cur).GetNeighbors() if nb.GetIdx() != prev]
            if len(nbrs) != 1:
                break
            nxt = nbrs[0]
            na = m.GetAtomWithIdx(nxt)
            if na.IsInRing() or na.GetDegree() != 2:
                break
            chain.append(nxt)
            prev, cur = cur, nxt
        if len(chain) < 2:
            continue
        trial = _kekule_rw(source)
        if trial is None:
            continue
        for idx in sorted(chain, reverse=True):
            trial.RemoveAtom(idx)
        smi = sanitize_legal_smiles(trial.GetMol(), max_atoms=max_atoms)
        if smi and smi != source:
            return smi
    return ""


def _op_swap_element(source: str, rng: random.Random, max_atoms: int = 36) -> str:
    m = Chem.MolFromSmiles(source)
    if m is None:
        return ""
    idxs = list(range(m.GetNumAtoms()))
    rng.shuffle(idxs)
    for idx in idxs[:14]:
        rw = _kekule_rw(source)
        if rw is None:
            return ""
        atom = rw.GetAtomWithIdx(idx)
        cur = atom.GetSymbol()
        used_val = sum(int(round(b.GetBondTypeAsDouble())) for b in atom.GetBonds())
        if cur in ("F", "Cl", "Br") and used_val == 1:
            cands = [e for e in ("F", "Cl", "C", "O", "N") if e != cur]
        else:
            cands = [e for e in ("C", "N", "O", "S") if e != cur and MAX_VALENCE[e] >= used_val]
        if not cands:
            continue
        new_e = rng.choice(cands)
        atom.SetAtomicNum(Chem.GetPeriodicTable().GetAtomicNumber(new_e))
        atom.SetNoImplicit(False)
        atom.SetNumExplicitHs(0)
        atom.SetFormalCharge(0)
        smi = sanitize_legal_smiles(rw.GetMol(), max_atoms=max_atoms)
        if smi and smi != source:
            return smi
    return ""


def _op_bond_order(source: str, rng: random.Random, max_atoms: int = 36) -> str:
    rw = _kekule_rw(source)
    if rw is None or rw.GetNumBonds() == 0:
        return ""
    bonds = list(range(rw.GetNumBonds()))
    rng.shuffle(bonds)
    for b_idx in bonds[:14]:
        trial = _kekule_rw(source)
        b = trial.GetBondWithIdx(b_idx)
        u, v = b.GetBeginAtom(), b.GetEndAtom()
        cur_ord = int(round(b.GetBondTypeAsDouble()))
        opts = []
        if cur_ord < 3 and u.GetTotalNumHs() >= 1 and v.GetTotalNumHs() >= 1:
            opts.append(cur_ord + 1)
        if cur_ord > 1:
            opts.append(cur_ord - 1)
        if not opts:
            continue
        b.SetBondType(BOND_ORDER_MAP[rng.choice(opts)])
        smi = sanitize_legal_smiles(trial.GetMol(), max_atoms=max_atoms)
        if smi and smi != source:
            return smi
    return ""


def _op_ring_close(source: str, rng: random.Random, max_atoms: int = 36) -> str:
    m = Chem.MolFromSmiles(source)
    if m is None:
        return ""
    dm = Chem.GetDistanceMatrix(m)
    n = m.GetNumAtoms()
    pairs = []
    for i in range(n):
        if m.GetAtomWithIdx(i).GetTotalNumHs() < 1:
            continue
        for j in range(i + 1, n):
            if m.GetAtomWithIdx(j).GetTotalNumHs() < 1:
                continue
            d = int(round(dm[i, j]))
            # Prefer 5- and 6-membered rings; allow 7-membered; avoid forming strained fused 3/4-rings
            if d in (4, 5, 6) and m.GetBondBetweenAtoms(i, j) is None:
                pairs.append((i, j, d))
    if not pairs:
        return ""
    rng.shuffle(pairs)
    for i, j, d in pairs[:12]:
        rw = _kekule_rw(source)
        if rw is None:
            continue
        rw.AddBond(i, j, Chem.BondType.SINGLE)
        if d == 5 and rng.random() < 0.65:
            path = list(Chem.GetShortestPath(m, i, j))
            if len(path) == 6 and all(rw.GetAtomWithIdx(a).GetSymbol() in ("C", "N") for a in path):
                trial = Chem.RWMol(rw)
                for k in (0, 2, 4):
                    b = trial.GetBondBetweenAtoms(path[k], path[(k + 1) % 6])
                    if b is not None and int(round(b.GetBondTypeAsDouble())) == 1:
                        b.SetBondType(Chem.BondType.DOUBLE)
                smi_ar = sanitize_legal_smiles(trial.GetMol(), max_atoms=max_atoms)
                if smi_ar and smi_ar != source:
                    return smi_ar
        smi = sanitize_legal_smiles(rw.GetMol(), max_atoms=max_atoms)
        if smi and smi != source:
            return smi
    return ""


def _op_ring_open(source: str, rng: random.Random, max_atoms: int = 36) -> str:
    rw = _kekule_rw(source)
    if rw is None:
        return ""
    ring_bonds = [b.GetIdx() for b in rw.GetBonds() if b.IsInRing()]
    if not ring_bonds:
        return ""
    rng.shuffle(ring_bonds)
    for b_idx in ring_bonds[:12]:
        trial = _kekule_rw(source)
        b = trial.GetBondWithIdx(b_idx)
        trial.RemoveBond(b.GetBeginAtomIdx(), b.GetEndAtomIdx())
        smi = sanitize_legal_smiles(trial.GetMol(), max_atoms=max_atoms)
        if smi and smi != source:
            return smi
    return ""


def _op_add_ring(source: str, rng: random.Random, max_atoms: int = 36) -> str:
    rw = _kekule_rw(source)
    if rw is None:
        return ""
    n0 = rw.GetNumHeavyAtoms()
    anchors = [a.GetIdx() for a in rw.GetAtoms() if a.GetTotalNumHs() >= 1]
    if not anchors:
        return ""
    frags = list(STD_AROMATIC_RINGS)
    rng.shuffle(frags)
    for fsmi, fsz in frags:
        if n0 + fsz > max_atoms:
            continue
        fmol = Chem.MolFromSmiles(fsmi)
        try:
            Chem.Kekulize(fmol, clearAromaticFlags=True)
        except Exception:
            continue
        f_anchors = [a.GetIdx() for a in fmol.GetAtoms() if a.GetTotalNumHs() >= 1]
        if not f_anchors:
            continue
        anchor = rng.choice(anchors)
        fa = rng.choice(f_anchors)
        comb = Chem.RWMol(Chem.CombineMols(rw.GetMol(), fmol))
        comb.AddBond(anchor, n0 + fa, Chem.BondType.SINGLE)
        smi = sanitize_legal_smiles(comb.GetMol(), max_atoms=max_atoms)
        if smi and smi != source:
            return smi
    return ""


def _op_fuse_ring(source: str, rng: random.Random, max_atoms: int = 36) -> str:
    m = Chem.MolFromSmiles(source)
    if m is None or m.GetNumHeavyAtoms() + 3 > max_atoms:
        return ""
    ri = m.GetRingInfo()
    edges = []
    for b in m.GetBonds():
        if not b.IsInRing():
            continue
        u, v = b.GetBeginAtom(), b.GetEndAtom()
        if u.GetTotalNumHs() >= 1 and v.GetTotalNumHs() >= 1 and ri.NumAtomRings(u.GetIdx()) == 1 and ri.NumAtomRings(v.GetIdx()) == 1:
            edges.append((u.GetIdx(), v.GetIdx()))
    if not edges:
        return ""
    rng.shuffle(edges)
    bridges = [
        (["N", "C", "C"], [1, 1, 2, 1]),
        (["O", "C", "C"], [1, 1, 2, 1]),
        (["S", "C", "C"], [1, 1, 2, 1]),
        (["N", "C", "N"], [1, 1, 2, 1]),
        (["N", "N", "C"], [1, 1, 2, 1]),
        (["C", "C", "C", "C"], [1, 2, 1, 2, 1]),
        (["N", "C", "C", "C"], [1, 2, 1, 2, 1]),
        (["C", "N", "C", "C"], [1, 2, 1, 2, 1]),
        (["N", "C", "N", "C"], [1, 2, 1, 2, 1]),
    ]
    rng.shuffle(bridges)
    n0 = m.GetNumHeavyAtoms()
    for u, v in edges[:5]:
        for elems, orders in bridges[:4]:
            if n0 + len(elems) > max_atoms:
                continue
            trial = _kekule_rw(source)
            if trial is None:
                continue
            u0, v0 = (v, u) if rng.random() < 0.5 else (u, v)
            new_ids = [trial.AddAtom(Chem.Atom(e)) for e in elems]
            chain = [u0] + new_ids + [v0]
            for a1, a2, bo in zip(chain[:-1], chain[1:], orders):
                trial.AddBond(a1, a2, BOND_ORDER_MAP[bo])
            smi = sanitize_legal_smiles(trial.GetMol(), max_atoms=max_atoms)
            if smi and smi != source:
                return smi
    return ""


def _op_add_group(source: str, rng: random.Random, max_atoms: int = 36) -> str:
    rw = _kekule_rw(source)
    if rw is None:
        return ""
    n0 = rw.GetNumHeavyAtoms()
    anchors = [a.GetIdx() for a in rw.GetAtoms() if a.GetTotalNumHs() >= 1 and a.GetSymbol() == "C"]
    if not anchors:
        return ""
    groups = list(STD_FUNC_GROUPS)
    rng.shuffle(groups)
    rng.shuffle(anchors)
    for gsmi, g_idx, gsz in groups:
        if n0 + gsz > max_atoms:
            continue
        gmol = Chem.MolFromSmiles(gsmi)
        if gmol is None:
            continue
        for anchor in anchors[:4]:
            comb = Chem.RWMol(Chem.CombineMols(rw.GetMol(), gmol))
            comb.AddBond(anchor, n0 + g_idx, Chem.BondType.SINGLE)
            smi = sanitize_legal_smiles(comb.GetMol(), max_atoms=max_atoms)
            if smi and smi != source:
                return smi
    return ""


def _op_rewire(source: str, rng: random.Random, max_atoms: int = 36) -> str:
    rw = _kekule_rw(source)
    if rw is None or rw.GetNumBonds() == 0:
        return ""
    bonds = list(range(rw.GetNumBonds()))
    rng.shuffle(bonds)
    n = rw.GetNumAtoms()
    for b_idx in bonds[:10]:
        trial = _kekule_rw(source)
        b = trial.GetBondWithIdx(b_idx)
        u, v = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        if rng.random() < 0.5:
            u, v = v, u
        bt = b.GetBondType()
        need_h = int(round(b.GetBondTypeAsDouble()))
        cands = [
            w for w in range(n)
            if w != u and w != v
            and trial.GetBondBetweenAtoms(u, w) is None
            and trial.GetAtomWithIdx(w).GetTotalNumHs() >= need_h
        ]
        rng.shuffle(cands)
        for w in cands[:4]:
            t2 = _kekule_rw(source)
            t2.RemoveBond(u, v)
            t2.AddBond(u, w, bt)
            smi = sanitize_legal_smiles(t2.GetMol(), max_atoms=max_atoms)
            if smi and smi != source:
                return smi
    return ""


def _op_replace_substituent(source: str, rng: random.Random, max_atoms: int = 36) -> str:
    """Cut one non-ring single bond, keep the larger core, and graft a fresh standard group or ring."""
    m = Chem.MolFromSmiles(source)
    if m is None:
        return ""
    cut_bonds = [
        b.GetIdx() for b in m.GetBonds()
        if not b.IsInRing() and b.GetBondType() == Chem.BondType.SINGLE
    ]
    if not cut_bonds:
        return ""
    rng.shuffle(cut_bonds)
    for b_idx in cut_bonds[:6]:
        frag_mol = Chem.FragmentOnBonds(m, [b_idx], dummyLabels=[(1, 1)])
        frags = Chem.GetMolFrags(frag_mol, asMols=True, sanitizeFrags=False)
        if len(frags) != 2:
            continue
        core = max(frags, key=lambda x: x.GetNumHeavyAtoms())
        dummy_idxs = [a.GetIdx() for a in core.GetAtoms() if a.GetAtomicNum() == 0]
        if len(dummy_idxs) != 1:
            continue
        d_idx = dummy_idxs[0]
        nbrs = core.GetAtomWithIdx(d_idx).GetNeighbors()
        if len(nbrs) != 1:
            continue
        anchor_idx = nbrs[0].GetIdx()
        rw = Chem.RWMol(core)
        rw.RemoveAtom(d_idx)
        if d_idx < anchor_idx:
            anchor_idx -= 1
        # Graft a standard group or ring at anchor_idx
        pool = [(g, idx, sz) for g, idx, sz in STD_FUNC_GROUPS] + [(r, 0, sz) for r, sz in STD_AROMATIC_RINGS[:10]]
        rng.shuffle(pool)
        n0 = rw.GetNumHeavyAtoms()
        for gsmi, g_idx, gsz in pool[:8]:
            if n0 + gsz > max_atoms:
                continue
            gmol = Chem.MolFromSmiles(gsmi)
            if gmol is None:
                continue
            try:
                Chem.Kekulize(gmol, clearAromaticFlags=True)
            except Exception:
                pass
            comb = Chem.RWMol(Chem.CombineMols(rw.GetMol(), gmol))
            comb.AddBond(anchor_idx, n0 + g_idx, Chem.BondType.SINGLE)
            smi = sanitize_legal_smiles(comb.GetMol(), max_atoms=max_atoms)
            if smi and smi != source:
                return smi
    return ""


def _op_swap_bioisostere(source: str, rng: random.Random, max_atoms: int = 36) -> str:
    """Safe medicinal-chemistry bioisostere swap: degree-1 leaf halogens/atoms or aromatic 6-ring cH <-> n."""
    m = Chem.MolFromSmiles(source)
    if m is None:
        return ""
    ri = m.GetRingInfo()
    six_arom = {i for r in ri.AtomRings() if len(r) == 6 and all(m.GetAtomWithIdx(j).GetIsAromatic() for j in r) for i in r}
    idxs = list(range(m.GetNumAtoms()))
    rng.shuffle(idxs)
    for idx in idxs[:16]:
        orig_a = m.GetAtomWithIdx(idx)
        cur = orig_a.GetSymbol()
        deg = orig_a.GetDegree()
        cands = []
        if deg == 1 and not orig_a.IsInRing():
            used_val = sum(int(round(b.GetBondTypeAsDouble())) for b in orig_a.GetBonds())
            if used_val == 1:
                cands = [e for e in ("F", "Cl", "C", "O", "N") if e != cur]
        elif idx in six_arom and cur in ("C", "N") and deg == 2:
            cands = ["N"] if cur == "C" else ["C"]
        if not cands:
            continue
        rw = _kekule_rw(source)
        if rw is None:
            continue
        atom = rw.GetAtomWithIdx(idx)
        new_e = rng.choice(cands)
        atom.SetAtomicNum(Chem.GetPeriodicTable().GetAtomicNumber(new_e))
        atom.SetNoImplicit(False)
        atom.SetNumExplicitHs(0)
        atom.SetFormalCharge(0)
        smi = sanitize_legal_smiles(rw.GetMol(), max_atoms=max_atoms)
        if smi and smi != source:
            return smi
    return ""


MEDCHEM_RGROUP_OPS = (
    "add_group",
    "replace_substituent",
    "delete_leaf",
    "prune_chain",
    "swap_bioisostere",
    "add_ring",
)


OP_FUNCS = {
    "add_atom": _op_add_atom,
    "delete_leaf": _op_delete_leaf,
    "prune_chain": _op_prune_chain,
    "swap_element": _op_swap_element,
    "swap_bioisostere": _op_swap_bioisostere,
    "bond_order": _op_bond_order,
    "ring_close": _op_ring_close,
    "ring_open": _op_ring_open,
    "add_ring": _op_add_ring,
    "fuse_ring": _op_fuse_ring,
    "add_group": _op_add_group,
    "rewire": _op_rewire,
    "replace_substituent": _op_replace_substituent,
}


def mutate_mol(
    source: str,
    rng: random.Random,
    *,
    max_atoms: int = 36,
    require_clean: bool = True,
    n_steps: int = 1,
    max_sa: float | None = 4.2,
    allowed_ops: tuple[str, ...] | None = None,
) -> str:
    """Apply 1 or 2 clean legal-graph mutations with monotonic PAINS/Brenk safety."""
    _, pb = alert_counts(source)
    cur = source
    op_pool = allowed_ops if allowed_ops is not None else MUTATION_OPS
    for _ in range(n_steps):
        ops = list(op_pool)
        rng.shuffle(ops)
        nxt = ""
        for op in ops:
            cand = OP_FUNCS[op](cur, rng, max_atoms=max_atoms)
            if not cand or cand == cur:
                continue
            if require_clean:
                pn, bn = alert_counts(cand)
                if pn > 0 or bn > pb:
                    continue
            if max_sa is not None:
                m_c = Chem.MolFromSmiles(cand)
                if m_c is None or float(sascorer.calculateScore(m_c)) > max_sa:
                    continue
            nxt = cand
            break
        if not nxt:
            return ""
        cur = nxt
    return cur if cur != source else ""


# ---------------------------------------------------------------------------
# Jensen (2019) Graph GA Crossover (Non-Ring Cut + Ring-Bond Cut)
# ---------------------------------------------------------------------------

def _split_non_ring(mol: Chem.Mol, rng: random.Random) -> list[tuple[Chem.Mol, int]]:
    """Cut one non-ring single bond and return [(fragment_without_dummy, attachment_atom_idx), ...]."""
    bonds = [
        b.GetIdx() for b in mol.GetBonds()
        if not b.IsInRing() and b.GetBondType() == Chem.BondType.SINGLE
    ]
    if not bonds:
        return []
    b_idx = rng.choice(bonds)
    fmol = Chem.FragmentOnBonds(mol, [b_idx], dummyLabels=[(1, 1)])
    frags = Chem.GetMolFrags(fmol, asMols=True, sanitizeFrags=False)
    out = []
    for f in frags:
        if f.GetNumHeavyAtoms() < 3:
            continue
        dummies = [a.GetIdx() for a in f.GetAtoms() if a.GetAtomicNum() == 0]
        if len(dummies) != 1:
            continue
        d = dummies[0]
        nbrs = f.GetAtomWithIdx(d).GetNeighbors()
        if len(nbrs) != 1:
            continue
        a_idx = nbrs[0].GetIdx()
        rw = Chem.RWMol(f)
        rw.RemoveAtom(d)
        if d < a_idx:
            a_idx -= 1
        out.append((rw.GetMol(), a_idx))
    return out


def _split_ring(mol: Chem.Mol, rng: random.Random) -> list[tuple[Chem.Mol, int, int]]:
    """Jensen-style 2-bond ring cut returning fragments with 2 attachment sites."""
    ri = mol.GetRingInfo()
    ring_bonds = [list(rb) for rb in ri.BondRings() if len(rb) in (5, 6)]
    if not ring_bonds:
        return []
    rb = rng.choice(ring_bonds)
    # Pick 2 non-adjacent bonds in the ring
    pairs = []
    for i in range(len(rb)):
        for j in range(i + 1, len(rb)):
            b1, b2 = mol.GetBondWithIdx(rb[i]), mol.GetBondWithIdx(rb[j])
            s1 = {b1.GetBeginAtomIdx(), b1.GetEndAtomIdx()}
            s2 = {b2.GetBeginAtomIdx(), b2.GetEndAtomIdx()}
            if not (s1 & s2):
                pairs.append((rb[i], rb[j]))
    if not pairs:
        return []
    b1_i, b2_i = rng.choice(pairs)
    try:
        m_kek = Chem.Mol(mol)
        Chem.Kekulize(m_kek, clearAromaticFlags=True)
        fmol = Chem.FragmentOnBonds(m_kek, [b1_i, b2_i], dummyLabels=[(1, 1), (2, 2)])
        frags = Chem.GetMolFrags(fmol, asMols=True, sanitizeFrags=False)
    except Exception:
        return []
    out = []
    for f in frags:
        if f.GetNumHeavyAtoms() < 4:
            continue
        dummies = sorted(
            [(a.GetIsotope(), a.GetIdx()) for a in f.GetAtoms() if a.GetAtomicNum() == 0]
        )
        if len(dummies) != 2:
            continue
        att = []
        d_idxs = [x[1] for x in dummies]
        ok = True
        for d in d_idxs:
            nbrs = f.GetAtomWithIdx(d).GetNeighbors()
            if len(nbrs) != 1:
                ok = False
                break
            att.append(nbrs[0].GetIdx())
        if not ok or att[0] == att[1]:
            continue
        rw = Chem.RWMol(f)
        # Remove higher index first and remap attachment indices
        for d in sorted(d_idxs, reverse=True):
            rw.RemoveAtom(d)
            att = [a - 1 if d < a else a for a in att]
        out.append((rw.GetMol(), att[0], att[1]))
    return out


def crossover_mols(
    smi_a: str,
    smi_b: str,
    rng: random.Random,
    *,
    max_atoms: int = 36,
    require_clean: bool = True,
    max_sa: float | None = 4.2,
) -> str:
    """Jensen (2019) Graph GA crossover (non-ring single-bond splice + ring-cut splice)."""
    ma, mb = Chem.MolFromSmiles(smi_a), Chem.MolFromSmiles(smi_b)
    if ma is None or mb is None:
        return ""
    pb = min(alert_counts(ma)[1], alert_counts(mb)[1])

    # Try 8 attempts mixing non-ring cut (70%) and ring cut (30%)
    for _ in range(8):
        if rng.random() < 0.70:
            fa_list = _split_non_ring(ma, rng)
            fb_list = _split_non_ring(mb, rng)
            if not fa_list or not fb_list:
                continue
            fa, ia = rng.choice(fa_list)
            fb, ib = rng.choice(fb_list)
            if fa.GetNumHeavyAtoms() + fb.GetNumHeavyAtoms() > max_atoms:
                continue
            comb = Chem.RWMol(Chem.CombineMols(fa, fb))
            comb.AddBond(ia, fa.GetNumAtoms() + ib, Chem.BondType.SINGLE)
            cand = sanitize_legal_smiles(
                comb.GetMol(),
                min_atoms=10,
                max_atoms=max_atoms,
                require_clean_alerts=require_clean,
                parent_brenk=pb,
                max_sa=max_sa,
            )
            if cand and cand != smi_a and cand != smi_b:
                return cand
        else:
            fa_list = _split_ring(ma, rng)
            fb_list = _split_ring(mb, rng)
            if not fa_list or not fb_list:
                continue
            fa, ia1, ia2 = rng.choice(fa_list)
            fb, ib1, ib2 = rng.choice(fb_list)
            if fa.GetNumHeavyAtoms() + fb.GetNumHeavyAtoms() > max_atoms:
                continue
            comb = Chem.RWMol(Chem.CombineMols(fa, fb))
            off = fa.GetNumAtoms()
            if rng.random() < 0.5:
                comb.AddBond(ia1, off + ib1, Chem.BondType.SINGLE)
                comb.AddBond(ia2, off + ib2, Chem.BondType.SINGLE)
            else:
                comb.AddBond(ia1, off + ib2, Chem.BondType.SINGLE)
                comb.AddBond(ia2, off + ib1, Chem.BondType.SINGLE)
            cand = sanitize_legal_smiles(
                comb.GetMol(),
                min_atoms=10,
                max_atoms=max_atoms,
                require_clean_alerts=require_clean,
                parent_brenk=pb,
                max_sa=max_sa,
            )
            if cand and cand != smi_a and cand != smi_b:
                return cand
    return ""


def _build_brics_compat() -> dict[int, tuple[int, ...]]:
    pairs: dict[int, set[int]] = {}
    for grp in BRICS.reactionDefs:
        for a, b, bond_type in grp:
            if bond_type != "-":
                continue
            ia = int("".join(c for c in a if c.isdigit()))
            ib = int("".join(c for c in b if c.isdigit()))
            pairs.setdefault(ia, set()).add(ib)
            pairs.setdefault(ib, set()).add(ia)
    return {k: tuple(sorted(v)) for k, v in pairs.items()}


_BRICS_COMPAT: dict[int, tuple[int, ...]] = _build_brics_compat()


def _parse_brics_synthon(frag_smi: str) -> tuple | None:
    """Parse a BRICSDecompose SMILES into stripped core mol + attachment atom indices + BRICS labels."""
    m = Chem.MolFromSmiles(frag_smi)
    if m is None:
        return None
    dummies = [(a.GetIdx(), int(a.GetIsotope())) for a in m.GetAtoms() if a.GetAtomicNum() == 0]
    if len(dummies) not in (1, 2):
        return None
    n_heavy = sum(1 for a in m.GetAtoms() if a.GetAtomicNum() > 1)
    if not (3 <= n_heavy <= 20):
        return None
    att = []
    labels = []
    for d_idx, iso in dummies:
        nbrs = m.GetAtomWithIdx(d_idx).GetNeighbors()
        if len(nbrs) != 1 or iso <= 0:
            return None
        att.append(nbrs[0].GetIdx())
        labels.append(iso)
    if len(att) == 2 and att[0] == att[1]:
        return None
    rw = Chem.RWMol(m)
    for d_idx, _ in sorted(dummies, key=lambda x: x[0], reverse=True):
        rw.RemoveAtom(d_idx)
        att = [a - 1 if d_idx < a else a for a in att]
    return (rw.GetMol(), tuple(att), tuple(labels), n_heavy)


def brics_recombine_pool(
    elite_smis: list[str],
    partner_smis: list[str],
    rng: random.Random,
    *,
    n_target: int = 320,
    max_atoms: int = 36,
    max_sa: float = 3.5,
    require_clean: bool = True,
    seen: set[str] | None = None,
) -> list[str]:
    """Generate 100% BRICS reaction-valid, low-SA molecules via bounded O(N) synthon stitching.

    Uses exact RDKit `BRICS.BRICSDecompose` + `BRICS.reactionDefs` single-bond compatibility rules
    for 1-step (`cap + cap`) and 2-step (`cap + 2-point core + cap`) medicinal-chemistry synthesis.
    Strictly bounded runtime (<0.5s/call) and 100% deterministic under `rng`.
    """
    e1_by_lbl: dict[int, list[tuple]] = {}
    e2_cores: list[tuple] = []
    p1_by_lbl: dict[int, list[tuple]] = {}
    p2_cores: list[tuple] = []

    def _harvest(smis: list[str], d1: dict[int, list[tuple]], d2: list[tuple], seen_f: set[str]) -> None:
        for s in smis:
            m = Chem.MolFromSmiles(s)
            if m is None:
                continue
            try:
                frags = sorted(BRICS.BRICSDecompose(m, minFragmentSize=3))
            except Exception:
                continue
            for fs in frags:
                if fs in seen_f:
                    continue
                seen_f.add(fs)
                parsed = _parse_brics_synthon(fs)
                if parsed is None:
                    continue
                _, att, lbls, _ = parsed
                if len(att) == 1:
                    d1.setdefault(lbls[0], []).append(parsed)
                else:
                    d2.append(parsed)

    seen_f: set[str] = set()
    _harvest(elite_smis, e1_by_lbl, e2_cores, seen_f)
    p_sample = list(partner_smis)
    rng.shuffle(p_sample)
    _harvest(p_sample[:140], p1_by_lbl, p2_cores, seen_f)

    # Combined pools for partner lookup
    all1_by_lbl: dict[int, list[tuple]] = {}
    for src in (e1_by_lbl, p1_by_lbl):
        for lbl, lst in src.items():
            all1_by_lbl.setdefault(lbl, []).extend(lst)
    all1_flat = [item for lst in all1_by_lbl.values() for item in lst]
    e1_flat = [item for lst in e1_by_lbl.values() for item in lst]
    all2 = e2_cores + p2_cores
    if not all1_flat:
        return []

    local_seen = set(seen) if seen else set()
    local_seen.update(elite_smis)
    results: list[str] = []
    max_attempts = max(600, n_target * 5)

    for _ in range(max_attempts):
        if len(results) >= n_target:
            break
        use_2step = bool(all2) and (rng.random() < 0.45)
        mol_out = None
        if not use_2step:
            # 1-step BRICS reaction: elite cap + compatible cap
            fa = rng.choice(e1_flat) if (e1_flat and rng.random() < 0.80) else rng.choice(all1_flat)
            ma, (ia,), (la,), na = fa
            compat_lbls = [lb for lb in _BRICS_COMPAT.get(la, ()) if lb in all1_by_lbl]
            if not compat_lbls:
                continue
            lb = rng.choice(compat_lbls)
            # Prefer elite partner 35% of the time if available, else full synthon pool
            if lb in e1_by_lbl and rng.random() < 0.35:
                fb = rng.choice(e1_by_lbl[lb])
            else:
                fb = rng.choice(all1_by_lbl[lb])
            mb, (ib,), _, nb = fb
            if not (12 <= na + nb <= max_atoms):
                continue
            comb = Chem.RWMol(Chem.CombineMols(ma, mb))
            comb.AddBond(ia, ma.GetNumAtoms() + ib, Chem.BondType.SINGLE)
            mol_out = comb.GetMol()
        else:
            # 2-step BRICS reaction: cap_A + 2-point core + cap_B
            fc = rng.choice(e2_cores) if (e2_cores and rng.random() < 0.60) else rng.choice(all2)
            mc, (ic1, ic2), (lc1, lc2), nc = fc
            c1 = [lb for lb in _BRICS_COMPAT.get(lc1, ()) if lb in all1_by_lbl]
            c2 = [lb for lb in _BRICS_COMPAT.get(lc2, ()) if lb in all1_by_lbl]
            if not c1 or not c2:
                continue
            l1, l2 = rng.choice(c1), rng.choice(c2)
            f1 = rng.choice(e1_by_lbl[l1]) if (l1 in e1_by_lbl and rng.random() < 0.45) else rng.choice(all1_by_lbl[l1])
            f2 = rng.choice(e1_by_lbl[l2]) if (l2 in e1_by_lbl and rng.random() < 0.45) else rng.choice(all1_by_lbl[l2])
            m1, (i1,), _, n1 = f1
            m2, (i2,), _, n2 = f2
            if not (12 <= nc + n1 + n2 <= max_atoms):
                continue
            comb1 = Chem.RWMol(Chem.CombineMols(mc, m1))
            off1 = mc.GetNumAtoms()
            comb1.AddBond(ic1, off1 + i1, Chem.BondType.SINGLE)
            comb2 = Chem.RWMol(Chem.CombineMols(comb1.GetMol(), m2))
            off2 = comb1.GetNumAtoms()
            comb2.AddBond(ic2, off2 + i2, Chem.BondType.SINGLE)
            mol_out = comb2.GetMol()

        smi = sanitize_legal_smiles(
            mol_out,
            min_atoms=12,
            max_atoms=max_atoms,
            require_clean_alerts=require_clean,
            parent_brenk=0,
            max_sa=max_sa,
        )
        if smi and smi not in local_seen:
            local_seen.add(smi)
            results.append(smi)
    return results


# ---------------------------------------------------------------------------
# PoseBusters-Grade 3D Complex Audit + Zero-Leakage Target Pocket Occupancy
# ---------------------------------------------------------------------------

def audit_complex_pdb(
    pdb_path: Path,
    smi: str,
    pocket_positions: list[int],
    *,
    pocket_atom_cutoff: float = 5.0,
    pocket_res_cutoff: float = 4.5,
    compute_strain: bool = False,
) -> dict:
    """Audit predicted 3D protein-ligand complex PDB for pocket occupancy + official-threshold PoseBusters geometry.

    Uses ONLY `pocket_positions` (1-indexed protein sequence positions from `pocket.json`),
    with ZERO crystal ligand coordinates. Enforces official PoseBusters thresholds (`0.75x` Bondi
    vdW protein-ligand clash threshold and `< 0.075 A` aromatic ring planarity) and optionally
    computes MMFF94 internal conformational strain energy (`mmff_strain_kcal`).
    """
    out = {
        "pdb_exists": pdb_path.exists(),
        "in_pocket_atom_frac": 0.0,
        "pocket_res_hit_frac": 0.0,
        "n_contacts_4A": 0,
        "n_hbonds": 0,
        "contacts": [],
        "hbonds": [],
        "lig_sanitized": False,
        "max_bond_err_A": None,
        "max_angle_err_deg": None,
        "max_arom_plane_err_A": None,
        "n_internal_clashes": None,
        "n_pl_vdw_clashes": None,
        "min_pl_dist_A": None,
        "mmff_strain_kcal": None,
        "geom_pb_pass": False,
    }
    if not pdb_path.exists():
        return out

    pocket_set = set(int(p) for p in pocket_positions)
    prot_c, prot_e, prot_res, prot_pos, prot_aname = [], [], [], [], []
    lig_c, lig_e, lig_aname, lig_lines = [], [], [], []

    for ln in pdb_path.read_text().splitlines():
        if not (ln.startswith("ATOM  ") or ln.startswith("HETATM")):
            continue
        ch = ln[21:22].strip()
        el = ln[76:78].strip() if len(ln) >= 78 else ln[12:16].strip()[0]
        el = el.capitalize() if len(el) <= 2 else el[0].upper()
        if el == "H":
            continue
        x, y, z = float(ln[30:38]), float(ln[38:46]), float(ln[46:54])
        aname = ln[12:16].strip()
        if ch == "A":
            resi = int(ln[22:26])
            resn = ln[17:20].strip()
            prot_c.append((x, y, z))
            prot_e.append(el)
            prot_res.append(f"{resn}{resi}")
            prot_pos.append(resi)
            prot_aname.append(aname)
        elif ch == "B":
            lig_c.append((x, y, z))
            lig_e.append(el)
            lig_aname.append(aname)
            lig_lines.append(ln)

    if not prot_c or not lig_c:
        return out

    P = np.asarray(prot_c, dtype=np.float64)
    L = np.asarray(lig_c, dtype=np.float64)
    dmat = np.linalg.norm(P[:, None, :] - L[None, :, :], axis=-1)  # (n_prot_atoms, n_lig_atoms)
    min_pl = float(dmat.min())

    # Protein-ligand vdW clashes (official PoseBusters 0.75x Bondi vdW threshold!)
    pr = np.array([VDW_RADII.get(e, 1.70) for e in prot_e])[:, None]
    lr = np.array([VDW_RADII.get(e, 1.70) for e in lig_e])[None, :]
    n_vdw = int((dmat < 0.75 * (pr + lr)).sum())

    # All 4.0 A contacts + polar H-bonds (<= 3.5 A)
    contacts = set()
    hbonds = []
    pi, li = np.where(dmat <= 4.0)
    for i, j in zip(pi, li):
        contacts.add(prot_res[i])
        if dmat[i, j] <= 3.5 and prot_e[i] in ("N", "O") and lig_e[j] in ("N", "O"):
            hbonds.append((round(float(dmat[i, j]), 2), f"{prot_res[i]}.{prot_aname[i]}", f"LIG.{lig_aname[j]}"))
    hbonds.sort()

    # Exact target-pocket occupancy (using ONLY pocket_positions from pocket.json)
    pkt_mask = np.array([pos in pocket_set for pos in prot_pos], dtype=bool)
    if pkt_mask.any():
        d_pkt = dmat[pkt_mask]  # (n_pkt_atoms, n_lig_atoms)
        in_pkt_atom_frac = float((d_pkt.min(axis=0) <= pocket_atom_cutoff).mean())
        hit_res = {prot_pos[i] for i in np.where(pkt_mask)[0] if dmat[i].min() <= pocket_res_cutoff}
        pkt_res_hit_frac = float(len(hit_res) / max(1, len(pocket_set)))
    else:
        in_pkt_atom_frac = 0.0
        pkt_res_hit_frac = 0.0

    # PoseBusters-style internal 3D geometry audit
    lig_mol = Chem.MolFromPDBBlock("\n".join(lig_lines) + "\nEND\n", sanitize=False, removeHs=True)
    tmpl = Chem.MolFromSmiles(smi)
    sanitized, max_berr, max_aerr, max_perr, n_int = False, None, None, None, None
    if lig_mol is not None and tmpl is not None:
        try:
            mol_bo = AllChem.AssignBondOrdersFromTemplate(tmpl, lig_mol)
            Chem.SanitizeMol(mol_bo)
            sanitized = True
            conf = mol_bo.GetConformer()
            pos = conf.GetPositions()

            ref = Chem.AddHs(Chem.Mol(mol_bo))
            params = AllChem.ETKDGv3()
            params.randomSeed = 42
            if AllChem.EmbedMolecule(ref, params) != 0:
                params.useRandomCoords = True
                AllChem.EmbedMolecule(ref, params)
            if AllChem.MMFFHasAllMoleculeParams(ref):
                AllChem.MMFFOptimizeMolecule(ref, maxIters=200)
            ref = Chem.RemoveHs(ref)
            rconf = ref.GetConformer()

            # Bond length errors
            berrs = [
                abs(
                    rdMolTransforms.GetBondLength(conf, b.GetBeginAtomIdx(), b.GetEndAtomIdx())
                    - rdMolTransforms.GetBondLength(rconf, b.GetBeginAtomIdx(), b.GetEndAtomIdx())
                )
                for b in mol_bo.GetBonds()
            ]
            max_berr = float(max(berrs)) if berrs else 0.0

            # Bond angle errors (degrees)
            aerrs = []
            for a in mol_bo.GetAtoms():
                nbrs = [nb.GetIdx() for nb in a.GetNeighbors()]
                for i1 in range(len(nbrs)):
                    for i2 in range(i1 + 1, len(nbrs)):
                        ang1 = rdMolTransforms.GetAngleDeg(conf, nbrs[i1], a.GetIdx(), nbrs[i2])
                        ang2 = rdMolTransforms.GetAngleDeg(rconf, nbrs[i1], a.GetIdx(), nbrs[i2])
                        aerrs.append(abs(ang1 - ang2))
            max_aerr = float(max(aerrs)) if aerrs else 0.0

            # Aromatic ring planarity (max out-of-plane distance in Å)
            perrs = []
            for ring in mol_bo.GetRingInfo().AtomRings():
                if len(ring) >= 5 and all(mol_bo.GetAtomWithIdx(idx).GetIsAromatic() for idx in ring):
                    pts = pos[list(ring)]
                    ctr = pts - pts.mean(axis=0)
                    _, _, vt = np.linalg.svd(ctr)
                    normal = vt[-1]
                    perrs.append(float(np.max(np.abs(ctr @ normal))))
            max_perr = float(max(perrs)) if perrs else 0.0

            # Internal non-bonded clashes
            dm = Chem.GetDistanceMatrix(mol_bo)
            pd = np.linalg.norm(pos[:, None, :] - pos[None, :, :], axis=-1)
            nb = (dm >= 3.0) & np.triu(np.ones_like(dm, dtype=bool), k=1)
            n_int = int((pd[nb] < 1.15).sum()) if nb.any() else 0

            # Optional MMFF94 internal conformational strain energy (kcal/mol)
            if compute_strain:
                try:
                    m_pose = Chem.AddHs(Chem.Mol(mol_bo), addCoords=True)
                    mp_props = AllChem.MMFFGetMoleculeProperties(m_pose)
                    if mp_props is not None:
                        ff_h = AllChem.MMFFGetMoleculeForceField(m_pose, mp_props)
                        for a in m_pose.GetAtoms():
                            if a.GetAtomicNum() > 1:
                                ff_h.AddFixedPoint(a.GetIdx())
                        ff_h.Minimize(maxIts=200)
                        e_pose = ff_h.CalcEnergy()
                        m_min = Chem.Mol(m_pose)
                        ff_full = AllChem.MMFFGetMoleculeForceField(m_min, AllChem.MMFFGetMoleculeProperties(m_min))
                        ff_full.Minimize(maxIts=400)
                        e_min = ff_full.CalcEnergy()
                        m_etk = Chem.AddHs(Chem.MolFromSmiles(smi))
                        p_etk = AllChem.ETKDGv3()
                        p_etk.randomSeed = 42
                        for cid in AllChem.EmbedMultipleConfs(m_etk, numConfs=8, params=p_etk):
                            ff_c = AllChem.MMFFGetMoleculeForceField(m_etk, AllChem.MMFFGetMoleculeProperties(m_etk), confId=cid)
                            if ff_c:
                                ff_c.Minimize(maxIts=250)
                                e_min = min(e_min, ff_c.CalcEnergy())
                        out["mmff_strain_kcal"] = round(float(e_pose - e_min), 2)
                except Exception:
                    pass
        except Exception:
            pass

    geom_pass = bool(
        sanitized
        and max_berr is not None and max_berr < 0.25
        and max_aerr is not None and max_aerr < 20.0
        and max_perr is not None and max_perr < 0.075
        and n_int == 0
        and n_vdw == 0
        and 1.80 <= min_pl <= 5.00
    )

    out.update({
        "in_pocket_atom_frac": round(in_pkt_atom_frac, 4),
        "pocket_res_hit_frac": round(pkt_res_hit_frac, 4),
        "n_contacts_4A": len(contacts),
        "n_hbonds": len(hbonds),
        "contacts": sorted(contacts),
        "hbonds": hbonds[:8],
        "lig_sanitized": sanitized,
        "max_bond_err_A": round(max_berr, 3) if max_berr is not None else None,
        "max_angle_err_deg": round(max_aerr, 1) if max_aerr is not None else None,
        "max_arom_plane_err_A": round(max_perr, 3) if max_perr is not None else None,
        "n_internal_clashes": n_int,
        "n_pl_vdw_clashes": n_vdw,
        "min_pl_dist_A": round(min_pl, 3),
        "geom_pb_pass": geom_pass,
    })
    return out

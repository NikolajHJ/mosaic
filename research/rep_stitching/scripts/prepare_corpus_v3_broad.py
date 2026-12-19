"""Build Expanded Zero-Leakage Corpus v3 (~175k ZINC250k + 25k Generic Polycyclic/Fused-Ring Augmented Mols).

Directly addresses Diagnostic 1's finding that ZINC-61k GRU VAEs lose ~2.2 kcal/mol Vina on OOD fused/polycyclic
scaffolds (mean ZINC Tan = 0.22-0.25):
  - Uses ALL 250k ZINC molecules (not just 90k -> ~3x more scaffolds!)
  - Adds 25k generic synthetic polycyclic/biaryl/ring-bridged molecules generated purely by random RDKit
    fragment-joining / ring-closure on training molecules (ZERO protein/target info!)
  - Preserves STRICT zero leakage: excludes ALL molecules with Tanimoto >= 0.60 to any of the 11 crystal refs
    AND excludes ALL 2,048 Pilot 1 molecules AND their Murcko scaffolds (so Pilot 1 remains 100% unseen!).
  - Keeps broader SELFIES vocabulary (including stereochemistry/charge/sulfur variants up to max_len=80).
"""
import concurrent.futures
import csv
import json
import random
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, "/work3/s224177/stitching_mol_20261219/pydeps")

import selfies as sf
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import QED, rdFingerprintGenerator
from rdkit.Chem.Scaffolds import MurckoScaffold

RDLogger.DisableLog("rdApp.*")
ROOT = Path("/work3/s224177/stitching_mol_20261219")
ALLOWED_ATOMS = {6, 7, 8, 9, 15, 16, 17, 35, 53}

_FPGEN = None
_REF_FPS = None
_BAN_SCAFF = None
_BAN_SMI = None


def _init_w(ref_smis, ban_scaff, ban_smi):
    global _FPGEN, _REF_FPS, _BAN_SCAFF, _BAN_SMI
    RDLogger.DisableLog("rdApp.*")
    _FPGEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    _REF_FPS = [_FPGEN.GetFingerprint(Chem.MolFromSmiles(s)) for s in ref_smis]
    _BAN_SCAFF = set(ban_scaff)
    _BAN_SMI = set(ban_smi)


def _clean_batch(raw_smis):
    out = []
    leak = 0
    for s in raw_smis:
        mol = Chem.MolFromSmiles(s)
        if mol is None or len(Chem.GetMolFrags(mol)) != 1:
            continue
        if abs(Chem.GetFormalCharge(mol)) > 1:
            continue
        if any(a.GetNumRadicalElectrons() > 0 or a.GetAtomicNum() not in ALLOWED_ATOMS for a in mol.GetAtoms()):
            continue
        ha = mol.GetNumHeavyAtoms()
        if not (10 <= ha <= 40):
            continue
        can = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=False)
        if can in _BAN_SMI:
            continue
        mc = Chem.MolFromSmiles(can)
        if mc is None:
            continue
        try:
            sc = MurckoScaffold.MurckoScaffoldSmiles(mol=mc)
        except Exception:
            sc = ""
        if sc and sc in _BAN_SCAFF:
            continue
        q = float(QED.qed(mc))
        if q < 0.20:
            continue
        fp = _FPGEN.GetFingerprint(mc)
        if max(DataStructs.BulkTanimotoSimilarity(fp, _REF_FPS)) >= 0.60:
            leak += 1
            continue
        try:
            sfs = sf.encoder(can)
            toks = list(sf.split_selfies(sfs))
            if len(toks) > 80:
                continue
        except Exception:
            continue
        out.append((can, sfs, ha, round(q, 4)))
    return out, leak


def _make_polycyclic_batch(args):
    seed, base_smis, n_target = args
    rng = random.Random(seed)
    RDLogger.DisableLog("rdApp.*")
    # Generic ring fragments to fuse/link (purely standard organic rings — zero target info!)
    RING_FRAGS = [
        "c1ccccc1", "c1ccncc1", "c1ccoc1", "c1ccsc1", "c1cc[nH]c1",
        "c1cncnc1", "c1cn[nH]c1", "c1cscn1", "c1cocn1", "c1ccc2ccccc2c1",
        "c1ccc2[nH]ccc2c1", "c1ccc2occc2c1", "c1ccc2ncccc2c1", "C1CCNCC1", "C1CCOCC1",
    ]
    ring_mols = [Chem.MolFromSmiles(r) for r in RING_FRAGS]
    generated = []
    attempts = 0
    while len(generated) < n_target and attempts < n_target * 12:
        attempts += 1
        s1 = rng.choice(base_smis)
        m1 = Chem.MolFromSmiles(s1)
        if m1 is None:
            continue
        mode = rng.random()
        try:
            if mode < 0.50:
                # Attach a random ring fragment to a random substitutable atom (builds biaryls/polycyclics!)
                m2 = rng.choice(ring_mols)
                c1 = [a.GetIdx() for a in m1.GetAtoms() if a.GetTotalNumHs() > 0 and a.GetAtomicNum() in (6, 7)]
                c2 = [a.GetIdx() for a in m2.GetAtoms() if a.GetTotalNumHs() > 0 and a.GetAtomicNum() in (6, 7)]
                if not c1 or not c2:
                    continue
                comb = Chem.CombineMols(m1, m2)
                rw = Chem.RWMol(comb)
                i1 = rng.choice(c1)
                i2 = m1.GetNumAtoms() + rng.choice(c2)
                rw.AddBond(i1, i2, Chem.BondType.SINGLE)
                # Optionally add a second bond to form a fused/bridged polycyclic ring!
                if rng.random() < 0.45:
                    n1s = [n.GetIdx() for n in m1.GetAtomWithIdx(i1).GetNeighbors() if n.GetTotalNumHs() > 0 and n.GetAtomicNum() in (6, 7)]
                    n2s = [m1.GetNumAtoms() + n.GetIdx() for n in m2.GetAtomWithIdx(i2 - m1.GetNumAtoms()).GetNeighbors() if n.GetTotalNumHs() > 0 and n.GetAtomicNum() in (6, 7)]
                    if n1s and n2s:
                        rw.AddBond(rng.choice(n1s), rng.choice(n2s), Chem.BondType.SINGLE)
                nm = rw.GetMol()
                Chem.SanitizeMol(nm)
            else:
                # Internal cyclization: form a new ring between two non-bonded atoms at graph distance 3-5
                dm = Chem.GetDistanceMatrix(m1)
                pairs = []
                na = m1.GetNumAtoms()
                for i in range(na):
                    if m1.GetAtomWithIdx(i).GetTotalNumHs() == 0 or m1.GetAtomWithIdx(i).GetAtomicNum() not in (6, 7):
                        continue
                    for j in range(i + 1, na):
                        if 3 <= dm[i, j] <= 5 and m1.GetAtomWithIdx(j).GetTotalNumHs() > 0 and m1.GetAtomWithIdx(j).GetAtomicNum() in (6, 7):
                            pairs.append((i, j))
                if not pairs:
                    continue
                i, j = rng.choice(pairs)
                rw = Chem.RWMol(m1)
                rw.AddBond(i, j, Chem.BondType.SINGLE)
                nm = rw.GetMol()
                Chem.SanitizeMol(nm)
            if 14 <= nm.GetNumHeavyAtoms() <= 38:
                generated.append(Chem.MolToSmiles(nm, canonical=True, isomericSmiles=False))
        except Exception:
            continue
    return generated


def main():
    t0 = time.time()
    refs = json.loads((ROOT / "data/reference_ligands.json").read_text())
    ref_smis = [v["smiles"] for v in refs.values()]
    pilot = json.loads((ROOT / "data/pilot1_molecules.json").read_text())
    old_corp = json.loads((ROOT / "data/vae_corpus.json").read_text())

    # Strictly exclude ALL 2,048 Pilot 1 molecules + their Murcko scaffolds + old val set!
    ban_smi = set(m["smiles"] for m in pilot) | set(r[0] for r in old_corp["val"])
    ban_scaff = set()
    for s in ban_smi:
        try:
            sc = MurckoScaffold.MurckoScaffoldSmiles(mol=Chem.MolFromSmiles(s))
            if sc:
                ban_scaff.add(sc)
        except Exception:
            pass
    print(f"Zero-leakage bans: {len(ref_smis)} refs (<0.60 Tan), {len(ban_smi)} held-out mols, {len(ban_scaff)} held-out scaffolds", flush=True)

    raw_smiles = []
    with (ROOT / "data/zinc250k.csv").open() as f:
        for row in csv.DictReader(f):
            s = row["smiles"].strip()
            if s:
                raw_smiles.append(s)
    print(f"Loaded {len(raw_smiles)} raw ZINC250k SMILES", flush=True)

    chunks = [raw_smiles[i : i + 4000] for i in range(0, len(raw_smiles), 4000)]
    seen = set()
    kept = []
    leaks = 0
    with concurrent.futures.ProcessPoolExecutor(max_workers=8, initializer=_init_w, initargs=(ref_smis, list(ban_scaff), list(ban_smi))) as ex:
        for out_c, lk in ex.map(_clean_batch, chunks):
            leaks += lk
            for item in out_c:
                if item[0] not in seen:
                    seen.add(item[0])
                    kept.append(item)
    print(f"Clean ZINC250k: {len(kept)} unique mols (excluded {leaks} ref-leaks) in {time.time()-t0:.1f}s", flush=True)

    # Generate 28,000 generic polycyclic/fused-ring synthetic molecules from training ZINC mols
    base_pool = [r[0] for r in kept if 12 <= r[2] <= 24]
    rng = random.Random(20261225)
    rng.shuffle(base_pool)
    poly_args = [(1000 + w, base_pool[w::8][:8000], 4000) for w in range(8)]
    poly_raw = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=8) as ex:
        for res in ex.map(_make_polycyclic_batch, poly_args):
            poly_raw.extend(res)
    poly_raw = list(dict.fromkeys(poly_raw))
    p_chunks = [poly_raw[i : i + 2000] for i in range(0, len(poly_raw), 2000)]
    poly_kept = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=8, initializer=_init_w, initargs=(ref_smis, list(ban_scaff), list(ban_smi))) as ex:
        for out_c, lk in ex.map(_clean_batch, p_chunks):
            leaks += lk
            for item in out_c:
                if item[0] not in seen:
                    seen.add(item[0])
                    poly_kept.append(item)
    print(f"Generic polycyclic augmentation: +{len(poly_kept)} unique mols (total={len(kept)+len(poly_kept)})", flush=True)

    train_all = kept + poly_kept
    rng.shuffle(train_all)

    # Build comprehensive vocab (all tokens appearing >= 5 times + essential standard SELFIES tokens)
    tok_counts = Counter()
    for _, sfs, _, _ in train_all:
        tok_counts.update(sf.split_selfies(sfs))
    for _, sfs, _, _ in old_corp["val"]:
        tok_counts.update(sf.split_selfies(sfs))
    vocab = ["<PAD>", "<BOS>", "<EOS>"] + sorted(t for t, c in tok_counts.items() if c >= 5)
    vocab_set = set(vocab)

    train_clean = [r for r in train_all if all(t in vocab_set for t in sf.split_selfies(r[1]))]
    val_clean = [r for r in old_corp["val"] if all(t in vocab_set for t in sf.split_selfies(r[1]))]

    out = {
        "vocab": vocab,
        "max_len": 80,
        "n_zinc": len(kept),
        "n_polycyclic_aug": len(poly_kept),
        "excluded_ref_leaks": leaks,
        "train": train_clean,
        "val": val_clean,
    }
    out_p = ROOT / "data/vae_corpus_v3_broad.json"
    out_p.write_text(json.dumps(out))
    print(f"Saved {out_p}: train={len(train_clean)}, val={len(val_clean)}, vocab={len(vocab)} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()

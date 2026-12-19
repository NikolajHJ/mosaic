"""Fast parallel preparation of zero-leakage drug-like corpus for SELFIES VAE + Pilot 1 stitching."""
import concurrent.futures
import csv
import json
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, "/work3/s224177/stitching_mol_20261219/pydeps")

import selfies as sf
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import QED, rdFingerprintGenerator
from rdkit.Chem.Scaffolds import MurckoScaffold

RDLogger.DisableLog("rdApp.*")

ROOT = Path("/work3/s224177/stitching_mol_20261219")
FIXTURES = Path("/work3/s224177/overnight_20261217/scoring/fixtures")
ALLOWED_ATOMS = {6, 7, 8, 9, 15, 16, 17, 35, 53}
TARGETS = ["brd4", "2iok", "2p15", "2v3d", "3a2i", "3zme", "4zzn", "5l2m", "t4l", "flua", "male"]

_FPGEN = None
_REF_FPS = None


def _init_worker(ref_smiles_list):
    global _FPGEN, _REF_FPS
    RDLogger.DisableLog("rdApp.*")
    _FPGEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    _REF_FPS = [_FPGEN.GetFingerprint(Chem.MolFromSmiles(s)) for s in ref_smiles_list]


def _process_chunk(raw_list):
    out = []
    leak = 0
    for raw_smi in raw_list:
        mol = Chem.MolFromSmiles(raw_smi)
        if mol is None or len(Chem.GetMolFrags(mol)) != 1 or Chem.GetFormalCharge(mol) != 0:
            continue
        if any(a.GetNumRadicalElectrons() > 0 or a.GetAtomicNum() not in ALLOWED_ATOMS for a in mol.GetAtoms()):
            continue
        n_heavy = mol.GetNumHeavyAtoms()
        if not (10 <= n_heavy <= 38):
            continue
        smi = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=False)
        mol_c = Chem.MolFromSmiles(smi)
        if mol_c is None:
            continue
        qed_val = float(QED.qed(mol_c))
        if qed_val < 0.25:
            continue
        fp = _FPGEN.GetFingerprint(mol_c)
        if max(DataStructs.BulkTanimotoSimilarity(fp, _REF_FPS)) >= 0.60:
            leak += 1
            continue
        try:
            sf_str = sf.encoder(smi)
            tokens = list(sf.split_selfies(sf_str))
            if len(tokens) > 72:
                continue
        except Exception:
            continue
        out.append((smi, sf_str, n_heavy, round(qed_val, 4)))
    return out, leak


def load_reference_ligands():
    refs = {}
    for t in TARGETS:
        sdf = FIXTURES / t / "reference.sdf"
        if not sdf.exists():
            continue
        suppl = Chem.SDMolSupplier(str(sdf), removeHs=True)
        mol = next((m for m in suppl if m is not None), None)
        if mol is None:
            continue
        smi = Chem.MolToSmiles(mol, canonical=True)
        refs[t] = {
            "target": t,
            "smiles": smi,
            "inchikey": Chem.MolToInchiKey(mol),
            "heavy_atoms": mol.GetNumHeavyAtoms(),
            "qed": float(QED.qed(mol)),
        }
    return refs


def main():
    t0 = time.time()
    refs = load_reference_ligands()
    ref_smiles = [v["smiles"] for v in refs.values()]
    print(f"Loaded {len(refs)} reference ligands for hard Tanimoto<0.60 zero-leakage exclusion.", flush=True)

    zinc_path = ROOT / "data" / "zinc250k.csv"
    raw_smiles = []
    with zinc_path.open() as f:
        for row in csv.DictReader(f):
            s = row["smiles"].strip()
            if s:
                raw_smiles.append(s)
            if len(raw_smiles) >= 90000:
                break

    chunk_size = 2000
    chunks = [raw_smiles[i : i + chunk_size] for i in range(0, len(raw_smiles), chunk_size)]
    seen = set()
    kept = []
    excluded_leak = 0
    with concurrent.futures.ProcessPoolExecutor(max_workers=4, initializer=_init_worker, initargs=(ref_smiles,)) as ex:
        for out_c, lk in ex.map(_process_chunk, chunks):
            excluded_leak += lk
            for item in out_c:
                if item[0] not in seen:
                    seen.add(item[0])
                    kept.append(item)

    print(f"Processed {len(raw_smiles)} raw -> kept={len(kept)} unique clean, excluded_leak={excluded_leak} in {time.time()-t0:.1f}s", flush=True)

    rng = random.Random(20261219)
    rng.shuffle(kept)

    # Pick 2048 scaffold-diverse pilot molecules + 1024 val molecules, strictly unseen by VAE train!
    pilot_mols = []
    pilot_scaffolds = set()
    vae_val = []
    vae_train = []

    for item in kept:
        if len(pilot_mols) < 2048:
            scaf = MurckoScaffold.MurckoScaffoldSmiles(mol=Chem.MolFromSmiles(item[0]))
            if scaf == "" or scaf not in pilot_scaffolds:
                pilot_mols.append(item)
                if scaf:
                    pilot_scaffolds.add(scaf)
            else:
                vae_train.append(item)
        elif len(vae_val) < 1024:
            scaf = MurckoScaffold.MurckoScaffoldSmiles(mol=Chem.MolFromSmiles(item[0]))
            if scaf == "" or scaf not in pilot_scaffolds:
                vae_val.append(item)
            else:
                vae_train.append(item)
        else:
            vae_train.append(item)

    # Build SELFIES vocab from vae_train
    vocab_counts = {}
    for _, sf_str, _, _ in vae_train:
        for tok in sf.split_selfies(sf_str):
            vocab_counts[tok] = vocab_counts.get(tok, 0) + 1
    vocab = ["<PAD>", "<BOS>", "<EOS>"] + sorted(k for k, c in vocab_counts.items() if c >= 15)
    vocab_set = set(vocab)

    def in_vocab(sf_str):
        return all(tok in vocab_set for tok in sf.split_selfies(sf_str))

    vae_train = [x for x in vae_train if in_vocab(x[1])]
    vae_val = [x for x in vae_val if in_vocab(x[1])]
    pilot_mols = [x for x in pilot_mols if in_vocab(x[1])]
    if len(pilot_mols) < 2048:
        need = 2048 - len(pilot_mols)
        pilot_mols.extend(vae_train[-need:])
        vae_train = vae_train[:-need]

    print(
        f"Final zero-leakage splits: vae_train={len(vae_train)}, vae_val={len(vae_val)}, "
        f"pilot1={len(pilot_mols)} (1536 anchor + 512 test), vocab={len(vocab)} in {time.time()-t0:.1f}s",
        flush=True,
    )

    (ROOT / "data" / "reference_ligands.json").write_text(json.dumps(refs, indent=2) + "\n")
    (ROOT / "data" / "vae_corpus.json").write_text(
        json.dumps({"vocab": vocab, "max_len": 74, "train": vae_train, "val": vae_val, "excluded_leak": excluded_leak})
    )
    pilot_records = [
        {
            "idx": i,
            "split": "anchor" if i < 1536 else "test",
            "smiles": smi,
            "selfies": sf_str,
            "heavy_atoms": n_heavy,
            "qed": qed_v,
        }
        for i, (smi, sf_str, n_heavy, qed_v) in enumerate(pilot_mols)
    ]
    (ROOT / "data" / "pilot1_molecules.json").write_text(json.dumps(pilot_records, indent=2) + "\n")
    print("Saved all corpus files cleanly.", flush=True)


if __name__ == "__main__":
    main()

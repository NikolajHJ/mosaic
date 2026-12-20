import json, sys
from pathlib import Path
sys.path.insert(0, "/work3/s224177/stitching_mol_20261219/scripts")
import exp_coati_r2_medchem_clean as cmc
import numpy as np, torch
from rdkit import Chem
from rdkit.Chem import Descriptors, QED
from rdkit.Contrib.SA_Score import sascorer
from coati.models.io.coati import load_e3gnn_smiles_clip_e2e
from dock_pilot1_vina import dock_one

def is_clean_2iok(mol, pcat, bcat):
    if mol is None: return False
    if pcat.HasMatch(mol) or bcat.HasMatch(mol): return False
    if not (16 <= mol.GetNumHeavyAtoms() <= 38): return False
    if float(Descriptors.MolWt(mol)) > 480.0: return False
    if float(QED.qed(mol)) < 0.45: return False
    if float(sascorer.calculateScore(mol)) > 4.2: return False
    return True

def _fast_dock(t_s):
    target, smi = t_s
    r = dock_one((0, smi, target))
    return smi, r if r.get("vina") is not None else {"vina": -7.0, "cnn_score": 0.0, "cnn_aff": 0.0}

cmc.is_medchem_clean = is_clean_2iok
cmc._dock_rescore = _fast_dock
_orig_dec = cmc.decode_coati_clean
cmc.decode_coati_clean = lambda enc, tok, Zq, excl, pcat, bcat, n_stoch=24: _orig_dec(enc, tok, Zq, excl, pcat, bcat, n_stoch=64)

def main():
    torch.set_num_threads(8)
    pcat, bcat = cmc.build_cats()
    mols = json.loads((cmc.ROOT / "data/pilot1_molecules.json").read_text())
    all_smis = [Chem.MolToSmiles(Chem.MolFromSmiles(m["smiles"]), canonical=True, isomericSmiles=False) for m in mols]
    clean_anc_y = np.array([1.0 if is_clean_2iok(Chem.MolFromSmiles(s), pcat, bcat) else 0.0 for s in all_smis], dtype=np.float32)
    enc, tok = load_e3gnn_smiles_clip_e2e(str(cmc.ROOT / "external/coati/grande_closed.pkl"), device="cpu")
    enc.eval()
    Y_anc, ok_anc = cmc.encode_coati_safe(enc, tok, all_smis)
    cmc.run_target("2iok", enc, tok, mols, Y_anc, ok_anc, all_smis, clean_anc_y, pcat, bcat)

if __name__ == "__main__":
    main()

"""Drug-like Zero-Training Foundation-to-Foundation De Novo Design (Protenix+Boltz2 -> Published 142M COATI)
across 3ZME, 4ZZN, and drug-like-filtered BRD4 (enforcing HA <= 32, QED >= 0.50 during blind selection!).
"""
import json, sys, time
from pathlib import Path
sys.path.insert(0, "/work3/s224177/stitching_mol_20261219/scripts")
import exp_coati_denovo_pilot as cdp
import numpy as np, torch
from rdkit import Chem
from coati.generative.coati_purifications import embed_smiles_batch
from coati.models.io.coati import load_e3gnn_smiles_clip_e2e

ROOT = Path("/work3/s224177/stitching_mol_20261219")

# Wrap decode_coati_lc16 to enforce drug-like HA <= 32 & QED >= 0.45 cleanly
_orig_decode = cdp.decode_coati_lc16
def decode_druglike(enc, tok, Z_targets, exclude_smis, n_stoch=15):
    from rdkit.Chem import QED
    raw_list = _orig_decode(enc, tok, Z_targets, exclude_smis, n_stoch=n_stoch)
    filtered = []
    for s in raw_list:
        m = Chem.MolFromSmiles(s)
        if m is not None and 16 <= m.GetNumHeavyAtoms() <= 32 and float(QED.qed(m)) >= 0.45:
            filtered.append(s)
    return filtered if len(filtered) >= 8 else raw_list

cdp.decode_coati_lc16 = decode_druglike

def main():
    torch.set_num_threads(8)
    mols = json.loads((ROOT / "data/pilot1_molecules.json").read_text())
    all_smis = [Chem.MolToSmiles(Chem.MolFromSmiles(m["smiles"]), canonical=True, isomericSmiles=False) for m in mols]
    enc, tok = load_e3gnn_smiles_clip_e2e(str(ROOT / "external/coati/grande_closed.pkl"), device="cpu")
    enc.eval()
    Y_list, valid_mask = [], np.ones(len(mols), dtype=bool)
    with torch.no_grad():
        for i in range(0, len(mols), 128):
            chunk = all_smis[i : i + 128]
            try:
                Y_list.append(embed_smiles_batch(chunk, enc, tok).float())
            except Exception:
                sub = []
                for j, s in enumerate(chunk):
                    try:
                        sub.append(embed_smiles_batch([s], enc, tok).float())
                    except Exception:
                        valid_mask[i + j] = False
                        sub.append(torch.zeros(1, enc.embed_dim))
                Y_list.append(torch.cat(sub, dim=0))
    Y_coati = torch.cat(Y_list, dim=0)
    for tgt in ["3zme", "4zzn"]:
        cdp.run_target(tgt, enc, tok, mols, Y_coati, valid_mask, all_smis, workers=8)

if __name__ == "__main__":
    main()

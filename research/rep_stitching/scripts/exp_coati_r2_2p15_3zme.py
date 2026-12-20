import json, sys
from pathlib import Path
sys.path.insert(0, "/work3/s224177/stitching_mol_20261219/scripts")
import exp_coati_r2_zpullback_4zzn_brd4 as r2
import torch
from rdkit import Chem
from coati.models.io.coati import load_e3gnn_smiles_clip_e2e

ROOT = Path("/work3/s224177/stitching_mol_20261219")
_orig_collect = r2.collect_scored_bank
def collect_ext(target):
    RES = ROOT / "results"
    bank = {x["smiles"]: x for x in _orig_collect(target)}
    extras = []
    if target == "2p15":
        extras = ["boltz2_p5_2p15_v3.json", "boltz2_p5_2p15_v4.json", "boltz2_nwfix_2p15.json", "boltz2_flow_coati_2p15.json"]
    elif target == "3zme":
        extras = ["boltz2_p4_3zme_r1_v4.json", "boltz2_nwfix_3zme.json", "boltz2_flow_coati_3zme.json"]
    for fn in extras:
        p = RES / fn
        if not p.exists(): continue
        data = json.loads(p.read_text())
        if isinstance(data, dict): data = data.get("rows", data.get("results", []))
        for r in data:
            if r.get("arm") == "crystal_ref" or not (r.get("boltz_ok") or r.get("ok")): continue
            if r.get("aff_val") is None or r.get("ipsae") is None: continue
            m = Chem.MolFromSmiles(r["smiles"])
            if m is None: continue
            can = Chem.MolToSmiles(m, canonical=True, isomericSmiles=False)
            if can not in bank:
                bank[can] = {"smiles": can, "ipsae": float(r["ipsae"]), "aff_val": float(r["aff_val"]), "aff_prob": float(r.get("aff_prob", 0.0))}
    return list(bank.values())

r2.collect_scored_bank = collect_ext

def main():
    torch.set_num_threads(8)
    mols = json.loads((ROOT / "data/pilot1_molecules.json").read_text())
    all_smis = [Chem.MolToSmiles(Chem.MolFromSmiles(m["smiles"]), canonical=True, isomericSmiles=False) for m in mols]
    enc, tok = load_e3gnn_smiles_clip_e2e(str(ROOT / "external/coati/grande_closed.pkl"), device="cpu")
    enc.eval()
    Y_anc, ok_anc = r2.encode_coati_safe(enc, tok, all_smis)
    for tgt in ["2p15", "3zme"]:
        r2.run_r2(tgt, enc, tok, mols, Y_anc, ok_anc, all_smis)

if __name__ == "__main__":
    main()

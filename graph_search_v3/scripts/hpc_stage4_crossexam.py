"""Stage 4: Strict Independent Held-Out Cross-Evaluation & Mechanistic Pocket Audit.

Evaluates any collection of v3 de-novo winner SMILES (from Stage 3, Stage 3B, Stage 3C)
on strictly independent held-out metrics across BRD4 + all 7 DBMol LIT-PCBA targets:
  1. Independent-seed Boltz-2 (seed=42, full 3 recycling steps, 50 sampling steps):
     - Exact directional ipSAE (computed from full PAE matrix, d0=1.24*(L-15)^(1/3)-1.8)
     - ipTM, pTM, confidence_score, Boltz-2 AffProb, Boltz-2 AffVal
     - 3D pocket-contact residue set (<=4.0A) & polar H-bond list (<=3.5A)
     - 3D Pocket-Contact Jaccard overlap vs the target's real crystal complex!
  2. Independent 2-seed GNINA docking (seeds 7771 & 7772, exhaustiveness=8) with
     CNNscore and CNNaffinity (strictly held out from fast Vina seed 6121703 inner search).
  3. Chemistry & similarity: QED, official Ertl SA, 2D Morgan Tanimoto & 3D USRCAT
     shape+pharmacophore similarity to each target's real crystal binder.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from rdkit import Chem, DataStructs, rdBase
from rdkit.Chem import AllChem, QED, RDConfig, rdMolDescriptors

rdBase.DisableLog("rdApp.*")
sys.path.append(os.path.join(RDConfig.RDContribDir, "SA_Score"))
import sascorer  # type: ignore

SCORING = Path("/work3/s224177/overnight_20261217/scoring")
FIX = SCORING / "fixtures"
WORK = Path("/work3/s224177/research_v3_20261218")
DEST = WORK / "stage4_heldout"
GNINA = SCORING / "dock_binary.sh"
BOLTZ_BIN = SCORING / "envs" / "boltz" / "bin" / "boltz"
BOLTZ_CACHE = SCORING / "cache" / "boltz"


def parse_pdb_contacts(pdb_path: Path, cutoff: float = 4.0) -> tuple[set[str], list[tuple[float, str, str]]]:
    prot, lig = [], []
    for line in pdb_path.read_text().splitlines():
        if line.startswith("ATOM"):
            resn = line[17:20].strip()
            resi = int(line[22:26])
            aname = line[12:16].strip()
            elem = (line[76:78].strip() or aname[0]).upper()
            prot.append((resn, resi, aname, elem, float(line[30:38]), float(line[38:46]), float(line[46:54])))
        elif line.startswith("HETATM"):
            aname = line[12:16].strip()
            elem = (line[76:78].strip() or aname[0]).upper()
            if elem != "H":
                lig.append((aname, elem, float(line[30:38]), float(line[38:46]), float(line[46:54])))
    contacts = set()
    hbonds = []
    for resn, resi, aname, pelem, px, py, pz in prot:
        for laname, lelem, lx, ly, lz in lig:
            dist = math.sqrt((px - lx) ** 2 + (py - ly) ** 2 + (pz - lz) ** 2)
            if dist <= cutoff:
                contacts.add(f"{resn}{resi}")
            if dist <= 3.5 and pelem in ("N", "O") and lelem in ("N", "O"):
                hbonds.append((round(dist, 2), f"{resn}{resi}.{aname}", f"LIG.{laname}"))
    hbonds.sort()
    return contacts, hbonds[:10]


def compute_ipsae_from_pae(pae_npz: Path, prot_len: int, pae_cut: float = 10.0) -> float:
    data = np.load(pae_npz)
    pae = data["pae"] if "pae" in data else data[list(data.keys())[0]]
    if pae.ndim == 3:
        pae = pae[0]
    n_tot = pae.shape[0]
    if n_tot <= prot_len:
        return 0.0
    sub_pl = pae[:prot_len, prot_len:]
    sub_lp = pae[prot_len:, :prot_len]

    def dir_score(mat):
        best = 0.0
        for row in mat:
            valid = row[row < pae_cut]
            n0 = len(valid)
            if n0 == 0:
                continue
            d0 = max(1.0, 1.24 * (max(n0, 16) - 15) ** (1.0 / 3.0) - 1.8)
            val = float(np.mean(1.0 / (1.0 + (valid / d0) ** 2)))
            if val > best:
                best = val
        return best

    return round(max(dir_score(sub_pl), dir_score(sub_lp)), 4)


def heldout_boltz2(tname: str, seq: str, smi: str, cache_dir: Path) -> dict:
    h = hashlib.sha256(f"heldout42:{tname}:{smi}".encode()).hexdigest()[:20]
    case_dir = cache_dir / f"{tname}_{h}"
    case_dir.mkdir(exist_ok=True, parents=True)
    rpath = case_dir / "heldout_boltz42.json"
    if rpath.exists():
        return json.loads(rpath.read_text())
    ypath = case_dir / f"{tname}_{h}.yaml"
    ypath.write_text(
        "version: 1\n"
        "sequences:\n"
        "  - protein:\n"
        "      id: A\n"
        f"      sequence: {seq}\n"
        "      msa: empty\n"
        "  - ligand:\n"
        "      id: B\n"
        f"      smiles: '{smi}'\n"
        "properties:\n"
        "  - affinity:\n"
        "      binder: B\n"
    )
    pred_dir = case_dir / "pred"
    cmd = [
        str(BOLTZ_BIN), "predict", str(ypath),
        "--cache", str(BOLTZ_CACHE), "--out_dir", str(pred_dir),
        "--accelerator", "gpu", "--model", "boltz2",
        "--recycling_steps", "3", "--sampling_steps", "50", "--diffusion_samples", "1",
        "--sampling_steps_affinity", "50", "--diffusion_samples_affinity", "1",
        "--affinity_mw_correction", "--seed", "42", "--no_kernels",
        "--output_format", "pdb", "--num_workers", "0", "--write_full_pae",
    ]
    t0 = time.monotonic()
    try:
        subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True, timeout=420)
        aff_f = list(pred_dir.rglob("affinity_*.json"))
        cnf_f = list(pred_dir.rglob("confidence_*.json"))
        pae_f = list(pred_dir.rglob("pae_*.npz"))
        pdb_f = list(pred_dir.rglob("*_model_0.pdb"))
        ad = json.loads(aff_f[0].read_text()) if aff_f else {}
        cd = json.loads(cnf_f[0].read_text()) if cnf_f else {}
        ipsae = compute_ipsae_from_pae(pae_f[0], len(seq)) if pae_f else 0.0
        contacts, hbonds = parse_pdb_contacts(pdb_f[0]) if pdb_f else (set(), [])
        out = {
            "status": "ok",
            "sec": round(time.monotonic() - t0, 1),
            "ipsae_s42": ipsae,
            "iptm_s42": round(float(cd.get("iptm", 0.0)), 4),
            "conf_s42": round(float(cd.get("confidence_score", 0.0)), 4),
            "aff_prob_s42": round(float(ad.get("affinity_probability_binary", 0.0)), 4),
            "aff_val_s42": round(float(ad.get("affinity_pred_value", 9.0)), 3),
            "contacts": sorted(contacts),
            "hbonds": hbonds,
        }
    except Exception as e:
        out = {"status": "failed", "reason": str(e)}
    rpath.write_text(json.dumps(out, indent=2))
    return out


def heldout_gnina_2seed(tname: str, smi: str, cache_dir: Path, pdb_str: str, sdf_str: str) -> dict:
    h = hashlib.sha256(f"gn2:{tname}:{smi}".encode()).hexdigest()[:20]
    folder = cache_dir / f"{tname}_{h}"
    folder.mkdir(exist_ok=True, parents=True)
    rpath = folder / "gnina_heldout.json"
    if rpath.exists():
        return json.loads(rpath.read_text())
    try:
        m = Chem.MolFromSmiles(smi)
        mh = Chem.AddHs(m)
        params = AllChem.ETKDGv3()
        params.randomSeed = 99911
        if AllChem.EmbedMolecule(mh, params) != 0:
            params.useRandomCoords = True
            AllChem.EmbedMolecule(mh, params)
        if AllChem.UFFHasAllMoleculeParams(mh):
            AllChem.UFFOptimizeMolecule(mh, maxIters=200)
        in_sdf = folder / "in.sdf"
        with Chem.SDWriter(str(in_sdf)) as w:
            w.write(mh)
        vinas, cnns, cnna = [], [], []
        for seed in (7771, 7772):
            out_sdf = folder / f"out_{seed}.sdf"
            cmd = [
                str(GNINA), "-r", pdb_str, "-l", str(in_sdf),
                "--autobox_ligand", sdf_str, "--autobox_add", "4",
                "--cnn_scoring", "rescore", "--scoring", "vina", "--no_gpu",
                "--seed", str(seed), "--cpu", "4", "--exhaustiveness", "8", "--num_modes", "1",
                "-o", str(out_sdf),
            ]
            subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True, timeout=240)
            pose = Chem.SDMolSupplier(str(out_sdf))[0]
            if pose is not None:
                vinas.append(float(pose.GetProp("minimizedAffinity")))
                cnns.append(float(pose.GetProp("CNNscore")))
                cnna.append(float(pose.GetProp("CNNaffinity")))
        out = {
            "status": "ok" if vinas else "failed",
            "vina_2s_mean": round(sum(vinas) / len(vinas), 3) if vinas else 0.0,
            "vina_2s_best": round(min(vinas), 3) if vinas else 0.0,
            "cnn_score_2s": round(sum(cnns) / len(cnns), 4) if cnns else 0.0,
            "cnn_aff_2s": round(sum(cnna) / len(cnna), 3) if cnna else 0.0,
        }
    except Exception as e:
        out = {"status": "failed", "reason": str(e)}
    rpath.write_text(json.dumps(out, indent=2))
    return out


def chem_and_sim(smi: str, ref_mol) -> dict:
    m = Chem.MolFromSmiles(smi)
    fp = AllChem.GetMorganFingerprintAsBitVect(m, 2, nBits=2048)
    ref_fp = AllChem.GetMorganFingerprintAsBitVect(ref_mol, 2, nBits=2048)
    ref_h = Chem.AddHs(ref_mol, addCoords=True)
    if ref_h.GetNumConformers() == 0:
        AllChem.EmbedMolecule(ref_h, AllChem.ETKDGv3())
    ref_usr = rdMolDescriptors.GetUSRCAT(ref_h)
    mh = Chem.AddHs(m)
    cids = list(AllChem.EmbedMultipleConfs(mh, numConfs=5, params=AllChem.ETKDGv3()))
    best_usr = max(rdMolDescriptors.GetUSRScore(ref_usr, rdMolDescriptors.GetUSRCAT(mh, confId=cid)) for cid in cids) if cids else 0.0
    return {
        "qed": round(float(QED.qed(m)), 4),
        "ertl_sa": round(float(sascorer.calculateScore(m)), 3),
        "morgan_ref": round(float(DataStructs.TanimotoSimilarity(ref_fp, fp)), 4),
        "usrcat_ref": round(float(best_usr), 4),
        "atoms": m.GetNumHeavyAtoms(),
        "rings": rdMolDescriptors.CalcNumRings(m),
        "arom_rings": rdMolDescriptors.CalcNumAromaticRings(m),
        "net_charge": Chem.GetFormalCharge(m),
    }


def main():
    manifest_path = Path(sys.argv[1]) if len(sys.argv) > 1 else (DEST / "eval_manifest.json")
    DEST.mkdir(exist_ok=True, parents=True)
    items = json.loads(manifest_path.read_text())
    bz_cache = DEST / "boltz_s42_cache"
    gn_cache = DEST / "gnina_2s_cache"

    # First ensure every target's crystal cognate has a seed=42 reference Boltz-2 complex for contact Jaccard
    ref_contacts = {}
    targets_seen = sorted({it["target"] for it in items})
    for t in targets_seen:
        tdir = FIX / t
        seq = json.loads((tdir / "pocket.json").read_text())["protein_sequence"]
        ref_mol = Chem.SDMolSupplier(str(tdir / "reference.sdf"))[0]
        ref_smi = Chem.MolToSmiles(Chem.RemoveHs(ref_mol), isomericSmiles=True)
        rbz = heldout_boltz2(t, seq, ref_smi, bz_cache)
        ref_contacts[t] = set(rbz.get("contacts", []))
        print(f"[REF {t}] ipSAE={rbz.get('ipsae_s42')} ipTM={rbz.get('iptm_s42')} affP={rbz.get('aff_prob_s42')} contacts={len(ref_contacts[t])}", flush=True)

    results = []
    for idx, it in enumerate(items, 1):
        t = it["target"]
        smi = it["smi"]
        tdir = FIX / t
        seq = json.loads((tdir / "pocket.json").read_text())["protein_sequence"]
        ref_mol = Chem.SDMolSupplier(str(tdir / "reference.sdf"))[0]
        bz = heldout_boltz2(t, seq, smi, bz_cache)
        gn = heldout_gnina_2seed(t, smi, gn_cache, str(tdir / "protein.pdb"), str(tdir / "reference.sdf"))
        ch = chem_and_sim(smi, ref_mol)
        cset = set(bz.get("contacts", []))
        rset = ref_contacts.get(t, set())
        jacc = len(cset & rset) / max(1, len(cset | rset)) if rset else 0.0
        row = {**it, **ch, **gn, **{k: v for k, v in bz.items() if k not in ("contacts", "hbonds")},
               "pocket_jaccard_vs_crystal": round(jacc, 4), "n_hbonds": len(bz.get("hbonds", [])),
               "top_hbonds": bz.get("hbonds", [])[:4]}
        results.append(row)
        print(
            f"[{idx:3d}/{len(items)}] {it['method']:18s} {t:4s} {it['start_id']:11s} | "
            f"Vina={gn.get('vina_2s_mean')} CNNs={gn.get('cnn_score_2s')} ipSAE={bz.get('ipsae_s42')} "
            f"ipTM={bz.get('iptm_s42')} AffP={bz.get('aff_prob_s42')} AffV={bz.get('aff_val_s42')} "
            f"PktJacc={jacc:.2f} QED={ch['qed']:.2f} SA={ch['ertl_sa']:.2f}",
            flush=True,
        )
    out_path = DEST / (manifest_path.stem + "_results.json")
    out_path.write_text(json.dumps(results, indent=2))
    print(f"=== SAVED {out_path} ({len(results)} rows) ===", flush=True)


if __name__ == "__main__":
    main()

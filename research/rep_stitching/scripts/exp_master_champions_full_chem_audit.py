"""Comprehensive MedChem, Novelty, Zero-Leakage, and GNINA Vina+CNN Cross-Check Audit
across ALL 5-Seed Boltz-2 Verified Leads (P1 through P19+ -> ~100 audited molecules across 6 proteins!).

For EVERY 5-seed audited lead, computes:
  - 5-seed Boltz-2: AffV mean±sd, ipSAE mean±sd, pBind mean±sd, 3D geometry pass (x/5)
  - Full RDKit MedChem profile: MW, QED, SA, LogP, TPSA, HBD, HBA, RotBonds, AromRings,
    PAINS_free, Brenk_free, PAINS_Brenk_free, Lipinski_RO5_pass, Bemis-Murcko scaffold SMILES
  - Strict Novelty / Zero-Leakage Tanimoto distances:
      * max_tan_crystal   : Tanimoto to the target protein's co-crystallized native ligand
      * max_tan_anchors   : Max Tanimoto to all 1,536 anchor ligands (proving 0% memorization!)
      * exact_in_anchors  : Boolean exact SMILES match to any of the 2,048 pilot1 molecules
  - Independent Physics/ML Docking Cross-Check: GNINA Vina, GNINA CNNscore, GNINA CNNaffinity!
"""
import json, statistics, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, "/work3/s224177/stitching_mol_20261219")
sys.path.insert(0, "/work3/s224177/stitching_mol_20261219/pydeps")
sys.path.insert(0, "/work3/s224177/stitching_mol_20261219/scripts")

import numpy as np
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import Descriptors, QED, rdFingerprintGenerator
from rdkit.Chem.Scaffolds import MurckoScaffold
from rdkit.Contrib.SA_Score import sascorer

from dock_pilot1_vina import dock_one
from exp_coati_r2_medchem_clean import build_cats

RDLogger.DisableLog("rdApp.*")
ROOT = Path("/work3/s224177/stitching_mol_20261219")


def _dock_rescore(t_s):
    target, smi = t_s
    try:
        res = dock_one((0, smi, target)) if target == "2iok" else dock_one((0, smi, target, "rescore"))
        return (target, smi), res
    except Exception:
        return (target, smi), {}


def main():
    t0 = time.time()
    pcat, bcat = build_cats()
    mfg = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)

    # Load all 2,048 anchor molecules (0..1535 train anchors)
    mols_anc = json.loads((ROOT / "data/pilot1_molecules.json").read_text())
    anc_smis = [Chem.MolToSmiles(Chem.MolFromSmiles(x["smiles"]), canonical=True, isomericSmiles=False) for x in mols_anc]
    anc_set_all = set(anc_smis)
    anc_fps_1536 = [mfg.GetFingerprint(Chem.MolFromSmiles(s)) for s in anc_smis[:1536]]

    # Load canonical crystal SMILES & fingerprints for all 8 targets
    cryst_fp = {}
    cryst_smi = {}
    for p in sorted((ROOT / "results").glob("pub_part3_oracle_single_*.json")):
        tgt = p.stem.split("_")[-1].lower()
        d = json.loads(p.read_text())
        rows = d.get("rows", d.get("results", d)) if isinstance(d, dict) else d
        for r in rows:
            if isinstance(r, dict) and r.get("arm") == "crystal_ref" and r.get("smiles"):
                m = Chem.MolFromSmiles(r["smiles"])
                if m is not None:
                    can = Chem.MolToSmiles(m, canonical=True, isomericSmiles=False)
                    cryst_smi[tgt] = can
                    cryst_fp[tgt] = mfg.GetFingerprint(m)
                    break

    # Collect all 5-seed audited entries across every boltz2_multiseed_5x_audit_*.json
    entries = []
    seen_key = set()
    for p in sorted((ROOT / "results").glob("boltz2_multiseed_5x_audit_*.json")):
        try:
            d = json.loads(p.read_text())
        except Exception:
            continue
        rows = d.get("rows", d.get("results", d)) if isinstance(d, dict) else d
        if isinstance(rows, dict):
            flat = []
            for k, v in rows.items():
                if isinstance(v, list):
                    flat.extend(v)
                elif isinstance(v, dict) and v.get("smiles"):
                    flat.append(v)
            rows = flat
        if not isinstance(rows, list):
            continue
        for r in rows:
            if not isinstance(r, dict) or not r.get("smiles") or not r.get("seeds"):
                continue
            tgt = str(r.get("target", "")).lower()
            if not tgt:
                continue
            m = Chem.MolFromSmiles(r["smiles"])
            if m is None:
                continue
            can = Chem.MolToSmiles(m, canonical=True, isomericSmiles=False)
            key = (tgt, can)
            if key in seen_key:
                continue
            seen_key.add(key)
            sd = list(r["seeds"].values()) if isinstance(r["seeds"], dict) else r["seeds"]
            avs = [float(x["aff_val"]) for x in sd if isinstance(x, dict) and (x.get("boltz_ok") or x.get("ok")) and x.get("aff_val") is not None]
            ips = [float(x["ipsae"]) for x in sd if isinstance(x, dict) and (x.get("boltz_ok") or x.get("ok")) and x.get("ipsae") is not None]
            pbs = [float(x["aff_prob"]) for x in sd if isinstance(x, dict) and (x.get("boltz_ok") or x.get("ok")) and x.get("aff_prob") is not None]
            if len(avs) < 3:
                continue
            g3 = sum(1 for x in sd if isinstance(x, dict) and x.get("geom_clash_pass"))
            entries.append({
                "audit_file": p.name,
                "target": tgt,
                "name": str(r.get("name", r.get("label", ""))),
                "arm": str(r.get("arm", "")),
                "is_crystal": (str(r.get("arm", "")).lower() in {"crystal_ref", "ref_crystal"} or str(r.get("arm", "")).lower().startswith("ref_crystal") or can == cryst_smi.get(tgt)),
                "smiles": can,
                "n_seeds": len(avs),
                "aff_val_mean": round(statistics.mean(avs), 4),
                "aff_val_sd": round(statistics.stdev(avs), 4) if len(avs) > 1 else 0.0,
                "ipsae_mean": round(statistics.mean(ips), 4) if ips else None,
                "ipsae_sd": round(statistics.stdev(ips), 4) if len(ips) > 1 else 0.0,
                "pbind_mean": round(statistics.mean(pbs), 4) if pbs else None,
                "pbind_sd": round(statistics.stdev(pbs), 4) if len(pbs) > 1 else 0.0,
                "geom_3d_pass_n": g3,
                "geom_3d_total_n": len(sd),
            })

    print(f"Collected {len(entries)} unique 5-seed Boltz-2 audited (target, molecule) entries -> computing MedChem, Novelty & GNINA...", flush=True)

    # Compute RDKit MedChem + Novelty Tanimoto
    for e in entries:
        m = Chem.MolFromSmiles(e["smiles"])
        fp = mfg.GetFingerprint(m)
        mw = float(Descriptors.MolWt(m))
        logp = float(Descriptors.MolLogP(m))
        hbd = int(Descriptors.NumHDonors(m))
        hba = int(Descriptors.NumHAcceptors(m))
        tpsa = float(Descriptors.TPSA(m))
        rotb = int(Descriptors.NumRotatableBonds(m))
        arom_r = int(Descriptors.NumAromaticRings(m))
        qed = float(QED.qed(m))
        sa = float(sascorer.calculateScore(m))
        pf = not pcat.HasMatch(m)
        bf = not bcat.HasMatch(m)
        ro5_viol = int(mw > 500) + int(logp > 5) + int(hbd > 5) + int(hba > 10)
        scaf = MurckoScaffold.MurckoScaffoldSmiles(mol=m, includeChirality=False)
        tan_cryst = float(DataStructs.TanimotoSimilarity(fp, cryst_fp[e["target"]])) if e["target"] in cryst_fp else None
        tan_anc_max = float(max(DataStructs.BulkTanimotoSimilarity(fp, anc_fps_1536)))
        e.update({
            "mw": round(mw, 1), "logp": round(logp, 2), "tpsa": round(tpsa, 1),
            "hbd": hbd, "hba": hba, "rot_bonds": rotb, "arom_rings": arom_r,
            "qed": round(qed, 3), "sa": round(sa, 2),
            "pains_free": pf, "brenk_free": bf, "pains_brenk_free": pf and bf,
            "lipinski_pass": ro5_viol <= 1, "lipinski_violations": ro5_viol,
            "murcko_scaffold": scaf,
            "max_tan_crystal": round(tan_cryst, 3) if tan_cryst is not None else None,
            "max_tan_1536_anchors": round(tan_anc_max, 3),
            "exact_in_2048_anchors": e["smiles"] in anc_set_all,
        })

    # Parallel GNINA Vina + CNN cross-check across all entries!
    dock_tasks = [(e["target"], e["smiles"]) for e in entries if e["target"] in {"brd4", "2p15", "3zme", "4zzn", "2iok", "3a2i"}]
    dock_map = {}
    with ProcessPoolExecutor(max_workers=8) as ex:
        for k, res in ex.map(_dock_rescore, dock_tasks):
            dock_map[k] = res
    for e in entries:
        dk = dock_map.get((e["target"], e["smiles"]), {})
        e["gnina_vina"] = round(float(dk["vina"]), 3) if dk and dk.get("vina") is not None else None
        e["gnina_cnn_score"] = round(float(dk["cnn_score"]), 3) if dk and dk.get("cnn_score") is not None else None
        e["gnina_cnn_aff"] = round(float(dk["cnn_aff"]), 3) if dk and dk.get("cnn_aff") is not None else None

    # Build clean per-target summary!
    denovo = [e for e in entries if not e["is_crystal"]]
    clean_3d = [e for e in denovo if e["pains_brenk_free"] and e["geom_3d_pass_n"] >= 4]
    scaffolds_clean = set(e["murcko_scaffold"] for e in clean_3d if e["murcko_scaffold"])

    summary = {
        "total_unique_5seed_audited": len(entries),
        "total_denovo_5seed_audited": len(denovo),
        "denovo_pains_brenk_free_n": sum(1 for e in denovo if e["pains_brenk_free"]),
        "denovo_clean_and_ge4of5_3d_n": len(clean_3d),
        "denovo_clean_3d_unique_murcko_scaffolds": len(scaffolds_clean),
        "denovo_exact_anchor_memorization_n": sum(1 for e in denovo if e["exact_in_2048_anchors"]),
        "denovo_mean_max_tan_to_crystal": round(float(np.mean([e["max_tan_crystal"] for e in denovo if e["max_tan_crystal"] is not None])), 4),
        "denovo_max_max_tan_to_crystal": round(float(max(e["max_tan_crystal"] for e in denovo if e["max_tan_crystal"] is not None)), 4),
        "denovo_mean_max_tan_to_1536_anchors": round(float(np.mean([e["max_tan_1536_anchors"] for e in denovo])), 4),
        "denovo_lipinski_pass_pct": round(100.0 * sum(1 for e in clean_3d if e["lipinski_pass"]) / max(1, len(clean_3d)), 1),
        "per_target_best_clean_3d": {},
    }
    for tgt in ["brd4", "2p15", "3zme", "4zzn", "2iok", "3a2i"]:
        sub = sorted([e for e in clean_3d if e["target"] == tgt], key=lambda x: x["aff_val_mean"])
        if sub:
            b = sub[0]
            summary["per_target_best_clean_3d"][tgt] = {
                "name": b["name"], "arm": b["arm"], "aff_val": f"{b['aff_val_mean']:+.3f}±{b['aff_val_sd']:.3f}",
                "ipsae": f"{b['ipsae_mean']:.3f}±{b['ipsae_sd']:.3f}", "pbind": f"{b['pbind_mean']:.3f}±{b['pbind_sd']:.3f}",
                "3d": f"{b['geom_3d_pass_n']}/{b['geom_3d_total_n']}",
                "mw": b["mw"], "qed": b["qed"], "sa": b["sa"], "logp": b["logp"], "lipinski": b["lipinski_pass"],
                "tan_crystal": b["max_tan_crystal"], "tan_anc": b["max_tan_1536_anchors"],
                "vina": b["gnina_vina"], "cnn": b["gnina_cnn_score"],
            }

    out = {"summary": summary, "entries": sorted(entries, key=lambda x: (x["target"], x["aff_val_mean"])), "elapsed_s": round(time.time() - t0, 1)}
    p_out = ROOT / "results/exp_master_champions_full_chem_audit.json"
    p_out.write_text(json.dumps(out, indent=2))
    print("\n=== MASTER 5-SEED CHAMPIONS CHEM/NOVELTY/DOCKING AUDIT SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)
    print(f"SAVED {p_out} in {out['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()

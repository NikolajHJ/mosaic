import json, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, QED, FilterCatalog
RDLogger.DisableLog("rdApp.*")
sys.path.insert(0, "/work3/s224177/stitching_mol_20261219/scripts")
from dock_pilot1_vina import dock_one
from rdkit.Chem import RDConfig
sys.path.append(str(Path(RDConfig.RDContribDir) / "SA_Score"))
import sascorer

R = Path("/work3/s224177/stitching_mol_20261219/results")
FILES = [
    ("coati_r2_brd4", "brd4", "boltz2_coati_r2_brd4.json"),
    ("coati_r2_2p15", "2p15", "boltz2_coati_r2_2p15.json"),
    ("coati_r2_3zme", "3zme", "boltz2_coati_r2_3zme.json"),
    ("coati_r2_4zzn", "4zzn", "boltz2_coati_r2_4zzn.json"),
]
AUDIT_FILES = [
    "boltz2_multiseed_5x_audit_p4_coatir2.json",
    "boltz2_multiseed_5x_audit_p5_2iok_3a2i_nf4.json", "boltz2_multiseed_5x_audit_p6_coati_r2_2p15_3zme.json",
]

def build_catalogs():
    p = FilterCatalog.FilterCatalogParams(); p.AddCatalog(FilterCatalog.FilterCatalogParams.FilterCatalogs.PAINS)
    b = FilterCatalog.FilterCatalogParams(); b.AddCatalog(FilterCatalog.FilterCatalogParams.FilterCatalogs.BRENK)
    return FilterCatalog.FilterCatalog(p), FilterCatalog.FilterCatalog(b)

def medchem_props(smi, pcat, bcat):
    mol = Chem.MolFromSmiles(smi)
    if mol is None: return None
    p_hits = [m.GetDescription() for m in pcat.GetMatches(mol)]
    b_hits = [m.GetDescription() for m in bcat.GetMatches(mol)]
    return {
        "pains_free": len(p_hits) == 0, "brenk_free": len(b_hits) == 0,
        "pains_brenk_free": (len(p_hits) == 0 and len(b_hits) == 0),
        "pains_alerts": p_hits, "brenk_alerts": b_hits,
        "qed": round(float(QED.qed(mol)), 3),
        "sa": round(float(sascorer.calculateScore(mol)), 2),
        "mw": round(float(Descriptors.MolWt(mol)), 1),
        "logp": round(float(Descriptors.MolLogP(mol)), 2),
        "ha": int(mol.GetNumHeavyAtoms()),
    }

def dock_worker(item):
    idx, tgt, smi = item
    res = dock_one((idx, smi, tgt, "rescore"))
    return (tgt, smi), res

def main():
    t0 = time.time()
    pcat, bcat = build_catalogs()
    loaded = {}
    pairs = set()
    for tag, tgt, fn in FILES:
        rows = json.loads((R / fn).read_text())
        loaded[tag] = (tgt, rows)
        for r in rows:
            if r.get("smiles"): pairs.add((tgt, r["smiles"]))
    audits = []
    for fn in AUDIT_FILES:
        for row in json.loads((R / fn).read_text()):
            audits.append(row)
            pairs.add((row["target"].lower(), row["smiles"]))
    pairs_l = sorted(pairs)
    print(f"Delta MedChem+CNN audit: {len(pairs_l)} unique (target, SMILES) pairs...", flush=True)
    dock_map = {}
    with ProcessPoolExecutor(max_workers=8) as ex:
        for k, v in ex.map(dock_worker, [(i, t, s) for i, (t, s) in enumerate(pairs_l)]):
            dock_map[k] = v
    out = {"by_file": {}, "audits": []}
    for tag, (tgt, rows) in loaded.items():
        by_arm = {}
        enriched = []
        for r in rows:
            smi = r["smiles"]
            mc = medchem_props(smi, pcat, bcat) or {}
            dk = dock_map.get((tgt, smi)) or {}
            e = {**r, **mc, "gnina_vina": dk.get("vina"), "gnina_cnn_score": dk.get("cnn_score"), "gnina_cnn_aff": dk.get("cnn_aff")}
            enriched.append(e)
            by_arm.setdefault(r["arm"], []).append(e)
        arm_sum = {}
        for arm, sub in by_arm.items():
            cs = [x["gnina_cnn_score"] for x in sub if x.get("gnina_cnn_score") is not None]
            ca = [x["gnina_cnn_aff"] for x in sub if x.get("gnina_cnn_aff") is not None]
            vn = [x["gnina_vina"] for x in sub if x.get("gnina_vina") is not None]
            arm_sum[arm] = {
                "n": len(sub),
                "pains_free_pct": round(100.0 * sum(1 for x in sub if x.get("pains_free")) / len(sub), 1),
                "brenk_free_pct": round(100.0 * sum(1 for x in sub if x.get("brenk_free")) / len(sub), 1),
                "pains_brenk_free_pct": round(100.0 * sum(1 for x in sub if x.get("pains_brenk_free")) / len(sub), 1),
                "gnina_vina_avg": round(sum(vn)/len(vn), 2) if vn else None,
                "gnina_cnn_score_avg": round(sum(cs)/len(cs), 3) if cs else None,
                "gnina_cnn_score_best": round(max(cs), 3) if cs else None,
                "gnina_cnn_aff_avg": round(sum(ca)/len(ca), 3) if ca else None,
                "qed_avg": round(sum(x["qed"] for x in sub)/len(sub), 3),
                "sa_avg": round(sum(x["sa"] for x in sub)/len(sub), 2),
                "mw_avg": round(sum(x["mw"] for x in sub)/len(sub), 1),
            }
        out["by_file"][tag] = {"target": tgt, "n": len(enriched), "arm_summary": arm_sum, "rows": enriched}
    for row in audits:
        tgt = row["target"].lower(); smi = row["smiles"]
        mc = medchem_props(smi, pcat, bcat) or {}
        dk = dock_map.get((tgt, smi)) or {}
        out["audits"].append({"name": row["name"], "target": tgt, "arm": row.get("arm", row.get("method", "")), "smiles": smi, **mc, "gnina_vina": dk.get("vina"), "gnina_cnn_score": dk.get("cnn_score"), "gnina_cnn_aff": dk.get("cnn_aff")})
    out_p = R / "exp_medchem_cnn_delta_r2.json"
    out_p.write_text(json.dumps(out, indent=2) + "\n")
    print(f"Saved {out_p} in {time.time()-t0:.1f}s", flush=True)

if __name__ == "__main__":
    main()

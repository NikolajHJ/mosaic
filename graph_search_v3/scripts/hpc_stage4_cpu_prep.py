"""Stage 4 (Phase 1 – CPU-Only on -q hpc): GNINA 2-Seed Docking, RDKit Chemistry & Batched Boltz-2 YAML Prep.

Strictly separates ALL CPU work (2-seed GNINA --no_gpu, RDKit ETKDG/UFF/USRCAT, QED, Ertl SA,
PAINS/Brenk, Ro5, and Boltz-2 YAML generation) onto DTU HPC '-q hpc' CPU nodes so GPU nodes
never sit idle on CPU work.

Produces:
  <batch_dir>/yamls/<case_id>.yaml   (ALL uncached complexes batched into ONE directory for a
                                      single `boltz predict <yaml_dir>/` GPU invocation!)
  <batch_dir>/cpu_prep.json          (All CPU GNINA + RDKit metrics + case_id mapping)
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from rdkit import Chem, DataStructs, rdBase
from rdkit.Chem import AllChem, QED, RDConfig, rdMolDescriptors

rdBase.DisableLog("rdApp.*")
sys.path.append(os.path.join(RDConfig.RDContribDir, "SA_Score"))
import sascorer  # type: ignore

SCORING = Path("/work3/s224177/overnight_20261217/scoring")
FIX = SCORING / "fixtures"
WORK = Path("/work3/s224177/research_v3_20261218")
STAGE4 = WORK / "stage4_heldout"
BZ_CACHE = STAGE4 / "boltz_s42_cache"
GN_CACHE = STAGE4 / "gnina_2s_cache"
GNINA = SCORING / "dock_binary.sh"

sys.path.insert(0, str(WORK))
import hpc_stage8_geom_pains_audit as s8


def case_id_for(target: str, smi: str) -> str:
    h = hashlib.sha256(f"heldout42:{target}:{smi}".encode()).hexdigest()[:20]
    return f"{target}_{h}"


def write_boltz_yaml(path: Path, seq: str, smi: str) -> None:
    path.write_text(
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


def dock_2seed_cpu(args: tuple[str, str, str, str, str]) -> tuple[str, dict]:
    key, tname, smi, pdb_str, sdf_str = args
    h = hashlib.sha256(f"gn2:{tname}:{smi}".encode()).hexdigest()[:20]
    folder = GN_CACHE / f"{tname}_{h}"
    folder.mkdir(exist_ok=True, parents=True)
    rpath = folder / "gnina_heldout.json"
    if rpath.exists():
        return key, json.loads(rpath.read_text())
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
                "--seed", str(seed), "--cpu", "1", "--exhaustiveness", "8", "--num_modes", "1",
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
    return key, out


def chem_and_sim_cpu(smi: str, ref_sdf: str) -> dict:
    ref_mol = Chem.SDMolSupplier(ref_sdf)[0]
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
    pb = s8.pains_brenk_detail(smi)
    return {
        "qed": round(float(QED.qed(m)), 4),
        "ertl_sa": round(float(sascorer.calculateScore(m)), 3),
        "morgan_ref": round(float(DataStructs.TanimotoSimilarity(ref_fp, fp)), 4),
        "usrcat_ref": round(float(best_usr), 4),
        "atoms": m.GetNumHeavyAtoms(),
        "rings": rdMolDescriptors.CalcNumRings(m),
        "arom_rings": rdMolDescriptors.CalcNumAromaticRings(m),
        "net_charge": Chem.GetFormalCharge(m),
        **pb,
    }


def main():
    manifest_path = Path(sys.argv[1])
    batch_dir = Path(sys.argv[2])
    force_gpu_all = "--force-gpu-all" in sys.argv
    workers = int(os.environ.get("LSB_DJOB_NUMPROC", "8"))

    t0 = time.monotonic()
    batch_dir.mkdir(exist_ok=True, parents=True)
    yaml_dir = batch_dir / "yamls"
    yaml_dir.mkdir(exist_ok=True, parents=True)
    # Clean any stale YAMLs in yaml_dir
    for old in yaml_dir.glob("*.yaml"):
        old.unlink()

    items = json.loads(manifest_path.read_text())
    targets = sorted({it["target"] for it in items})

    seqs, ref_smis, ref_cids = {}, {}, {}
    yaml_manifest = {}
    for t in targets:
        tdir = FIX / t
        seq = json.loads((tdir / "pocket.json").read_text())["protein_sequence"]
        ref_mol = Chem.SDMolSupplier(str(tdir / "reference.sdf"))[0]
        ref_smi = Chem.MolToSmiles(Chem.RemoveHs(ref_mol), isomericSmiles=True)
        cid = case_id_for(t, ref_smi)
        seqs[t], ref_smis[t], ref_cids[t] = seq, ref_smi, cid
        cached = (BZ_CACHE / cid / "heldout_boltz42.json").exists()
        if force_gpu_all or not cached:
            write_boltz_yaml(yaml_dir / f"{cid}.yaml", seq, ref_smi)
            yaml_manifest[cid] = {"target": t, "smi": ref_smi, "seq_len": len(seq), "is_crystal": True}

    dock_jobs = []
    enriched = []
    for idx, it in enumerate(items):
        t = it["target"]
        smi = it.get("smi") or it.get("smiles")
        cid = case_id_for(t, smi)
        cached = (BZ_CACHE / cid / "heldout_boltz42.json").exists()
        if (force_gpu_all or not cached) and cid not in yaml_manifest:
            write_boltz_yaml(yaml_dir / f"{cid}.yaml", seqs[t], smi)
            yaml_manifest[cid] = {"target": t, "smi": smi, "seq_len": len(seqs[t]), "is_crystal": False}
        tdir = FIX / t
        dock_jobs.append((f"{idx}:{cid}", t, smi, str(tdir / "protein.pdb"), str(tdir / "reference.sdf")))
        enriched.append({
            **it,
            "smi": smi,
            "case_id": cid,
            "ref_case_id": ref_cids[t],
            "seq_len": len(seqs[t]),
            "boltz_cached": cached and not force_gpu_all,
        })

    print(f"[CPU PREP] {len(items)} items across {len(targets)} targets | {len(yaml_manifest)} uncached Boltz-2 YAMLs written to {yaml_dir}", flush=True)
    print(f"[CPU PREP] Running 2-seed GNINA (--no_gpu) + RDKit across {workers} CPU workers...", flush=True)

    gnina_map = {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for key, res in pool.map(dock_2seed_cpu, dock_jobs):
            gnina_map[key] = res

    for idx, row in enumerate(enriched):
        t = row["target"]
        row["gnina_2s"] = gnina_map[f"{idx}:{row['case_id']}"]
        row["chem"] = chem_and_sim_cpu(row["smi"], str(FIX / t / "reference.sdf"))
        print(
            f"  [CPU {idx+1:2d}/{len(enriched)}] {row.get('label', row['method']):24s} ({t}) "
            f"Vina={row['gnina_2s'].get('vina_2s_mean')} CNN={row['gnina_2s'].get('cnn_score_2s')} "
            f"QED={row['chem']['qed']} SA={row['chem']['ertl_sa']} P+B={row['chem']['pains_brenk_ok']} "
            f"bz_cached={row['boltz_cached']}",
            flush=True,
        )

    prep_out = {
        "manifest_path": str(manifest_path),
        "batch_dir": str(batch_dir),
        "n_items": len(enriched),
        "n_gpu_yamls": len(yaml_manifest),
        "yaml_manifest": yaml_manifest,
        "ref_cids": ref_cids,
        "items": enriched,
        "cpu_elapsed_s": round(time.monotonic() - t0, 1),
    }
    (batch_dir / "cpu_prep.json").write_text(json.dumps(prep_out, indent=2))
    print(f"[CPU PREP DONE] {len(yaml_manifest)} YAMLs ready for single batched GPU call in {prep_out['cpu_elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()

"""High-Fidelity Blind Held-Out Boltz-2 Grader for RunPod RTX 4090 (Exact Graph-Search Stage 4 Protocol).
Grades every molecule in a panel JSON using:
  boltz predict --recycling_steps 3 --sampling_steps 50 --diffusion_samples 1
                --sampling_steps_affinity 50 --diffusion_samples_affinity 1
                --affinity_mw_correction --seed 42 --no_kernels --output_format pdb --write_full_pae
Computes exact directional ipSAE, ipTM, AffProb, AffVal (mw_corr), 3D Bondi-vdW clash pass,
and 3D Pocket-Contact Jaccard vs experimental PDB crystal contacts.
Deduplicates identical (target, canonical_smiles) so shared molecules are folded ONCE.
"""
import argparse, hashlib, json, math, os, shutil, subprocess, sys, time
from pathlib import Path

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, QED
from rdkit.Contrib.SA_Score import sascorer

RDLogger.DisableLog("rdApp.*")

BOLTZ_BIN = os.environ.get("BOLTZ_BIN", "boltz")
BOLTZ_CACHE = Path(os.environ.get("BOLTZ_CACHE", "/workspace/boltz_cache"))
FIXTURE_ROOT = Path(os.environ.get("FIXTURE_ROOT", "/workspace/fixtures"))

VDW_RADII = {
    "H": 1.20, "C": 1.70, "N": 1.55, "O": 1.52, "F": 1.47,
    "P": 1.80, "S": 1.80, "Cl": 1.75, "Br": 1.85, "I": 1.98, "B": 1.92,
}


def get_fixture_dir(target: str) -> Path:
    if target == "brd4":
        return FIXTURE_ROOT / "brd4-benchmark-20261218" / "fixture"
    return FIXTURE_ROOT / "dbmol7-fixtures" / target


def parse_pdb_contacts_and_clash(pdb_path: Path, cutoff: float = 4.0):
    prot, lig = [], []
    for line in pdb_path.read_text().splitlines():
        if line.startswith("ATOM"):
            resn = line[17:20].strip()
            resi = int(line[22:26])
            aname = line[12:16].strip()
            elem = (line[76:78].strip() or aname[0]).upper()
            if elem != "H":
                prot.append((resn, resi, elem, float(line[30:38]), float(line[38:46]), float(line[46:54])))
        elif line.startswith("HETATM"):
            aname = line[12:16].strip()
            elem = (line[76:78].strip() or aname[0]).upper()
            if elem != "H":
                lig.append((elem, float(line[30:38]), float(line[38:46]), float(line[46:54])))
    if not lig:
        return set(), False, 999
    contacts = set()
    n_clashes = 0
    for resn, resi, pelem, px, py, pz in prot:
        pr = VDW_RADII.get(pelem, 1.7)
        for lelem, lx, ly, lz in lig:
            lr = VDW_RADII.get(lelem, 1.7)
            d2 = (px - lx) ** 2 + (py - ly) ** 2 + (pz - lz) ** 2
            if d2 <= cutoff * cutoff:
                contacts.add(f"{resn}{resi}")
            if d2 < (0.65 * (pr + lr)) ** 2:
                n_clashes += 1
    return contacts, (n_clashes == 0), n_clashes


def exp_crystal_contacts(target: str, cutoff: float = 4.0) -> set[str]:
    fdir = get_fixture_dir(target)
    prot_p = fdir / "protein.pdb"
    sdf_p = fdir / "reference.sdf"
    if not prot_p.exists() or not sdf_p.exists():
        return set()
    prot, seen_res, res_to_seqidx = [], [], {}
    for line in prot_p.read_text().splitlines():
        if line.startswith("ATOM"):
            key = (line[21], line[22:27].strip())
            if key not in res_to_seqidx:
                seen_res.append(key); res_to_seqidx[key] = len(seen_res)
            seq_i = res_to_seqidx[key]
            aname = line[12:16].strip()
            elem = (line[76:78].strip() or aname[0]).upper()
            if elem != "H":
                prot.append((line[17:20].strip(), seq_i, float(line[30:38]), float(line[38:46]), float(line[46:54])))
    suppl = Chem.SDMolSupplier(str(sdf_p), removeHs=True)
    mol = suppl[0] if len(suppl) > 0 else None
    if mol is None or mol.GetNumConformers() == 0:
        return set()
    conf = mol.GetConformer()
    lig_xyz = [conf.GetAtomPosition(i) for i in range(mol.GetNumAtoms())]
    contacts = set()
    for resn, seq_i, px, py, pz in prot:
        for p in lig_xyz:
            if (px - p.x) ** 2 + (py - p.y) ** 2 + (pz - p.z) ** 2 <= cutoff * cutoff:
                contacts.add(f"{resn}{seq_i}")
                break
    return contacts


def compute_ipsae_from_pae(pae_npz: Path, prot_len: int, pae_cut: float = 10.0) -> float:
    data = np.load(pae_npz)
    pae = data["pae"] if "pae" in data else data[list(data.keys())[0]]
    if pae.ndim == 3:
        pae = pae[0]
    if pae.shape[0] <= prot_len:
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


def jaccard(a: set, b: set) -> float:
    return round(len(a & b) / float(len(a | b)), 4) if (a and b) else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--panel-json", required=True)
    ap.add_argument("--output-json", required=True)
    ap.add_argument("--batch-size", type=int, default=12)
    args = ap.parse_args()

    t0 = time.time()
    out_p = Path(args.output_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    rows = json.loads(out_p.read_text()) if out_p.exists() else json.loads(Path(args.panel_json).read_text())

    # Build deduplicated cache for already-graded rows
    done_cache = {}
    for r in rows:
        if r.get("b42_ok"):
            can = Chem.MolToSmiles(Chem.MolFromSmiles(r["smiles"]), canonical=True, isomericSmiles=False)
            done_cache[(r["target"].lower(), can)] = {k: v for k, v in r.items() if k.startswith("b42_") or k in ("qed", "sa", "mw")}

    by_tgt = {}
    for r in rows:
        by_tgt.setdefault(r["target"].lower(), []).append(r)

    work_root = Path(f"/tmp/rp_b42_{os.getpid()}")
    work_root.mkdir(parents=True, exist_ok=True)

    for tgt, trows in by_tgt.items():
        seq = json.loads((get_fixture_dir(tgt) / "pocket.json").read_text())["protein_sequence"]
        exp_c = exp_crystal_contacts(tgt)

        # Deduplicate unique ungraded canonical SMILES for this target
        uniq_todo = []
        seen_can = set()
        for r in trows:
            m = Chem.MolFromSmiles(r["smiles"])
            if m is None:
                continue
            can = Chem.MolToSmiles(m, canonical=True, isomericSmiles=False)
            if (tgt, can) in done_cache:
                r.update(done_cache[(tgt, can)])
                continue
            if can not in seen_can:
                seen_can.add(can)
                uniq_todo.append(can)

        print(f"\n=== [RunPod Blind HF Boltz-2 seed=42 rec=3 s=50 mw_corr] {tgt.upper()} (uniq_todo={len(uniq_todo)}, rows={len(trows)}, exp_c={len(exp_c)}) ===", flush=True)
        for b_idx, start in enumerate(range(0, len(uniq_todo), args.batch_size)):
            chunk = uniq_todo[start : start + args.batch_size]
            bdir = work_root / f"{tgt}_b{b_idx}"
            idir, odir = bdir / "in", bdir / "out"
            idir.mkdir(parents=True, exist_ok=True); odir.mkdir(parents=True, exist_ok=True)
            cid2can = {}
            for can in chunk:
                cid = f"m_{hashlib.sha256(can.encode()).hexdigest()[:12]}"
                cid2can[cid] = can
                (idir / f"{cid}.yaml").write_text(
                    "version: 1\nsequences:\n"
                    f"  - protein:\n      id: A\n      sequence: {seq}\n      msa: empty\n"
                    f"  - ligand:\n      id: B\n      smiles: '{can}'\n"
                    "properties:\n  - affinity:\n      binder: B\n"
                )
            cmd = [
                BOLTZ_BIN, "predict", str(idir),
                "--cache", str(BOLTZ_CACHE), "--out_dir", str(odir),
                "--accelerator", "gpu", "--model", "boltz2",
                "--recycling_steps", "3", "--sampling_steps", "50", "--diffusion_samples", "1",
                "--sampling_steps_affinity", "50", "--diffusion_samples_affinity", "1",
                "--affinity_mw_correction", "--seed", "42", "--no_kernels",
                "--output_format", "pdb", "--preprocessing-threads", "6",
                "--num_workers", "2", "--write_full_pae",
            ]
            bt0 = time.time()
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=1800)
            bel = time.time() - bt0
            print(f"  [{tgt.upper()} b{b_idx}] {len(chunk)} mols in {bel:.1f}s ({bel/len(chunk):.1f}s/mol, rc={proc.returncode})", flush=True)
            if proc.returncode != 0:
                print(f"  STDERR: {proc.stderr[-400:]}", flush=True)

            pred_roots = list(odir.glob("boltz_results_*/predictions"))
            pred_root = pred_roots[0] if pred_roots else None
            for cid, can in cid2can.items():
                pred = (pred_root / cid) if (pred_root and (pred_root / cid).is_dir()) else None
                if pred and (pred / f"affinity_{cid}.json").exists():
                    aff = json.loads((pred / f"affinity_{cid}.json").read_text())
                    conf = json.loads((pred / f"confidence_{cid}_model_0.json").read_text())
                    pae_p = pred / f"pae_{cid}_model_0.npz"
                    pdb_p = pred / f"{cid}_model_0.pdb"
                    ipsae = compute_ipsae_from_pae(pae_p, len(seq)) if pae_p.exists() else None
                    contacts, g3, n_clash = parse_pdb_contacts_and_clash(pdb_p) if pdb_p.exists() else (set(), False, 999)
                    m = Chem.MolFromSmiles(can)
                    done_cache[(tgt, can)] = {
                        "b42_ok": True,
                        "b42_ipsae": ipsae,
                        "b42_iptm": round(float(conf.get("iptm", 0.0)), 4),
                        "b42_aff_prob": round(float(aff["affinity_probability_binary"]), 4),
                        "b42_aff_val": round(float(aff["affinity_pred_value"]), 4),
                        "b42_n_contacts": len(contacts),
                        "b42_pkt_jacc_exp_cryst": jaccard(contacts, exp_c) if exp_c else None,
                        "b42_geom_pass": g3,
                        "b42_vdw_clashes": n_clash,
                        "qed": round(float(QED.qed(m)), 3),
                        "sa": round(float(sascorer.calculateScore(m)), 2),
                        "mw": round(float(Descriptors.MolWt(m)), 1),
                    }
                else:
                    done_cache[(tgt, can)] = {"b42_ok": False}
            # Propagate cache to all rows and checkpoint atomically
            for r in trows:
                m = Chem.MolFromSmiles(r["smiles"])
                if m is None: continue
                can = Chem.MolToSmiles(m, canonical=True, isomericSmiles=False)
                if (tgt, can) in done_cache:
                    r.update(done_cache[(tgt, can)])
            tmp_p = out_p.with_suffix(".tmp")
            tmp_p.write_text(json.dumps(rows, indent=2) + "\n")
            tmp_p.replace(out_p)
            shutil.rmtree(bdir, ignore_errors=True)

        # Print per-arm summary for this target
        by_arm = {}
        for r in trows:
            if r.get("b42_ok"):
                by_arm.setdefault(r.get("arm", r.get("role", "?")), []).append(r)
        for arm, ar in sorted(by_arm.items()):
            print(
                f"  [{tgt.upper()} {arm:26s}] n={len(ar)} ipSAE={np.mean([x['b42_ipsae'] for x in ar]):.3f} "
                f"AffP={np.mean([x['b42_aff_prob'] for x in ar]):.3f} AffV={np.mean([x['b42_aff_val'] for x in ar]):+.3f} "
                f"PktJ={np.mean([x['b42_pkt_jacc_exp_cryst'] or 0 for x in ar]):.3f} 3D={100*np.mean([float(x['b42_geom_pass']) for x in ar]):.0f}%",
                flush=True,
            )

    shutil.rmtree(work_root, ignore_errors=True)
    print(f"\n[RunPod HF Boltz-42 DONE] Saved {out_p} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()

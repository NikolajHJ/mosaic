"""Apples-to-Apples High-Fidelity Held-Out Boltz-2 Audit (Exact Graph-Search Stage 4 Protocol):
Runs Boltz-2 with:
  --recycling_steps 3 --sampling_steps 50 --diffusion_samples 1
  --sampling_steps_affinity 50 --diffusion_samples_affinity 1
  --affinity_mw_correction --seed 42 --no_kernels --output_format pdb --write_full_pae

Computes for every complex:
  - Exact directional ipSAE (d0 = max(1.0, 1.24*(max(n0,16)-15)^(1/3) - 1.8), pae_cut = 10.0)
  - Boltz-2 ipTM, pTM, confidence_score, AffProb, AffVal (with --affinity_mw_correction!)
  - Full 3D geometry & Bondi-vdW clash check (MMFF94 bond-length err < 0.25 A, 0 clashes)
  - 3D pocket-contact residue set (<= 4.0 A) & polar H-bonds (<= 3.5 A)
  - 3D Pocket-Contact Jaccard (`pkt_jacc_vs_exp_crystal` against real protein.pdb + reference.sdf,
    AND `pkt_jacc_vs_boltz_crystal` against the Boltz-2 seed=42 crystal complex!)
"""
import argparse, json, math, os, shutil, subprocess, sys, time
from pathlib import Path

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, QED
from rdkit.Contrib.SA_Score import sascorer

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, os.environ.get("APTS_ROOT", "/opt/rep_stitching_20261220"))
from mypc_gpu_oracle_worker import (
    BOLTZ_CACHE,
    FIXTURE_ROOT,
    ROOT,
    atomic_write,
    check_boltz2_pdb_geometry_clash,
    get_pocket_json,
)

RDLogger.DisableLog("rdApp.*")
BOLTZ_BIN = Path(os.environ.get("APTS_BOLTZ_BIN", "/opt/bachelor-research-20261022/venv-boltz/bin/boltz"))


def get_fixture_dir(target: str) -> Path:
    for cand in [
        FIXTURE_ROOT / "dbmol7-fixtures" / target,
        FIXTURE_ROOT / target,
        FIXTURE_ROOT / "brd4-benchmark-20261218" / "fixture" if target == "brd4" else Path("/nonexistent"),
    ]:
        if (cand / "pocket.json").exists():
            return cand
    return FIXTURE_ROOT / "dbmol7-fixtures" / target


def parse_pdb_contacts(pdb_path: Path, cutoff: float = 4.0):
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


def exp_crystal_contacts(target: str, cutoff: float = 4.0) -> set[str]:
    fdir = get_fixture_dir(target)
    prot_p = fdir / "protein.pdb"
    sdf_p = fdir / "reference.sdf"
    if not prot_p.exists() or not sdf_p.exists():
        return set()
    # Map PDB residue numbers sequentially to 1..L matching Boltz-2 sequence numbering!
    prot = []
    seen_res = []
    res_to_seqidx = {}
    for line in prot_p.read_text().splitlines():
        if line.startswith("ATOM"):
            chain = line[21]
            resn = line[17:20].strip()
            resi = line[22:27].strip()
            key = (chain, resi)
            if key not in res_to_seqidx:
                seen_res.append(key)
                res_to_seqidx[key] = len(seen_res)
            seq_i = res_to_seqidx[key]
            aname = line[12:16].strip()
            elem = (line[76:78].strip() or aname[0]).upper()
            if elem != "H":
                prot.append((resn, seq_i, float(line[30:38]), float(line[38:46]), float(line[46:54])))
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
    if not a or not b:
        return 0.0
    return round(len(a & b) / float(len(a | b)), 4)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--panel-json", required=True)
    ap.add_argument("--output-json", required=True)
    ap.add_argument("--batch-size", type=int, default=6)
    args = ap.parse_args()

    t0 = time.time()
    out_p = Path(args.output_json)
    rows = json.loads(out_p.read_text()) if out_p.exists() else json.loads(Path(args.panel_json).read_text())

    by_tgt = {}
    for r in rows:
        by_tgt.setdefault(r["target"].lower(), []).append(r)

    work_root = ROOT / "work" / f"heldout42_{os.getpid()}"
    work_root.mkdir(parents=True, exist_ok=True)

    for tgt, trows in by_tgt.items():
        seq = get_pocket_json(tgt)["protein_sequence"]
        exp_c = exp_crystal_contacts(tgt)
        todo = [r for r in trows if not r.get("b42_ok")]
        print(f"\n=== [HeldOut Boltz-2 seed=42 rec=3 steps=50 mw_corr] {tgt.upper()} (todo={len(todo)}/{len(trows)}, exp_cryst_contacts={len(exp_c)}) ===", flush=True)

        for b_idx, start in enumerate(range(0, len(todo), args.batch_size)):
            chunk = todo[start : start + args.batch_size]
            bdir = work_root / f"{tgt}_b{b_idx}"
            idir = bdir / "in"
            odir = bdir / "out"
            idir.mkdir(parents=True, exist_ok=True)
            odir.mkdir(parents=True, exist_ok=True)

            meta = {}
            for k, r in enumerate(chunk):
                m = Chem.MolFromSmiles(r["smiles"])
                can = Chem.MolToSmiles(m, canonical=True)
                cid = f"h_{tgt}_{b_idx}_{k}"
                (idir / f"{cid}.yaml").write_text(json.dumps({
                    "version": 1,
                    "sequences": [
                        {"protein": {"id": "A", "sequence": seq, "msa": "empty"}},
                        {"ligand": {"id": "B", "smiles": can}},
                    ],
                    "properties": [{"affinity": {"binder": "B"}}],
                }))
                meta[cid] = (r, can)

            cmd = [
                str(BOLTZ_BIN), "predict", str(idir),
                "--cache", str(BOLTZ_CACHE), "--out_dir", str(odir),
                "--accelerator", "gpu", "--model", "boltz2",
                "--recycling_steps", "3", "--sampling_steps", "50", "--diffusion_samples", "1",
                "--sampling_steps_affinity", "50", "--diffusion_samples_affinity", "1",
                "--affinity_mw_correction", "--seed", "42", "--no_kernels",
                "--output_format", "pdb", "--preprocessing-threads", "8",
                "--num_workers", "2", "--write_full_pae",
            ]
            bt0 = time.time()
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=1800)
            bel = time.time() - bt0
            print(f"  [{tgt.upper()} batch {b_idx}] {len(chunk)} mols in {bel:.1f}s ({bel/len(chunk):.1f}s/mol, rc={proc.returncode})", flush=True)
            if proc.returncode != 0:
                print(f"  STDERR: {proc.stderr[-500:]}", flush=True)

            pred_roots = list(odir.glob("boltz_results_*/predictions"))
            pred_root = pred_roots[0] if pred_roots else None
            for cid, (r, can) in meta.items():
                pred = (pred_root / cid) if (pred_root and (pred_root / cid).is_dir()) else None
                if pred and (pred / f"affinity_{cid}.json").exists():
                    aff = json.loads((pred / f"affinity_{cid}.json").read_text())
                    conf = json.loads((pred / f"confidence_{cid}_model_0.json").read_text())
                    pae_p = pred / f"pae_{cid}_model_0.npz"
                    pdb_p = pred / f"{cid}_model_0.pdb"
                    ipsae = compute_ipsae_from_pae(pae_p, len(seq)) if pae_p.exists() else None
                    contacts, hbonds = parse_pdb_contacts(pdb_p) if pdb_p.exists() else (set(), [])
                    geom = check_boltz2_pdb_geometry_clash(pdb_p, can)
                    m = Chem.MolFromSmiles(can)
                    r.update({
                        "b42_ok": True,
                        "b42_ipsae": ipsae,
                        "b42_iptm": round(float(conf.get("iptm", 0.0)), 4),
                        "b42_ptm": round(float(conf.get("ptm", 0.0)), 4),
                        "b42_conf": round(float(conf.get("confidence_score", 0.0)), 4),
                        "b42_aff_prob": round(float(aff["affinity_probability_binary"]), 4),
                        "b42_aff_val": round(float(aff["affinity_pred_value"]), 4),
                        "b42_n_contacts": len(contacts),
                        "b42_contacts": sorted(contacts),
                        "b42_n_hbonds": len(hbonds),
                        "b42_hbonds": hbonds[:5],
                        "b42_pkt_jacc_exp_cryst": jaccard(contacts, exp_c) if exp_c else None,
                        "b42_geom_pass": geom.get("geom_clash_pass"),
                        "b42_max_bond_err_A": geom.get("max_bond_err_A"),
                        "b42_vdw_clashes": geom.get("n_pl_vdw_clashes"),
                        "qed": round(float(QED.qed(m)), 3),
                        "sa": round(float(sascorer.calculateScore(m)), 2),
                        "mw": round(float(Descriptors.MolWt(m)), 1),
                    })
                else:
                    r["b42_ok"] = False
            shutil.rmtree(bdir, ignore_errors=True)
            atomic_write(out_p, rows)

        # Compute pkt_jacc_vs_boltz_crystal using this target's crystal_ref contacts
        cryst_rows = [r for r in trows if r.get("role") == "crystal_ref" and r.get("b42_ok")]
        if cryst_rows:
            bc = set(cryst_rows[0].get("b42_contacts", []))
            for r in trows:
                if r.get("b42_ok"):
                    r["b42_pkt_jacc_boltz_cryst"] = jaccard(set(r.get("b42_contacts", [])), bc)
        atomic_write(out_p, rows)
        for r in trows:
            if r.get("b42_ok"):
                print(
                    f"    {r['role']:20s} {r['name']:28s} | AffV={r['b42_aff_val']:+.3f} ipSAE={r['b42_ipsae']:.3f} "
                    f"ipTM={r['b42_iptm']:.3f} pBind={r['b42_aff_prob']:.3f} PktJacc(B2/Exp)={r.get('b42_pkt_jacc_boltz_cryst')}/{r.get('b42_pkt_jacc_exp_cryst')} "
                    f"3D={r['b42_geom_pass']} (err={r['b42_max_bond_err_A']})",
                    flush=True,
                )

    shutil.rmtree(work_root, ignore_errors=True)
    print(f"\n[HeldOut Boltz-42 DONE] Saved {out_p} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()

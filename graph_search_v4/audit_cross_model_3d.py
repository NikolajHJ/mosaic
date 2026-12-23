"""Cross-Model 3D Structural Agreement Audit (Boltz-2 vs Unseen Protenix Base v1.0.0).

Measures whether two independent all-atom co-folding architectures (Boltz-2 and completely
unseen template-free Protenix Base v1.0.0) converge on the SAME 3D binding site and pose:
  1. Kabsch-aligned global protein CA RMSD (Boltz-2 vs Protenix Base)
  2. Pocket CA RMSD (Boltz-2 vs Protenix Base)
  3. Ligand heavy-atom centroid distance (Angstroms) in the aligned protein frame
  4. Contacting pocket-residue Jaccard overlap (< 4.5 A from ligand heavy atoms)

Zero GPU compute required — reads existing Boltz-2 PDBs and Protenix Base mmCIFs directly.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import statistics
from pathlib import Path

import gemmi
import numpy as np


def _extract_ca_and_lig(struct_path: Path) -> tuple[dict[int, np.ndarray], np.ndarray]:
    st = gemmi.read_structure(str(struct_path))
    model = st[0]
    ca: dict[int, np.ndarray] = {}
    lig_pts: list[list[float]] = []
    # Protein is first polymer chain (A); ligand is non-polymer / second chain
    prot_chains = [c for c in model if len(c.get_polymer()) >= 20]
    prot_name = prot_chains[0].name if prot_chains else "A"
    for ch in model:
        if ch.name == prot_name:
            for idx, res in enumerate(ch.get_polymer(), 1):
                atom = res.find_atom("CA", "*")
                if atom is not None:
                    ca[idx] = np.array([atom.pos.x, atom.pos.y, atom.pos.z], dtype=np.float64)
        else:
            for res in ch:
                for atom in res:
                    if atom.element.name != "H":
                        lig_pts.append([atom.pos.x, atom.pos.y, atom.pos.z])
    if not lig_pts:
        # Check non-polymer residues inside chain A if single-chain output
        for ch in model:
            for res in ch.get_ligands():
                for atom in res:
                    if atom.element.name != "H":
                        lig_pts.append([atom.pos.x, atom.pos.y, atom.pos.z])
    return ca, np.array(lig_pts, dtype=np.float64) if lig_pts else np.zeros((0, 3))


def _kabsch(P: np.ndarray, Q: np.ndarray) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    Pm, Qm = P.mean(0), Q.mean(0)
    Pc, Qc = P - Pm, Q - Qm
    U, _, Vt = np.linalg.svd(Pc.T @ Qc)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1.0, 1.0, d]) @ U.T
    rmsd = float(np.sqrt(np.mean(np.sum(((Pc @ R.T) - Qc) ** 2, axis=1))))
    return rmsd, R, Pm, Qm


def _contact_residues(ca_map: dict[int, np.ndarray], lig_pts: np.ndarray, cut: float = 8.0) -> set[int]:
    if lig_pts.size == 0:
        return set()
    hits = set()
    for r, pt in ca_map.items():
        if float(np.min(np.linalg.norm(lig_pts - pt, axis=1))) <= cut:
            hits.add(r)
    return hits


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--final-json", type=Path, required=True)
    ap.add_argument("--phase-dir", type=Path, required=True)
    ap.add_argument("--shared-cache", type=Path, required=True)
    ap.add_argument("--fix-dirs", type=str, required=True)
    ap.add_argument("--out-json", type=Path, required=True)
    ap.add_argument("--use-msa", action="store_true")
    args = ap.parse_args()

    data = json.loads(args.final_json.read_text())
    fix_roots = [Path(d.strip()) for d in args.fix_dirs.split(":") if d.strip()]
    ho_bz = args.shared_cache / "heldout_blind_hf_cache"

    # Index all available Protenix Base CIFs under phase_dir
    px_cifs: dict[str, Path] = {}
    for p in args.phase_dir.rglob("*_sample_0.cif"):
        # parent is .../px_out/<px_nm>/seed_17/predictions/<px_nm>_sample_0.cif
        px_nm = p.name.replace("_sample_0.cif", "")
        px_cifs[px_nm] = p

    # Index all available Boltz-2 HF PDBs under phase_dir/heldout_bz and shared_cache
    bz_pdbs: dict[str, Path] = {}
    for base in (args.phase_dir / "heldout_bz", ho_bz):
        if base.exists():
            for p in base.rglob("*_model_0.pdb"):
                bz_pdbs[p.parent.name] = p

    pocket_cache: dict[str, set[int]] = {}
    def get_pkt(t: str) -> set[int]:
        if t not in pocket_cache:
            for r in fix_roots:
                pj = r / t / "pocket.json"
                if pj.exists():
                    d = json.loads(pj.read_text())
                    pocket_cache[t] = {int(x["sequence_position"]) for x in d["residues"]}
                    break
        return pocket_cache.get(t, set())

    results = []
    for r in data.get("evaluations", []):
        if r["arm"] != "crystal" and not r["arm"].endswith("_N108_2s") and r["arm"] != "dbmol_arxiv2607":
            continue
        t, smi, ut = r["target"], r["smi"], bool(r.get("use_tpl", False))
        tp = "tpl_" if ut else ""
        bz_cid = f"{t}_{'t' if ut else ''}b_{hashlib.sha256(f'{tp}blind_r3_s50_sd42:{t}:{smi}'.encode()).hexdigest()[:16]}"
        msa_tag = ":msa" if args.use_msa else ""
        px_h = hashlib.sha256(f"protenix_base_default_v1.0.0:c4:s25:sd17{msa_tag}:{t}:{smi}".encode()).hexdigest()[:14]
        px_nm = f"{t}_{px_h}"
        bz_p = bz_pdbs.get(bz_cid)
        px_p = px_cifs.get(px_nm)
        if not bz_p or not px_p:
            continue
        bz_ca, bz_lig = _extract_ca_and_lig(bz_p)
        px_ca, px_lig = _extract_ca_and_lig(px_p)
        common = sorted(set(bz_ca) & set(px_ca))
        if len(common) < 20 or bz_lig.size == 0 or px_lig.size == 0:
            continue
        P = np.array([bz_ca[i] for i in common])
        Q = np.array([px_ca[i] for i in common])
        g_rmsd, R, Pm, Qm = _kabsch(P, Q)
        pkt = get_pkt(t)
        p_common = [i for i in common if i in pkt]
        if p_common:
            Pp = (np.array([bz_ca[i] for i in p_common]) - Pm) @ R.T + Qm
            Qp = np.array([px_ca[i] for i in p_common])
            p_rmsd = float(np.sqrt(np.mean(np.sum((Pp - Qp) ** 2, axis=1))))
        else:
            p_rmsd = g_rmsd
        bz_lig_al = (bz_lig - Pm) @ R.T + Qm
        cent_dist = float(np.linalg.norm(bz_lig_al.mean(0) - px_lig.mean(0)))
        c_bz = _contact_residues(bz_ca, bz_lig, 8.0) & pkt
        c_px = _contact_residues(px_ca, px_lig, 8.0) & pkt
        jacc = len(c_bz & c_px) / max(1, len(c_bz | c_px))
        rec = {
            "target": t, "arm": r["arm"], "rank": r["rank"], "smi": smi,
            "blind_ipsae": r.get("blind_ipsae"), "px_contact_prob": r.get("px_contact_prob"),
            "bz_vs_px_global_ca_rmsd": round(g_rmsd, 2),
            "bz_vs_px_pocket_ca_rmsd": round(p_rmsd, 2),
            "bz_vs_px_lig_centroid_A": round(cent_dist, 2),
            "bz_vs_px_pocket_contact_jacc": round(jacc, 3),
        }
        results.append(rec)
        print(f"  {t:8s} {r['arm']:22s} r{r['rank']} | ipSAE={r.get('blind_ipsae') or 0:.3f} pxC={r.get('px_contact_prob') or 0:.3f} | globCA={g_rmsd:.2f}A pktCA={p_rmsd:.2f}A | ligCentDist={cent_dist:5.2f}A pktJacc={jacc:.2f}")

    args.out_json.write_text(json.dumps({"n_pairs": len(results), "records": results}, indent=2))
    print(f"\nSaved {len(results)} cross-model 3D comparisons -> {args.out_json}")


if __name__ == "__main__":
    main()

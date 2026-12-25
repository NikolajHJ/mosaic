#!/usr/bin/env python3
"""Independent Full-3D Chai-1 (+MSA) Co-Folding Oracle Evaluator for Representation Stitching.

Evaluates any panel JSON (`[{"target", "arm", "smiles", ...}]`) using Chai Discovery's Chai-1
(`chai_lab`) with pre-converted `.aligned.pqt` MSAs (`chai-lab a3m-to-pqt`) and ESM embeddings:
  - `chai1_ipsae`       : exact Dunbrack bidirectional ipSAE from Chai-1 PAE matrix (pae_cut=10 A)
  - `chai1_pkt_ipsae`   : pocket-localized bidirectional ipSAE restricted to pocket.json residues
  - `chai1_iptm`        : Chai-1 interface pTM (ipTM)
  - `chai1_ptm`         : Chai-1 complex pTM
  - `chai1_lig_plddt`   : mean ligand token pLDDT (0..1)
  - `chai1_has_clash`   : Chai-1 inter-chain clash flag (0 or 1)
  - `chai1_pkt_jacc_exp`: 3D pocket-contact Jaccard (<= 4.0 A) vs experimental crystal PDB+SDF
  - `chai1_pkt_occ`     : fraction of pocket.json residues within 4.5 A of predicted ligand
  - `chai1_n_contacts`  : count of protein residues within 4.0 A of predicted ligand

Caches `chai_lab.chai1.load_exported` via `functools.lru_cache` so all TorchScript components
stay hot in GPU memory across the entire panel without per-molecule disk reload overhead.
"""
from __future__ import annotations

import argparse
import functools
import hashlib
import json
import os
import shutil
import statistics
import sys
import tempfile
import time
from pathlib import Path

os.environ.setdefault("DISABLE_PANDERA_IMPORT_WARNING", "True")
os.environ.setdefault("CHAI_DOWNLOADS_DIR", "/opt/rep_stitching_20261220/caches/chai1")

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, os.environ.get("APTS_ROOT", "/opt/rep_stitching_20261220"))

import numpy as np
import torch
from rdkit import Chem, RDLogger

import chai_lab.chai1 as chai1_mod
import chai_lab.data.dataset.embeddings.esm as _chai_esm_mod
import chai_lab.data.dataset.msas.load as _chai_msa_mod
from chai_lab.chai1 import run_inference

RDLogger.DisableLog("rdApp.*")

# Cache TorchScript model components + protein-only ESM/MSA once per process across the panel
_orig_load_exported = chai1_mod.load_exported
_orig_esm_fn = _chai_esm_mod._get_esm_contexts_for_sequences
_orig_pqt_fn = _chai_msa_mod.parse_aligned_pqt_to_msa_context
_esm_cache: dict[str, object] = {}
_pqt_cache: dict[str, object] = {}


@functools.lru_cache(maxsize=None)
def _cached_load_exported(comp_key: str, device_str: str):
    return _orig_load_exported(comp_key, torch.device(device_str))


def _install_chai_cache():
    def _patched(comp_key: str, device: torch.device):
        return _cached_load_exported(comp_key, str(device))
    def _patched_esm(prot_sequences, device):
        missing = {s for s in prot_sequences if s not in _esm_cache}
        if missing:
            _esm_cache.update(_orig_esm_fn(prot_sequences=missing, device=device))
        return {s: _esm_cache[s] for s in prot_sequences}
    def _patched_pqt(path):
        k = str(path)
        if k not in _pqt_cache:
            _pqt_cache[k] = _orig_pqt_fn(path)
        return _pqt_cache[k]
    chai1_mod.load_exported = _patched
    _chai_esm_mod._get_esm_contexts_for_sequences = _patched_esm
    _chai_msa_mod.parse_aligned_pqt_to_msa_context = _patched_pqt


def get_fixture_dir(target: str) -> Path:
    froot = Path(os.environ.get("APTS_FIXTURES", "/opt/rep_stitching_20261220/fixtures"))
    for cand in [
        froot / "dbmol7-fixtures" / target,
        froot / target,
        froot / "brd4-benchmark-20261218" / "fixture" if target == "brd4" else Path("/nonexistent"),
    ]:
        if (cand / "pocket.json").exists():
            return cand
    raise FileNotFoundError(f"Could not find pocket.json for target={target} under {froot}")


def load_target_info(target: str) -> dict:
    fdir = get_fixture_dir(target)
    pj = json.loads((fdir / "pocket.json").read_text())
    seq = pj.get("protein_sequence") or pj.get("sequence")
    if "residues" in pj and isinstance(pj["residues"], list):
        ppos = [int(r["sequence_position"]) for r in pj["residues"]]
    else:
        ppos = [int(x) for x in (pj.get("pocket_residue_positions") or pj.get("pocket_positions") or [])]

    # Experimental crystal contacts (<= 4.0 A) in 1-based sequence index space
    prot_p, sdf_p = fdir / "protein.pdb", fdir / "reference.sdf"
    exp_c = set(ppos)
    if prot_p.exists() and sdf_p.exists():
        lig = next((m for m in Chem.SDMolSupplier(str(sdf_p), removeHs=True) if m is not None), None)
        if lig is not None:
            conf = lig.GetConformer()
            lxyz = np.array(
                [[conf.GetAtomPosition(i).x, conf.GetAtomPosition(i).y, conf.GetAtomPosition(i).z]
                 for i in range(lig.GetNumAtoms())],
                dtype=np.float64,
            )
            res_order, res_idx_map, c_res = [], {}, set()
            for line in prot_p.read_text().splitlines():
                if not line.startswith("ATOM  "):
                    continue
                el = line[76:78].strip() or line[12:16].strip()[0]
                if el == "H":
                    continue
                key = (line[21].strip(), line[22:26].strip(), line[26].strip())
                if key not in res_idx_map:
                    res_idx_map[key] = len(res_order) + 1
                    res_order.append(key)
                x, y, z = float(line[30:38]), float(line[38:46]), float(line[46:54])
                d2 = ((lxyz - np.array([x, y, z])) ** 2).sum(axis=1)
                if float(d2.min()) <= 16.0:
                    c_res.add(res_idx_map[key])
            if c_res:
                exp_c = c_res
    return {"seq": seq, "ppos": ppos, "exp_contacts": exp_c, "fdir": fdir}


def compute_ipsae_from_pae(pae: np.ndarray, n_protein: int, pae_cut: float = 10.0) -> float:
    if pae.shape[0] <= n_protein:
        return 0.0
    p2l = pae[:n_protein, n_protein:]
    l2p = pae[n_protein:, :n_protein]
    best = 0.0
    for mat in (p2l, l2p):
        for row in mat:
            m = row < pae_cut
            n0 = int(m.sum())
            if n0 == 0:
                continue
            d0 = max(1.0, 1.24 * ((max(n0, 16) - 15) ** (1.0 / 3.0)) - 1.8)
            val = float(np.mean(1.0 / (1.0 + (row[m] / d0) ** 2)))
            if val > best:
                best = val
    return round(best, 4)


def compute_pkt_ipsae_from_pae(pae: np.ndarray, n_protein: int, ppos_1based: list[int], pae_cut: float = 10.0) -> float:
    if pae.shape[0] <= n_protein or not ppos_1based:
        return 0.0
    pidx = np.array([p - 1 for p in ppos_1based if 0 <= p - 1 < n_protein], dtype=int)
    if len(pidx) == 0:
        return 0.0
    p2l = pae[pidx, n_protein:]
    l2p = pae[n_protein:, :][:, pidx]
    best = 0.0
    for mat in (p2l, l2p):
        for row in mat:
            m = row < pae_cut
            n0 = int(m.sum())
            if n0 == 0:
                continue
            d0 = max(1.0, 1.24 * ((max(n0, 16) - 15) ** (1.0 / 3.0)) - 1.8)
            val = float(np.mean(1.0 / (1.0 + (row[m] / d0) ** 2)))
            if val > best:
                best = val
    return round(best, 4)


def cif_contacts(cif_path: Path, ppos_1based: list[int], exp_contacts: set[int]) -> tuple[float, float, int]:
    """Compute (pkt_jacc_exp <= 4.0A, pkt_occ <= 4.5A, n_contacts <= 4.0A) from predicted mmCIF."""
    import gemmi

    st = gemmi.read_structure(str(cif_path))
    model = st[0]
    prot_res_coords: dict[int, list[np.ndarray]] = {}
    lig_coords: list[np.ndarray] = []
    for chain in model:
        cname = chain.name.strip()
        if cname == "A":
            for r_idx, res in enumerate(chain, start=1):
                pts = []
                for atom in res:
                    if atom.element.name != "H":
                        pts.append(np.array([atom.pos.x, atom.pos.y, atom.pos.z], dtype=np.float64))
                if pts:
                    prot_res_coords[r_idx] = pts
        else:
            for res in chain:
                for atom in res:
                    if atom.element.name != "H":
                        lig_coords.append(np.array([atom.pos.x, atom.pos.y, atom.pos.z], dtype=np.float64))
    if not lig_coords or not prot_res_coords:
        return 0.0, 0.0, 0
    lxyz = np.stack(lig_coords, axis=0)
    c40, c45 = set(), set()
    for r_idx, pts in prot_res_coords.items():
        pxyz = np.stack(pts, axis=0)
        d2 = ((pxyz[:, None, :] - lxyz[None, :, :]) ** 2).sum(axis=-1)
        md2 = float(d2.min())
        if md2 <= 16.0:
            c40.add(r_idx)
        if md2 <= 20.25:
            c45.add(r_idx)
    ppos_set = set(ppos_1based)
    jacc = len(c40 & exp_contacts) / max(1, len(c40 | exp_contacts))
    occ = len(c45 & ppos_set) / max(1, len(ppos_set))
    return round(jacc, 4), round(occ, 4), len(c40)


def score_one_chai1(
    target: str,
    smiles: str,
    tinfo: dict,
    msa_dir: Path | None,
    num_recycles: int,
    num_timesteps: int,
    seed: int,
    device: str,
    save_cif_dir: Path | None = None,
) -> dict:
    seq = tinfo["seq"]
    n_prot = len(seq)
    work = Path(tempfile.mkdtemp(prefix=f"chai1_{target}_"))
    try:
        fasta_p = work / "input.fasta"
        fasta_p.write_text(f">protein|name={target}\n{seq}\n>ligand|name=lig\n{smiles}\n")
        out_dir = work / "out"
        out_dir.mkdir(parents=True, exist_ok=True)
        cand = run_inference(
            fasta_file=fasta_p,
            output_dir=out_dir,
            use_esm_embeddings=True,
            use_msa_server=False,
            msa_directory=msa_dir if (msa_dir is not None and msa_dir.exists()) else None,
            num_trunk_recycles=num_recycles,
            num_diffn_timesteps=num_timesteps,
            num_diffn_samples=1,
            num_trunk_samples=1,
            seed=seed,
            device=device,
            low_memory=False,
        )
        pae = cand.pae[0].detach().cpu().numpy().astype(np.float64)
        plddt = cand.plddt[0].detach().cpu().numpy().astype(np.float64)
        rk = cand.ranking_data[0]
        iptm = float(rk.ptm_scores.interface_ptm.item())
        ptm = float(rk.ptm_scores.complex_ptm.item())
        has_clash = int(bool(rk.has_inter_chain_clashes.item())) if hasattr(rk, "has_inter_chain_clashes") else 0
        agg = float(rk.aggregate_score.item())
        lig_plddt = float(plddt[n_prot:].mean()) if len(plddt) > n_prot else 0.0
        ipsae = compute_ipsae_from_pae(pae, n_prot)
        pkt_ipsae = compute_pkt_ipsae_from_pae(pae, n_prot, tinfo["ppos"])
        cif_p = cand.cif_paths[0]
        pkt_jacc, pkt_occ, n_contacts = cif_contacts(cif_p, tinfo["ppos"], tinfo["exp_contacts"])

        saved_cif = None
        if save_cif_dir is not None and cif_p.exists():
            save_cif_dir.mkdir(parents=True, exist_ok=True)
            k = hashlib.sha256(f"{target}:{smiles}".encode()).hexdigest()[:14]
            dst = save_cif_dir / f"{target}_{k}_chai1_model_0.cif"
            shutil.copy2(cif_p, dst)
            saved_cif = str(dst)

        return {
            "chai1_ok": True,
            "chai1_ipsae": ipsae,
            "chai1_pkt_ipsae": pkt_ipsae,
            "chai1_iptm": round(iptm, 4),
            "chai1_ptm": round(ptm, 4),
            "chai1_lig_plddt": round(lig_plddt, 4),
            "chai1_ranking_score": round(agg, 4),
            "chai1_has_clash": has_clash,
            "chai1_pkt_jacc_exp": pkt_jacc,
            "chai1_pkt_occ": pkt_occ,
            "chai1_n_contacts": n_contacts,
            "chai1_cif": saved_cif,
        }
    except Exception as e:
        return {"chai1_ok": False, "chai1_err": repr(e)}
    finally:
        shutil.rmtree(work, ignore_errors=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--panel-json", required=True)
    ap.add_argument("--output-json", required=True)
    ap.add_argument("--msa-dir", default=os.environ.get("APTS_CHAI_MSA_DIR", "/opt/rep_stitching_20261220/msas_chai"))
    ap.add_argument("--n-recycles", type=int, default=3)
    ap.add_argument("--n-timesteps", type=int, default=100)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--save-cif-dir", default=None)
    args = ap.parse_args()

    _install_chai_cache()
    t0 = time.time()
    panel = json.loads(Path(args.panel_json).read_text())
    msa_dir = Path(args.msa_dir) if args.msa_dir else None
    save_cif_dir = Path(args.save_cif_dir) if args.save_cif_dir else None

    out_p = Path(args.output_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    cache: dict[tuple[str, str], dict] = {}
    if out_p.exists():
        try:
            prev = json.loads(out_p.read_text())
            for r in prev.get("rows", []):
                if r.get("chai1_ok"):
                    cache[(r["target"].lower(), r["smiles"])] = {
                        k: v for k, v in r.items() if k.startswith("chai1_")
                    }
        except Exception:
            pass

    tinfos: dict[str, dict] = {}
    uniq_pairs: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for row in panel:
        t = row["target"].lower()
        s = row["smiles"]
        if (t, s) not in seen:
            seen.add((t, s))
            uniq_pairs.append((t, s))

    todo = [p for p in uniq_pairs if p not in cache]
    print(f"[CHAI-1 AUDIT] unique={len(uniq_pairs)} todo={len(todo)} msa_dir={msa_dir} rec={args.n_recycles} steps={args.n_timesteps}", flush=True)
    for idx, (t, s) in enumerate(todo, start=1):
        if t not in tinfos:
            tinfos[t] = load_target_info(t)
        ts = time.time()
        res = score_one_chai1(
            t, s, tinfos[t], msa_dir, args.n_recycles, args.n_timesteps, args.seed, args.device, save_cif_dir
        )
        cache[(t, s)] = res
        dt = time.time() - ts
        if res.get("chai1_ok"):
            print(
                f"  [CHAI-1 {t.upper()} {idx:3d}/{len(todo)}] {dt:5.1f}s | ipSAE={res['chai1_ipsae']:.3f} pktSAE={res['chai1_pkt_ipsae']:.3f} ipTM={res['chai1_iptm']:.3f} pLDDT={res['chai1_lig_plddt']:.3f} PktJ={res['chai1_pkt_jacc_exp']:.3f} occ={res['chai1_pkt_occ']:.2f} clash={res['chai1_has_clash']}",
                flush=True,
            )
        else:
            print(f"  [CHAI-1 {t.upper()} {idx:3d}/{len(todo)}] FAILED {dt:5.1f}s | {res.get('chai1_err')}", flush=True)

    rows = []
    by_arm: dict[str, list[dict]] = {}
    for row in panel:
        t, s = row["target"].lower(), row["smiles"]
        merged = {**row, **cache.get((t, s), {"chai1_ok": False})}
        rows.append(merged)
        by_arm.setdefault(row["arm"], []).append(merged)

    summary = {}
    print("\n=== FULL 3D CHAI-1 (+MSA) INDEPENDENT ORACLE LEADERBOARD ===", flush=True)
    for arm, rs in sorted(by_arm.items()):
        ok = [r for r in rs if r.get("chai1_ok")]
        if not ok:
            summary[arm] = {"n_total": len(rs), "n_ok": 0}
            continue
        ips = [r["chai1_ipsae"] for r in ok]
        pkts = [r["chai1_pkt_ipsae"] for r in ok]
        iptms = [r["chai1_iptm"] for r in ok]
        plddts = [r["chai1_lig_plddt"] for r in ok]
        pjs = [r["chai1_pkt_jacc_exp"] for r in ok]
        occs = [r["chai1_pkt_occ"] for r in ok]
        cf = 100.0 * sum(1 for r in ok if r["chai1_has_clash"] == 0) / len(ok)
        summary[arm] = {
            "target": ok[0]["target"].lower(),
            "n_total": len(rs),
            "n_ok": len(ok),
            "ipsae_mean": round(statistics.mean(ips), 4),
            "ipsae_max": round(max(ips), 4),
            "pkt_ipsae_mean": round(statistics.mean(pkts), 4),
            "iptm_mean": round(statistics.mean(iptms), 4),
            "lig_plddt_mean": round(statistics.mean(plddts), 4),
            "pkt_jacc_mean": round(statistics.mean(pjs), 4),
            "pkt_occ_mean": round(statistics.mean(occs), 4),
            "clash_free_pct": round(cf, 1),
        }
        print(
            f"  {arm:48s} n={len(ok):2d} | Chai1_ipSAE={summary[arm]['ipsae_mean']:.4f} (max {summary[arm]['ipsae_max']:.3f}) | ipTM={summary[arm]['iptm_mean']:.3f} | pLDDT={summary[arm]['lig_plddt_mean']:.3f} | PktJ={summary[arm]['pkt_jacc_mean']:.3f} | CF={cf:5.1f}%",
            flush=True,
        )

    out_p.write_text(json.dumps({"summary": summary, "rows": rows, "elapsed_s": round(time.time() - t0, 1)}, indent=2) + "\n")
    print(f"SAVED {out_p} in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()

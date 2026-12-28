"""Oracle-Agnostic Batched Folding & Evaluation Wrappers (v4).

Supports plug-and-play black-box structural oracles with 100% deterministic seeding and
single-load GPU batching:
  - `boltz2_pkt`:   Pocket-conditioned Boltz-2 (`constraints: pocket, force: false`) + 3D pocket occupancy
  - `boltz2_blind`: Unconstrained blind Boltz-2 + explicit 3D pocket occupancy gating
  - `protenix_base` / `protenix_tiny`: Batched Protenix v1.0 / v0.5 pocket-contact + ipTM/ipSAE
  - `gnina_2seed`:  Fast CPU multi-SDF Vina + batched GPU CNN rescoring (strictly held-out / ablation)

Every evaluation returns BOTH raw physical oracle fields and a clean bounded folding quality score
`fold_score in [0, 1.1]` decoupled from deterministic RDKit `medchem_multiplier(smi)` so gray-box
surrogates learn pure pocket physics while total reward is `fold_score * medchem_multiplier(smi)`.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from rdkit import Chem, DataStructs, rdBase
from rdkit.Chem import AllChem

rdBase.DisableLog("rdApp.*")

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
import chem_v4 as cv4

BOLTZ_PY = os.environ.get("V4_BOLTZ_PY", sys.executable)
BOLTZ_SEEDED_CLI = SCRIPT_DIR / "boltz_seeded_cli.py"
BOLTZ_CACHE = Path(os.environ.get("BOLTZ_CACHE", "/workspace/boltz_cache"))
USE_NO_KERNELS = os.environ.get("V4_NO_KERNELS", "1") == "1"

PX_PY = os.environ.get("V4_PX_PY", "/workspace/env_px/bin/python")
PX_READOUT = Path(os.environ.get("V4_PX_READOUT", "/workspace/protenix_readout.py"))
PX_ROOT = Path(os.environ.get("PROTENIX_ROOT_DIR", "/workspace/protenix_cache"))
PX_DTYPE = os.environ.get("V4_PX_DTYPE", "bf16")

GNINA_BIN = Path(os.environ.get("V4_GNINA", "/work3/s224177/overnight_20261217/scoring/dock_binary.sh"))
if not GNINA_BIN.exists():
    GNINA_BIN = Path("/workspace/gnina_wrap.sh")
if not GNINA_BIN.exists():
    GNINA_BIN = Path("/workspace/gnina")


def load_target_asset(fix_root: Path, target: str, extra_roots: list[Path] | None = None) -> dict:
    search_roots = [fix_root]
    if extra_roots:
        search_roots.extend(extra_roots)
    env_dirs = os.environ.get("V4_FIX_DIRS", "")
    for d in env_dirs.split(":"):
        if d.strip():
            search_roots.append(Path(d.strip()))
    tdir = None
    for r in search_roots:
        cand = r / target
        if (cand / "pocket.json").exists():
            tdir = cand
            break
    if tdir is None:
        raise FileNotFoundError(f"Target fixture '{target}' not found in {search_roots}")
    pjson = json.loads((tdir / "pocket.json").read_text())
    seq = pjson["protein_sequence"]
    pocket_pos = sorted({int(r["sequence_position"]) for r in pjson["residues"]})
    ref_mol = Chem.SDMolSupplier(str(tdir / "reference.sdf"))[0]
    ref_smi = Chem.MolToSmiles(Chem.RemoveHs(ref_mol), canonical=True, isomericSmiles=False)
    ref_fp = AllChem.GetMorganFingerprintAsBitVect(ref_mol, 2, nBits=2048)
    return {
        "target": target,
        "pdb": str(tdir / "protein.pdb"),
        "sdf": str(tdir / "reference.sdf"),
        "sequence": seq,
        "pocket_positions": pocket_pos,
        "ref_smi": ref_smi,
        "ref_fp": ref_fp,
    }


def ensure_apo_template_cif(pdb_path: str | Path) -> Path:
    """Build a ligand-free, Boltz-2-parseable apo mmCIF template from receptor protein.pdb.

    Boltz-2's `parse_pdb()` crashes on coordinate-only PDBs lacking SEQRES records; writing a
    proper mmCIF with `full_sequence` + `assign_label_seq_id()` (and stripping any ligands/waters)
    ensures zero ligand leakage and 100% clean `parse_yaml()` loading.
    """
    pdb_p = Path(pdb_path).resolve()
    cif_p = pdb_p.with_name("apo_template.cif")
    if cif_p.exists() and cif_p.stat().st_size > 100:
        return cif_p
    import gemmi  # lazy import so non-Boltz scripts don't require gemmi
    st = gemmi.read_structure(str(pdb_p))
    st.remove_ligands_and_waters()
    st.setup_entities()
    for ent in st.entities:
        if ent.entity_type == gemmi.EntityType.Polymer:
            for c in st[0]:
                pol = c.get_polymer()
                if len(pol) > 0:
                    ent.full_sequence = [r.name for r in pol]
                    break
    st.assign_label_seq_id()
    st.make_mmcif_document().write_file(str(cif_p))
    return cif_p


def write_boltz_yaml(
    path: Path,
    seq: str,
    smi: str,
    *,
    pocket_positions: list[int] | None = None,
    max_dist: float = 6.0,
    force_pocket: bool = False,
    template_pdb: str | Path | None = None,
    msa_path: str | Path | None = None,
) -> None:
    msa_val = str(Path(msa_path).resolve()) if (msa_path is not None and Path(msa_path).exists()) else "empty"
    lines = [
        "version: 1",
        "sequences:",
        "  - protein:",
        "      id: A",
        f"      sequence: {seq}",
        f"      msa: {msa_val}",
        "  - ligand:",
        "      id: B",
        f"      smiles: '{smi}'",
    ]
    if pocket_positions:
        contacts_str = ", ".join(f"[A, {p}]" for p in pocket_positions)
        lines.extend([
            "constraints:",
            "  - pocket:",
            "      binder: B",
            f"      contacts: [{contacts_str}]",
            f"      max_distance: {max_dist}",
            f"      force: {'true' if force_pocket else 'false'}",
        ])
    if template_pdb is not None:
        cif_path = ensure_apo_template_cif(template_pdb)
        lines.extend([
            "templates:",
            f"  - cif: {cif_path}",
            "    chain_id: A",
            "    force: false",
        ])
    lines.extend([
        "properties:",
        "  - affinity:",
        "      binder: B",
    ])
    path.write_text("\n".join(lines) + "\n")


def compute_ipsae_from_pae(
    pae_npz: Path,
    n_prot: int,
    pocket_positions: list[int] | None = None,
    pae_cut: float = 10.0,
) -> tuple[float, float, float]:
    """Return (global_ipsae, pocket_restricted_ipsae, soft_pocket_ipsae) using Dunbrack d0 formula."""
    data = np.load(pae_npz)
    pae = data["pae"] if "pae" in data else data[list(data.keys())[0]]
    if pae.ndim == 3:
        pae = pae[0]
    if pae.shape[0] <= n_prot:
        return 0.0, 0.0, 0.0

    def _dir(mat: np.ndarray) -> float:
        best = 0.0
        for row in mat:
            valid = row[row <= pae_cut]
            if valid.size == 0:
                continue
            n0 = float(valid.size)
            d0 = max(1.0, 1.24 * (max(n0 - 15.0, 1.0) ** (1.0 / 3.0)) - 1.8)
            val = float(np.mean(1.0 / (1.0 + (valid / d0) ** 2)))
            if val > best:
                best = val
        return best

    sub_pl = pae[:n_prot, n_prot:]
    sub_lp = pae[n_prot:, :n_prot]
    g_ipsae = round(max(_dir(sub_pl), _dir(sub_lp)), 4)

    p_ipsae = g_ipsae
    soft_p_ipsae = g_ipsae
    if pocket_positions:
        idxs = [p - 1 for p in pocket_positions if 0 <= p - 1 < n_prot]
        if idxs:
            p_pl = sub_pl[idxs, :]
            p_lp = sub_lp[:, idxs]
            p_ipsae = round(max(_dir(p_pl), _dir(p_lp)), 4)
            # Smooth fallback without hard 10 A zero cliff for hard/buried pockets (e.g. 9O0Z)
            def _soft_dir(mat: np.ndarray) -> float:
                vals = np.mean(1.0 / (1.0 + (mat / 4.0) ** 2), axis=1)
                return float(np.max(vals)) if vals.size else 0.0
            soft_p_ipsae = round(max(p_ipsae, 0.75 * max(_soft_dir(p_pl), _soft_dir(p_lp))), 4)
    return g_ipsae, p_ipsae, soft_p_ipsae


def compute_boltz_fold_score(
    bz: dict,
    *,
    use_pocket_ipsae: bool = True,
    struct_gate: bool = True,
    strict_ipsae_gate: bool = False,
    ipsae_ramp: float = 0.65,
) -> float:
    """Clean bounded [0, ~1.1] folding-physics score (ZERO medchem terms, ZERO Vina).

    v4.1: true `pocket_ipsae` gated by 3D target-pocket occupancy and clash checks.
    v4.2: smooth `soft_pocket_ipsae` fallback eliminating the 10 A zero cliff on buried pockets.
    v4.3: structural-confidence gating (`struct_conf_gate`) + PoseBusters 3D gating (`geom_pb_pass`).
    v4.4 (`strict_ipsae_gate=True`): gates affinity by TRUE Dunbrack `pocket_ipsae` ramping to 0.65
          (with only a small 0.15*soft floor to escape zero) and raises structural weight to 0.45,
          preventing late-stage `ipSAE` & `CNN` drift observed between N=60 and N=108 in Phase 4.
    """
    if bz.get("status") != "ok":
        return 0.0
    raw_p_ipsae = bz.get("pocket_ipsae")
    soft_p_ipsae = bz.get("soft_pocket_ipsae", raw_p_ipsae)
    p_ipsae = soft_p_ipsae if soft_p_ipsae is not None else raw_p_ipsae
    struct_term = float(p_ipsae) if (use_pocket_ipsae and p_ipsae is not None) else float(bz.get("iptm", 0.0))
    aff_prob = float(bz.get("aff_prob", 0.0))
    aff_val = float(bz.get("aff_val", 3.0))
    in_pkt = float(bz.get("in_pocket_atom_frac", 0.0))
    n_vdw = bz.get("n_pl_vdw_clashes")
    max_berr = bz.get("max_bond_err_A")

    # Smooth normalized potency: +2.0 -> 0.0, 0.0 -> 0.4, -2.0 -> 0.8, -3.0 -> 1.0
    aff_norm = min(1.15, max(0.0, (2.0 - aff_val) / 5.0))
    # Target-pocket occupancy gate: full 1.0 if >= 65% of ligand heavy atoms lie within 5 A of target pocket
    pkt_gate = min(1.0, max(0.05, in_pkt / 0.65))
    # 3D geometry safeguard during search (PoseBusters-aligned)
    geom_gate = 1.0
    if n_vdw is not None and n_vdw > 0:
        geom_gate *= max(0.40, 1.0 - 0.15 * n_vdw)
    if max_berr is not None and max_berr > 0.25:
        geom_gate *= 0.65
    if (struct_gate or strict_ipsae_gate) and bz.get("geom_pb_pass") is False:
        geom_gate *= 0.60

    if strict_ipsae_gate and use_pocket_ipsae and raw_p_ipsae is not None:
        tp = float(raw_p_ipsae)
        sp = float(soft_p_ipsae) if soft_p_ipsae is not None else tp
        s_term = 0.80 * tp + 0.20 * sp
        struct_conf_gate = min(1.0, max(0.15, (tp + 0.15 * sp) / max(0.25, float(ipsae_ramp))))
        raw = 0.45 * s_term + struct_conf_gate * (0.30 * aff_prob + 0.25 * aff_norm)
    elif struct_gate:
        # v4.3 gate
        struct_conf_gate = min(1.0, max(0.15, struct_term / 0.35))
        raw = 0.35 * struct_term + struct_conf_gate * (0.35 * aff_prob + 0.30 * aff_norm)
    else:
        raw = 0.35 * aff_prob + 0.35 * aff_norm + 0.30 * struct_term
    return round(float(pkt_gate * geom_gate * raw), 5)


def compute_consensus_fold_score(bz_fold: float, px_tiny_fold: float) -> float:
    """Two-model co-folding consensus (`Boltz-2 x Protenix-Tiny`): penalizes single-oracle blind spots."""
    px_gate = 0.60 + 0.40 * min(1.0, max(0.0, float(px_tiny_fold) / 0.45))
    return round(float(bz_fold * px_gate), 5)


def compute_protenix_fold_score(px: dict, *, strict_ipsae_gate: bool = False) -> float:
    """Clean, unscaled [0, 1] Protenix folding-physics score (future-proof across No-MSA & MSA regimes).

    v4.7.1 fix: Removed legacy Phase-2B single-sequence caps (`/0.70`, `/0.30`, `3.0*d0_2A`) which
    saturated at 1.000 on Wave-0 random ligands once real protein MSAs restored AF3-class folding
    (`pLDDT 87–95`). Uses natural bounded [0, 1] physical quantities (`pocket_ipSAE`, `contact_prob`,
    `ipTM`) gated by 3D `px_in_pocket_frac` so both weak (No-MSA) and strong (MSA) oracles retain
    full dynamic range up to crystal-grade binders (`~0.87–0.91`).
    v4.18 (`strict_ipsae_gate=True`): gates `contact_prob` and `ipTM` by TRUE Dunbrack `pocket_ipSAE`
    to eliminate the ~0.40 score floor when `px_pocket_ipsae` is near zero.
    """
    if px.get("px_status") != "ok":
        return 0.0
    iptm = min(1.0, max(0.0, float(px.get("px_iptm", 0.0))))
    cont = min(1.0, max(0.0, float(px.get("px_contact_prob", 0.0))))
    raw_p_ipsae = min(1.0, max(0.0, float(px.get("px_pocket_ipsae", 0.0))))
    d0_2 = min(1.0, max(0.0, float(px.get("px_ipsae_d0_2A", 0.0))))
    pkt_gate = min(1.0, max(0.10, cont / 0.12))
    in_pkt = px.get("px_in_pocket_frac")
    if in_pkt is not None:
        pkt_gate *= min(1.0, max(0.05, float(in_pkt) / 0.65))
    if strict_ipsae_gate:
        s_term = 0.80 * raw_p_ipsae + 0.20 * d0_2
        conf_gate = min(1.0, max(0.15, (raw_p_ipsae + 0.15 * d0_2) / 0.50))
        raw = 0.65 * s_term + conf_gate * (0.20 * cont + 0.15 * iptm)
    else:
        p_ipsae_eff = max(raw_p_ipsae, 0.50 * d0_2)
        raw = 0.50 * p_ipsae_eff + 0.30 * cont + 0.20 * iptm
    return round(float(pkt_gate * raw), 5)


def _compute_px_in_pocket_frac(cif_path: Path, pocket_positions: list[int], cut: float = 5.0) -> float | None:
    """Fraction of ligand heavy atoms within `cut` A of target pocket residue heavy atoms in a Protenix mmCIF."""
    if not cif_path.exists() or not pocket_positions:
        return None
    try:
        import gemmi
        st = gemmi.read_structure(str(cif_path))
        model = st[0]
        pkt_set = set(int(p) for p in pocket_positions)
        prot_chains = [c for c in model if len(c.get_polymer()) >= 20]
        prot_name = prot_chains[0].name if prot_chains else "A"
        p_pts, l_pts = [], []
        for ch in model:
            if ch.name == prot_name:
                for idx, res in enumerate(ch.get_polymer(), 1):
                    if idx in pkt_set:
                        for a in res:
                            if a.element.name != "H":
                                p_pts.append([a.pos.x, a.pos.y, a.pos.z])
            else:
                for res in ch:
                    for a in res:
                        if a.element.name != "H":
                            l_pts.append([a.pos.x, a.pos.y, a.pos.z])
        if not l_pts:
            for ch in model:
                for res in ch.get_ligands():
                    for a in res:
                        if a.element.name != "H":
                            l_pts.append([a.pos.x, a.pos.y, a.pos.z])
        if not p_pts or not l_pts:
            return 0.0
        P = np.asarray(p_pts, dtype=np.float64)
        L = np.asarray(l_pts, dtype=np.float64)
        dmin = np.linalg.norm(L[:, None, :] - P[None, :, :], axis=2).min(axis=1)
        return round(float(np.mean(dmin <= cut)), 4)
    except Exception:
        return None


def compute_total_objective(fold_score: float, smi: str) -> tuple[float, float, dict]:
    prof = cv4.medchem_profile(smi)
    m_chem = cv4.medchem_multiplier(prof)
    return round(float(fold_score * m_chem), 5), round(m_chem, 4), prof


def score_boltz_mixed_batch(
    items: list[tuple[str, str, bool] | tuple[str, str, bool, bool]],  # (target, smi, use_pkt[, use_tpl])
    assets: dict[str, dict],
    cache_dir: Path,
    work_dir: Path,
    tag: str,
    *,
    recycles: int = 1,
    steps: int = 20,
    seed: int = 29,
    write_pae: bool = False,
    use_template: bool = False,
    msa_dir: Path | None = None,
    struct_gate: bool = True,
    strict_ipsae_gate: bool = False,
    ipsae_ramp: float = 0.65,
    require_struct: bool = False,
) -> dict[tuple, dict]:
    """Run ONE single batched seeded Boltz-2 call mixing pocket-conditioned, blind, templated, and MSA YAMLs!

    Boltz-2 reads `constraints: - pocket:`, `templates:`, and `msa:` per YAML file, so combining modes into a single
    `boltz predict <yaml_dir>/` loads the 4.3 GB checkpoints ONCE instead of twice (~2 min saved/wave).
    Uses `--num_workers 0` so our deterministic ETKDG seed patch applies cleanly in-process.
    """
    cache_dir.mkdir(exist_ok=True, parents=True)
    out: dict[tuple, dict] = {}
    todo: dict[str, tuple[tuple, str, str, bool, bool]] = {}
    wdir = work_dir / f"bz_{tag}_r{recycles}_s{steps}_sd{seed}"
    ydir = wdir / "yamls"
    ydir.mkdir(exist_ok=True, parents=True)
    for old in ydir.glob("*.yaml"):
        old.unlink()

    for raw_item in items:
        if len(raw_item) == 4:
            t, smi, use_pkt, item_tpl = raw_item
        else:
            t, smi, use_pkt = raw_item
            item_tpl = use_template
        msa_p = (msa_dir / f"{t}.a3m") if msa_dir is not None else None
        has_msa = bool(msa_p is not None and msa_p.exists() and msa_p.stat().st_size > 100)
        msa_prefix = "msa_" if has_msa else ""
        tpl_prefix = "tpl_" if item_tpl else ""
        mode_tag = (
            f"{msa_prefix}{tpl_prefix}pkt6_r{recycles}_s{steps}_sd{seed}"
            if use_pkt else
            f"{msa_prefix}{tpl_prefix}blind_r{recycles}_s{steps}_sd{seed}"
        )
        cid = f"{t}_{'m' if has_msa else ''}{'t' if item_tpl else ''}{'p' if use_pkt else 'b'}_{hashlib.sha256(f'{mode_tag}:{t}:{smi}'.encode()).hexdigest()[:16]}"
        rp = cache_dir / cid / "result.json"
        if rp.exists():
            d = json.loads(rp.read_text())
            if d.get("status") == "ok":
                sp = d.get("struct_path")
                cached_pdb = cache_dir / cid / "model.pdb"
                if (not sp or not Path(sp).exists()) and cached_pdb.exists():
                    d["struct_path"] = str(cached_pdb)
                    sp = str(cached_pdb)
                if (not require_struct) or (sp and Path(sp).exists()):
                    d["fold_score"] = compute_boltz_fold_score(d, struct_gate=struct_gate, strict_ipsae_gate=strict_ipsae_gate, ipsae_ramp=ipsae_ramp)
                    out[raw_item] = d
                    continue
        if cid not in todo:
            a = assets[t]
            write_boltz_yaml(
                ydir / f"{cid}.yaml",
                a["sequence"],
                smi,
                pocket_positions=a["pocket_positions"] if use_pkt else None,
                max_dist=6.0,
                force_pocket=False,
                template_pdb=a["pdb"] if item_tpl else None,
                msa_path=msa_p if has_msa else None,
            )
            todo[cid] = (raw_item, t, smi, use_pkt, item_tpl)

    if todo:
        boltz_out = wdir / "boltz_out"
        boltz_out.mkdir(exist_ok=True, parents=True)
        env = dict(os.environ)
        env["BOLTZ_CASE_SEED"] = str(seed)
        cmd = [
            BOLTZ_PY, str(BOLTZ_SEEDED_CLI), "predict", str(ydir),
            "--cache", str(BOLTZ_CACHE),
            "--out_dir", str(boltz_out),
            "--accelerator", "gpu", "--model", "boltz2",
            "--recycling_steps", str(recycles),
            "--sampling_steps", str(steps),
            "--diffusion_samples", "1",
            "--sampling_steps_affinity", str(steps),
            "--diffusion_samples_affinity", "1",
            "--affinity_mw_correction",
            "--seed", str(seed),
            "--output_format", "pdb",
            "--num_workers", "0",
            "--preprocessing-threads", "4",
            "--override",
        ]
        if USE_NO_KERNELS:
            cmd.append("--no_kernels")
        if write_pae:
            cmd.append("--write_full_pae")
        t0 = time.monotonic()
        subprocess.run(cmd, env=env, check=True)
        dt = round(time.monotonic() - t0, 1)
        print(f"  [BOLTZ MIXED r{recycles}s{steps} sd{seed} {tag}] {len(todo)} complexes in {dt}s ({dt / len(todo):.1f}s/complex)", flush=True)

        for cid, (raw_item, t, smi, use_pkt, item_tpl) in todo.items():
            a = assets[t]
            pdirs = list(boltz_out.glob(f"boltz_results_*/predictions/{cid}"))
            res = {"status": "failed"}
            if pdirs:
                pdir = pdirs[0]
                af = list(pdir.glob("affinity_*.json"))
                cf = list(pdir.glob("confidence_*.json"))
                pf = list(pdir.glob("pae_*.npz"))
                pdb = list(pdir.glob("*_model_0.pdb"))
                if af and cf:
                    ad = json.loads(af[0].read_text())
                    cd = json.loads(cf[0].read_text())
                    g_ip, p_ip, sp_ip = (
                        compute_ipsae_from_pae(pf[0], len(a["sequence"]), a["pocket_positions"])
                        if pf else (None, None, None)
                    )
                    geom = cv4.audit_complex_pdb(pdb[0], smi, a["pocket_positions"], compute_strain=(recycles >= 3)) if pdb else {}
                    res = {
                        "status": "ok",
                        "iptm": round(float(cd.get("iptm", 0.0)), 4),
                        "ptm": round(float(cd.get("ptm", 0.0)), 4),
                        "confidence_score": round(float(cd.get("confidence_score", 0.0)), 4),
                        "aff_prob": round(float(ad.get("affinity_probability_binary", 0.0)), 4),
                        "aff_val": round(float(ad.get("affinity_pred_value", 9.0)), 3),
                        "ipsae": g_ip,
                        "pocket_ipsae": p_ip,
                        "soft_pocket_ipsae": sp_ip,
                        **geom,
                    }
                    res["fold_score"] = compute_boltz_fold_score(res, struct_gate=struct_gate, strict_ipsae_gate=strict_ipsae_gate, ipsae_ramp=ipsae_ramp)
            cdir = cache_dir / cid
            cdir.mkdir(exist_ok=True, parents=True)
            if res.get("status") == "ok" and pdirs:
                pdb_list = list(pdirs[0].glob("*_model_0.pdb"))
                if pdb_list:
                    dst_pdb = cdir / "model.pdb"
                    shutil.copy2(pdb_list[0], dst_pdb)
                    res["struct_path"] = str(dst_pdb)
            (cdir / "result.json").write_text(json.dumps(res, indent=2))
            out[raw_item] = res
    return out


def score_boltz_batch(
    pairs: list[tuple[str, str]],
    assets: dict[str, dict],
    cache_dir: Path,
    work_dir: Path,
    tag: str,
    *,
    use_pocket_constraint: bool = True,
    recycles: int = 1,
    steps: int = 20,
    seed: int = 29,
    write_pae: bool = False,
    use_template: bool = False,
    struct_gate: bool = True,
) -> dict[tuple[str, str], dict]:
    """Run ONE batched deterministic seeded Boltz-2 call over all uncached (target, smi) pairs."""
    mixed = score_boltz_mixed_batch(
        [(t, smi, use_pocket_constraint) for t, smi in pairs],
        assets, cache_dir, work_dir, tag,
        recycles=recycles, steps=steps, seed=seed, write_pae=write_pae,
        use_template=use_template, struct_gate=struct_gate,
    )
    return {(t, smi): v for (t, smi, _), v in mixed.items()}


def score_protenix_batch(
    items: list[tuple[str, str, str]],  # (key, target, smi)
    assets: dict[str, dict],
    out_dir: Path,
    *,
    model_name: str = "protenix_base_default_v1.0.0",
    cycles: int = 4,
    steps: int = 25,
    seed: int = 17,
    cache_dir: Path | None = None,
    msa_dir: Path | None = None,
    require_struct: bool = False,
) -> dict[str, dict]:
    """Run ONE batched Protenix call (checkpoint loaded once) with optional caching, MSA & pocket_ipSAE."""
    if not items:
        return {}
    out_dir.mkdir(exist_ok=True, parents=True)
    if cache_dir is not None:
        cache_dir.mkdir(exist_ok=True, parents=True)

    results: dict[str, dict] = {}
    px_inputs = []
    todo_meta: dict[str, tuple[str, str, str, str]] = {}  # key -> (px_nm, cid, target, smi)
    seen_px = set()
    any_msa = False

    for key, t, smi in items:
        msa_p = (msa_dir / f"{t}.a3m") if msa_dir is not None else None
        has_msa = bool(msa_p is not None and msa_p.exists() and msa_p.stat().st_size > 100)
        msa_tag = ":msa" if has_msa else ""
        h = hashlib.sha256(f"{model_name}:c{cycles}:s{steps}:sd{seed}{msa_tag}:{t}:{smi}".encode()).hexdigest()[:14]
        px_nm = f"{t}_{h}"
        cid = f"{model_name}{'_msa' if has_msa else ''}_{px_nm}"
        if cache_dir is not None:
            cp = cache_dir / cid / "result.json"
            if cp.exists():
                d = json.loads(cp.read_text())
                if d.get("px_status") == "ok":
                    sp = d.get("struct_path")
                    cached_cif = cache_dir / cid / "model.cif"
                    if (not sp or not Path(sp).exists()) and cached_cif.exists():
                        d["struct_path"] = str(cached_cif)
                        sp = str(cached_cif)
                    if (not require_struct) or (sp and Path(sp).exists()):
                        results[key] = d
                        continue
        todo_meta[key] = (px_nm, cid, t, smi)
        if px_nm in seen_px:
            continue
        seen_px.add(px_nm)
        pchain: dict = {"sequence": assets[t]["sequence"], "count": 1}
        if has_msa and msa_p is not None:
            pchain["unpairedMsaPath"] = str(msa_p)
            any_msa = True
        px_inputs.append({
            "name": px_nm,
            "sequences": [
                {"proteinChain": pchain},
                {"ligand": {"ligand": smi, "count": 1}},
            ],
        })

    if px_inputs:
        in_json = out_dir / "protenix_inputs.json"
        in_json.write_text(json.dumps(px_inputs, indent=2))
        env = dict(os.environ)
        env.update({
            "PROTENIX_ROOT_DIR": str(PX_ROOT),
            "LAYERNORM_TYPE": "torch",
            "OMP_NUM_THREADS": "4",
            "OPENBLAS_NUM_THREADS": "4",
            "MKL_NUM_THREADS": "4",
        })
        readout_script = PX_READOUT
        local_v4_readout = SCRIPT_DIR / "protenix_readout_v4.py"
        if local_v4_readout.exists() and not os.environ.get("V4_PX_READOUT"):
            readout_script = local_v4_readout
        cmd = [
            PX_PY, "-u", str(readout_script), "pred",
            "-i", str(in_json), "-o", str(out_dir / "px_out"),
            "-n", model_name,
            "-s", str(seed), "-c", str(cycles), "-p", str(steps), "-e", "1",
            "--use_msa", "true" if any_msa else "false", "--use_template", "false", "--use_default_params", "false",
            "--need_atom_confidence", "true",
            "--triatt_kernel", "torch", "--trimul_kernel", "torch",
            "--enable_fusion", "false", "--dtype", PX_DTYPE,
        ]
        t0 = time.monotonic()
        subprocess.run(cmd, env=env, check=True)
        dt = round(time.monotonic() - t0, 1)
        print(f"  [PROTENIX {model_name}] {len(px_inputs)} complexes in {dt}s ({dt / len(px_inputs):.1f}s/complex)", flush=True)

        for key, (px_nm, cid, t, smi) in todo_meta.items():
            n_prot = len(assets[t]["sequence"])
            pkt_pos = assets[t]["pocket_positions"]
            pdir = out_dir / "px_out" / px_nm / f"seed_{seed}" / "predictions"
            try:
                full = json.loads((pdir / f"{px_nm}_full_data_sample_0.json").read_text())
                summ = json.loads((pdir / f"{px_nm}_summary_confidence_sample_0.json").read_text())
                sub = np.load(pdir / "pocket_probabilities.npy", allow_pickle=False)
                pae = np.asarray(full["token_pair_pae"], dtype=np.float64)
                frames = np.asarray(full["token_has_frame"])[:n_prot].astype(bool)
                block = pae[:n_prot, n_prot:][frames]
                ipsae_d0_2 = float((1.0 / (1.0 + (block / 2.0) ** 2)).mean(axis=1).max())
                # Standard Dunbrack pocket-restricted ipSAE on Protenix PAE
                sub_pl = pae[:n_prot, n_prot:]
                sub_lp = pae[n_prot:, :n_prot]
                idxs = [p - 1 for p in pkt_pos if 0 <= p - 1 < n_prot]
                def _px_dir(mat: np.ndarray) -> float:
                    best = 0.0
                    for row in mat:
                        valid = row[row <= 10.0]
                        if valid.size == 0:
                            continue
                        n0 = float(valid.size)
                        d0 = max(1.0, 1.24 * (max(n0 - 15.0, 1.0) ** (1.0 / 3.0)) - 1.8)
                        val = float(np.mean(1.0 / (1.0 + (valid / d0) ** 2)))
                        if val > best:
                            best = val
                    return best
                px_p_ipsae = round(max(_px_dir(sub_pl[idxs, :]), _px_dir(sub_lp[:, idxs])), 4) if idxs else 0.0
                loss = -np.log(np.maximum(sub, 1e-8))
                contact_prob = round(float(sub.max(axis=0).mean()), 4)
                pocket_loss = round(float((loss.min(axis=1).mean() + loss.min()) / 2.0), 4)
                in_pkt_f = _compute_px_in_pocket_frac(pdir / f"{px_nm}_sample_0.cif", pkt_pos, cut=5.0)
                d = {
                    "px_status": "ok",
                    "px_iptm": round(float(summ.get("iptm", 0.0)), 4),
                    "px_ptm": round(float(summ.get("ptm", 0.0)), 4),
                    "px_plddt": round(float(summ.get("plddt", 0.0)), 2) if summ.get("plddt") is not None else None,
                    "px_ipsae_d0_2A": round(ipsae_d0_2, 4),
                    "px_pocket_ipsae": px_p_ipsae,
                    "px_contact_prob": contact_prob,
                    "px_pocket_loss": pocket_loss,
                    "px_in_pocket_frac": in_pkt_f,
                }
                d["fold_score"] = compute_protenix_fold_score(d)
                cif_src = pdir / f"{px_nm}_sample_0.cif"
                if cache_dir is not None:
                    cdir = cache_dir / cid
                    cdir.mkdir(exist_ok=True, parents=True)
                    if cif_src.exists():
                        dst_cif = cdir / "model.cif"
                        shutil.copy2(cif_src, dst_cif)
                        d["struct_path"] = str(dst_cif)
                    (cdir / "result.json").write_text(json.dumps(d, indent=2))
                elif cif_src.exists():
                    d["struct_path"] = str(cif_src)
                results[key] = d
            except Exception as e:
                results[key] = {"px_status": "failed", "px_reason": str(e)[:140], "fold_score": 0.0}
    return results


def score_gnina_2seed_heldout(
    items: list[tuple[str, str, str]],  # (key, target, smi)
    assets: dict[str, dict],
    work_dir: Path,
    *,
    cpus: int = 8,
) -> dict[str, dict]:
    """Held-out 2-seed GNINA (CPU Vina exhaustiveness=8 + GPU CNN rescore)."""
    work_dir.mkdir(exist_ok=True, parents=True)
    by_prot: dict[str, list[tuple[str, str]]] = {}
    for k, t, smi in items:
        by_prot.setdefault(t, []).append((k, smi))

    out_map: dict[str, dict] = {}
    for t, pairs in by_prot.items():
        a = assets[t]
        tdir = work_dir / t
        tdir.mkdir(exist_ok=True, parents=True)
        in_sdf = tdir / "in_multi.sdf"
        with Chem.SDWriter(str(in_sdf)) as w:
            for k, smi in pairs:
                m = Chem.MolFromSmiles(smi)
                if m is None:
                    continue
                mh = Chem.AddHs(m)
                params = AllChem.ETKDGv3()
                params.randomSeed = 99911
                if AllChem.EmbedMolecule(mh, params) != 0:
                    params.useRandomCoords = True
                    if AllChem.EmbedMolecule(mh, params) != 0:
                        continue
                if AllChem.UFFHasAllMoleculeParams(mh):
                    AllChem.UFFOptimizeMolecule(mh, maxIters=200)
                mh.SetProp("_Name", k)
                w.write(mh)

        per_k: dict[str, dict[str, list[float]]] = {k: {"v": [], "cs": [], "ca": []} for k, _ in pairs}
        for sd in (7771, 7772):
            dock_out = tdir / f"dock_{sd}.sdf"
            cnn_out = tdir / f"cnn_{sd}.sdf"
            subprocess.run([
                str(GNINA_BIN), "-r", a["pdb"], "-l", str(in_sdf),
                "--autobox_ligand", a["sdf"], "--autobox_add", "4",
                "--cnn_scoring", "none", "--scoring", "vina", "--no_gpu",
                "--seed", str(sd), "--cpu", str(cpus), "--exhaustiveness", "8", "--num_modes", "1",
                "-o", str(dock_out),
            ], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True, timeout=600)
            subprocess.run([
                str(GNINA_BIN), "-r", a["pdb"], "-l", str(dock_out),
                "--score_only", "--cnn_scoring", "rescore",
                "-o", str(cnn_out),
            ], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True, timeout=180)
            for pose in Chem.SDMolSupplier(str(cnn_out)):
                if pose is None:
                    continue
                k = pose.GetProp("_Name").strip()
                if k in per_k:
                    per_k[k]["v"].append(float(pose.GetProp("minimizedAffinity")))
                    per_k[k]["cs"].append(float(pose.GetProp("CNNscore")))
                    per_k[k]["ca"].append(float(pose.GetProp("CNNaffinity")))
        for k, vals in per_k.items():
            if vals["v"]:
                out_map[k] = {
                    "gnina_ok": True,
                    "vina_2s_mean": round(sum(vals["v"]) / len(vals["v"]), 3),
                    "vina_2s_best": round(min(vals["v"]), 3),
                    "cnn_score_2s": round(sum(vals["cs"]) / len(vals["cs"]), 4),
                    "cnn_aff_2s": round(sum(vals["ca"]) / len(vals["ca"]), 3),
                }
            else:
                out_map[k] = {"gnina_ok": False}
    return out_map

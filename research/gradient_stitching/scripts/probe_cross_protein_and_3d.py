#!/usr/bin/env python3
"""7x7 Cross-Protein Transfer Specificity Matrix + Real 3D Folded PDB Inspection of Direct 1hZ Designs.

Directly answers:
  Part A (Attack #2 killer): Using the exact shared 1,500 anchor SMILES across all 7 proteins,
    measures (1) 7x7 gradient cosine cos(dZ_p, dZ_q) (raw and 2D-phys-chem-orthogonalized), and
    (2) 7x7 cross-protein OOF transfer alignment (applying protein p's 1hZ gradient to protein q's
    held-out molecules on J_bal and pkt_ipsae — diagonal vs off-diagonal!).
  Part B (Oscar's 3D inspection): Parses actual folded Boltz-2 & Protenix 3D PDBs from completed
    1hZ vs raw2hZ runs (CDDD 21ER, LOL-BO 21ER, COATI 9THT, COATI 36EN soft20/rand620), computing
    real 3D heavy-atom contacts (<4.0A), polar/H-bond contacts (<3.5A), hydrophobic contacts (<4.2A),
    steric clashes (<2.0A), plus RDKit MW/LogP/TPSA/QED/diversity vs the 1,500-anchor background.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from rdkit import Chem, DataStructs
from rdkit.Chem import AllChem, Descriptors, QED

APTS_ROOT = Path(os.environ.get("APTS_ROOT", "/work3/s224177/stitching_mol_20261219/v2"))
PILOT_ROOT = Path("/work3/s224177/grad_stitch_pilot_20261227")
sys.path.insert(0, str(APTS_ROOT / "scripts"))
sys.path.insert(0, str(PILOT_ROOT / "scripts"))

from grad_stitch_m2_lab import spearman_np
from load_anchors import load_ready_anchors
from probe_fast5m import TARGETS, CPUFrozenBoltzHeads, make_folds
from probe_oscar3_7p import eval_dz_alignment, fit_primal_ridge_loocv
from probe_signal_anatomy_7p import compute_physchem_12, compute_readout_grads, fit_blockwise_rawdual


def parse_pdb_contacts(pdb_path: Path) -> dict[str, Any]:
    """Compute direct 3D protein-ligand interaction counts from a co-folded PDB file."""
    prot_coords, prot_elems, prot_res = [], [], []
    lig_coords, lig_elems = [], []
    for line in pdb_path.read_text().splitlines():
        rec = line[:6].strip()
        if rec not in ("ATOM", "HETATM"):
            continue
        try:
            x = float(line[30:38])
            y = float(line[38:46])
            z = float(line[46:54])
        except ValueError:
            continue
        elem = line[76:78].strip().upper()
        if not elem:
            aname = line[12:16].strip()
            elem = "".join(ch for ch in aname if ch.isalpha())[:1].upper()
        if elem == "H":
            continue
        chain = line[21:22].strip()
        resseq = line[22:26].strip()
        if rec == "ATOM":
            prot_coords.append((x, y, z))
            prot_elems.append(elem)
            prot_res.append((chain, resseq))
        else:
            lig_coords.append((x, y, z))
            lig_elems.append(elem)
    if not prot_coords or not lig_coords:
        return {"ok": False}
    P_xyz = np.asarray(prot_coords, dtype=np.float64)
    L_xyz = np.asarray(lig_coords, dtype=np.float64)
    # Pairwise distances [n_prot, n_lig]
    diff = P_xyz[:, None, :] - L_xyz[None, :, :]
    dist = np.sqrt(np.sum(diff * diff, axis=-1))
    min_d = float(dist.min())
    clashes = int((dist < 2.0).sum())
    contact_mask = dist < 4.0
    contact_prot_idx = np.where(contact_mask.any(axis=1))[0]
    n_res_contact = len({prot_res[i] for i in contact_prot_idx})
    n_heavy_contacts = int(contact_mask.sum())

    polar_set = {"N", "O", "F", "S"}
    p_polar = np.array([e in polar_set for e in prot_elems])
    l_polar = np.array([e in polar_set for e in lig_elems])
    polar_mask = (dist < 3.5) & (p_polar[:, None] & l_polar[None, :])
    n_polar_contacts = int(polar_mask.sum())
    n_polar_res = len({prot_res[i] for i in np.where(polar_mask.any(axis=1))[0]})

    p_c = np.array([e == "C" for e in prot_elems])
    l_c = np.array([e == "C" for e in lig_elems])
    hydro_mask = (dist < 4.2) & (p_c[:, None] & l_c[None, :])
    n_hydro_contacts = int(hydro_mask.sum())

    return {
        "ok": True,
        "n_lig_heavy": int(len(lig_coords)),
        "min_dist_A": round(min_d, 3),
        "clashes_lt2A": clashes,
        "n_res_contact_4A": int(n_res_contact),
        "n_heavy_contacts_4A": n_heavy_contacts,
        "n_polar_contacts_3p5A": n_polar_contacts,
        "n_polar_residues_3p5A": int(n_polar_res),
        "n_hydrophobic_contacts_4p2A": n_hydro_contacts,
    }


def summarize_smiles_chem(smiles_list: list[str]) -> dict[str, float]:
    mws, logps, tpsas, hbds, hbas, aroms, qeds = [], [], [], [], [], [], []
    fps = []
    for smi in smiles_list:
        m = Chem.MolFromSmiles(smi)
        if m is None:
            continue
        mws.append(Descriptors.MolWt(m))
        logps.append(Descriptors.MolLogP(m))
        tpsas.append(Descriptors.TPSA(m))
        hbds.append(Descriptors.NumHDonors(m))
        hbas.append(Descriptors.NumHAcceptors(m))
        aroms.append(Descriptors.NumAromaticRings(m))
        qeds.append(QED.qed(m))
        fps.append(AllChem.GetMorganFingerprintAsBitVect(m, 2, nBits=1024))
    div = 0.0
    if len(fps) >= 2:
        sims = []
        for i in range(len(fps)):
            sims.extend(DataStructs.BulkTanimotoSimilarity(fps[i], fps[i + 1 :]))
        div = 1.0 - float(np.mean(sims))
    return {
        "n": len(mws),
        "MW": round(float(np.mean(mws)), 1) if mws else 0.0,
        "LogP": round(float(np.mean(logps)), 2) if logps else 0.0,
        "TPSA": round(float(np.mean(tpsas)), 1) if tpsas else 0.0,
        "HBD": round(float(np.mean(hbds)), 2) if hbds else 0.0,
        "HBA": round(float(np.mean(hbas)), 2) if hbas else 0.0,
        "AromRings": round(float(np.mean(aroms)), 2) if aroms else 0.0,
        "QED": round(float(np.mean(qeds)), 3) if qeds else 0.0,
        "tanimoto_div": round(div, 3),
    }


def run_part_a_cross_protein(heads: CPUFrozenBoltzHeads, Z_50k: torch.Tensor) -> dict[str, Any]:
    t0 = time.time()
    # Load all 7 anchor banks and intersect bank_idx
    banks = {}
    bidx_sets = []
    for target, _trunks_pt, anchors_dir in TARGETS:
        b = load_ready_anchors(anchors_dir, max_anchors=1500)
        banks[target] = b
        bidx_sets.append(set(b["bank_idx"].tolist()))
    common_bidx = sorted(set.intersection(*bidx_sets))
    N = len(common_bidx)
    print(f"[PART A] Shared anchors across all 7 proteins: N={N}", flush=True)

    t_names = [t[0] for t in TARGETS]
    Z_shared = Z_50k[common_bidx].float()
    # Shared SMILES (verify identical across all 7)
    b0 = banks[t_names[0]]
    map0 = {int(bi): i for i, bi in enumerate(b0["bank_idx"].tolist())}
    shared_smiles = [b0["smiles"][map0[bi]] for bi in common_bidx]
    X_pc12, _ = compute_physchem_12(shared_smiles)
    W_pc2z, _, _ = fit_primal_ridge_loocv(X_pc12, Z_shared)
    Q_z_pc, _ = torch.linalg.qr(W_pc2z.double().T)  # [256, 12]

    # Precompute shared Z local neighbors
    Z_n = F.normalize(Z_shared.double(), dim=1)
    cos_ZZ = Z_n @ Z_n.T
    cos_ZZ.fill_diagonal_(-2.0)
    nn_loc = torch.topk(cos_ZZ, k=15, dim=1).indices

    fold = make_folds(N, k=5, seed=7)
    rng = np.random.default_rng(42)
    sel_120 = rng.choice(N, size=min(120, N), replace=False).tolist()
    nn_sel = nn_loc[sel_120]

    dZ_bal: dict[str, torch.Tensor] = {}
    dZ_int: dict[str, torch.Tensor] = {}
    dZ_bal_orth2d: dict[str, torch.Tensor] = {}
    J_bal_map: dict[str, np.ndarray] = {}
    ip_map: dict[str, np.ndarray] = {}

    for target in t_names:
        b = banks[target]
        bmap = {int(bi): i for i, bi in enumerate(b["bank_idx"].tolist())}
        idx_t = torch.tensor([bmap[bi] for bi in common_bidx], dtype=torch.long)
        G_views = [
            b["z_conf_pl"][idx_t].reshape(N, -1).float(),
            b["z_conf_lp"][idx_t].reshape(N, -1).float(),
            b["s_conf_lig"][idx_t].reshape(N, -1).float(),
            b["g1_pre"][idx_t].reshape(N, -1).float(),
            b["g2_pre"][idx_t].reshape(N, -1).float(),
        ]
        P = int(b["z_conf_pl"].shape[1])
        g_dims = [int(v.shape[1]) for v in G_views]
        G_cat = torch.cat(G_views, dim=1)
        scores = [b["scores"][int(i)] for i in idx_t.tolist()]
        mw_l = [float(s.get("mw", 380.0)) for s in scores]
        nlig_l = [int(b["n_lig_tokens"][int(i)].item()) for i in idx_t.tolist()]
        aff_v = np.array([float(s["aff_val"]) for s in scores], dtype=np.float64)
        c_aff = float(np.percentile(-aff_v, 85))
        ip_map[target] = np.array([float(s["pkt_ipsae"]) for s in scores], dtype=np.float64)

        gG_bal, inf_bal = compute_readout_grads(heads, G_cat, g_dims, P, mw_l, nlig_l, "balanced", c_aff)
        gG_int, _ = compute_readout_grads(heads, G_cat, g_dims, P, mw_l, nlig_l, "interface", c_aff)
        J_bal_map[target] = inf_bal["L_head"]

        dz_b = torch.zeros_like(Z_shared)
        dz_i = torch.zeros_like(Z_shared)
        for fi in range(5):
            tr = torch.tensor(np.where(fold != fi)[0])
            va = torch.tensor(np.where(fold == fi)[0])
            W_1h, _, _ = fit_blockwise_rawdual(Z_shared[tr], [gv[tr] for gv in G_views], use_primal=True)
            dz_b[va] = gG_bal[va] @ W_1h.T
            dz_i[va] = gG_int[va] @ W_1h.T
        dZ_bal[target] = dz_b
        dZ_int[target] = dz_i
        dZ_bal_orth2d[target] = (dz_b.double() - (dz_b.double() @ Q_z_pc) @ Q_z_pc.T).float()
        print(f"  [PART A] Fitted 5-fold OOF 1hZ for {target}", flush=True)

    # Compute 7x7 matrices
    cos_raw_mat = {}
    cos_orth2d_mat = {}
    transfer_J_sp = {}
    transfer_J_lift = {}
    transfer_ip_sp = {}
    transfer_ip_lift = {}

    for p in t_names:
        cos_raw_mat[p], cos_orth2d_mat[p] = {}, {}
        transfer_J_sp[p], transfer_J_lift[p] = {}, {}
        transfer_ip_sp[p], transfer_ip_lift[p] = {}, {}
        for q in t_names:
            c_raw = float(F.cosine_similarity(dZ_bal[p][sel_120], dZ_bal[q][sel_120], dim=1).mean().item())
            c_o2d = float(F.cosine_similarity(dZ_bal_orth2d[p][sel_120], dZ_bal_orth2d[q][sel_120], dim=1).mean().item())
            cos_raw_mat[p][q] = round(c_raw, 4)
            cos_orth2d_mat[p][q] = round(c_o2d, 4)

            al_J = eval_dz_alignment(dZ_bal[p][sel_120], sel_120, Z_shared, J_bal_map[q], nn_sel)
            al_ip = eval_dz_alignment(dZ_int[p][sel_120], sel_120, Z_shared, ip_map[q], nn_sel)
            transfer_J_sp[p][q] = al_J["dir_spearman"]
            transfer_J_lift[p][q] = al_J["lift_all"]
            transfer_ip_sp[p][q] = al_ip["dir_spearman"]
            transfer_ip_lift[p][q] = al_ip["lift_all"]

    # Summary diagonal vs off-diagonal
    diag_J_sp = [transfer_J_sp[p][p] for p in t_names]
    off_J_sp = [transfer_J_sp[p][q] for p in t_names for q in t_names if p != q]
    diag_ip_sp = [transfer_ip_sp[p][p] for p in t_names]
    off_ip_sp = [transfer_ip_sp[p][q] for p in t_names for q in t_names if p != q]
    off_cos_raw = [cos_raw_mat[p][q] for p in t_names for q in t_names if p != q]
    off_cos_o2d = [cos_orth2d_mat[p][q] for p in t_names for q in t_names if p != q]

    return {
        "n_shared_anchors": N,
        "targets": t_names,
        "summary": {
            "mean_offdiag_grad_cos_raw": round(float(np.mean(off_cos_raw)), 4),
            "mean_offdiag_grad_cos_orth2d": round(float(np.mean(off_cos_o2d)), 4),
            "J_bal_diag_spearman_mean": round(float(np.mean(diag_J_sp)), 4),
            "J_bal_offdiag_spearman_mean": round(float(np.mean(off_J_sp)), 4),
            "J_bal_specificity_margin": round(float(np.mean(diag_J_sp) - np.mean(off_J_sp)), 4),
            "ipsae_diag_spearman_mean": round(float(np.mean(diag_ip_sp)), 4),
            "ipsae_offdiag_spearman_mean": round(float(np.mean(off_ip_sp)), 4),
            "ipsae_specificity_margin": round(float(np.mean(diag_ip_sp) - np.mean(off_ip_sp)), 4),
            "own_protein_wins_J_bal": f"{sum(transfer_J_sp[q][q] > max(transfer_J_sp[p][q] for p in t_names if p != q) for q in t_names)}/{len(t_names)}",
            "own_protein_wins_ipsae": f"{sum(transfer_ip_sp[q][q] > max(transfer_ip_sp[p][q] for p in t_names if p != q) for q in t_names)}/{len(t_names)}",
        },
        "grad_cos_raw": cos_raw_mat,
        "grad_cos_orth2d": cos_orth2d_mat,
        "transfer_J_bal_spearman": transfer_J_sp,
        "transfer_J_bal_lift": transfer_J_lift,
        "transfer_ipsae_spearman": transfer_ip_sp,
        "transfer_ipsae_lift": transfer_ip_lift,
        "anchor_background_chem": summarize_smiles_chem(shared_smiles),
        "elapsed_sec": round(float(time.time() - t0), 1),
    }


def run_part_b_3d_inspection() -> dict[str, Any]:
    """Inspect real folded 3D PDBs & chemical profiles of completed 1hZ vs raw2hZ runs."""
    import hashlib
    run_dirs = [
        "results_m2lab_m2_21er_s0_cddd_1hz_raw2hz_r17",
        "results_m2lab_m2_21er_s0_lolbo_1hz_raw2hz_r17",
        "results_m2lab_m2_9tht_s0_1hz_raw2hz_r17",
        "results_m2lab_m2_36en_s0_filt_soft20_r17",
        "results_m2lab_m2_36en_s0_ctrl_rand620_r17",
    ]
    out = {}
    for rname in run_dirs:
        rdir = PILOT_ROOT / rname
        if not rdir.exists():
            continue
        panels = sorted(rdir.glob("m2lab_panel_*.json"))
        poses = sorted(rdir.glob("pose_pb75_mmff_*.json"))
        pdir = rdir / "pose_pdbs"
        entry: dict[str, Any] = {"arms": {}}
        if poses:
            rows = json.loads(poses[0].read_text()).get("rows", [])
        elif panels:
            d = json.loads(panels[0].read_text())
            rows = d if isinstance(d, list) else d.get("rows", d.get("entries", []))
        else:
            continue

        arm_rows: dict[str, list[dict[str, Any]]] = {}
        for row in rows:
            arm = str(row.get("arm", ""))
            if arm.endswith("_atR8") or not arm:
                continue
            arm_rows.setdefault(arm, []).append(row)

        for arm, rlist in arm_rows.items():
            smis = [str(r.get("smiles", "")) for r in rlist]
            arm_info: dict[str, Any] = {"chem": summarize_smiles_chem(smis)}
            # PoseBusters / strain diagnostics directly from pose rows
            if any("pb75_pass" in r for r in rlist):
                pb_fails = [
                    {
                        "name": r.get("name"),
                        "pb75_pass": r.get("pb75_pass"),
                        "n_pl_vdw75": r.get("n_pl_vdw75"),
                        "max_arom_plane_A": r.get("max_arom_plane_A"),
                        "mmff_strain_kcal": r.get("mmff_strain_kcal"),
                        "pkt_lig_cent_A": r.get("pkt_lig_cent_A"),
                        "bz_pkt_occ": r.get("bz_pkt_occ"),
                        "px_pkt_occ": r.get("px_pkt_occ"),
                    }
                    for r in rlist
                ]
                arm_info["pose_rows"] = pb_fails

            # Parse exact Boltz-2 3D PDBs via sha256(f"{target}:{smiles}")[:14]
            bz_contacts = []
            if pdir.exists():
                for r in rlist:
                    tgt = str(r.get("target", "")).lower()
                    smi = str(r.get("smiles", ""))
                    k = hashlib.sha256(f"{tgt}:{smi}".encode()).hexdigest()[:14]
                    pdb = pdir / f"{tgt}_{k}_bz_model_0.pdb"
                    if pdb.exists():
                        c = parse_pdb_contacts(pdb)
                        if c.get("ok"):
                            bz_contacts.append(c)
            if bz_contacts:
                arm_info["3d_bz"] = {
                    "n_pdbs": len(bz_contacts),
                    "mean_res_contact_4A": round(float(np.mean([x["n_res_contact_4A"] for x in bz_contacts])), 2),
                    "mean_heavy_contacts_4A": round(float(np.mean([x["n_heavy_contacts_4A"] for x in bz_contacts])), 1),
                    "mean_polar_contacts_3p5A": round(float(np.mean([x["n_polar_contacts_3p5A"] for x in bz_contacts])), 2),
                    "mean_polar_res_3p5A": round(float(np.mean([x["n_polar_residues_3p5A"] for x in bz_contacts])), 2),
                    "mean_hydro_contacts_4p2A": round(float(np.mean([x["n_hydrophobic_contacts_4p2A"] for x in bz_contacts])), 1),
                    "min_dist_A_mean": round(float(np.mean([x["min_dist_A"] for x in bz_contacts])), 2),
                    "total_clashes_lt2A": int(sum(x["clashes_lt2A"] for x in bz_contacts)),
                }
            entry["arms"][arm] = arm_info
        out[rname] = entry
    return out


def main() -> None:
    out_dir = PILOT_ROOT / "results_signal_anatomy_7p"
    out_dir.mkdir(parents=True, exist_ok=True)
    heads = CPUFrozenBoltzHeads()
    Z_50k = torch.load(APTS_ROOT / "data/coati_bank_50k/coati_unpaired_50k.pt", map_location="cpu", weights_only=False)["Z_50k"].float()
    part_a = run_part_a_cross_protein(heads, Z_50k)
    part_b = run_part_b_3d_inspection()
    out = {"part_a_cross_protein_7x7": part_a, "part_b_real_3d_pdbs": part_b}
    out_path = out_dir / "cross_protein_7x7_and_3d.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"Saved {out_path}", flush=True)
    print("SUMMARY:", json.dumps(part_a["summary"], indent=2), flush=True)


if __name__ == "__main__":
    main()

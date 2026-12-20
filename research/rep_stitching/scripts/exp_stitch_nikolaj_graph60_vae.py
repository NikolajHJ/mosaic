"""Benchmark stitching Protenix Base (+ Boltz-2 Trunk) into Nikolaj's new Graph60-near-252000.pt VAE.

Evaluates:
  1. Round-trip encode -> decode ceiling on Pilot 1 molecules (2,048 mols).
  2. Single-model Protenix Base (8 targets) & Multi-Model Protenix + Boltz-2 (4 targets)
     stitching accuracy (R@1, FVE, cos) and zero-gallery graph decoding (valid%, exact%,
     mean Tanimoto, aromatic ring %, QED), plus zero-oracle LC8 latent-consistency decoding.
"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, "/work3/s224177/stitching_mol_20261219")
sys.path.insert(0, "/work3/s224177/stitching_mol_20261219/pydeps")
sys.path.insert(0, "/work3/s224177/stitching_mol_20261219/scripts")

import numpy as np
import torch
import torch.nn.functional as F
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import QED, rdFingerprintGenerator

from ks import maps
from pilot1_multitarget_v3_eval import fit_rbf_pred
from pilot1_stitch_eval import stats_from_noise_cov
from pilot12_boltz2_multimodel_cpu import build_views, eval_pred

RDLogger.DisableLog("rdApp.*")
ROOT = Path("/work3/s224177/stitching_mol_20261219")

ATOM_SYMS = ["NO_ATOM", "C", "N", "O", "F", "P", "S", "Cl", "Br", "I"]
ATOM_NUMS = [0, 6, 7, 8, 9, 15, 16, 17, 35, 53]
NUM2IDX = {n: i for i, n in enumerate(ATOM_NUMS)}
CHARGES = [-2, -1, 0, 1, 2]
CHG2IDX = {c: i for i, c in enumerate(CHARGES)}
BOND_TYPES = [
    None,
    Chem.BondType.SINGLE,
    Chem.BondType.DOUBLE,
    Chem.BondType.TRIPLE,
    Chem.BondType.AROMATIC,
]
BOND2IDX = {
    Chem.BondType.SINGLE: 1,
    Chem.BondType.DOUBLE: 2,
    Chem.BondType.TRIPLE: 3,
    Chem.BondType.AROMATIC: 4,
}
MAX_NODES = 50


def smiles_to_graph60_tensors(smiles: str):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None or mol.GetNumAtoms() == 0 or mol.GetNumAtoms() > MAX_NODES or len(Chem.GetMolFrags(mol)) != 1:
        return None
    Chem.RemoveStereochemistry(mol)
    can = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=False)
    m = Chem.MolFromSmiles(can)
    if m is None or m.GetNumAtoms() > MAX_NODES:
        return None
    atoms = torch.zeros(MAX_NODES, dtype=torch.long)
    charges = torch.full((MAX_NODES,), CHG2IDX[0], dtype=torch.long)
    bonds = torch.zeros((MAX_NODES, MAX_NODES), dtype=torch.long)
    for a in m.GetAtoms():
        anum = a.GetAtomicNum()
        chg = a.GetFormalCharge()
        if anum not in NUM2IDX or chg not in CHG2IDX:
            return None
        idx = a.GetIdx()
        atoms[idx] = NUM2IDX[anum]
        charges[idx] = CHG2IDX[chg]
    for b in m.GetBonds():
        bt = b.GetBondType()
        if bt not in BOND2IDX:
            return None
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        bonds[i, j] = bonds[j, i] = BOND2IDX[bt]
    return atoms, charges, bonds, can


def graph60_logits_to_smiles(atom_logits: torch.Tensor, charge_logits: torch.Tensor, bond_logits: torch.Tensor):
    """Exact argmax decoding per Nikolaj's metadata.json (no postprocessing; also report largest fragment if disconnected)."""
    a_idx = atom_logits.argmax(dim=-1).tolist()
    c_idx = charge_logits.argmax(dim=-1).tolist()
    # Symmetrize bond logits cleanly before argmax
    b_sym = 0.5 * (bond_logits + bond_logits.transpose(0, 1))
    b_idx = b_sym.argmax(dim=-1).tolist()

    present = [i for i, ai in enumerate(a_idx) if ai != 0]
    if not present:
        return None, None
    rw = Chem.RWMol()
    slot2new = {}
    for slot in present:
        atom = Chem.Atom(ATOM_NUMS[a_idx[slot]])
        atom.SetFormalCharge(CHARGES[c_idx[slot]])
        slot2new[slot] = rw.AddAtom(atom)
    for ii in range(len(present)):
        si = present[ii]
        for jj in range(ii + 1, len(present)):
            sj = present[jj]
            bt = BOND_TYPES[b_idx[si][sj]]
            if bt is not None:
                rw.AddBond(slot2new[si], slot2new[sj], bt)
    mol = rw.GetMol()
    try:
        Chem.SanitizeMol(mol)
        full_smi = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=False)
        frags = Chem.GetMolFrags(mol, asMols=True, sanitizeFrags=True)
        if len(frags) == 1:
            return full_smi, full_smi
        largest = max(frags, key=lambda x: x.GetNumHeavyAtoms())
        return full_smi, Chem.MolToSmiles(largest, canonical=True, isomericSmiles=False)
    except Exception:
        return None, None


def has_aromatic_ring(mol) -> bool:
    if mol is None:
        return False
    ri = mol.GetRingInfo()
    for ring in ri.AtomRings():
        if all(mol.GetAtomWithIdx(idx).GetIsAromatic() for idx in ring):
            return True
    return False


def eval_decoded_list(pred_smis, gt_smis, mfg):
    n = len(gt_smis)
    valid, connected, exact, arom = 0, 0, 0, 0
    tans, qeds = [], []
    for ps, gs in zip(pred_smis, gt_smis):
        gm = Chem.MolFromSmiles(gs)
        gcan = Chem.MolToSmiles(gm, canonical=True, isomericSmiles=False) if gm else gs
        if ps is None:
            tans.append(0.0)
            continue
        pm = Chem.MolFromSmiles(ps)
        if pm is None or pm.GetNumHeavyAtoms() == 0:
            tans.append(0.0)
            continue
        valid += 1
        if len(Chem.GetMolFrags(pm)) == 1:
            connected += 1
        pcan = Chem.MolToSmiles(pm, canonical=True, isomericSmiles=False)
        if pcan == gcan:
            exact += 1
        if has_aromatic_ring(pm):
            arom += 1
        tans.append(float(DataStructs.TanimotoSimilarity(mfg.GetFingerprint(pm), mfg.GetFingerprint(gm))))
        try:
            qeds.append(float(QED.qed(pm)))
        except Exception:
            pass
    return {
        "n": n,
        "valid_pct": round(100.0 * valid / max(1, n), 2),
        "connected_pct": round(100.0 * connected / max(1, n), 2),
        "exact_n": exact,
        "exact_pct": round(100.0 * exact / max(1, n), 2),
        "dec_tan_mean": round(float(np.mean(tans)), 4),
        "dec_tan_valid_mean": round(float(np.mean([t for t, ps in zip(tans, pred_smis) if ps is not None])), 4) if valid else 0.0,
        "arom_ring_pct": round(100.0 * arom / max(1, valid), 2),
        "qed_mean": round(float(np.mean(qeds)), 3) if qeds else 0.0,
    }


def decode_batch_graph60(model, Z: torch.Tensor, batch_size: int = 128):
    full_smis, frag_smis = [], []
    with torch.no_grad():
        for i in range(0, len(Z), batch_size):
            a_log, c_log, b_log = model.decode(Z[i : i + batch_size].float())
            for k in range(len(a_log)):
                fs, ls = graph60_logits_to_smiles(a_log[k], c_log[k], b_log[k])
                full_smis.append(fs)
                frag_smis.append(ls)
    return full_smis, frag_smis


def eval_lc8_graph60(model, Z_hat: torch.Tensor, gt_smis, mfg, n_sub: int = 128, sigma: float = 0.25):
    """Zero-oracle LC8: decode Z_hat + 8 noisy perturbations, re-encode valid candidates, pick nearest to Z_hat."""
    gen = torch.Generator().manual_seed(17)
    chosen = []
    for i in range(min(n_sub, len(gt_smis))):
        zi = Z_hat[i : i + 1].float()
        noise = torch.randn((8, zi.shape[1]), generator=gen) * sigma
        Z_try = torch.cat([zi, zi + noise], dim=0)
        with torch.no_grad():
            a_log, c_log, b_log = model.decode(Z_try)
        cands = []
        for k in range(len(Z_try)):
            _, ls = graph60_logits_to_smiles(a_log[k], c_log[k], b_log[k])
            if ls is not None:
                cands.append(ls)
        cands = list(dict.fromkeys(cands))
        if not cands:
            chosen.append(None)
        elif len(cands) == 1:
            chosen.append(cands[0])
        else:
            As, Cs, Bs, vcs = [], [], [], []
            for cs in cands:
                enc_in = smiles_to_graph60_tensors(cs)
                if enc_in is not None:
                    As.append(enc_in[0]); Cs.append(enc_in[1]); Bs.append(enc_in[2]); vcs.append(cs)
            if vcs:
                with torch.no_grad():
                    mu_c, _ = model.encode(torch.stack(As), torch.stack(Cs), torch.stack(Bs))
                d = torch.cdist(mu_c.float(), zi).squeeze(1)
                chosen.append(vcs[int(torch.argmin(d).item())])
            else:
                chosen.append(cands[0])
    res = eval_decoded_list(chosen, gt_smis[: len(chosen)], mfg)
    return {f"lc8_{k}": v for k, v in res.items()}


def main():
    t0 = time.time()
    torch.set_num_threads(8)
    mols = json.loads((ROOT / "data/pilot1_molecules.json").read_text())
    n_mols = len(mols)
    mfg = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)

    model = torch.jit.load(str(ROOT / "models/graph60-near-252000.pt"), map_location="cpu").eval()
    print("Loaded Nikolaj Graph60-near-252000.pt", flush=True)

    # Encode all Pilot 1 molecules
    A_list, C_list, B_list, valid_mask, can_smis = [], [], [], np.zeros(n_mols, dtype=bool), []
    gt_arom_count = 0
    for i, m in enumerate(mols):
        gm = Chem.MolFromSmiles(m["smiles"])
        if has_aromatic_ring(gm):
            gt_arom_count += 1
        t = smiles_to_graph60_tensors(m["smiles"])
        if t is not None:
            valid_mask[i] = True
            A_list.append(t[0]); C_list.append(t[1]); B_list.append(t[2]); can_smis.append(t[3])
        else:
            A_list.append(torch.zeros(MAX_NODES, dtype=torch.long))
            C_list.append(torch.full((MAX_NODES,), CHG2IDX[0], dtype=torch.long))
            B_list.append(torch.zeros((MAX_NODES, MAX_NODES), dtype=torch.long))
            can_smis.append(m["smiles"])

    A_all = torch.stack(A_list)
    C_all = torch.stack(C_list)
    B_all = torch.stack(B_list)
    zs = []
    with torch.no_grad():
        for i in range(0, n_mols, 128):
            mu, _ = model.encode(A_all[i : i + 128], C_all[i : i + 128], B_all[i : i + 128])
            zs.append(mu.float())
    Y_all = torch.cat(zs, dim=0)
    print(f"Encoded {int(valid_mask.sum())}/{n_mols} Pilot 1 mols (z_dim={Y_all.shape[1]}, norm={Y_all[valid_mask].norm(dim=1).mean().item():.3f}, GT arom={100*gt_arom_count/n_mols:.1f}%)", flush=True)

    # Round-trip ceiling on the 512 unseen test mols (indices 1536..2047)
    te_rt_idx = [i for i in range(1536, n_mols) if valid_mask[i]]
    rt_full, rt_frag = decode_batch_graph60(model, Y_all[te_rt_idx])
    rt_gt = [can_smis[i] for i in te_rt_idx]
    rt_metrics = {
        "encodable_all": int(valid_mask.sum()),
        "encodable_test": len(te_rt_idx),
        "gt_arom_ring_pct": round(100.0 * gt_arom_count / n_mols, 2),
        "full_graph": eval_decoded_list(rt_full, rt_gt, mfg),
        "largest_frag": eval_decoded_list(rt_frag, rt_gt, mfg),
    }
    print(f"[ROUND-TRIP CEILING (n={len(te_rt_idx)})] valid={rt_metrics['largest_frag']['valid_pct']}% exact={rt_metrics['largest_frag']['exact_pct']}% tan={rt_metrics['largest_frag']['dec_tan_mean']:.4f} arom={rt_metrics['largest_frag']['arom_ring_pct']}%", flush=True)

    targets = ["brd4", "2p15", "3zme", "2iok", "3a2i", "2v3d", "5l2m", "4zzn"]
    results = {}
    for tgt in targets:
        px_p = ROOT / f"data/protenix_base_{tgt}_main.npz"
        px_n2_p = ROOT / f"data/protenix_base_{tgt}_noise2.npz"
        if not px_p.exists():
            continue
        px_main = np.load(px_p)
        px_n2 = np.load(px_n2_p)
        bz_p = ROOT / f"data/boltz2_{tgt}_main.npz"
        bz_n2_p = ROOT / f"data/boltz2_{tgt}_noise2.npz"
        has_bz = bz_p.exists() and bz_n2_p.exists()

        ok = px_main["ok"][:n_mols].copy() & valid_mask
        if has_bz:
            bz_main = np.load(bz_p)
            bz_n2 = np.load(bz_n2_p)
            if int(bz_main["ok"][:n_mols].sum()) >= 2000:
                ok = ok & bz_main["ok"][:n_mols]
            else:
                has_bz = False

        tr_idx = np.array([i for i in range(1536) if ok[i]])
        te_idx = np.array([i for i in range(1536, n_mols) if ok[i]])
        gt_smis = [can_smis[i] for i in te_idx]
        mu_t = Y_all[tr_idx].mean(0, keepdim=True)

        X_px, X_px1, X_px2, _ = build_views(px_main, px_n2, n_mols, tr_idx, ok)
        st_px = stats_from_noise_cov(X_px[tr_idx], X_px1, X_px2, eta=0.85)
        W_px, _ = st_px.whitener(0.10)
        Z_px = F.normalize(((X_px.to(maps.DT) - st_px.mu) @ W_px).float(), dim=1)

        # Single-model Protenix Base (exact-LOO NW-Ridge + RBF 50/50 AND norm-matched check)
        M_px = maps.fit_ridge(Z_px[tr_idx], Y_all[tr_idx])
        Yh_px = 0.5 * M_px(Z_px[te_idx]).float() + 0.5 * fit_rbf_pred(Z_px[tr_idx], Y_all[tr_idx], Z_px[te_idx])
        m_px = eval_pred(Yh_px, Y_all[te_idx], mu_t)
        _, frag_px = decode_batch_graph60(model, Yh_px)
        d_px = eval_decoded_list(frag_px, gt_smis, mfg)
        lc_px = eval_lc8_graph60(model, Yh_px, gt_smis, mfg, n_sub=128)

        # Also check norm-rescaled decode (restoring mean target norm to combat Ridge shrinkage!)
        target_norm = Y_all[tr_idx].norm(dim=1).mean()
        Yh_px_rn = Yh_px * (target_norm / (Yh_px.norm(dim=1, keepdim=True) + 1e-8))
        _, frag_px_rn = decode_batch_graph60(model, Yh_px_rn)
        d_px_rn = eval_decoded_list(frag_px_rn, gt_smis, mfg)

        tgt_res = {
            "n_train": len(tr_idx),
            "n_test": len(te_idx),
            "has_boltz2_trunk": has_bz,
            "px_champ": {**m_px, **d_px, **lc_px},
            "px_champ_norm_rescaled": d_px_rn,
        }
        print(
            f"[{tgt.upper():4s} | Graph60 | PX] R@1={m_px['r1']:6.2f}% FVE={m_px['fve']:+.4f} "
            f"| valid={d_px['valid_pct']:5.1f}% DecTan={d_px['dec_tan_mean']:.4f} (LC8={lc_px['lc8_dec_tan_mean']:.4f}, NormSc={d_px_rn['dec_tan_mean']:.4f}) "
            f"Exact={d_px['exact_n']}/{len(te_idx)} Arom={d_px['arom_ring_pct']:.1f}%",
            flush=True,
        )

        if has_bz:
            X_bz, X_bz1, X_bz2, _ = build_views(bz_main, bz_n2, n_mols, tr_idx, ok)
            st_bz = stats_from_noise_cov(X_bz[tr_idx], X_bz1, X_bz2, eta=1.00)
            W_bz, _ = st_bz.whitener(0.10)
            Z_bz = F.normalize(((X_bz.to(maps.DT) - st_bz.mu) @ W_bz).float(), dim=1)
            U_mm = torch.cat([Z_px, Z_bz], dim=1)
            M_br = maps.BlockRidge([Z_px[tr_idx], Z_bz[tr_idx]], Y_all[tr_idx], rescale=False)
            Yh_mm = 0.5 * M_br([Z_px[te_idx], Z_bz[te_idx]]).float() + 0.5 * fit_rbf_pred(U_mm[tr_idx], Y_all[tr_idx], U_mm[te_idx])
            m_mm = eval_pred(Yh_mm, Y_all[te_idx], mu_t)
            _, frag_mm = decode_batch_graph60(model, Yh_mm)
            d_mm = eval_decoded_list(frag_mm, gt_smis, mfg)
            lc_mm = eval_lc8_graph60(model, Yh_mm, gt_smis, mfg, n_sub=128)
            Yh_mm_rn = Yh_mm * (target_norm / (Yh_mm.norm(dim=1, keepdim=True) + 1e-8))
            _, frag_mm_rn = decode_batch_graph60(model, Yh_mm_rn)
            d_mm_rn = eval_decoded_list(frag_mm_rn, gt_smis, mfg)
            tgt_res["mm_champ"] = {**m_mm, **d_mm, **lc_mm}
            tgt_res["mm_champ_norm_rescaled"] = d_mm_rn
            print(
                f"[{tgt.upper():4s} | Graph60 | MM] R@1={m_mm['r1']:6.2f}% FVE={m_mm['fve']:+.4f} "
                f"| valid={d_mm['valid_pct']:5.1f}% DecTan={d_mm['dec_tan_mean']:.4f} (LC8={lc_mm['lc8_dec_tan_mean']:.4f}, NormSc={d_mm_rn['dec_tan_mean']:.4f}) "
                f"Exact={d_mm['exact_n']}/{len(te_idx)} Arom={d_mm['arom_ring_pct']:.1f}%",
                flush=True,
            )
        results[tgt] = tgt_res

    out_p = ROOT / "results/exp_stitch_nikolaj_graph60_vae.json"
    out_p.write_text(json.dumps({
        "model": "graph60-near-252000.pt",
        "elapsed_s": round(time.time() - t0, 1),
        "round_trip_ceiling": rt_metrics,
        "targets": results,
    }, indent=2) + "\n")
    print(f"Saved {out_p} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()

"""Frontier A — Causal w_CNN Calibration Ablation on 4ZZN & 3ZME (COATI_R3v2_MedChemClean):
Directly tests the causal hypothesis explaining why R3 regressed on 4ZZN (+1.182 vs R2's -0.387):
R3's ranking formula used heavy heuristic weights (+1.6*CNN + 1.6*QED) that overwhelmed the
Boltz-2 Dual-Kernel GP predictions on 4ZZN (pulling selection toward small high-CNN thiophenes).

Strictly controlled within-pool ablation on BOTH 4ZZN and 3ZME:
  - Uses our expanded Boltz-2 bank (R0/R1/R2/R3/Single6/MultiStart/Selectivity4x4/N256, N~420-520/target).
  - Runs the EXACT SAME Dual-Kernel (RBF + Matern-5/2) GP latent ascent in frozen COATI 142M
    with 100% PAINS+Brenk-free lead-like decoding (MW <= 440, QED >= 0.55, SA <= 3.6).
  - From the EXACT SAME decoded unseen candidate pool, selects 3 controlled arms (5 unique mols each, Tanimoto < 0.72):
      1. R3v2_GPOnly_wCNN00 : Pure Boltz-2 Dual-GP dominant (2.8*pa + 1.4*pi + 1.1*pp - 0.12*v + 0.0*CNN + 0.35*QED - 0.20*SA)
      2. R3v2_CalibCNN_w04  : Calibrated mild GNINA CNN    (2.8*pa + 1.4*pi + 1.1*pp - 0.12*v + 0.4*CNN + 0.35*QED - 0.20*SA)
      3. R3v2_HeavyCNN_w16  : R3 heavy heuristic control   (1.65*pa + 1.10*pi + 0.90*pp - 0.25*v + 1.6*CNN + 1.6*QED - 0.30*SA)
  - Emits data/boltz_panel_r3v2_cnn_ablation_{4zzn,3zme}.json (15 mols/target = 30 total) for real Boltz-2 head-to-head!
"""
import argparse, json, sys, time, types
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, "/work3/s224177/stitching_mol_20261219")
sys.path.insert(0, "/work3/s224177/stitching_mol_20261219/pydeps")
sys.path.insert(0, "/work3/s224177/stitching_mol_20261219/scripts")
sys.path.insert(0, "/work3/s224177/stitching_mol_20261219/external/coati/COATI")

s3_mod = types.ModuleType("coati.common.s3")
s3_mod.cache_read = lambda path, mode="rb": open(path, mode)
sys.modules["coati.common.s3"] = s3_mod

import numpy as np, torch
import torch.nn.functional as F
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import Descriptors, QED, rdFingerprintGenerator
from rdkit.Contrib.SA_Score import sascorer

from coati.generative.coati_purifications import embed_smiles_batch
from coati.models.io.coati import load_e3gnn_smiles_clip_e2e
from dock_pilot1_vina import dock_one
from exp_coati_r2_medchem_clean import build_cats, encode_coati_safe, decode_coati_clean
from exp_coati_r3_medchem_clean import DifferentiableMatern52GP
from ks import maps
from pilot1_stitch_eval import stats_from_noise_cov
from pilot12_boltz2_multimodel_cpu import build_views
from pilot4_boltz2_guided_embed_opt import DifferentiableRBFGP

RDLogger.DisableLog("rdApp.*")
ROOT = Path("/work3/s224177/stitching_mol_20261219")


def is_leadlike_v2(mol, pcat, bcat):
    if mol is None: return False
    if pcat.HasMatch(mol) or bcat.HasMatch(mol): return False
    if not (18 <= mol.GetNumHeavyAtoms() <= 34): return False
    if float(Descriptors.MolWt(mol)) > 445.0: return False
    if float(QED.qed(mol)) < 0.55: return False
    if float(sascorer.calculateScore(mol)) > 3.6: return False
    return True


def collect_expanded_bank(target: str):
    """Collect ALL real Boltz-2 evaluations for `target` across every completed result file,
    STRICTLY excluding every co-crystallized reference / cognate ligand by arm, label, AND canonical SMILES.
    """
    RES = ROOT / "results"
    # First pass: collect canonical SMILES of EVERY crystal/ref/cognate row across all files so it can NEVER enter!
    crystal_smis = set()
    for p in sorted(RES.glob("*.json")):
        if "multiseed" in p.name or "summary" in p.name or "ablation" in p.name or "scaling" in p.name:
            continue
        try:
            data = json.loads(p.read_text())
        except Exception:
            continue
        if isinstance(data, dict):
            data = data.get("rows", data.get("results", []))
        if not isinstance(data, list):
            continue
        for r in data:
            if not isinstance(r, dict): continue
            arm_l = str(r.get("arm", "")).lower()
            lbl_l = str(r.get("label", "")).lower()
            if any(k in arm_l or k in lbl_l for k in ["cryst", "cognate", "ref_", "_ref", "jq1"]):
                s = r.get("smiles")
                if s:
                    m = Chem.MolFromSmiles(s)
                    if m is not None:
                        crystal_smis.add(Chem.MolToSmiles(m, canonical=True, isomericSmiles=False))

    bank = {}
    for p in sorted(RES.glob(f"*{target}*.json")):
        if "multiseed" in p.name or "summary" in p.name or "ablation" in p.name or "scaling" in p.name:
            continue
        try:
            data = json.loads(p.read_text())
        except Exception:
            continue
        if isinstance(data, dict):
            data = data.get("rows", data.get("results", []))
        if not isinstance(data, list):
            continue
        for r in data:
            if not isinstance(r, dict): continue
            arm_l = str(r.get("arm", "")).lower()
            lbl_l = str(r.get("label", "")).lower()
            if any(k in arm_l or k in lbl_l for k in ["cryst", "cognate", "ref_", "_ref", "jq1"]):
                continue
            if not (r.get("boltz_ok") or r.get("ok")): continue
            if r.get("aff_val") is None or r.get("ipsae") is None: continue
            s = r.get("smiles")
            if not s: continue
            m = Chem.MolFromSmiles(s)
            if m is None: continue
            can = Chem.MolToSmiles(m, canonical=True, isomericSmiles=False)
            if can in crystal_smis:
                continue
            if can not in bank:
                bank[can] = {
                    "smiles": can,
                    "ipsae": float(r["ipsae"]),
                    "aff_val": float(r["aff_val"]),
                    "aff_prob": float(r.get("aff_prob", 0.0)),
                    "g3": 1.0 if r.get("geom_clash_pass", True) else 0.0,
                }
    return list(bank.values())


def _dock_rescore(t_s):
    target, smi = t_s
    try:
        res = dock_one((0, smi, target, "rescore"))
        return smi, res
    except Exception:
        return smi, {}


def run_ablation(target, enc, tok, mols, Y_anc_all, valid_anc, all_anc_smis, clean_anc_y, pcat, bcat):
    t0 = time.time()
    n_mols = len(mols)
    mfg = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)

    bank = collect_expanded_bank(target)
    b_smis = [r["smiles"] for r in bank]
    Z_bank, ok_b = encode_coati_safe(enc, tok, b_smis)
    bank = [r for r, o in zip(bank, ok_b) if o]
    Z_bank = Z_bank[ok_b]
    target_norm = float(Z_bank.norm(dim=1).mean().item())
    Z_bank_n = F.normalize(Z_bank, dim=1)

    y_ip = torch.tensor([r["ipsae"] for r in bank], dtype=torch.float32)
    y_av = torch.tensor([-r["aff_val"] for r in bank], dtype=torch.float32)
    y_pb = torch.tensor([r["aff_prob"] for r in bank], dtype=torch.float32)

    gp_av_rbf = DifferentiableRBFGP(Z_bank_n, y_av)
    gp_av_m52 = DifferentiableMatern52GP(Z_bank_n, y_av)
    gp_ip_rbf = DifferentiableRBFGP(Z_bank_n, y_ip)
    gp_ip_m52 = DifferentiableMatern52GP(Z_bank_n, y_ip)
    gp_pb_rbf = DifferentiableRBFGP(Z_bank_n, y_pb)
    gp_pb_m52 = DifferentiableMatern52GP(Z_bank_n, y_pb)

    anc_tr = np.where(valid_anc[:1536])[0]
    Z_anc_n = F.normalize(Y_anc_all[anc_tr], dim=1)
    gp_mc = DifferentiableRBFGP(Z_anc_n, torch.tensor(clean_anc_y[anc_tr], dtype=torch.float32))

    # Multi-model U-space Vina GP pulled back via inverse stitcher
    px_main = np.load(ROOT / f"data/protenix_base_{target}_main.npz")
    px_n2 = np.load(ROOT / f"data/protenix_base_{target}_noise2.npz")
    bz_main = np.load(ROOT / f"data/boltz2_{target}_main.npz")
    bz_n2 = np.load(ROOT / f"data/boltz2_{target}_noise2.npz")
    vina_rows = {r["idx"]: r for r in json.loads((ROOT / f"data/pilot1_vina_{target}.json").read_text())}
    ok = px_main["ok"][:n_mols].copy() & bz_main["ok"][:n_mols].copy() & valid_anc
    tr_idx = np.array([i for i in range(1536) if ok[i]])
    X_px, X_px1, X_px2, _ = build_views(px_main, px_n2, n_mols, tr_idx, ok)
    st_px = stats_from_noise_cov(X_px[tr_idx], X_px1, X_px2, eta=0.85)
    W_px, _ = st_px.whitener(0.10)
    Z_px = F.normalize(((X_px.to(maps.DT) - st_px.mu) @ W_px).float(), dim=1)
    d_px = Z_px.shape[1]
    X_bz, X_bz1, X_bz2, _ = build_views(bz_main, bz_n2, n_mols, tr_idx, ok)
    st_bz = stats_from_noise_cov(X_bz[tr_idx], X_bz1, X_bz2, eta=1.00)
    W_bz, _ = st_bz.whitener(0.10)
    Z_bz = F.normalize(((X_bz.to(maps.DT) - st_bz.mu) @ W_bz).float(), dim=1)
    U_tr = torch.cat([Z_px[tr_idx], Z_bz[tr_idx]], dim=1)
    v_tr = np.array([float(vina_rows[int(i)]["vina"]) if int(i) in vina_rows and vina_rows[int(i)].get("ok") else -6.0 for i in tr_idx])
    gp_v = DifferentiableRBFGP(U_tr, torch.tensor(-v_tr, dtype=torch.float32))
    M_inv = maps.fit_ridge(Y_anc_all[tr_idx], U_tr)
    mu_s_inv, L_inv, mu_t_inv = M_inv.mu_s.float(), M_inv.L.float(), M_inv.mu_t.float()

    print(
        f"[{target.upper()} R3v2-CNN-Ablation] Expanded Bank N={len(bank)} | "
        f"-AffV LOO(RBF={gp_av_rbf.loo_r2:+.3f}, M52={gp_av_m52.loo_r2:+.3f}) | "
        f"ipSAE(M52={gp_ip_m52.loo_r2:+.3f}) | pBind(M52={gp_pb_m52.loo_r2:+.3f})",
        flush=True,
    )

    exclude_smis = set(all_anc_smis[i] for i in tr_idx) | set(b_smis)

    # Seed from top clean 3D-pass hits weighted strongly by actual -AffVal + ipSAE + pBind
    mc_b = torch.tensor([1.0 if is_leadlike_v2(Chem.MolFromSmiles(r["smiles"]), pcat, bcat) else 0.0 for r in bank], dtype=torch.float32)
    g3_b = torch.tensor([r["g3"] for r in bank], dtype=torch.float32)
    comp = (
        1.8 * (y_av - y_av.mean()) / (y_av.std() + 1e-6)
        + 1.0 * (y_ip - y_ip.mean()) / (y_ip.std() + 1e-6)
        + 0.8 * (y_pb - y_pb.mean()) / (y_pb.std() + 1e-6)
        + 0.8 * mc_b + 0.6 * g3_b
    )
    top_idx = torch.topk(comp, min(40, len(bank))).indices

    torch.manual_seed(101)
    X = (Z_bank_n[top_idx] + 0.06 * torch.randn_like(Z_bank_n[top_idx])).clone().detach().float().requires_grad_(True)
    opt = torch.optim.Adam([X], lr=0.025)
    eye = torch.eye(len(X))
    for _ in range(110):
        opt.zero_grad()
        zn = F.normalize(X, dim=1)
        ma1, sa1 = gp_av_rbf.predict(zn); ma2, sa2 = gp_av_m52.predict(zn)
        mi1, si1 = gp_ip_rbf.predict(zn); mi2, si2 = gp_ip_m52.predict(zn)
        mp1, sp1 = gp_pb_rbf.predict(zn); mp2, sp2 = gp_pb_m52.predict(zn)
        mu_mc, _ = gp_mc.predict(zn)
        z_raw = zn * target_norm
        u_h = (z_raw - mu_s_inv) @ L_inv + mu_t_inv
        u_hn = torch.cat([F.normalize(u_h[:, :d_px], dim=1), F.normalize(u_h[:, d_px:], dim=1)], dim=1)
        mu_v, _ = gp_v.predict(u_hn)
        obj = (
            2.10 * (0.5 * (ma1 + ma2) + 0.20 * 0.5 * (sa1 + sa2))
            + 1.20 * (0.5 * (mi1 + mi2) + 0.20 * 0.5 * (si1 + si2))
            + 1.00 * (0.5 * (mp1 + mp2) + 0.15 * 0.5 * (sp1 + sp2))
            + 0.20 * mu_v + 1.0 * mu_mc
        )
        cos_b = (zn @ Z_bank_n.T).max(dim=1).values
        tr_pen = F.relu(0.64 - cos_b).pow(2).sum() * 14.0 + F.relu(cos_b - 0.96).pow(2).sum() * 16.0
        rep = F.relu(zn @ zn.T - eye - 0.80).pow(2).sum() * 6.0
        loss = -obj.sum() + tr_pen + rep
        loss.backward(); opt.step()
    Z_opt = (F.normalize(X.detach(), dim=1) * target_norm).float()

    import exp_coati_r2_medchem_clean as cmc
    cmc.is_medchem_clean = is_leadlike_v2
    clean_smis = decode_coati_clean(enc, tok, Z_opt, exclude_smis, pcat, bcat, n_stoch=28)
    print(f"[{target.upper()} R3v2] Decoded {len(clean_smis)} strictly unseen clean mols -> GNINA Vina+CNN rescore...", flush=True)

    dock_map = {}
    with ProcessPoolExecutor(max_workers=8) as ex:
        for smi, res in ex.map(_dock_rescore, [(target, s) for s in clean_smis]):
            if res and res.get("vina") is not None:
                dock_map[smi] = res

    # Score every decoded candidate with Dual-GP + GNINA once, then select 3 controlled arms from the SAME pool!
    pool = []
    for s in clean_smis:
        dk = dock_map.get(s)
        if not dk: continue
        m = Chem.MolFromSmiles(s)
        q = float(QED.qed(m)); sa = float(sascorer.calculateScore(m)); mw = float(Descriptors.MolWt(m))
        v = float(dk["vina"]); cs = float(dk.get("cnn_score") or 0.0); ca = float(dk.get("cnn_aff") or 0.0)
        with torch.no_grad():
            zc = F.normalize(embed_smiles_batch([s], enc, tok).float(), dim=1)
            pa = 0.5 * float(gp_av_rbf.predict(zc)[0].item() + gp_av_m52.predict(zc)[0].item())
            pi = 0.5 * float(gp_ip_rbf.predict(zc)[0].item() + gp_ip_m52.predict(zc)[0].item())
            pp = 0.5 * float(gp_pb_rbf.predict(zc)[0].item() + gp_pb_m52.predict(zc)[0].item())
        pool.append({
            "smiles": s, "vina": round(v, 3), "cnn_score": round(cs, 3), "cnn_aff": round(ca, 3),
            "qed": round(q, 3), "sa": round(sa, 2), "mw": round(mw, 1),
            "pains_free": True, "brenk_free": True, "pains_brenk_free": True,
            "pred_affv": round(-pa, 3), "pred_ipsae": round(pi, 3), "pred_pbind": round(pp, 3),
            "sc_w00": round(2.80 * pa + 1.40 * pi + 1.10 * pp - 0.12 * v + 0.00 * cs + 0.35 * q - 0.20 * sa, 3),
            "sc_w04": round(2.80 * pa + 1.40 * pi + 1.10 * pp - 0.12 * v + 0.40 * cs + 0.35 * q - 0.20 * sa, 3),
            "sc_w16": round(1.65 * pa + 1.10 * pi + 0.90 * pp - 0.25 * v + 1.60 * cs + 1.60 * q - 0.30 * sa, 3),
        })

    arm_defs = [
        ("R3v2_GPOnly_wCNN00", "sc_w00"),
        ("R3v2_CalibCNN_w04", "sc_w04"),
        ("R3v2_HeavyCNN_w16", "sc_w16"),
    ]
    panel = []
    for arm_name, sc_key in arm_defs:
        ordered = sorted(pool, key=lambda x: -x[sc_key])
        picked, pfps = [], []
        for c in ordered:
            fp = mfg.GetFingerprint(Chem.MolFromSmiles(c["smiles"]))
            if all(DataStructs.TanimotoSimilarity(fp, pf) < 0.72 for pf in pfps):
                row = dict(c)
                row["arm"] = arm_name
                row["rank_sc"] = c[sc_key]
                row["label"] = f"r3v2_{target}_{arm_name}_{len(picked)}"
                picked.append(row); pfps.append(fp)
            if len(picked) == 5: break
        panel.extend(picked)
        if picked:
            print(
                f"  [{target.upper()} {arm_name:18s}] n={len(picked)} | pred_AffV={np.mean([c['pred_affv'] for c in picked]):+.3f} "
                f"pred_ipSAE={np.mean([c['pred_ipsae'] for c in picked]):.3f} Vina={np.mean([c['vina'] for c in picked]):.2f} "
                f"CNN={np.mean([c['cnn_score'] for c in picked]):.3f} MW={np.mean([c['mw'] for c in picked]):.0f} QED={np.mean([c['qed'] for c in picked]):.3f}",
                flush=True,
            )

    out_p = ROOT / f"data/boltz_panel_r3v2_cnn_ablation_{target}.json"
    out_p.write_text(json.dumps(panel, indent=2) + "\n")
    print(f"SAVED {out_p} (n={len(panel)}) in {time.time()-t0:.1f}s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--targets", default="4zzn,3zme")
    args = ap.parse_args()
    torch.set_num_threads(8)
    pcat, bcat = build_cats()
    mols = json.loads((ROOT / "data/pilot1_molecules.json").read_text())
    all_smis = [Chem.MolToSmiles(Chem.MolFromSmiles(m["smiles"]), canonical=True, isomericSmiles=False) for m in mols]
    clean_anc_y = np.array([1.0 if is_leadlike_v2(Chem.MolFromSmiles(s), pcat, bcat) else 0.0 for s in all_smis], dtype=np.float32)
    enc, tok = load_e3gnn_smiles_clip_e2e(str(ROOT / "external/coati/grande_closed.pkl"), device="cpu")
    enc.eval()
    Y_anc, ok_anc = encode_coati_safe(enc, tok, all_smis)
    for tgt in args.targets.split(","):
        run_ablation(tgt.strip(), enc, tok, mols, Y_anc, ok_anc, all_smis, clean_anc_y, pcat, bcat)


if __name__ == "__main__":
    main()

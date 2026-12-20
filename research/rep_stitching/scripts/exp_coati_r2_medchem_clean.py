"""MedChem-Clean (100% RDKit PAINS-free + 100% Brenk-free + QED>=0.55 + MW<=450 + SA<=4.0)
Zero-Training Published COATI 142M Z-Space Pullback across ALL 6 standard-folding DBMol targets.
Adds a zero-oracle-cost MedChem-Clean GP (trained on the 1,536 anchors) into COATI Z-space
optimization + hard PAINS/Brenk/QED/MW/SA filter during LC24 decoding + GNINA Vina & CNN rescore!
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
from rdkit.Chem import Descriptors, FilterCatalog, QED, rdFingerprintGenerator
from rdkit.Contrib.SA_Score import sascorer

from coati.generative.coati_purifications import embed_smiles_batch
from coati.models.io.coati import load_e3gnn_smiles_clip_e2e
from dock_pilot1_vina import dock_one
from exp_coati_denovo_pilot import decode_coati_batch
from ks import maps
from pilot1_stitch_eval import stats_from_noise_cov
from pilot12_boltz2_multimodel_cpu import build_views
from pilot4_boltz2_guided_embed_opt import DifferentiableRBFGP

RDLogger.DisableLog("rdApp.*")
ROOT = Path("/work3/s224177/stitching_mol_20261219")


def build_cats():
    p = FilterCatalog.FilterCatalogParams(); p.AddCatalog(FilterCatalog.FilterCatalogParams.FilterCatalogs.PAINS)
    b = FilterCatalog.FilterCatalogParams(); b.AddCatalog(FilterCatalog.FilterCatalogParams.FilterCatalogs.BRENK)
    return FilterCatalog.FilterCatalog(p), FilterCatalog.FilterCatalog(b)


def is_medchem_clean(mol, pcat, bcat):
    if mol is None: return False
    if pcat.HasMatch(mol) or bcat.HasMatch(mol): return False
    ha = mol.GetNumHeavyAtoms()
    if not (18 <= ha <= 34): return False
    mw = float(Descriptors.MolWt(mol))
    if mw > 450.0: return False
    if float(QED.qed(mol)) < 0.55: return False
    if float(sascorer.calculateScore(mol)) > 4.0: return False
    return True


def _dock_rescore(t_s):
    target, smi = t_s
    try:
        res = dock_one((0, smi, target, "rescore"))
        return smi, res
    except Exception:
        return smi, {}


def collect_full_bank(target: str):
    RES = ROOT / "results"
    cands = [
        f"boltz2_{target}_seed64.json",
        f"boltz2_coati_denovo_{target}.json",
        f"boltz2_coati_r2_{target}.json",
        f"boltz2_flow_coati_{target}.json",
        f"boltz2_nf4_{target}.json",
        f"boltz2_nwfix_{target}.json",
        f"pub_part3_oracle_single_{target}.json",
        f"pub_part3_oracle_multi_{target}.json",
        f"boltz2_p4_{target}_r1_v4.json",
        f"boltz2_p5_{target}_v3.json",
        f"boltz2_p5_{target}_v4.json",
    ]
    bank = {}
    for fn in cands:
        p = RES / fn
        if not p.exists(): continue
        data = json.loads(p.read_text())
        if isinstance(data, dict): data = data.get("rows", data.get("results", []))
        for r in data:
            if r.get("arm") == "crystal_ref": continue
            if not (r.get("boltz_ok") or r.get("ok")): continue
            if r.get("aff_val") is None or r.get("ipsae") is None: continue
            m = Chem.MolFromSmiles(r["smiles"])
            if m is None: continue
            can = Chem.MolToSmiles(m, canonical=True, isomericSmiles=False)
            if can not in bank:
                bank[can] = {
                    "smiles": can,
                    "ipsae": float(r["ipsae"]),
                    "aff_val": float(r["aff_val"]),
                    "aff_prob": float(r.get("aff_prob", 0.0)),
                }
    return list(bank.values())


def encode_coati_safe(enc, tok, smi_list):
    Y_list, ok = [], np.ones(len(smi_list), dtype=bool)
    with torch.no_grad():
        for i in range(0, len(smi_list), 128):
            chunk = smi_list[i : i + 128]
            try:
                Y_list.append(embed_smiles_batch(chunk, enc, tok).float())
            except Exception:
                sub = []
                for j, s in enumerate(chunk):
                    try:
                        sub.append(embed_smiles_batch([s], enc, tok).float())
                    except Exception:
                        ok[i + j] = False
                        sub.append(torch.zeros(1, enc.embed_dim))
                Y_list.append(torch.cat(sub, dim=0))
    return torch.cat(Y_list, dim=0), ok


def decode_coati_clean(enc, tok, Z_queries, exclude_smis, pcat, bcat, n_stoch=24):
    # Batched COATI LC25 decoding selecting strictly unseen, 100% PAINS+Brenk-free, QED>=0.55, MW<=450, SA<=4.0 mols
    Z_t = Z_queries.float()
    greedy = decode_coati_batch(enc, tok, Z_t, device="cpu", batch_size=32, inv_temp=10.0, k=1, noise_scale=0.0)
    Z_rep = Z_t.repeat_interleave(n_stoch, dim=0)
    stoch = decode_coati_batch(enc, tok, Z_rep, device="cpu", batch_size=64, inv_temp=1.6, k=25, noise_scale=0.08)
    out = []
    seen = set(exclude_smis)
    for i in range(len(Z_t)):
        raw = [greedy[i]] + stoch[i * n_stoch : (i + 1) * n_stoch]
        cands = []
        for smi in raw:
            if not smi:
                continue
            m = Chem.MolFromSmiles(smi)
            if m is None or len(Chem.GetMolFrags(m)) != 1:
                continue
            can = Chem.MolToSmiles(m, canonical=True, isomericSmiles=False)
            if can in seen:
                continue
            if not is_medchem_clean(m, pcat, bcat):
                continue
            cands.append(can)
        cands = list(dict.fromkeys(cands))
        if not cands:
            continue
        if len(cands) == 1:
            best_can = cands[0]
        else:
            try:
                with torch.no_grad():
                    vc = embed_smiles_batch(cands, enc, tok).float()
                d = torch.cdist(vc, Z_t[i : i + 1]).squeeze(1)
                best_can = cands[int(torch.argmin(d).item())]
            except Exception:
                best_can = cands[0]
        out.append(best_can)
        seen.add(best_can)
    return list(dict.fromkeys(out))


def run_target(target, enc, tok, mols, Y_anc_all, valid_anc, all_anc_smis, clean_anc_y, pcat, bcat):
    t0 = time.time()
    n_mols = len(mols)
    mfg = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)

    bank = collect_full_bank(target)
    b_smis = [r["smiles"] for r in bank]
    Z_bank, ok_b = encode_coati_safe(enc, tok, b_smis)
    bank = [r for r, o in zip(bank, ok_b) if o]
    Z_bank = Z_bank[ok_b]
    target_norm = float(Z_bank.norm(dim=1).mean().item())
    Z_bank_n = F.normalize(Z_bank, dim=1)

    y_ip = torch.tensor([r["ipsae"] for r in bank], dtype=torch.float32)
    y_av = torch.tensor([-r["aff_val"] for r in bank], dtype=torch.float32)
    y_pb = torch.tensor([r["aff_prob"] for r in bank], dtype=torch.float32)
    gp_ip = DifferentiableRBFGP(Z_bank_n, y_ip)
    gp_av = DifferentiableRBFGP(Z_bank_n, y_av)
    gp_pb = DifferentiableRBFGP(Z_bank_n, y_pb)

    # Zero-oracle-cost MedChem-clean GP in COATI Z-space trained on the 1,536 anchors!
    anc_tr = np.where(valid_anc[:1536])[0]
    Z_anc_n = F.normalize(Y_anc_all[anc_tr], dim=1)
    gp_mc = DifferentiableRBFGP(Z_anc_n, torch.tensor(clean_anc_y[anc_tr], dtype=torch.float32))

    # U-space Vina GP (multi-model if Boltz-2 trunk npz exists, else single-model Protenix Base!)
    px_main = np.load(ROOT / f"data/protenix_base_{target}_main.npz")
    px_n2 = np.load(ROOT / f"data/protenix_base_{target}_noise2.npz")
    bz_p = ROOT / f"data/boltz2_{target}_main.npz"
    has_bz = bz_p.exists()
    vina_rows = {r["idx"]: r for r in json.loads((ROOT / f"data/pilot1_vina_{target}.json").read_text())}
    ok = px_main["ok"][:n_mols].copy() & valid_anc
    if has_bz:
        bz_main = np.load(bz_p)
        bz_n2 = np.load(ROOT / f"data/boltz2_{target}_noise2.npz")
        ok = ok & bz_main["ok"][:n_mols]
    tr_idx = np.array([i for i in range(1536) if ok[i]])
    X_px, X_px1, X_px2, _ = build_views(px_main, px_n2, n_mols, tr_idx, ok)
    st_px = stats_from_noise_cov(X_px[tr_idx], X_px1, X_px2, eta=0.85)
    W_px, _ = st_px.whitener(0.10)
    Z_px = F.normalize(((X_px.to(maps.DT) - st_px.mu) @ W_px).float(), dim=1)
    d_px = Z_px.shape[1]
    if has_bz:
        X_bz, X_bz1, X_bz2, _ = build_views(bz_main, bz_n2, n_mols, tr_idx, ok)
        st_bz = stats_from_noise_cov(X_bz[tr_idx], X_bz1, X_bz2, eta=1.00)
        W_bz, _ = st_bz.whitener(0.10)
        Z_bz = F.normalize(((X_bz.to(maps.DT) - st_bz.mu) @ W_bz).float(), dim=1)
        U_tr = torch.cat([Z_px[tr_idx], Z_bz[tr_idx]], dim=1)
    else:
        U_tr = Z_px[tr_idx]

    v_tr = np.array([float(vina_rows[int(i)]["vina"]) if int(i) in vina_rows and vina_rows[int(i)].get("ok") else -6.0 for i in tr_idx])
    gp_v = DifferentiableRBFGP(U_tr, torch.tensor(-v_tr, dtype=torch.float32))
    M_inv = maps.fit_ridge(Y_anc_all[tr_idx], U_tr)
    mu_s_inv, L_inv, mu_t_inv = M_inv.mu_s.float(), M_inv.L.float(), M_inv.mu_t.float()

    mode_str = "multi" if has_bz else "single"
    print(f"[{target.upper()} COATI-R2-MedChem ({mode_str})] Bank N={len(bank)} | Z-GP LOO R2: ipSAE={gp_ip.loo_r2:+.3f}, -AffV={gp_av.loo_r2:+.3f}, pBind={gp_pb.loo_r2:+.3f}, MC-Clean={gp_mc.loo_r2:+.3f} | U-Vina={gp_v.loo_r2:+.3f}", flush=True)

    exclude_smis = set(all_anc_smis[i] for i in tr_idx) | set(b_smis)

    # Seed from bank molecules, giving a clean MedChem bonus so seeds start in drug-like regions!
    mc_b = torch.tensor([1.0 if is_medchem_clean(Chem.MolFromSmiles(r["smiles"]), pcat, bcat) else 0.0 for r in bank], dtype=torch.float32)
    comp = (y_av - y_av.mean()) / (y_av.std() + 1e-6) + 0.8 * (y_ip - y_ip.mean()) / (y_ip.std() + 1e-6) + 0.6 * (y_pb - y_pb.mean()) / (y_pb.std() + 1e-6) + 0.8 * mc_b
    top_idx = torch.topk(comp, min(32, len(bank))).indices

    torch.manual_seed(42)
    X = (Z_bank_n[top_idx] + 0.09 * torch.randn_like(Z_bank_n[top_idx])).clone().detach().float().requires_grad_(True)
    opt = torch.optim.Adam([X], lr=0.03)
    eye = torch.eye(len(X))
    for _ in range(95):
        opt.zero_grad()
        zn = F.normalize(X, dim=1)
        mu_a, sd_a = gp_av.predict(zn)
        mu_i, sd_i = gp_ip.predict(zn)
        mu_p, sd_p = gp_pb.predict(zn)
        mu_mc, _ = gp_mc.predict(zn)
        z_raw = zn * target_norm
        u_h = (z_raw - mu_s_inv) @ L_inv + mu_t_inv
        if has_bz:
            u_hn = torch.cat([F.normalize(u_h[:, :d_px], dim=1), F.normalize(u_h[:, d_px:], dim=1)], dim=1)
        else:
            u_hn = F.normalize(u_h, dim=1)
        mu_v, _ = gp_v.predict(u_hn)
        obj = 1.45 * (mu_a + 0.35 * sd_a) + 1.0 * (mu_i + 0.35 * sd_i) + 0.85 * (mu_p + 0.25 * sd_p) + 0.40 * mu_v + 1.2 * mu_mc
        cos_b = (zn @ Z_bank_n.T).max(dim=1).values
        tr_pen = F.relu(0.55 - cos_b).pow(2).sum() * 12.0 + F.relu(cos_b - 0.95).pow(2).sum() * 15.0
        rep = F.relu(zn @ zn.T - eye - 0.78).pow(2).sum() * 6.0
        loss = -obj.sum() + tr_pen + rep
        loss.backward(); opt.step()
    Z_opt = (F.normalize(X.detach(), dim=1) * target_norm).float()

    clean_smis = decode_coati_clean(enc, tok, Z_opt, exclude_smis, pcat, bcat, n_stoch=24)
    print(f"[{target.upper()} COATI-R2-MedChem] Decoded {len(clean_smis)} strictly unseen 100% PAINS+Brenk-free mols -> GNINA Vina+CNN rescore...", flush=True)
    dock_map = {}
    with ProcessPoolExecutor(max_workers=8) as ex:
        for smi, res in ex.map(_dock_rescore, [(target, s) for s in clean_smis]):
            if res and res.get("vina") is not None:
                dock_map[smi] = res

    scored = []
    for s in clean_smis:
        dk = dock_map.get(s)
        if not dk: continue
        m = Chem.MolFromSmiles(s)
        q = float(QED.qed(m)); sa = float(sascorer.calculateScore(m)); mw = float(Descriptors.MolWt(m))
        v = float(dk["vina"]); cs = float(dk.get("cnn_score") or 0.0); ca = float(dk.get("cnn_aff") or 0.0)
        with torch.no_grad():
            zc = F.normalize(embed_smiles_batch([s], enc, tok).float(), dim=1)
            pa = float(gp_av.predict(zc)[0].item())
            pi = float(gp_ip.predict(zc)[0].item())
            pp = float(gp_pb.predict(zc)[0].item())
        rank_sc = 1.45 * pa + 1.0 * pi + 0.85 * pp - 0.25 * v + 1.5 * cs + 1.8 * q - 0.30 * sa
        scored.append({
            "arm": "COATI_R2_MedChemClean", "smiles": s,
            "vina": round(v, 3), "cnn_score": round(cs, 3), "cnn_aff": round(ca, 3),
            "qed": round(q, 3), "sa": round(sa, 2), "mw": round(mw, 1),
            "pains_free": True, "brenk_free": True, "pains_brenk_free": True,
            "pred_affv": round(-pa, 3), "pred_ipsae": round(pi, 3), "rank_sc": round(rank_sc, 3),
        })
    scored.sort(key=lambda x: -x["rank_sc"])
    picked, pfps = [], []
    for c in scored:
        fp = mfg.GetFingerprint(Chem.MolFromSmiles(c["smiles"]))
        if all(DataStructs.TanimotoSimilarity(fp, pf) < 0.72 for pf in pfps):
            picked.append(c); pfps.append(fp)
        if len(picked) == 8:
            break
    for j, c in enumerate(picked):
        c["label"] = f"coatir2mc_{target}_{j}"
    out_p = ROOT / f"data/boltz_panel_coati_r2_medchem_{target}.json"
    out_p.write_text(json.dumps(picked, indent=2) + "\n")
    if picked:
        print(f"  SAVED {out_p} (n={len(picked)}) | Vina={np.mean([c['vina'] for c in picked]):.2f} CNN={np.mean([c['cnn_score'] for c in picked]):.3f} QED={np.mean([c['qed'] for c in picked]):.3f} MW={np.mean([c['mw'] for c in picked]):.0f} in {time.time()-t0:.1f}s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--targets", required=True)
    args = ap.parse_args()
    torch.set_num_threads(8)
    pcat, bcat = build_cats()
    mols = json.loads((ROOT / "data/pilot1_molecules.json").read_text())
    all_smis = [Chem.MolToSmiles(Chem.MolFromSmiles(m["smiles"]), canonical=True, isomericSmiles=False) for m in mols]
    clean_anc_y = np.array([1.0 if is_medchem_clean(Chem.MolFromSmiles(s), pcat, bcat) else 0.0 for s in all_smis], dtype=np.float32)
    enc, tok = load_e3gnn_smiles_clip_e2e(str(ROOT / "external/coati/grande_closed.pkl"), device="cpu")
    enc.eval()
    Y_anc, ok_anc = encode_coati_safe(enc, tok, all_smis)
    for tgt in args.targets.split(","):
        run_target(tgt.strip(), enc, tok, mols, Y_anc, ok_anc, all_smis, clean_anc_y, pcat, bcat)


if __name__ == "__main__":
    main()

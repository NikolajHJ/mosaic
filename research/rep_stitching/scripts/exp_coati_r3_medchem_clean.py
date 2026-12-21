"""Round 3 Closed-Loop 100% PAINS+Brenk-Free Published COATI 142M Convergence Study (BRD4, 2P15, 3ZME, 4ZZN).
Zero custom VAE training, zero extra GPU trunk extraction!
Pools ALL R0/R1/R2/MedChem-Clean/Single-6 Boltz-2 observations (N=320-400 per target),
fits a Dual-Kernel Ensemble (RBF GP + Matern-5/2 GP) in COATI Z-space + inverse-stitched U-space Vina GP
+ zero-cost anchor MedChem-Clean GP, runs multi-start trust-region optimization seeded from the top R2 MedChem-Clean
champions + diverse bank leaders, decodes strictly unseen 100% PAINS+Brenk-free lead-like molecules
(QED >= 0.58, MW <= 435, SA <= 3.6), and ranks by Dual-GP + GNINA Vina + GNINA CNNscore!
"""
import argparse, json, math, sys, time, types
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
from exp_coati_r2_medchem_clean import build_cats, encode_coati_safe, decode_coati_clean
from ks import maps
from pilot1_stitch_eval import stats_from_noise_cov
from pilot12_boltz2_multimodel_cpu import build_views
from pilot4_boltz2_guided_embed_opt import DifferentiableRBFGP

RDLogger.DisableLog("rdApp.*")
ROOT = Path("/work3/s224177/stitching_mol_20261219")


class DifferentiableMatern52GP:
    """Exact-LOO Matérn-5/2 kernel GP in R^d for sharper local pocket-cliff sensitivity."""
    def __init__(self, X: torch.Tensor, y: torch.Tensor):
        self.X = X.detach().float()
        self.y_mean = float(y.mean().item())
        self.y_std = float(y.std().item()) + 1e-6
        yn = (y.detach().float() - self.y_mean) / self.y_std
        D = torch.cdist(self.X, self.X).clamp_min(1e-7)
        med = float(D[D > 1e-5].median().item()) if (D > 1e-5).any() else 1.0
        best_r2, best = -1e9, None
        n = len(X)
        eye = torch.eye(n)
        for ls_m in (0.5, 0.8, 1.2, 1.8):
            ls = max(med * ls_m, 1e-3)
            r = math.sqrt(5.0) * D / ls
            K0 = (1.0 + r + (r * r) / 3.0) * torch.exp(-r)
            for lam in (0.02, 0.08, 0.25, 0.7):
                K = K0 + lam * eye
                try:
                    L = torch.linalg.cholesky(K)
                    alpha = torch.cholesky_solve(yn.unsqueeze(1), L).squeeze(1)
                    Kinv_diag = torch.cholesky_inverse(L).diag().clamp_min(1e-8)
                    loo_err = alpha / Kinv_diag
                    r2 = 1.0 - float((loo_err ** 2).mean().item()) / float((yn ** 2).mean().item() + 1e-8)
                    if r2 > best_r2:
                        best_r2 = r2
                        best = (ls, lam, L, alpha)
                except Exception:
                    continue
        self.ls, self.lam, self.L, self.alpha = best
        self.loo_r2 = best_r2

    def predict(self, Xq: torch.Tensor):
        D = torch.cdist(Xq.float(), self.X).clamp_min(1e-7)
        r = math.sqrt(5.0) * D / self.ls
        k = (1.0 + r + (r * r) / 3.0) * torch.exp(-r)
        mu = (k @ self.alpha) * self.y_std + self.y_mean
        v = torch.linalg.solve_triangular(self.L, k.T, upper=False)
        var = (1.0 + self.lam - (v * v).sum(dim=0)).clamp_min(1e-6)
        sd = torch.sqrt(var) * self.y_std
        return mu, sd


def is_leadlike_clean(mol, pcat, bcat):
    if mol is None: return False
    if pcat.HasMatch(mol) or bcat.HasMatch(mol): return False
    if not (18 <= mol.GetNumHeavyAtoms() <= 33): return False
    if float(Descriptors.MolWt(mol)) > 435.0: return False
    if float(QED.qed(mol)) < 0.58: return False
    if float(sascorer.calculateScore(mol)) > 3.6: return False
    return True


def collect_r3_bank(target: str):
    RES = ROOT / "results"
    cands = [
        f"boltz2_{target}_seed64.json",
        f"boltz2_coati_denovo_{target}.json",
        f"boltz2_coati_r2_{target}.json",
        f"boltz2_coati_r2_medchem_{target}.json",
        f"boltz2_flow_coati_{target}.json",
        f"boltz2_nonvae_single6_{target}.json",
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
                    "g3": 1.0 if r.get("geom_clash_pass", True) else 0.0,
                }
    return list(bank.values())


def _dock_rescore(t_s):
    target, smi = t_s
    try:
        # 2iok large binding box is slow with GNINA CNN rescore (~80s/mol); use fast Vina mode there
        res = dock_one((0, smi, target)) if target == "2iok" else dock_one((0, smi, target, "rescore"))
        return smi, res
    except Exception:
        return smi, {}


def run_r3(target, enc, tok, mols, Y_anc_all, valid_anc, all_anc_smis, clean_anc_y, pcat, bcat):
    t0 = time.time()
    n_mols = len(mols)
    mfg = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)

    bank = collect_r3_bank(target)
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

    # Multi-model (or single-model Protenix Base fallback for 2iok/3a2i) U-space Vina GP pulled back via inverse stitcher
    px_main = np.load(ROOT / f"data/protenix_base_{target}_main.npz")
    px_n2 = np.load(ROOT / f"data/protenix_base_{target}_noise2.npz")
    bz_path = ROOT / f"data/boltz2_{target}_main.npz"
    has_bz = bz_path.exists()
    vina_rows = {r["idx"]: r for r in json.loads((ROOT / f"data/pilot1_vina_{target}.json").read_text())}
    ok = px_main["ok"][:n_mols].copy() & valid_anc
    if has_bz:
        bz_main = np.load(bz_path)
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

    print(
        f"[{target.upper()} COATI-R3-MedChem] Bank N={len(bank)} | -AffV LOO(RBF={gp_av_rbf.loo_r2:+.3f}, M52={gp_av_m52.loo_r2:+.3f}) "
        f"| ipSAE(RBF={gp_ip_rbf.loo_r2:+.3f}, M52={gp_ip_m52.loo_r2:+.3f}) | pBind(M52={gp_pb_m52.loo_r2:+.3f})",
        flush=True,
    )

    exclude_smis = set(all_anc_smis[i] for i in tr_idx) | set(b_smis)

    # Seed from top clean lead-like hits + top affinity hits (36 diverse starts!)
    mc_b = torch.tensor([1.0 if is_leadlike_clean(Chem.MolFromSmiles(r["smiles"]), pcat, bcat) else 0.0 for r in bank], dtype=torch.float32)
    g3_b = torch.tensor([r["g3"] for r in bank], dtype=torch.float32)
    comp = (
        1.3 * (y_av - y_av.mean()) / (y_av.std() + 1e-6)
        + 0.9 * (y_ip - y_ip.mean()) / (y_ip.std() + 1e-6)
        + 0.7 * (y_pb - y_pb.mean()) / (y_pb.std() + 1e-6)
        + 1.0 * mc_b + 0.5 * g3_b
    )
    top_idx = torch.topk(comp, min(36, len(bank))).indices

    torch.manual_seed(77)
    X = (Z_bank_n[top_idx] + 0.07 * torch.randn_like(Z_bank_n[top_idx])).clone().detach().float().requires_grad_(True)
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
        u_hn = torch.cat([F.normalize(u_h[:, :d_px], dim=1), F.normalize(u_h[:, d_px:], dim=1)], dim=1) if has_bz else F.normalize(u_h, dim=1)
        mu_v, _ = gp_v.predict(u_hn)
        # Dual-kernel ensemble objective (higher exploitation around verified R2 champions + slight UCB)
        obj = (
            1.65 * (0.5 * (ma1 + ma2) + 0.25 * 0.5 * (sa1 + sa2))
            + 1.10 * (0.5 * (mi1 + mi2) + 0.25 * 0.5 * (si1 + si2))
            + 0.90 * (0.5 * (mp1 + mp2) + 0.20 * 0.5 * (sp1 + sp2))
            + 0.35 * mu_v + 1.3 * mu_mc
        )
        cos_b = (zn @ Z_bank_n.T).max(dim=1).values
        tr_pen = F.relu(0.60 - cos_b).pow(2).sum() * 14.0 + F.relu(cos_b - 0.96).pow(2).sum() * 16.0
        rep = F.relu(zn @ zn.T - eye - 0.80).pow(2).sum() * 6.0
        loss = -obj.sum() + tr_pen + rep
        loss.backward(); opt.step()
    Z_opt = (F.normalize(X.detach(), dim=1) * target_norm).float()

    # Override strict clean check inside decode_coati_clean
    import exp_coati_r2_medchem_clean as cmc
    cmc.is_medchem_clean = is_leadlike_clean
    clean_smis = decode_coati_clean(enc, tok, Z_opt, exclude_smis, pcat, bcat, n_stoch=28)
    print(f"[{target.upper()} COATI-R3-MedChem] Decoded {len(clean_smis)} strictly unseen lead-like 100% PAINS+Brenk-free mols -> GNINA Vina+CNN rescore...", flush=True)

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
            pa = 0.5 * float(gp_av_rbf.predict(zc)[0].item() + gp_av_m52.predict(zc)[0].item())
            pi = 0.5 * float(gp_ip_rbf.predict(zc)[0].item() + gp_ip_m52.predict(zc)[0].item())
            pp = 0.5 * float(gp_pb_rbf.predict(zc)[0].item() + gp_pb_m52.predict(zc)[0].item())
        rank_sc = 1.65 * pa + 1.10 * pi + 0.90 * pp - 0.25 * v + 1.6 * cs + 1.6 * q - 0.30 * sa
        scored.append({
            "arm": "COATI_R3_MedChemClean", "smiles": s,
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
        c["label"] = f"coatir3mc_{target}_{j}"
    out_p = ROOT / f"data/boltz_panel_coati_r3_medchem_{target}.json"
    out_p.write_text(json.dumps(picked, indent=2) + "\n")
    if picked:
        print(f"  SAVED {out_p} (n={len(picked)}) | Vina={np.mean([c['vina'] for c in picked]):.2f} CNN={np.mean([c['cnn_score'] for c in picked]):.3f} QED={np.mean([c['qed'] for c in picked]):.3f} SA={np.mean([c['sa'] for c in picked]):.2f} MW={np.mean([c['mw'] for c in picked]):.0f} in {time.time()-t0:.1f}s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--targets", required=True)
    args = ap.parse_args()
    torch.set_num_threads(8)
    pcat, bcat = build_cats()
    mols = json.loads((ROOT / "data/pilot1_molecules.json").read_text())
    all_smis = [Chem.MolToSmiles(Chem.MolFromSmiles(m["smiles"]), canonical=True, isomericSmiles=False) for m in mols]
    clean_anc_y = np.array([1.0 if is_leadlike_clean(Chem.MolFromSmiles(s), pcat, bcat) else 0.0 for s in all_smis], dtype=np.float32)
    enc, tok = load_e3gnn_smiles_clip_e2e(str(ROOT / "external/coati/grande_closed.pkl"), device="cpu")
    enc.eval()
    Y_anc, ok_anc = encode_coati_safe(enc, tok, all_smis)
    for tgt in args.targets.split(","):
        run_r3(tgt.strip(), enc, tok, mols, Y_anc, ok_anc, all_smis, clean_anc_y, pcat, bcat)


if __name__ == "__main__":
    main()

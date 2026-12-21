"""COATI R5v2 Strain-Free 5-Seed-Refined Push across 2P15, 3ZME, 2IOK & 3A2I:
In Phase 10T on 4ZZN, adding our 4-SMARTS RDKit strained-ring filter (rejecting cyclopropene,
cyclopropyne, cyclobutene, allene) immediately lifted Boltz-2 3D geometry/clash pass rate from
50% (5/10) -> 100% (10/10) with ipSAE up to 0.844!

Here we extend the EXACT SAME zero-crystal, 100% PAINS+Brenk-free, strain-free, 5-seed-refined
COATI R5v2 local lead optimization to all 4 remaining well-folded DBMol targets:
  - 2P15 (current 5-seed record: -0.752±0.040, 5/5 3D; crystal -0.115±0.026)
  - 3ZME (current 5-seed record: -0.852±0.043, 5/5 3D; crystal +1.051±0.062)
  - 2IOK (current 5-seed record: -0.882±0.142 ZERO-BOLTZ-2!, 5/5 3D; crystal +0.285 — first R5 push!)
  - 3A2I (current 5-seed record: -0.820±0.262 ZERO-VINA & ZERO-BOLTZ-2!, 4/5 3D; crystal +0.768 — first R5 push!)

Emits 4 clean 10-molecule panels (`data/boltz_panel_coati_r5v2_strainfree_{2p15,3zme,2iok,3a2i}.json`,
40 total strictly novel, strain-free, PAINS+Brenk-free molecules) for mypc RTX 4080 Boltz-2 scoring.
"""
import json, sys, time, types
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

from coati.models.io.coati import load_e3gnn_smiles_clip_e2e
from exp_coati_denovo_pilot import decode_coati_batch
from exp_coati_r2_medchem_clean import build_cats, encode_coati_safe
from exp_coati_r3_medchem_clean import DifferentiableMatern52GP
from exp_coati_r5_5seed_champion_push import overlay_5seed_means
from exp_coati_r5v2_strainfree_4zzn import is_strainfree_clean
from exp_r3v2_cnn_ablation_4zzn_3zme import collect_expanded_bank
from pilot4_boltz2_guided_embed_opt import DifferentiableRBFGP

RDLogger.DisableLog("rdApp.*")
ROOT = Path("/work3/s224177/stitching_mol_20261219")
TARGETS = ["2p15", "3zme", "2iok", "3a2i"]


def run_target(target, enc, tok, pcat, bcat, anc_exclude, mfg, seed_offset):
    t0 = time.time()
    bank_raw = collect_expanded_bank(target)
    bank, verified_smis = overlay_5seed_means(target, bank_raw)
    b_smis = [r["smiles"] for r in bank]
    Z_bank, ok_b = encode_coati_safe(enc, tok, b_smis)
    bank = [r for r, o in zip(bank, ok_b) if o]
    Z_bank = Z_bank[ok_b]
    target_norm = float(Z_bank.norm(dim=1).mean().item())
    Z_bank_n = F.normalize(Z_bank, dim=1)

    y_av = torch.tensor([-r["aff_val"] for r in bank], dtype=torch.float32)
    y_ip = torch.tensor([r["ipsae"] for r in bank], dtype=torch.float32)
    y_pb = torch.tensor([r["aff_prob"] for r in bank], dtype=torch.float32)
    g3_b = torch.tensor([r["g3"] for r in bank], dtype=torch.float32)

    gp_av_rbf = DifferentiableRBFGP(Z_bank_n, y_av)
    gp_av_m52 = DifferentiableMatern52GP(Z_bank_n, y_av)
    gp_ip_rbf = DifferentiableRBFGP(Z_bank_n, y_ip)
    gp_ip_m52 = DifferentiableMatern52GP(Z_bank_n, y_ip)
    gp_pb_rbf = DifferentiableRBFGP(Z_bank_n, y_pb)
    gp_pb_m52 = DifferentiableMatern52GP(Z_bank_n, y_pb)
    gp_g3 = DifferentiableRBFGP(Z_bank_n, g3_b)

    clean_v = [i for i, r in enumerate(bank) if r["smiles"] in verified_smis and is_strainfree_clean(Chem.MolFromSmiles(r["smiles"]), pcat, bcat)]
    clean_v.sort(key=lambda i: bank[i]["aff_val"])
    if len(clean_v) < 8:
        extra = [i for i, r in enumerate(bank) if i not in clean_v and r["g3"] >= 0.8 and is_strainfree_clean(Chem.MolFromSmiles(r["smiles"]), pcat, bcat)]
        extra.sort(key=lambda i: bank[i]["aff_val"])
        clean_v.extend(extra[: 8 - len(clean_v)])
    seeds_top = clean_v[:8]
    print(f"[{target.upper()} R5v2-SF] Bank N={len(bank)} (5seed={len(verified_smis)}) | Top-6 seeds AffV={[round(bank[i]['aff_val'], 3) for i in seeds_top[:6]]}", flush=True)

    torch.manual_seed(303 + seed_offset)
    Z_parts = [Z_bank_n[seeds_top], F.normalize(Z_bank_n[seeds_top] + 0.10 * torch.randn_like(Z_bank_n[seeds_top]), dim=1)]
    for a in range(min(5, len(seeds_top))):
        for b in range(a + 1, min(5, len(seeds_top))):
            Z_parts.append(F.normalize(0.5 * Z_bank_n[seeds_top[a]] + 0.5 * Z_bank_n[seeds_top[b]], dim=0).unsqueeze(0))
    Z_init = torch.cat(Z_parts, dim=0)

    X = Z_init.clone().detach().float().requires_grad_(True)
    opt = torch.optim.Adam([X], lr=0.022)
    eye = torch.eye(len(X))
    for _ in range(95):
        opt.zero_grad()
        zn = F.normalize(X, dim=1)
        ma1, sa1 = gp_av_rbf.predict(zn); ma2, sa2 = gp_av_m52.predict(zn)
        mi1, si1 = gp_ip_rbf.predict(zn); mi2, si2 = gp_ip_m52.predict(zn)
        mp1, sp1 = gp_pb_rbf.predict(zn); mp2, sp2 = gp_pb_m52.predict(zn)
        mg3, _ = gp_g3.predict(zn)
        obj = (
            2.90 * (0.5 * (ma1 + ma2) + 0.18 * 0.5 * (sa1 + sa2))
            + 0.90 * (0.5 * (mi1 + mi2) + 0.15 * 0.5 * (si1 + si2))
            + 0.90 * (0.5 * (mp1 + mp2) + 0.15 * 0.5 * (sp1 + sp2))
            + 1.10 * mg3
        )
        cos_b = (zn @ Z_bank_n.T).max(dim=1).values
        loss = -obj.sum() + F.relu(0.66 - cos_b).pow(2).sum() * 12.0 + F.relu(zn @ zn.T - eye - 0.92).pow(2).sum() * 3.0
        loss.backward(); opt.step()

    Z_base = torch.cat([(F.normalize(X.detach(), dim=1) * target_norm).float(), (Z_bank_n[seeds_top[:5]] * target_norm).float()], dim=0)
    exclude = set(b_smis) | anc_exclude

    z_std = float(Z_bank.std().item())
    torch.manual_seed(777 + seed_offset)
    raw_dec = []
    for inv_t, sigs in [(3.0, [(0.12, 6), (0.24, 8)]), (1.8, [(0.20, 8), (0.35, 10), (0.50, 8)]), (1.2, [(0.30, 8), (0.50, 6)])]:
        batches = []
        for sig, reps in sigs:
            for _ in range(reps):
                Zp = Z_base + sig * z_std * torch.randn_like(Z_base)
                Zp = Zp * (target_norm / (Zp.norm(dim=1, keepdim=True) + 1e-8))
                batches.append(Zp)
        raw_dec.extend(decode_coati_batch(enc, tok, torch.cat(batches, dim=0), device="cpu", batch_size=64, inv_temp=inv_t, k=1, noise_scale=0.0))

    seen, clean_smis = set(), []
    for s in raw_dec:
        if not s: continue
        m = Chem.MolFromSmiles(s)
        if m is None: continue
        can = Chem.MolToSmiles(m, canonical=True, isomericSmiles=False)
        if can in exclude or can in seen: continue
        if not is_strainfree_clean(m, pcat, bcat): continue
        seen.add(can); clean_smis.append(can)

    print(f"[{target.upper()} R5v2-SF] Decoded {len(clean_smis)} strictly novel strain-free analogs (from {len(raw_dec)})...", flush=True)
    Z_cand, ok_c = encode_coati_safe(enc, tok, clean_smis)
    scored = []
    with torch.no_grad():
        for s, zrow, o in zip(clean_smis, Z_cand, ok_c):
            if not o: continue
            zc = F.normalize(zrow.unsqueeze(0).float(), dim=1)
            pa = 0.5 * float(gp_av_rbf.predict(zc)[0].item() + gp_av_m52.predict(zc)[0].item())
            pi = 0.5 * float(gp_ip_rbf.predict(zc)[0].item() + gp_ip_m52.predict(zc)[0].item())
            pp = 0.5 * float(gp_pb_rbf.predict(zc)[0].item() + gp_pb_m52.predict(zc)[0].item())
            pg3 = float(gp_g3.predict(zc)[0].item())
            m = Chem.MolFromSmiles(s)
            q = float(QED.qed(m)); sa = float(sascorer.calculateScore(m)); mw = float(Descriptors.MolWt(m))
            rank_sc = 2.90 * pa + 0.90 * pi + 0.90 * pp + 1.10 * pg3 + 0.25 * q - 0.15 * sa
            scored.append({
                "arm": f"COATI_R5v2_StrainFree_{target.upper()}", "smiles": s,
                "pred_affv": round(-pa, 3), "pred_ipsae": round(pi, 3), "pred_pbind": round(pp, 3), "pred_3d": round(pg3, 3),
                "qed": round(q, 3), "sa": round(sa, 2), "mw": round(mw, 1),
                "pains_free": True, "brenk_free": True, "pains_brenk_free": True, "strain_free": True,
                "rank_sc": round(rank_sc, 3),
            })
    scored.sort(key=lambda x: -x["rank_sc"])
    picked, pfps = [], []
    for c in scored:
        fp = mfg.GetFingerprint(Chem.MolFromSmiles(c["smiles"]))
        if all(DataStructs.TanimotoSimilarity(fp, pf) < 0.78 for pf in pfps):
            picked.append(c); pfps.append(fp)
        if len(picked) == 10: break
    for j, c in enumerate(picked):
        c["label"] = f"coatir5sf_{target}_{j}"
    out_p = ROOT / f"data/boltz_panel_coati_r5v2_strainfree_{target}.json"
    out_p.write_text(json.dumps(picked, indent=2) + "\n")
    print(f"SAVED {out_p} (n={len(picked)}) | pred_AffV={np.mean([c['pred_affv'] for c in picked]):+.3f} ({min(c['pred_affv'] for c in picked):+.3f}) | pred_ipSAE={np.mean([c['pred_ipsae'] for c in picked]):.3f} in {time.time()-t0:.1f}s", flush=True)


def main():
    torch.set_num_threads(8)
    pcat, bcat = build_cats()
    mfg = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    enc, tok = load_e3gnn_smiles_clip_e2e(str(ROOT / "external/coati/grande_closed.pkl"), device="cpu")
    enc.eval()
    anc_exclude = set()
    for m in json.loads((ROOT / "data/pilot1_molecules.json").read_text()):
        mol = Chem.MolFromSmiles(m["smiles"])
        if mol: anc_exclude.add(Chem.MolToSmiles(mol, canonical=True, isomericSmiles=False))
    for k, tgt in enumerate(TARGETS):
        run_target(tgt, enc, tok, pcat, bcat, anc_exclude, mfg, seed_offset=100 * (k + 1))


if __name__ == "__main__":
    main()

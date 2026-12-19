"""Diagnostic 1: Direct VAE Decoder Ceiling Check (bypassing the stitcher completely).

Tests whether ChemMetricSelfiesVAE-v2 (and our other 3 VAEs) can faithfully encode -> decode:
  1. All 16 top hits from the graph-search agent (stage3c_v32 + stage3b_twotier)
  2. The 4 cognate crystal reference ligands (brd4/(+)-JQ1, 2p15, 3zme, 2iok)
  3. Top stitched de novo hits on BRD4 and 2P15
Measures:
  - Vocab/length tokenizability (OOV tokens, >72 SELFIES tokens, formal charges)
  - Out-of-distribution gap (max Morgan-r2 Tanimoto to the 61,403-mol ZINC training set)
  - Greedy encode -> decode round-trip Tanimoto, exact match, heavy-atom drift, and GNINA Vina retention
  - Test-time Latent-Consistency Decoding (sample K=32 at tau=0.65, pick argmin ||E(x) - z||) vs greedy!
"""
import concurrent.futures
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, "/work3/s224177/stitching_mol_20261219")
sys.path.insert(0, "/work3/s224177/stitching_mol_20261219/pydeps")
sys.path.insert(0, "/work3/s224177/stitching_mol_20261219/scripts")

import numpy as np
import selfies as sf
import torch
import torch.nn.functional as F
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import QED, rdFingerprintGenerator
from rdkit.Contrib.SA_Score import sascorer

from dock_pilot1_vina import dock_one
from train_selfies_vae import SelfiesVAE, encode_dataset, tokens_to_smiles

RDLogger.DisableLog("rdApp.*")
ROOT = Path("/work3/s224177/stitching_mol_20261219")


def safe_encode_selfies(sf_list, tok2id, max_len):
    """Encode SELFIES strings mapping any OOV token to 0 (PAD/UNK) and truncating at max_len."""
    arr = np.zeros((len(sf_list), max_len + 2), dtype=np.int64)
    for i, sfs in enumerate(sf_list):
        toks = list(sf.split_selfies(sfs))[:max_len]
        ids = [1] + [tok2id.get(t, 0) for t in toks] + [2]
        arr[i, : len(ids)] = ids
    return torch.from_numpy(arr)


def main():
    t0 = time.time()
    torch.set_num_threads(8)

    gs_hits = json.loads((ROOT / "data/graph_search_benchmark_hits.json").read_text())
    refs = json.loads((ROOT / "data/reference_ligands.json").read_text())
    corpus = json.loads((ROOT / "data/vae_corpus.json").read_text())

    # Add 4 crystal references + 4 top stitched hits for direct comparison
    items = list(gs_hits)
    for tgt in ["brd4", "2p15", "3zme", "2iok"]:
        items.append({
            "source": "crystal_ref",
            "label": f"ref_{tgt}",
            "target": tgt,
            "allow_charges": False,
            "smiles": refs[tgt]["smiles"],
            "orig_vina": None,
            "orig_aff_val": None,
        })

    # Compute OOD distance to ZINC training corpus (sample 16,384 + full check on first 30k for speed)
    mfg = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    print("Fingerprinting 61,403 ZINC training molecules for OOD Tanimoto check...", flush=True)
    train_fps = [mfg.GetFingerprint(Chem.MolFromSmiles(r[0])) for r in corpus["train"]]

    ckpts_to_test = [
        ("chem_v2_z160", "selfies_vae_chem_v2_z160.pt"),
        ("z256_denoise", "selfies_vae_z256_denoise.pt"),
        ("chem_v1_z128", "selfies_vae_chem_z128.pt"),
    ]
    vaes = {}
    for name, fn in ckpts_to_test:
        ck = torch.load(ROOT / "models" / fn, map_location="cpu", weights_only=True)
        m = SelfiesVAE(len(ck["vocab"]), ck["emb_dim"], ck["hid_dim"], ck["z_dim"], ck["max_len"]).eval()
        m.load_state_dict(ck["state_dict"])
        vaes[name] = (m, ck["vocab"], {t: i for i, t in enumerate(ck["vocab"])}, ck["max_len"])

    vae_v2, vocab_v2, tok2id_v2, maxlen_v2 = vaes["chem_v2_z160"]
    vocab_set = set(vocab_v2)

    results = []
    dock_jobs = []  # (key, smiles, target)
    dock_keys = {}

    def register_dock(smiles, target):
        if not smiles or target not in ("brd4", "2p15", "3zme", "2iok"):
            return None
        key = (target, smiles)
        if key not in dock_keys:
            dock_keys[key] = len(dock_jobs)
            dock_jobs.append((len(dock_jobs), smiles, target, "none"))
        return key

    for item in items:
        smi = item["smiles"]
        mol = Chem.MolFromSmiles(smi)
        can_smi = Chem.MolToSmiles(mol, canonical=True)
        fp = mfg.GetFingerprint(mol)
        ha = mol.GetNumHeavyAtoms()
        qed = float(QED.qed(mol))
        sa = float(sascorer.calculateScore(mol))
        has_charge = any(a.GetFormalCharge() != 0 for a in mol.GetAtoms())
        max_zinc_tan = float(max(DataStructs.BulkTanimotoSimilarity(fp, train_fps)))

        # SELFIES tokenization diagnostics
        try:
            sf_str = sf.encoder(can_smi)
            toks = list(sf.split_selfies(sf_str))
            oov_toks = sorted(set(t for t in toks if t not in vocab_set))
            n_toks = len(toks)
            trunc = n_toks > maxlen_v2
        except Exception as e:
            sf_str, toks, oov_toks, n_toks, trunc = None, [], [f"ERR:{e}"], 0, False

        register_dock(can_smi, item["target"])

        rec = {
            **item,
            "can_smi": can_smi,
            "heavy_atoms": ha,
            "qed": round(qed, 3),
            "sa": round(sa, 2),
            "has_charge": has_charge,
            "max_zinc_tan": round(max_zinc_tan, 3),
            "n_selfies_toks": n_toks,
            "oov_toks": oov_toks,
            "exceeds_maxlen": trunc,
            "roundtrips": {},
        }

        if sf_str is not None:
            for vname, (vm, vvoc, vt2i, vml) in vaes.items():
                # Map OOV tokens to UNK=0 just like encode_dataset does, and truncate at vml
                row_t = safe_encode_selfies([sf_str], vt2i, vml)
                with torch.no_grad():
                    z_mu, _ = vm.encode(row_t.long())
                    seq_g = vm.decode_greedy(z_mu)
                dec_g = tokens_to_smiles(seq_g[0].tolist(), vvoc)
                mol_g = Chem.MolFromSmiles(dec_g) if dec_g else None
                if mol_g is not None:
                    cg = Chem.MolToSmiles(mol_g, canonical=True)
                    tan_g = float(DataStructs.TanimotoSimilarity(fp, mfg.GetFingerprint(mol_g)))
                    ha_g = mol_g.GetNumHeavyAtoms()
                    exact_g = (cg == can_smi)
                    register_dock(cg, item["target"])
                else:
                    cg, tan_g, ha_g, exact_g = None, 0.0, 0, False

                rt_info = {
                    "greedy_smi": cg,
                    "greedy_exact": exact_g,
                    "greedy_tan": round(tan_g, 3),
                    "greedy_ha": ha_g,
                }

                # On ChemMetric-v2: also test Latent-Consistency Decoding (K=32 samples @ tau=0.60, pick closest in z-space!)
                if vname == "chem_v2_z160":
                    z_rep = z_mu.repeat(32, 1)
                    seqs_s = vm.decode_greedy(z_rep, temperature=0.60)
                    cand_smis = []
                    for r_i in range(len(seqs_s)):
                        s_c = tokens_to_smiles(seqs_s[r_i].tolist(), vvoc)
                        m_c = Chem.MolFromSmiles(s_c) if s_c else None
                        if m_c is not None and m_c.GetNumHeavyAtoms() >= 6:
                            cand_smis.append(Chem.MolToSmiles(m_c, canonical=True))
                    if cg:
                        cand_smis.append(cg)
                    cand_smis = list(dict.fromkeys(cand_smis))
                    # Re-encode candidates and pick the one closest to z_mu (ZERO oracle calls!)
                    best_lc_smi, best_lc_dist = cg, 1e9
                    best_oracle_tan_smi, best_oracle_tan = cg, tan_g
                    enc_rows = []
                    valid_cands = []
                    for cs in cand_smis:
                        try:
                            sfs = sf.encoder(cs)
                            enc_rows.append((cs, sfs, 0, 0.5))
                            valid_cands.append(cs)
                        except Exception:
                            pass
                    if enc_rows:
                        xt_c = safe_encode_selfies([r[1] for r in enc_rows], vt2i, vml)
                        with torch.no_grad():
                            z_c, _ = vm.encode(xt_c.long())
                        dists = (z_c - z_mu).norm(dim=1).numpy()
                        bi = int(np.argmin(dists))
                        best_lc_smi = valid_cands[bi]
                        best_lc_dist = float(dists[bi])
                        for cs in valid_cands:
                            t_c = float(DataStructs.TanimotoSimilarity(fp, mfg.GetFingerprint(Chem.MolFromSmiles(cs))))
                            if t_c > best_oracle_tan:
                                best_oracle_tan = t_c
                                best_oracle_tan_smi = cs

                    m_lc = Chem.MolFromSmiles(best_lc_smi) if best_lc_smi else None
                    tan_lc = float(DataStructs.TanimotoSimilarity(fp, mfg.GetFingerprint(m_lc))) if m_lc else 0.0
                    register_dock(best_lc_smi, item["target"])
                    rt_info["latcons32_smi"] = best_lc_smi
                    rt_info["latcons32_tan"] = round(tan_lc, 3)
                    rt_info["latcons32_ha"] = m_lc.GetNumHeavyAtoms() if m_lc else 0
                    rt_info["sample32_best_tan"] = round(best_oracle_tan, 3)

                rec["roundtrips"][vname] = rt_info
        results.append(rec)

    print(f"Docking {len(dock_jobs)} original + round-trip molecules on 8 cores...", flush=True)
    with concurrent.futures.ProcessPoolExecutor(max_workers=8) as ex:
        vres = list(ex.map(dock_one, dock_jobs, chunksize=2))
    vina_map = {(dock_jobs[i][2], dock_jobs[i][1]): (vres[i]["vina"] if vres[i]["ok"] else None) for i in range(len(dock_jobs))}

    print("\n=== DIAGNOSTIC 1: VAE DECODER CEILING CHECK (GRAPH-SEARCH HITS + CRYSTAL REFS) ===", flush=True)
    for rec in results:
        tgt = rec["target"]
        v_orig = vina_map.get((tgt, rec["can_smi"]))
        rec["redocked_vina"] = v_orig
        rt2 = rec["roundtrips"].get("chem_v2_z160", {})
        rt256 = rec["roundtrips"].get("z256_denoise", {})
        v_g = vina_map.get((tgt, rt2.get("greedy_smi")))
        v_lc = vina_map.get((tgt, rt2.get("latcons32_smi")))
        v_256 = vina_map.get((tgt, rt256.get("greedy_smi")))
        rt2["greedy_vina"] = v_g
        rt2["latcons32_vina"] = v_lc
        rt256["greedy_vina"] = v_256
        oov_flag = f"OOV={len(rec['oov_toks'])}" if rec["oov_toks"] else "tokOK"
        len_flag = f"LEN={rec['n_selfies_toks']}{'>72!' if rec['exceeds_maxlen'] else ''}"
        fv = lambda x: f"{x:6.2f}" if x is not None else "   n/a"
        print(
            f"  {rec['source']:15s} {tgt:4s} {rec['label']:24s} | HA={rec['heavy_atoms']:2d} {len_flag:9s} {oov_flag:6s} "
            f"ZINCtan={rec['max_zinc_tan']:.2f} | OrigV={fv(v_orig)} | "
            f"v2G: Tan={rt2.get('greedy_tan',0):.2f} HA={rt2.get('greedy_ha',0):2d} V={fv(v_g)} | "
            f"v2LC32: Tan={rt2.get('latcons32_tan',0):.2f} V={fv(v_lc)} (s32max={rt2.get('sample32_best_tan',0):.2f}) | "
            f"z256: Tan={rt256.get('greedy_tan',0):.2f} V={fv(v_256)}",
            flush=True,
        )

    # Aggregate summary by group
    for grp in ["stage3c_v32", "stage3b_twotier", "crystal_ref"]:
        sub = [r for r in results if r["source"] == grp]
        if not sub:
            continue
        t_v2g = np.mean([r["roundtrips"]["chem_v2_z160"]["greedy_tan"] for r in sub])
        t_v2lc = np.mean([r["roundtrips"]["chem_v2_z160"]["latcons32_tan"] for r in sub])
        t_256 = np.mean([r["roundtrips"]["z256_denoise"]["greedy_tan"] for r in sub])
        v0 = [r["redocked_vina"] for r in sub if r["redocked_vina"] is not None]
        vg = [r["roundtrips"]["chem_v2_z160"]["greedy_vina"] for r in sub if r["roundtrips"]["chem_v2_z160"]["greedy_vina"] is not None]
        vlc = [r["roundtrips"]["chem_v2_z160"]["latcons32_vina"] for r in sub if r["roundtrips"]["chem_v2_z160"]["latcons32_vina"] is not None]
        oov_n = sum(1 for r in sub if r["oov_toks"])
        len_n = sum(1 for r in sub if r["exceeds_maxlen"])
        print(
            f"\n[SUMMARY {grp:15s} n={len(sub)}] OOV={oov_n}/{len(sub)} >72tok={len_n}/{len(sub)} "
            f"meanZINCtan={np.mean([r['max_zinc_tan'] for r in sub]):.3f} | "
            f"RT Tan: v2_greedy={t_v2g:.3f}, v2_LC32={t_v2lc:.3f}, z256={t_256:.3f} | "
            f"Mean Vina: Orig={np.mean(v0):.2f}, v2_greedy={np.mean(vg):.2f}, v2_LC32={np.mean(vlc):.2f}",
            flush=True,
        )

    out_p = ROOT / "results/diag1_vae_decoder_ceiling.json"
    out_p.write_text(json.dumps({"elapsed_s": round(time.time() - t0, 1), "items": results}, indent=2) + "\n")
    print(f"Saved {out_p} in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()

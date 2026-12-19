"""Stage 5B (MYPC RTX 4080): Strict Multi-Oracle Held-Out Cross-Evaluation.

Evaluates ALL Phase 2 paired runs (15 endpoints: 3 BRD4 + 2 2P15 starts x {gru_latent,
ergodic_graph, hybrid_gru_graph}), their unoptimized clean GRU starts, crystal binders,
AND key v3.2 endpoints on THREE independent held-out oracle families:
  1. Independent-seed Boltz-2 (seed=42, full 3 recycling steps, 50 sampling steps):
     - Exact directional ipSAE (d0 = 1.24*(L-15)^(1/3) - 1.8)
     - ipTM, confidence_score, AffProb, AffVal
     - 3D Pocket-Contact Jaccard vs crystal complex + H-bond list
     (automatically deletes bulky .npz intermediates after scoring to preserve WSL disk)
  2. Independent 2-seed GNINA (seeds 7771 & 7772, exhaustiveness=8):
     - vina_2s_mean, vina_2s_best, cnn_score_2s, cnn_aff_2s
  3. Orthogonal unseen structure oracle: Protenix Base v1.0.0 (bf16, 4 recycles, seed=29):
     - pxbase_contact, pxbase_pocket_loss (NEVER used in v3.2 or Phase 2 optimization!)
  4. Chemistry & similarity: QED, official Ertl SA, 2D Morgan Tanimoto, 3D USRCAT.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

os.environ["LAYERNORM_TYPE"] = "torch"
os.environ["FUSED_DROPOUT_RESIDUAL"] = "False"
os.environ["PROTENIX_ROOT_DIR"] = "/opt/bachelor-latent-study-20261217/official-px"
os.chdir("/opt/bachelor-latent-study-20261217/official-px")

import numpy as np
import torch
from ml_collections import ConfigDict
from rdkit import Chem, DataStructs, rdBase
from rdkit.Chem import AllChem, QED, RDConfig, rdMolDescriptors

rdBase.DisableLog("rdApp.*")
sys.path.append(os.path.join(RDConfig.RDContribDir, "SA_Score"))
import sascorer  # type: ignore

STUDY = Path("/opt/bachelor-latent-study-20261217")
WORK = STUDY / "research-v3-20261218"
DEST = WORK / "stage5b_heldout"
BASE = "/opt/bachelor-research-20261022"
GNINA = f"{BASE}/bin/gnina"
BOLTZ_BIN = f"{BASE}/venv-boltz/bin/boltz"
BOLTZ_CACHE = f"{BASE}/assets/boltz-cache"

for p in [
    str(STUDY / "decoder_protein"),
    str(STUDY / "flua-architecture-fallback-1217"),
    str(STUDY / "flua-architecture-fallback-1217" / "size-training"),
    "/opt/vae-validity-20261215",
    str(STUDY / "official-px" / "feature-deps"),
    str(STUDY / "official-px"),
    str(STUDY / "native_t4l"),
    str(STUDY),
    str(STUDY / "fixed_pc"),
    str(STUDY / "fixed_pc" / "archive_code"),
    str(STUDY / "fluorescein-hallucination-v1"),
]:
    if p not in sys.path:
        sys.path.insert(0, p)

GNINA_ENV = {
    "PATH": "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin",
    "HOME": "/root",
    "LD_LIBRARY_PATH": ":".join([
        "/opt/bachelor-latent-study-20261217/official-px/venv/lib/python3.12/site-packages/nvidia/nccl/lib",
        "/opt/bachelor-latent-study-20261217/official-px/venv/lib/python3.12/site-packages/nvidia/nvtx/lib",
        "/opt/bachelor-latent-study-20261217/official-px/venv/lib/python3.12/site-packages/nvidia/curand/lib",
        "/opt/bachelor-latent-study-20261217/official-px/venv/lib/python3.12/site-packages/nvidia/cuda_cupti/lib",
        "/opt/bachelor-latent-study-20261217/official-px/venv/lib/python3.12/site-packages/nvidia/cufft/lib",
        "/opt/bachelor-latent-study-20261217/official-px/venv/lib/python3.12/site-packages/nvidia/nvjitlink/lib",
        "/opt/bachelor-latent-study-20261217/official-px/venv/lib/python3.12/site-packages/nvidia/cublas/lib",
        "/opt/bachelor-latent-study-20261217/official-px/venv/lib/python3.12/site-packages/nvidia/cusparse/lib",
        "/opt/bachelor-latent-study-20261217/official-px/venv/lib/python3.12/site-packages/nvidia/cusolver/lib",
        "/opt/bachelor-latent-study-20261217/official-px/venv/lib/python3.12/site-packages/nvidia/cudnn/lib",
        "/opt/bachelor-latent-study-20261217/official-px/venv/lib/python3.12/site-packages/nvidia/cuda_runtime/lib",
        "/opt/bachelor-latent-study-20261217/official-px/venv/lib/python3.12/site-packages/nvidia/cuda_nvrtc/lib",
        "/opt/bachelor-latent-study-20261217/official-px/venv/lib/python3.12/site-packages/nvidia/cufile/lib",
    ]),
}

BOLTZ_ENV = {
    "PATH": "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin",
    "HOME": "/root",
    "LD_LIBRARY_PATH": f"{BASE}/venv-neat311/lib/python3.11/site-packages/nvidia/cu13/lib:{BASE}/venv-neat311/lib/python3.11/site-packages/torch/lib",
    "OMP_NUM_THREADS": "2",
    "MKL_NUM_THREADS": "2",
    "OPENBLAS_NUM_THREADS": "1",
    "PYTHONHASHSEED": "0",
    "WANDB_MODE": "disabled",
    "PYTHONDONTWRITEBYTECODE": "1",
}


def load_target_cfg(tname: str) -> dict:
    if tname == "brd4":
        pdir = STUDY / "brd4-benchmark-20261218" / "fixture"
        pocket = json.loads((pdir / "pocket.json").read_text())
        return {
            "pdb": str(pdir / "protein.pdb"),
            "sdf": str(pdir / "reference.sdf"),
            "seq": pocket["protein_sequence"],
            "pocket": pocket,
        }
    pdir = STUDY / "dbmol7-fixtures" / tname
    pocket = json.loads((pdir / "pocket.json").read_text())
    return {
        "pdb": str(pdir / "protein.pdb"),
        "sdf": str(pdir / "reference.sdf"),
        "seq": pocket["protein_sequence"],
        "pocket": pocket,
    }


def parse_pdb_contacts(pdb_path: Path, cutoff: float = 4.0) -> tuple[set[str], list[tuple[float, str, str]]]:
    prot, lig = [], []
    for line in pdb_path.read_text().splitlines():
        if line.startswith("ATOM"):
            resn = line[17:20].strip()
            resi = int(line[22:26])
            aname = line[12:16].strip()
            elem = (line[76:78].strip() or aname[0]).upper()
            prot.append((resn, resi, aname, elem, float(line[30:38]), float(line[38:46]), float(line[46:54])))
        elif line.startswith("HETATM"):
            aname = line[12:16].strip()
            elem = (line[76:78].strip() or aname[0]).upper()
            if elem != "H":
                lig.append((aname, elem, float(line[30:38]), float(line[38:46]), float(line[46:54])))
    contacts = set()
    hbonds = []
    for resn, resi, aname, pelem, px, py, pz in prot:
        for laname, lelem, lx, ly, lz in lig:
            dist = math.sqrt((px - lx) ** 2 + (py - ly) ** 2 + (pz - lz) ** 2)
            if dist <= cutoff:
                contacts.add(f"{resn}{resi}")
            if dist <= 3.5 and pelem in ("N", "O") and lelem in ("N", "O"):
                hbonds.append((round(dist, 2), f"{resn}{resi}.{aname}", f"LIG.{laname}"))
    hbonds.sort()
    return contacts, hbonds[:10]


def compute_ipsae_from_pae(pae_npz: Path, prot_len: int, pae_cut: float = 10.0) -> float:
    data = np.load(pae_npz)
    pae = data["pae"] if "pae" in data else data[list(data.keys())[0]]
    if pae.ndim == 3:
        pae = pae[0]
    n_tot = pae.shape[0]
    if n_tot <= prot_len:
        return 0.0
    sub_pl = pae[:prot_len, prot_len:]
    sub_lp = pae[prot_len:, :prot_len]

    def dir_score(mat):
        best = 0.0
        for row in mat:
            valid = row[row < pae_cut]
            n0 = len(valid)
            if n0 == 0:
                continue
            d0 = max(1.0, 1.24 * (max(n0, 16) - 15) ** (1.0 / 3.0) - 1.8)
            val = float(np.mean(1.0 / (1.0 + (valid / d0) ** 2)))
            if val > best:
                best = val
        return best

    return round(max(dir_score(sub_pl), dir_score(sub_lp)), 4)


def heldout_boltz2(tname: str, seq: str, smi: str, cache_dir: Path) -> dict:
    h = hashlib.sha256(f"heldout42:{tname}:{smi}".encode()).hexdigest()[:20]
    case_dir = cache_dir / f"{tname}_{h}"
    case_dir.mkdir(exist_ok=True, parents=True)
    rpath = case_dir / "heldout_boltz42.json"
    if rpath.exists():
        return json.loads(rpath.read_text())
    ypath = case_dir / f"{tname}_{h}.yaml"
    ypath.write_text(
        "version: 1\n"
        "sequences:\n"
        "  - protein:\n"
        "      id: A\n"
        f"      sequence: {seq}\n"
        "      msa: empty\n"
        "  - ligand:\n"
        "      id: B\n"
        f"      smiles: '{smi}'\n"
        "properties:\n"
        "  - affinity:\n"
        "      binder: B\n"
    )
    pred_dir = case_dir / "pred"
    cmd = [
        BOLTZ_BIN, "predict", str(ypath),
        "--cache", BOLTZ_CACHE, "--out_dir", str(pred_dir),
        "--accelerator", "gpu", "--model", "boltz2",
        "--recycling_steps", "3", "--sampling_steps", "50", "--diffusion_samples", "1",
        "--sampling_steps_affinity", "50", "--diffusion_samples_affinity", "1",
        "--affinity_mw_correction", "--seed", "42", "--no_kernels",
        "--output_format", "pdb", "--num_workers", "0", "--write_full_pae",
    ]
    t0 = time.monotonic()
    try:
        subprocess.run(cmd, env=BOLTZ_ENV, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True, timeout=420)
        aff_f = list(pred_dir.rglob("affinity_*.json"))
        cnf_f = list(pred_dir.rglob("confidence_*.json"))
        pae_f = list(pred_dir.rglob("pae_*.npz"))
        pdb_f = list(pred_dir.rglob("*_model_0.pdb"))
        ad = json.loads(aff_f[0].read_text()) if aff_f else {}
        cd = json.loads(cnf_f[0].read_text()) if cnf_f else {}
        ipsae = compute_ipsae_from_pae(pae_f[0], len(seq)) if pae_f else 0.0
        contacts, hbonds = parse_pdb_contacts(pdb_f[0]) if pdb_f else (set(), [])
        # Clean bulky .npz files immediately to keep WSL disk flat
        for npz_p in pred_dir.rglob("*.npz"):
            try:
                npz_p.unlink()
            except Exception:
                pass
        out = {
            "status": "ok",
            "sec": round(time.monotonic() - t0, 1),
            "ipsae_s42": ipsae,
            "iptm_s42": round(float(cd.get("iptm", 0.0)), 4),
            "conf_s42": round(float(cd.get("confidence_score", 0.0)), 4),
            "aff_prob_s42": round(float(ad.get("affinity_probability_binary", 0.0)), 4),
            "aff_val_s42": round(float(ad.get("affinity_pred_value", 9.0)), 3),
            "contacts": sorted(contacts),
            "hbonds": hbonds,
        }
    except Exception as e:
        out = {"status": "failed", "reason": str(e)}
    rpath.write_text(json.dumps(out, indent=2))
    return out


def heldout_gnina_2seed(tname: str, smi: str, cache_dir: Path, pdb_str: str, sdf_str: str) -> dict:
    h = hashlib.sha256(f"gn2:{tname}:{smi}".encode()).hexdigest()[:20]
    folder = cache_dir / f"{tname}_{h}"
    folder.mkdir(exist_ok=True, parents=True)
    rpath = folder / "gnina_heldout.json"
    if rpath.exists():
        return json.loads(rpath.read_text())
    try:
        m = Chem.MolFromSmiles(smi)
        mh = Chem.AddHs(m)
        params = AllChem.ETKDGv3()
        params.randomSeed = 99911
        if AllChem.EmbedMolecule(mh, params) != 0:
            params.useRandomCoords = True
            AllChem.EmbedMolecule(mh, params)
        if AllChem.UFFHasAllMoleculeParams(mh):
            AllChem.UFFOptimizeMolecule(mh, maxIters=200)
        in_sdf = folder / "in.sdf"
        with Chem.SDWriter(str(in_sdf)) as w:
            w.write(mh)
        vinas, cnns, cnna = [], [], []
        for seed in (7771, 7772):
            out_sdf = folder / f"out_{seed}.sdf"
            cmd = [
                GNINA, "-r", pdb_str, "-l", str(in_sdf),
                "--autobox_ligand", sdf_str, "--autobox_add", "4",
                "--cnn_scoring", "rescore", "--scoring", "vina", "--no_gpu",
                "--seed", str(seed), "--cpu", "4", "--exhaustiveness", "8", "--num_modes", "1",
                "-o", str(out_sdf),
            ]
            subprocess.run(cmd, env=GNINA_ENV, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True, timeout=240)
            pose = Chem.SDMolSupplier(str(out_sdf))[0]
            if pose is not None:
                vinas.append(float(pose.GetProp("minimizedAffinity")))
                cnns.append(float(pose.GetProp("CNNscore")))
                cnna.append(float(pose.GetProp("CNNaffinity")))
        out = {
            "status": "ok" if vinas else "failed",
            "vina_2s_mean": round(sum(vinas) / len(vinas), 3) if vinas else 0.0,
            "vina_2s_best": round(min(vinas), 3) if vinas else 0.0,
            "cnn_score_2s": round(sum(cnns) / len(cnns), 4) if cnns else 0.0,
            "cnn_aff_2s": round(sum(cnna) / len(cnna), 3) if cnna else 0.0,
        }
    except Exception as e:
        out = {"status": "failed", "reason": str(e)}
    rpath.write_text(json.dumps(out, indent=2))
    return out


def chem_and_sim(smi: str, ref_mol) -> dict:
    m = Chem.MolFromSmiles(smi)
    fp = AllChem.GetMorganFingerprintAsBitVect(m, 2, nBits=2048)
    ref_fp = AllChem.GetMorganFingerprintAsBitVect(ref_mol, 2, nBits=2048)
    ref_h = Chem.AddHs(ref_mol, addCoords=True)
    if ref_h.GetNumConformers() == 0:
        AllChem.EmbedMolecule(ref_h, AllChem.ETKDGv3())
    ref_usr = rdMolDescriptors.GetUSRCAT(ref_h)
    mh = Chem.AddHs(m)
    cids = list(AllChem.EmbedMultipleConfs(mh, numConfs=5, params=AllChem.ETKDGv3()))
    best_usr = max(rdMolDescriptors.GetUSRScore(ref_usr, rdMolDescriptors.GetUSRCAT(mh, confId=cid)) for cid in cids) if cids else 0.0
    return {
        "qed": round(float(QED.qed(m)), 4),
        "ertl_sa": round(float(sascorer.calculateScore(m)), 3),
        "morgan_ref": round(float(DataStructs.TanimotoSimilarity(ref_fp, fp)), 4),
        "usrcat_ref": round(float(best_usr), 4),
        "atoms": m.GetNumHeavyAtoms(),
        "rings": rdMolDescriptors.CalcNumRings(m),
        "arom_rings": rdMolDescriptors.CalcNumAromaticRings(m),
        "net_charge": Chem.GetFormalCharge(m),
    }


def load_protenix_base():
    import hard_native  # type: ignore
    from configs.configs_base import configs as base_cfg  # type: ignore
    from configs.configs_data import data_configs  # type: ignore
    from configs.configs_inference import inference_configs  # type: ignore
    from configs.configs_model_type import model_configs  # type: ignore
    from protenix.config.config import parse_configs  # type: ignore
    from protenix.model.protenix import Protenix  # type: ignore

    ckpt_path = STUDY / "official-px" / "checkpoint" / "protenix_base_default_v1.0.0.pt"
    config = parse_configs(
        {**base_cfg, "data": data_configs, **inference_configs, "model_name": "protenix_base_default_v1.0.0"},
        fill_required_with_null=True,
    )
    config.update(ConfigDict(model_configs["protenix_base_default_v1.0.0"]))
    config.seeds = [29]
    config.model.N_cycle = 4
    config.sample_diffusion.N_sample = 1
    config.sample_diffusion.N_step = 25
    config.dtype = "bf16"
    config.use_msa = False
    config.use_template = False
    config.use_rna_msa = False
    config.use_seeds_in_json = False
    config.triangle_attention = "torch"
    config.triangle_multiplicative = "torch"
    config.enable_diffusion_shared_vars_cache = True
    config.enable_efficient_fusion = False
    config.enable_tf32 = False
    config.need_atom_confidence = True
    config.sample_diffusion.guidance.enable = False
    model = Protenix(config)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    params = {k.removeprefix("module."): v for k, v in ckpt["model"].items()}
    model.load_state_dict(params, strict=False)
    model.eval()
    model = model.to(device="cuda", dtype=torch.bfloat16)
    return model, hard_native


def score_protenix_base_batch(items: list[dict], target_cfgs: dict, px_cache: Path) -> dict:
    from native_forward import contact_matrix, scores  # type: ignore
    from protenix.utils.seed import seed_everything  # type: ignore

    px_cache.mkdir(exist_ok=True, parents=True)
    # Check if everything is already cached
    need_model = []
    cached = {}
    for it in items:
        key = f"{it['target']}_{hashlib.sha256(it['smiles'].encode()).hexdigest()[:20]}"
        fp = px_cache / f"{key}.json"
        if fp.exists():
            cached[it["id"]] = json.loads(fp.read_text())
        else:
            need_model.append((it, key, fp))
    if not need_model:
        return cached

    print(f"=== Loading Protenix Base v1.0.0 for {len(need_model)} uncached complexes ===", flush=True)
    model, hard_native = load_protenix_base()
    for tname, cfg in target_cfgs.items():
        seq = cfg["seq"]
        hard_native.SEQUENCES[hashlib.sha256(seq.encode()).hexdigest()] = tname
    tmp_dir = px_cache / "tmp_feat"
    tmp_dir.mkdir(exist_ok=True, parents=True)

    for idx, (it, key, fp) in enumerate(need_model, 1):
        tname = it["target"]
        cfg = target_cfgs[tname]
        seq = cfg["seq"]
        pocket_idx = [r["sequence_position"] - 1 for r in cfg["pocket"]["residues"]]
        pocket = torch.tensor(pocket_idx, device="cuda")
        t0 = time.monotonic()
        try:
            with torch.no_grad():
                x, _, _, _, _, chunk = hard_native.ordered_features(model, it["smiles"], seq, tmp_dir)
                seed_everything(29, deterministic=False)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    _, _, z = model.get_pairformer_output(x, 4, inplace_safe=False, chunk_size=chunk, mc_dropout=False)
                    mat = contact_matrix(model, z.float(), len(seq), pocket)
                contact, pocket_loss = scores(mat).cpu().tolist()
            out = {
                "status": "ok",
                "pxbase_contact": round(float(contact), 4),
                "pxbase_pocket_loss": round(float(pocket_loss), 4),
                "sec": round(time.monotonic() - t0, 2),
            }
        except Exception as e:
            out = {"status": "failed", "reason": str(e)}
        fp.write_text(json.dumps(out, indent=2))
        cached[it["id"]] = out
        print(f"  [PX-Base {idx}/{len(need_model)}] {it['id']} ({tname}): contact={out.get('pxbase_contact')} ploss={out.get('pxbase_pocket_loss')} ({out.get('sec')}s)", flush=True)

    del model
    torch.cuda.empty_cache()
    return cached


def build_manifest() -> list[dict]:
    items = []
    seen_ids = set()

    def add_item(item_id, group, target, arm, start_id, smiles, opt_outer=None):
        if item_id in seen_ids or not smiles:
            return
        seen_ids.add(item_id)
        items.append({
            "id": item_id, "group": group, "target": target,
            "arm": arm, "start_id": start_id, "smiles": smiles, "opt_outer": opt_outer,
        })

    # 1. All Phase 2 paired runs (BRD4 & 2P15) + their unoptimized starts
    p2_dir = WORK / "stage5_phase2_gru_vs_graph"
    starts_added = set()
    for jf in sorted(p2_dir.glob("run_*.json")):
        d = json.loads(jf.read_text())
        t = d["target"]
        sid = d["start_id"]
        arm = d["arm"]
        if (t, sid) not in starts_added:
            starts_added.add((t, sid))
            add_item(f"start_{t}_{sid}", "phase2_start", t, "unoptimized_start", sid, d["start"])
        opt_out = d.get("final", {}).get("outer")
        add_item(d["label"], f"phase2_{arm}", t, arm, sid, d["end"], opt_out)

    # 2. Crystal binders for BRD4 and 2P15 (and 2IOK, 3ZME for v3.2 cross-check)
    for t in ("brd4", "2p15", "2iok", "3zme"):
        cfg = load_target_cfg(t)
        rm = Chem.SDMolSupplier(cfg["sdf"])[0]
        rsmi = Chem.MolToSmiles(Chem.RemoveHs(rm), isomericSmiles=True)
        add_item(f"crystal_{t}", "crystal", t, "crystal", "crystal", rsmi)

    # 3. Also include v3.2 BRD4/DBMol winners from stage3c_v32 on mypc for orthogonal Protenix Base scoring
    v32_dir = WORK / "stage3c_v32"
    if v32_dir.exists():
        for jf in sorted(v32_dir.glob("run_*.json")):
            d = json.loads(jf.read_text())
            add_item(
                d["label"],
                f"v32_{d.get('mode', 'linear')}_{'chg' if d.get('allow_charges') else 'neu'}",
                d["target"],
                f"v32_{d.get('mode', 'linear')}",
                d["start_id"],
                d["end"],
                d.get("final", {}).get("outer"),
            )
    return items


def main():
    DEST.mkdir(exist_ok=True, parents=True)
    items = build_manifest()
    print(f"=== Stage 5B Strict Multi-Oracle Held-Out Audit: {len(items)} complexes ===", flush=True)
    (DEST / "stage5b_manifest.json").write_text(json.dumps(items, indent=2))

    targets_seen = sorted({it["target"] for it in items})
    target_cfgs = {t: load_target_cfg(t) for t in targets_seen}

    bz_cache = DEST / "boltz_s42_cache"
    gn_cache = DEST / "gnina_2s_cache"
    px_cache = DEST / "pxbase_cache"

    # Phase A: Independent Boltz-2 (seed=42) + 2-seed GNINA (exhaustiveness=8)
    ref_contacts = {}
    for t in targets_seen:
        cfg = target_cfgs[t]
        rm = Chem.SDMolSupplier(cfg["sdf"])[0]
        rsmi = Chem.MolToSmiles(Chem.RemoveHs(rm), isomericSmiles=True)
        rbz = heldout_boltz2(t, cfg["seq"], rsmi, bz_cache)
        ref_contacts[t] = set(rbz.get("contacts", []))
        print(f"[REF {t}] ipSAE={rbz.get('ipsae_s42')} ipTM={rbz.get('iptm_s42')} affP={rbz.get('aff_prob_s42')} contacts={len(ref_contacts[t])}", flush=True)

    rows = []
    for idx, it in enumerate(items, 1):
        t = it["target"]
        cfg = target_cfgs[t]
        rm = Chem.SDMolSupplier(cfg["sdf"])[0]
        bz = heldout_boltz2(t, cfg["seq"], it["smiles"], bz_cache)
        gn = heldout_gnina_2seed(t, it["smiles"], gn_cache, cfg["pdb"], cfg["sdf"])
        ch = chem_and_sim(it["smiles"], rm)
        cset = set(bz.get("contacts", []))
        rc = ref_contacts[t]
        jacc = round(len(cset & rc) / max(1, len(cset | rc)), 4) if (cset or rc) else 0.0
        row = {
            **it,
            "boltz_s42": bz,
            "gnina_2s": gn,
            "chem": ch,
            "pocket_jaccard_vs_crystal": jacc,
        }
        rows.append(row)
        print(
            f"  [{idx:2d}/{len(items)}] {it['id']:38s} | V2s={gn.get('vina_2s_mean'):6.2f} "
            f"CNN={gn.get('cnn_score_2s'):.3f} ipSAE={bz.get('ipsae_s42'):.3f} "
            f"ipTM={bz.get('iptm_s42'):.3f} AffP={bz.get('aff_prob_s42'):.3f} "
            f"PktJ={jacc:.3f} SA={ch['ertl_sa']:.2f} QED={ch['qed']:.2f}",
            flush=True,
        )

    # Phase B: Orthogonal unseen Protenix Base v1.0.0 across ALL items
    px_map = score_protenix_base_batch(items, target_cfgs, px_cache)
    for row in rows:
        row["pxbase_unseen"] = px_map.get(row["id"], {})

    out_path = DEST / "stage5b_heldout_results.json"
    out_path.write_text(json.dumps(rows, indent=2))
    (DEST / "done.txt").write_text("STAGE5B_HELDOUT_DONE\n")
    print(f"=== STAGE5B_HELDOUT_DONE ({len(rows)} complexes saved to {out_path}) ===", flush=True)


if __name__ == "__main__":
    main()

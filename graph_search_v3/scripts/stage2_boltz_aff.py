"""Stage 2 Part 2: Boltz-2 Confidence (ipSAE + ipTM) AND Boltz-2 Affinity (boltz2_aff.ckpt) across all 4 targets."""
import json, subprocess, sys, time
from pathlib import Path
from rdkit import Chem, rdBase
rdBase.DisableLog("rdApp.*")

STUDY = Path("/opt/bachelor-latent-study-20261217")
BASE = Path("/opt/bachelor-research-20261022")
DEST = STUDY / "research-v3-20261218" / "stage2_oracle_audit"
BOLTZ_BIN = BASE / "venv-boltz" / "bin" / "boltz"
BOLTZ_CACHE = BASE / "assets" / "boltz-cache"

sys.path.insert(0, str(STUDY / "compact-native-boltz29"))
import pc_native_directional as native
from pc_native_input_audit import content, input_body
import hashlib


def run_boltz_affinity(tname: str, seq: str, item: dict, out_root: Path) -> dict:
    """Run Boltz-2 with affinity prediction enabled (predicts ipTM + affinity_pred_value + affinity_probability_binary)."""
    cid = f"{tname}_{item['id']}"
    case_dir = out_root / cid
    case_dir.mkdir(exist_ok=True, parents=True)
    res_json = case_dir / "aff_summary.json"
    if res_json.exists():
        return json.loads(res_json.read_text())

    smi = item["smiles"]
    yaml_text = (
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
    ypath = case_dir / f"{cid}.yaml"
    ypath.write_text(yaml_text)
    pred_dir = case_dir / "pred"
    cmd = [
        str(BOLTZ_BIN), "predict", str(ypath),
        "--cache", str(BOLTZ_CACHE),
        "--out_dir", str(pred_dir),
        "--accelerator", "gpu",
        "--model", "boltz2",
        "--recycling_steps", "1",
        "--sampling_steps", "25",
        "--diffusion_samples", "1",
        "--sampling_steps_affinity", "25",
        "--diffusion_samples_affinity", "1",
        "--affinity_mw_correction",
        "--seed", "29",
        "--no_kernels",
        "--output_format", "pdb",
        "--num_workers", "0",
    ]
    t0 = time.monotonic()
    try:
        subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True, timeout=300)
        # Find affinity_*.json and confidence_*.json
        aff_files = list(pred_dir.rglob("affinity_*.json"))
        conf_files = list(pred_dir.rglob("confidence_*.json"))
        aff_data = json.loads(aff_files[0].read_text()) if aff_files else {}
        conf_data = json.loads(conf_files[0].read_text()) if conf_files else {}
        out = {
            "status": "ok",
            "sec": round(time.monotonic() - t0, 1),
            "iptm": conf_data.get("iptm"),
            "ptm": conf_data.get("ptm"),
            "confidence_score": conf_data.get("confidence_score"),
            "affinity_pred_value": aff_data.get("affinity_pred_value"),
            "affinity_probability_binary": aff_data.get("affinity_probability_binary"),
        }
    except Exception as e:
        out = {"status": "failed", "reason": str(e)}
    res_json.write_text(json.dumps(out, indent=2))
    return out


def main():
    meta = json.loads((DEST / "panel.json").read_text())
    panel = meta["panel"]
    targets = meta["targets"]

    # 1. Standard Boltz-2 seed-29 directional ipSAE + ipTM
    native.OUT = DEST / "boltz29_ipsae"
    native.OUT.mkdir(exist_ok=True, parents=True)
    ipsae_out = {}
    aff_out = {}
    t0 = time.monotonic()
    for tname, tinfo in targets.items():
        seq = tinfo["seq"]
        ipsae_out[tname] = {}
        aff_out[tname] = {}
        for i, item in enumerate(panel, 1):
            smi = item["smiles"]
            m = Chem.MolFromSmiles(smi)
            can = Chem.MolToSmiles(m)
            row = dict(id=f"{tname}_{item['id']}", smiles=can, atoms=m.GetNumHeavyAtoms())
            key = hashlib.sha256(content(input_body(seq, can))).hexdigest()
            try:
                ipsae_out[tname][item["id"]] = native.measure(row, seq, key, audit=False)
            except Exception as e:
                ipsae_out[tname][item["id"]] = {"status": "failed", "reason": str(e)}
            aff_out[tname][item["id"]] = run_boltz_affinity(tname, seq, item, DEST / "boltz2_affinity")
            if i % 4 == 0 or i == len(panel):
                a = aff_out[tname][item["id"]]
                b = ipsae_out[tname][item["id"]]
                print(
                    f"  [Boltz2 {tname} {i}/{len(panel)}] {item['id']} ({time.monotonic()-t0:.0f}s) "
                    f"ipsae={b.get('ipsae2')} iptm={b.get('iptm')} aff_prob={a.get('affinity_probability_binary')} aff_val={a.get('affinity_pred_value')}",
                    flush=True,
                )
    (DEST / "boltz2_ipsae.json").write_text(json.dumps(ipsae_out, indent=2))
    (DEST / "boltz2_affinity.json").write_text(json.dumps(aff_out, indent=2))
    print("STAGE 2 PART 2 COMPLETE (Boltz-2 ipSAE + Affinity)", flush=True)


if __name__ == "__main__":
    main()

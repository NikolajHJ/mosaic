"""Iteration 3B Diagnostic: Can fast Boltz-2 AffinityModule (rec=0, 5 diffusion steps, ~3s/mol vs 18s/mol)
unlock high-R^2 `-AffV` screening alongside our rec=0 `z_pl` pose trunk (which already achieves ipSAE R^2=+0.60)?

Tests on 4ZZN seed64 (n=64) in ~3 minutes on mypc RTX 4080, comparing:
  - rec=0, sampling_steps_affinity=5  (~3s/mol)
  - rec=1, sampling_steps_affinity=10 (~6s/mol)
against full-fidelity seed64 ground truth (`aff_val`, `aff_prob`, `ipsae`).
"""
import argparse, hashlib, json, os, shutil, subprocess, tempfile, time
from pathlib import Path
import numpy as np

BOLTZ_BIN = Path(os.environ.get("APTS_BOLTZ_BIN", "/opt/bachelor-research-20261022/venv-boltz/bin/boltz"))
BOLTZ_CACHE = Path(os.environ.get("APTS_BOLTZ_CACHE", "/opt/bachelor-research-20261022/assets/boltz-cache"))
FIXTURE_ROOT = Path(os.environ.get("APTS_FIXTURES", "/opt/bachelor-latent-study-20261217"))


def spearman(x, y):
    rx = np.argsort(np.argsort(np.asarray(x, dtype=float))).astype(float)
    ry = np.argsort(np.argsort(np.asarray(y, dtype=float))).astype(float)
    rx -= rx.mean(); ry -= ry.mean()
    return float((rx @ ry) / (np.linalg.norm(rx) * np.linalg.norm(ry) + 1e-12))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", default="4zzn")
    ap.add_argument("--seed64-json", required=True)
    ap.add_argument("--n-sub", type=int, default=32)
    args = ap.parse_args()

    fdir = (FIXTURE_ROOT / "brd4-benchmark-20261218" / "fixture") if args.target == "brd4" else (FIXTURE_ROOT / "dbmol7-fixtures" / args.target)
    seq = json.loads((fdir / "pocket.json").read_text())["protein_sequence"]
    rows = [r for r in json.loads(Path(args.seed64_json).read_text()) if r.get("ok") and r.get("aff_val") is not None][: args.n_sub]

    for rec, steps in [(0, 5), (0, 10), (1, 5)]:
        bdir = Path(tempfile.mkdtemp(prefix=f"affprobe_r{rec}_s{steps}_", dir="/tmp"))
        yd, od = bdir / "y", bdir / "o"; yd.mkdir()
        cid2gt = {}
        for i, r in enumerate(rows):
            cid = f"m_{i:03d}"
            cid2gt[cid] = r
            (yd / f"{cid}.yaml").write_text(
                "version: 1\nsequences:\n"
                f"  - protein:\n      id: A\n      sequence: {seq}\n      msa: empty\n"
                f"  - ligand:\n      id: B\n      smiles: '{r['smiles']}'\n"
                "properties:\n  - affinity:\n      binder: B\n"
            )
        t0 = time.time()
        cmd = [
            str(BOLTZ_BIN), "predict", str(yd), "--out_dir", str(od), "--cache", str(BOLTZ_CACHE),
            "--accelerator", "gpu", "--model", "boltz2",
            "--recycling_steps", str(rec), "--sampling_steps", str(steps), "--diffusion_samples", "1",
            "--sampling_steps_affinity", str(steps), "--diffusion_samples_affinity", "1",
            "--affinity_mw_correction", "--seed", "17", "--no_kernels",
            "--preprocessing-threads", "8", "--num_workers", "2",
        ]
        subprocess.run(cmd, check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        el = time.time() - t0
        pred_root = od / f"boltz_results_{yd.name}" / "predictions"
        gt_av, pr_av, gt_ap, pr_ap = [], [], [], []
        for cid, r in cid2gt.items():
            afp = pred_root / cid / f"affinity_{cid}.json"
            if afp.exists():
                af = json.loads(afp.read_text())
                gt_av.append(-float(r["aff_val"])); pr_av.append(-float(af["affinity_pred_value"]))
                gt_ap.append(float(r["aff_prob"])); pr_ap.append(float(af["affinity_probability_binary"]))
        print(
            f"[{args.target.upper()} fast_aff rec={rec} steps={steps:2d}] {el/len(rows):.2f}s/mol (n={len(gt_av)}) | "
            f"Spearman(-AffV)={spearman(gt_av, pr_av):+.3f} R(-AffV)={np.corrcoef(gt_av, pr_av)[0,1]:+.3f} | "
            f"Spearman(AffP)={spearman(gt_ap, pr_ap):+.3f}",
            flush=True,
        )
        shutil.rmtree(bdir, ignore_errors=True)


if __name__ == "__main__":
    main()

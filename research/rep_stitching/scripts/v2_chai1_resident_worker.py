#!/usr/bin/env python3
"""Long-lived Resident Chai-1 (+MSA) GPU Worker (`venv-chai1`).

Eliminates cold Python/PyTorch/TorchScript/ESM/`.aligned.pqt` reloads between rounds
for standalone `Chai1-Only` and 3-way `Tri-Model (Boltz-2 + Protenix + Chai-1)` runs:
  - Memoizes Chai-1 TorchScript modules, protein ESM embeddings, and `.aligned.pqt` MSA contexts.
  - Handles both `trunks` (`num_trunk_recycles=1`, zero diffusion, ~1.5s/mol) and `fold`
    (full 3D diffusion `num_recycles`, `num_timesteps`, `seed`).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from pathlib import Path
from typing import Any

# Isolate protocol stdout immediately so Chai-1 / tqdm logs can never corrupt JSON-lines!
_PROTO_OUT = os.fdopen(os.dup(1), "w", buffering=1)
os.dup2(2, 1)
sys.stdout = sys.stderr

os.environ.setdefault("DISABLE_PANDERA_IMPORT_WARNING", "True")

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import torch

from v2_chai1_audit import _install_chai_cache, load_target_info, score_one_chai1
from v2_extract_chai1_trunks import extract_one_chai1_trunk


class ResidentChai1Worker:
    def __init__(self):
        torch.set_grad_enabled(False)
        torch.set_num_threads(4)
        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        _install_chai_cache()
        self._target_cache: dict[str, dict[str, Any]] = {}
        print(f"[RESIDENT-CHAI1] Ready on {self.device}", flush=True)

    def _get_tinfo(self, target: str) -> dict[str, Any]:
        k = target.lower()
        if k not in self._target_cache:
            self._target_cache[k] = load_target_info(k)
        return self._target_cache[k]

    @torch.no_grad()
    def handle_trunks(self, req: dict[str, Any]) -> dict[str, Any]:
        t0 = time.time()
        tgt = str(req["target"]).lower()
        smis = list(req["smiles"])
        cp = Path(req["cache_pt"])
        n_rec = int(req.get("n_recycles", 1))
        msa_dir = Path(req["msa_dir"]) if req.get("msa_dir") else None
        tinfo = self._get_tinfo(tgt)

        cp.parent.mkdir(parents=True, exist_ok=True)
        cache = torch.load(cp, map_location="cpu", weights_only=False) if cp.exists() else {}
        todo = [s for s in smis if s not in cache]
        n_ok = 0
        for smi in todo:
            try:
                cache[smi] = extract_one_chai1_trunk(tgt, smi, tinfo, msa_dir, n_rec, self.device)
                n_ok += 1
            except Exception as exc:
                print(f"[RESIDENT-CHAI1 trunks] ERR: {str(exc)[:140]}", flush=True)
        if todo:
            tmp = cp.with_suffix(".pt.tmp")
            torch.save(cache, tmp)
            tmp.replace(cp)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return {"ok": True, "n_extracted": n_ok, "n_cached": len(cache), "elapsed_s": round(time.time() - t0, 2)}

    @torch.no_grad()
    def handle_fold(self, req: dict[str, Any]) -> dict[str, Any]:
        t0 = time.time()
        tgt = str(req["target"]).lower()
        smis = list(req["smiles"])
        n_rec = int(req.get("n_recycles", 2))
        n_steps = int(req.get("n_timesteps", 50))
        seed = int(req.get("seed", 42))
        msa_dir = Path(req["msa_dir"]) if req.get("msa_dir") else None
        tinfo = self._get_tinfo(tgt)

        rows: dict[str, dict[str, Any]] = {}
        for smi in smis:
            try:
                res = score_one_chai1(
                    tgt, smi, tinfo, msa_dir,
                    num_recycles=n_rec, num_timesteps=n_steps, seed=seed,
                    device=str(self.device),
                )
                rows[smi] = {"smiles": smi, **res}
            except Exception as exc:
                rows[smi] = {"smiles": smi, "chai1_ok": False, "chai1_err": str(exc)[:160]}
                print(f"[RESIDENT-CHAI1 fold] ERR: {str(exc)[:140]}", flush=True)
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        return {"ok": True, "rows": rows, "elapsed_s": round(time.time() - t0, 2)}


def main():
    ap = argparse.ArgumentParser()
    ap.parse_args()
    worker = ResidentChai1Worker()
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
            cmd = req.get("cmd")
            if cmd == "ping":
                resp = {"ok": True, "info": {"device": str(worker.device)}}
            elif cmd == "trunks":
                resp = worker.handle_trunks(req)
            elif cmd == "fold":
                resp = worker.handle_fold(req)
            elif cmd == "quit":
                _PROTO_OUT.write(json.dumps({"ok": True}) + "\n")
                _PROTO_OUT.flush()
                break
            else:
                resp = {"ok": False, "error": f"Unknown cmd: {cmd}"}
        except Exception as exc:
            resp = {"ok": False, "error": str(exc), "traceback": traceback.format_exc()}
        _PROTO_OUT.write(json.dumps(resp) + "\n")
        _PROTO_OUT.flush()


if __name__ == "__main__":
    main()

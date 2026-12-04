"""Audit the registered pilot arms before any other GPU worker may start."""

import argparse
import base64
import gzip
import hashlib
import json
import math
import os
import struct
from pathlib import Path


def require(condition, message):
    if not condition:
        raise ValueError(message)


def validate(record, config, manifest, job):
    require(
        record["manifest"] == manifest and record["config"] == config,
        "Source or configuration mismatch",
    )
    require(
        record["job"] == str(job) and record["index"] == 1, "Wrong pilot job or slot"
    )
    require(
        record["finished"] is True
        and not record["errors"]
        and record["shutdown"] == "graceful",
        "Pilot did not finish cleanly",
    )
    require(
        "V100" in record["hardware"] and "Exclusive_Process" in record["hardware"],
        "Unexpected hardware",
    )
    require(
        config["seed_base"]
        <= record["seed"]
        < config["seed_base"] + config["draws_per_slot"]
        and len(set(record["slots"])) == 25
        and record["founder"]["valid"],
        "Invalid starting point",
    )

    def latent(r):
        z = struct.unpack("<256f", base64.b64decode(r["latent"], validate=True))
        require(all(map(math.isfinite, z)), "Nonfinite latent")
        return z

    methods = ("newton", "guarded", "plain")
    if config.get("scorer") == "base":
        require(record["native"]["model"]["model_alias"] == "protenix_base_default_v1.0.0"
                and record["gpu_batch"] == 1, "Unexpected Base scorer")
        methods = ("newton",)
    require(set(record["arms"]) == set(methods), "Unexpected method set")
    summary = {}
    for method in methods:
        prev = record["founder"]
        z = latent(prev)
        accepted = 0
        rows = record["arms"][method]
        require(len(rows) == config["updates"], f"{method}: incomplete updates")
        for i, r in enumerate(rows, 1):
            require(
                r["step"] == i
                and all(
                    math.isfinite(r[k])
                    for k in ("soft", "hard", "center", "gradient_norm")
                ),
                f"{method} {i}: invalid loss, gradient or update",
            )
            require(abs(r["center"] - prev["soft"]) <= 2e-5, "Center does not replay")
            require(bool(r["smiles"]) == r["valid"], "Inconsistent chemical validity")
            current = latent(r)
            length = math.sqrt(sum((a - b) ** 2 for a, b in zip(z, current)))
            require(
                abs(length - r["step_norm"]) < 1e-5 and (length > 0) == r["accepted"],
                "Inconsistent displacement",
            )
            expected = 32 if method == "newton" and r["gradient_norm"] > 0 else 0
            require(r["probes"] == expected, "Wrong curvature probe count")
            if method == "plain":
                require(
                    not r["gradient_clipped"]
                    and not r["step_clipped"]
                    and r["trials"] == 0
                    and r["radius"] is None,
                    "Plain SGD had a safeguard enabled",
                )
                require(
                    math.isclose(
                        length,
                        config["sgd_lr"] * r["gradient_norm"],
                        abs_tol=1e-5,
                        rel_tol=1e-5,
                    ),
                    "Plain SGD step is not LR times gradient",
                )
            else:
                require(
                    r["gradient_clipped"]
                    == (r["gradient_norm"] > config["gradient_cap"])
                    and 0 < r["radius"] <= config["step_cap"]
                    and length <= r["radius"] + 1e-5
                    and 0 <= r["trials"] <= 9,
                    "Guarded arm violated its limits",
                )
                if r["accepted"]:
                    require(
                        r["trials"] >= 1
                        and r["scale"] == 2.0 ** (1 - r["trials"])
                        and r["trial_loss"] < r["center"]
                        and abs(r["trial_loss"] - r["soft"]) <= 2e-5,
                        "Accepted move did not pass backtracking",
                    )
            accepted += r["accepted"]
            prev, z = r, current
        require(accepted > 0, f"{method}: no moves in pilot, inspect before release")
        summary[method] = dict(
            updates=len(rows),
            accepted=accepted,
            soft=prev["soft"],
            hard=prev["hard"],
            valid=prev["valid"],
        )
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("verify", "check"))
    for name in ("control", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("manifest")
    args = parser.parse_args()
    evidence = args.output / "slot-001/triplet.json.gz"
    marker = args.control / "pilot-validated.json"
    raw = evidence.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if args.phase == "check":
        gate = json.loads(marker.read_bytes())
        require(
            gate["manifest"] == args.manifest and gate["evidence_sha256"] == digest,
            "Missing or stale pilot approval",
        )
        return
    record = json.loads(gzip.decompress(raw))
    result = validate(
        record,
        json.loads((args.control / "cohort.json").read_bytes()),
        args.manifest,
        os.environ["LSB_JOBID"],
    )
    approval = dict(
        manifest=args.manifest,
        job=record["job"],
        seed=record["seed"],
        evidence_sha256=digest,
        arms=result,
    )
    with marker.open("x") as f:
        json.dump(approval, f, allow_nan=False)
    print("Validated registered pilot arms", json.dumps(approval), flush=True)


if __name__ == "__main__":
    main()

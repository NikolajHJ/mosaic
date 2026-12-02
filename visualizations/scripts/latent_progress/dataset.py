"""Derive relaxed-optimization series from the original, immutable FP32 step records."""

import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import fmean, median, pvariance

from collect import ARGMAX_RUNS, SADDLE_CONTINUATION, SADDLE_RESUME_UPDATE
from molecules import decode_key, saved_decodes
from source import read

ARMS = ("hessian", "gradient")
NAMES = {
    "matched": "Matched step lengths",
    "original": "Independent step lengths",
    "backtrack60": "Backtracked · 100 updates · SGD LR 60",
    "block-krylov16": "Rank-16 block Krylov · batch 4 · LR60 · seed 17",
    "block-krylov16-sgd": "SGD · batch 4 · LR60 · seed 17",
    "block-krylov16-18": "Rank-16 block Krylov · batch 4 · LR60",
    "block-krylov16-29": "Rank-16 block Krylov · batch 4 · LR60",
    "init1": "Independent step lengths · 75 updates",
    "init2": "Independent step lengths · 75 updates",
    "init3": "Independent step lengths · 75 updates",
    "krylov1": "Rank-8 Krylov · 75 updates",
    "krylov2": "Rank-8 Krylov · 75 updates",
    "krylov3": "Rank-8 Krylov · 75 updates",
    "br601": "Clipped and backtracked · SGD LR 60",
    "br602": "Clipped and backtracked · SGD LR 60",
    "br603": "Clipped and backtracked · SGD LR 60",
    "saddle-free": "Saddle-free Newton · clipped and backtracked",
    SADDLE_CONTINUATION: "Saddle-free Newton · 200-update continuation",
    "trust-region": "Trust-region Newton · clipped and backtracked",
}
REPO = Path(__file__).resolve().parents[3]
CALIBRATION_NORMS = REPO / "training/vae/experiments/vae/protenix_stability/hessian/calibration-norms.csv"
BENCHMARK_CHECK = CALIBRATION_NORMS.with_name("archive-comparison.json")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def step_safeguards(protocol):
    """Read the explicit policy or the radius and trial ladder of older runs."""
    return dict(
        stepLimit=protocol.get("trust_radius", protocol.get("design", {}).get("max_step_norm")),
        backtracking=protocol.get("backtracking", len(protocol.get("scales", ())) > 1),
    )


def benchmark_results(cache, digest):
    root = cache / "benchmark"
    if not (root / "screen.json").is_file():
        return None

    def evidence(name):
        path = root / name
        digest.update(digest_file(path, cache))
        return read(path)

    result = {"screen": evidence("screen.json"), "native": None}
    if not (root / "native/finished.json").is_file():
        return result
    validation = read(BENCHMARK_CHECK)
    digest.update(digest_file(BENCHMARK_CHECK, REPO))
    hardware = evidence("native/hardware.json")
    require(hardware["job"] == validation["job"] == "30433570", "Unexpected native benchmark job")
    variants = {
        key: {
            **evidence(f"native/{name}.json"),
            **validation["comparison"][key],
        }
        for key, name in (("serial", "serial"), ("batch2", "batch-2"), ("batch4", "batch-4"))
    }
    require(all(row["probes"] == 512 for row in variants.values()), "Incomplete native Hessian build")
    result["native"] = dict(
        job=hardware["job"], device=hardware["devices"][0]["kind"],
        setup=evidence("native/setup.json"), finished=evidence("native/finished.json"),
        builds=variants,
        validation=validation,
        centers={step: evidence(f"native/center-{step:04d}.json") for step in (1, 8, 80)},
    )
    return result


def calibration_variation(plan):
    """Summarize unit-rate proposals at the same saved centers for each method."""
    with CALIBRATION_NORMS.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    groups = {}
    for study, profile in plan["profiles"].items():
        selected = [row for row in rows if row["study"] == study]
        count = len(selected)
        require(count == profile["centers"] == len({row["step"] for row in selected}),
                "Calibration centers differ from the rate plan")
        group = groups[study] = {"centers": count}
        for arm, field in (("gradient", "gradient"), ("hessian", "newton")):
            values = [float(row[field + "_norm"]) for row in selected]
            mean = fmean(values)
            require(all(math.isfinite(v) and v > 0 for v in values)
                    and math.isclose(mean, profile[field]["mean"], rel_tol=1e-12),
                    "Calibration direction norms differ from the rate plan")
            group[arm] = dict(mean=mean, sd=math.sqrt(pvariance(values)), maximum=max(values))
    require(sum(g["centers"] for g in groups.values()) == len(rows), "Unknown calibration study")
    balanced = {"centers": len(rows)}
    for arm in ARMS:
        parts = [g[arm] for g in groups.values()]
        mean = fmean(p["mean"] for p in parts)
        # Each trajectory has equal total weight, including its between-trajectory mean shift.
        variance = fmean(p["sd"] ** 2 + (p["mean"] - mean) ** 2 for p in parts)
        balanced[arm] = dict(mean=mean, sd=math.sqrt(variance), maximum=max(p["maximum"] for p in parts))
    return {"balanced": balanced, **groups}


def trials_for(pair, record, arm, center):
    result = []
    for trial in (pair or record)["trials"]:
        if pair:
            scored = trial.get("arms", {}).get(arm, {})
            length = trial["lengths"][arm]
        else:
            scored = trial
            length = trial["step_norm"]
        delta = scored.get("contact")
        result.append(
            dict(
                scale=trial["scale"],
                length=length,
                accepted=trial["accepted"],
                eligible=scored.get("individually_acceptable", scored.get("accepted")),
                valid=scored.get("valid"),
                predicted=scored.get("predicted"),
                delta=delta - center if delta is not None else None,
            )
        )
    return result


def load_report(cache):
    capture = read(cache / "capture.json")
    runs = {}
    identity = None
    reference_backtracked = None
    digest = hashlib.sha256()
    vina_path = cache / "vina.json"
    vina = read(vina_path)["molecules"] if vina_path.is_file() else {}
    if vina_path.is_file():
        digest.update(digest_file(vina_path, cache))
    decoded = saved_decodes(cache, read(cache / "original/contract.json"))
    founder_path = cache / "init1/founders.json"
    founder_panel = read(founder_path) if founder_path.exists() else None
    if founder_panel:
        digest.update(digest_file(founder_path, cache))
        panel_sha = hashlib.sha256(founder_path.read_bytes()).hexdigest()
    for key, title in NAMES.items():
        root = cache / key

        def evidence(path):
            data = read(path)
            digest.update(digest_file(path, cache))
            return data

        info = capture["runs"].get(key)
        if info is None:
            continue
        initialization = info.get("initialization_seed")
        krylov_rank = info.get("krylov_rank")
        proposal = info.get("hessian_proposal")
        continuation = key == SADDLE_CONTINUATION
        rank16_sgd = key == "block-krylov16-sgd"
        paired_rank16 = proposal == "block-krylov16" and initialization is not None
        backtracked = key == "backtrack60" or key.startswith("br60") or proposal is not None or rank16_sgd
        active_arms = ("gradient",) if rank16_sgd else ("hessian",) if proposal and not paired_rank16 else ARMS
        if initialization:
            case = next(case for case in founder_panel["cases"] if case["seed"] == initialization)
            prefix = "br60" if backtracked else "krylov" if krylov_rank else "init"
            if paired_rank16:
                expected_key = f"{proposal}-{initialization}"
            else:
                expected_key = proposal if proposal else f"{prefix}{case['index']}"
            expected_target = reference_backtracked["updates"] if backtracked else founder_panel["updates"]
            if continuation:
                expected_key = SADDLE_CONTINUATION
                expected_target = 200
            require(key == expected_key and info["target"] == expected_target
                    and (not proposal or paired_rank16 or initialization == 29),
                    "Unexpected initialization study registration")
            title += f" · seed {initialization}"
        if key not in ("original", "matched") and not (root / "founder.json").is_file():
            require(info["n"] == 0, "Run is missing its founder")
            planned_protocol = reference_backtracked or read(cache / "original/contract.json")
            runs[key] = dict(**info, title=title, rows={a: [] for a in active_arms}, founder=None, founderSmiles=None,
                             **step_safeguards(planned_protocol))
            continue
        contract = evidence(root / "contract.json")
        founder = evidence(root / "founder.json")
        if continuation:
            inherited = cache / "saddle-free"
            original_contract = read(inherited / "contract.json")
            changes = {"source", "updates", "rate_plan_sha256"}
            require(set(contract) == set(original_contract)
                    and all(contract[k] == original_contract[k] for k in contract.keys() - changes)
                    and original_contract["updates"] == info.get("resume_at") == SADDLE_RESUME_UPDATE
                    and info["n"] >= SADDLE_RESUME_UPDATE
                    and (root / "founder.json").read_bytes() == (inherited / "founder.json").read_bytes(),
                    "Saddle-free continuation differs from the original protocol or founder")
        replay_path = root / "argmax.json"
        replay = evidence(replay_path) if key in ARGMAX_RUNS and replay_path.is_file() else None
        if replay:
            require(replay["run"] == key and replay["founder_contact"] == founder["hard_contact"]
                    and replay["contract_sha256"] == hashlib.sha256((root / "contract.json").read_bytes()).hexdigest()
                    and replay["founder_sha256"] == hashlib.sha256((root / "founder.json").read_bytes()).hexdigest()
                    and set(replay["rows"]) == set(active_arms)
                    and all(len(replay["rows"][a]) == info["target"] for a in active_arms),
                    f"{key} argmax replay differs from the frozen trajectory")
        fingerprint = [
            contract["checkpoint"],
            contract["vae"],
            contract["native"]["model_digest"],
            contract["native"]["pocket_sha256"],
            contract["native"]["context_digest"],
            contract["design"],
            founder["latent"],
        ]
        if initialization:
            method = ("proportional-clipped-backtracking" if backtracked else "fresh-krylov-with-valid-backtracking"
                      if krylov_rank else "fresh-centered-fd-with-valid-backtracking")
            require(fingerprint[:-1] == identity[:-1] and fingerprint[-1] != identity[-1]
                    and contract["initialization_seed"] == initialization
                    and contract["initialization_panel_sha256"] == panel_sha
                    and contract["block"] == case["block_sha256"] and founder["smiles"] == case["smiles"]
                    and contract["method"] == method and contract.get("krylov_rank") == krylov_rank,
                    "Initialization run differs from its founder or protocol")
            if krylov_rank == 8 and info.get("gpu_family") == "A100":
                require(contract.get("native_gradient_mode") == "batch2-duplicate"
                        and contract.get("native_batch_width") == 2,
                        "A100 run differs from its native gradient mode")
        else:
            require(identity is None or fingerprint == identity, "Founder or protocol differs across runs")
            identity = fingerprint
        require(
            len(founder["latent"]) == 256 and contract["updates"] == info["target"], "Run contract differs"
        )
        if backtracked:
            require(contract["method"] == "proportional-clipped-backtracking"
                    and contract["objective"] == "relaxed_contact_only"
                    and contract["backtracking"] and contract["validity_gate"] is False
                    and contract.get("hessian_proposal") == proposal,
                    "Backtracked run settings differ")
            if key == "backtrack60":
                reference_backtracked = contract
            else:
                settings = ("learning_rates", "trust_radius", "scales", "coordinate_step")
                if not continuation:
                    settings += ("rate_plan_sha256",)
                require(all(contract[k] == reference_backtracked[k] for k in settings),
                        "Backtracked run differs from the LR 60 reference")
            if proposal:
                scale = 1. if proposal == "trust-region" else contract["learning_rates"]["hessian"]
                require(contract["arms"] == list(active_arms) and contract["hessian_step_scale"] == scale,
                        "Unexpected Hessian proposal scaling")
                if proposal == "block-krylov16":
                    require((contract["krylov_rank"], contract["krylov_block_size"], contract["native_batch_width"])
                            == (16, 4, 4), "Unexpected block curvature or batch width")
            if rank16_sgd:
                require(contract["arms"] == ["gradient"] and contract["native_batch_width"] == 4
                        and contract["native_gradient_mode"] == "batch4-duplicate",
                        "Unexpected rank-16 SGD baseline")
        hardware_job = info.get("hardware_job") or str(info["job"]).split("[")[0]
        hardware = evidence(root / "segments" / hardware_job / "hardware.json")
        prev = dict.fromkeys(active_arms, founder)
        rows = {a: [] for a in active_arms}
        path = dict.fromkeys(active_arms, 0.0)
        cost = dict.fromkeys(active_arms, 0)
        one_sided = dict.fromkeys(active_arms, 0)
        gaps = []
        elapsed = construction = 0.0
        for i in range(1, info["n"] + 1):
            name = f"step-{i:04d}.json"
            pair = evidence(root / "pairs" / name) if key == "matched" else None
            if pair:
                require(pair["step"] == i, "Paired iteration mismatch")
                elapsed += pair["seconds"]
                construction += pair["construction_seconds"]
                for trial in pair["trials"]:
                    ok = [a for a, t in trial.get("arms", {}).items() if t["individually_acceptable"]]
                    if len(ok) == 1:
                        one_sided[ok[0]] += 1
            for a in active_arms:
                state_path = root / a / name
                r = pair["arms"][a] if pair else evidence(state_path)
                if continuation and i <= SADDLE_RESUME_UPDATE:
                    require(state_path.read_bytes() == (inherited / a / name).read_bytes(),
                            f"Copied saddle-free update {i} differs")
                before = prev[a]
                acc = r["accepted"]
                require(
                    r["step"] == i and r["arm"] == a and len(r["latent"]) == 256,
                    "Iteration identity mismatch",
                )
                require(
                    r["chemistry"] == before["chemistry"] == 0,
                    "Center total no longer equals relaxed contact",
                )
                distance = math.dist(r["latent"], before["latent"])
                ts = trials_for(pair, r, a, r["center_loss"])
                require(
                    acc == bool(distance)
                    and sum(t["accepted"] for t in ts) == int(acc)
                    and r["accepted_updates"] == before["accepted_updates"] + int(acc),
                    "Commit mismatch",
                )
                if acc:
                    require(
                        ts[-1]["accepted"] and math.isclose(ts[-1]["length"], distance, rel_tol=1e-9),
                        "Scored length differs from actual displacement",
                    )
                if backtracked:
                    learning_rate = None if proposal == "trust-region" else contract["learning_rates"][a]
                    require(
                        r["learning_rate"] == learning_rate
                        and math.isclose(r["nominal_step_norm"], min(r["unclipped_step_norm"], r["radius"]), rel_tol=1e-10)
                        and all(t["accepted"] == (t["delta"] < -1e-7) for t in ts),
                        "Clipping or backtracking differs from the contract",
                    )
                if pair:
                    require(
                        acc == pair["accepted"] and math.isclose(r["displacement"], distance, rel_tol=1e-9),
                        "Mismatch in joint decision",
                    )
                counts = r["calls"]
                probes = counts.get("probes", 0)
                expected_probes = 0
                if a == "hessian":
                    expected_probes = 512
                    if krylov_rank:
                        actual_rank = r["diagnostics"]["krylov_rank"]
                        require(0 <= actual_rank <= krylov_rank and bool(actual_rank) == bool(r["gradient_norm"]),
                                "Unexpected Krylov rank")
                        expected_probes = 2 * actual_rank
                require(probes == expected_probes, "Probe count differs")
                calls = sum(counts.get(k, 0) for k in ("center", "probes", "trial"))
                path[a] += distance
                cost[a] += calls
                curv = pair["curvature"] if pair else r["diagnostics"]
                timing = {} if pair else r["seconds"]
                if not pair:
                    elapsed += timing["total"]
                    if a == "hessian":
                        construction += timing["construction"]
                row = dict(
                    step=i,
                    loss=r["contact"],
                    smiles=r["smiles"],
                    move=distance,
                    path=path[a],
                    accepted=acc,
                    acceptedCount=r["accepted_updates"],
                    center=r["center_loss"],
                    radius=(pair or r)["radius"],
                    trials=ts,
                    calls=calls,
                    cumCalls=cost[a],
                    callSplit=counts,
                    first=ts[0]["delta"] if ts else None,
                    change=r["contact"] - r["center_loss"],
                    timing=timing,
                    nominal=pair["proposed_norms"][a] if pair else r["nominal_step_norm"],
                    build=(pair["construction_seconds"] if pair else timing["construction"])
                    if a == "hessian"
                    else None,
                    pairSeconds=pair["seconds"] if pair else None,
                    curvature=curv if a == "hessian" else {},
                )
                if backtracked:
                    row.update(unclipped=r["unclipped_step_norm"], clipped=r["clipped"])
                row.update(argmaxLoss=r.get("hard_contact"), argmaxValid=r["valid"],
                           ipsae=r.get("ipsae"), pae=r.get("interface_pae"),
                           vina=vina.get(r.get("smiles"), {}).get("score") if r["valid"] else None)
                if replay:
                    scored = replay["rows"][a][i - 1]
                    require(scored["step"] == i and math.isfinite(scored["contact"])
                            and scored["sha256"] == hashlib.sha256(state_path.read_bytes()).hexdigest(),
                            f"{key} argmax score differs from {a} update {i}")
                    row["argmaxLoss"] = scored["contact"]
                rows[a].append(row)
                prev[a] = r
            if pair and pair["accepted"]:
                h, g = [rows[a][-1]["move"] for a in ARMS]
                gap = abs(h - g) / min(h, g)
                require(
                    gap <= contract["relative_length_tolerance"],
                    "Accepted displacements violate the contract",
                )
                gaps.append(gap)
        stats = {}
        for a, history in rows.items():
            moves = [r["move"] for r in history if r["accepted"]]
            rejected = [
                t["delta"]
                for r in history
                for t in r["trials"]
                if not t["accepted"] and t["delta"] is not None
            ]
            scored_firsts = [r["first"] for r in history if r["first"] is not None]
            stats[a] = dict(
                loss=prev[a]["contact"],
                accepted=len(moves),
                path=path[a],
                calls=cost[a],
                medianMove=median(moves) if moves else None,
                uphill=sum(v > 0 for v in scored_firsts),
                spikes=sum(v > 0.01 for v in scored_firsts),
                scoredFirst=len(scored_firsts),
                rejected=len(rejected),
                maxRejected=max((v for v in rejected if v > 0), default=None),
                clipped=sum(r.get("clipped", False) for r in history),
            )
            if backtracked:
                arm_seconds = sum(r["timing"]["total"] for r in history)
                stats[a].update(
                    medianUnclipped=median(r["unclipped"] for r in history) if history else None,
                    recovered=sum(r["accepted"] and r["first"] is not None and r["first"] > 0 for r in history),
                    trialTimeShare=sum(r["timing"]["trials"] for r in history) / arm_seconds if arm_seconds else None,
                )
        runs[key] = dict(
            **info,
            **step_safeguards(contract),
            title=title,
            hardware=hardware["devices"][0]["kind"],
            nativeBatchWidth=contract.get("native_batch_width"),
            rows=rows,
            founder=founder["contact"],
            founderSmiles=founder["smiles"],
            argmaxFounder=founder.get("hard_contact"),
            ipsaeFounder=founder.get("ipsae"),
            paeFounder=founder.get("interface_pae"),
            vinaFounder=vina.get(founder.get("smiles"), {}).get("score") if founder["valid"] else None,
            stats=stats,
            backtrackedRates=contract["learning_rates"] if backtracked else None,
            clipRadius=contract["trust_radius"] if backtracked else None,
            oneSided=one_sided,
            maxGap=max(gaps, default=None),
            elapsed=elapsed,
            construction=construction,
        )
    panel = read(cache / "matched/same-center.json")
    digest.update(digest_file(cache / "matched/same-center.json", cache))
    calibration = None
    sweep = []
    plans = {}
    for key, info in capture["runs"].items():
        if not key.startswith("rate"):
            continue
        name = info.get("rate_plan", "rate1/rate-plan.json")
        if name not in plans:
            path = cache / name
            plan = read(path)
            plans[name] = (plan, hashlib.sha256(path.read_bytes()).hexdigest())
            digest.update(digest_file(path, cache))
            if calibration is not None:
                short, long = sorted((calibration, plan), key=lambda p: len(p["rates"]))
                require(dict(long, rates=long["rates"][:len(short["rates"])], updates=short["updates"]) == short,
                        "Sweep extension differs from the original calibration")
            if calibration is None or len(plan["rates"]) > len(calibration["rates"]):
                calibration = plan
        plan, plan_sha = plans[name]
        require(info["rates"] == plan["rates"][int(key[4:]) - 1] and info["target"] == plan["updates"],
                "Collected rates or update count differ from launch plan")
        sweep.append(rate_series(cache, key, info, identity, digest, plan, plan_sha, vina, decoded))
    variation = calibration_variation(calibration) if calibration else None
    if variation:
        digest.update(digest_file(CALIBRATION_NORMS, REPO))
    initialization = capture.get("initializationStudies")
    if initialization:
        digest.update(json.dumps(initialization, sort_keys=True, allow_nan=False).encode())
    compute = capture.get("computeBenchmarks")
    if compute:
        digest.update(json.dumps(compute, sort_keys=True, allow_nan=False).encode())
        if "point_axis" not in compute:
            # Older captures stored one ordered record per attempt, with seconds in column zero.
            groups = [*compute["timed"].values(), compute["standard"]]
            for group in groups:
                for run in group:
                    run["points"] = [[i, loss, valid] for i, (_, loss, valid) in enumerate(run["points"], 1)]
            compute["point_axis"] = "update"
        require(compute["point_axis"] == "update", "Unsupported optimizer comparison axis")
    return dict(
        captured=capture["captured"],
        runs=runs,
        rateSweep=sweep,
        calibration=calibration,
        calibrationVariation=variation,
        benchmark=benchmark_results(cache, digest),
        initializationStudies=initialization,
        computeBenchmarks=compute,
        panel=panel,
        sourceSha256=digest.hexdigest(),
        checkpoint=identity[0],
        model=identity[2],
        pocket=identity[3],
    )


def rate_series(cache, key, info, identity, digest, plan, calibration_sha, vina, decoded):
    root = cache / key
    rows = []
    founder = None

    def record(path):
        digest.update(digest_file(path, cache))
        return read(path)

    if (root / "founder.json").exists():
        founder = record(root / "founder.json")
        contract = record(root / "contract.json")
        require(
            contract["learning_rates"] == info["rates"]
            and contract["calibration_sha256"] == calibration_sha
            and contract["method"] == "proportional-damped-newton-v1"
            and contract["trust_radius"] == plan["trust_radius"] and contract["backtracking"] is False
            and contract["updates"] == info["target"]
            and contract["checkpoint"] == identity[0]
            and contract["vae"] == identity[1]
            and contract["native"]["model_digest"] == identity[2]
            and contract["native"]["pocket_sha256"] == identity[3]
            and contract["native"]["context_digest"] == identity[4]
            and contract["design"] == identity[5]
            and founder["latent"] == identity[-1],
            "Learning-rate protocol or founder differs",
        )
    last = dict.fromkeys(ARMS, founder)
    mean_length = dict.fromkeys(ARMS, 0.)
    squared_deviations = dict.fromkeys(ARMS, 0.)
    for step in range(1, info["n"] + 1):
        pair = record(root / "pairs" / f"step-{step:04d}.json")
        require(pair["step"] == step and pair["length"] is None, "Sweep mode or iteration differs")
        for arm in ARMS:
            r = pair["arms"][arm]
            replay = decoded.get(decode_key(r["latent"], contract["block"], contract["block"]), {})
            smiles = r.get("smiles") if r.get("valid") else replay.get("smiles")
            distance = math.dist(r["latent"], last[arm]["latent"])
            change = r["contact"] - last[arm]["contact"]
            require(
                math.isclose(distance, r["displacement"], rel_tol=1e-9)
                and r["learning_rate"] == info["rates"][arm]
                and abs(distance - r["direction_norm"] * r["learning_rate"])
                    <= 1.2e-7 * math.hypot(*r["latent"]) + 1e-40
                and math.isclose(change, r["change"], abs_tol=1e-12)
                and r["calls"]["probes"] == (512 if arm == "hessian" else 0),
                "Variable-step receipt differs from measured displacement, rate, loss or probe count",
            )
            deviation = distance - mean_length[arm]
            mean_length[arm] += deviation / step
            squared_deviations[arm] += deviation * (distance - mean_length[arm])
            cv = (math.sqrt(squared_deviations[arm] / step) / mean_length[arm]
                  if step >= 2 and mean_length[arm] > 0 else None)
            rows.append(
                dict(
                    step=step,
                    arm=arm,
                    loss=r["contact"],
                    argmaxLoss=r.get("hard_contact"),
                    argmaxValid=r.get("valid", bool(smiles)),
                    ipsae=r.get("ipsae"),
                    pae=r.get("interface_pae"),
                    vina=vina.get(smiles, {}).get("score"),
                    change=change,
                    length=distance,
                    step_length_cv=cv,
                    predicted=r["predicted"],
                    path=r["path"],
                    calls=sum(r["calls"].values()),
                    gradient_norm=r["gradient_norm"],
                    direction_norm=r["direction_norm"],
                    learning_rate=r["learning_rate"],
                    pair_seconds=pair["seconds"]["total"],
                )
            )
            last[arm] = r
    return dict(**info, key=key, founder=founder["contact"] if founder else None, rows=rows,
                argmaxFounder=founder.get("hard_contact") if founder else None,
                ipsaeFounder=founder.get("ipsae") if founder else None,
                paeFounder=founder.get("interface_pae") if founder else None,
                vinaFounder=vina.get(founder.get("smiles"), {}).get("score") if founder and founder["valid"] else None,
                stepLimit=plan["trust_radius"], backtracking=False)


def digest_file(path, cache):
    return (
        path.relative_to(cache).as_posix() + "\t" + hashlib.sha256(path.read_bytes()).hexdigest() + "\n"
    ).encode()

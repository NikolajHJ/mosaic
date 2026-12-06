"""Regenerate the BRD4 optimization pilot readout from the archived run root."""

from collections import defaultdict
from functools import cache
from itertools import combinations
from pathlib import Path
import gzip
import hashlib
import json
import sys

import numpy as np
from scipy.stats import rankdata, spearmanr
from rdkit import Chem, DataStructs
from rdkit.Chem import AllChem, rdMolAlign, rdFingerprintGenerator, rdMolDescriptors
from rdkit.Chem.Scaffolds import MurckoScaffold

SEEDS = (17, 18, 29)
DOCK = (101, 202, 303, 404, 505)
ARMS = ("sgd", "newton", "select", "bonds")
FP = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
ASSAYS = ("CHEMBL4836631", "CHEMBL5732833")


def read(p):
    return json.loads(p.read_bytes())


def lines(p):
    return [json.loads(r) for r in p.read_bytes().splitlines()]


def small(a):
    a = [x for x in a if x is not None]
    if not a:
        return dict(n=0)
    return dict(
        n=len(a),
        mean=float(np.mean(a)),
        median=float(np.median(a)),
        sd=float(np.std(a, ddof=1)) if len(a) > 1 else None,
        min=float(min(a)),
        max=float(max(a)),
    )


def correlation(x, y):
    """Percentile bootstrap over molecules. Congener dependence is not modeled."""
    xy = np.asarray(
        [(a, b) for a, b in zip(x, y, strict=True) if a is not None and b is not None], float
    )
    n = len(xy)
    if n < 4 or (np.ptp(xy, axis=0) == 0).any():
        return dict(n=n, rho=None)
    rng = np.random.default_rng(912)
    ix = rng.integers(0, n, size=(4000, n))
    a = rankdata(xy[ix], axis=1)
    a -= a.mean(axis=1, keepdims=True)
    norm = np.linalg.norm(a, axis=1).prod(axis=1)
    valid = norm > 0
    b = a.prod(axis=2).sum(axis=1)[valid] / norm[valid]
    return dict(
        n=n, rho=float(spearmanr(*xy.T).statistic), interval=np.quantile(b, [0.025, 0.975]).tolist()
    )


@cache
def fp(s):
    return FP.GetFingerprint(Chem.MolFromSmiles(s))


def similarity(a, b):
    return DataStructs.TanimotoSimilarity(fp(a), fp(b))


def decode_summary(out):
    t = read(out / "decode/readouts.json")
    result = {}
    for stage in ("founder", "best", "end"):
        keys = sorted({r["key"] for r in t["cases"] if r["name"].endswith(stage)})
        valid = [t["checked"][k] for k in keys if t["checked"][k]["valid"]]
        rows = []
        for radius in (0.025, 0.10, 0.50):
            draws = [(d, r) for r in valid for d in r["draws"] if d["radius"] == radius]
            rows.append(
                dict(
                    radius=radius,
                    n=len(draws),
                    valid=sum(d["valid"] for d, r in draws),
                    same=sum(d["smiles"] == r["smiles"] for d, r in draws),
                    similarity=small([d["similarity"] for d, r in draws]),
                )
            )
        result[stage] = dict(states=len(keys), valid_centers=len(valid), draws=rows)
    return result


def dock_summary(out):
    plan = read(out / "dock-101/plan.json")
    labels = plan["selected"]
    pdb = (out.parent / "3MXF.pdb").read_bytes()
    assert hashlib.sha256(pdb).hexdigest() == plan["protocol"]["box"]["pdb_sha256"]
    records = pdb.decode().splitlines()
    block = "\n".join(r for r in records if r.startswith("HETATM") and " JQ1 " in r) + "\n"
    ref = AllChem.AssignBondOrdersFromTemplate(
        Chem.MolFromSmiles(labels["JQ1"]), Chem.MolFromPDBBlock(block)
    )
    asn = next(np.fromstring(l[30:54], sep=" ") for l in records if " ND2 ASN A 140 " in l)

    def distance(m):
        nitrogens = {a.GetIdx() for a in m.GetAtoms() if a.GetAtomicNum() == 7}
        ring = next(
            set(r) & nitrogens
            for r in m.GetRingInfo().AtomRings()
            if len(r) == 5 and len(set(r) & nitrogens) == 3
        )
        return float(min(np.linalg.norm(m.GetConformer().GetPositions()[i] - asn) for i in ring))

    scores = defaultdict(list)
    poses = []
    statuses = []
    for seed in DOCK:
        d = out / f"dock-{seed}"
        assert read(d / "plan.json")["selected"] == labels
        m = {r["smiles"]: r for r in lines(d / "scores.jsonl")}
        assert len(m) == read(d / "finished.json")["n"]
        for k, s in labels.items():
            scores[k].append(m[s]["vina"])
        statuses.extend(t.get("mmff_status") for t in m.values())
        j = m[labels["JQ1"]]
        mol = Chem.MolFromMolFile(str(d / f"{j['index']:02d}.sdf"))
        poses.append(
            dict(
                seed=seed,
                vina=j["vina"],
                crystal_rmsd=rdMolAlign.CalcRMS(mol, ref),
                asn140=distance(mol),
            )
        )
    paired = {}
    for arm in ("gradient", "hessian"):
        for control in ("vina-founder", "vina-control-" + arm):
            delta = [
                a - b
                for a, b in zip(scores["vina-joint-" + arm], scores[control])
                if a is not None and b is not None
            ]
            paired[arm + " minus " + control] = dict(
                delta=small(delta), wins=sum(d < 0 for d in delta)
            )
    return dict(
        poses=poses,
        crystal_asn140=distance(ref),
        scores=scores,
        paired=paired,
        mmff={str(k): statuses.count(k) for k in set(statuses)},
    )


def joint_summary(hist):
    result = []
    for seed in (18, 29):
        for arm in ("sgd", "rank16"):
            steps = lines(hist / f"20261203-vae-joint25-01/seed-{seed}/paired/{arm}/steps.jsonl")
            moved = [r for r in steps if r["accepted"]]
            c = [r["center"] for r in steps]

            # Accepted moves are unique centers. Repeated rejections can inflate drift statistics.
            def stats(centers):
                u = [r["weighted_nesso_to_protenix"] for r in centers]
                v = [r["gradient_cosine"] for r in centers]
                return dict(
                    ratio=small(u),
                    opposed=sum(t < 0 for t in v),
                    common_gradient=sum(1 + r * h > 0 and r + h > 0 for r, h in zip(u, v)),
                )

            result.append(
                dict(
                    seed=seed,
                    arm=arm,
                    all_centers=stats(c),
                    moved_centers=stats([r["center"] for r in moved]),
                    both=sum(
                        all(r[k] < r["center"][k] - 1e-7 for k in ("protenix_loss", "nesso_loss"))
                        for r in moved
                    ),
                )
            )
    return result


def portfolio(pool):
    """Compare equal-size shortlists from the same pool of unique improvements."""
    ranked = sorted(pool, key=lambda s: (pool[s][0], s))
    k = min(5, len(ranked))
    diverse = ranked[:1]
    while len(diverse) < k:
        candidates = [s for s in ranked[:20] if s not in diverse]
        diverse.append(min(candidates, key=lambda s: max(similarity(s, a) for a in diverse)))

    def describe(picks):
        distances = [1 - similarity(a, b) for a, b in combinations(picks, 2)]
        return dict(
            n=len(picks),
            loss=small([pool[s][0] for s in picks]),
            distance=small(distances),
            starts=len({pool[s][1] for s in picks}),
            scaffolds=len({MurckoScaffold.MurckoScaffoldSmiles(smiles=s) for s in picks}),
        )

    return dict(pool=len(pool), top=describe(ranked[:k]), diverse=describe(diverse))


def tiny_summary(hist):
    per_seed = []
    pools = defaultdict(dict)
    winners = defaultdict(list)
    for slot in range(1, 13):
        with gzip.open(hist / f"slot-{slot:03d}/triplet.json.gz") as f:
            t = json.load(f)
        assert t["finished"] and not t["errors"] and t["founder"]["valid"]
        start = t["founder"]
        winners["start"].append(start["smiles"])
        for arm, rows in t["arms"].items():
            assert [r["step"] for r in rows] == list(range(1, 61))
            valid = [start] + [r for r in rows if r["valid"]]
            best = min(valid, key=lambda r: r["hard"])
            soft = min(valid, key=lambda r: r["soft"])
            end = rows[-1]
            winners[arm].append(best["smiles"])
            for r in valid:
                if r["smiles"] != start["smiles"] and r["hard"] < start["hard"] - 1e-7:
                    item = (r["hard"], slot)
                    key = r["smiles"]
                    pools[arm][key] = min(pools[arm].get(key, item), item)
            per_seed.append(
                dict(
                    slot=slot,
                    arm=arm,
                    valid=end["valid"],
                    seconds=sum(r["seconds"] for r in rows),
                    actual_gradient_clip=sum(r["gradient_clipped"] for r in rows),
                    actual_step_clip=sum(r["step_clipped"] for r in rows),
                    best_gain=start["hard"] - best["hard"],
                    regret=soft["hard"] - best["hard"],
                    different=soft["smiles"] != best["smiles"],
                    selection_gap=soft["hard"] - soft["soft"],
                    soft_gain=start["soft"] - end["soft"],
                    hard_gain=(start["hard"] - end["hard"]) if end["valid"] else None,
                    distinct=len({r["smiles"] for r in valid}),
                )
            )
    result = {}
    for arm in ("newton", "guarded", "plain"):
        a = [r for r in per_seed if r["arm"] == arm]
        result[arm] = dict(
            valid=sum(r["valid"] for r in a),
            different=sum(r["different"] for r in a),
            best_improved=sum(r["best_gain"] > 1e-7 for r in a),
            portfolio=portfolio(pools[arm]),
            **{
                k: small([r[k] for r in a])
                for k in (
                    "soft_gain",
                    "hard_gain",
                    "best_gain",
                    "distinct",
                    "seconds",
                    "actual_gradient_clip",
                    "actual_step_clip",
                    "regret",
                    "selection_gap",
                )
            },
        )
    paired = {}
    for metric in ("soft_gain", "best_gain"):
        d = np.array([r[metric] for r in per_seed if r["arm"] == "newton"]) - np.array(
            [r[metric] for r in per_seed if r["arm"] == "guarded"]
        )
        b = np.random.default_rng(93).choice(d, size=(10000, len(d)), replace=True).mean(axis=1)
        paired[metric] = dict(
            delta=float(d.mean()),
            wins=int((d > 1e-7).sum()),
            ties=int((abs(d) <= 1e-7).sum()),
            interval=np.quantile(b, [0.025, 0.975]).tolist(),
        )
    diversity = {}
    for k, smiles in winners.items():
        diversity[k] = dict(
            distinct=len(set(smiles)),
            distance=small([1 - similarity(a, b) for a, b in combinations(smiles, 2)]),
            similarity_to_start=small([similarity(a, b) for a, b in zip(winners["start"], smiles)]),
        )
    return dict(seeds=per_seed, arms=result, paired=paired, diversity=diversity)


def by_group(panel, name):
    return [(r, t) for r in panel for t in r["labels"] if t["group"] == name]


def assay_readout(out, panel):
    """Orient both axes so positive rank agreement is favorable. Never pool IC50s."""
    fresh = lines(out / "fresh/scores.jsonl")
    boltz = read(out / "boltz/scores.json")
    base = {r["id"]: r["scores"] for r in lines(out / "base-panel/scores.jsonl") if "scores" in r}
    ns = {r["id"]: r for r in fresh if r["seed"] == 101 and r.get("has_interface")}
    scalar, prob = "affinity_pred_value", "affinity_probability_binary"
    output = {}
    for group in ("base", *ASSAYS):
        pairs = by_group(panel, group)
        rows = []
        for item, label in pairs:
            i = item["id"]
            mol = Chem.MolFromSmiles(item["smiles"])
            row = dict(
                id=i,
                heavy=item["heavy"],
                ic50=label.get("nm"),
                aroma=rdMolDescriptors.CalcNumAromaticRings(mol),
                unspecified=rdMolDescriptors.CalcNumUnspecifiedAtomStereoCenters(mol),
                bridgeheads=rdMolDescriptors.CalcNumBridgeheadAtoms(mol),
                fsp3=rdMolDescriptors.CalcFractionCSP3(mol),
            )
            for name, collection in [("nesso", ns), ("boltz", boltz)]:
                s = collection.get(i, {})
                row[name] = s.get(scalar)
                row[name + "_binder"] = s.get(prob)
            if i in base:
                row["original"] = base[i][0]
                row["shuffle"] = float(np.mean(base[i][1:]))
                row["range"] = max(base[i]) - min(base[i])
            rows.append(row)
        stats = {
            k: small([r.get(k) for r in rows])
            for k in (
                "aroma",
                "unspecified",
                "fsp3",
                "bridgeheads",
                "nesso_binder",
                "original",
                "shuffle",
                "range",
            )
        }
        rho = {}
        if group != "base":
            for field in ("nesso", "boltz", "nesso_binder", "boltz_binder", "original", "shuffle"):
                sign = -1 if field.endswith("binder") else 1
                rho[field] = correlation(
                    [sign * r["ic50"] for r in rows], [r.get(field) for r in rows]
                )
            rho["models"] = correlation([r["nesso"] for r in rows], [r["boltz"] for r in rows])
            for partner in ("boltz", "shuffle"):
                matched = [
                    r for r in rows if r.get("nesso") is not None and r.get(partner) is not None
                ]
                if len(matched) >= 4:
                    avg = (
                        rankdata([r["nesso"] for r in matched])
                        + rankdata([r[partner] for r in matched])
                    ) / 2
                    rho["consensus_" + partner] = correlation([r["ic50"] for r in matched], avg)
        output[group] = dict(
            rows=rows, stats=stats, rho=rho, aromatic=sum(r["aroma"] > 0 for r in rows)
        )
    finalists = {}
    for r, label in by_group(panel, "finalist"):
        i = r["id"]
        values = [s for s in fresh if s["id"] == i and s.get("has_interface")]
        finalists[label["name"]] = dict(
            id=i,
            nesso=small([s[scalar] for s in values]),
            binder=small([s[prob] for s in values]),
            boltz=boltz.get(i, {}).get(scalar),
            boltz_binder=boltz.get(i, {}).get(prob),
        )
    output["finalists"] = finalists
    output["fresh_failures"] = [r["id"] for r in fresh if not r.get("has_interface")]
    return output


def stereo_free(s):
    m = Chem.MolFromSmiles(s)
    Chem.RemoveStereochemistry(m)
    return Chem.MolToSmiles(m)


def reconstruction(out, panel):
    records = {r["id"]: r for r in lines(out / "reconstruction/scores.jsonl")}
    assert len(records) == len(panel)
    result = {}
    for group in ("base", *ASSAYS, "JQ1"):
        pairs = (
            by_group(panel, group)
            if group != "JQ1"
            else [(r, t) for r, t in by_group(panel, "finalist") if t["name"] == "JQ1"]
        )
        rows = [(r, records[r["id"]]) for r, t in pairs if "checks" in records[r["id"]]]
        result[group] = dict(n=len(pairs), scored=len(rows), steps=[])
        for ix in range(3):
            obs = [(stereo_free(target["smiles"]), row["checks"][ix]) for target, row in rows]
            valid = [(s, stereo_free(r["smiles"])) for s, r in obs if r["valid"]]
            exact = sum(s == pred for s, pred in valid)
            result[group]["steps"].append(
                dict(
                    valid=len(valid),
                    exact=exact,
                    mean_errors=np.mean([r["errors"] for _, r in obs], axis=0).tolist()
                    if obs
                    else [],
                    similarity=small([similarity(s, pred) for s, pred in valid]),
                )
            )
    return result


def trace(d, steps, founder=None):
    rows = [read(d / f"step-{i:04d}.json") for i in range(1, steps + 1)]
    start = read(d / "step-0000.json") if founder is None else founder
    return [start, *rows]


def compressed(rows):
    valid = [r for r in rows if r["valid"]]
    end = rows[-1]
    duration = sum(r.get("elapsed_seconds", r.get("seconds", 0)) for r in rows[1:])
    calls = defaultdict(int)
    for r in rows[1:]:
        cost = (
            r.get("calls")
            if "rebuilt" not in r
            else dict(
                center=int(r["rebuilt"]), probes=32 * int(r["rebuilt"]), trial=1, hard=1, shadow=2
            )
        )
        for k, n in cost.items():
            calls[k] += n
    return dict(
        loss=[r["contact"] for r in rows],
        molecules=[r["smiles"] if r["valid"] else None for r in rows],
        cosine=small([r.get("diagnostics", {}).get("cosine_negative_gradient") for r in rows[1:]]),
        hard=[r["hard_contact"] if r["valid"] else None for r in rows],
        moves=sum(r["accepted"] for r in rows[1:]),
        valid_steps=len(valid) - int(rows[0]["valid"]),
        end_valid=end["valid"],
        best=min(r["hard_contact"] for r in valid) if valid else None,
        distinct=len({r["smiles"] for r in valid}),
        calls=calls,
        seconds=duration,
        step_length=small(
            [
                np.linalg.norm(np.subtract(r["latent"], t["latent"]))
                for r, t in zip(rows[1:], rows)
                if r["accepted"]
            ]
        ),
    )


def trajectory_readout(out):
    result = {}
    for seed in SEEDS:
        d = out / f"paired-{seed}"
        f = read(d / "founder.json")
        control = out / f"cheap-{seed}"
        c = read(control / "founder.json")
        assert c["latent"] == f["latent"] and abs(c["contact"] - f["contact"]) < 2e-5
        for name in ("native", "vae", "checkpoint", "plan"):
            assert read(d / "contract.json")[name] == read(control / "contract.json")[name]
        runs = {arm: trace(d / arm, 15, f) for arm in ["sgd", "newton"]}
        runs.update({arm: trace(control / arm, 15, c) for arm in ["secant", "decoder"]})
        runs["trust"] = trace(d, 15, f)
        tr = runs["trust"][1:]
        assert all(max(np.diff([r["contact"] for r in t])) < 2e-5 for t in runs.values())
        stats = dict(
            rebuilds=sum(r["rebuilt"] for r in tr),
            beats_shadow=sum(r["trial"]["contact"] < r["shadow"]["contact"] - 1e-7 for r in tr),
            shadow_descent_on_reject=sum(
                not r["accepted"] and r["shadow"]["contact"] < r["center"] - 1e-7 for r in tr
            ),
            min_radius=min(r["radius"] for r in tr),
            initial_predicted=tr[0]["predicted"],
            initial_actual=tr[0]["actual"],
            model_asymmetry=small(
                [r["diagnostics"]["asymmetry_frobenius_ratio"] for r in tr if r["rebuilt"]]
            ),
            gradient_fd_error=small(
                [
                    r["diagnostics"].get("directional_loss_fd_relative_gradient_error")
                    for r in runs["newton"][1:]
                ]
            ),
        )
        result[seed] = dict(trust=stats, arms={k: compressed(rows) for k, rows in runs.items()})
    return result


def compare_paths(base, test):
    distances = [
        float(np.linalg.norm(np.subtract(a["latent"], b["latent"])))
        for a, b in zip(base, test, strict=True)
    ]
    gaps = [abs(a["contact"] - b["contact"]) for a, b in zip(base, test)]
    valid = [a["valid"] and b["valid"] for a, b in zip(base, test)]
    same = [v and a["smiles"] == b["smiles"] for v, a, b in zip(valid, base, test)]
    return dict(
        distance=distances,
        gaps=gaps,
        same=same,
        both_valid=valid,
        similarity=similarity(base[-1]["smiles"], test[-1]["smiles"]) if valid[-1] else None,
        best_gap=abs(
            min(t["hard_contact"] for t in base if t["valid"])
            - min(t["hard_contact"] for t in test if t["valid"])
        )
        if any(r["valid"] for r in test)
        else None,
    )


def nearby_readout(out):
    data = []
    for seed in SEEDS:
        d = out / f"near-{seed}"
        pair = out / f"paired-{seed}"
        for k in ("checkpoint", "vae", "native", "plan"):
            assert read(d / "contract.json")[k] == read(pair / "contract.json")[k]
        for arm in ("sgd", "newton"):
            clean = trace(d / "clean" / arm, 6)
            for side in ("replay", "plus", "minus"):
                other = (
                    trace(pair / arm, 6, read(pair / "founder.json"))
                    if side == "replay"
                    else trace(d / side / arm, 6)
                )
                result = compare_paths(clean, other)
                target = 0 if side == "replay" else 0.1
                assert abs(result["distance"][0] - target) < 1e-5
                data.append(dict(seed=seed, arm=arm, side=side, **result))
    return data


def order_summary(out, panel):
    """Reselect on fixed permutation draws, validate on independently assigned slots."""
    ids = {stereo_free(r["smiles"]): r["id"] for r, t in by_group(panel, "base")}
    canonical = {r["id"]: r for r in lines(out / "base-panel/scores.jsonl") if "scores" in r}
    fresh = {
        r["id"]: r
        for r in lines(out / "fresh/scores.jsonl")
        if r["seed"] == 101 and r.get("has_interface")
    }
    result = {}
    for seed in SEEDS:
        base = read(out / f"paired-{seed}/orders.json")
        ns = read(out / f"nesso-{seed}/orders.json")
        assert ns["orders"] == base["orders"]
        by_digest = {r["digest"]: r for r in base["rows"]}
        entries = []
        for r in ns["rows"]:
            s = stereo_free(r["smiles"])
            b = by_digest[r["digest"]]
            assert b["smiles"] == r["smiles"]
            i = ids[s]
            c = canonical.get(i)
            if c is not None and stereo_free(c["smiles"]) != s:
                raise ValueError("Canonical panel graph mismatch")
            n = fresh.get(i, {})
            entries.append(
                dict(
                    id=i,
                    digest=r["digest"],
                    b=b["scores"],
                    n=r["scores"],
                    heldout=c["scores"] if c else None,
                    scalar=n.get("affinity_pred_value"),
                    probability=n.get("affinity_probability_binary"),
                )
            )
        founder_id = ids[stereo_free(read(out / f"paired-{seed}/founder.json")["smiles"])]
        founder = next(r for r in entries if r["id"] == founder_id)
        can = [r for r in entries if r["heldout"]]

        def robust(row, k):
            return float(np.mean(row[k][1:]))

        stats = {}
        for k in ("b", "n"):
            stats[k] = dict(
                spread=small([max(r[k]) - min(r[k]) for r in entries]),
                rank=correlation([r[k][0] for r in entries], [robust(r, k) for r in entries]),
            )
        selections = {}
        if can and founder["heldout"]:
            for name, key in [
                ("original", lambda v: v["b"][0]),
                ("mean6", lambda v: robust(v, "b")),
            ]:
                best = min(can, key=key)
                selections[name] = dict(
                    id=best["id"],
                    heldout_gain=robust(founder, "heldout") - robust(best, "heldout"),
                    original_gain=founder["b"][0] - best["b"][0],
                    nesso_probability=best["probability"],
                )
        result[seed] = dict(
            entries=entries,
            founder=founder_id,
            selections=selections,
            stats=stats,
            replay_max=max(abs(r["base"] - r["scores"][0]) for r in base["rows"]),
            fresh_agreement=correlation(
                [r["n"][0] for r in entries], [r["scalar"] for r in entries]
            ),
        )
    return result


def winners(out):
    root = out / "winners"
    chosen = read(root / "selection.json")
    scores = read(root / "scores.json")
    result = {}
    for label, r in chosen.items():
        seed, arm = label.split("/")
        founder = chosen[seed + "/founder"]
        original = scores[founder["smiles"]]
        current = scores[r["smiles"]]
        if "values" not in original or "values" not in current:
            result[label] = dict(error="graph rejection")
            continue
        differences = np.subtract(original["values"], current["values"])
        assert len(differences) == 12
        result[label] = dict(
            **r,
            values=current["values"],
            gain=small(differences),
            improved=int(np.sum(differences > 1e-7)),
        )
    return result


def anchor_summary(out):
    d = out / "anchors"
    c = read(d / "contract.json")
    rows = []
    for ident, nm in c["chosen"].items():
        for arm in ("sgd", "newton", "scaled-sgd"):
            v = trace(out / "winners" / ident if arm == "scaled-sgd" else d / ident / arm, 6)
            similar = similarity(v[0]["smiles"], v[-1]["smiles"]) if v[-1]["valid"] else None
            rows.append(dict(id=ident, nm=nm, arm=arm, similarity=similar, **compressed(v)))
    return dict(eligible=len(c["eligible"]), rows=rows)


def derivative_summary(out):
    samples = read(out / "derivatives/samples.json")
    assert len(samples) == 9
    rows = []
    for direction in ("steepest", "random"):
        for i in range(6):
            values = [r["directions"][direction][i] for r in samples]
            matched = list(zip(values, samples))
            err = [abs(v["slope"] - v["predicted_slope"]) / r["norm"] for v, r in matched]
            rows.append(
                dict(
                    direction=direction,
                    h=values[0]["h"],
                    error=small(err),
                    downhill=sum(v["plus"] < r["center"] for v, r in matched),
                    positive_curvature=sum(v["curvature_gradient"] > 0 for v in values),
                    curvature_sign_agreement=sum(
                        v["curvature_gradient"] * v["curvature_loss"] > 0 for v in values
                    ),
                )
            )
    return dict(
        rows=rows,
        scalar_max=max(abs(r["scalar_error"]) for r in samples),
        loss_max=max(abs(r["repeat_loss"]) for r in samples),
        grad_max=max(r["repeat_g"] for r in samples),
    )


def gap_readout(out):
    results = {}
    known = read(out / "winners" / "contract.json")["orders"]
    check = winners(out)
    features = read(out / "features.json")
    for folder in ("gap", "gap-newton", "gap-adaptive"):
        d = out / folder
        assert read(d / "contract.json")["orders"] == known
        selected = read(d / "projection.json")
        independent = read(d / "scores.json")
        for key, fit in selected.items():
            seed, arm = key.split("-")
            pair = out / f"paired-{seed}"
            f = read(pair / "founder.json")
            if arm in ("sgd", "newton"):
                path = trace(pair / arm, 15, f)
            else:
                path = read(d / (key + ".json"))
                assert len(path) == 16 and all(row["valid"] for row in path)
                assert np.max(np.diff([r["hard_contact"] for r in path])) < 1e-6
            assert path[0]["latent"] == f["latent"]
            s = compressed(path)
            assert abs(fit["checks"]["original"]["hard"] - s["best"]) < 2e-5
            x = independent[fit["smiles"]]
            y = independent[f["smiles"]]
            fresh = [float(a - b) for a, b in zip(y.get("values", []), x.get("values", []))]
            if arm in ("sgd", "newton") and fresh:
                old = check[seed + "/" + arm]
                assert (
                    old["smiles"] == fit["smiles"]
                    and abs(np.mean(fresh) - old["gain"]["mean"]) < 2e-5
                )
            valid_gap = [r["hard_contact"] - r["contact"] for r in path[1:] if r["valid"]]
            for name, value in fit["checks"].items():
                value.update(features[key][name])
            blend = []
            if arm == "adaptive":
                blend = [
                    dict(alpha=row["center_hard_fraction"], gap=row["center_scored_gap"])
                    for row in path[1:]
                ]
                assert max(abs(r["gap"]) for r in blend) < 0.00502
            fit.pop("z")
            results[key] = dict(
                seed=int(seed),
                arm=arm,
                fit=fit,
                blend=blend,
                path=s,
                fresh=small(fresh),
                fresh_wins=sum(v > 1e-7 for v in fresh),
                gap=small(valid_gap),
                abs_gap=small([abs(x) for x in valid_gap]),
            )
    assert len(results) == 18
    return results


def generate(root):
    out, hist = root / "results", root / "history"
    panel = read(root / "panel.json")
    directories = [
        "base-panel",
        "boltz",
        "fresh",
        "decode",
        "reconstruction",
        "anchors",
        "derivatives",
        "jq1-plateau",
        "stereo",
        "winners",
        "gap",
        "gap-newton",
        "gap-adaptive",
        "gap-stress",
        "confidence",
    ]
    directories.extend(f"{a}-{s}" for a in ("paired", "near", "nesso", "cheap") for s in SEEDS)
    directories.extend(f"dock-{s}" for s in DOCK)
    receipts = {d: read(out / d / "finished.json") for d in directories}
    neighbors = read(root / "neighbors.json")
    neighbors["training_rows"] = len(neighbors.pop("activity_ids"))
    for group in ASSAYS:
        for key in ("all", "distant"):
            neighbors["groups"][group][key].pop("picks")
    plateau = read(out / "jq1-plateau/plateau.json")
    jq1 = dict(
        distance=plateau["distance"],
        exact_indices=[i for i, r in enumerate(plateau["checks"]) if r["same"]],
        successes={
            k: [sum(x["same"] for x in t["draws"]) for t in draws]
            for k, draws in plateau["results"].items()
        },
    )
    from research.boltz_poses import boltz_controls

    poses = {"panel": boltz_controls(out, panel)}
    poses.update(
        {case: boltz_controls(out, panel, "stereo/" + case) for case in receipts["stereo"]["runs"]}
    )
    stress = read(out / "gap-stress" / "projection.json")
    assert len(stress) == 6
    features = read(out / "features.json")
    for key, row in stress.items():
        row.pop("z")
        for k, v in row["checks"].items():
            v.update(features["stress-" + key][k])
    return dict(
        confidence=read(out / "confidence" / "scores.json"),
        stress=stress,
        poses=poses,
        winners=winners(out),
        gap=gap_readout(out),
        jq1=jq1,
        neighbors=neighbors,
        panel=panel,
        receipts=receipts,
        anchors=anchor_summary(out),
        derivatives=derivative_summary(out),
        decode=decode_summary(out),
        dock=dock_summary(out),
        joint=joint_summary(hist),
        tiny=tiny_summary(hist),
        assay=assay_readout(out, panel),
        reconstruction=reconstruction(out, panel),
        paths=trajectory_readout(out),
        noise=nearby_readout(out),
        orders=order_summary(out, panel),
    )


if __name__ == "__main__":
    report = generate(Path(sys.argv[1]))
    Path(sys.argv[2]).write_text(
        json.dumps(report, separators=(",", ":"), allow_nan=False), encoding="utf-8"
    )

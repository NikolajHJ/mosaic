"""A shared line search that commits both represented steps atomically in the caller."""

import numpy as np


ARMS = ("hessian", "gradient")
REL_TOL = .005


def matched_search(z, directions, assess, scales):
    norms = {a:float(np.linalg.norm(directions[a])) for a in ARMS}
    if not all(np.isfinite(list(norms.values()))):
        raise ValueError("Nonfinite proposed direction")
    shared = min(norms.values())
    history = []
    if not shared:
        return history, None
    for scale in scales:
        length = scale * shared
        points = {a:(z[a] + directions[a] * (length/norms[a])).astype(np.float32) for a in ARMS}
        lengths = {a:float(np.linalg.norm(points[a].astype(float)-z[a])) for a in ARMS}
        # The gap bound applies to actual accepted FP32 displacements.
        error = max(abs(lengths[a] - length) for a in ARMS)
        gap = abs(lengths["hessian"] - lengths["gradient"])
        matched = error <= REL_TOL * length and gap <= REL_TOL * min(lengths.values())
        trial = dict(scale=scale, requested_length=length, lengths=lengths,
                     relative_gap=gap/length, resolved=matched, accepted=False)
        history.append(trial)
        if not matched:
            continue
        values = {a:assess(a, points[a]) for a in ARMS}
        trial["arms"] = {a:diagnostics for a, (value, diagnostics) in values.items()}
        if all(x["individually_acceptable"] for x in trial["arms"].values()):
            trial["accepted"] = True
            return history, {a:(points[a], values[a][0]) for a in ARMS}
    return history, None

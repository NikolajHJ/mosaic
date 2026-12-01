"""Predeclared comparisons for the aromatic dose study. Also usable on CPU callback jobs."""


def compare(control, arm, budget):
    for key in (
        "checkpoint",
        "training_seed",
        "dataset_sha256",
        "initial_panel_sha256",
        "validation_rows_sha256",
        "endpoint_seed",
        "batch_size",
        "microbatch_size",
        "updates",
        "prior_points",
        "validation_points",
    ):
        if arm[key] != control[key]:
            raise ValueError(f"Unmatched comparison field {key}")
    delta = {key: arm["metrics"][key] - value for key, value in control["metrics"].items()}
    ratio = arm["seconds_per_update"] / control["seconds_per_update"]
    gates = dict(
        aromatic_yield=delta["aromatic"] > 0,
        sampled_validity=delta["valid"] >= 0,
        argmax_validity=delta["argmax_valid"] >= 0,
        reconstruction=delta["exact"] >= 0,
        runtime=ratio <= 1 + budget,
    )
    return dict(
        delta=delta,
        overhead=ratio - 1,
        checks=gates,
        passed=all(gates.values()),
        midpoint_amide_delta=arm["midpoint_amide"] - control["midpoint_amide"],
    )


def priority(item):
    name, result = item
    return (result["delta"]["amide"] >= 0, result["delta"]["aromatic"], name == "low")


def select_confirmation(comparisons):
    passed = [item for item in comparisons.items() if item[1]["passed"]]
    return max(passed, key=priority)[0] if passed else None


def select_combination(comparisons, direct, budget):
    """Test an interaction only if both motif interventions have a measured signal."""
    amide = direct["comparisons"]["amide"]
    if amide["categorical_distinct_motif_gain"] <= 0 or amide["overhead_fraction"] > budget:
        return None
    both_lost = all(r["delta"]["amide"] < 0 for r in comparisons.values())
    candidates = [
        (name, result)
        for name, result in comparisons.items()
        if result["checks"]["runtime"]
        and result["delta"]["aromatic"] > 0
        and result["delta"]["amide"] < 0
        and (result["midpoint_amide_delta"] < 0 or both_lost)
    ]
    # A formulation already preserving both motifs and quality has precedence.
    if any(r["passed"] and r["delta"]["amide"] >= 0 for r in comparisons.values()):
        return None
    return (
        max(
            candidates,
            key=lambda item: (
                item[1]["passed"],
                item[1]["delta"]["argmax_valid"],
                item[1]["delta"]["aromatic"],
                item[0] == "low",
            ),
        )[0]
        if candidates
        else None
    )

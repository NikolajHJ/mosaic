"""Balance gradients at the shared molecule latent, in the units of each native score."""

import numpy as np


# A direction this small relative to its own typical scale is excluded from the
# per-step comparison. This is a numerical convention, not a measured noise floor.
LOCAL_RELATIVE_FLOOR = 1e-3


def fixed_weights(names, gradients, ncal, reference):
    """Give each scorer the same median contribution on disjoint calibration states."""
    if not 0 < ncal <= gradients.shape[1] or not np.isfinite(reference) or reference <= 0:
        raise ValueError("Unresolved reference gradient or empty calibration set")
    calibration = np.asarray(gradients[:, :ncal], dtype=np.float64)
    medians = np.median(np.linalg.norm(calibration, axis=-1), axis=1)
    for name, median in zip(names, medians, strict=True):
        if not np.isfinite(median) or median <= 0:
            raise ValueError(f"Unresolved calibration gradient for {name}")
    normalized = calibration / medians[:, None, None]
    combined = np.median(np.linalg.norm(normalized.sum(axis=0), axis=1))
    gross = np.median(np.linalg.norm(normalized, axis=2).sum(axis=0))
    if not np.isfinite(combined) or combined <= 1e-6 * gross:
        raise ValueError("Calibration gradients cancel; no reliable combined reference scale")
    # One common factor keeps the ensemble comparable to the Tiny-only baseline.
    return (reference / combined) / medians


def local_weights(norms, calibration_medians, fixed):
    """At each state, equalize resolved term norms with bounded amplification.

    The harmonic mean of the fixed-weighted norms is the shared target. Thus
    the mean of the relative coefficient multipliers is one, and no model is
    boosted more than the number of resolved models. Direction cancellation
    cannot increase this common scale.
    """
    norms = np.asarray(norms, dtype=np.float64)
    if norms.ndim != 2 or not np.isfinite(norms).all() or (norms < 0).any():
        raise ValueError("Require finite nonnegative model-by-state norms")
    if (np.shape(calibration_medians) != (len(norms),) or np.shape(fixed) != (len(norms),)
            or not np.isfinite(calibration_medians).all() or np.any(np.asarray(calibration_medians) <= 0)
            or not np.isfinite(fixed).all() or np.any(np.asarray(fixed) <= 0)):
        raise ValueError("Require positive finite calibration scales and coefficients for every model")
    resolved = norms > LOCAL_RELATIVE_FLOOR * np.asarray(calibration_medians)[:, None]
    weighted = np.asarray(fixed)[:, None] * norms
    reciprocal = np.divide(1., weighted, out=np.zeros_like(norms), where=resolved)
    count = resolved.sum(axis=0)
    target = np.divide(count, reciprocal.sum(axis=0), out=np.zeros(norms.shape[1]), where=count > 0)
    return np.divide(target, norms, out=np.zeros_like(norms), where=resolved), resolved


def norms_report(norms):
    """Count points where largest and smallest term L2 norms differ by at most 2x."""
    norms = np.asarray(norms, dtype=np.float64)
    high, low = norms.max(axis=0), norms.min(axis=0)
    positive = low > 0
    ratios = high[positive] / low[positive]
    return dict(n_states=norms.shape[1], within_factor_two=int(np.count_nonzero(ratios <= 2.0)),
                with_zero_term=int(np.count_nonzero(~positive)),
                p50_ratio_when_positive=float(np.median(ratios)) if ratios.size else None,
                p95_ratio_when_positive=float(np.quantile(ratios, .95)) if ratios.size else None,
                max_ratio_when_positive=float(ratios.max()) if ratios.size else None)

"""Drift statistics comparing live model inputs or scores with a reference sample."""

from collections.abc import Sequence

import numpy as np

# Floor for empty bins, so the log ratio in PSI never divides by or takes the log of zero.
EPSILON = 1e-6


def population_stability_index(
    reference: Sequence[float], current: Sequence[float], n_bins: int = 10
) -> float:
    """PSI of `current` against `reference`, using bins cut at the reference's quantiles.

    Rule of thumb: below 0.1 is stable, 0.1 to 0.25 is a moderate shift, above 0.25 is
    a large shift that usually means the model should be retrained.
    """
    if not reference or not current:
        raise ValueError("reference and current must both be non-empty")
    if n_bins < 2:
        raise ValueError("n_bins must be at least 2")
    ref = np.asarray(reference, dtype=float)
    cur = np.asarray(current, dtype=float)
    # Quantile edges give each bin about the same share of the reference; np.unique drops
    # repeated edges when many reference values are identical.
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, n_bins + 1)))
    # Open the outer edges so current values outside the reference range still count.
    edges[0], edges[-1] = -np.inf, np.inf
    ref_share = np.histogram(ref, edges)[0] / len(ref)
    cur_share = np.histogram(cur, edges)[0] / len(cur)
    ref_share = np.clip(ref_share, EPSILON, None)
    cur_share = np.clip(cur_share, EPSILON, None)
    return float(np.sum((cur_share - ref_share) * np.log(cur_share / ref_share)))

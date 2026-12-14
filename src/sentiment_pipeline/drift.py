"""Drift statistics comparing live model inputs or scores with a reference sample."""

import argparse
import csv
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy import stats

# Significance level below which the KS test reports drift.
KS_ALPHA = 0.05

# PSI thresholds from the usual rule of thumb (see population_stability_index).
PSI_MODERATE = 0.1
PSI_MAJOR = 0.25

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


@dataclass(frozen=True)
class KSResult:
    """Two-sample Kolmogorov-Smirnov test result."""

    statistic: float
    p_value: float

    @property
    def drifted(self) -> bool:
        """True when the samples are unlikely to come from the same distribution."""
        return self.p_value < KS_ALPHA


def ks_test(reference: Sequence[float], current: Sequence[float]) -> KSResult:
    """Two-sample KS test: the largest gap between the two empirical CDFs, and its p-value.

    Unlike PSI it needs no binning, but with large samples even tiny shifts become
    significant, so it is best read together with PSI.
    """
    if not reference or not current:
        raise ValueError("reference and current must both be non-empty")
    result = stats.ks_2samp(reference, current)
    return KSResult(statistic=float(result.statistic), p_value=float(result.pvalue))


@dataclass(frozen=True)
class DriftReport:
    """PSI and KS read together, with a single retraining recommendation."""

    psi: float
    ks: KSResult

    @property
    def severity(self) -> str:
        if self.psi >= PSI_MAJOR:
            return "major"
        return "moderate" if self.psi >= PSI_MODERATE else "stable"

    @property
    def retrain_recommended(self) -> bool:
        """A major PSI shift, or a moderate one that the KS test confirms is significant."""
        return self.severity == "major" or (self.severity == "moderate" and self.ks.drifted)

    def summary(self) -> str:
        verdict = "retrain recommended" if self.retrain_recommended else "no action needed"
        return (
            f"PSI {self.psi:.4f} ({self.severity}), KS statistic {self.ks.statistic:.4f} "
            f"p={self.ks.p_value:.4g}: {verdict}"
        )


def drift_report(reference: Sequence[float], current: Sequence[float]) -> DriftReport:
    """Run both drift statistics on the same pair of samples."""
    return DriftReport(population_stability_index(reference, current), ks_test(reference, current))


def load_scores(path: Path, column: str = "score") -> list[float]:
    """Read one numeric column from a CSV file, e.g. logged positive probabilities."""
    with path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if column not in (reader.fieldnames or []):
            raise ValueError(f"{path} has no {column!r} column")
        return [float(row[column]) for row in reader]


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Compare current model scores with a reference.")
    parser.add_argument("reference", type=Path, help="CSV of scores from training time")
    parser.add_argument("current", type=Path, help="CSV of recent scores from serving")
    parser.add_argument("--column", default="score")
    parser.add_argument(
        "--fail-on-drift", action="store_true", help="exit with status 1 if retraining is due"
    )
    args = parser.parse_args(argv)
    report = drift_report(
        load_scores(args.reference, args.column), load_scores(args.current, args.column)
    )
    print(report.summary())
    if args.fail_on_drift and report.retrain_recommended:
        sys.exit(1)


if __name__ == "__main__":
    main()

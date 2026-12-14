import random

import pytest

from sentiment_pipeline.drift import (
    DriftReport,
    KSResult,
    drift_report,
    ks_test,
    population_stability_index,
)

rng = random.Random(0)
REFERENCE = [rng.gauss(0.5, 0.1) for _ in range(2000)]


def test_same_distribution_is_stable() -> None:
    current = [rng.gauss(0.5, 0.1) for _ in range(2000)]
    assert population_stability_index(REFERENCE, current) < 0.1


def test_shifted_distribution_is_flagged() -> None:
    current = [rng.gauss(0.7, 0.1) for _ in range(2000)]
    assert population_stability_index(REFERENCE, current) > 0.25


def test_values_outside_reference_range_still_count() -> None:
    assert population_stability_index([0.1, 0.2, 0.3, 0.4], [5.0, 6.0]) > 0.25


@pytest.mark.parametrize(
    ("reference", "current", "n_bins"), [([], [0.1], 10), ([0.1], [], 10), ([0.1], [0.1], 1)]
)
def test_rejects_bad_input(reference: list[float], current: list[float], n_bins: int) -> None:
    with pytest.raises(ValueError, match="must"):
        population_stability_index(reference, current, n_bins)


def test_ks_same_distribution_not_drifted() -> None:
    current = [rng.gauss(0.5, 0.1) for _ in range(2000)]
    result = ks_test(REFERENCE, current)
    assert not result.drifted
    assert result.statistic < 0.05


def test_ks_shifted_distribution_drifted() -> None:
    current = [rng.gauss(0.6, 0.1) for _ in range(2000)]
    result = ks_test(REFERENCE, current)
    assert result.drifted
    assert result.p_value < 1e-6


@pytest.mark.parametrize(("reference", "current"), [([], [0.1]), ([0.1], [])])
def test_ks_rejects_empty_input(reference: list[float], current: list[float]) -> None:
    with pytest.raises(ValueError, match="non-empty"):
        ks_test(reference, current)


def test_report_on_shifted_scores_recommends_retraining() -> None:
    report = drift_report(REFERENCE, [rng.gauss(0.7, 0.1) for _ in range(2000)])
    assert report.severity == "major"
    assert report.retrain_recommended
    assert report.summary().endswith("retrain recommended")


@pytest.mark.parametrize(
    ("psi", "p_value", "severity", "retrain"),
    [
        (0.05, 0.001, "stable", False),
        (0.15, 0.2, "moderate", False),
        (0.15, 0.001, "moderate", True),
        (0.3, 0.2, "major", True),
    ],
)
def test_report_verdict(psi: float, p_value: float, severity: str, retrain: bool) -> None:
    report = DriftReport(psi, KSResult(statistic=0.1, p_value=p_value))
    assert report.severity == severity
    assert report.retrain_recommended is retrain

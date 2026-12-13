import random

import pytest

from sentiment_pipeline.drift import ks_test, population_stability_index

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

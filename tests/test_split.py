import pytest

from sentiment_pipeline.data import Review
from sentiment_pipeline.split import split_reviews

REVIEWS = [Review(f"review {i}", i % 2) for i in range(100)]


def test_sizes_and_no_overlap() -> None:
    split = split_reviews(REVIEWS, val_frac=0.2, test_frac=0.1)
    assert (len(split.train), len(split.val), len(split.test)) == (70, 20, 10)
    assert sorted(split.train + split.val + split.test, key=lambda r: r.text) == sorted(
        REVIEWS, key=lambda r: r.text
    )


def test_same_seed_gives_same_split() -> None:
    assert split_reviews(REVIEWS, seed=7) == split_reviews(REVIEWS, seed=7)
    assert split_reviews(REVIEWS, seed=7) != split_reviews(REVIEWS, seed=8)


def test_label_balance_is_kept() -> None:
    split = split_reviews(REVIEWS, val_frac=0.2, test_frac=0.2)
    assert sum(r.label for r in split.val) == len(split.val) // 2
    assert sum(r.label for r in split.test) == len(split.test) // 2


def test_rejects_fractions_that_leave_no_training_data() -> None:
    with pytest.raises(ValueError, match="sum to less than 1"):
        split_reviews(REVIEWS, val_frac=0.5, test_frac=0.5)

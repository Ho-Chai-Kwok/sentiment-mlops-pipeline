"""Seeded, stratified train/validation/test split."""

import random
from dataclasses import dataclass

from sentiment_pipeline.data import Review


@dataclass(frozen=True)
class Split:
    """The three partitions used for training, model selection and final scoring."""

    train: list[Review]
    val: list[Review]
    test: list[Review]


def split_reviews(
    reviews: list[Review], val_frac: float = 0.1, test_frac: float = 0.1, seed: int = 42
) -> Split:
    """Shuffle each label separately with a fixed seed and cut it into three parts.

    Splitting per label keeps the positive/negative ratio roughly equal across
    train, val and test. The same input and seed always give the same split.
    """
    if val_frac < 0 or test_frac < 0 or val_frac + test_frac >= 1:
        raise ValueError("val_frac and test_frac must be >= 0 and sum to less than 1")
    rng = random.Random(seed)
    train: list[Review] = []
    val: list[Review] = []
    test: list[Review] = []
    for label in sorted({review.label for review in reviews}):
        group = [review for review in reviews if review.label == label]
        rng.shuffle(group)
        n_test = round(len(group) * test_frac)
        n_val = round(len(group) * val_frac)
        test.extend(group[:n_test])
        val.extend(group[n_test : n_test + n_val])
        train.extend(group[n_test + n_val :])
    return Split(train=train, val=val, test=test)

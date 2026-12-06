import pytest

from sentiment_pipeline.baseline import build_baseline, train_baseline
from sentiment_pipeline.data import Review

TRAIN = [Review("great film, loved it", 1), Review("wonderful and moving", 1)] * 5 + [
    Review("boring and far too long", 0),
    Review("terrible acting, awful plot", 0),
] * 5


def test_build_baseline_passes_hyperparameters() -> None:
    model = build_baseline(max_features=500, c=0.5)
    assert model.named_steps["tfidf"].max_features == 500
    assert model.named_steps["clf"].C == 0.5


def test_trained_baseline_separates_clear_examples() -> None:
    model = train_baseline(TRAIN)
    assert list(model.predict(["loved it, wonderful", "awful and boring"])) == [1, 0]


def test_train_rejects_single_label_data() -> None:
    with pytest.raises(ValueError, match="both labels"):
        train_baseline([Review("fine", 1), Review("good", 1)])

import pytest

from sentiment_pipeline.baseline import train_baseline
from sentiment_pipeline.data import Review
from sentiment_pipeline.metrics import evaluate

TRAIN = [Review("great film, loved it", 1), Review("wonderful and moving", 1)] * 5 + [
    Review("boring and far too long", 0),
    Review("terrible acting, awful plot", 0),
] * 5


def test_perfect_predictions_score_one() -> None:
    model = train_baseline(TRAIN)
    metrics = evaluate(model, [Review("loved it, wonderful", 1), Review("awful and boring", 0)])
    assert metrics.as_dict() == {"accuracy": 1.0, "precision": 1.0, "recall": 1.0, "f1": 1.0}


def test_wrong_labels_lower_scores() -> None:
    model = train_baseline(TRAIN)
    metrics = evaluate(model, [Review("loved it, wonderful", 0), Review("awful and boring", 0)])
    assert metrics.accuracy == 0.5
    assert metrics.precision == 0.0
    assert metrics.recall == 0.0


def test_evaluate_rejects_empty_input() -> None:
    with pytest.raises(ValueError, match="empty"):
        evaluate(train_baseline(TRAIN), [])

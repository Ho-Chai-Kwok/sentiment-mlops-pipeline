"""Classification metrics for a fitted sentiment model."""

from dataclasses import asdict, dataclass

from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from sklearn.pipeline import Pipeline

from sentiment_pipeline.data import Review


@dataclass(frozen=True)
class Metrics:
    """Scores on one partition; precision, recall and F1 treat positive (1) as the target class."""

    accuracy: float
    precision: float
    recall: float
    f1: float

    def as_dict(self) -> dict[str, float]:
        """Plain dict, handy for logging to an experiment tracker."""
        return asdict(self)


def evaluate(model: Pipeline, reviews: list[Review]) -> Metrics:
    """Predict on `reviews` and score the predictions against their labels."""
    if not reviews:
        raise ValueError("cannot evaluate on an empty set of reviews")
    y_true = [review.label for review in reviews]
    y_pred = model.predict([review.text for review in reviews])
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="binary", pos_label=1, zero_division=0
    )
    return Metrics(
        accuracy=float(accuracy_score(y_true, y_pred)),
        precision=float(precision),
        recall=float(recall),
        f1=float(f1),
    )

"""TF-IDF + logistic regression baseline classifier."""

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from sentiment_pipeline.data import Review


def build_baseline(max_features: int = 20_000, c: float = 1.0, seed: int = 42) -> Pipeline:
    """Return an unfitted pipeline: word 1-2 gram TF-IDF features into logistic regression.

    `c` is the inverse regularisation strength; smaller values give a simpler model.
    """
    return Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(ngram_range=(1, 2), max_features=max_features, sublinear_tf=True),
            ),
            ("clf", LogisticRegression(C=c, max_iter=1000, random_state=seed)),
        ]
    )


def train_baseline(
    reviews: list[Review], max_features: int = 20_000, c: float = 1.0, seed: int = 42
) -> Pipeline:
    """Fit a fresh baseline pipeline on the given reviews and return it."""
    if len({review.label for review in reviews}) < 2:
        raise ValueError("training data must contain both labels")
    model = build_baseline(max_features=max_features, c=c, seed=seed)
    model.fit([review.text for review in reviews], [review.label for review in reviews])
    return model

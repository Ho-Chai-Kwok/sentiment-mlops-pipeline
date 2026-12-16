"""MLflow experiment tracking for training runs."""

import os

import mlflow
import mlflow.sklearn
from sklearn.pipeline import Pipeline

from sentiment_pipeline.metrics import Metrics

DEFAULT_TRACKING_URI = "sqlite:///mlflow.db"


def resolve_tracking_uri(tracking_uri: str | None = None) -> str:
    """Return the explicit URI, else $MLFLOW_TRACKING_URI, else the local SQLite default."""
    return tracking_uri or os.environ.get("MLFLOW_TRACKING_URI", DEFAULT_TRACKING_URI)


def log_training_run(
    model: object,
    params: dict[str, object],
    scores: dict[str, Metrics],
    experiment: str = "sentiment-baseline",
    tracking_uri: str | None = None,
) -> str:
    """Log params, per-partition metrics and the fitted model as one MLflow run.

    `scores` maps a partition name to its metrics, e.g. {"val": ...}; each metric is
    logged as "<partition>_<name>" (val_f1, test_accuracy). The tracking URI falls back
    to $MLFLOW_TRACKING_URI, then a local SQLite file, so no server is needed.
    A scikit-learn Pipeline is saved with skops; any other model (the neural classifier)
    with cloudpickle, which skops cannot handle. Only load models from a trusted store.
    Returns the run id.
    """
    mlflow.set_tracking_uri(resolve_tracking_uri(tracking_uri))
    mlflow.set_experiment(experiment)
    with mlflow.start_run() as run:
        mlflow.log_params(params)
        for partition, metrics in scores.items():
            mlflow.log_metrics(
                {f"{partition}_{name}": value for name, value in metrics.as_dict().items()}
            )
        fmt = "skops" if isinstance(model, Pipeline) else "cloudpickle"
        mlflow.sklearn.log_model(model, name="model", serialization_format=fmt)
        return str(run.info.run_id)

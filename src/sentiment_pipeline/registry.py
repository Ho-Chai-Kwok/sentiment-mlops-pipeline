"""Model registry promotion: a new run replaces the champion only if it scores higher."""

import argparse

from mlflow.exceptions import MlflowException
from mlflow.tracking import MlflowClient

from sentiment_pipeline.compare import RunSummary, rank_runs
from sentiment_pipeline.tracking import resolve_tracking_uri

CHAMPION = "champion"


def promote_if_better(
    candidate: RunSummary,
    model_name: str = "sentiment-classifier",
    metric: str = "val_f1",
    tracking_uri: str | None = None,
) -> bool:
    """Register the candidate's model and point the champion alias at it if it wins.

    The candidate wins when there is no champion yet, or when its score is strictly
    higher than the champion run's `metric`. Returns True if it was promoted.
    """
    client = MlflowClient(tracking_uri=resolve_tracking_uri(tracking_uri))
    try:
        current = client.get_model_version_by_alias(model_name, CHAMPION)
    except MlflowException:
        current = None
    if current is not None and current.run_id:
        best = client.get_run(current.run_id).data.metrics.get(metric, float("-inf"))
        if candidate.score <= best:
            return False
    if not client.search_registered_models(filter_string=f"name = '{model_name}'"):
        client.create_registered_model(model_name)
    version = client.create_model_version(
        model_name, f"runs:/{candidate.run_id}/model", run_id=candidate.run_id
    )
    client.set_registered_model_alias(model_name, CHAMPION, version.version)
    return True


def promote_best(
    experiment: str = "sentiment-baseline",
    model_name: str = "sentiment-classifier",
    metric: str = "val_f1",
    tracking_uri: str | None = None,
) -> str:
    """Try to promote the experiment's best run and describe what happened."""
    runs = rank_runs(experiment, metric, tracking_uri)
    if not runs:
        return f"No finished runs with {metric} in {experiment!r}; nothing to promote."
    best = runs[0]
    label = f"run {best.run_id} ({metric}={best.score:.4f})"
    if promote_if_better(best, model_name, metric, tracking_uri):
        return f"Promoted {label} to {model_name}@{CHAMPION}."
    return f"Kept the current {CHAMPION}: {label} is not better."


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Promote the best run if it beats the champion.")
    parser.add_argument("--experiment", default="sentiment-baseline")
    parser.add_argument("--model-name", default="sentiment-classifier")
    parser.add_argument("--metric", default="val_f1")
    args = parser.parse_args(argv)
    print(promote_best(args.experiment, args.model_name, args.metric))


if __name__ == "__main__":
    main()

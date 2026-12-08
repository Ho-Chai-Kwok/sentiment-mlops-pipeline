"""Compare logged training runs so the best model can be picked by a validation metric."""

from dataclasses import dataclass

from mlflow.tracking import MlflowClient

from sentiment_pipeline.tracking import resolve_tracking_uri


@dataclass(frozen=True)
class RunSummary:
    run_id: str
    score: float
    params: dict[str, str]


def rank_runs(
    experiment: str = "sentiment-baseline",
    metric: str = "val_f1",
    tracking_uri: str | None = None,
) -> list[RunSummary]:
    """Return the experiment's finished runs, best `metric` first; runs without it are skipped."""
    client = MlflowClient(tracking_uri=resolve_tracking_uri(tracking_uri))
    found = client.get_experiment_by_name(experiment)
    if found is None:
        raise ValueError(f"No MLflow experiment named {experiment!r}")
    runs = client.search_runs([found.experiment_id], filter_string="attributes.status = 'FINISHED'")
    summaries = [
        RunSummary(run.info.run_id, run.data.metrics[metric], dict(run.data.params))
        for run in runs
        if metric in run.data.metrics
    ]
    return sorted(summaries, key=lambda s: s.score, reverse=True)

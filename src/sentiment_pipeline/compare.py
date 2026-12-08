"""Compare logged training runs so the best model can be picked by a validation metric."""

import argparse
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


def format_table(runs: list[RunSummary], metric: str = "val_f1") -> str:
    """Render ranked runs as a fixed-width text table, one row per run."""
    if not runs:
        return "No finished runs with that metric."
    lines = [f"{'rank':<5} {'run_id':<32} {metric:>8}  params"]
    for rank, run in enumerate(runs, start=1):
        params = ", ".join(f"{k}={v}" for k, v in sorted(run.params.items()))
        lines.append(f"{rank:<5} {run.run_id:<32} {run.score:>8.4f}  {params}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Rank logged MLflow runs by a metric.")
    parser.add_argument("--experiment", default="sentiment-baseline")
    parser.add_argument("--metric", default="val_f1")
    parser.add_argument("--top", type=int, default=10, help="show only the best N runs")
    args = parser.parse_args(argv)
    runs = rank_runs(args.experiment, args.metric)[: args.top]
    print(format_table(runs, args.metric))


if __name__ == "__main__":
    main()

from pathlib import Path

import pytest
from mlflow.tracking import MlflowClient

from sentiment_pipeline.baseline import train_baseline
from sentiment_pipeline.compare import rank_runs
from sentiment_pipeline.data import Review
from sentiment_pipeline.metrics import Metrics
from sentiment_pipeline.registry import CHAMPION, promote_best, promote_if_better
from sentiment_pipeline.tracking import log_training_run

TRAIN = [Review("great film, loved it", 1), Review("boring and far too long", 0)] * 5


def test_only_a_better_run_replaces_the_champion(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    model = train_baseline(TRAIN)
    for f1 in [0.80, 0.75, 0.90]:
        val = Metrics(accuracy=f1, precision=f1, recall=f1, f1=f1)
        log_training_run(model, {"f1": f1}, {"val": val}, tracking_uri=uri)
    by_score = {run.score: run for run in rank_runs(tracking_uri=uri)}

    assert promote_if_better(by_score[0.80], tracking_uri=uri)
    assert not promote_if_better(by_score[0.75], tracking_uri=uri)
    assert promote_if_better(by_score[0.90], tracking_uri=uri)

    champion = MlflowClient(uri).get_model_version_by_alias("sentiment-classifier", CHAMPION)
    assert champion.run_id == by_score[0.90].run_id


def test_promote_best_promotes_once_then_keeps_the_champion(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    val = Metrics(accuracy=0.8, precision=0.8, recall=0.8, f1=0.8)
    log_training_run(train_baseline(TRAIN), {"c": 1.0}, {"val": val}, tracking_uri=uri)

    assert promote_best(tracking_uri=uri).startswith("Promoted run")
    assert promote_best(tracking_uri=uri).startswith("Kept the current champion")

from pathlib import Path

import pytest

from sentiment_pipeline.baseline import train_baseline
from sentiment_pipeline.compare import rank_runs
from sentiment_pipeline.data import Review
from sentiment_pipeline.metrics import Metrics
from sentiment_pipeline.tracking import log_training_run

TRAIN = [Review("great film, loved it", 1), Review("boring and far too long", 0)] * 5


def test_runs_are_ranked_by_val_f1(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    model = train_baseline(TRAIN)
    for c, f1 in [(0.1, 0.70), (1.0, 0.85), (10.0, 0.80)]:
        val = Metrics(accuracy=f1, precision=f1, recall=f1, f1=f1)
        log_training_run(model, {"c": c}, {"val": val}, tracking_uri=uri)

    ranked = rank_runs(tracking_uri=uri)

    assert [r.score for r in ranked] == [0.85, 0.80, 0.70]
    assert ranked[0].params == {"c": "1.0"}


def test_unknown_experiment_raises(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="No MLflow experiment"):
        rank_runs("missing", tracking_uri=f"sqlite:///{tmp_path / 'mlflow.db'}")

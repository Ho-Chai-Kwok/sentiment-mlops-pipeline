from pathlib import Path

import mlflow
import pytest
from mlflow.tracking import MlflowClient

from sentiment_pipeline.baseline import train_baseline
from sentiment_pipeline.data import Review
from sentiment_pipeline.metrics import Metrics
from sentiment_pipeline.tracking import log_training_run

TRAIN = [Review("great film, loved it", 1), Review("boring and far too long", 0)] * 5


def test_run_logs_params_metrics_and_model(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)  # artifacts default to ./mlruns, keep them out of the repo
    uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    model = train_baseline(TRAIN)
    val = Metrics(accuracy=0.9, precision=0.8, recall=1.0, f1=0.89)

    run_id = log_training_run(model, {"c": 1.0, "seed": 42}, {"val": val}, tracking_uri=uri)

    run = MlflowClient(tracking_uri=uri).get_run(run_id)
    assert run.data.params == {"c": "1.0", "seed": "42"}
    assert run.data.metrics["val_f1"] == 0.89
    assert run.data.metrics["val_accuracy"] == 0.9

    mlflow.set_tracking_uri(uri)
    loaded = mlflow.sklearn.load_model(f"runs:/{run_id}/model")
    assert loaded.predict(["loved it"])[0] == 1

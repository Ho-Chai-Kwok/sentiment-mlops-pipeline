from pathlib import Path

import pytest
from mlflow.tracking import MlflowClient

from sentiment_pipeline.train import main


def test_main_logs_val_and_test_metrics(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)  # keep MLflow artifacts out of the repo
    uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    monkeypatch.setenv("MLFLOW_TRACKING_URI", uri)
    data = tmp_path / "reviews.csv"
    data.write_text("text,label\n" + "great film loved it,1\nboring and far too long,0\n" * 10)

    main([str(data), "--c", "0.5"])

    client = MlflowClient(tracking_uri=uri)
    experiment = client.get_experiment_by_name("sentiment-baseline")
    assert experiment is not None
    (run,) = client.search_runs(experiment_ids=[experiment.experiment_id])
    assert run.data.params["c"] == "0.5"
    assert run.data.params["n_train"] == "16"
    assert {"val_f1", "test_f1"} <= run.data.metrics.keys()

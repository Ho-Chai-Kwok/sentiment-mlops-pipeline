from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from sentiment_pipeline.baseline import train_baseline
from sentiment_pipeline.data import Review
from sentiment_pipeline.metrics import Metrics
from sentiment_pipeline.registry import promote_best
from sentiment_pipeline.serve import create_app, load_champion
from sentiment_pipeline.tracking import log_training_run

TRAIN = [Review("great film, loved it", 1), Review("boring and far too long", 0)] * 5


def test_predict_returns_a_label_and_probability() -> None:
    client = TestClient(create_app(train_baseline(TRAIN)))

    positive = client.post("/predict", json={"text": "loved it, great film"})
    negative = client.post("/predict", json={"text": "far too long and boring"})

    assert positive.status_code == 200
    assert positive.json()["label"] == "positive"
    assert 0.5 <= positive.json()["positive_probability"] <= 1.0
    assert negative.json()["label"] == "negative"


def test_predict_rejects_a_body_without_text() -> None:
    client = TestClient(create_app(train_baseline(TRAIN)))

    assert client.post("/predict", json={}).status_code == 422


def test_load_champion_serves_the_promoted_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    val = Metrics(accuracy=0.8, precision=0.8, recall=0.8, f1=0.8)
    log_training_run(train_baseline(TRAIN), {"c": 1.0}, {"val": val}, tracking_uri=uri)
    promote_best(tracking_uri=uri)

    client = TestClient(create_app(load_champion(tracking_uri=uri)))

    assert client.post("/predict", json={"text": "great film"}).json()["label"] == "positive"

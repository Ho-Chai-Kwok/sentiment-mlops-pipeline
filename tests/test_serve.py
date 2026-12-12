from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from sentiment_pipeline.baseline import train_baseline
from sentiment_pipeline.data import Review
from sentiment_pipeline.metrics import Metrics
from sentiment_pipeline.registry import promote_best
from sentiment_pipeline.serve import MAX_BATCH_SIZE, MAX_TEXT_LENGTH, create_app, load_champion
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


@pytest.mark.parametrize("text", ["", "   ", "x" * (MAX_TEXT_LENGTH + 1)])
def test_predict_rejects_blank_or_too_long_text(text: str) -> None:
    client = TestClient(create_app(train_baseline(TRAIN)))

    assert client.post("/predict", json={"text": text}).status_code == 422


def test_predict_strips_surrounding_whitespace() -> None:
    client = TestClient(create_app(train_baseline(TRAIN)))

    response = client.post("/predict", json={"text": "  great film  "})

    assert response.status_code == 200
    assert response.json()["label"] == "positive"


def test_predict_batch_keeps_input_order() -> None:
    client = TestClient(create_app(train_baseline(TRAIN)))

    response = client.post("/predict/batch", json={"texts": ["great film", "boring", " loved it "]})

    assert response.status_code == 200
    labels = [p["label"] for p in response.json()["predictions"]]
    assert labels == ["positive", "negative", "positive"]


@pytest.mark.parametrize("texts", [[], ["ok", "  "], ["ok"] * (MAX_BATCH_SIZE + 1)])
def test_predict_batch_rejects_empty_blank_or_oversized_batches(texts: list[str]) -> None:
    client = TestClient(create_app(train_baseline(TRAIN)))

    assert client.post("/predict/batch", json={"texts": texts}).status_code == 422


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


def test_metrics_counts_predictions_by_label() -> None:
    client = TestClient(create_app(train_baseline(TRAIN)))
    client.post("/predict", json={"text": "loved it, great film"})
    client.post("/predict/batch", json={"texts": ["great film", "boring and far too long"]})

    body = client.get("/metrics").text

    assert 'sentiment_predictions_total{label="positive"} 2.0' in body
    assert 'sentiment_predictions_total{label="negative"} 1.0' in body


def test_metrics_records_request_latency_per_endpoint() -> None:
    client = TestClient(create_app(train_baseline(TRAIN)))
    client.post("/predict", json={"text": "loved it, great film"})
    client.post("/predict", json={})
    client.get("/no-such-page")

    body = client.get("/metrics").text

    count = "sentiment_request_duration_seconds_count"
    assert f'{count}{{endpoint="/predict",status="200"}} 1.0' in body
    assert f'{count}{{endpoint="/predict",status="422"}} 1.0' in body
    assert f'{count}{{endpoint="unmatched",status="404"}} 1.0' in body

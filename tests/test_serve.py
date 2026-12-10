from fastapi.testclient import TestClient

from sentiment_pipeline.baseline import train_baseline
from sentiment_pipeline.data import Review
from sentiment_pipeline.serve import create_app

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

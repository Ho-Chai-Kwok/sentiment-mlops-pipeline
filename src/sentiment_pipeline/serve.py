"""FastAPI app that serves sentiment predictions from a fitted model."""

from typing import Any, Protocol

from fastapi import FastAPI
from pydantic import BaseModel


class SentimentModel(Protocol):
    """Anything with scikit-learn's predict_proba, such as the baseline pipeline."""

    def predict_proba(self, texts: list[str]) -> Any: ...


class PredictRequest(BaseModel):
    text: str


class PredictResponse(BaseModel):
    label: str
    positive_probability: float


def create_app(model: SentimentModel) -> FastAPI:
    """Build the app around an already loaded model, so tests can pass in their own."""
    app = FastAPI(title="sentiment-mlops-pipeline")

    @app.post("/predict")
    def predict(request: PredictRequest) -> PredictResponse:
        probability = float(model.predict_proba([request.text])[0][1])
        label = "positive" if probability >= 0.5 else "negative"
        return PredictResponse(label=label, positive_probability=round(probability, 4))

    return app

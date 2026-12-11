"""FastAPI app that serves sentiment predictions from a fitted model."""

import argparse
from typing import Annotated, Any, Protocol, cast

import mlflow.sklearn
import uvicorn
from fastapi import FastAPI
from pydantic import BaseModel, StringConstraints

from sentiment_pipeline.registry import CHAMPION
from sentiment_pipeline.tracking import resolve_tracking_uri


class SentimentModel(Protocol):
    """Anything with scikit-learn's predict_proba, such as the baseline pipeline."""

    def predict_proba(self, texts: list[str]) -> Any: ...


MAX_TEXT_LENGTH = 5000

# Trimmed review text that must not be blank and is capped so one request cannot be huge.
ReviewText = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=1, max_length=MAX_TEXT_LENGTH)
]


class PredictRequest(BaseModel):
    text: ReviewText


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


def load_champion(
    model_name: str = "sentiment-classifier", tracking_uri: str | None = None
) -> SentimentModel:
    """Load the registered model version that the champion alias points at."""
    mlflow.set_tracking_uri(resolve_tracking_uri(tracking_uri))
    return cast(SentimentModel, mlflow.sklearn.load_model(f"models:/{model_name}@{CHAMPION}"))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Serve the champion model over HTTP.")
    parser.add_argument("--model-name", default="sentiment-classifier")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args(argv)
    uvicorn.run(create_app(load_champion(args.model_name)), host=args.host, port=args.port)


if __name__ == "__main__":
    main()

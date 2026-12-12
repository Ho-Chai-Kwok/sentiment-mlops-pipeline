"""FastAPI app that serves sentiment predictions from a fitted model."""

import argparse
import time
from collections.abc import Awaitable, Callable
from typing import Annotated, Any, Protocol, cast

import mlflow.sklearn
import uvicorn
from fastapi import FastAPI, Request, Response
from prometheus_client import CONTENT_TYPE_LATEST
from pydantic import BaseModel, Field, StringConstraints

from sentiment_pipeline.monitoring import ServingMetrics
from sentiment_pipeline.registry import CHAMPION
from sentiment_pipeline.tracking import resolve_tracking_uri


class SentimentModel(Protocol):
    """Anything with scikit-learn's predict_proba, such as the baseline pipeline."""

    def predict_proba(self, texts: list[str]) -> Any: ...


MAX_TEXT_LENGTH = 5000
MAX_BATCH_SIZE = 64

# Trimmed review text that must not be blank and is capped so one request cannot be huge.
ReviewText = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=1, max_length=MAX_TEXT_LENGTH)
]


class PredictRequest(BaseModel):
    text: ReviewText


class PredictResponse(BaseModel):
    label: str
    positive_probability: float


class BatchPredictRequest(BaseModel):
    texts: list[ReviewText] = Field(min_length=1, max_length=MAX_BATCH_SIZE)


class BatchPredictResponse(BaseModel):
    predictions: list[PredictResponse]


def to_response(probability: float) -> PredictResponse:
    """Turn a positive-class probability into a label using a 0.5 threshold."""
    label = "positive" if probability >= 0.5 else "negative"
    return PredictResponse(label=label, positive_probability=round(probability, 4))


def create_app(model: SentimentModel) -> FastAPI:
    """Build the app around an already loaded model, so tests can pass in their own."""
    app = FastAPI(title="sentiment-mlops-pipeline")
    metrics = ServingMetrics()

    def respond(probability: float) -> PredictResponse:
        response = to_response(probability)
        metrics.record_prediction(response.label)
        return response

    @app.middleware("http")
    async def time_requests(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        start = time.perf_counter()
        response = await call_next(request)
        # Label by the route template, not the raw URL, so unknown paths cannot add series.
        route = request.scope.get("route")
        endpoint = getattr(route, "path", "unmatched")
        metrics.record_request(endpoint, response.status_code, time.perf_counter() - start)
        return response

    @app.post("/predict")
    def predict(request: PredictRequest) -> PredictResponse:
        return respond(float(model.predict_proba([request.text])[0][1]))

    @app.post("/predict/batch")
    def predict_batch(request: BatchPredictRequest) -> BatchPredictResponse:
        # One model call for the whole batch; results keep the order of the input texts.
        probabilities = model.predict_proba(request.texts)[:, 1]
        return BatchPredictResponse(predictions=[respond(float(p)) for p in probabilities])

    @app.get("/metrics")
    def prometheus_metrics() -> Response:
        return Response(metrics.render(), media_type=CONTENT_TYPE_LATEST)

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

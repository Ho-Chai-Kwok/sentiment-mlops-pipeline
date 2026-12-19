# sentiment-mlops-pipeline

[![CI](https://github.com/Ho-Chai-Kwok/sentiment-mlops-pipeline/actions/workflows/ci.yml/badge.svg)](https://github.com/Ho-Chai-Kwok/sentiment-mlops-pipeline/actions/workflows/ci.yml)

An end-to-end MLOps pipeline around a review-sentiment classifier: versioned data, tracked
experiments, a model registry, a served model and drift monitoring that flags when retraining
is due.

## Problem

Training a sentiment model in a notebook is the easy part. Keeping one useful in production
means answering harder questions: which run produced the model that is live, is a new model
actually better, is the API rejecting bad input, and has the incoming data moved far enough
that the model should be retrained? This project builds the plumbing that answers them.

## Features

- **Reproducible training**: CSV loader, seeded and stratified train/val/test split, and two
  models behind one interface: a TF-IDF + logistic regression baseline and a small PyTorch
  bag-of-embeddings classifier.
- **Experiment tracking**: every run logs its params, val/test metrics (accuracy, precision,
  recall, F1) and the fitted model to MLflow; `sentiment-compare` ranks runs by val F1.
- **Model registry with a promotion rule**: `sentiment-promote` moves the `champion` alias only
  when the candidate beats the current champion on val F1.
- **Serving**: FastAPI `/predict` and `/predict/batch` with strict pydantic validation (blank
  and oversized input rejected), loading the champion from the registry at startup.
- **Monitoring**: Prometheus counters for predicted labels and a latency histogram per endpoint.
- **Drift detection**: Population Stability Index plus a two-sample Kolmogorov-Smirnov test,
  combined into a retrain verdict; `sentiment-drift --fail-on-drift` works as a CI gate.
- **Automation**: CI (Ruff, strict mypy, pytest, Docker build), Docker Compose with an MLflow
  server, and a weekly workflow that dry-runs retraining, promotion and the drift gate.

## Tech stack

Python 3.12, scikit-learn, PyTorch, MLflow (tracking + registry), FastAPI, pydantic,
Prometheus client, NumPy / SciPy, pytest, Ruff, mypy, Docker Compose, GitHub Actions.

## Architecture

```mermaid
flowchart LR
    csv[(Reviews CSV)] --> train["sentiment-train<br/>seeded split, fit, evaluate"]
    train -->|params, metrics, model| mlflow[(MLflow tracking<br/>and registry)]
    mlflow --> compare[sentiment-compare]
    mlflow --> promote["sentiment-promote<br/>beats champion on val F1?"]
    promote -->|move champion alias| mlflow
    mlflow -->|load champion at startup| api["FastAPI<br/>/predict, /predict/batch"]
    client([Client]) --> api
    api -->|/metrics| prom[(Prometheus)]
    api -.->|prediction scores| drift["sentiment-drift<br/>PSI + KS test"]
    drift -.->|retrain recommended| train
```

Training writes every run to MLflow; the promotion rule is the only thing that changes which
model the API serves. The dotted path is the monitoring loop: recent scores are compared with a
reference sample, and a major shift is the signal to retrain.

## Quickstart

```bash
docker compose up -d                                   # MLflow on :5000, API on :8000
pip install -e .
export MLFLOW_TRACKING_URI=http://localhost:5000
sentiment-train data/sample_reviews.csv && sentiment-promote
curl -s localhost:8000/predict -H 'content-type: application/json' \
  -d '{"text": "Great value, works perfectly"}'
```

## Development

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pip install -e ".[torch]"   # optional: the PyTorch model (CPU wheel: --index-url https://download.pytorch.org/whl/cpu)
pytest
ruff check . && ruff format --check . && mypy

# train the baseline on a CSV with text,label columns and log the run to MLflow
sentiment-train data/reviews.csv --c 1.0 --seed 42
sentiment-train data/reviews.csv --model neural --epochs 10   # needs the torch extra

# list logged runs, best validation F1 first
sentiment-compare --top 5

# register the best run and move the champion alias to it only if it beats the current one
sentiment-promote

# serve the champion model on http://127.0.0.1:8000 (POST /predict with {"text": "..."},
# or POST /predict/batch with {"texts": ["...", "..."]} for up to 64 reviews in one call;
# GET /metrics exposes Prometheus metrics: predictions per label and request latency per endpoint)
sentiment-serve --port 8000

# or build and run the API image (add --build-arg WITH_TORCH=true for a neural champion)
docker build -t sentiment-api .
docker run -p 8000:8000 -e MLFLOW_TRACKING_URI=http://host.docker.internal:5000 sentiment-api

# or run the whole stack: MLflow server and UI on :5000, the API on :8000
docker compose up -d
MLFLOW_TRACKING_URI=http://localhost:5000 sentiment-train data/reviews.csv
MLFLOW_TRACKING_URI=http://localhost:5000 sentiment-promote   # the API starts once a champion exists

# compare recent prediction scores with a reference sample (CSVs with a score column);
# --fail-on-drift exits with status 1 when retraining is recommended
sentiment-drift reference.csv current.csv --fail-on-drift
```

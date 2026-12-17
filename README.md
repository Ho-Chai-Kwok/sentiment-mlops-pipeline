# sentiment-mlops-pipeline

[![CI](https://github.com/Ho-Chai-Kwok/sentiment-mlops-pipeline/actions/workflows/ci.yml/badge.svg)](https://github.com/Ho-Chai-Kwok/sentiment-mlops-pipeline/actions/workflows/ci.yml)

An end-to-end MLOps pipeline around a review-sentiment classifier: versioned data, tracked
experiments, a model registry, a served model and drift monitoring that flags when retraining
is due.

## Planned pipeline

- Reproducible training: seeded train/val/test split, TF-IDF + logistic regression baseline,
  then a small PyTorch model.
- MLflow experiment tracking and a model registry with a promotion rule (a new model must beat
  the current one on validation F1).
- FastAPI serving with input validation, batch predictions and Prometheus metrics.
- Drift monitoring (PSI / KS tests) with a report CLI.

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

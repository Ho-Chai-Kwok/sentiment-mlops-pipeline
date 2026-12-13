# State

Progress tracker for the portfolio projects. Moved here from Ho-Chai-Kwok/rag-knowledge-assistant (done 2026-12-03).

current_project: sentiment-mlops-pipeline
repo: Ho-Chai-Kwok/sentiment-mlops-pipeline
start_date: 2026-12-04
end_date: 2026-12-19
status: in progress

## User preferences (override the scheduled prompt where they differ)
- Tiny pushes: exactly 1 small commit per run, about 30-60 minutes of human work: roughly 20-60 changed lines incl. tests, never more than ~80 (lockfiles/generated files excluded). One focused change: a function, a test, a small fix or a docs tweak.
- Projects take as many runs as the plan needs at this pace; extend end_date rather than making commits bigger.
- Do NOT add Co-Authored-By or any other AI attribution lines to commit messages.
- No emojis in code, docs or commit messages.

## Project
**sentiment-mlops-pipeline** (classic ML + MLOps)
   - Pitch: an end-to-end MLOps pipeline for a review-sentiment classifier: versioned data, tracked experiments, a model registry, a served model and drift monitoring that flags when retraining is due.
   - Stack: Python 3.12, scikit-learn (TF-IDF + logistic regression baseline), PyTorch (small text CNN or DistilBERT head), MLflow tracking + registry, FastAPI serving, Prometheus metrics, Docker Compose, GitHub Actions (tests + scheduled retrain dry run).
   - Shows: reproducible training, experiment tracking, model versioning and promotion, serving with input validation, monitoring and data drift (PSI / KS tests), CI for ML.
   - Plan: (1) scaffold, CI; (2) dataset loader + train/val/test split with fixed seeds; (3) baseline pipeline + metrics; (4) MLflow logging of params/metrics/model; (5) model comparison script; (6) registry promotion rule (beats current on val F1); (7) FastAPI /predict loading the registered model; (8) request validation + batch endpoint; (9) Prometheus metrics; (10) drift statistics module; (11) drift report CLI; (12) PyTorch model + training loop; (13) compose with MLflow server; (14) scheduled workflow; (15-17) README, diagram, HOW_IT_WORKS.

## Plan
- (1) scaffold, CI
- (2) dataset loader + train/val/test split with fixed seeds
- (3) baseline pipeline + metrics
- (4) MLflow logging of params/metrics/model
- (5) model comparison script
- (6) registry promotion rule (beats current on val F1)
- (7) FastAPI /predict loading the registered model
- (8) request validation + batch endpoint
- (9) Prometheus metrics
- (10) drift statistics module
- (11) drift report CLI
- (12) PyTorch model + training loop
- (13) compose with MLflow server
- (14) scheduled workflow
- (15-17) README, diagram, HOW_IT_WORKS

## Progress log
(Each run appends one line: date, morning/afternoon, what was done.)
- 2026-12-04 afternoon (step 1): Tracker moved in from rag-knowledge-assistant; Python package scaffold (src layout, pyproject with pytest, Ruff and strict mypy config), `__version__` plus a smoke test, short README describing the planned pipeline. ~60 lines, 1 commit. Next: GitHub Actions CI (ruff, mypy, pytest), then step 2: dataset loader and seeded train/val/test split.
- 2026-12-04 afternoon (step 1, done): GitHub Actions CI workflow (Python 3.12, pip cache, ruff lint, ruff format check, strict mypy, pytest) with per-branch concurrency cancelling; CI badge in the README. ~45 lines, 1 commit. Next: step 2, dataset loader and seeded train/val/test split.
- 2026-12-05 morning (step 2, part 1): CSV dataset loader (`Review` dataclass, `load_reviews` accepting 0/1 or negative/positive labels, skipping empty text, clear errors for unknown labels and missing columns) with 4 pytest cases. ~75 lines incl. tests, 1 commit. Next: seeded, stratified train/val/test split.
- 2026-12-05 afternoon (step 2, done): Seeded, stratified train/val/test split (`split_reviews` returning a frozen `Split`, per-label shuffling with `random.Random(seed)`, fraction validation) with 4 pytest cases covering sizes, reproducibility, label balance and bad fractions. ~75 lines incl. tests, 1 commit. Next: step 3, TF-IDF + logistic regression baseline pipeline.
- 2026-12-06 morning (step 3, part 1): TF-IDF (word 1-2 grams, sublinear tf) + logistic regression baseline (`build_baseline` returning an unfitted scikit-learn Pipeline, `train_baseline` fitting it and rejecting single-label data), scikit-learn dependency and mypy override for its missing stubs, 3 pytest cases. ~70 lines incl. tests, 1 commit. Next: evaluation metrics (accuracy, precision, recall, F1) for a fitted model on a split.
- 2026-12-06 afternoon (step 3, done): Evaluation metrics (`evaluate` scoring a fitted pipeline on a list of reviews into a frozen `Metrics` record: accuracy plus binary precision, recall and F1 for the positive class, `as_dict` for tracker logging, rejects empty input) with 3 pytest cases. ~70 lines incl. tests, 1 commit. Next: step 4, MLflow logging of params, metrics and the fitted model.
- 2026-12-07 morning (step 4, part 1): MLflow tracking (`log_training_run` logging params, per-partition metrics as `val_f1` / `test_accuracy` style keys and the fitted scikit-learn model as one run; tracking URI from the argument, then `$MLFLOW_TRACKING_URI`, then a local SQLite file so no server is needed), mlflow dependency, MLflow outputs gitignored, 1 pytest case that reloads the logged model from `runs:/<id>/model`. ~65 lines incl. tests, 1 commit. Next: a `train` entry point that loads the CSV, splits, trains, evaluates and logs one run.
- 2026-12-07 afternoon (step 4, done): `sentiment-train` CLI (`run_training` loads the CSV, makes the seeded split, fits the baseline, scores val and test and logs params plus `n_train` to MLflow; argparse `main` with `--c`, `--max-features`, `--seed`), console script in pyproject, README usage line, 1 end-to-end pytest case against a temporary SQLite tracking store. ~65 lines incl. tests, 1 commit. Next: step 5, a model comparison script that ranks logged runs by val F1.
- 2026-12-08 morning (step 5, part 1): Run comparison (`rank_runs` returns an experiment's finished MLflow runs as frozen `RunSummary` records sorted best-first by `val_f1` or any other metric, skipping runs without it and raising for an unknown experiment); tracking URI fallback pulled into a shared `resolve_tracking_uri` helper; 2 pytest cases. ~65 lines incl. tests, 1 commit. Next: a `sentiment-compare` CLI that prints the ranked runs as a table.
- 2026-12-08 afternoon (step 5, done): `sentiment-compare` CLI (`format_table` renders ranked runs as a fixed-width rank / run_id / metric / params table with a message for no runs; argparse `main` with `--experiment`, `--metric`, `--top`), console script in pyproject, README usage line, 2 pytest cases. ~50 lines incl. tests, 1 commit. Next: step 6, registry promotion rule (register the best run and promote it only if it beats the current model on val F1).
- 2026-12-09 morning (step 6, part 1): Registry promotion rule (`promote_if_better` registers a candidate run's model under `sentiment-classifier` and moves the `champion` alias to it only when there is no champion yet or it beats the champion run's `val_f1`; creates the registered model on first use), 1 pytest case logging three runs and checking that only better runs take the alias. ~65 lines incl. tests, 1 commit. Next: a `sentiment-promote` CLI that ranks runs and promotes the best one.
- 2026-12-09 afternoon (step 6, done): `sentiment-promote` CLI (`promote_best` ranks the experiment's runs, tries to promote the best one with `promote_if_better` and returns a one-line outcome: promoted, kept the current champion, or nothing to promote; argparse `main` with `--experiment`, `--model-name`, `--metric`), console script in pyproject, README usage line, 1 pytest case checking a run is promoted once and then kept. ~55 lines incl. tests, 1 commit. Next: step 7, FastAPI `/predict` loading the `champion` model from the registry.
- 2026-12-10 morning (step 7, part 1): FastAPI serving (`create_app` builds the app around an injected model that has `predict_proba`; `POST /predict` takes `{"text": ...}` and returns `label` plus `positive_probability`, validated with pydantic request/response models), fastapi dependency and httpx for the test client, 2 pytest cases (positive and negative predictions, 422 for a body without text). ~60 lines incl. tests, 1 commit. Next: load the `champion` model from the registry at startup and a `sentiment-serve` entry point.
- 2026-12-10 afternoon (step 7, done): `load_champion` loads `models:/sentiment-classifier@champion` from the registry and a `sentiment-serve` CLI runs the app with uvicorn (`--model-name`, `--host`, `--port`); fixed promotion to register via `mlflow.register_model`, because MLflow 3 keeps logged models outside the run's artifacts and the raw `runs:/` source could not be loaded back from the registry; uvicorn dependency, console script, README usage line, 1 pytest case that promotes a run and serves a prediction from the loaded champion. ~60 lines incl. tests, 1 commit. Next: step 8, a batch `/predict/batch` endpoint and stricter request validation (non-empty text, length limit).
- 2026-12-11 morning (step 8, part 1): Stricter request validation on `/predict` (a shared `ReviewText` type built with pydantic `StringConstraints`: surrounding whitespace stripped, blank text rejected, capped at `MAX_TEXT_LENGTH` = 5000 characters), 4 new pytest cases (empty, whitespace-only and too-long text return 422; padded text is trimmed and still classified). ~35 lines incl. tests, 1 commit. Next: a `POST /predict/batch` endpoint that scores a list of texts in one model call.
- 2026-12-11 afternoon (step 8, done): `POST /predict/batch` endpoint (`BatchPredictRequest` takes 1 to `MAX_BATCH_SIZE` = 64 texts, each validated with the shared `ReviewText` type; the whole batch is scored in one `predict_proba` call and returned in input order), label threshold pulled into a `to_response` helper shared with `/predict`, README usage line, 4 new pytest cases (order kept; empty list, a blank text and an oversized batch return 422). ~50 lines incl. tests, 1 commit. Next: step 9, Prometheus metrics (request count and latency, prediction label counter) on a `/metrics` endpoint.
- 2026-12-12 morning (step 9, part 1): Prometheus metrics (`ServingMetrics` keeps a `sentiment_predictions_total` counter labelled by predicted label in its own `CollectorRegistry`, so each app and test starts at zero; `/predict` and `/predict/batch` record every label they return; `GET /metrics` serves the text exposition format), prometheus-client dependency, README usage line, 1 pytest case. ~55 lines incl. tests, 1 commit. Next: request count and latency histogram per endpoint.
- 2026-12-12 afternoon (step 9, done): Request latency histogram (`sentiment_request_duration_seconds`, labelled by endpoint and status code, with buckets tuned for millisecond responses; its `_count` series doubles as the per-endpoint request counter), recorded by an HTTP middleware that labels by the route template so unknown URLs collapse into `unmatched` instead of adding series; README usage line, 1 pytest case covering 200, 422 and 404 requests. ~45 lines incl. tests, 1 commit. Next: step 10, drift statistics module (PSI and a two-sample KS test).
- 2026-12-13 morning (step 10, part 1): Drift statistics module with the Population Stability Index (`population_stability_index` bins both samples at the reference's quantiles, opens the outer edges so out-of-range values still count, floors empty bins at 1e-6 before the log ratio; docstring gives the 0.1 / 0.25 rule-of-thumb thresholds), numpy listed as a direct dependency, 4 pytest cases (same distribution stable, shifted distribution flagged, out-of-range values counted, bad input rejected). ~60 lines incl. tests, 1 commit. Next: a two-sample Kolmogorov-Smirnov test alongside PSI.

# How it works

A walkthrough of the main design decisions, in the order a model moves through the pipeline: data and training, then tracking and promotion, then serving, monitoring and drift.

## 1. Data: from a CSV to three fixed partitions

Entry points: `load_reviews` in `src/sentiment_pipeline/data.py` and `split_reviews` in `split.py`.

1. **Load.** The CSV needs `text` and `label` columns. Labels may be `0`/`1` or `negative`/`positive`, because public review datasets use both. Rows with empty text are skipped, while an unknown label raises an error naming the line: a silently dropped label would quietly change the class balance, which is worse than failing.
2. **Represent.** Each row becomes a frozen `Review` dataclass. Frozen means a review cannot be edited after loading, so no step can change the data another step sees.
3. **Split.** Reviews are divided into train (80%), validation (10%) and test (10%). Two rules matter:
   - **Stratified.** Each label is shuffled and cut separately, so all three partitions keep roughly the same positive/negative ratio. With a small or imbalanced dataset a plain shuffle can leave the test set lopsided.
   - **Seeded.** Shuffling uses `random.Random(seed)`, a private generator, so the same file and seed always give the same split, and nothing else in the program can disturb it.

**Why three partitions.** Train fits the weights. Validation chooses between models: it is the number the promotion rule compares (section 4). Test is scored once per run and never used for a decision, so it stays an honest estimate of performance on unseen reviews.

## 2. Training: a baseline and a neural model

Entry point: `run_training` in `train.py` (the `sentiment-train` command).

**Baseline** (`baseline.py`). A scikit-learn `Pipeline` of TF-IDF features into logistic regression:

- TF-IDF on word 1-2 grams, so phrases such as "not good" become features of their own rather than "not" and "good" separately.
- `sublinear_tf=True` uses `1 + log(count)`, so a word repeated ten times does not count ten times as much.
- `C` (`--c`) is the inverse regularisation strength; smaller values give a simpler model that overfits less.

Keeping the vectoriser and classifier in one `Pipeline` means the saved model takes raw text, so serving cannot apply different preprocessing from training. A strong linear baseline comes first because it trains in seconds and gives a bar any heavier model has to beat.

**Neural model** (`neural.py`, `--model neural`). A fastText-style bag of embeddings in PyTorch:

- `tokenize` lower-cases and splits into words; `build_vocab` gives the most frequent words ids, keeping 0 for unknown words.
- `BagOfEmbeddings` averages the 64-dimensional word embeddings of a text with `nn.EmbeddingBag` and maps the average to two logits with a linear layer. `EmbeddingBag` takes all texts of a batch as one flat id list plus offsets, so no padding is needed.
- `train_neural` runs mini-batch Adam with cross-entropy loss. `torch.manual_seed(seed)` fixes the initial weights and the batch order, so the same seed gives identical weights.

A text CNN or DistilBERT would be more accurate on long reviews, but this model trains on a CPU in seconds, which keeps CI and the scheduled workflow fast.

**One interface for both.** `NeuralClassifier` wraps the trained model and its vocabulary in the scikit-learn style `predict` and `predict_proba` methods. Because of that, `evaluate`, MLflow logging and the API work with either model without any `if neural` branches.

**Evaluation** (`metrics.py`). `evaluate` scores a model on one partition: accuracy plus precision, recall and F1 for the positive class. F1 is the headline number because it stays meaningful when the classes are imbalanced, where accuracy can look good for a model that mostly predicts one label.

## 3. Tracking: every training run is recorded

Entry points: `log_training_run` in `tracking.py` and `rank_runs` in `compare.py` (the `sentiment-compare` command).

**What a run holds.** Each `sentiment-train` call becomes one MLflow run with three things: the params (data file, `model` type, `seed`, `c` and `max_features` for the baseline or `epochs` for the neural model, and `n_train`), the metrics for each partition as flat keys such as `val_f1` and `test_accuracy`, and the fitted model itself. With the params and the seed stored next to the scores, any result can be traced back to how it was produced and trained again.

**Where runs are stored.** `resolve_tracking_uri` takes an explicit URI first, then `$MLFLOW_TRACKING_URI`, then a local `sqlite:///mlflow.db`. The same code therefore works in a unit test (a temporary SQLite file), on a laptop (no server needed) and in Docker Compose (the MLflow server).

**How the model is saved.** The baseline `Pipeline` is saved with skops, a safer format than pickle. skops rejects custom classes, so the `NeuralClassifier` is saved with cloudpickle. Pickle can run code when loaded, so models are only loaded from our own tracking store.

**Comparing runs.** `rank_runs` asks MLflow for the experiment's finished runs, skips any without the chosen metric, and sorts them best-first by `val_f1`. Both model types log to the same experiment with a `model` param, so the baseline and the neural model are ranked in one table. Failed or still-running runs are left out so a half-finished run can never be picked.

## 4. Promotion: the champion alias

Entry points: `promote_if_better` and `promote_best` in `registry.py` (the `sentiment-promote` command).

The registry holds versions of one registered model, `sentiment-classifier`. An alias, `champion`, points at the version that should be served. The API loads `models:/sentiment-classifier@champion`, so changing which model is live means moving the alias, not redeploying code.

**The rule.** The best-ranked run is promoted only if there is no champion yet, or its `val_f1` is strictly higher than the champion run's `val_f1`. A tie keeps the current champion, so retraining on unchanged data does not swap models for no gain.

**Why validation F1.** Promotion is a decision, so it uses the validation set; the test score stays untouched for an honest report (section 1). Comparing against the champion's own logged score, rather than a fixed threshold, means the bar rises each time a better model is promoted.

**Rollback.** Older versions stay in the registry. Pointing `champion` back at an earlier version restores it without retraining.

## 5. Serving: a typed API around the champion

Entry points: `create_app` and `load_champion` in `serve.py` (the `sentiment-serve` command).

**Loading.** `load_champion` loads `models:/sentiment-classifier@champion` once at startup. `create_app` takes the model as an argument instead of loading it itself, so tests pass in a tiny fitted model and never need a registry. The `SentimentModel` protocol only asks for `predict_proba`, which both the baseline `Pipeline` and `NeuralClassifier` have.

**Validation.** Requests are pydantic models. The shared `ReviewText` type strips surrounding whitespace, rejects blank text and caps a review at 5000 characters; `/predict/batch` takes 1 to 64 texts. Bad input gets a 422 before the model runs, and the limits stop one request from tying up the server.

**Batching.** `/predict/batch` scores all texts in one `predict_proba` call, which is much cheaper than one call per text, and returns results in input order. Both endpoints use `to_response`, so the 0.5 threshold and the rounding live in one place.

## 6. Monitoring: Prometheus metrics

Entry point: `ServingMetrics` in `monitoring.py`, served at `GET /metrics`.

- `sentiment_predictions_total{label}` counts predictions per label. A sudden change in the positive/negative ratio is often the first visible sign that live data has changed.
- `sentiment_request_duration_seconds{endpoint,status}` is a latency histogram with buckets from 5 ms to 2.5 s, since a TF-IDF model answers in milliseconds. Its `_count` series doubles as the request counter, so no separate counter is needed.

An HTTP middleware times every request and labels it by the route template (`/predict`), not the raw URL. Otherwise every unknown path would create a new time series and could grow memory without limit; those requests are labelled `unmatched`. Each app gets its own `CollectorRegistry`, so tests start from zero.

## 7. Drift: knowing when to retrain

Entry points: `drift_report` in `drift.py` (the `sentiment-drift` command) and the scheduled workflow.

Drift is checked on the model's positive-class scores: a reference sample from training time against recent scores from serving. Scores are one number per review, so they are easy to log and compare.

- **PSI** (population stability index) cuts the reference into 10 bins at its quantiles, compares the share of each sample in each bin and sums `(cur - ref) * log(cur / ref)`. The outer bins are open so new extreme values still count, and empty bins are floored at a tiny value so the log never fails. Rule of thumb: below 0.1 stable, 0.1 to 0.25 moderate, above 0.25 major.
- **KS test** measures the largest gap between the two cumulative distributions and gives a p-value. It needs no bins, but with large samples even tiny, harmless shifts become significant.

**The decision.** Retraining is recommended for a major PSI, or a moderate PSI that the KS test confirms (p < 0.05). Reading the two together avoids both PSI's binning noise and KS's oversensitivity. `--fail-on-drift` turns the verdict into an exit code, so a scheduled job can fail and alert.

**Automation.** `retrain.yml` runs every Monday and on demand: it trains both models on the bundled sample, compares and promotes them against a throwaway tracking store, and checks that the drift gate passes on stable scores and fails on shifted ones. That keeps the whole loop, from training to the retraining signal, tested without any secrets.

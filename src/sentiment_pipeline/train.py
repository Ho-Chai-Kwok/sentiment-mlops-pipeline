"""Command-line entry point: load a CSV, split, train the baseline, evaluate and log one run."""

import argparse
from pathlib import Path

from sentiment_pipeline.baseline import train_baseline
from sentiment_pipeline.data import load_reviews
from sentiment_pipeline.metrics import evaluate
from sentiment_pipeline.split import split_reviews
from sentiment_pipeline.tracking import log_training_run


def run_training(data: Path, c: float = 1.0, max_features: int = 20_000, seed: int = 42) -> str:
    """Train and score the baseline on `data`, log it to MLflow and return the run id."""
    split = split_reviews(load_reviews(data), seed=seed)
    model = train_baseline(split.train, max_features=max_features, c=c, seed=seed)
    scores = {"val": evaluate(model, split.val), "test": evaluate(model, split.test)}
    params: dict[str, object] = {
        "data": data.name,
        "c": c,
        "max_features": max_features,
        "seed": seed,
        "n_train": len(split.train),
    }
    return log_training_run(model, params, scores)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Train the TF-IDF baseline and log it to MLflow.")
    parser.add_argument("data", type=Path, help="CSV file with text and label columns")
    parser.add_argument("--c", type=float, default=1.0, help="inverse regularisation strength")
    parser.add_argument("--max-features", type=int, default=20_000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    run_id = run_training(args.data, c=args.c, max_features=args.max_features, seed=args.seed)
    print(f"Logged run {run_id}")


if __name__ == "__main__":
    main()

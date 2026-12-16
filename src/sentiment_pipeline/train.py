"""Command-line entry point: load a CSV, split, train a model, evaluate and log one run."""

import argparse
from pathlib import Path

from sentiment_pipeline.baseline import train_baseline
from sentiment_pipeline.data import load_reviews
from sentiment_pipeline.metrics import evaluate
from sentiment_pipeline.split import split_reviews
from sentiment_pipeline.tracking import log_training_run


def run_training(
    data: Path,
    c: float = 1.0,
    max_features: int = 20_000,
    seed: int = 42,
    model_type: str = "baseline",
    epochs: int = 10,
) -> str:
    """Train and score a model on `data`, log it to MLflow and return the run id.

    Both model types log to the same experiment, so `sentiment-compare` ranks them together.
    """
    split = split_reviews(load_reviews(data), seed=seed)
    params: dict[str, object] = {"data": data.name, "model": model_type, "seed": seed}
    model: object
    if model_type == "neural":
        from sentiment_pipeline.neural import NeuralClassifier, train_neural  # torch is optional

        model = NeuralClassifier(*train_neural(split.train, epochs=epochs, seed=seed))
        params["epochs"] = epochs
    else:
        model = train_baseline(split.train, max_features=max_features, c=c, seed=seed)
        params |= {"c": c, "max_features": max_features}
    params["n_train"] = len(split.train)
    scores = {"val": evaluate(model, split.val), "test": evaluate(model, split.test)}
    return log_training_run(model, params, scores)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Train a sentiment model and log it to MLflow.")
    parser.add_argument("data", type=Path, help="CSV file with text and label columns")
    parser.add_argument("--model", choices=["baseline", "neural"], default="baseline")
    parser.add_argument("--epochs", type=int, default=10, help="neural model only")
    parser.add_argument("--c", type=float, default=1.0, help="inverse regularisation strength")
    parser.add_argument("--max-features", type=int, default=20_000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    run_id = run_training(
        args.data, args.c, args.max_features, args.seed, model_type=args.model, epochs=args.epochs
    )
    print(f"Logged run {run_id}")


if __name__ == "__main__":
    main()

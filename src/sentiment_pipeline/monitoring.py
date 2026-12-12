"""Prometheus metrics for the serving app."""

from prometheus_client import CollectorRegistry, Counter, generate_latest


class ServingMetrics:
    """Holds the app's counters in its own registry, so each app (and test) starts at zero."""

    def __init__(self) -> None:
        self.registry = CollectorRegistry()
        self.predictions = Counter(
            "sentiment_predictions",
            "Predictions served, by predicted label.",
            ["label"],
            registry=self.registry,
        )

    def record_prediction(self, label: str) -> None:
        self.predictions.labels(label=label).inc()

    def render(self) -> bytes:
        """Text exposition format that a Prometheus server scrapes from /metrics."""
        return generate_latest(self.registry)

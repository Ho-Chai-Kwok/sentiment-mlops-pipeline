"""Prometheus metrics for the serving app."""

from prometheus_client import CollectorRegistry, Counter, Histogram, generate_latest

# Latency buckets in seconds; a TF-IDF model answers in milliseconds, so most land low.
LATENCY_BUCKETS = (0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5)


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
        # The histogram's _count series doubles as the request counter per endpoint.
        self.request_latency = Histogram(
            "sentiment_request_duration_seconds",
            "Time spent handling a request, by endpoint and status code.",
            ["endpoint", "status"],
            buckets=LATENCY_BUCKETS,
            registry=self.registry,
        )

    def record_request(self, endpoint: str, status: int, seconds: float) -> None:
        self.request_latency.labels(endpoint=endpoint, status=str(status)).observe(seconds)

    def record_prediction(self, label: str) -> None:
        self.predictions.labels(label=label).inc()

    def render(self) -> bytes:
        """Text exposition format that a Prometheus server scrapes from /metrics."""
        return generate_latest(self.registry)

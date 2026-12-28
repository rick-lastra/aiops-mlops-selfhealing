"""Prometheus metrics for the serving API."""

from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram


class ServingMetrics:
    """Encapsulates API and model telemetry in an isolated CollectorRegistry."""

    def __init__(self, registry: CollectorRegistry | None = None) -> None:
        self.registry = registry or CollectorRegistry()
        self.requests_total = Counter(
            "api_requests_total",
            "Total HTTP requests handled by the serving API.",
            ["endpoint", "status"],
            registry=self.registry,
        )
        self.request_latency_seconds = Histogram(
            "api_request_latency_seconds",
            "HTTP request latency in seconds.",
            ["endpoint"],
            buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0),
            registry=self.registry,
        )
        self.prediction_value = Histogram(
            "api_prediction_value",
            "Distribution of predicted hourly bike demand.",
            buckets=(0, 25, 50, 100, 200, 300, 400, 600, 800, 1000),
            registry=self.registry,
        )
        self.prediction_errors_total = Counter(
            "api_prediction_errors_total",
            "Total prediction errors by reason.",
            ["reason"],
            registry=self.registry,
        )
        self.model_loaded = Gauge(
            "api_model_loaded",
            "Whether a model is currently loaded (1) or not (0).",
            ["model_name", "model_alias"],
            registry=self.registry,
        )
        self.model_info = Gauge(
            "api_model_info",
            "Metadata for the currently loaded model version.",
            ["model_name", "model_alias", "model_version"],
            registry=self.registry,
        )

    def set_model_loaded(self, name: str, alias: str, version: str | None) -> None:
        self.model_loaded.labels(model_name=name, model_alias=alias).set(1.0 if version else 0.0)
        self.model_info.clear()
        if version is not None:
            self.model_info.labels(
                model_name=name,
                model_alias=alias,
                model_version=version,
            ).set(1.0)

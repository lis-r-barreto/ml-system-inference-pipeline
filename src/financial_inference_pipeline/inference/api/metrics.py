"""Prometheus metrics instrumentation for the Banking Inference API."""

from __future__ import annotations

from prometheus_client import (
    CONTENT_TYPE_LATEST,
    REGISTRY,
    CollectorRegistry,
    Counter,
    Gauge,
    Histogram,
    generate_latest,
)

_LATENCY_BUCKETS = (0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0)
_PROB_BUCKETS = (0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 1.0)


class InferenceMetrics:
    """Prometheus metric collectors for HTTP, model lifecycle, feature fetch, and ONNX scoring."""

    def __init__(self, registry: CollectorRegistry | None = None) -> None:
        self.registry = registry if registry is not None else REGISTRY

        self.http_requests_total = Counter(
            "inference_http_requests_total",
            "Total HTTP requests handled by the Inference API.",
            labelnames=("method", "endpoint", "status_code"),
            registry=self.registry,
        )
        self.http_request_duration_seconds = Histogram(
            "inference_http_request_duration_seconds",
            "HTTP request latency in seconds (segmented by status_class for Golden Signals).",
            labelnames=("method", "endpoint", "status_class"),
            buckets=_LATENCY_BUCKETS,
            registry=self.registry,
        )
        self.http_requests_in_progress = Gauge(
            "inference_http_requests_in_progress",
            "Number of HTTP requests currently in flight.",
            labelnames=("method", "endpoint"),
            registry=self.registry,
        )

        self.predictions_total = Counter(
            "inference_predictions_total",
            "Total predictions emitted by model, version, predicted class, and risk band.",
            labelnames=("model_name", "model_version", "predicted_class", "risk_band"),
            registry=self.registry,
        )
        self.prediction_probability = Histogram(
            "inference_prediction_probability",
            "Distribution of predicted positive-class probabilities per model.",
            labelnames=("model_name",),
            buckets=_PROB_BUCKETS,
            registry=self.registry,
        )
        self.stage_duration_seconds = Histogram(
            "inference_stage_duration_seconds",
            "Latency breakdown per inference stage (feature_fetch, onnx_inference, total).",
            labelnames=("model_name", "stage"),
            buckets=_LATENCY_BUCKETS,
            registry=self.registry,
        )
        self.errors_total = Counter(
            "inference_errors_total",
            "Total inference errors by model and error type.",
            labelnames=("model_name", "error_type"),
            registry=self.registry,
        )
        self.model_loaded_version = Gauge(
            "inference_model_loaded_version",
            "Currently loaded MLflow model version number in memory.",
            labelnames=("model_name", "status", "run_id"),
            registry=self.registry,
        )
        self.model_reloads_total = Counter(
            "inference_model_reloads_total",
            "Total model reload operations by model and outcome.",
            labelnames=("model_name", "outcome"),
            registry=self.registry,
        )
        self.batch_runs_total = Counter(
            "inference_batch_runs_total",
            "Total batch scoring executions by model and outcome.",
            labelnames=("model_name", "outcome"),
            registry=self.registry,
        )
        self.batch_rows_scored = Gauge(
            "inference_batch_rows_scored",
            "Number of rows scored in the most recent batch run.",
            labelnames=("model_name",),
            registry=self.registry,
        )
        self.prediction_sink_records_total = Counter(
            "inference_prediction_sink_records_total",
            "Total online prediction records persisted to the prediction sink.",
            labelnames=("model_name", "outcome"),
            registry=self.registry,
        )

    def render_prometheus(self) -> tuple[bytes, str]:
        """Serialize all registered metrics into Prometheus text exposition format."""
        return generate_latest(self.registry), CONTENT_TYPE_LATEST

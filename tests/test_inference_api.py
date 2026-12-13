"""End-to-end tests for FastAPI Inference Service, ModelLoader, FeatureConsumer, and Prometheus."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient
from financial_feature_store.adapters.in_memory import InMemoryFeatureStore
from financial_training_pipeline.adapters.in_memory_model_registry import InMemoryModelRegistry
from prometheus_client import CollectorRegistry

from financial_inference_pipeline.inference.api.app import InferenceSettings, create_app
from financial_inference_pipeline.inference.api.metrics import InferenceMetrics
from tests.onnx_fixtures import populate_feature_store, register_synthetic_model

_REPO_ROOT = Path(__file__).resolve().parents[1]
_CONFIG_PATH = _REPO_ROOT / "configs" / "credit_risk.yaml"


def _build_test_client(tmp_path: Path) -> tuple[TestClient, InMemoryFeatureStore]:
    store = InMemoryFeatureStore()
    populate_feature_store(store, num_customers=30, num_apps=60, seed=23)
    registry = InMemoryModelRegistry()
    register_synthetic_model(
        store,
        registry,
        tmp_path / "models",
        store_type="batch",
        domain="credit",
        promote=True,
    )

    settings = InferenceSettings(
        credit_risk_config_path=_CONFIG_PATH,
        prediction_output_dir=tmp_path / "predictions",
        model_resolution_mode="latest",
        preload_models=True,
    )
    metrics = InferenceMetrics(registry=CollectorRegistry())
    app = create_app(
        feature_store=store,
        model_registry=registry,
        settings=settings,
        metrics=metrics,
    )
    return TestClient(app), store


def test_health_ready_models_and_reload(tmp_path: Path) -> None:
    client, _ = _build_test_client(tmp_path)
    with client:
        health = client.get("/health")
        assert health.status_code == 200
        assert health.json()["status"] == "ok"

        ready = client.get("/ready")
        assert ready.status_code == 200
        ready_body = ready.json()
        assert ready_body["ready"] is True
        assert ready_body["models_loaded"] == 1

        models_resp = client.get("/models")
        assert models_resp.status_code == 200
        models = {m["model_name"]: m for m in models_resp.json()["models"]}
        assert "credit_risk_batch" in models
        assert models["credit_risk_batch"]["loaded"] is True
        assert models["credit_risk_batch"]["model_version"] == 1

        reload_resp = client.post("/models/reload")
        assert reload_resp.status_code == 200
        assert reload_resp.json()["reloaded"]["credit_risk_batch"] == 1


def test_predict_via_feast_and_prometheus_metrics(tmp_path: Path) -> None:
    client, _ = _build_test_client(tmp_path)
    with client:
        samples_resp = client.get("/models/credit_risk_batch/sample-entities?limit=3")
        assert samples_resp.status_code == 200
        samples = samples_resp.json()["samples"]
        assert len(samples) == 3

        pred_resp = client.post(
            "/predict/credit_risk_batch",
            json={"entities": samples, "decision_threshold": 0.5},
        )
        assert pred_resp.status_code == 200
        body = pred_resp.json()
        assert body["model_name"] == "credit_risk_batch"
        assert body["model_version"] == 1
        assert body["feature_source"] == "feast"
        assert len(body["predictions"]) == 3
        for item in body["predictions"]:
            assert 0.0 <= item["probability"] <= 1.0
            assert item["predicted_class"] in (0, 1)
            assert item["risk_band"] in ("low", "medium", "high")

        # Partial entity key backfill (only application_id)
        partial_resp = client.post(
            "/predict/credit_risk_batch",
            json={"entities": [{"application_id": samples[0]["application_id"]}]},
        )
        assert partial_resp.status_code == 200
        assert len(partial_resp.json()["predictions"]) == 1

        # Trigger batch scoring via API
        batch_resp = client.post("/predict/batch/credit-risk", json={})
        assert batch_resp.status_code == 200
        assert batch_resp.json()["rows_scored"] == 60

        # Verify Prometheus metrics exposition (including Golden Signals status_class)
        metrics_resp = client.get("/metrics")
        assert metrics_resp.status_code == 200
        metrics_text = metrics_resp.text
        assert "inference_http_requests_total" in metrics_text
        assert "inference_http_request_duration_seconds" in metrics_text
        assert 'status_class="2xx"' in metrics_text
        assert "inference_predictions_total" in metrics_text
        assert "inference_stage_duration_seconds" in metrics_text
        assert "inference_model_loaded_version" in metrics_text
        assert "inference_batch_runs_total" in metrics_text


def test_predict_validation_errors(tmp_path: Path) -> None:
    client, _ = _build_test_client(tmp_path)
    with client:
        missing_payload = client.post("/predict/credit_risk_batch", json={})
        assert missing_payload.status_code == 422

        unknown_model = client.post(
            "/predict/nonexistent_model",
            json={"entities": [{"customer_id": "CUST-0001"}]},
        )
        assert unknown_model.status_code == 404

        injection_model = client.post(
            "/predict/foo' OR name LIKE '%",
            json={"entities": [{"customer_id": "CUST-0001"}]},
        )
        assert injection_model.status_code == 422

"""End-to-end tests for FastAPI Inference Service, Online Store, Prediction Sink, and Metrics."""

from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient
from financial_feature_store.adapters.in_memory import InMemoryFeatureStore
from prometheus_client import CollectorRegistry

from financial_inference_pipeline.inference.api.app import InferenceSettings, create_app
from financial_inference_pipeline.inference.api.metrics import InferenceMetrics
from financial_inference_pipeline.inference.registry import InMemoryModelReader
from tests.onnx_fixtures import populate_feature_store, register_synthetic_model

_REPO_ROOT = Path(__file__).resolve().parents[1]
_CONFIG_PATH = _REPO_ROOT / "configs" / "credit_risk.yaml"


def _build_test_client(tmp_path: Path) -> tuple[TestClient, Path]:
    store = InMemoryFeatureStore()
    populate_feature_store(store, num_customers=30, num_apps=60, seed=23)
    registry = InMemoryModelReader()
    register_synthetic_model(
        store,
        registry,
        tmp_path / "models",
        store_type="batch",
        domain="credit",
        promote=True,
    )
    register_synthetic_model(
        store,
        registry,
        tmp_path / "models",
        store_type="real_time",
        domain="fraud",
        promote=False,
    )

    online_sink_dir = tmp_path / "online_sink"
    settings = InferenceSettings(
        credit_risk_config_path=_CONFIG_PATH,
        prediction_output_dir=tmp_path / "predictions",
        online_sink_dir=online_sink_dir,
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
    return TestClient(app), online_sink_dir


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
        assert ready_body["models_loaded"] == 2

        models_resp = client.get("/models")
        assert models_resp.status_code == 200
        models = {m["model_name"]: m for m in models_resp.json()["models"]}
        assert models["credit_risk_batch"]["loaded"] is True
        assert models["fraud_online"]["loaded"] is True

        reload_resp = client.post("/models/reload")
        assert reload_resp.status_code == 200
        assert reload_resp.json()["reloaded"]["credit_risk_batch"] == 1
        assert reload_resp.json()["reloaded"]["fraud_online"] == 1


def test_predict_offline_online_sink_and_prometheus_metrics(tmp_path: Path) -> None:
    client, online_sink_dir = _build_test_client(tmp_path)
    with client:
        # 1. Batch domain uses Feast offline store
        samples = client.get("/models/credit_risk_batch/sample-entities?limit=3").json()["samples"]
        pred_resp = client.post(
            "/predict/credit_risk_batch",
            json={"entities": samples, "decision_threshold": 0.5},
        )
        assert pred_resp.status_code == 200
        body = pred_resp.json()
        assert body["feature_source"] == "feast_offline"
        assert len(body["predictions"]) == 3

        # 2. Real-time domain (`fraud_online`) uses Feast online store
        fraud_samples = client.get("/models/fraud_online/sample-entities?limit=2").json()["samples"]
        online_resp = client.post(
            "/predict/fraud_online",
            json={"entities": fraud_samples},
        )
        assert online_resp.status_code == 200
        online_body = online_resp.json()
        assert online_body["feature_source"] == "feast_online"
        assert len(online_body["predictions"]) == 2

        # 3. Verify OnlinePredictionSink persisted JSONL records
        sink_file = online_sink_dir / "fraud_online" / "predictions.jsonl"
        assert sink_file.is_file()
        sink_lines = [
            json.loads(line) for line in sink_file.read_text(encoding="utf-8").splitlines()
        ]
        assert len(sink_lines) == 2
        assert sink_lines[0]["feature_source"] == "feast_online"
        assert sink_lines[0]["model_name"] == "fraud_online"

        # 4. Trigger batch scoring via API
        batch_resp = client.post("/predict/batch/credit-risk", json={})
        assert batch_resp.status_code == 200
        assert batch_resp.json()["rows_scored"] == 60

        # 5. Verify Prometheus Golden Signals + ML + Sink metrics
        metrics_text = client.get("/metrics").text
        assert "inference_http_requests_total" in metrics_text
        assert 'status_class="2xx"' in metrics_text
        assert "inference_predictions_total" in metrics_text
        assert "inference_stage_duration_seconds" in metrics_text
        assert "inference_prediction_sink_records_total" in metrics_text


def test_predict_validation_errors(tmp_path: Path) -> None:
    client, _ = _build_test_client(tmp_path)
    with client:
        assert client.post("/predict/credit_risk_batch", json={}).status_code == 422
        assert (
            client.post(
                "/predict/nonexistent_model",
                json={"entities": [{"customer_id": "CUST-0001"}]},
            ).status_code
            == 404
        )
        assert (
            client.post(
                "/predict/foo' OR name LIKE '%",
                json={"entities": [{"customer_id": "CUST-0001"}]},
            ).status_code
            == 422
        )

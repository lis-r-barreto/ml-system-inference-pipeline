# Inference API Contract & Cross-Layer Integration

- **Service:** `financial-inference-pipeline` (FastAPI + ONNX Runtime)
- **Base URL (local Docker):** `http://127.0.0.1:8000`
- **OpenAPI / Swagger UI:** `http://127.0.0.1:8000/docs`
- **Content-Type:** `application/json` (except `GET /metrics` which returns `text/plain; version=0.0.4`)

---

## 1. Cross-Layer Integration Architecture

This repository owns **only the Inference layer (I)** of the Hopsworks FTI architecture and integrates with the sibling repositories strictly through shared storage and contracts:

```mermaid
flowchart LR
    subgraph F["ml-system-feature-pipeline (F)"]
        AF["Airflow DAGs<br/>(batch & 5m micro-batch)"]
        FS["Feast Feature Store<br/>feast_data volume<br/>(Parquet offline + SQLite online)"]
        AF --> FS
    end

    subgraph T["ml-system-training-pipeline (T)"]
        TR["LightGBM -> ONNX Trainer"]
        MLF["MLflow Model Registry<br/>http://mlflow:5000<br/>(model.onnx + plain-dict preprocessor.joblib)"]
        FS -. "read-only offline join" .-> TR
        TR --> MLF
    end

    subgraph I["ml-system-inference-pipeline (I)"]
        API["FastAPI Inference API<br/>(ONNX Runtime, UID 50000)"]
        BATCH["Batch Scorer CLI<br/>(serve-batch)"]
        SINK["Prediction Artifacts & Sink<br/>(Parquet/JSON/HTML + Online JSONL)"]
        PROM["Prometheus (:9090)"]
        GRAF["Grafana (:3000)<br/>Four Golden Signals + ML"]

        FS -. "feast_data:ro (online & offline)" .-> API
        FS -. "feast_data:ro (offline)" .-> BATCH
        MLF -. "mlflow_net (latest/champion ONNX)" .-> API
        MLF -. "mlflow_net (latest/champion ONNX)" .-> BATCH
        API --> SINK
        BATCH --> SINK
        PROM -->|scrape /metrics| API
        GRAF -->|PromQL| PROM
    end
```

### Integration Contracts

| Upstream Repo | Integration Interface | Transport / Mechanism | Data / Artifact Contract |
| :--- | :--- | :--- | :--- |
| **`ml-system-feature-pipeline`** | Feast Feature Store (`read_only=True`) | External Docker volume `ml-system-feature-pipeline_feast_data` mounted `:ro` at `/app/feature_repo/data` (UID `50000`) | Unencoded Feature Groups (`customer_profiles`, `card_window_aggs`, `credit_applications`) + `_schema_hashes.json` + `online_store.db` |
| **`ml-system-training-pipeline`** | MLflow Model Registry (read-only `MlflowClient`) | External Docker network `ml-system-training-pipeline_default` (`MLFLOW_TRACKING_URI=http://mlflow:5000`) | Registered Model versions (`credit_risk_batch`, `fraud_batch`, `churn_batch`, `fraud_online`) containing `bundle/model.onnx`, `bundle/preprocessor.joblib` (plain dict), and lineage tags (`feature_view_name`, `feature_view_version`, `feature_schema_hash`) |

---

## 2. Registered Domain Models & Entity Keys

| `model_name` | `store_type` | `domain` | Feature Store Path | Required Entity Keys |
| :--- | :--- | :--- | :--- | :--- |
| `credit_risk_batch` | `batch` | `credit` | `feast_offline` | `application_id`, `customer_id` *(auto-backfills `customer_id` if only `application_id` is sent)* |
| `fraud_batch` | `batch` | `fraud` | `feast_offline` | `cc_num`, `customer_id` *(auto-backfills `customer_id` if only `cc_num` is sent)* |
| `churn_batch` | `batch` | `churn` | `feast_offline` | `customer_id` |
| `fraud_online` | `real_time` | `fraud` | `feast_online` (~10 ms) | `cc_num`, `customer_id` *(auto-backfills `customer_id` if only `cc_num` is sent)* |

---

## 3. HTTP Endpoints

### `GET /health`
Liveness probe.

- **200 OK**
```json
{
  "status": "ok",
  "service": "financial-inference-pipeline",
  "version": "0.1.0"
}
```

---

### `GET /ready`
Readiness probe reporting Feast Feature Store schema availability, loaded model count, and active registry resolution mode.

- **200 OK**
```json
{
  "ready": true,
  "feature_store_ready": true,
  "models_loaded": 4,
  "registry_backend": "mlflow",
  "resolution_mode": "latest",
  "feature_groups": {
    "customer_profiles": "<sha256>",
    "card_window_aggs": "<sha256>",
    "credit_applications": "<sha256>"
  }
}
```

---

### `GET /models`
Lists all 4 registered domain models, their Feast feature groups, entity keys, and currently cached MLflow version/run metadata.

- **200 OK**
```json
{
  "resolution_mode": "latest",
  "registry_backend": "mlflow",
  "models": [
    {
      "model_name": "fraud_online",
      "store_type": "real_time",
      "domain": "fraud",
      "feature_groups": ["customer_profiles", "card_window_aggs"],
      "entity_keys": ["cc_num", "customer_id"],
      "loaded": true,
      "model_version": 2,
      "status": "latest",
      "run_id": "<mlflow-run-id>",
      "feature_schema_hash": "<sha256>",
      "loaded_at": "2026-12-13T14:12:00+00:00",
      "metrics": { "roc_auc": 0.796, "default_recall": 0.708, "brier_score": 0.184 }
    }
  ]
}
```

---

### `POST /models/reload`
Hot-reloads the latest model versions from MLflow without restarting the container.

- **Query Parameters:**
  - `model_name` *(optional, string)* — Reload a single model; omit to reload all 4 domain models.
- **200 OK**
```json
{
  "reloaded": {
    "credit_risk_batch": 2,
    "fraud_batch": 2,
    "churn_batch": 2,
    "fraud_online": 2
  },
  "total_reloaded": 4
}
```
- **Error Responses:** `404` (model not registered in MLflow), `422` (invalid `model_name` format), `500` (sanitized internal error).

---

### `GET /models/{model_name}/sample-entities`
Returns up to `limit` (`1..50`, default `5`) recent entity records from the Feature Store for testing and interactive exploration.

- **200 OK**
```json
{
  "model_name": "fraud_online",
  "entity_keys": ["cc_num", "customer_id"],
  "samples": [
    {
      "cc_num": "4000000000000116",
      "customer_id": "CUST-00070",
      "event_timestamp": "2026-12-12T20:15:00+00:00"
    }
  ]
}
```
- **Error Responses:** `404` (unknown `model_name`).

---

### `POST /predict/{model_name}`
Scores one or more entities using ONNX Runtime and persists every emitted prediction to the append-only online prediction sink (`/app/artifacts/predictions/online/{model_name}/predictions.jsonl`).

- **Path Parameters:**
  - `model_name` — Must match `^[a-zA-Z0-9][a-zA-Z0-9_.-]{0,127}$` and exist in MLflow.
- **Request Body:**
```json
{
  "entities": [
    { "cc_num": "4000000000000116", "customer_id": "CUST-00070" }
  ],
  "features": null,
  "feature_overrides": null,
  "decision_threshold": 0.5,
  "low_risk_max": 0.30,
  "medium_risk_max": 0.60
}
```
  - Provide **either** `entities` (fetches features from Feast Online Store for `real_time` models or Offline Store for `batch` models, with optional per-row `feature_overrides`) **or** `features` (inline unencoded feature dicts).
- **200 OK**
```json
{
  "model_name": "fraud_online",
  "model_version": 2,
  "model_status": "latest",
  "run_id": "<mlflow-run-id>",
  "feature_source": "feast_online",
  "predictions": [
    {
      "entity": { "cc_num": "4000000000000116", "customer_id": "CUST-00070" },
      "probability": 0.7092894911766052,
      "predicted_class": 1,
      "risk_band": "high"
    }
  ],
  "latency_ms": 9.972,
  "scored_at": "2026-12-13T14:12:19.188183+00:00"
}
```
- **Error Responses:**
  - `404` — Model not found in MLflow Model Registry.
  - `422` — Invalid `model_name`, missing both `entities` and `features`, invalid thresholds (`low_risk_max >= medium_risk_max`), missing entity keys, or schema/feature mismatch.
  - `500` — Sanitized internal error (details logged server-side only).

---

### `POST /predict/batch/credit-risk`
Triggers the ONNX-only `CreditRiskBatchScorer` over all `credit_applications` in Feast, enforcing Pandera input/output schemas and writing versioned Parquet, `latest_predictions.parquet`, `portfolio_summary.json`, and `portfolio_report.html`.

- **Request Body (optional):**
```json
{
  "model_resolution": "latest",
  "decision_threshold": 0.5
}
```
- **200 OK:** Returns `BatchInferenceResult` JSON (`rows_scored`, `predicted_defaults`, `default_rate`, `mean_default_probability`, `risk_band_counts`, and output artifact paths).

---

### `GET /metrics`
Prometheus exposition endpoint scraped every 5 seconds by Prometheus (`:9090`).

| Metric | Type | Labels | Golden Signal / Category |
| :--- | :--- | :--- | :--- |
| `inference_http_request_duration_seconds` | Histogram | `method`, `endpoint`, `status_class` | **Latency** (2xx vs 4xx/5xx) |
| `inference_http_requests_total` | Counter | `method`, `endpoint`, `status_code` | **Traffic** & **Errors** |
| `inference_http_requests_in_progress` | Gauge | `method`, `endpoint` | **Saturation** |
| `process_cpu_seconds_total` | Counter | — | **Saturation** (CPU %) |
| `process_resident_memory_bytes` | Gauge | — | **Saturation** (RSS) |
| `process_open_fds` / `process_max_fds` | Gauge | — | **Saturation** (FDs %) |
| `inference_stage_duration_seconds` | Histogram | `model_name`, `stage` (`feature_fetch`, `onnx_inference`, `total`) | **ML Latency Breakdown** |
| `inference_predictions_total` | Counter | `model_name`, `model_version`, `predicted_class`, `risk_band` | **ML Throughput & Risk Mix** |
| `inference_prediction_probability` | Histogram | `model_name` | **ML Drift / Score Distribution** |
| `inference_errors_total` | Counter | `model_name`, `error_type` | **ML Errors** |
| `inference_model_loaded_version` | Gauge | `model_name`, `status`, `run_id` | **Model Lifecycle** |
| `inference_model_reloads_total` | Counter | `model_name`, `outcome` | **Model Lifecycle** |
| `inference_batch_runs_total` / `inference_batch_rows_scored` | Counter / Gauge | `model_name`, `outcome` | **Batch Scoring** |
| `inference_prediction_sink_records_total` | Counter | `model_name`, `outcome` | **Online Prediction Sink** |

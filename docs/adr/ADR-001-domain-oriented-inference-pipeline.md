# ADR-001: Domain-Oriented Inference Pipeline Architecture (FTI + FastAPI + ONNX + Prometheus/Grafana)

- **Status:** Accepted
- **Date:** 2026-12-13
- **Reference:** *From MLOps to ML Systems with Feature/Training/Inference Pipelines* (Hopsworks)

## Context

We are building a standalone, containerized **Financial Inference Pipeline** repository (`ml-system-inference-pipeline`) dedicated exclusively to the **Inference Pipeline (I)** layer of the Hopsworks FTI architecture.

According to the Hopsworks FTI architecture:
1. Inference pipelines are developed, tested, deployed, and scaled independently from **Feature (F)** and **Training (T)** pipelines, communicating through the shared stateful storage layer (**Feature Store** and **Model Registry**).
2. **Batch inference pipelines** read point-in-time consistent snapshots from the **Offline Feature Store**, while **online inference pipelines** read precomputed features from the **Online Feature Store** with low latency.
3. Inference must apply the exact preprocessing fitted during training without introducing a code-level dependency on training libraries (`lightgbm`, `skl2onnx`, `onnxmltools`) or training packages (`financial-training-pipeline`).
4. Production ML services require automated testing, artifact versioning, a prediction sink for downstream feedback/drift monitoring, and real-time operational observability (Google SRE **Four Golden Signals** + ML-specific metrics).

## Decision

1. **Zero Code Coupling to `ml-system-training-pipeline` (Storage-Only Integration):**
   - `ml-system-inference-pipeline` does **not** depend on `financial-training-pipeline` or any training ML library (`lightgbm`, `onnxmltools`, `skl2onnx`).
   - Models are consumed exclusively over the **MLflow Model Registry** (`MlflowModelReader` using `mlflow.tracking.MlflowClient`) via the shared Docker network (`ml-system-training-pipeline_default` at `http://mlflow:5000`).
   - `InferencePreprocessor` loads the plain-dict `preprocessor.joblib` (`sklearn.compose.ColumnTransformer` + column metadata) produced by training, guaranteeing identical feature encoding without train-serve skew or pickle class coupling.
   - By default (`MODEL_RESOLUTION_MODE=latest`), the API serves the latest registered model version per domain (with `champion` and `champion_or_latest` modes supported via environment variable) and supports zero-downtime hot-reload via `POST /models/reload`.

2. **Dual-Path Feature Store Integration with `ml-system-feature-pipeline`:**
   - Consumes `financial-feature-store` (`../ml-system-feature-pipeline`) in read-only mode (`FeastFeatureStore(..., read_only=True)`) mounting the shared Docker volume `ml-system-feature-pipeline_feast_data:ro`.
   - **Online Serving (`store_type="real_time"`, e.g. `fraud_online`):** retrieves features from Feast's SQLite **Online Store** via `get_online_features()`, achieving ~10 ms end-to-end inference latency.
   - **Batch Serving (`store_type="batch"`, e.g. `credit_risk_batch`, `fraud_batch`, `churn_batch`):** retrieves point-in-time consistent snapshots via `get_historical_features()`.

3. **Domain Parity (`src/financial_inference_pipeline/domains/registry.py`):**
   - Mirrors all 4 `(store_type, domain)` cases from `ml-system-feature-pipeline`:
     - `batch` / `credit` → `credit_risk_batch` (strict Pandera validation + Parquet/JSON/HTML portfolio report)
     - `batch` / `fraud` → `fraud_batch` (batch Parquet + JSON summary)
     - `batch` / `churn` → `churn_batch` (batch Parquet + JSON summary)
     - `real_time` / `fraud` → `fraud_online` (low-latency FastAPI + Feast Online Store)

4. **Security-Hardened Non-Root Docker Stack & Online Prediction Sink:**
   - Both `docker/Dockerfile.api` and `docker/Dockerfile.serve` run as non-root `appuser` (UID/GID `50000`, matching `ml-system-feature-pipeline`'s shared volume ownership, shell `/usr/sbin/nologin`).
   - All exposed ports bind exclusively to `127.0.0.1` (`8000`, `9090`, `3000`).
   - `model_name` inputs are validated against a strict allowlist regex before querying MLflow (preventing filter injection), and 500 errors are sanitized.
   - Every online prediction is persisted to an append-only JSONL prediction sink (`/app/artifacts/predictions/online/<model_name>/predictions.jsonl`) for ground-truth feedback and drift monitoring.

5. **Observability with Prometheus & Grafana (Four Golden Signals + ML Lifecycle):**
   - FastAPI exposes `/metrics` with HTTP **Latency** (segmented by `status_class`: `2xx`/`4xx`/`5xx`), **Traffic** (`req/s` per endpoint), **Errors** (`4xx`/`5xx` % + inference errors), and **Saturation** (CPU %, RSS memory, open FDs %, in-flight requests), alongside ML metrics (`inference_stage_duration_seconds` for `feature_fetch` vs `onnx_inference`, `inference_predictions_total`, `inference_prediction_probability`, `inference_model_loaded_version`, `inference_prediction_sink_records_total`).
   - Prometheus (`:9090`) scrapes `api:8000/metrics` every 5s; Grafana (`:3000`) auto-provisions the Prometheus datasource and the **Four Golden Signals & ML Overview** dashboard.

## Consequences

- **Positive:**
  - True Hopsworks FTI separation: `I` has zero runtime or build dependency on `T` and runs ONNX Runtime only.
  - Sub-15 ms online inference for `fraud_online` via Feast Online Store vs. point-in-time batch scoring for offline domains.
  - Full production-grade observability (Four Golden Signals + ML stage latency + prediction sink) out of the box in Docker.
- **Trade-offs:**
  - Docker builds require `../ml-system-feature-pipeline` via Compose `additional_contexts: feature_store` for Feast contracts/adapters.
  - Local Docker Compose assumes `ml-system-feature-pipeline_feast_data` volume and `ml-system-training-pipeline_default` network exist (with an optional `--profile mlflow` fallback if the training stack is stopped).

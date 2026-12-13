# Reproduction Tutorial: Docker + Feast + MLflow + FastAPI + Prometheus & Grafana

This tutorial reproduces the full **Inference Pipeline (I)** locally using Docker, integrated with the upstream **Feature Pipeline (F)** and **Training Pipeline (T)**.

## Prerequisites

- Docker Engine + Docker Compose v2
- `uv` (`>=0.5`) for local lint/typecheck/unit tests
- All three sibling repositories cloned under the same parent directory:
  ```text
  repos/
  ├── ml-system-feature-pipeline/
  ├── ml-system-training-pipeline/
  └── ml-system-inference-pipeline/
  ```

---

## Step 1 — Ensure Upstream Feature Store & Trained Models Exist

1. **Feature Store (`ml-system-feature-pipeline`):**
   Populate the shared `ml-system-feature-pipeline_feast_data` Docker volume (offline Parquet + online SQLite store):
   ```bash
   cd ../ml-system-feature-pipeline
   make feature
   ```

2. **MLflow & Trained Models (`ml-system-training-pipeline`):**
   Start MLflow (`http://127.0.0.1:5000`) and train all 4 domain models (`credit_risk_batch`, `fraud_batch`, `churn_batch`, `fraud_online`):
   ```bash
   cd ../ml-system-training-pipeline
   make mlflow
   make train-all
   ```

---

## Step 2 — Start the Inference & Monitoring Stack

From `ml-system-inference-pipeline/`:

```bash
make up
```

This builds and starts three containers (bound to `127.0.0.1` only, with `api` running as non-root `appuser` UID `50000`):
- **FastAPI Inference API:** `http://127.0.0.1:8000` (Swagger UI at `/docs`)
- **Prometheus:** `http://127.0.0.1:9090` (Targets at `/targets`)
- **Grafana:** `http://127.0.0.1:3000` (pre-provisioned **Four Golden Signals & ML Overview** dashboard)

*(Optional: if `ml-system-training-pipeline`'s MLflow container is stopped, run `docker compose --profile mlflow up -d mlflow` to serve the shared `mlflow_data` volume locally.)*

---

## Step 3 — Verify Health, Readiness & Loaded Models

```bash
# Liveness
curl -s http://127.0.0.1:8000/health | python3 -m json.tool

# Readiness (Feast schema hashes + loaded model count)
curl -s http://127.0.0.1:8000/ready | python3 -m json.tool

# List all 4 domain models with MLflow version, run_id, and metrics
curl -s http://127.0.0.1:8000/models | python3 -m json.tool
```

---

## Step 4 — Test Real-Time Online Inference (`fraud_online`)

`fraud_online` (`store_type=real_time`) queries Feast's **SQLite Online Store** (`feature_source: "feast_online"`) in ~10 ms:

```bash
# 1. Fetch sample entity keys from Feast
curl -s "http://127.0.0.1:8000/models/fraud_online/sample-entities?limit=2" | python3 -m json.tool

# 2. Score in real time
curl -s -X POST http://127.0.0.1:8000/predict/fraud_online \
  -H "Content-Type: application/json" \
  -d '{
    "entities": [
      {"cc_num": "4000000000000116", "customer_id": "CUST-00070"}
    ],
    "decision_threshold": 0.5
  }' | python3 -m json.tool
```

Verify the online prediction sink persisted the record:
```bash
docker compose exec api tail -n 5 /app/artifacts/predictions/online/fraud_online/predictions.jsonl
```

---

## Step 5 — Test Batch Inference (API & Containerized CLI)

```bash
# Trigger batch credit risk scoring via FastAPI
curl -s -X POST http://127.0.0.1:8000/predict/batch/credit-risk \
  -H "Content-Type: application/json" \
  -d '{}' | python3 -m json.tool

# Or run the containerized batch scorer across all 3 batch domains (credit, fraud, churn)
make serve-batch-all
```

---

## Step 6 — Hot-Reload After Retraining

Whenever `ml-system-training-pipeline` publishes a newer model version in MLflow, reload without restarting the API:

```bash
make reload-models
```

---

## Step 7 — Inspect Prometheus & Grafana (Four Golden Signals)

1. Generate a short burst of real-time predictions:
   ```bash
   for i in $(seq 1 15); do
     curl -sf -X POST http://127.0.0.1:8000/predict/fraud_online \
       -H "Content-Type: application/json" \
       -d '{"entities":[{"cc_num":"4000000000000116","customer_id":"CUST-00070"}]}' > /dev/null
   done
   ```
2. Open **Prometheus** (`http://127.0.0.1:9090/targets`) and verify `financial-inference-api` is `UP`.
3. Open **Grafana** (`http://127.0.0.1:3000`) and inspect:
   - **Four Golden Signals — Overview:** HTTP p95 Latency (2xx), Request Rate, Error Rate (%), Process CPU (%).
   - **Latency & Traffic:** p50/p95/p99 (2xx vs 4xx/5xx) and throughput by endpoint.
   - **Errors & Saturation:** HTTP 4xx/5xx + inference errors, CPU %, Open FDs %, Memory RSS, and In-Flight Requests.
   - **ML Inference & Model Lifecycle:** Stage Latency p95 (`feature_fetch` vs `onnx_inference`), Prediction Rate by Model & Risk Band, Predicted Probability Distribution (`p50`/`p95`), and Loaded MLflow Model Versions.

---

## Step 8 — Local Quality Gates & Teardown

```bash
make install
make check
make down
```

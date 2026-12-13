# ML System Inference Pipeline

Containerized, ONNX-only Banking Inference Pipeline (**FastAPI + ONNX Runtime + Batch Scorer**) with **Prometheus** and **Grafana** observability, directly integrated with:
- `../ml-system-feature-pipeline` (**Feast Feature Store**, mounted read-only via external volume `ml-system-feature-pipeline_feast_data`)
- `../ml-system-training-pipeline` (**MLflow Model Registry**, connected via external Docker network `ml-system-training-pipeline_default` at `http://mlflow:5000`)

## Cross-Pipeline Integration

```text
ml-system-feature-pipeline (Feast)          ml-system-training-pipeline (MLflow)
  └─ volume: feast_data (ro)                  └─ network: mlflow:5000 (latest ONNX + Preprocessor)
                \                                   /
                 v                                 v
        ┌───────────────────────────────────────────────────┐
        │      ml-system-inference-pipeline (Docker)        │
        │  - FastAPI Inference API  (127.0.0.1:8000)        │
        │  - Batch Credit Risk CLI  (profile: batch)        │
        │  - Prometheus Scraper     (127.0.0.1:9090)        │
        │  - Grafana Dashboards     (127.0.0.1:3000)        │
        └───────────────────────────────────────────────────┘
```

### Zero-Duplication Shared Packages
- Depends directly on `financial-feature-store[feature]` (`../ml-system-feature-pipeline`) for Feature Group contracts, Pandera validation, and `FeastFeatureStore(read_only=True)`.
- Depends directly on `financial-training-pipeline` (`../ml-system-training-pipeline`) for `MlflowModelRegistry`, `TabularPreprocessor`, and `TRAINING_DOMAIN_REGISTRY` (all 4 models: `credit_risk_batch`, `fraud_batch`, `churn_batch`, `fraud_online`).

## Supported Models

| Store Type | Domain | Model Name | Entity Keys |
| :--- | :--- | :--- | :--- |
| `batch` | `credit` | `credit_risk_batch` | `application_id`, `customer_id` |
| `batch` | `fraud` | `fraud_batch` | `cc_num`, `customer_id` |
| `batch` | `churn` | `churn_batch` | `customer_id` |
| `real_time` | `fraud` | `fraud_online` | `cc_num`, `customer_id` |

By default (`MODEL_RESOLUTION_MODE=latest`), the API loads the **latest version** registered in MLflow for each model (and supports `champion` or `champion_or_latest` via env var).

## FastAPI Endpoints (`http://127.0.0.1:8000`)

- `GET /health` — Liveness probe
- `GET /ready` — Readiness probe (Feast feature store status + loaded models)
- `GET /models` — Lists all 4 domain models with loaded MLflow version, alias/status, run ID, and metrics
- `POST /models/reload` — Hot-reloads the latest model versions from MLflow without restarting the container
- `GET /models/{model_name}/sample-entities` — Fetches sample entity keys from Feast for quick testing
- `POST /predict/{model_name}` — Scores entities via Feast point-in-time join (or inline `features`) using ONNX Runtime
- `POST /predict/batch/credit-risk` — Runs the ONNX batch credit risk scorer and writes Parquet/JSON/HTML artifacts
- `GET /metrics` — Prometheus metrics endpoint (HTTP latency/throughput, per-stage feature fetch vs ONNX latency, prediction counts by model & risk band, probability histograms, loaded model versions, and Python process CPU/memory)

## Docker Usage

Make sure `ml-system-feature-pipeline` has populated `feast_data` and `ml-system-training-pipeline` has MLflow running (`make mlflow` + `make train-all`), then:

```bash
# Start FastAPI (:8000), Prometheus (:9090), and Grafana (:3000, admin/admin)
make up

# Trigger hot-reload after training a new model version in ml-system-training-pipeline
make reload-models

# Run the ONNX Batch Credit Risk Scorer in Docker
make serve-batch

# Tear down containers
make down
```

If `ml-system-training-pipeline`'s MLflow container is stopped, you can start the shared MLflow volume locally via:
```bash
docker compose --profile mlflow up -d mlflow
```

## GitFlow Branching Model

- `main`: Long-lived production branch.
- `develop`: Long-lived integration branch.
- `feature/<kebab-case-description>`: Exclusive local development branches cut from `develop`.

## Local Quality Gates

```bash
make install
make check
```

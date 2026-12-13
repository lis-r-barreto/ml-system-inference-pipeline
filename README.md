# ML System Inference Pipeline

Containerized, ONNX-only Banking Inference Pipeline (**FastAPI + ONNX Runtime + Domain-Oriented Batch Scorer**) with **Prometheus** and **Grafana (Four Golden Signals + ML Lifecycle)** observability, integrated with:
- `../ml-system-feature-pipeline` (**Feast Feature Store**, mounted read-only via external volume `ml-system-feature-pipeline_feast_data` for both **Online Store** and **Offline Store** retrieval)
- `../ml-system-training-pipeline` (**MLflow Model Registry**, connected via external Docker network `ml-system-training-pipeline_default` at `http://mlflow:5000` with **zero code-level dependency** on the training package)

## Documentation & Architecture

- **Architecture Decision Record:** [ADR-001: Domain-Oriented Inference Pipeline Architecture](docs/adr/ADR-001-domain-oriented-inference-pipeline.md)
- **API Contract & Cross-Layer Integration:** [Inference API Contract](docs/api-contract.md)
- **Step-by-Step Tutorial:** [Reproduction Tutorial (Docker + Feast + MLflow + FastAPI + Prometheus & Grafana)](docs/tutorial.md)

## Supported Models & Serving Modes

Mirrors `ml-system-feature-pipeline` across `store_type` (`batch` vs `real_time`) and `domain` (`credit`, `fraud`, `churn`):

| Store Type | Domain | Model Name | Serving Mode | Feature Store Path | Entity Keys |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `batch` | `credit` | `credit_risk_batch` | Batch + On-Demand API | `feast_offline` | `application_id`, `customer_id` |
| `batch` | `fraud` | `fraud_batch` | Batch + On-Demand API | `feast_offline` | `cc_num`, `customer_id` |
| `batch` | `churn` | `churn_batch` | Batch + On-Demand API | `feast_offline` | `customer_id` |
| `real_time` | `fraud` | `fraud_online` | Real-Time Online API | `feast_online` (~10 ms) | `cc_num`, `customer_id` |

By default (`MODEL_RESOLUTION_MODE=latest`), the API loads the **latest version** registered in MLflow for each model (and supports `champion` or `champion_or_latest` via env var) with zero-downtime hot-reload (`POST /models/reload`). Every online prediction is persisted to an append-only JSONL prediction sink (`/app/artifacts/predictions/online/<model_name>/predictions.jsonl`).

## Demo & Screenshots

- **Video Demo (all API routes + Prometheus + Grafana):** [docs/media/demo.mp4](docs/media/demo.mp4)

### FastAPI Swagger UI (`http://127.0.0.1:8000/docs`)
![FastAPI Swagger UI](docs/media/fastapi-swagger.png)

### Live Real-Time Prediction (`POST /predict/fraud_online` via Feast Online Store)
![Live Real-Time Fraud Prediction](docs/media/fastapi-predict-online.png)

### Prometheus Targets (`http://127.0.0.1:9090/targets`)
![Prometheus Targets](docs/media/prometheus-targets.png)

### Grafana — Four Golden Signals (`http://127.0.0.1:3000`)
![Grafana Four Golden Signals](docs/media/grafana-golden-signals.png)

### Grafana — ML Inference & Model Lifecycle (`http://127.0.0.1:3000`)
![Grafana ML Inference and Model Lifecycle](docs/media/grafana-ml-lifecycle.png)

## Docker Usage

Ensure `ml-system-feature-pipeline` has populated `feast_data` and `ml-system-training-pipeline` has MLflow running (`make mlflow` + `make train-all`), then:

```bash
# Start FastAPI (:8000, non-root UID 50000), Prometheus (:9090), and Grafana (:3000)
make up

# Trigger zero-downtime model hot-reload after retraining
make reload-models

# Run batch scoring for all 3 batch domains (credit, fraud, churn)
make serve-batch-all

# Or run a single domain batch job
FEATURE_STORE_TYPE=batch FEATURE_DOMAIN=credit make serve-batch

# Tear down containers
make down
```

If `ml-system-training-pipeline`'s MLflow container is stopped, you can serve the shared MLflow volume locally via:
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

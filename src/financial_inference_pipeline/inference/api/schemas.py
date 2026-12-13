"""Pydantic request and response schemas for the Banking Inference API."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

from financial_inference_pipeline.inference.batch.credit_risk_scorer import (
    ModelResolutionMode,
    RiskBand,
)


class HealthResponse(BaseModel):
    status: Literal["ok"] = "ok"
    service: str = "financial-inference-pipeline"
    version: str = "0.1.0"


class ReadyResponse(BaseModel):
    ready: bool
    feature_store_ready: bool
    models_loaded: int
    registry_backend: str
    resolution_mode: str
    feature_groups: dict[str, str | None]


class ModelInfoResponse(BaseModel):
    model_name: str
    store_type: str
    domain: str
    feature_groups: list[str]
    entity_keys: list[str]
    loaded: bool
    model_version: int | None = None
    status: str | None = None
    run_id: str | None = None
    feature_schema_hash: str | None = None
    loaded_at: str | None = None
    metrics: dict[str, float] = Field(default_factory=dict)


class ModelsListResponse(BaseModel):
    resolution_mode: str
    registry_backend: str
    models: list[ModelInfoResponse]


class ReloadResponse(BaseModel):
    reloaded: dict[str, int]
    total_reloaded: int


class PredictRequest(BaseModel):
    """Score by entity keys (fetched from Feast) or inline unencoded feature dicts."""

    entities: list[dict[str, Any]] | None = Field(
        default=None,
        description="Entity records to resolve from Feast (e.g. [{'customer_id': 'CUST-0001'}]).",
    )
    features: list[dict[str, Any]] | None = Field(
        default=None,
        description="Optional inline unencoded feature dicts bypassing Feast lookup.",
    )
    feature_overrides: list[dict[str, Any]] | None = Field(
        default=None,
        description="Optional per-entity feature overrides applied after Feast retrieval.",
    )
    decision_threshold: float = Field(default=0.5, ge=0.0, le=1.0)
    low_risk_max: float = Field(default=0.30, gt=0.0, lt=1.0)
    medium_risk_max: float = Field(default=0.60, gt=0.0, lt=1.0)


class PredictionItem(BaseModel):
    entity: dict[str, Any]
    probability: float
    predicted_class: int
    risk_band: RiskBand


class PredictResponse(BaseModel):
    model_name: str
    model_version: int
    model_status: str
    run_id: str
    feature_source: Literal["feast_online", "feast_offline", "inline"]
    predictions: list[PredictionItem]
    latency_ms: float
    scored_at: str


class SampleEntitiesResponse(BaseModel):
    model_name: str
    entity_keys: list[str]
    samples: list[dict[str, Any]]


class BatchCreditRiskRequest(BaseModel):
    model_resolution: ModelResolutionMode | None = None
    decision_threshold: float | None = Field(default=None, ge=0.0, le=1.0)

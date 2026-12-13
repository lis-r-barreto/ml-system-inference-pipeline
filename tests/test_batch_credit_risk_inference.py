"""Tests for ONNX-only Batch Inference (Credit Risk + Domain-Oriented Batch Pipeline)."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd
import pytest
from financial_feature_store.adapters.in_memory import InMemoryFeatureStore
from financial_feature_store.core.contracts import (
    BATCH_CREDIT_RISK_OUTPUT_COLUMNS,
    RISK_BAND_VALUES,
)
from financial_feature_store.core.validation import validate_batch_credit_risk_outputs
from financial_feature_store.ports.feature_store import SchemaMismatchError
from financial_training_pipeline.adapters.in_memory_model_registry import InMemoryModelRegistry

from financial_inference_pipeline.domains.registry import (
    list_inference_domain_specs,
    resolve_inference_domain_by_model,
    resolve_inference_domain_spec,
)
from financial_inference_pipeline.inference.batch.credit_risk_scorer import (
    CreditRiskBatchScorer,
    assign_risk_band,
    load_credit_risk_config,
)
from financial_inference_pipeline.inference.batch.pipeline import run_domain_batch_inference
from tests.onnx_fixtures import populate_feature_store, register_synthetic_model

_REPO_ROOT = Path(__file__).resolve().parents[1]
_CONFIG_PATH = _REPO_ROOT / "configs" / "credit_risk.yaml"


def test_domain_registry_and_config() -> None:
    specs = list_inference_domain_specs()
    assert len(specs) == 4
    assert resolve_inference_domain_spec("batch", "credit").model_name == "credit_risk_batch"
    assert resolve_inference_domain_spec("batch", "fraud").serving_mode == "batch"
    assert resolve_inference_domain_spec("real_time", "fraud").serving_mode == "online"
    assert resolve_inference_domain_by_model("churn_batch").domain == "churn"

    cfg = load_credit_risk_config(_CONFIG_PATH)
    assert cfg.model_name == "credit_risk_batch"
    assert assign_risk_band(0.10) == "low"
    assert assign_risk_band(0.45) == "medium"
    assert assign_risk_band(0.85) == "high"


def test_batch_credit_risk_scorer_end_to_end(tmp_path: Path) -> None:
    store = InMemoryFeatureStore()
    apps = populate_feature_store(store)
    registry = InMemoryModelRegistry()
    register_synthetic_model(
        store, registry, tmp_path / "models", store_type="batch", domain="credit"
    )

    cfg = load_credit_risk_config(_CONFIG_PATH, output_dir_override=tmp_path / "predictions")
    scorer = CreditRiskBatchScorer(
        feature_store=store,
        model_registry=registry,
        config=cfg,
        clock=lambda: datetime(2026, 6, 1, 12, 0, tzinfo=UTC),
    )
    result = scorer.score()

    assert result.rows_scored == len(apps)
    assert result.model_name == "credit_risk_batch"
    assert result.model_version == 1
    assert set(result.risk_band_counts.keys()) == set(RISK_BAND_VALUES)
    assert Path(result.predictions_path).is_file()
    assert Path(result.latest_predictions_path).is_file()
    assert Path(result.summary_path).is_file()
    assert Path(result.report_path).is_file()

    scored_df = pd.read_parquet(result.latest_predictions_path)
    assert tuple(scored_df.columns) == BATCH_CREDIT_RISK_OUTPUT_COLUMNS
    validate_batch_credit_risk_outputs(scored_df)

    summary = json.loads(Path(result.summary_path).read_text(encoding="utf-8"))
    assert summary["rows_scored"] == len(apps)


def test_domain_batch_pipeline_for_fraud_and_churn(tmp_path: Path) -> None:
    store = InMemoryFeatureStore()
    populate_feature_store(store, num_customers=25, num_apps=40)
    registry = InMemoryModelRegistry()

    for domain in ("fraud", "churn"):
        register_synthetic_model(
            store,
            registry,
            tmp_path / "models",
            store_type="batch",
            domain=domain,
            promote=False,
        )
        res = run_domain_batch_inference(
            store_type="batch",
            domain=domain,
            output_dir=tmp_path / "predictions" / domain,
            model_resolution="latest",
            feature_store=store,
            model_registry=registry,
        )
        assert res["store_type"] == "batch"
        assert res["domain"] == domain
        assert res["rows_scored"] == 25
        assert Path(str(res["latest_predictions_path"])).is_file()
        assert Path(str(res["summary_path"])).is_file()


def test_batch_scorer_rejects_missing_champion_or_schema_mismatch(tmp_path: Path) -> None:
    store = InMemoryFeatureStore()
    populate_feature_store(store)
    registry = InMemoryModelRegistry()

    cfg = load_credit_risk_config(_CONFIG_PATH, output_dir_override=tmp_path / "predictions")
    scorer = CreditRiskBatchScorer(feature_store=store, model_registry=registry, config=cfg)
    with pytest.raises(RuntimeError, match="No @champion registered"):
        scorer.score()

    register_synthetic_model(
        store, registry, tmp_path / "models", store_type="batch", domain="credit"
    )

    empty_store = InMemoryFeatureStore()
    bad_scorer = CreditRiskBatchScorer(
        feature_store=empty_store,
        model_registry=registry,
        config=cfg,
    )
    with pytest.raises(SchemaMismatchError):
        bad_scorer.score()

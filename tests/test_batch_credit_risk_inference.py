"""Tests for ONNX-only Batch Credit Risk Inference (migrated from banking-mlops-fti-platform)."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from financial_feature_store.adapters.in_memory import InMemoryFeatureStore
from financial_feature_store.core.contracts import (
    BATCH_CREDIT_RISK_OUTPUT_COLUMNS,
    CARD_WINDOW_AGGS_CONTRACT,
    CREDIT_APPLICATIONS_CONTRACT,
    CUSTOMER_PROFILES_CONTRACT,
    RISK_BAND_VALUES,
)
from financial_feature_store.core.validation import validate_batch_credit_risk_outputs
from financial_feature_store.ports.feature_store import FeatureStore, SchemaMismatchError
from financial_training_pipeline.adapters.in_memory_model_registry import InMemoryModelRegistry
from financial_training_pipeline.training.gates import CreditRiskGateConfig
from financial_training_pipeline.training.pipeline import TrainingPipeline

from financial_inference_pipeline.inference.batch.credit_risk_scorer import (
    CreditRiskBatchScorer,
    assign_risk_band,
    load_credit_risk_config,
)

pytest.importorskip("lightgbm")

_REPO_ROOT = Path(__file__).resolve().parents[1]
_CONFIG_PATH = _REPO_ROOT / "configs" / "credit_risk.yaml"


def _populate_separable_credit_store(
    store: FeatureStore,
    *,
    num_customers: int = 120,
    num_apps: int = 300,
    seed: int = 17,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    base_time = datetime(2026, 1, 1, tzinfo=UTC)

    tiers = np.array([35_000.0, 75_000.0, 130_000.0])
    incomes = np.array([tiers[i % 3] + rng.uniform(-5000.0, 5000.0) for i in range(num_customers)])
    home_choices = np.array(["RENT", "MORTGAGE", "OWN", "OTHER"])
    homes = np.array([home_choices[i % 4] for i in range(num_customers)])
    cust_ids = [f"CUST-{i:04d}" for i in range(num_customers)]

    profiles = pd.DataFrame(
        {
            "customer_id": cust_ids,
            "event_timestamp": [base_time] * num_customers,
            "age_years": rng.integers(23, 68, size=num_customers),
            "income_annual": incomes,
            "employment_years": rng.uniform(1.0, 25.0, size=num_customers),
            "home_ownership": homes,
            "tenure_months": rng.integers(6, 120, size=num_customers),
            "num_active_cards": rng.integers(1, 4, size=num_customers),
        }
    )

    aggs = pd.DataFrame(
        {
            "cc_num": [f"40000000{i:08d}" for i in range(num_customers)],
            "customer_id": cust_ids,
            "event_timestamp": [base_time] * num_customers,
            "tx_amount_mavg_7d": rng.uniform(40.0, 350.0, size=num_customers),
            "tx_amount_mstd_7d": rng.uniform(5.0, 90.0, size=num_customers),
            "tx_count_24h": rng.integers(0, 8, size=num_customers),
            "tx_count_7d": rng.integers(1, 35, size=num_customers),
            "loc_delta_mavg_7d": rng.uniform(0.1, 15.0, size=num_customers),
        }
    )

    app_cust_indices = np.arange(num_apps) % num_customers
    app_timestamps = [base_time + timedelta(hours=6 * (i + 1)) for i in range(num_apps)]
    dti = rng.uniform(0.05, 0.75, size=num_apps)
    util = rng.uniform(0.05, 0.90, size=num_apps)
    delinq = rng.integers(0, 4, size=num_apps)
    pub_rec = (rng.random(num_apps) < 0.25).astype(np.int64)
    loan_amount = rng.uniform(5_000.0, 60_000.0, size=num_apps)

    risk_score = 2.6 * dti + 1.8 * util + 0.65 * delinq + 0.9 * pub_rec - 2.35
    labels = (risk_score > 0.0).astype(np.int64)
    flip_mask = rng.random(num_apps) < 0.04
    labels = np.where(flip_mask, 1 - labels, labels).astype(np.int64)

    apps = pd.DataFrame(
        {
            "application_id": [f"APP-{i:05d}" for i in range(num_apps)],
            "customer_id": [cust_ids[idx] for idx in app_cust_indices],
            "event_timestamp": app_timestamps,
            "loan_amount": loan_amount,
            "loan_term_months": rng.choice([12, 24, 36, 48, 60], size=num_apps),
            "dti_ratio": dti,
            "existing_delinquencies": delinq,
            "utilization_ratio": util,
            "pub_rec_flag": pub_rec,
            "default_label": labels,
        }
    )

    store.write_feature_group(
        "customer_profiles",
        profiles,
        schema_hash=CUSTOMER_PROFILES_CONTRACT.schema_hash(),
    )
    store.write_feature_group(
        "card_window_aggs",
        aggs,
        schema_hash=CARD_WINDOW_AGGS_CONTRACT.schema_hash(),
    )
    store.write_feature_group(
        "credit_applications",
        apps,
        schema_hash=CREDIT_APPLICATIONS_CONTRACT.schema_hash(),
    )
    return apps


def test_load_credit_risk_config_and_risk_bands() -> None:
    cfg = load_credit_risk_config(_CONFIG_PATH)
    assert cfg.model_name == "credit_risk_batch"
    assert cfg.feature_groups == ("customer_profiles", "card_window_aggs", "credit_applications")
    assert assign_risk_band(0.10) == "low"
    assert assign_risk_band(0.45) == "medium"
    assert assign_risk_band(0.85) == "high"


def test_batch_credit_risk_scorer_end_to_end(tmp_path: Path) -> None:
    store = InMemoryFeatureStore()
    apps = _populate_separable_credit_store(store)
    registry = InMemoryModelRegistry()

    trainer = TrainingPipeline(
        feature_store=store,
        model_registry=registry,
        artifact_dir=tmp_path / "models",
        gate_config=CreditRiskGateConfig(
            min_roc_auc=0.70,
            min_default_recall=0.60,
            max_brier_score=0.25,
            min_cohort_recall=0.45,
            max_cohort_recall_gap=0.35,
        ),
    )
    train_result = trainer.train()
    assert train_result.promoted is True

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


def test_batch_scorer_rejects_missing_champion_or_schema_mismatch(tmp_path: Path) -> None:
    store = InMemoryFeatureStore()
    _populate_separable_credit_store(store)
    registry = InMemoryModelRegistry()

    cfg = load_credit_risk_config(_CONFIG_PATH, output_dir_override=tmp_path / "predictions")
    scorer = CreditRiskBatchScorer(feature_store=store, model_registry=registry, config=cfg)
    with pytest.raises(RuntimeError, match="No @champion registered"):
        scorer.score()

    trainer = TrainingPipeline(
        feature_store=store,
        model_registry=registry,
        artifact_dir=tmp_path / "models",
        gate_config=CreditRiskGateConfig(
            min_roc_auc=0.70,
            min_default_recall=0.60,
            max_brier_score=0.25,
            min_cohort_recall=0.45,
            max_cohort_recall_gap=0.35,
        ),
    )
    trainer.train()

    empty_store = InMemoryFeatureStore()
    bad_scorer = CreditRiskBatchScorer(
        feature_store=empty_store,
        model_registry=registry,
        config=cfg,
    )
    with pytest.raises(SchemaMismatchError):
        bad_scorer.score()

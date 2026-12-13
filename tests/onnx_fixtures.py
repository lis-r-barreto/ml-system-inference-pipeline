"""Pure-ONNX synthetic model & feature store fixtures (zero training-pipeline coupling)."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

import joblib
import numpy as np
import onnx
import pandas as pd
from financial_feature_store.core.contracts import (
    CARD_WINDOW_AGGS_CONTRACT,
    CREDIT_APPLICATIONS_CONTRACT,
    CUSTOMER_PROFILES_CONTRACT,
    FEATURE_GROUP_CONTRACTS,
    compute_combined_schema_hash,
)
from financial_feature_store.ports.feature_store import FeatureStore
from onnx import TensorProto, helper, numpy_helper
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from financial_inference_pipeline.domains.registry import resolve_inference_domain_spec
from financial_inference_pipeline.inference.registry import InMemoryModelReader, ModelArtifact

_EXCLUDED_COLS = {"application_id", "customer_id", "cc_num", "tx_id", "event_timestamp"}


def build_synthetic_binary_onnx(num_features: int, output_path: Path) -> Path:
    """Create a deterministic linear binary-classifier ONNX graph emitting (label, probs)."""
    weights = np.full((num_features, 1), 0.15, dtype=np.float32)
    bias = np.array([0.0], dtype=np.float32)
    one = np.array([1.0], dtype=np.float32)
    half = np.array([0.5], dtype=np.float32)

    x_input = helper.make_tensor_value_info("X", TensorProto.FLOAT, [None, num_features])
    label_out = helper.make_tensor_value_info("label", TensorProto.INT64, [None])
    probs_out = helper.make_tensor_value_info("probabilities", TensorProto.FLOAT, [None, 2])

    nodes = [
        helper.make_node("MatMul", ["X", "W"], ["linear"]),
        helper.make_node("Add", ["linear", "B"], ["logits"]),
        helper.make_node("Sigmoid", ["logits"], ["p1"]),
        helper.make_node("Sub", ["ONE", "p1"], ["p0"]),
        helper.make_node("Concat", ["p0", "p1"], ["probabilities"], axis=1),
        helper.make_node("Greater", ["p1", "HALF"], ["gt_half"]),
        helper.make_node("Cast", ["gt_half"], ["label_2d"], to=TensorProto.INT64),
        helper.make_node("Squeeze", ["label_2d", "AXES"], ["label"]),
    ]
    initializers = [
        numpy_helper.from_array(weights, name="W"),
        numpy_helper.from_array(bias, name="B"),
        numpy_helper.from_array(one, name="ONE"),
        numpy_helper.from_array(half, name="HALF"),
        numpy_helper.from_array(np.array([1], dtype=np.int64), name="AXES"),
    ]
    graph = helper.make_graph(
        nodes,
        "synthetic_binary_classifier",
        [x_input],
        [label_out, probs_out],
        initializer=initializers,
    )
    model = helper.make_model(
        graph,
        opset_imports=[helper.make_opsetid("", 15)],
        ir_version=8,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, str(output_path))
    return output_path


def populate_feature_store(
    store: FeatureStore,
    *,
    num_customers: int = 40,
    num_apps: int = 80,
    seed: int = 17,
) -> pd.DataFrame:
    """Populate a FeatureStore with deterministic unencoded rows across all 3 feature groups."""
    rng = np.random.default_rng(seed)
    base_time = datetime(2026, 1, 1, tzinfo=UTC)

    home_choices = np.array(["RENT", "MORTGAGE", "OWN", "OTHER"])
    cust_ids = [f"CUST-{i:04d}" for i in range(num_customers)]

    profiles = pd.DataFrame(
        {
            "customer_id": cust_ids,
            "event_timestamp": [base_time] * num_customers,
            "age_years": rng.integers(23, 68, size=num_customers),
            "income_annual": rng.uniform(30_000.0, 140_000.0, size=num_customers),
            "employment_years": rng.uniform(1.0, 25.0, size=num_customers),
            "home_ownership": [home_choices[i % 4] for i in range(num_customers)],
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
    apps = pd.DataFrame(
        {
            "application_id": [f"APP-{i:05d}" for i in range(num_apps)],
            "customer_id": [cust_ids[idx] for idx in app_cust_indices],
            "event_timestamp": [base_time + timedelta(hours=6 * (i + 1)) for i in range(num_apps)],
            "loan_amount": rng.uniform(5_000.0, 60_000.0, size=num_apps),
            "loan_term_months": rng.choice([12, 24, 36, 48, 60], size=num_apps),
            "dti_ratio": rng.uniform(0.05, 0.75, size=num_apps),
            "existing_delinquencies": rng.integers(0, 4, size=num_apps),
            "utilization_ratio": rng.uniform(0.05, 0.90, size=num_apps),
            "pub_rec_flag": (rng.random(num_apps) < 0.25).astype(np.int64),
            "default_label": rng.integers(0, 2, size=num_apps),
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


def _save_plain_dict_preprocessor(df: pd.DataFrame, target_path: Path) -> tuple[str, ...]:
    feature_cols = [
        col
        for col in df.columns
        if col not in _EXCLUDED_COLS and not pd.api.types.is_datetime64_any_dtype(df[col])
    ]
    numeric_cols = [col for col in feature_cols if pd.api.types.is_numeric_dtype(df[col])]
    categorical_cols = [col for col in feature_cols if not pd.api.types.is_numeric_dtype(df[col])]

    transformers: list[tuple[str, object, list[str]]] = []
    if numeric_cols:
        transformers.append(
            (
                "num",
                Pipeline(
                    [("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]
                ),
                numeric_cols,
            )
        )
    if categorical_cols:
        transformers.append(
            (
                "cat",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                    ]
                ),
                categorical_cols,
            )
        )

    ct = ColumnTransformer(
        transformers=transformers,
        remainder="drop",
        verbose_feature_names_out=False,
    )
    prepared = df.loc[:, feature_cols].copy()
    for col in categorical_cols:
        prepared[col] = prepared[col].astype(object).where(prepared[col].notna(), np.nan)
    ct.fit(prepared)

    feature_names = tuple(ct.get_feature_names_out())
    target_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "format_version": 2,
            "transformer": ct,
            "input_columns": tuple(feature_cols),
            "feature_names": feature_names,
            "target_column": "",
            "fitted_at": datetime.now(UTC).isoformat(),
        },
        target_path,
    )
    return feature_names


def register_synthetic_model(
    store: FeatureStore,
    registry: InMemoryModelReader,
    artifact_dir: Path,
    *,
    store_type: str = "batch",
    domain: str = "credit",
    promote: bool = True,
) -> ModelArtifact:
    """Register a plain-dict preprocessor + synthetic ONNX bundle without training-pipeline."""
    spec = resolve_inference_domain_spec(store_type, domain)
    entity_df = store.read_feature_group(spec.entity_group)
    spine = entity_df.loc[:, [*spec.entity_keys, "event_timestamp"]].drop_duplicates()
    joined = store.get_historical_features(spine, spec.feature_groups, exclude_labels=True)

    model_dir = artifact_dir / spec.model_name
    preproc_path = model_dir / "preprocessor.joblib"
    onnx_path = model_dir / "model.onnx"

    feature_names = _save_plain_dict_preprocessor(joined, preproc_path)
    build_synthetic_binary_onnx(len(feature_names), onnx_path)

    schema_hash = compute_combined_schema_hash(
        [FEATURE_GROUP_CONTRACTS[group] for group in spec.feature_groups]
    )
    artifact = ModelArtifact(
        model_name=spec.model_name,
        version=1,
        status="champion" if promote else "challenger",
        run_id=f"synthetic-{spec.model_name}-run",
        feature_view_name=spec.feature_view_name,
        feature_view_version="v1",
        feature_schema_hash=schema_hash,
        onnx_model_path=str(onnx_path),
        preprocessor_path=str(preproc_path),
    )
    registry.add_model(artifact, alias="champion" if promote else "challenger")
    return artifact

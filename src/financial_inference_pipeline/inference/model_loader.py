"""MLflow-integrated ONNX ModelLoader supporting latest-version and alias resolution."""

from __future__ import annotations

import re
import threading
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

import numpy as np
import onnxruntime as ort
import pandas as pd
from financial_training_pipeline.adapters.mlflow_registry import MlflowModelRegistry
from financial_training_pipeline.core.preprocessor import TabularPreprocessor
from financial_training_pipeline.domains.registry import (
    TrainingDomainSpec,
    list_training_domain_specs,
)
from financial_training_pipeline.ports.model_registry import ModelRegistry, RegisteredModel

from financial_inference_pipeline.inference.batch.credit_risk_scorer import (
    extract_positive_probabilities,
)

ResolutionMode = Literal["latest", "champion", "champion_or_latest"]
_SAFE_MODEL_NAME_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9_.-]{0,127}$")


def validate_model_name(model_name: str) -> str:
    """Validate model_name against a strict allowlist pattern before querying MLflow."""
    if not _SAFE_MODEL_NAME_RE.fullmatch(model_name):
        raise ValueError(f"Invalid model_name {model_name!r}.")
    return model_name


@dataclass(frozen=True)
class LoadedModelBundle:
    """In-memory ONNX Runtime session, fitted TabularPreprocessor, and MLflow lineage metadata."""

    model_name: str
    version: int
    status: str
    run_id: str
    feature_view_name: str
    feature_view_version: str
    feature_schema_hash: str
    registry_backend: str
    loaded_at: str
    preprocessor: TabularPreprocessor
    session: ort.InferenceSession
    input_name: str
    metrics: dict[str, float]

    def metadata_dict(self) -> dict[str, object]:
        """Return JSON-serializable model lineage and serving metadata."""
        return {
            "model_name": self.model_name,
            "model_version": self.version,
            "status": self.status,
            "run_id": self.run_id,
            "feature_view_name": self.feature_view_name,
            "feature_view_version": self.feature_view_version,
            "feature_schema_hash": self.feature_schema_hash,
            "registry_backend": self.registry_backend,
            "loaded_at": self.loaded_at,
            "input_columns": list(self.preprocessor.input_columns),
            "metrics": dict(self.metrics),
        }


def _resolve_latest_from_mlflow(
    registry: MlflowModelRegistry,
    model_name: str,
) -> RegisteredModel | None:
    """Query MLflow Model Registry for the highest-version RegisteredModel."""
    safe_name = validate_model_name(model_name)
    versions = registry._client.search_model_versions(f"name='{safe_name}'")
    if not versions:
        return None
    latest_mv = max(versions, key=lambda mv: int(mv.version))
    aliases = getattr(latest_mv, "aliases", None) or []
    status = str(aliases[0]) if aliases else "latest"
    return registry._hydrate_model_version(latest_mv, status=status)


def _resolve_latest_from_protocol(
    registry: ModelRegistry,
    model_name: str,
) -> RegisteredModel | None:
    """Pick the highest-version model across known aliases for generic ModelRegistry ports."""
    candidates: list[RegisteredModel] = []
    for getter in (registry.get_champion, registry.get_challenger, registry.get_previous):
        candidate = getter(model_name)
        if candidate is not None:
            candidates.append(candidate)
    if not candidates:
        return None
    return max(candidates, key=lambda item: item.version)


def resolve_registered_model(
    registry: ModelRegistry,
    model_name: str,
    *,
    resolution_mode: ResolutionMode = "latest",
) -> RegisteredModel | None:
    """Resolve a RegisteredModel by `latest`, `champion`, or `champion_or_latest`."""
    if resolution_mode == "champion":
        return registry.get_champion(model_name)

    if resolution_mode == "champion_or_latest":
        champion = registry.get_champion(model_name)
        if champion is not None:
            return champion

    if isinstance(registry, MlflowModelRegistry):
        return _resolve_latest_from_mlflow(registry, model_name)
    return _resolve_latest_from_protocol(registry, model_name)


def list_known_domain_models() -> dict[str, TrainingDomainSpec]:
    """Return mapping of registered model_name -> TrainingDomainSpec across all 4 domains."""
    return {spec.model_name: spec for spec in list_training_domain_specs()}


class ModelLoader:
    """Thread-safe cache that loads and hot-reloads ONNX models from MLflow Model Registry."""

    def __init__(
        self,
        model_registry: ModelRegistry,
        *,
        resolution_mode: ResolutionMode = "latest",
    ) -> None:
        self._registry = model_registry
        self._resolution_mode = resolution_mode
        self._cache: dict[str, LoadedModelBundle] = {}
        self._lock = threading.RLock()

    @property
    def resolution_mode(self) -> ResolutionMode:
        return self._resolution_mode

    @property
    def registry_backend(self) -> str:
        return str(getattr(self._registry, "backend_name", "unknown"))

    def get_model(
        self,
        model_name: str,
        *,
        force_reload: bool = False,
    ) -> LoadedModelBundle:
        """Return a cached ONNX LoadedModelBundle, loading from MLflow if needed."""
        validate_model_name(model_name)
        with self._lock:
            if not force_reload and model_name in self._cache:
                return self._cache[model_name]

            registered = resolve_registered_model(
                self._registry,
                model_name,
                resolution_mode=self._resolution_mode,
            )
            if registered is None:
                raise LookupError(
                    f"Model {model_name!r} not found in registry "
                    f"(resolution_mode={self._resolution_mode!r})."
                )

            onnx_path = Path(registered.onnx_model_path)
            if not onnx_path.is_file():
                raise FileNotFoundError(f"ONNX artifact not found for {model_name!r}: {onnx_path}")
            preprocessor_path = Path(registered.preprocessor_path)
            if not preprocessor_path.is_file():
                raise FileNotFoundError(
                    f"Preprocessor artifact not found for {model_name!r}: {preprocessor_path}"
                )

            preprocessor = TabularPreprocessor.load(preprocessor_path)
            session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
            input_name = session.get_inputs()[0].name
            bundle = LoadedModelBundle(
                model_name=registered.model_name,
                version=int(registered.version),
                status=registered.status,
                run_id=registered.run_id,
                feature_view_name=registered.feature_view_name,
                feature_view_version=registered.feature_view_version,
                feature_schema_hash=registered.feature_schema_hash,
                registry_backend=self.registry_backend,
                loaded_at=datetime.now(UTC).isoformat(),
                preprocessor=preprocessor,
                session=session,
                input_name=input_name,
                metrics={k: float(v) for k, v in registered.metrics.items()},
            )
            self._cache[model_name] = bundle
            return bundle

    def reload(self, model_name: str | None = None) -> dict[str, LoadedModelBundle]:
        """Reload one model or all known domain models from the registry."""
        with self._lock:
            targets = [model_name] if model_name is not None else list(list_known_domain_models())
            reloaded: dict[str, LoadedModelBundle] = {}
            for name in targets:
                try:
                    reloaded[name] = self.get_model(name, force_reload=True)
                except LookupError:
                    if model_name is not None:
                        raise
            return reloaded

    def list_loaded(self) -> dict[str, LoadedModelBundle]:
        """Return a snapshot of currently cached model bundles."""
        with self._lock:
            return dict(self._cache)

    def predict_probabilities(
        self,
        bundle: LoadedModelBundle,
        features_df: pd.DataFrame,
    ) -> np.ndarray:
        """Transform unencoded features and run ONNX Runtime inference."""
        matrix = bundle.preprocessor.transform_features(features_df)
        raw_outputs = bundle.session.run(
            None,
            {bundle.input_name: matrix.astype(np.float32, copy=False)},
        )
        return extract_positive_probabilities(raw_outputs, expected_rows=len(features_df))

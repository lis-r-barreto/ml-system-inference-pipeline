"""Thread-safe ONNX ModelLoader consuming read-only MLflow Model Registry."""

from __future__ import annotations

import threading
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pandas as pd

from financial_inference_pipeline.domains.registry import (
    InferenceDomainSpec,
    list_inference_domain_specs,
)
from financial_inference_pipeline.inference.batch.credit_risk_scorer import (
    extract_positive_probabilities,
)
from financial_inference_pipeline.inference.preprocessor import InferencePreprocessor
from financial_inference_pipeline.inference.registry import (
    ModelRegistryReader,
    ResolutionMode,
    resolve_model_artifact,
    validate_model_name,
)


@dataclass(frozen=True)
class LoadedModelBundle:
    """In-memory ONNX Runtime session, InferencePreprocessor, and MLflow lineage metadata."""

    model_name: str
    version: int
    status: str
    run_id: str
    feature_view_name: str
    feature_view_version: str
    feature_schema_hash: str
    registry_backend: str
    loaded_at: str
    preprocessor: InferencePreprocessor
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


def list_known_domain_models() -> dict[str, InferenceDomainSpec]:
    """Return mapping of registered model_name -> InferenceDomainSpec across all 4 domains."""
    return {spec.model_name: spec for spec in list_inference_domain_specs()}


class ModelLoader:
    """Thread-safe cache that loads and hot-reloads ONNX models from MLflow Model Registry."""

    def __init__(
        self,
        model_registry: ModelRegistryReader,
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

            artifact = resolve_model_artifact(
                self._registry,
                model_name,
                resolution_mode=self._resolution_mode,
            )
            if artifact is None:
                raise LookupError(
                    f"Model {model_name!r} not found in registry "
                    f"(resolution_mode={self._resolution_mode!r})."
                )

            onnx_path = Path(artifact.onnx_model_path)
            if not onnx_path.is_file():
                raise FileNotFoundError(f"ONNX artifact not found for {model_name!r}: {onnx_path}")
            preprocessor_path = Path(artifact.preprocessor_path)
            if not preprocessor_path.is_file():
                raise FileNotFoundError(
                    f"Preprocessor artifact not found for {model_name!r}: {preprocessor_path}"
                )

            preprocessor = InferencePreprocessor.load(preprocessor_path)
            session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
            input_name = session.get_inputs()[0].name
            bundle = LoadedModelBundle(
                model_name=artifact.model_name,
                version=int(artifact.version),
                status=artifact.status,
                run_id=artifact.run_id,
                feature_view_name=artifact.feature_view_name,
                feature_view_version=artifact.feature_view_version,
                feature_schema_hash=artifact.feature_schema_hash,
                registry_backend=self.registry_backend,
                loaded_at=datetime.now(UTC).isoformat(),
                preprocessor=preprocessor,
                session=session,
                input_name=input_name,
                metrics={k: float(v) for k, v in artifact.metrics.items()},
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

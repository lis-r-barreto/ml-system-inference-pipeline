"""Read-only MLflow Model Registry consumer decoupled from training-pipeline."""

from __future__ import annotations

import re
import tempfile
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Literal, Protocol, runtime_checkable

from mlflow.entities.model_registry import ModelVersion
from mlflow.exceptions import MlflowException
from mlflow.tracking import MlflowClient

ResolutionMode = Literal["latest", "champion", "champion_or_latest"]
_SAFE_MODEL_NAME_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9_.-]{0,127}$")
_ARTIFACT_BUNDLE_DIR = "bundle"
_MISSING_ALIAS_ERRORS = frozenset({"RESOURCE_DOES_NOT_EXIST", "INVALID_PARAMETER_VALUE"})
_INFERENCE_ARTIFACTS = (
    ("onnx", "onnx_artifact_relpath", "model.onnx"),
    ("preprocessor", "preprocessor_artifact_relpath", "preprocessor.joblib"),
)


def validate_model_name(model_name: str) -> str:
    """Validate model_name against a strict allowlist pattern before querying MLflow."""
    if not _SAFE_MODEL_NAME_RE.fullmatch(model_name):
        raise ValueError(f"Invalid model_name {model_name!r}.")
    return model_name


@dataclass(frozen=True)
class ModelArtifact:
    """Read-only model artifact metadata and local paths for ONNX inference."""

    model_name: str
    version: int
    status: str
    run_id: str
    feature_view_name: str
    feature_view_version: str
    feature_schema_hash: str
    onnx_model_path: str
    preprocessor_path: str
    metrics: Mapping[str, float] = field(default_factory=lambda: MappingProxyType({}))


@runtime_checkable
class ModelRegistryReader(Protocol):
    """Minimal read-only Model Registry port required by the Inference Pipeline."""

    backend_name: str

    def get_by_alias(self, model_name: str, alias: str) -> ModelArtifact | None: ...

    def get_latest(self, model_name: str) -> ModelArtifact | None: ...


class MlflowModelReader:
    """Read-only MLflow Model Registry adapter downloading only ONNX + preprocessor."""

    backend_name: str = "mlflow"

    def __init__(
        self,
        tracking_uri: str,
        *,
        registry_uri: str | None = None,
        artifact_cache_dir: str | Path | None = None,
    ) -> None:
        self.tracking_uri = tracking_uri
        self.registry_uri = registry_uri
        cache_dir = (
            Path(artifact_cache_dir).resolve()
            if artifact_cache_dir is not None
            else Path(tempfile.mkdtemp(prefix="inference_mlflow_cache_")).resolve()
        )
        cache_dir.mkdir(parents=True, exist_ok=True)
        self._cache_dir = cache_dir
        self._client = MlflowClient(tracking_uri=tracking_uri, registry_uri=registry_uri)

    def get_by_alias(self, model_name: str, alias: str) -> ModelArtifact | None:
        safe_name = validate_model_name(model_name)
        try:
            mv = self._client.get_model_version_by_alias(safe_name, alias)
        except MlflowException as exc:
            if exc.error_code in _MISSING_ALIAS_ERRORS:
                return None
            raise
        return self._hydrate(mv, status=alias)

    def get_latest(self, model_name: str) -> ModelArtifact | None:
        safe_name = validate_model_name(model_name)
        versions = self._client.search_model_versions(f"name='{safe_name}'")
        if not versions:
            return None
        latest_mv = max(versions, key=lambda mv: int(mv.version))
        aliases = getattr(latest_mv, "aliases", None) or []
        status = str(aliases[0]) if aliases else "latest"
        return self._hydrate(latest_mv, status=status)

    def _hydrate(self, mv: ModelVersion, *, status: str) -> ModelArtifact:
        tags = dict(mv.tags or {})
        run_id = mv.run_id or ""
        metrics: dict[str, float] = {}
        if run_id:
            try:
                run = self._client.get_run(run_id)
                metrics = {k: float(v) for k, v in run.data.metrics.items()}
                for k, v in run.data.tags.items():
                    tags.setdefault(k, v)
            except MlflowException:
                pass

        version_cache = self._cache_dir / mv.name / f"v{mv.version}"
        version_cache.mkdir(parents=True, exist_ok=True)
        downloaded: dict[str, Path] = {}
        for kind, tag_key, default_name in _INFERENCE_ARTIFACTS:
            relpath = tags.get(tag_key, f"{_ARTIFACT_BUNDLE_DIR}/{default_name}")
            local_path = self._client.download_artifacts(
                run_id, relpath, dst_path=str(version_cache)
            )
            downloaded[kind] = Path(local_path)

        return ModelArtifact(
            model_name=mv.name,
            version=int(mv.version),
            status=status,
            run_id=run_id,
            feature_view_name=tags.get("feature_view_name", ""),
            feature_view_version=tags.get("feature_view_version", ""),
            feature_schema_hash=tags.get("feature_schema_hash", ""),
            onnx_model_path=str(downloaded["onnx"]),
            preprocessor_path=str(downloaded["preprocessor"]),
            metrics=MappingProxyType(metrics),
        )


class InMemoryModelReader:
    """In-memory read-only ModelRegistryReader for hermetic unit tests."""

    backend_name: str = "in_memory"

    def __init__(self) -> None:
        self._versions: dict[str, list[ModelArtifact]] = {}
        self._aliases: dict[tuple[str, str], ModelArtifact] = {}

    def add_model(self, artifact: ModelArtifact, *, alias: str | None = None) -> None:
        self._versions.setdefault(artifact.model_name, []).append(artifact)
        if alias:
            self._aliases[(artifact.model_name, alias)] = artifact

    def get_by_alias(self, model_name: str, alias: str) -> ModelArtifact | None:
        return self._aliases.get((model_name, alias))

    def get_latest(self, model_name: str) -> ModelArtifact | None:
        items = self._versions.get(model_name)
        if not items:
            return None
        return max(items, key=lambda item: item.version)


def resolve_model_artifact(
    registry: ModelRegistryReader,
    model_name: str,
    *,
    resolution_mode: ResolutionMode = "latest",
) -> ModelArtifact | None:
    """Resolve a ModelArtifact according to `latest`, `champion`, or `champion_or_latest`."""
    validate_model_name(model_name)
    if resolution_mode == "champion":
        return registry.get_by_alias(model_name, "champion")
    if resolution_mode == "champion_or_latest":
        champion = registry.get_by_alias(model_name, "champion")
        if champion is not None:
            return champion
    return registry.get_latest(model_name)

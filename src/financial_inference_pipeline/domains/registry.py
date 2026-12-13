"""Registry mapping (store_type, domain) to InferenceDomainSpec across all 4 FTI domains."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Literal

from financial_feature_store.core.contracts import FeatureGroupName
from financial_feature_store.domains import FeatureDomain, FeatureStoreType
from financial_training_pipeline.domains.registry import (
    TrainingDomainSpec,
    list_training_domain_specs,
    resolve_training_domain_spec,
)

ServingMode = Literal["batch", "online"]


@dataclass(frozen=True)
class InferenceDomainSpec:
    """Inference configuration paired with a financial-training-pipeline TrainingDomainSpec."""

    training_spec: TrainingDomainSpec
    serving_mode: ServingMode
    output_dir: Path
    decision_threshold: float = 0.5
    low_risk_max: float = 0.30
    medium_risk_max: float = 0.60

    @property
    def store_type(self) -> FeatureStoreType:
        return self.training_spec.store_type

    @property
    def domain(self) -> FeatureDomain:
        return self.training_spec.domain

    @property
    def model_name(self) -> str:
        return self.training_spec.model_name

    @property
    def feature_view_name(self) -> str:
        return self.training_spec.feature_view_name

    @property
    def feature_groups(self) -> tuple[FeatureGroupName, ...]:
        return self.training_spec.feature_groups

    @property
    def entity_group(self) -> FeatureGroupName:
        return self.training_spec.entity_group

    @property
    def entity_keys(self) -> tuple[str, ...]:
        return self.training_spec.entity_keys


def _build_inference_registry() -> Mapping[
    tuple[FeatureStoreType, FeatureDomain], InferenceDomainSpec
]:
    specs: dict[tuple[FeatureStoreType, FeatureDomain], InferenceDomainSpec] = {}
    for training_spec in list_training_domain_specs():
        serving_mode: ServingMode = "online" if training_spec.store_type == "real_time" else "batch"
        specs[(training_spec.store_type, training_spec.domain)] = InferenceDomainSpec(
            training_spec=training_spec,
            serving_mode=serving_mode,
            output_dir=Path("artifacts/predictions") / training_spec.model_name,
        )
    return MappingProxyType(specs)


INFERENCE_DOMAIN_REGISTRY: Mapping[tuple[FeatureStoreType, FeatureDomain], InferenceDomainSpec] = (
    _build_inference_registry()
)

_BY_MODEL_NAME: Mapping[str, InferenceDomainSpec] = MappingProxyType(
    {spec.model_name: spec for spec in INFERENCE_DOMAIN_REGISTRY.values()}
)


def list_inference_domain_specs() -> tuple[InferenceDomainSpec, ...]:
    """Return all registered (store_type, domain) inference pipeline specifications."""
    return tuple(INFERENCE_DOMAIN_REGISTRY.values())


def resolve_inference_domain_spec(store_type: str, domain: str) -> InferenceDomainSpec:
    """Resolve and validate a (store_type, domain) pair against INFERENCE_DOMAIN_REGISTRY."""
    training_spec = resolve_training_domain_spec(store_type, domain)
    return INFERENCE_DOMAIN_REGISTRY[(training_spec.store_type, training_spec.domain)]


def resolve_inference_domain_by_model(model_name: str) -> InferenceDomainSpec:
    """Resolve an InferenceDomainSpec by registered model name."""
    if model_name not in _BY_MODEL_NAME:
        known = sorted(_BY_MODEL_NAME)
        raise KeyError(f"Unknown model {model_name!r}; expected one of {known}.")
    return _BY_MODEL_NAME[model_name]

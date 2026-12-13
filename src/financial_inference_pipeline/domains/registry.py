"""Registry mapping (store_type, domain) to InferenceDomainSpec without training coupling."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Literal

from financial_feature_store.core.contracts import FeatureGroupName
from financial_feature_store.domains import (
    DomainSpec,
    FeatureDomain,
    FeatureStoreType,
    list_domain_specs,
    resolve_domain_spec,
)

ServingMode = Literal["batch", "online"]


@dataclass(frozen=True)
class InferenceDomainSpec:
    """Inference configuration paired directly with a financial-feature-store DomainSpec."""

    feature_spec: DomainSpec
    model_name: str
    feature_view_name: str
    entity_group: FeatureGroupName
    entity_keys: tuple[str, ...]
    serving_mode: ServingMode
    output_dir: Path
    decision_threshold: float = 0.5
    low_risk_max: float = 0.30
    medium_risk_max: float = 0.60

    @property
    def store_type(self) -> FeatureStoreType:
        return self.feature_spec.store_type

    @property
    def domain(self) -> FeatureDomain:
        return self.feature_spec.domain

    @property
    def feature_groups(self) -> tuple[FeatureGroupName, ...]:
        return self.feature_spec.feature_groups


_INFERENCE_OVERRIDES: Mapping[
    tuple[FeatureStoreType, FeatureDomain],
    tuple[str, str, FeatureGroupName, tuple[str, ...], ServingMode],
] = {
    ("batch", "credit"): (
        "credit_risk_batch",
        "credit_applications",
        "credit_applications",
        ("application_id", "customer_id"),
        "batch",
    ),
    ("batch", "fraud"): (
        "fraud_batch",
        "card_window_aggs",
        "card_window_aggs",
        ("cc_num", "customer_id"),
        "batch",
    ),
    ("batch", "churn"): (
        "churn_batch",
        "customer_profiles",
        "customer_profiles",
        ("customer_id",),
        "batch",
    ),
    ("real_time", "fraud"): (
        "fraud_online",
        "card_window_aggs",
        "card_window_aggs",
        ("cc_num", "customer_id"),
        "online",
    ),
}


def _build_inference_registry() -> Mapping[
    tuple[FeatureStoreType, FeatureDomain], InferenceDomainSpec
]:
    specs: dict[tuple[FeatureStoreType, FeatureDomain], InferenceDomainSpec] = {}
    for feature_spec in list_domain_specs():
        key = (feature_spec.store_type, feature_spec.domain)
        model_name, fv_name, entity_group, entity_keys, serving_mode = _INFERENCE_OVERRIDES[key]
        specs[key] = InferenceDomainSpec(
            feature_spec=feature_spec,
            model_name=model_name,
            feature_view_name=fv_name,
            entity_group=entity_group,
            entity_keys=entity_keys,
            serving_mode=serving_mode,
            output_dir=Path("artifacts/predictions") / model_name,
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
    feature_spec = resolve_domain_spec(store_type, domain)
    return INFERENCE_DOMAIN_REGISTRY[(feature_spec.store_type, feature_spec.domain)]


def resolve_inference_domain_by_model(model_name: str) -> InferenceDomainSpec:
    """Resolve an InferenceDomainSpec by registered model name."""
    if model_name not in _BY_MODEL_NAME:
        known = sorted(_BY_MODEL_NAME)
        raise KeyError(f"Unknown model {model_name!r}; expected one of {known}.")
    return _BY_MODEL_NAME[model_name]

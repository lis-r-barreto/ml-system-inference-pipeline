"""Domain registry mapping (store_type, domain) to InferenceDomainSpec."""

from financial_inference_pipeline.domains.registry import (
    INFERENCE_DOMAIN_REGISTRY,
    InferenceDomainSpec,
    ServingMode,
    list_inference_domain_specs,
    resolve_inference_domain_by_model,
    resolve_inference_domain_spec,
)

__all__ = [
    "INFERENCE_DOMAIN_REGISTRY",
    "InferenceDomainSpec",
    "ServingMode",
    "list_inference_domain_specs",
    "resolve_inference_domain_by_model",
    "resolve_inference_domain_spec",
]

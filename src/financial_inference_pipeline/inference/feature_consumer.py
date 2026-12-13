"""Read-only Feast Feature Store consumer supporting both Online and Offline retrieval."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from typing import Any, Literal

import pandas as pd
from financial_feature_store.core.contracts import (
    EVENT_TIMESTAMP_COL,
    FEATURE_GROUP_CONTRACTS,
)
from financial_feature_store.ports.feature_store import FeatureStore

from financial_inference_pipeline.domains.registry import (
    InferenceDomainSpec,
    list_inference_domain_specs,
)

FeatureRetrievalSource = Literal["feast_online", "feast_offline"]


class FeatureConsumer:
    """Consumes unencoded features from `ml-system-feature-pipeline` for inference.

    - `real_time` domains (e.g. `fraud_online`) read low-latency features via
      `FeatureStore.get_online_features()` from Feast's SQLite Online Store.
    - `batch` domains read point-in-time snapshots via `FeatureStore.get_historical_features()`.
    """

    def __init__(self, feature_store: FeatureStore) -> None:
        self._store = feature_store
        self._domains: dict[str, InferenceDomainSpec] = {
            spec.model_name: spec for spec in list_inference_domain_specs()
        }

    @property
    def feature_store(self) -> FeatureStore:
        return self._store

    def get_domain_spec(self, model_name: str) -> InferenceDomainSpec:
        """Return the InferenceDomainSpec for a known domain model."""
        if model_name not in self._domains:
            known = sorted(self._domains)
            raise KeyError(f"Unknown model {model_name!r}; expected one of {known}.")
        return self._domains[model_name]

    def _enrich_missing_entity_keys(
        self,
        spec: InferenceDomainSpec,
        records: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """Backfill secondary entity keys (e.g., customer_id from application_id or cc_num)."""
        required_keys = spec.entity_keys
        needs_lookup = any(
            any(key not in rec or rec[key] is None for key in required_keys) for rec in records
        )
        if not needs_lookup:
            return records

        entity_frame = self._store.read_feature_group(spec.entity_group)
        if entity_frame.empty:
            return records

        latest_by_primary = entity_frame.sort_values(EVENT_TIMESTAMP_COL).drop_duplicates(
            subset=[required_keys[0]],
            keep="last",
        )
        enriched: list[dict[str, Any]] = []
        for rec in records:
            updated = dict(rec)
            primary_key = required_keys[0]
            if primary_key in updated and updated[primary_key] is not None:
                matched = latest_by_primary[
                    latest_by_primary[primary_key].astype(str) == str(updated[primary_key])
                ]
                if not matched.empty:
                    row = matched.iloc[-1]
                    for key in required_keys:
                        if key not in updated or updated[key] is None:
                            updated[key] = str(row[key])
            enriched.append(updated)
        return enriched

    def fetch_features_for_entities(
        self,
        model_name: str,
        entities: Sequence[Mapping[str, Any]],
        *,
        feature_overrides: Sequence[Mapping[str, Any]] | None = None,
    ) -> tuple[pd.DataFrame, FeatureRetrievalSource]:
        """Retrieve unencoded features via Feast Online Store (`real_time`) or Offline (`batch`)."""
        if not entities:
            raise ValueError("entities must contain at least one entity record.")

        spec = self.get_domain_spec(model_name)
        raw_records = self._enrich_missing_entity_keys(spec, [dict(e) for e in entities])

        for idx, rec in enumerate(raw_records):
            missing = [k for k in spec.entity_keys if k not in rec or rec[k] is None]
            if missing:
                raise ValueError(
                    f"Entity at index {idx} for model {model_name!r} is missing required "
                    f"entity keys: {missing}."
                )

        source: FeatureRetrievalSource
        if spec.store_type == "real_time":
            online_entity_rows = [{k: str(rec[k]) for k in spec.entity_keys} for rec in raw_records]
            joined = self._store.get_online_features(
                online_entity_rows,
                spec.feature_groups,
                exclude_labels=True,
            )
            source = "feast_online"
        else:
            now_utc = datetime.now(UTC)
            spine_rows: list[dict[str, Any]] = []
            for rec in raw_records:
                row: dict[str, Any] = {k: str(rec[k]) for k in spec.entity_keys}
                raw_ts = rec.get(EVENT_TIMESTAMP_COL)
                row[EVENT_TIMESTAMP_COL] = pd.to_datetime(raw_ts, utc=True) if raw_ts else now_utc
                spine_rows.append(row)
            spine_df = pd.DataFrame(spine_rows)
            spine_df[EVENT_TIMESTAMP_COL] = pd.to_datetime(
                spine_df[EVENT_TIMESTAMP_COL], utc=True
            ).dt.as_unit("ns")
            joined = self._store.get_historical_features(
                spine_df,
                spec.feature_groups,
                exclude_labels=True,
            )
            source = "feast_offline"

        if joined.empty:
            raise ValueError(
                f"Feature store returned no rows for model {model_name!r} and requested entities."
            )

        if feature_overrides is not None:
            if len(feature_overrides) != len(joined):
                raise ValueError(
                    f"feature_overrides length ({len(feature_overrides)}) must match "
                    f"entities length ({len(joined)})."
                )
            joined = joined.copy()
            for row_idx, overrides in enumerate(feature_overrides):
                for col_name, value in overrides.items():
                    if col_name in joined.columns:
                        joined.at[row_idx, col_name] = value

        return joined, source

    def sample_entities(self, model_name: str, *, limit: int = 5) -> list[dict[str, Any]]:
        """Return up to `limit` latest entity records from the Feature Store for testing/demo."""
        spec = self.get_domain_spec(model_name)
        frame = self._store.read_feature_group(spec.entity_group)
        if frame.empty:
            return []
        ordered = frame.sort_values(EVENT_TIMESTAMP_COL, ascending=False).head(max(1, limit))
        samples: list[dict[str, Any]] = []
        for _, row in ordered.iterrows():
            entry: dict[str, Any] = {k: str(row[k]) for k in spec.entity_keys}
            ts = row[EVENT_TIMESTAMP_COL]
            entry[EVENT_TIMESTAMP_COL] = ts.isoformat() if hasattr(ts, "isoformat") else str(ts)
            samples.append(entry)
        return samples

    def feature_store_status(self) -> dict[str, object]:
        """Return schema hash availability for all canonical feature groups."""
        groups: dict[str, str | None] = {}
        for group_name in FEATURE_GROUP_CONTRACTS:
            groups[group_name] = self._store.get_schema_hash(group_name)
        return {
            "ready": any(v is not None for v in groups.values()),
            "feature_groups": groups,
        }

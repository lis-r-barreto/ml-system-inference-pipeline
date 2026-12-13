"""Append-only JSONL Prediction Sink for online inference logging and drift monitoring."""

from __future__ import annotations

import json
import threading
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any


class OnlinePredictionSink:
    """Persists online prediction records per model to JSONL for feedback loops & drift checks."""

    def __init__(self, base_dir: str | Path) -> None:
        self._base_dir = Path(base_dir)
        self._lock = threading.Lock()

    @property
    def base_dir(self) -> Path:
        return self._base_dir

    def log_path(self, model_name: str) -> Path:
        """Return the JSONL log path for `model_name`."""
        return self._base_dir / model_name / "predictions.jsonl"

    def write_predictions(
        self,
        *,
        model_name: str,
        model_version: int,
        run_id: str,
        feature_source: str,
        scored_at: str,
        predictions: Sequence[Mapping[str, Any]],
    ) -> int:
        """Append prediction records to `<base_dir>/<model_name>/predictions.jsonl`."""
        if not predictions:
            return 0
        target = self.log_path(model_name)
        lines = [
            json.dumps(
                {
                    "model_name": model_name,
                    "model_version": model_version,
                    "run_id": run_id,
                    "feature_source": feature_source,
                    "scored_at": scored_at,
                    "entity": dict(item["entity"]),
                    "probability": float(item["probability"]),
                    "predicted_class": int(item["predicted_class"]),
                    "risk_band": str(item["risk_band"]),
                },
                sort_keys=True,
            )
            + "\n"
            for item in predictions
        ]
        with self._lock:
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open("a", encoding="utf-8") as handle:
                handle.writelines(lines)
                handle.flush()
        return len(lines)

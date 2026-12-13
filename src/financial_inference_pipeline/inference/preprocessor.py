"""Read-only inference preprocessor loader (decoupled from training package)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd


@dataclass(frozen=True)
class InferencePreprocessor:
    """Loaded sklearn ColumnTransformer + column metadata for deterministic ONNX serving."""

    transformer: Any
    input_columns: tuple[str, ...]
    feature_names: tuple[str, ...]
    target_column: str
    fitted_at: str

    @classmethod
    def load(cls, path: str | Path) -> InferencePreprocessor:
        """Load a plain-dict preprocessor bundle saved by the training pipeline."""
        loaded = joblib.load(Path(path))
        if isinstance(loaded, dict):
            return cls(
                transformer=loaded["transformer"],
                input_columns=tuple(loaded["input_columns"]),
                feature_names=tuple(loaded["feature_names"]),
                target_column=str(loaded.get("target_column", "")),
                fitted_at=str(loaded.get("fitted_at", "")),
            )
        # Fallback for attribute-based bundle objects if present
        return cls(
            transformer=loaded.transformer,
            input_columns=tuple(loaded.input_columns),
            feature_names=tuple(loaded.feature_names),
            target_column=str(getattr(loaded, "target_column", "")),
            fitted_at=str(getattr(loaded, "fitted_at", "")),
        )

    def transform_features(self, df: pd.DataFrame) -> np.ndarray:
        """Transform unencoded feature columns into a float32 matrix for ONNX Runtime."""
        missing = [col for col in self.input_columns if col not in df.columns]
        if missing:
            raise ValueError(f"missing required feature columns: {missing}")

        categorical_cols = [
            col for col in self.input_columns if not pd.api.types.is_numeric_dtype(df[col])
        ]
        prepared = self._prepare_inputs(df, list(self.input_columns), categorical_cols)
        transformed = self.transformer.transform(prepared)
        return np.asarray(transformed, dtype=np.float32)

    @staticmethod
    def _prepare_inputs(
        df: pd.DataFrame,
        feature_cols: Sequence[str],
        categorical_cols: Sequence[str],
    ) -> pd.DataFrame:
        prepared = df.loc[:, list(feature_cols)].copy()
        for col in categorical_cols:
            prepared[col] = prepared[col].astype(object).where(prepared[col].notna(), np.nan)
        return prepared

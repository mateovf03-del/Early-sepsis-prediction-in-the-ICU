"""Causal LOCF, observation-pattern features, and train-only scaling."""

from __future__ import annotations

from dataclasses import dataclass
import warnings

import numpy as np
import pandas as pd

from src.data_loader import PatientRecord


@dataclass
class Preprocessor:
    value_columns: list[str]
    value_medians: np.ndarray
    value_means: np.ndarray
    value_scales: np.ndarray
    delta_means: np.ndarray
    delta_scales: np.ndarray
    max_delta_hours: float

    @classmethod
    def fit(
        cls, training_records: list[PatientRecord], max_delta_hours: float = 72.0
    ) -> "Preprocessor":
        if not training_records:
            raise ValueError("Cannot fit preprocessing without training patients.")
        if max_delta_hours <= 0:
            raise ValueError("max_delta_hours must be positive.")
        expected_columns = set(training_records[0].frame.columns)
        inconsistent = [
            record.patient_id
            for record in training_records[1:]
            if set(record.frame.columns) != expected_columns
        ]
        if inconsistent:
            raise ValueError(
                "Training patient files have inconsistent feature columns; "
                f"examples: {inconsistent[:5]}"
            )
        columns = sorted(expected_columns)
        if not columns:
            raise ValueError("No numeric feature columns found in training records.")

        measured = [
            record.frame[columns]
            .apply(pd.to_numeric, errors="raise")
            .to_numpy(dtype=np.float32)
            for record in training_records
        ]
        medians = np.zeros(len(columns), dtype=np.float64)
        for column_index, column in enumerate(columns):
            observed = [
                values[np.isfinite(values[:, column_index]), column_index]
                for values in measured
            ]
            observed = [values for values in observed if values.size]
            if observed:
                medians[column_index] = float(np.median(np.concatenate(observed)))
            else:
                warnings.warn(
                    f"{column} is completely unmeasured in training; "
                    "using zero as its initial LOCF value.",
                    RuntimeWarning,
                    stacklevel=2,
                )

        value_sum = np.zeros(len(columns), dtype=np.float64)
        value_square_sum = np.zeros(len(columns), dtype=np.float64)
        delta_sum = np.zeros(len(columns), dtype=np.float64)
        delta_square_sum = np.zeros(len(columns), dtype=np.float64)
        total_hours = 0
        for values in measured:
            locf, _, delta = _causal_features(values, medians, max_delta_hours)
            value_sum += locf.sum(axis=0)
            value_square_sum += np.square(locf).sum(axis=0)
            delta_sum += delta.sum(axis=0)
            delta_square_sum += np.square(delta).sum(axis=0)
            total_hours += len(locf)
        means = value_sum / total_hours
        scales = np.sqrt(np.maximum(value_square_sum / total_hours - means**2, 0.0))
        delta_means = delta_sum / total_hours
        delta_scales = np.sqrt(
            np.maximum(delta_square_sum / total_hours - delta_means**2, 0.0)
        )
        scales = np.where(scales > 1e-8, scales, 1.0)
        delta_scales = np.where(delta_scales > 1e-8, delta_scales, 1.0)
        return cls(
            value_columns=columns,
            value_medians=medians,
            value_means=means,
            value_scales=scales,
            delta_means=delta_means,
            delta_scales=delta_scales,
            max_delta_hours=max_delta_hours,
        )

    @property
    def feature_names(self) -> list[str]:
        return [
            *self.value_columns,
            *(f"{name}__mask" for name in self.value_columns),
            *(f"{name}__delta_t" for name in self.value_columns),
        ]

    def transform(
        self, record: PatientRecord, include_patterns: bool = True
    ) -> np.ndarray:
        scaled_values, masks, delta = self._raw_features(record)
        if not include_patterns:
            return scaled_values.astype(np.float32)
        scaled_delta = (delta - self.delta_means) / self.delta_scales
        return np.concatenate(
            [scaled_values, masks, scaled_delta], axis=1
        ).astype(np.float32)

    def _raw_features(
        self, record: PatientRecord
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        missing = set(self.value_columns) - set(record.frame.columns)
        if missing:
            raise ValueError(
                f"{record.patient_id} is missing fitted feature columns: {sorted(missing)}"
            )
        values = (
            record.frame[self.value_columns]
            .apply(pd.to_numeric, errors="raise")
            .to_numpy(dtype=float)
        )
        locf, masks, delta = _causal_features(
            values, self.value_medians, self.max_delta_hours
        )
        scaled_values = (locf - self.value_means) / self.value_scales
        return scaled_values, masks, delta


def _causal_features(
    values: np.ndarray, initial_values: np.ndarray, max_delta_hours: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fill each hour using only current/past observations; delta resets on measure."""
    if values.ndim != 2:
        raise ValueError("Hourly feature values must be a two-dimensional array.")
    if np.isinf(values).any():
        raise ValueError("Feature values may be missing, but cannot be infinite.")
    masks = np.isfinite(values).astype(np.float32)
    locf = np.empty_like(values, dtype=np.float64)
    delta = np.empty_like(values, dtype=np.float64)
    last_value = initial_values.astype(np.float64, copy=True)
    since_last = np.full(values.shape[1], max_delta_hours, dtype=np.float64)
    for hour in range(values.shape[0]):
        observed = masks[hour].astype(bool)
        last_value[observed] = values[hour, observed]
        since_last[observed] = 0.0
        locf[hour] = last_value
        delta[hour] = since_last
        since_last = np.minimum(since_last + 1.0, max_delta_hours)
    return locf, masks, delta

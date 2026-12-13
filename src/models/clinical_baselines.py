"""Simple qSOFA/SIRS-like rule and hourly logistic-regression baseline."""

from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression


class ClinicalRule:
    """Approximate qSOFA/SIRS rule using only available Challenge variables."""

    def predict_proba(self, raw_frame) -> np.ndarray:
        n = len(raw_frame)

        def values(name: str) -> np.ndarray:
            if name not in raw_frame.columns:
                return np.full(n, np.nan)
            return raw_frame[name].to_numpy(dtype=float)

        hr = values("HR")
        temp = values("Temp")
        sbp = values("SBP")
        resp = values("Resp")
        wbc = values("WBC")
        score = (
            (resp >= 22).astype(int)
            + (sbp <= 100).astype(int)
            + (hr > 90).astype(int)
            + ((temp < 36) | (temp > 38)).astype(int)
            + ((wbc < 4) | (wbc > 12)).astype(int)
        )
        return np.where(score >= 2, 0.75, 0.05).astype(float)


class LogisticRegressionModel:
    def __init__(self, config: dict, seed: int):
        self.model = LogisticRegression(
            **config,
            class_weight="balanced",
            random_state=seed,
            solver="lbfgs",
        )

    def fit(self, sequences: dict[str, np.ndarray], records) -> "LogisticRegressionModel":
        x, y = _flatten_sequences(sequences, records)
        self.model.fit(x, y)
        return self

    def predict_proba(self, sequences: dict[str, np.ndarray], records) -> dict[str, np.ndarray]:
        return {
            record.patient_id: self.model.predict_proba(
                sequences[record.patient_id]
            )[:, 1]
            for record in records
        }


def _flatten_sequences(sequences, records):
    features, labels = [], []
    for record in records:
        features.append(sequences[record.patient_id])
        labels.append(record.labels)
    if not features:
        raise ValueError("No patient sequences available for model fitting.")
    return np.concatenate(features), np.concatenate(labels)

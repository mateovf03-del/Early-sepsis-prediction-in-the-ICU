"""LightGBM binary classifier for hourly LOCF/mask/delta_t features."""

from __future__ import annotations

import numpy as np
from sklearn.utils.class_weight import compute_sample_weight

from src.models.clinical_baselines import _flatten_sequences


class LightGBMModel:
    def __init__(self, config: dict, seed: int, positive_class_weight: bool = True):
        try:
            from lightgbm import LGBMClassifier
        except ImportError as error:
            raise ImportError(
                "LightGBM is required. Install project dependencies with "
                "`python3 -m pip install -r requirements.txt`."
            ) from error
        except OSError as error:
            raise RuntimeError(
                "LightGBM's native runtime could not load. On macOS, install "
                "OpenMP with `brew install libomp`, then retry."
            ) from error
        parameters = dict(config)
        parameters.update(
            random_state=seed,
            verbosity=-1,
            deterministic=True,
            force_col_wise=True,
        )
        self.model = LGBMClassifier(**parameters)
        self.positive_class_weight = positive_class_weight

    def fit(self, sequences: dict[str, np.ndarray], records) -> "LightGBMModel":
        x, y = _flatten_sequences(sequences, records)
        weights = (
            compute_sample_weight("balanced", y)
            if self.positive_class_weight
            else None
        )
        self.model.fit(x, y, sample_weight=weights)
        return self

    def predict_proba(self, sequences: dict[str, np.ndarray], records) -> dict[str, np.ndarray]:
        return {
            record.patient_id: self.model.predict_proba(
                sequences[record.patient_id]
            )[:, 1]
            for record in records
        }

"""Shared experiment loading, calibration, thresholding, and output helpers."""

from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from scipy.optimize import minimize_scalar
from scipy.special import expit, logit

from src.data_loader import (
    eligible_patients,
    load_patients,
    make_patient_splits,
    records_for_split,
    subsample_patients,
)
from src.metrics import normalized_challenge_utility


METRIC_NAMES = [
    "auroc",
    "auprc",
    "utility",
    "brier",
    "ece",
    "first_alarm_lead_hours_mean",
    "alarms_per_true_case",
    "number_needed_to_evaluate",
]


def load_config(path: str | Path = "configs/config.yaml") -> dict:
    with Path(path).open(encoding="utf-8") as file:
        config = yaml.safe_load(file)
    if not isinstance(config, dict):
        raise ValueError(f"Configuration must be a YAML mapping: {path}")
    seeds = config.get("training", {}).get("seeds", [])
    if len(set(seeds)) < 3:
        raise ValueError("Configure at least three training seeds for uncertainty reporting.")
    if float(config["preprocessing"]["max_delta_hours"]) <= 0:
        raise ValueError("preprocessing.max_delta_hours must be positive.")
    fraction = float(config["data"]["subsampling_fraction"])
    if not 0 < fraction <= 1:
        raise ValueError("data.subsampling_fraction must be in (0, 1].")
    return config


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cudnn.benchmark = False


def load_cohort(config: dict):
    data = config["data"]
    records = load_patients(data["hospital_a_dir"], data["hospital_b_dir"])
    records = eligible_patients(
        records, data.get("exclude_septic_at_admission", True)
    )
    records = subsample_patients(
        records,
        float(data["subsampling_fraction"]),
        int(data["split_seed"]),
    )
    return records


def save_fixed_splits(config: dict, records) -> dict[str, list[str]]:
    data = config["data"]
    splits = make_patient_splits(
        records,
        float(data["train_fraction"]),
        float(data["validation_fraction"]),
        int(data["split_seed"]),
    )
    path = Path(data["split_ids_path"])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(splits, indent=2) + "\n", encoding="utf-8")
    return splits


def load_fixed_splits(config: dict):
    records = load_cohort(config)
    path = Path(config["data"]["split_ids_path"])
    if not path.exists():
        raise FileNotFoundError(
            f"Fixed split IDs not found at {path}. Run "
            "`python3 scripts/01_eda_and_split.py` first."
        )
    splits = json.loads(path.read_text(encoding="utf-8"))
    return records, {
        name: records_for_split(records, ids) for name, ids in splits.items()
    }


def calibrate_probabilities(
    validation_records, validation_probabilities: dict[str, np.ndarray]
) -> tuple[float, dict[str, np.ndarray]]:
    y = np.concatenate([record.labels for record in validation_records]).astype(float)
    p = np.concatenate(
        [validation_probabilities[record.patient_id] for record in validation_records]
    )
    if not len(y):
        raise ValueError("Temperature scaling requires validation observations.")
    if np.allclose(p, p[0]):
        return 1.0, validation_probabilities
    logits = logit(np.clip(p, 1e-6, 1 - 1e-6))

    def objective(log_temperature: float) -> float:
        scaled = logits / np.exp(log_temperature)
        return float(np.mean(np.logaddexp(0.0, scaled) - y * scaled))

    result = minimize_scalar(
        objective,
        bounds=(np.log(0.05), np.log(20.0)),
        method="bounded",
    )
    temperature = float(np.exp(result.x))
    return temperature, {
        patient_id: expit(logit(np.clip(values, 1e-6, 1 - 1e-6)) / temperature)
        for patient_id, values in validation_probabilities.items()
    }


def apply_temperature(
    probabilities: dict[str, np.ndarray], temperature: float
) -> dict[str, np.ndarray]:
    return {
        patient_id: expit(logit(np.clip(values, 1e-6, 1 - 1e-6)) / temperature)
        for patient_id, values in probabilities.items()
    }


def select_alarm_policy(
    validation_records,
    validation_probabilities: dict[str, np.ndarray],
    thresholds: list[float],
    persistence_hours: list[int],
) -> dict[str, float | int]:
    labels = [record.labels for record in validation_records]
    best = None
    for persistence in persistence_hours:
        for threshold in thresholds:
            predictions = []
            for record in validation_records:
                p = validation_probabilities[record.patient_id]
                above = p >= threshold
                if persistence > 1:
                    above = (
                        np.convolve(
                            above.astype(np.int8),
                            np.ones(persistence, dtype=np.int8),
                            mode="full",
                        )[: len(above)]
                        >= persistence
                    )
                alarm = np.zeros(len(p), dtype=int)
                hits = np.flatnonzero(above)
                if hits.size:
                    alarm[hits[0]] = 1
                predictions.append(alarm)
            utility = normalized_challenge_utility(labels, predictions)
            candidate = (utility, -int(persistence), -float(threshold))
            if best is None or candidate > best[0]:
                best = (candidate, threshold, persistence)
    if best is None:
        raise ValueError("No validation alarm policies were evaluated.")
    return {
        "threshold": float(best[1]),
        "persistence_hours": int(best[2]),
        "validation_utility": float(best[0][0]),
    }


def write_table(frame: pd.DataFrame, csv_path: Path, md_path: Path) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(csv_path, index=False)
    headers = [str(column) for column in frame.columns]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for row in frame.itertuples(index=False, name=None):
        lines.append(
            "| "
            + " | ".join(
                "" if pd.isna(value) else str(value).replace("|", "\\|")
                for value in row
            )
            + " |"
        )
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def summarize_seed_metrics(rows: list[dict]) -> pd.DataFrame:
    frame = pd.DataFrame(rows)
    summary = []
    for model, group in frame.groupby("model", sort=False):
        row = {"model": model}
        for metric in METRIC_NAMES:
            values = pd.to_numeric(group[metric], errors="coerce").dropna()
            row[f"{metric}_mean"] = float(values.mean()) if len(values) else float("nan")
            row[f"{metric}_std"] = (
                float(values.std(ddof=1)) if len(values) > 1 else float("nan")
            )
        summary.append(row)
    return pd.DataFrame(summary)

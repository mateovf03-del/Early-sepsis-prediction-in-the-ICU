"""Calibration, discrimination, patient-level, and official Challenge metrics."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from src.data_loader import PatientRecord


def challenge_patient_utility(
    labels: Sequence[int],
    predictions: Sequence[int],
    dt_early: int = -12,
    dt_optimal: int = -6,
    dt_late: int = 3,
    max_u_tp: float = 1.0,
    min_u_fn: float = -2.0,
    u_fp: float = -0.05,
    u_tn: float = 0.0,
) -> float:
    """Port of PhysioNet/CinC 2019 evaluate_sepsis_score.py utility function."""
    y = np.asarray(labels, dtype=int)
    pred = np.asarray(predictions, dtype=int)
    if y.ndim != 1 or pred.shape != y.shape or not np.isin(y, [0, 1]).all():
        raise ValueError("Labels and predictions must be equal-length binary vectors.")
    if not np.isin(pred, [0, 1]).all():
        raise ValueError("Predictions must contain only 0 and 1.")
    if not dt_early < dt_optimal < dt_late:
        raise ValueError("Require dt_early < dt_optimal < dt_late.")

    is_septic = bool(np.any(y))
    t_sepsis = int(np.argmax(y)) - dt_optimal if is_septic else np.inf
    m1 = max_u_tp / (dt_optimal - dt_early)
    b1 = -m1 * dt_early
    m2 = -max_u_tp / (dt_late - dt_optimal)
    b2 = -m2 * dt_late
    m3 = min_u_fn / (dt_late - dt_optimal)
    b3 = -m3 * dt_optimal
    utility = 0.0
    for t, alarm in enumerate(pred):
        if t > t_sepsis + dt_late:
            continue
        if is_septic and alarm:
            if t <= t_sepsis + dt_optimal:
                utility += max(m1 * (t - t_sepsis) + b1, u_fp)
            else:
                utility += m2 * (t - t_sepsis) + b2
        elif not is_septic and alarm:
            utility += u_fp
        elif is_septic and not alarm and t > t_sepsis + dt_optimal:
            utility += m3 * (t - t_sepsis) + b3
        elif not is_septic and not alarm:
            utility += u_tn
    return float(utility)


def normalized_challenge_utility(
    patient_labels: Sequence[np.ndarray],
    patient_predictions: Sequence[np.ndarray],
) -> float:
    if len(patient_labels) != len(patient_predictions) or len(patient_labels) == 0:
        raise ValueError("A non-empty, equally sized patient cohort is required.")
    observed = sum(
        challenge_patient_utility(y, p)
        for y, p in zip(patient_labels, patient_predictions)
    )
    inaction = sum(
        challenge_patient_utility(y, np.zeros_like(y))
        for y in patient_labels
    )
    best = 0.0
    for labels in patient_labels:
        if np.any(labels):
            onset = int(np.argmax(labels)) + 6
            prediction = np.zeros_like(labels)
            prediction[max(0, onset - 12) : min(onset + 3 + 1, len(labels))] = 1
        else:
            prediction = np.zeros_like(labels)
        best += challenge_patient_utility(labels, prediction)
    denominator = best - inaction
    return float((observed - inaction) / denominator) if denominator else 0.0


def expected_calibration_error(
    labels: Sequence[int], probabilities: Sequence[float], bins: int = 10
) -> float:
    y = np.asarray(labels, dtype=int)
    p = np.asarray(probabilities, dtype=float)
    if y.shape != p.shape or not len(y):
        raise ValueError("Labels and probabilities must have the same non-zero length.")
    if bins < 1:
        raise ValueError("bins must be at least one.")
    edges = np.linspace(0.0, 1.0, bins + 1)
    ece = 0.0
    for index in range(bins):
        selected = (p >= edges[index]) & (
            p <= edges[index + 1] if index == bins - 1 else p < edges[index + 1]
        )
        if np.any(selected):
            ece += np.mean(selected) * abs(np.mean(p[selected]) - np.mean(y[selected]))
    return float(ece)


def alarm_from_probabilities(
    probabilities: Sequence[float], threshold: float, persistence_hours: int
) -> np.ndarray:
    p = np.asarray(probabilities, dtype=float)
    if persistence_hours < 1:
        raise ValueError("persistence_hours must be at least one.")
    above = p >= threshold
    if persistence_hours > 1:
        above = np.convolve(
            above.astype(np.int8), np.ones(persistence_hours, dtype=np.int8), mode="full"
        )[: len(p)] >= persistence_hours
    alarm = np.zeros(len(p), dtype=int)
    hits = np.flatnonzero(above)
    if hits.size:
        alarm[hits[0]] = 1
    return alarm


def evaluate_patient_cohort(
    records: list[PatientRecord],
    probabilities: dict[str, np.ndarray],
    threshold: float,
    persistence_hours: int,
    ece_bins: int = 10,
) -> tuple[dict[str, float], dict[str, np.ndarray], dict[str, np.ndarray]]:
    labels, probs, alarms = [], [], []
    per_patient = {}
    for record in records:
        y = record.labels
        p = probabilities[record.patient_id]
        if len(y) != len(p):
            raise ValueError(f"Prediction length mismatch for {record.patient_id}.")
        pred = alarm_from_probabilities(p, threshold, persistence_hours)
        labels.append(y)
        probs.append(p)
        alarms.append(pred)
        per_patient[record.patient_id] = pred

    flat_y = np.concatenate(labels)
    flat_p = np.concatenate(probs)
    metrics = {
        "auroc": float(roc_auc_score(flat_y, flat_p)) if len(np.unique(flat_y)) == 2 else float("nan"),
        "auprc": float(average_precision_score(flat_y, flat_p)) if np.any(flat_y) else float("nan"),
        "brier": float(brier_score_loss(flat_y, flat_p)),
        "ece": expected_calibration_error(flat_y, flat_p, ece_bins),
        "utility": normalized_challenge_utility(labels, alarms),
    }
    onset_leads = []
    detected_true = 0
    false_alarm_patients = 0
    out_of_window_alarm_patients = 0
    alarmed_patients = 0
    for record, pred in zip(records, alarms):
        if not np.any(pred):
            continue
        alarmed_patients += 1
        alarm_hour = int(np.flatnonzero(pred)[0])
        if record.clinical_onset_hour is not None:
            lead = record.clinical_onset_hour - alarm_hour
            if -3 <= lead <= 12:
                detected_true += 1
                onset_leads.append(lead)
            else:
                out_of_window_alarm_patients += 1
        else:
            false_alarm_patients += 1
    true_cases = sum(record.clinical_onset_hour is not None for record in records)
    metrics.update(
        {
            "first_alarm_lead_hours_mean": float(np.mean(onset_leads)) if onset_leads else float("nan"),
            "detected_true_cases": float(detected_true),
            "true_cases": float(true_cases),
            "alarms_per_true_case": float(alarmed_patients / true_cases) if true_cases else float("nan"),
            "number_needed_to_evaluate": float(len(records) / detected_true) if detected_true else float("nan"),
            "false_alarm_patients": float(false_alarm_patients),
            "out_of_window_alarm_patients": float(out_of_window_alarm_patients),
        }
    )
    return metrics, per_patient, {record.patient_id: p for record, p in zip(records, probs)}

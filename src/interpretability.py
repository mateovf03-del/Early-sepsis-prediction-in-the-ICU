"""Temporal feature attribution and illustrative patient-level case plots."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.metrics import alarm_from_probabilities


def _save_figure(fig, output_base: Path) -> None:
    output_base.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_base.with_suffix(".png"), dpi=300, bbox_inches="tight")
    fig.savefig(output_base.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def temporal_shap(
    model,
    records,
    sequences: dict[str, np.ndarray],
    probabilities: dict[str, np.ndarray],
    feature_names: list[str],
    max_rows: int,
    lead_bins: list[int],
    threshold: float,
    persistence_hours: int,
    output_base: Path,
    seed: int,
) -> pd.DataFrame:
    if max_rows < 1:
        raise ValueError("max_rows must be at least one.")
    if not lead_bins or any(right <= left for left, right in zip(lead_bins, lead_bins[1:])):
        raise ValueError("lead_bins must be a non-empty, strictly increasing list.")
    try:
        import shap
    except ImportError as error:
        raise ImportError(
            "SHAP is required for temporal attribution. Install dependencies with "
            "`python3 -m pip install -r requirements.txt`."
        ) from error

    candidates = []
    for record in records:
        if record.clinical_onset_hour is None:
            continue
        x = sequences[record.patient_id]
        alarms = alarm_from_probabilities(
            probabilities[record.patient_id], threshold, persistence_hours
        )
        for hour in range(len(x)):
            lead = record.clinical_onset_hour - hour
            if 0 <= lead <= max(lead_bins):
                candidates.append(
                    (
                        record.patient_id,
                        hour,
                        lead,
                        bool(alarms[hour]),
                        x[hour],
                    )
                )
    if not candidates:
        raise ValueError("No incident sepsis test hours fall in the requested SHAP window.")

    rng = np.random.default_rng(seed)
    alarm_candidates = [candidate for candidate in candidates if candidate[3]]
    background_candidates = [candidate for candidate in candidates if not candidate[3]]
    if len(alarm_candidates) >= max_rows:
        chosen = np.sort(
            rng.choice(len(alarm_candidates), size=max_rows, replace=False)
        )
        candidates = [alarm_candidates[i] for i in chosen]
    else:
        background_count = min(max_rows - len(alarm_candidates), len(background_candidates))
        if background_count:
            chosen = np.sort(
                rng.choice(
                    len(background_candidates), size=background_count, replace=False
                )
            )
            background_candidates = [background_candidates[i] for i in chosen]
        candidates = alarm_candidates + background_candidates
    matrix = np.stack([candidate[4] for candidate in candidates])
    explainer = shap.TreeExplainer(model)
    values = explainer.shap_values(matrix)
    if isinstance(values, list):
        values = values[-1]
    values = np.asarray(values)
    if values.ndim == 3:
        values = values[:, :, -1]
    if values.shape != matrix.shape:
        raise ValueError(f"Unexpected SHAP array shape: {values.shape}")

    edges = sorted(set([0, *lead_bins]))
    if len(edges) < 2:
        raise ValueError("At least two increasing SHAP lead-bin boundaries are required.")
    rows = []
    for (patient_id, hour, lead, is_alarm, _), contribution in zip(candidates, values):
        bucket = next(
            (
                f"{edges[i]}-{edges[i + 1]} h"
                for i in range(len(edges) - 1)
                if edges[i] <= lead < edges[i + 1]
            ),
            f"{edges[-1]}+ h",
        )
        for feature, amount in zip(feature_names, np.abs(contribution)):
            rows.append(
                {
                    "patient_id": patient_id,
                    "hour": hour,
                    "lead_hours": lead,
                    "lead_bin": bucket,
                    "first_policy_alarm": is_alarm,
                    "feature": feature,
                    "mean_abs_shap": float(amount),
                }
            )
    detail = pd.DataFrame(rows)
    alarm_detail = detail[detail["first_policy_alarm"]]
    plotted_detail = alarm_detail if not alarm_detail.empty else detail
    summary = (
        plotted_detail.groupby(["lead_bin", "feature"], as_index=False)["mean_abs_shap"]
        .mean()
    )
    top_features = (
        plotted_detail.groupby("feature")["mean_abs_shap"]
        .mean()
        .nlargest(12)
        .index.tolist()
    )
    pivot = summary[summary["feature"].isin(top_features)].pivot(
        index="feature", columns="lead_bin", values="mean_abs_shap"
    )
    fig, axis = plt.subplots(figsize=(11, 7))
    sns.heatmap(pivot, cmap="mako", linewidths=0.3, ax=axis)
    title = "LightGBM SHAP at first emitted alarms by hours before clinical onset"
    if alarm_detail.empty:
        title += "\nNo first alarms in this pre-onset window; showing all incident hours"
    axis.set_title(title)
    axis.set_xlabel("Hours before estimated clinical onset")
    axis.set_ylabel("Feature")
    _save_figure(fig, output_base)
    return detail


def plot_case_studies(
    records,
    probabilities: dict[str, np.ndarray],
    threshold: float,
    persistence_hours: int,
    variables: list[str],
    output_base: Path,
) -> pd.DataFrame:
    candidates = {}
    for record in records:
        alarms = alarm_from_probabilities(
            probabilities[record.patient_id], threshold, persistence_hours
        )
        alarm_hours = np.flatnonzero(alarms)
        first_alarm = int(alarm_hours[0]) if alarm_hours.size else None
        onset = record.clinical_onset_hour
        if onset is None and first_alarm is not None:
            category = "False Positive"
        elif onset is not None and first_alarm is None:
            category = "False Negative"
        elif onset is not None and first_alarm is not None:
            category = (
                "True Positive"
                if onset - 12 <= first_alarm <= onset + 3
                else "False Negative"
            )
        else:
            continue
        if category == "True Positive":
            score = -abs((onset - first_alarm) - 6)
        else:
            score = float(np.max(probabilities[record.patient_id]))
        candidates.setdefault(category, []).append((score, record, first_alarm))
    selected = {
        category: max(values, key=lambda item: item[0])[1:]
        for category, values in candidates.items()
    }
    rows = [
        {
            "patient_id": record.patient_id,
            "category": category,
            "first_alarm_hour": first_alarm,
            "clinical_onset_hour": record.clinical_onset_hour,
        }
        for category, (record, first_alarm) in selected.items()
    ]

    fig, axes = plt.subplots(
        3, max(1, len(variables)), figsize=(5 * max(1, len(variables)), 10), squeeze=False
    )
    categories = ["True Positive", "False Positive", "False Negative"]
    for row_index, category in enumerate(categories):
        chosen = selected.get(category)
        for column_index, variable in enumerate(variables):
            axis = axes[row_index, column_index]
            if chosen is None:
                axis.text(0.5, 0.5, f"No {category} case\navailable", ha="center", va="center")
                axis.set_axis_off()
                continue
            record, alarm_hour = chosen
            if variable not in record.frame.columns:
                axis.text(0.5, 0.5, f"{variable} unavailable", ha="center", va="center")
                axis.set_axis_off()
                continue
            values = pd.to_numeric(record.frame[variable], errors="coerce")
            hours = np.arange(len(values))
            axis.plot(hours, values, color="#2878B5", linewidth=1.5)
            if record.clinical_onset_hour is not None:
                axis.axvline(
                    record.clinical_onset_hour,
                    color="#C43C39",
                    linestyle="--",
                    label="Estimated clinical onset",
                )
            if alarm_hour is not None:
                axis.axvline(
                    alarm_hour,
                    color="#E69F00",
                    linestyle=":",
                    label="First alarm",
                )
            axis.set_title(f"{category}: {record.patient_id} — {variable}")
            axis.set_xlabel("Hours since ICU admission")
            axis.set_ylabel(variable)
            axis.legend(fontsize=8)
    fig.suptitle("Representative incident-sepsis prediction trajectories", y=1.01)
    fig.tight_layout()
    _save_figure(fig, output_base)
    return pd.DataFrame(rows)

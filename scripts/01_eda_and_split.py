#!/usr/bin/env python3
"""Explore the two hospitals and persist the fixed patient-level split."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.data_loader import eligible_patients, load_patients, subsample_patients
from src.pipeline import load_config, save_fixed_splits, write_table


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/config.yaml")
    args = parser.parse_args()
    config = load_config(args.config)
    output = Path(config["data"]["output_dir"])
    tables, figures = output / "tables", output / "figures"
    all_records = load_patients(
        config["data"]["hospital_a_dir"], config["data"]["hospital_b_dir"]
    )
    included = eligible_patients(
        all_records, config["data"].get("exclude_septic_at_admission", True)
    )
    sampled = subsample_patients(
        included,
        float(config["data"]["subsampling_fraction"]),
        int(config["data"]["split_seed"]),
    )
    splits = save_fixed_splits(config, sampled)

    cohort_rows = []
    missing_rows = []
    for hospital in ("A", "B"):
        hospital_records = [r for r in all_records if r.hospital == hospital]
        eligible = [r for r in included if r.hospital == hospital]
        selected = [r for r in sampled if r.hospital == hospital]
        n_hours = sum(len(r.labels) for r in selected)
        positives = sum(int(r.labels.sum()) for r in selected)
        cohort_rows.append(
            {
                "hospital": hospital,
                "patients_total": len(hospital_records),
                "patients_septic_at_admission": sum(
                    r.septic_at_admission for r in hospital_records
                ),
                "eligible_incident_patients": len(eligible),
                "patients_selected_for_analysis": len(selected),
                "incident_sepsis_patients": sum(
                    r.clinical_onset_hour is not None for r in eligible
                ),
                "sampled_incident_sepsis_patients": sum(
                    r.clinical_onset_hour is not None for r in selected
                ),
                "hourly_observations_in_sample": n_hours,
                "positive_hours_in_sample": positives,
                "positive_hour_fraction_in_sample": (
                    positives / n_hours if n_hours else np.nan
                ),
                "fixed_train_patients": sum(
                    patient_id in splits["train"] for patient_id in (
                        r.patient_id for r in selected
                    )
                ),
                "fixed_validation_patients": sum(
                    patient_id in splits["validation"] for patient_id in (
                        r.patient_id for r in selected
                    )
                ),
                "fixed_test_patients": sum(
                    patient_id in splits["test"] for patient_id in (
                        r.patient_id for r in selected
                    )
                ),
            }
        )
        columns = sorted(set.intersection(*(set(r.frame.columns) for r in hospital_records)))
        for column in columns:
            observed = sum(
                int(r.frame[column].notna().sum()) for r in hospital_records
            )
            total = sum(len(r.frame) for r in hospital_records)
            missing_rows.append(
                {
                    "hospital": hospital,
                    "variable": column,
                    "missing_fraction": 1.0 - observed / total if total else np.nan,
                }
            )

    cohort = pd.DataFrame(cohort_rows)
    cohort = pd.concat(
        [
            cohort,
            pd.DataFrame(
                [
                    {
                        "hospital": "Combined",
                        "patients_total": len(all_records),
                        "patients_septic_at_admission": sum(
                            r.septic_at_admission for r in all_records
                        ),
                        "eligible_incident_patients": len(included),
                        "patients_selected_for_analysis": len(sampled),
                        "incident_sepsis_patients": sum(
                            r.clinical_onset_hour is not None for r in included
                        ),
                        "sampled_incident_sepsis_patients": sum(
                            r.clinical_onset_hour is not None for r in sampled
                        ),
                        "hourly_observations_in_sample": sum(
                            len(r.labels) for r in sampled
                        ),
                        "positive_hours_in_sample": sum(
                            int(r.labels.sum()) for r in sampled
                        ),
                        "positive_hour_fraction_in_sample": (
                            sum(int(r.labels.sum()) for r in sampled)
                            / sum(len(r.labels) for r in sampled)
                        ),
                        "fixed_train_patients": len(splits["train"]),
                        "fixed_validation_patients": len(splits["validation"]),
                        "fixed_test_patients": len(splits["test"]),
                    }
                ]
            ),
        ],
        ignore_index=True,
    )
    missingness = pd.DataFrame(missing_rows)
    write_table(
        cohort,
        tables / "table1_cohort_eda.csv",
        tables / "table1_cohort_eda.md",
    )
    write_table(
        missingness,
        tables / "table2_variable_missingness.csv",
        tables / "table2_variable_missingness.md",
    )

    sns.set_theme(style="whitegrid", context="talk")
    pivot = missingness.pivot(
        index="variable", columns="hospital", values="missing_fraction"
    )
    pivot = pivot.loc[pivot.mean(axis=1).sort_values().index]
    fig, axis = plt.subplots(figsize=(11, max(8, len(pivot) * 0.25)))
    pivot.plot.barh(ax=axis, color=["#2878B5", "#D55E00"])
    axis.set_title("Hourly variable missingness by hospital")
    axis.set_xlabel("Missing fraction")
    axis.set_ylabel("Clinical variable")
    axis.legend(title="Hospital")
    fig.tight_layout()
    _save_figure(fig, figures / "fig1_missingness_by_hospital")

    fig, axis = plt.subplots(figsize=(7, 5))
    plot_data = cohort[cohort["hospital"] != "Combined"]
    x = np.arange(len(plot_data))
    axis.bar(x - 0.18, plot_data["incident_sepsis_patients"], 0.36, label="Incident sepsis")
    axis.bar(
        x + 0.18,
        plot_data["patients_septic_at_admission"],
        0.36,
        label="Septic at admission",
    )
    axis.set_xticks(x, plot_data["hospital"])
    axis.set_title("Patient sepsis status by hospital")
    axis.set_xlabel("Hospital")
    axis.set_ylabel("Patients")
    axis.legend()
    fig.tight_layout()
    _save_figure(fig, figures / "fig2_sepsis_status_by_hospital")
    print(f"Saved fixed patient splits and EDA outputs under {output}.")


def _save_figure(fig, output_base: Path) -> None:
    output_base.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_base.with_suffix(".png"), dpi=300, bbox_inches="tight")
    fig.savefig(output_base.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()

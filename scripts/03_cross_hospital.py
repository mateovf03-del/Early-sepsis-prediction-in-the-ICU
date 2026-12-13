#!/usr/bin/env python3
"""Train on one hospital and evaluate on the other without target tuning."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from src.data_loader import make_patient_splits, records_for_split
from src.metrics import evaluate_patient_cohort
from src.models.grud_model import GRUDModel
from src.models.lgbm_model import LightGBMModel
from src.preprocessing import Preprocessor
from src.pipeline import (
    apply_temperature,
    calibrate_probabilities,
    load_cohort,
    load_config,
    seed_everything,
    select_alarm_policy,
    write_table,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/config.yaml")
    args = parser.parse_args()
    config = load_config(args.config)
    records = load_cohort(config)
    output = Path(config["data"]["output_dir"])
    tables = output / "tables"
    metric_rows = []
    shift_rows = []

    for source, target in (("A", "B"), ("B", "A")):
        source_records = [r for r in records if r.hospital == source]
        target_records = [r for r in records if r.hospital == target]
        if not source_records or not target_records:
            raise ValueError(f"Cross-hospital data missing for {source} -> {target}.")
        for seed in config["training"]["seeds"]:
            seed = int(seed)
            seed_everything(seed)
            source_splits = make_patient_splits(
                source_records,
                train_fraction=0.70,
                validation_fraction=0.15,
                seed=seed,
            )
            train = records_for_split(source_records, source_splits["train"])
            validation = records_for_split(source_records, source_splits["validation"])
            source_test = records_for_split(source_records, source_splits["test"])
            if not train or not validation or not source_test:
                raise ValueError(f"Insufficient source-hospital patients: {source}.")
            preprocessor = Preprocessor.fit(
                train,
                max_delta_hours=float(config["preprocessing"]["max_delta_hours"]),
            )
            train_lgbm = {r.patient_id: preprocessor.transform(r) for r in train}
            validation_lgbm = {
                r.patient_id: preprocessor.transform(r) for r in validation
            }
            target_lgbm = {
                r.patient_id: preprocessor.transform(r) for r in target_records
            }
            source_test_lgbm = {
                r.patient_id: preprocessor.transform(r) for r in source_test
            }
            train_grud = train_lgbm
            validation_grud = validation_lgbm
            target_grud = target_lgbm
            source_test_grud = source_test_lgbm
            common_config = {
                "hidden_size": config["training"]["gru_hidden_size"],
                "epochs": config["training"]["gru_epochs"],
                "batch_size": config["training"]["batch_size"],
                "learning_rate": config["training"]["gru_learning_rate"],
                "weight_decay": config["training"]["gru_weight_decay"],
                "dropout": config["training"]["gru_dropout"],
                "positive_class_weight": config["training"]["positive_class_weight"],
            }
            models = {
                "LightGBM": (
                    LightGBMModel(
                        config["training"]["lightgbm"],
                        seed,
                        config["training"]["positive_class_weight"],
                    ).fit(train_lgbm, train),
                    validation_lgbm,
                    target_lgbm,
                    source_test_lgbm,
                ),
                "GRU-D": (
                    GRUDModel(
                        len(preprocessor.value_columns),
                        np.zeros(len(preprocessor.value_columns)),
                        common_config,
                        seed,
                        delta_means=preprocessor.delta_means,
                        delta_scales=preprocessor.delta_scales,
                    ).fit(train_grud, train),
                    validation_grud,
                    target_grud,
                    source_test_grud,
                ),
            }
            for model_name, (
                model,
                validation_features,
                target_features,
                source_test_features,
            ) in models.items():
                val_prob = model.predict_proba(validation_features, validation)
                target_prob = model.predict_proba(target_features, target_records)
                source_prob = model.predict_proba(source_test_features, source_test)
                if config["alarm"].get("temperature_scaling", True):
                    temperature, val_calibrated = calibrate_probabilities(
                        validation, val_prob
                    )
                else:
                    temperature, val_calibrated = 1.0, val_prob
                policy = select_alarm_policy(
                    validation,
                    val_calibrated,
                    config["alarm"]["thresholds"],
                    config["alarm"]["persistence_hours"],
                )
                target_calibrated = apply_temperature(target_prob, temperature)
                source_calibrated = apply_temperature(source_prob, temperature)
                metrics, _, _ = evaluate_patient_cohort(
                    target_records,
                    target_calibrated,
                    policy["threshold"],
                    policy["persistence_hours"],
                    int(config["alarm"]["ece_bins"]),
                )
                source_metrics, _, _ = evaluate_patient_cohort(
                    source_test,
                    source_calibrated,
                    policy["threshold"],
                    policy["persistence_hours"],
                    int(config["alarm"]["ece_bins"]),
                )
                metric_rows.append(
                    {
                        "source_hospital": source,
                        "target_hospital": target,
                        "model": model_name,
                        "seed": seed,
                        **metrics,
                        "source_holdout_auroc": source_metrics["auroc"],
                        "source_holdout_auprc": source_metrics["auprc"],
                        "auroc_degradation": source_metrics["auroc"] - metrics["auroc"],
                        "auprc_degradation": source_metrics["auprc"] - metrics["auprc"],
                        "temperature": temperature,
                        "threshold": policy["threshold"],
                        "persistence_hours": policy["persistence_hours"],
                    }
                )

        for variable in sorted(
            set.intersection(*(set(r.frame.columns) for r in source_records + target_records))
        ):
            source_values = np.concatenate(
                [
                    pd.to_numeric(r.frame[variable], errors="raise")
                    .dropna()
                    .to_numpy(dtype=float)
                    for r in source_records
                ]
            )
            target_values = np.concatenate(
                [
                    pd.to_numeric(r.frame[variable], errors="raise")
                    .dropna()
                    .to_numpy(dtype=float)
                    for r in target_records
                ]
            )
            if not len(source_values) or not len(target_values):
                continue
            pooled_scale = np.sqrt(
                (np.var(source_values, ddof=1) + np.var(target_values, ddof=1)) / 2
            )
            difference = float(np.mean(target_values) - np.mean(source_values))
            shift_rows.append(
                {
                    "source_hospital": source,
                    "target_hospital": target,
                    "variable": variable,
                    "source_observations": len(source_values),
                    "target_observations": len(target_values),
                    "source_mean": float(np.mean(source_values)),
                    "target_mean": float(np.mean(target_values)),
                    "mean_difference": difference,
                    "absolute_standardized_mean_difference": (
                        abs(difference / pooled_scale) if pooled_scale > 0 else np.nan
                    ),
                    "ks_statistic": float(ks_2samp(source_values, target_values).statistic),
                }
            )

    detailed = pd.DataFrame(metric_rows)
    summary = (
        detailed.groupby(["source_hospital", "target_hospital", "model"], as_index=False)
        .agg(
            auroc_mean=("auroc", "mean"),
            auroc_std=("auroc", "std"),
            source_holdout_auroc_mean=("source_holdout_auroc", "mean"),
            source_holdout_auroc_std=("source_holdout_auroc", "std"),
            auroc_degradation_mean=("auroc_degradation", "mean"),
            auroc_degradation_std=("auroc_degradation", "std"),
            auprc_mean=("auprc", "mean"),
            auprc_std=("auprc", "std"),
            source_holdout_auprc_mean=("source_holdout_auprc", "mean"),
            source_holdout_auprc_std=("source_holdout_auprc", "std"),
            auprc_degradation_mean=("auprc_degradation", "mean"),
            auprc_degradation_std=("auprc_degradation", "std"),
            utility_mean=("utility", "mean"),
            utility_std=("utility", "std"),
            brier_mean=("brier", "mean"),
            brier_std=("brier", "std"),
            ece_mean=("ece", "mean"),
            ece_std=("ece", "std"),
        )
    )
    write_table(
        detailed,
        tables / "table5_cross_hospital_by_seed.csv",
        tables / "table5_cross_hospital_by_seed.md",
    )
    write_table(
        summary,
        tables / "table6_cross_hospital_mean_std.csv",
        tables / "table6_cross_hospital_mean_std.md",
    )
    shifts = pd.DataFrame(shift_rows)
    write_table(
        shifts,
        tables / "table7_variable_hospital_shift.csv",
        tables / "table7_variable_hospital_shift.md",
    )
    _plot_shifts(shifts, output / "figures" / "fig4_hospital_variable_shift")
    print(f"Cross-hospital analysis complete. Outputs saved under {output}.")


def _plot_shifts(shifts: pd.DataFrame, output_base: Path) -> None:
    pooled = (
        shifts.groupby("variable", as_index=False)[
            "absolute_standardized_mean_difference"
        ]
        .mean()
        .nlargest(20, "absolute_standardized_mean_difference")
        .sort_values("absolute_standardized_mean_difference")
    )
    fig, axis = plt.subplots(figsize=(9, max(6, len(pooled) * 0.3)))
    axis.barh(
        pooled["variable"],
        pooled["absolute_standardized_mean_difference"],
        color="#5B8E7D",
    )
    axis.set_title("Largest mean shifts between hospitals")
    axis.set_xlabel("Absolute standardized mean difference (mean of A-to-B and B-to-A)")
    axis.set_ylabel("Variable")
    fig.tight_layout()
    output_base.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_base.with_suffix(".png"), dpi=300, bbox_inches="tight")
    fig.savefig(output_base.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()

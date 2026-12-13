#!/usr/bin/env python3
"""Temporal SHAP, pattern ablations, and representative case trajectories."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from src.interpretability import plot_case_studies, temporal_shap
from src.metrics import evaluate_patient_cohort
from src.models.grud_model import GRUDModel
from src.models.lgbm_model import LightGBMModel
from src.preprocessing import Preprocessor
from src.pipeline import (
    apply_temperature,
    calibrate_probabilities,
    load_config,
    load_fixed_splits,
    seed_everything,
    select_alarm_policy,
    write_table,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/config.yaml")
    args = parser.parse_args()
    config = load_config(args.config)
    _, split = load_fixed_splits(config)
    train, validation, test = split["train"], split["validation"], split["test"]
    output = Path(config["data"]["output_dir"])
    rows = []
    first_seed_artifacts = None
    preprocessor = Preprocessor.fit(
        train,
        max_delta_hours=float(config["preprocessing"]["max_delta_hours"]),
    )
    all_features = {
        "train": {r.patient_id: preprocessor.transform(r) for r in train},
        "validation": {
            r.patient_id: preprocessor.transform(r) for r in validation
        },
        "test": {r.patient_id: preprocessor.transform(r) for r in test},
    }
    no_pattern_features = {
        split_name: {
            patient_id: features[:, : len(preprocessor.value_columns)]
            for patient_id, features in all_features[split_name].items()
        }
        for split_name in ("train", "validation", "test")
    }
    all_lgbm = all_features
    all_grud = all_features
    no_pattern_lgbm = no_pattern_features
    no_pattern_grud = no_pattern_features

    for seed in config["training"]["seeds"]:
        seed = int(seed)
        seed_everything(seed)
        gru_config = {
            "hidden_size": config["training"]["gru_hidden_size"],
            "epochs": config["training"]["gru_epochs"],
            "batch_size": config["training"]["batch_size"],
            "learning_rate": config["training"]["gru_learning_rate"],
            "weight_decay": config["training"]["gru_weight_decay"],
            "dropout": config["training"]["gru_dropout"],
            "positive_class_weight": config["training"]["positive_class_weight"],
        }
        model_variants = {
            ("LightGBM", "full"): (
                LightGBMModel(
                    config["training"]["lightgbm"],
                    seed,
                    config["training"]["positive_class_weight"],
                ).fit(all_lgbm["train"], train),
                all_lgbm,
            ),
            ("LightGBM", "no_masks_delta"): (
                LightGBMModel(
                    config["training"]["lightgbm"],
                    seed,
                    config["training"]["positive_class_weight"],
                ).fit(no_pattern_lgbm["train"], train),
                no_pattern_lgbm,
            ),
            ("GRU-D", "full"): (
                GRUDModel(
                    len(preprocessor.value_columns),
                    np.zeros(len(preprocessor.value_columns)),
                    gru_config,
                    seed,
                    use_patterns=True,
                    delta_means=preprocessor.delta_means,
                    delta_scales=preprocessor.delta_scales,
                ).fit(all_grud["train"], train),
                all_grud,
            ),
            ("GRU-D", "no_masks_delta"): (
                GRUDModel(
                    len(preprocessor.value_columns),
                    np.zeros(len(preprocessor.value_columns)),
                    gru_config,
                    seed,
                    use_patterns=False,
                ).fit(no_pattern_grud["train"], train),
                no_pattern_grud,
            ),
        }
        for (model_name, variant), (model, features) in model_variants.items():
            val_prob = model.predict_proba(features["validation"], validation)
            test_prob = model.predict_proba(features["test"], test)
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
            test_calibrated = apply_temperature(test_prob, temperature)
            metrics, _, _ = evaluate_patient_cohort(
                test,
                test_calibrated,
                policy["threshold"],
                policy["persistence_hours"],
                int(config["alarm"]["ece_bins"]),
            )
            rows.append(
                {
                    "model": model_name,
                    "variant": variant,
                    "seed": seed,
                    **metrics,
                    "temperature": temperature,
                    "threshold": policy["threshold"],
                    "persistence_hours": policy["persistence_hours"],
                }
            )
            if (
                seed == int(config["training"]["seeds"][0])
                and model_name == "LightGBM"
                and variant == "full"
            ):
                first_seed_artifacts = (
                    model,
                    test_calibrated,
                    features["test"],
                    preprocessor,
                    policy,
                )

    detailed = pd.DataFrame(rows)
    summary = (
        detailed.groupby(["model", "variant"], as_index=False)
        .agg(
            auroc_mean=("auroc", "mean"),
            auroc_std=("auroc", "std"),
            auprc_mean=("auprc", "mean"),
            auprc_std=("auprc", "std"),
            utility_mean=("utility", "mean"),
            utility_std=("utility", "std"),
            brier_mean=("brier", "mean"),
            brier_std=("brier", "std"),
            ece_mean=("ece", "mean"),
            ece_std=("ece", "std"),
        )
    )
    tables = output / "tables"
    write_table(
        detailed,
        tables / "table8_pattern_ablation_by_seed.csv",
        tables / "table8_pattern_ablation_by_seed.md",
    )
    write_table(
        summary,
        tables / "table9_pattern_ablation_mean_std.csv",
        tables / "table9_pattern_ablation_mean_std.md",
    )
    if first_seed_artifacts is None:
        raise RuntimeError("No first-seed LightGBM model was saved for interpretation.")
    lightgbm_model, probabilities, sequences, preprocessor, policy = first_seed_artifacts
    details = temporal_shap(
        lightgbm_model.model,
        test,
        sequences,
        probabilities,
        preprocessor.feature_names,
        int(config["interpretability"]["shap_max_rows"]),
        config["interpretability"]["shap_lead_bins_hours"],
        float(policy["threshold"]),
        int(policy["persistence_hours"]),
        output / "figures" / "fig5_temporal_shap",
        int(config["training"]["seeds"][0]),
    )
    details.to_csv(tables / "temporal_shap_values.csv", index=False)
    alarm_details = details[details["first_policy_alarm"]]
    if alarm_details.empty:
        alarm_details = details
    shap_summary = (
        alarm_details
        .groupby(["lead_bin", "feature"], as_index=False)["mean_abs_shap"]
        .mean()
        .sort_values(["lead_bin", "mean_abs_shap"], ascending=[True, False])
    )
    write_table(
        shap_summary,
        tables / "table10_temporal_shap_summary.csv",
        tables / "table10_temporal_shap_summary.md",
    )
    cases = plot_case_studies(
        test,
        probabilities,
        float(policy["threshold"]),
        int(policy["persistence_hours"]),
        config["interpretability"]["case_study_variables"],
        output / "figures" / "fig6_case_studies",
    )
    write_table(
        cases,
        tables / "case_study_patient_selection.csv",
        tables / "case_study_patient_selection.md",
    )
    print(f"Interpretability and ablation outputs saved under {output}.")


if __name__ == "__main__":
    main()

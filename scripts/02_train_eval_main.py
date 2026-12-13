#!/usr/bin/env python3
"""Train all four model families and evaluate on the fixed patient test split."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from sklearn.calibration import calibration_curve

from src.metrics import evaluate_patient_cohort
from src.models.clinical_baselines import ClinicalRule, LogisticRegressionModel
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
    summarize_seed_metrics,
    write_table,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/config.yaml")
    args = parser.parse_args()
    config = load_config(args.config)
    _, split = load_fixed_splits(config)
    train, validation, test = split["train"], split["validation"], split["test"]
    if not train or not validation or not test:
        raise ValueError("Train, validation, and test splits must all be non-empty.")
    output = Path(config["data"]["output_dir"])
    tables, figures = output / "tables", output / "figures"
    (output / "configs").mkdir(parents=True, exist_ok=True)
    (output / "configs" / "config_used.yaml").write_text(
        yaml.safe_dump(config, sort_keys=False), encoding="utf-8"
    )
    metric_rows, policy_rows = [], []
    prediction_path = output / "predictions" / "main_test_predictions.csv"
    prediction_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        columns=[
            "seed",
            "model",
            "patient_id",
            "hospital",
            "hour",
            "label",
            "probability",
        ]
    ).to_csv(prediction_path, index=False)
    prediction_header_written = True
    reliability_by_model: dict[str, list[dict[str, np.ndarray]]] = {}
    preprocessor = Preprocessor.fit(
        train,
        max_delta_hours=float(config["preprocessing"]["max_delta_hours"]),
    )
    train_lgbm = {r.patient_id: preprocessor.transform(r) for r in train}
    validation_lgbm = {
        r.patient_id: preprocessor.transform(r) for r in validation
    }
    test_lgbm = {r.patient_id: preprocessor.transform(r) for r in test}
    train_grud = train_lgbm
    validation_grud = validation_lgbm
    test_grud = test_lgbm

    for seed in config["training"]["seeds"]:
        seed = int(seed)
        seed_everything(seed)
        model_definitions = {
            "Clinical Rule": (
                ClinicalRule(),
                None,
                lambda model, data, records: {
                    r.patient_id: model.predict_proba(r.frame) for r in records
                },
            ),
            "Logistic Regression": (
                LogisticRegressionModel(
                    config["training"]["logistic_regression"], seed
                ).fit(train_lgbm, train),
                (train_lgbm, validation_lgbm, test_lgbm),
                lambda model, data, records: model.predict_proba(data, records),
            ),
            "LightGBM": (
                LightGBMModel(
                    config["training"]["lightgbm"],
                    seed,
                    config["training"]["positive_class_weight"],
                ).fit(train_lgbm, train),
                (train_lgbm, validation_lgbm, test_lgbm),
                lambda model, data, records: model.predict_proba(data, records),
            ),
            "GRU-D": (
                GRUDModel(
                    n_features=len(preprocessor.value_columns),
                    feature_means=np.zeros(len(preprocessor.value_columns)),
                    config={
                        "hidden_size": config["training"]["gru_hidden_size"],
                        "epochs": config["training"]["gru_epochs"],
                        "batch_size": config["training"]["batch_size"],
                        "learning_rate": config["training"]["gru_learning_rate"],
                        "weight_decay": config["training"]["gru_weight_decay"],
                        "dropout": config["training"]["gru_dropout"],
                        "positive_class_weight": config["training"]["positive_class_weight"],
                    },
                    seed=seed,
                    delta_means=preprocessor.delta_means,
                    delta_scales=preprocessor.delta_scales,
                ).fit(train_grud, train),
                (train_grud, validation_grud, test_grud),
                lambda model, data, records: model.predict_proba(data, records),
            ),
        }

        for model_name, (model, feature_sets, predictor) in model_definitions.items():
            if model_name == "Clinical Rule":
                validation_raw = predictor(model, None, validation)
                test_raw = predictor(model, None, test)
            else:
                _, validation_features, test_features = feature_sets
                validation_raw = predictor(model, validation_features, validation)
                test_raw = predictor(model, test_features, test)
            if config["alarm"].get("temperature_scaling", True):
                temperature, validation_calibrated = calibrate_probabilities(
                    validation, validation_raw
                )
            else:
                temperature = 1.0
                validation_calibrated = validation_raw
            policy = select_alarm_policy(
                validation,
                validation_calibrated,
                config["alarm"]["thresholds"],
                config["alarm"]["persistence_hours"],
            )
            test_calibrated = apply_temperature(test_raw, temperature)
            metrics, _, _ = evaluate_patient_cohort(
                test,
                test_calibrated,
                policy["threshold"],
                policy["persistence_hours"],
                int(config["alarm"]["ece_bins"]),
            )
            metric_rows.append(
                {"model": model_name, "seed": seed, **metrics, "temperature": temperature}
            )
            policy_rows.append(
                {"model": model_name, "seed": seed, **policy, "temperature": temperature}
            )
            reliability_by_model.setdefault(model_name, []).append(test_calibrated)
            lengths = [len(record.labels) for record in test]
            prediction_frame = pd.DataFrame(
                {
                    "seed": seed,
                    "model": model_name,
                    "patient_id": np.repeat(
                        [record.patient_id for record in test], lengths
                    ),
                    "hospital": np.repeat([record.hospital for record in test], lengths),
                    "hour": np.concatenate([np.arange(length) for length in lengths]),
                    "label": np.concatenate([record.labels for record in test]),
                    "probability": np.concatenate(
                        [test_calibrated[record.patient_id] for record in test]
                    ),
                }
            )
            prediction_frame.to_csv(
                prediction_path,
                mode="a",
                header=not prediction_header_written,
                index=False,
            )
            prediction_header_written = True

    detailed = pd.DataFrame(metric_rows)
    summary = summarize_seed_metrics(metric_rows)
    write_table(detailed, tables / "table3_main_metrics_by_seed.csv", tables / "table3_main_metrics_by_seed.md")
    write_table(summary, tables / "table4_main_metrics_mean_std.csv", tables / "table4_main_metrics_mean_std.md")
    write_table(pd.DataFrame(policy_rows), tables / "alarm_policies.csv", tables / "alarm_policies.md")
    _plot_reliability(test, reliability_by_model, figures / "fig3_reliability_diagram")
    print(f"Main experiment complete. Tables and figures saved under {output}.")


def _plot_reliability(records, predictions_by_model, output_base: Path) -> None:
    fig, axis = plt.subplots(figsize=(7, 6))
    for model_name, seed_predictions in predictions_by_model.items():
        mean_probabilities = {
            record.patient_id: np.mean(
                [prediction[record.patient_id] for prediction in seed_predictions],
                axis=0,
            )
            for record in records
        }
        labels = np.concatenate([r.labels for r in records])
        values = np.concatenate(
            [mean_probabilities[r.patient_id] for r in records]
        )
        observed, predicted = calibration_curve(
            labels, values, n_bins=10, strategy="uniform"
        )
        axis.plot(predicted, observed, marker="o", linewidth=1.5, label=model_name)
    axis.plot([0, 1], [0, 1], linestyle="--", color="black", label="Perfect calibration")
    axis.set_title("Test-set reliability diagram (seed-averaged probabilities)")
    axis.set_xlabel("Mean predicted probability")
    axis.set_ylabel("Observed positive fraction")
    axis.legend()
    fig.tight_layout()
    output_base.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_base.with_suffix(".png"), dpi=300, bbox_inches="tight")
    fig.savefig(output_base.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()

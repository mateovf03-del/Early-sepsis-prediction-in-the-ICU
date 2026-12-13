# Early Sepsis Prediction from ICU Time Series

PhysioNet/Computing in Cardiology Challenge 2019 study comparing a clinical
rule, logistic regression, LightGBM, and GRU-D for early sepsis risk estimation.

## Clinical framing and research questions

- **Clinical decision:** Support closer clinical assessment with hourly risk
  estimates; model alarms are not a diagnosis or a replacement for clinicians.
- **RQ1:** How much predictive value comes from physiology versus irregular
  missingness and measurement patterns, such as whether a test was ordered?
- **RQ2:** How well do models generalize between Training Set A and Set B, and
  which model degrades less across hospitals?

## Repository structure

```text
configs/config.yaml     Experiment settings
src/                    Data, preprocessing, metrics, and models
scripts/                EDA, training, cross-hospital, interpretation, runner
results/tables/         Generated CSV and Markdown tables
results/figures/        Generated 300-DPI PNG and PDF figures
tests/                  Focused pipeline tests
README.md
requirements.txt
```

## Setup

Use Python 3.10 or newer from this project directory:

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install --upgrade pip
python3 -m pip install -r requirements.txt
```

GRU-D automatically uses CUDA when available and otherwise runs on CPU.
On macOS, install LightGBM's OpenMP runtime before pip dependencies if needed:

```bash
brew install libomp
```

## Dataset

Download Training Sets A and B from
[PhysioNet Challenge 2019](https://physionet.org/content/challenge-2019/1.0.0/)
after accepting its access terms. Keep the `.psv` files in this layout:

```text
data/raw/
├── training_setA/
│   ├── p000001.psv
│   └── ...
└── training_setB/
    ├── p000001.psv
    └── ...
```

Raw data and generated split IDs are excluded from Git. Configure data paths in
`configs/config.yaml`.

## Method and leakage controls

- Split and subsample by patient; Script 01 saves fixed IDs shared across
  methods. `SepsisLabel` is never a model input.
- Labels begin six hours before estimated clinical onset. Patients labeled
  septic at admission are counted in EDA and excluded from incident modeling by
  default.
- LOCF is forward-only. Initial medians and value/delta scaling are fitted on
  training patients only. Temperature, alarm threshold, and persistence are
  selected on validation patients; the test set is for final evaluation.
- Report AUROC, AUPRC, Challenge utility, Brier score, ECE, and patient-level
  alarm measures. Main results summarize seeds `[7, 8, 9]` as mean ± sample SD.
- The qSOFA/SIRS-like rule is an approximation using available variables, not a
  complete clinical score.

## Reproduce tables and figures

Run these commands from this project directory after setup and data placement.
Each script accepts `--config PATH`; the commands below use the default config.

### `01_eda_and_split.py`

```bash
python3 scripts/01_eda_and_split.py
```

Creates `results/tables/table1_cohort_eda` and
`results/tables/table2_variable_missingness` (CSV and Markdown), plus
`results/figures/fig1_missingness_by_hospital` and
`results/figures/fig2_sepsis_status_by_hospital` (PNG and PDF).

### `02_train_eval_main.py`

```bash
python3 scripts/02_train_eval_main.py
```

Creates `results/tables/table3_main_metrics_by_seed`,
`results/tables/table4_main_metrics_mean_std`, and
`results/tables/alarm_policies` (CSV and Markdown), test probabilities at
`results/predictions/main_test_predictions.csv`, and
`results/figures/fig3_reliability_diagram` (PNG and PDF).

### `03_cross_hospital.py`

```bash
python3 scripts/03_cross_hospital.py
```

Creates `results/tables/table5_cross_hospital_by_seed`,
`results/tables/table6_cross_hospital_mean_std`, and
`results/tables/table7_variable_hospital_shift` (CSV and Markdown), plus
`results/figures/fig4_hospital_variable_shift` (PNG and PDF).

### `04_interpretability.py`

```bash
python3 scripts/04_interpretability.py
```

Creates `results/tables/table8_pattern_ablation_by_seed`,
`results/tables/table9_pattern_ablation_mean_std`,
`results/tables/table10_temporal_shap_summary`, and
`results/tables/case_study_patient_selection` (CSV and Markdown), along with
`results/tables/temporal_shap_values.csv`. It also creates
`results/figures/fig5_temporal_shap` and `results/figures/fig6_case_studies`
(PNG and PDF).

### `run_all.py`

Run all four scripts in order:

```bash
python3 scripts/run_all.py
```

All figures are saved at 300 DPI.

## Configuration and fast debugging

The default run uses `data.subsampling_fraction: 1.0`,
`training.seeds: [7, 8, 9]`, and `training.lightgbm.n_jobs: -1`. The results
currently in `results/` were generated with a temporary 20% patient sample,
the same three seeds, and `n_jobs: 1` for LightGBM. To regenerate those
sampled outputs, temporarily set these values in `configs/config.yaml`:

```yaml
data:
  subsampling_fraction: 0.2
training:
  lightgbm:
    n_jobs: 1
```

```bash
python3 scripts/run_all.py
```

The same deterministic patient subset is used by every method. Script 01
regenerates split IDs for the selected cohort. Restore `subsampling_fraction: 1.0`
and `n_jobs: -1` for the default full-cohort run; seeds, model sizes, split
fractions, thresholds, and persistence are configured in the same YAML file.

The official utility implementation follows the public
[PhysioNet Challenge 2019 evaluation code](https://github.com/physionetchallenges/evaluation-2019).

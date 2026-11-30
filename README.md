# Phishing Website Detection with FilteredClassifier

A leak-free `scikit-learn` implementation of WEKA-style `FilteredClassifier` pipelines for phishing website detection. The project combines the UCI Phishing Websites Dataset (11,055 instances and 30 original features) with 15 domain-engineered features, then benchmarks Information Gain-based feature selection with decision-tree and random-forest classifiers.

## Table of Contents

- [Overview](#overview)
- [Evaluated Pipelines](#evaluated-pipelines)
- [Benchmark Results](#benchmark-results)
- [Feature Engineering](#feature-engineering)
- [Repository Structure](#repository-structure)
- [Setup](#setup)
- [Run the Project](#run-the-project)
- [Tests](#tests)
- [Reproducibility](#reproducibility)

## Overview

The original UCI dataset is fetched through `ucimlrepo` (Dataset ID `327`). Labels are converted to a binary classification task:

- `0`: phishing
- `1`: legitimate

Each pipeline performs feature filtering and classification together through scikit-learn's `Pipeline`, preventing feature-selection leakage between training and test data.

## Evaluated Pipelines

| Pipeline | Filter | Classifier |
| :--- | :--- | :--- |
| `FC_Default_J48` | Identity pass-through | Entropy-based Decision Tree with `ccp_alpha=0.001` |
| `FC_InfoGain50_J48` | `SelectKBest` with 23 of 45 features | Entropy-based Decision Tree with `ccp_alpha=0.001` |
| `FC_InfoGain50_RF` | `SelectKBest` with 23 of 45 features | 100-tree Random Forest |
| `FC_Full45_RF` | Identity pass-through | 100-tree Random Forest |

The Information Gain-style filter uses `mutual_info_classif(..., discrete_features=True, random_state=42)`. Reducing 45 features to 23 represents approximately a 50% feature reduction.

## Benchmark Results

The repository currently records 10-fold stratified cross-validation and an 80/20 stratified holdout split. Metrics are saved in [`results/metrics_summary.csv`](results/metrics_summary.csv).

| Model | CV Accuracy | CV MCC | Holdout Accuracy | Holdout Precision | Holdout Recall | Holdout F1 | Holdout MCC |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `FC_Default_J48` | 94.22% | 0.8829 | 94.80% | 95.07% | 95.61% | 95.34% | 0.8946 |
| `FC_InfoGain50_J48` | 93.80% | 0.8746 | 94.35% | 94.38% | 95.53% | 94.95% | 0.8854 |
| `FC_InfoGain50_RF` | **96.54%** | **0.9300** | **96.97%** | **96.71%** | **97.89%** | **97.30%** | **0.9386** |
| `FC_Full45_RF` | 97.27% | 0.9447 | 97.56% | 97.19% | 98.46% | 97.82% | 0.9505 |

The full-45-feature Random Forest currently has the strongest recorded performance. The 23-feature `FC_InfoGain50_RF` pipeline provides a smaller feature set while retaining 96.97% holdout accuracy.

Generated values may vary with retraining and platform dependencies. Treat the CSV in `results/` as the authoritative run output.

## Feature Engineering

`src/train.py` starts from the 30 UCI features and appends 15 derived features to create a 45-column combined feature matrix:

- URL length, IP-address presence, URL shortening, HTTPS token, and SSL-state features
- Suspicious keywords, subdomain count, and special-character indicators
- Domain age, registration length, and favicon analysis
- External-link indicators, redirection, login-form detection, and DNS-record analysis

The exact 23 selected features and their scores are written to `results/infogain_feature_ranking.csv` after training.

## Repository Structure

```text
.
├── models/
│   └── fc_infogain15_rf.joblib       # Saved 23-feature pipeline
├── results/
│   ├── metrics.py                    # Literature-comparison helpers
│   ├── metrics_summary.csv           # CV and holdout benchmark output
│   ├── infogain_feature_ranking.csv  # Full feature ranking and selection mask
│   └── literature_comparison.csv     # Local and published benchmark comparison
├── src/
│   ├── train.py                      # Pipeline construction, training, CV, and export
│   └── evaluate.py                   # Holdout report and SVG plot generation
├── tests/
│   └── test_pipeline.py              # 45-feature and 23-feature pipeline checks
├── requirements.txt
├── pytest.ini
└── README.md
```

## Setup

Python 3.10 or newer is recommended.

```bash
python -m venv .venv
```

Activate the environment:

```bash
# macOS/Linux
source .venv/bin/activate

# Windows PowerShell
.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

## Run the Project

Train and cross-validate all pipelines:

```bash
python src/train.py
```

This writes:

- `models/fc_infogain15_rf.joblib`
- `results/metrics_summary.csv`
- `results/infogain_feature_ranking.csv`

Generate the holdout classification report and SVG visualizations:

```bash
python src/evaluate.py
```

This writes:

- `results/confusion_matrix.svg`
- `results/infogain_top23.svg`

Generate the literature comparison:

```bash
python -m results.metrics
```

## Tests

```bash
pytest
```

The test suite verifies that domain feature engineering produces 45 columns and that `SelectKBest` reduces the combined matrix to 23 features.

## Reproducibility

- Cross-validation uses `StratifiedKFold(n_splits=10, shuffle=True, random_state=42)`.
- The holdout split uses `test_size=0.20`, `stratify=y`, and `random_state=42`.
- Random Forest and Decision Tree classifiers use `random_state=42` where applicable.
- UCI Dataset ID `327` is downloaded automatically by `ucimlrepo`.

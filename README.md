# Power Outage Severity Model & Pipeline (DOE Form OE-417)

Config-driven ML pipeline predicting whether a reported **DOE Form OE-417** electric disturbance will become a **Major Incident** (`customers_affected >= 50,000` or `demand_loss_mw >= 300`) using `21` single-filing report-time (`t0`) features.

See the [Technical Report (2-page PDF)](docs/Power_Outage_Severity_Technical_Report.pdf), [Monitoring & Lifecycle Design (1-page PDF)](docs/Monitoring_and_Lifecycle_Design.pdf), and [Model Card](docs/model_card.md).

---

## End-to-End Workflow

![Power Outage Severity Workflow](docs/workflow.png)

---

## Quickstart (One-Command Reproduction)

```bash
cd power_outage_severity
pip install -r requirements.txt

# Run full pipeline (download/cache -> EDA -> clean -> t0 features -> train/CV/2025 eval/audits -> plots)
python run_pipeline.py

# Or run from locally cached Excel files in inputs/doe_oe417/
python run_pipeline.py --steps eda clean features train plot

# Run automated unit, leakage-guard, validation, audit, and .joblib reload reproducibility tests
pytest -v
```

> **Note:** `run_pipeline.py` uses locally cached workbooks in `inputs/doe_oe417/` by default; pass `--force-download` to re-fetch `2020–2025` files from `https://doe417.pnnl.gov/summaries`.

---

## Results Summary (2020–2024 cluster CV, 2025 test)

| Model | CV PR-AUC | 2025 PR-AUC | 2025 ROC-AUC | 2025 Brier (ECE) | Precision / Recall (R@P70) |
|---|---:|---:|---:|---:|---:|
| Baseline: Prevalence | 0.253 | 0.197 | 0.500 | 0.161 (0.057) | 0.00 / 0.00 (0.00) |
| Baseline: Event-Type Rate | 0.715 | 0.714 | 0.867 | 0.074 (0.034) | 0.85 / 0.73 (0.76) |
| Logistic Regression | 0.785 | 0.814 | 0.891 | 0.071 (0.043) | 0.85 / 0.73 (0.76) |
| Shallow XGBoost | 0.800 | 0.803 | 0.886 | 0.070 (0.033) | 0.85 / 0.73 (0.77) |
| **Random Forest (selected)** | **0.806** | **0.814** | **0.892** | **0.071 (0.036)** | **0.85 / 0.73 (0.79)** |

Trained on `21` single-filing `t0` features. At the chosen thresholds, all non-trivial models flag the exact same binary decisions as the weather rule (`outputs/metrics/weather_rule_equivalence_2025.csv`); their added value is ranking priority.

Tested on Windows 11 with Python 3.12.12 and the pinned versions in `requirements.txt` (17 tests pass). Pandas 3.0 and Linux/macOS were not tested directly here; small numeric differences are possible across platforms.

---

## Project Architecture

```text
power_outage_severity/
├── config.yaml                         # Single source of truth for paths, rules, features, hyperparameters
├── pytest.ini                          # Test configuration
├── requirements.txt                    # Pinned Python dependencies
├── run_pipeline.py                     # Single-command end-to-end runner
├── code/
│   ├── preprocessing/
│   │   ├── download_oe417.py           # Official DOE OE-417 annual Excel downloader (2020-2025)
│   │   ├── eda_oe417.py                # Schema drift, Unknown/zero, and text-leakage audit
│   │   ├── clean_and_validate.py       # Normalization, deduplication, state->NERC imputation, schema checks
│   │   ├── engineer_features.py        # Causal t0 features, 48h storm clustering, leakage guard
│   │   └── export_combined_eda.py      # 6-year unified Excel workbook and variable distribution stats
│   ├── modeling/
│   │   ├── metrics.py                  # PR-AUC, ROC-AUC, Brier, ECE, Recall@FixedPrecision, subgroup errors
│   │   ├── models.py                   # Baselines, L2 Logistic Regression (IRLS), RF & Shallow XGBoost
│   │   ├── train_and_evaluate.py       # Storm-cluster CV, expanding temporal val, 2025 test, run registry
│   │   └── audit_and_ci.py             # Bootstrap 95% CIs, Alert Criteria 50k audit, Unknown & weather checks
│   ├── plotting/
│   │   ├── plot_eda_distributions.py   # EDA boxplots, variable distributions, and 2020-2025 time series
│   │   └── plot_results.py             # Diagnostic PR, calibration, drift, error, and importance figures
│   └── utils/                          # config_loader.py, io_helpers.py, logger.py
├── inputs/doe_oe417/                   # Raw 2020-2025 DOE OE-417 workbooks
├── outputs/
│   ├── metrics/                        # CV/temporal/2025 tables, bootstrap CIs, audits, run_registry.csv
│   ├── predictions/                    # 2025 per-incident predictions (test_2025_predictions.csv)
│   ├── plots/                          # 8 PNG diagnostic & EDA figures
│   └── summary/                        # Step summaries (*_summary.csv), combined Excel & feature matrix
├── model/                              # run_id-versioned .joblib artifacts + champion pointer
├── docs/
│   ├── technical_report.md             # 2-page technical write-up (+ PDF)
│   ├── monitoring_and_lifecycle.md     # <=1-page production monitoring, delayed labels, retrain & rollback (+ PDF)
│   ├── model_card.md                   # Model card & limitations
│   ├── pipeline.png                    # Pipeline diagram (embedded in report)
│   └── workflow.png                    # Complete step-by-step workflow diagram
├── logs/                               # Rotating pipeline.log
└── tests/                              # Automated pytest suite (17 tests)
```

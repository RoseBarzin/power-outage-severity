# Model Card: DOE OE-417 Power Outage Severity Classifier

## Model Overview
- **Artifact:** `run_id`-versioned `.joblib` in `model/` (e.g. `outage_severity_random_forest_v0.3.0_<run_id>.joblib`, aliased to `model/outage_severity_champion.joblib`)
- **Architecture:** XGBoost random forest (250 parallel trees, `max_depth=6`, one boosting round, `nthread=1`), Platt-calibrated.
- **Selection:** Highest mean PR-AUC on 2020–2024 storm-cluster CV (`0.806`; shallow XGBoost `0.800`, within fold noise `~0.05–0.07`). Because implementation fixes were applied after inspecting initial 2025 results, 2025 metrics reflect a retrospective holdout evaluation rather than an untouched final test.
- **Operating Threshold:** `0.35`, chosen on 2020–2024 out-of-fold predictions over a coarse `0.05` grid (`0.30–0.70`, maximizing F1 with precision >= `0.70`).

## Intended Use
- **Primary Use:** Early report-time (`t0`) triage signal ranking incoming DOE Form OE-417 filings by probability of becoming a **Major Incident** (`customers_affected >= 50,000` or `demand_loss_mw >= 300`).
- **Out-of-Scope Uses:** Automated emergency dispatch without analyst review, forecasting exact customer impact or restoration hours, or clearing non-weather (`cyber`, `transmission`, `generation_fuel`) incidents based solely on a low predicted probability.

## Data and Feature Contract
- **Source:** DOE Form OE-417 Annual Summaries (`2020–2025`, `2,556` raw records excluding 2 `"End of report"` footers → `2,440` cleaned rows; `32` August 2023 rows missing start date, including `13` major by impact, were dropped).
- **Temporal Split:**
  - Development / CV: `2020–2024` (`2,059` rows, `523` Major = `25.40%`), grouped by 48-hour `storm_cluster_id` (`247` clusters).
  - Holdout Evaluation: `2025` (`381` rows, `75` Major = `19.69%`).
- **21 Single-Filing Report-Time (`t0`) Features:**
  - Calendar (`5`): `season`, `time_of_day`, `day_of_week`, `is_weekend`, `is_us_holiday`.
  - Event Type (`9`): `primary_event_type`, `num_event_types`, and 7 hazard flags (`has_weather`, `has_transmission`, `has_system_ops`, `has_generation_fuel`, `has_physical_vandalism`, `has_suspicious_activity`, `has_cyber`).
  - Geography (`7`): `primary_nerc_region` (observed `2020–2023`; imputed from US state for `2024–2025` with `93.21%` NERC accuracy on `2020–2023`), `interconnection`, `num_states`, `is_multi_state`, `is_puerto_rico`, `has_county_detail`, `area_entity_type`.
  - Note: Cross-event `prior_*` rolling counts around `start_dt` are intentionally omitted because DOE annual summaries omit utility submission timestamps.
- **Excluded Leaky Columns (`pytest`-enforced):** `alert_criteria`, `date_restored`, `time_restored`, `end_dt`, `duration_hours`, `customers_affected`, `cust_num`, `demand_loss_mw`, `mw_num`.
- **Excluded Form Artifacts (omitted from `X` in `config.yaml`):** `is_nerc_imputed`, `has_comments_suffix`.

## Holdout Evaluation (2025, n = 381, 75 major)
- **PR-AUC:** `0.814` (prevalence `0.197`, event-type rate `0.714`, logistic regression `0.814`, shallow XGBoost `0.803`).
- **ROC-AUC:** `0.892`. **Brier / ECE:** `0.071 / 0.036`.
- **At the Threshold (`0.35`):** precision `0.846`, recall `0.733` (`Recall@P70 = 0.787`; `55 TP, 10 FP, 20 FN, 296 TN`). These binary calls are identical to "flag every weather filing"; practical benefit is ranking within priority queues.
- **Misses:** All `20` are non-weather incidents.

## Limitations
- Annual summaries hold finalized records, omit filing timestamps, and exclude incidents below DOE filing thresholds.
- All `32` August 2023 rows (`13` major by customers/MW) lack start dates in DOE's 2023 workbook and are absent from the cleaned dataset (`2023` major rate is `20.45%` without them vs. `22.35%` if included).
- Filings with both impacts "Unknown" are labeled non-major (`55.4%` of cleaned 2024, `28.1%` of 2025). Alert-text checks show `25` of `557` double-Unknown rows across 2020–2025 (`17` citing `"50,000"` customers and `8` citing `300 MW` uncontrolled loss, including `5` in 2025 and `9` in 2024) are likely major mislabels.
- On the `274` 2025 filings with at least one numeric impact, `PR-AUC` is `0.870`.

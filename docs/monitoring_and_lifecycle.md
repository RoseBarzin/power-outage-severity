# Monitoring and Model Lifecycle Design

**Purpose:** Score DOE OE-417 filings at report time (`t0`) to prioritize analyst follow-up for likely Major incidents (`customers >= 50,000` or `demand_loss_mw >= 300`). Because restoration times and final customer counts arrive hours to weeks later, production monitoring separates immediate input/score checks from delayed label evaluation.

---

## 1. Drift and Pipeline Health Checks (at `t0`)
- **Input Validation Gate (`validate_feature_matrix`):** Checks all `21` required columns, numeric bounds (`num_states`, `day_of_week`, `num_event_types`, etc.), allowed categories (`primary_event_type`, `interconnection`, `season`, `time_of_day`), and zero leakage columns before scoring.
- **Covariate & Schema Drift (Weekly vs. 2020–2024 Baseline):**
  - Track Population Stability Index (PSI) and distribution shifts on `primary_event_type`, `interconnection`, `season`, and `area_entity_type`.
  - Track unmapped text rates: share of rows falling into `primary_event_type == "other_unknown"` or `primary_state == "UNKNOWN"` (early warning for DOE template changes like the 2024 Excel update).
- **Prediction Drift:** Monitor rolling 30-day predicted Major flag rate (`champion_pred == 1`, baseline ~20%–25%) and mean predicted probability (`PSI > 0.20`).

---

## 2. Handling Delayed Ground-Truth Labels
Final `Customers Affected`, `Demand Loss (MW)`, and `Date/Time of Restoration` are unknown at `t0` and arrive in later Update/Final DOE filings (with `28%–55%` double-Unknown and `38%–64%` missing Customers in cleaned 2024–2025 filings instead of `0`).

- **Prediction Logging:** Store `(incident_id, start_dt, primary_state, area_affected_norm, model_version, t0_prob, t0_pred, logged_at_utc)` for every scored event.
- **Label Reconciliation Job (Weekly):** Join updated DOE summaries back to logged `t0` predictions on `(start_dt, primary_state, area_affected_norm)` and track:
  - **Label Maturity:** Percentage of incidents older than 7 and 30 days with finalized numeric impact vs. `"Unknown"`.
  - **Realized Performance:** Once at least 50 mature labels (or 90 days of filings) arrive, compute realized `PR-AUC`, `Precision`/`Recall` at the operating threshold, and `Brier Score` / `ECE`, evaluated both overall and on the explicit-numeric subset.

---

## 3. Alerting Rules (Initial Heuristic Thresholds)
Note: Numeric alert thresholds below are initial operational heuristics designed to be calibrated against live scoring volume after initial deployment.

| Severity | Trigger Condition | Operational Response |
|---|---|---|
| **P1 (Immediate)** | Schema validation failure, `0%` state parsing on a batch, or pipeline crash | Halt automated batch scoring; notify on-call engineer; fall back to `Event Type` priority queue. |
| **P2 (24h Triage)** | `other_unknown > 10%`, `primary_state == "UNKNOWN" > 10%`, 30-day predicted Major rate shifts `> ±8 pp`, or 30-day label maturity `< 50%` | Inspect incoming DOE files for format or reporting-policy changes. |
| **P3 (Degradation)** | Trailing 90-day `PR-AUC` drops `> 0.10` below 2025 baseline (`< 0.71`), Precision `< 0.50`, or `Brier Score > 0.14` | Queue candidate model retraining and threshold/calibration review. |

---

## 4. Retraining and Rollback
- **Retraining Cadence:** Scheduled **semi-annual** retraining on an expanding historical window, or **ad-hoc retraining** triggered by P2/P3 alerts.
- **Promotion Gate:** Train candidate models on matured historical years (`>= 1` full seasonal cycle before the latest validation year), recalibrate Platt scaling on storm-cluster OOF predictions if it improves Brier score, and promote only if the candidate matches or beats the production model on recent-year `PR-AUC`, `Recall@P70`, and `Brier Score` while passing all `pytest` checks.
- **Rollback Strategy:** Each training run writes a distinct `run_id`-versioned `.joblib` file in `model/` (`outage_severity_<model>_v<version>_<run_id>.joblib`) recorded in `outputs/metrics/run_registry.csv`, so retraining never overwrites prior models. Rolling back requires copying or repointing `outage_severity_champion.joblib` to a prior verified `run_id` artifact and re-running `pytest` reload checks—completing in under one minute without retraining.

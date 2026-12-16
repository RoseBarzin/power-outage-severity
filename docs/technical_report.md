# Power Outage Severity Model and Pipeline — Technical Report

**Candidate:** Razieh (Rose) Barzin · **Dataset:** DOE Form OE-417 Annual Summaries (2020–2025)

**Bottom line:** On the 2025 holdout, all three trained models produced the exact same yes/no decisions as a simple weather rule (`55` true positives, `10` false positives, `20` misses). The main improvement was in **ranking** incidents for analyst triage: Random Forest reached a `0.814` PR-AUC versus `0.714` for the event-type rate baseline (`+0.101`).

![End-to-End Power Outage Severity Pipeline](pipeline.png)

---

## 1. Problem Framing, Target Definition, and Data Cleaning

Analysts monitoring grid reliability need an early signal when a DOE Form OE-417 disturbance is filed (`t0`) so high-impact events can be reviewed first. I framed this as **binary classification**: a filing is labeled *major* (`1`) if it reports at least `50,000` customers affected **or** at least `300 MW` of demand loss, and `0` otherwise, matching DOE's public-impact criteria. Restoration duration is excluded because restoration times are missing on `42.3%` of cleaned 2025 rows. Numeric regression is fragile here because impacts span orders of magnitude, nearly half of filings lack positive numeric values, and raw tables contain entry typos (`50,000,000` customers in South Dakota; two `160,000 MW` entries in Virginia) that a binary threshold absorbs cleanly.

**Zeros, "Unknown", and the August 2023 / 2024 Gaps:** Between 2020 and 2023, `40.8%–59.4%` of cleaned filings reported `0` customers and `0` MW. Starting in 2024, DOE updated its Excel template, dropped `NERC Region`, switched to 12-hour times, and largely replaced `0` with `"Unknown"`: both fields are unknown on `55.4%` of cleaned 2024 rows (`1.0%` both-zero) and `28.1%` of 2025 rows. Keeping all incoming filings and labeling double-Unknown rows as `0` mirrors live `t0` traffic and is supported by two checks: `95.5%` (`532/557`) show no `50k`/`300 MW` alert criterion, and dropping double-Unknowns erases mostly non-impact 2024 filings, jumping the 2024 major rate from `20.5%` to `45.9%` (`89.9%` if dropping any single unknown on non-major rows). Still, `both_unknown = 0` is an operational assumption: inside the `557` double-Unknown rows across 2020–2025, `17` cite `"50,000"` customers and `8` cite `"uncontrolled loss of 300 megawatts or more"` (`25` likely mislabels, including `5` in 2025 and `9` in 2024; `61` non-overlapping rows cite `100 MW` load-shedding/appeals). Annual major rates shifted from `37.4%` (`2020`) and `29.1%` (`2021`) to `19.7%–21.5%` (`2022–2025`). Finally, DOE's 2023 workbook leaves `Date Event Began` blank for **all `32` August 2023 rows (`13` major by customers/MW)**, omitting August 2023 from the cleaned set (`2023` major rate is `20.45%` as cleaned vs. `22.35%` if included).

| Data Cleaning & Audit Step (2020–2025) | Count | % of Loaded | Action & Rationale |
|---|---:|---:|---|
| Raw records loaded (excluding 2 `"End of report"` footers) | `2,556` | `100.0%` | Parsed `.xls` (header row 1) and `.xlsx` (header row 4) |
| Missing start date (`start_dt`, all August 2023) | `32` | `1.25%` | Dropped (cannot verify `t0`; **`13` are major by customers/MW**) |
| Exact duplicate rows | `84` | `3.29%` | Dropped keeping first filing (identical time, area, event, impact) |
| Same-day / same-state multi-utility filings | `562` | `21.99%` | Kept and flagged; separate utilities reporting during the same storm |
| Extreme typos / negative duration (`-0.017h` AZ) | `4` | `0.16%` | Flagged (`50M` SD, `2× 160k MW` VA, `-0.017h` AZ); safe under binary label |
| Missing `NERC Region` (`987` in 2024–2025 + `9` in 2023) | `996` | `38.97%` | Imputed from US state (`93.2%` NERC / `96.7%` interconnection match on 2020–2023) |
| **Final cleaned dataset** | **`2,440`** | **`95.46%`** | **`598` Major incidents (`24.5%`); zero missing values in `X`** |

---

## 2. Single-Filing Report-Time Features and Leakage Guards

To ensure every feature is available at live filing time, the model uses **`21` single-filing `t0` attributes** (`15` numeric, `6` categorical in `config.yaml`) and omits cross-event rolling counts: DOE annual files report *event start time* rather than *utility submission time*, so cross-event windows around `start_dt` cannot guarantee arrival-order availability at `t0`.
- **Calendar (`5`):** `season`, `time_of_day` (`4` buckets), `day_of_week`, `is_weekend`, and US federal holiday flag derived from `start_dt`.
- **Event Type (`9`):** Normalized `201` raw strings (cleaning typos and empty 2024+ comment headers) into primary category, tag count, and seven binary hazard flags (`weather`, `transmission`, `system_ops`, `generation_fuel`, `physical_vandalism`, `suspicious_activity`, `cyber`).
- **Geography (`7`):** Observed `NERC Region` (`2020–2023`) with primary-state fallback (`2024–2025`, noting `~6.8%` split-state ambiguity on `2020–2023`), `interconnection`, state count, multi-state and Puerto Rico flags, and area detail (`county`, `statewide`, `utility`).

**Excluded as Leaky (`pytest`-enforced) or Form Artifacts:** All `9` post-event fields—restoration timestamps, duration, customers, MW, and `alert_criteria` (`90.4%` of cleaned `"50,000"` mentions exceed `50,000` customers)—are blocked via `pytest`. Form flags (`is_nerc_imputed`, `has_comments_suffix`) are also excluded from `X` so models cannot memorize the 2024+ template switch. Pairwise correlations (`num_states` vs. `is_multi_state` at `r = 0.78`; `day_of_week` vs. `is_weekend` at `r = 0.75`) were kept because trees and L2 regularization (`C = 0.25`) handle collinearity, though individual linear weights should not be read alone.

---

## 3. Evaluation Design and Model Comparison

Data is split into **2020–2024 development (`2,059` rows, `25.4%` major)** and **2025 evaluation (`381` rows, `75` major = `19.7%`)**. Within `2020–2024`, selection uses 5-fold CV grouped by 48-hour `storm_cluster_id` (`247` clusters in `2020–2024`; `311` overall), plus forward-only checks on `2022`, `2023`, and `2024` (`C`, Platt scaling, and thresholds fit only on `source_year < val_year`). The champion is selected by mean CV PR-AUC with thresholds tuned over a `0.05` grid (`0.30–0.70`, maximizing F1 at precision `>= 0.70`).

| Model | 2020–24 CV PR-AUC | 2025 PR-AUC (95% CI) | 2025 ROC-AUC | 2025 Brier (ECE) | 2025 P / R (R@P70) |
|---|--:|--:|--:|--:|--:|
| Baseline: Prevalence | `0.253` | `0.197 (0.16–0.24)` | `0.500` | `0.161 (0.057)` | `0.00 / 0.00 (0.00)` |
| Baseline: Event-Type Rate | `0.715` | `0.714 (0.61–0.81)` | `0.867` | `0.074 (0.034)` | `0.85 / 0.73 (0.76)` |
| Logistic Regression (`L2, C=0.25`) | `0.785` | `0.814 (0.73–0.89)` | `0.891` | `0.071 (0.043)` | `0.85 / 0.73 (0.76)` |
| Shallow XGBoost (`depth=3, λ=5`) | `0.800` | `0.803 (0.72–0.88)` | `0.886` | `0.070 (0.033)` | `0.85 / 0.73 (0.77)` |
| **Random Forest (`250 trees`, Platt, selected)** | **`0.806`** | **`0.814 (0.73–0.89)`** | **`0.892`** | **`0.071 (0.036)`** | **`0.85 / 0.73 (0.79)`** |

**How to Read This:** Random Forest substantially improves ranking over the event-type baseline (2,000-sample paired bootstrap difference `+0.101`, 95% CI `0.05–0.15`), though row bootstrap ignores storm clustering so CIs are slightly narrow. While the `0.35` binary cutoff matches a simple weather rule, ML improves analyst triage inside those queues: the baseline assigns every weather filing the exact same score, whereas Random Forest separates multi-state, statewide storms in higher-risk regions and times from localized incidents and ranks non-weather grid failures above isolated vandalism (`Recall@P70` `0.79` vs. `0.76`). Across trained models, 2025 PR-AUC differences sit inside noise (RF minus LogReg `+0.001`, `-0.04 to +0.04`; RF minus XGBoost `+0.012`, `-0.005 to +0.03`), making Logistic Regression an equally defensible, simpler alternative.

**Evaluation Limitations and Implementation Updates:** Implementation fixes—including removing cross-event `prior_*` counts for filing-time safety, switching to a `0.05` threshold grid (`0.35`, resolving earlier OS float tie-break swings between `0.134` and `0.400`), `MPCC`→`NPCC`, `nthread=1`, and footer filtering—were applied after inspecting initial 2025 results. Therefore, the 2025 metrics represent a **retrospective holdout evaluation** rather than a completely untouched final test. On truly forward annual checks (`source_year < val_year`), RF precision held steady (`0.68` in 2022, `0.75` in 2023, `0.82` in 2024) while LogReg dropped precision in 2024 (`0.58` precision, `0.90` recall).

---

## 4. Error Analysis (2025: 55 TP, 10 FP, 20 FN, 296 TN)

- **By Event Type:** The model catches `100%` of major weather events (`55/55`, `PR-AUC = 0.944`), and all `10` false alarms are non-major storms (`65` weather rows total). All `20` misses are non-weather filings (`other_unknown`: 8 of 98, `physical_vandalism`: 5 of 97, `transmission`: 4 of 58, `generation_fuel`: 2 of 5, `cyber`: 1 of 38).
- **By Region & Sensitivity:** Ranking is strongest in `ERCOT` (`5/5`, `PR-AUC = 1.00`), `RF` (`16/18`, `0.955`), and `SERC` (`17/20`, `0.891`), and lower in `Western` (`9/17`, `0.640`), `MRO` (`3/9`, `0.614`), and `Puerto Rico` (`0/1` across `73` filings). Small subgroup counts make rates noisy. *Untested hypothesis:* missing utility customer-base size and substation capacity at `t0` likely limits non-weather separation. On the `274` 2025 rows with explicit numeric impact, `PR-AUC` is `0.870`.

---

## 5. MLOps, Monitoring, Limitations, and Next Steps

- **Delivered vs. Scope Boundary:** Built `README.md` (with run commands), pinned `requirements.txt` (`Python 3.12.12`, `pandas 2.3.3`, `xgboost 3.2.0`), `config.yaml`, `run_pipeline.py`, numeric/category/schema validators, `run_registry.csv`, `run_id`-versioned `.joblib` artifacts, `model_card.md`, `audit_and_ci.py`, and `17` `pytest` checks (leakage, footer filtering, datetime resolution, tied PR-AUC, `.joblib` reload within `1e-6`). Left out REST serving, MLflow, cron, and CI; under a 3-hour cap, extra EDA exports and most plots would be cut first.
- **Monitoring & Rollback** (`monitoring_and_lifecycle.md`): Track schema checks, `other_unknown > 10%`, and 30-day score drift (`PSI > 0.20`) at `t0`; reconcile delayed impacts on `(start_dt, state, area)`; retrain semi-annually or on alerts (`Precision < 0.50`, `PR-AUC` drop `> 0.10`, `Brier > 0.14`)—treating these numbers as initial heuristic thresholds to calibrate against live volume. Roll back in under a minute by repointing `outage_severity_champion.joblib` to a prior `run_id` artifact.
- **Limitations & Next Steps:** Never dismiss non-weather events (`cyber`, `transmission`, `generation_fuel`) on a low score; PNNL files store finalized annual records without submission timestamps and miss August 2023. Next: audit `"Unknown"` filings manually, ingest **NOAA storm watches**, **wildfire/PSPS alerts**, and **EIA utility customer counts**, and log immutable `t0` filing timestamps for real-time stress features.

**AI Use:** I directed this project step by step and reviewed the data audits, feature choices, model trade-offs, and results at each stage. I used AI coding assistants to accelerate Python implementation, unit tests, audit scripts, and report drafting, as well as for independent reviews that caught the datetime-unit bug, tied PR-AUC bug, `MPCC`→`NPCC` error, footer rows, August 2023 gap, threshold instability, and filing-time constraint on rolling counts. All runs and `17` `pytest` checks passed on Windows 11 (`Python 3.12.12`); `pandas 3.0` and Linux/macOS were not run directly here.

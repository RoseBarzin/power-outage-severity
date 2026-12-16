# Exploratory Data Analysis Summary (DOE OE-417, 2020–2025)

This report summarizes the exploratory data analysis across six years (`2020–2025`) of DOE Form OE-417 Annual Summary workbooks exported into [oe417_combined_2020_2025.xlsx](oe417_combined_2020_2025.xlsx).

---

## 1. Dataset Scope & Schema Drift

- **Raw records loaded:** `2,556` filings across 2020–2025 (after stripping two trailing `"End of report"` footer lines in 2024 and 2025).
- **Cleaned records:** `2,440` filings (`95.46%` retained; `598` Major incidents = `24.51%`), after dropping `32` (`1.25%`) August 2023 rows with blank `Date Event Began` (`13` major by customers/MW; `2023` major rate shifts from `20.45%` without August to `22.35%` if included) and `84` (`3.29%`) exact duplicate rows.
- **2024–2025 Schema Drift:** Starting in 2024, DOE shifted header rows from row 1 (`.xls`) to row 4 (`.xlsx`), dropped the `NERC Region` column (`987` rows missing in 2024–2025 plus `9` in 2023; `996` cleaned filings imputed from US State at `93.21%` NERC / `96.74%` interconnection accuracy on 2020–2023), and largely replaced explicit `0` values with `"Unknown"` (customers missing/unknown jumped from `9.7%–20.4%` in 2020–2023 to `64.8%` in 2024 and `38.0%` in 2025).

---

## 2. Numeric & Outlier Profiles

From [eda_variable_distributions.csv](eda_variable_distributions.csv) across the `2,440` cleaned rows:

| Variable | Valid Rows | Median | p95 | Max | Skewness | Key Observation |
|---|---:|---:|---:|---:|---:|---|
| `cust_num` | `1,717` (`29.6%` missing/unknown) | `0` | `205,724` | `50,000,000` | `40.56` | Extreme right skew + SD `50M` entry typo; `999` zeros |
| `mw_num` | `1,319` (`45.9%` missing/unknown) | `0` | `1,000` | `160,000` | `23.44` | Extreme right skew + two VA `160k MW` typos; `801` zeros |
| `duration_hours` | `1,886` (`22.7%` missing) | `1.70h` | `65.82h` | `1,464.0h` | `19.73` | Post-event (excluded from `X`); one `-0.017h` AZ timestamp typo |
| `num_states` | `2,440` | `1` | `3` | `10` | `4.20` | `13.8%` (`337`) of filings span multiple states |
| `num_event_types` | `2,440` | `1` | `2` | `4` | `2.87` | Captures multi-cause filings at `t0` |
| `day_of_week` | `2,440` | `2` (`Wed`) | `6` | `6` | `0.29` | Report-time calendar feature (`19.1%` weekend) |

**Why outliers are flagged, not removed:** Extreme grid blackouts genuinely span orders of magnitude, and obvious raw entry typos (`50,000,000` customers, `160,000 MW`) exceed DOE's binary Major cutoffs (`>= 50,000` customers or `>= 300 MW`) anyway. Removing heavy-tail storms would discard real target events.

---

## 3. Visualizations & Plain-Language Takeaways

### Numeric Outliers & Feature Distributions
- [Numeric Variable Boxplots (cust_num, mw_num, duration_hours, single-filing t0 counts)](../plots/eda_numeric_boxplots.png)
- [Report-Time Feature & Target Distributions](../plots/eda_variable_distributions.png)
- **What this shows:** Weather (`27.79%` of filings, `74.78%` Major rate) dominates high-impact blackouts, whereas physical vandalism (`23.32%` of filings, `1.93%` Major) and suspicious activity (`9.63%`, `1.70%` Major) occur frequently with very low Major rates. Statewide/regional filings carry a `37.25%` Major rate versus `16.82%` for county-level filings.

### Monthly & Yearly Temporal Patterns
- [Monthly Outage Filings Time Series (2020–2025)](../plots/eda_monthly_timeseries_2020_2025.png)
- [Annual Filing Volume & Major Rate (2020–2025)](../plots/yearly_volume_and_major_rate.png)
- **What this shows:** Seasonal storm waves drive multi-utility spikes (e.g., August 2020 hurricane/derecho activity and February 2021 winter storms). Meanwhile, annual Major rates shifted from `37.4%` (`2020`) and `29.1%` (`2021`) down to `20.5%–21.5%` (`2022–2024`) and `19.7%` (`2025`), driven both by rising non-weather security filings (`2022–2024`) and increased `"Unknown"` impact entries in `2024–2025`. August 2023 shows zero cleaned filings because DOE left start dates blank on all 32 August 2023 records.

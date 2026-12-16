"""
Combined 6-Year Excel Workbook & Variable-Level Distribution EDA (2020-2025).

Purpose:
    1. Combine all 6 annual DOE Form OE-417 workbooks (2020-2025) into a single
       standardized Excel file (`oe417_combined_2020_2025.xlsx`) with raw,
       cleaned, and statistical summary sheets for transparent inspection.
    2. Compute full descriptive statistics (count, missing, zeros, min, Q25,
       median, mean, Q75, P95, max, std, skewness) for every numeric variable
       and frequency distributions for all categorical variables, plus monthly
       time-series counts across 2020-2025.

Why this script exists:
    DOE changed Excel layouts and column names in 2024 (`.xls` -> `.xlsx`,
    header row 1 -> row 4, dropping `NERC Region`). Merging all 6 years into
    one standardized workbook plus variable-level min/max/quantile summaries
    makes extreme outliers (`50M` customers, `160k MW`, `-0.017h` duration) and
    heavy-tailed skew immediately auditable before modeling.
"""

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from code.preprocessing.eda_oe417 import load_yearly_raw_tables
from code.utils.config_loader import load_config
from code.utils.io_helpers import save_csv, save_excel_sheets
from code.utils.logger import get_logger


def _summarize_numeric_series(name: str, s: pd.Series, note: str = "") -> dict[str, Any]:
    """Compute min, max, quantiles, missingness, zeros, and skew for one numeric variable."""
    vals = pd.to_numeric(s, errors="coerce")
    non_null = vals.dropna()
    n_total = len(vals)
    n_valid = len(non_null)
    if n_valid == 0:
        return {
            "variable": name,
            "count_total": n_total,
            "count_valid": 0,
            "missing_count": n_total,
            "missing_pct": 100.0,
            "zero_count": 0,
            "min": np.nan,
            "p25": np.nan,
            "median": np.nan,
            "mean": np.nan,
            "p75": np.nan,
            "p95": np.nan,
            "max": np.nan,
            "std": np.nan,
            "skewness": np.nan,
            "notes": note,
        }
    return {
        "variable": name,
        "count_total": n_total,
        "count_valid": n_valid,
        "missing_count": int(vals.isna().sum()),
        "missing_pct": round(100.0 * vals.isna().mean(), 2),
        "zero_count": int((non_null == 0).sum()),
        "min": round(float(non_null.min()), 4),
        "p25": round(float(non_null.quantile(0.25)), 4),
        "median": round(float(non_null.median()), 4),
        "mean": round(float(non_null.mean()), 4),
        "p75": round(float(non_null.quantile(0.75)), 4),
        "p95": round(float(non_null.quantile(0.95)), 4),
        "max": round(float(non_null.max()), 4),
        "std": round(float(non_null.std(ddof=1)) if n_valid > 1 else 0.0, 4),
        "skewness": round(float(non_null.skew()) if n_valid > 2 else 0.0, 4),
        "notes": note,
    }


def export_combined_eda(cfg: dict[str, Any]) -> dict[str, Any]:
    """Export unified 6-year Excel workbook and variable-level distribution/time-series tables."""
    logger = get_logger("export_combined_eda", cfg)
    summary_dir: Path = cfg["_resolved_paths"]["summary_dir"]
    eda_cfg = cfg["eda"]
    clean_cfg = cfg["cleaning"]
    feat_cfg = cfg["features"]
    target_col = str(cfg["target"]["target_col"])

    raw_df, _ = load_yearly_raw_tables(cfg, logger)
    cleaned_df = pd.read_csv(summary_dir / clean_cfg["cleaned_dataset_file"])
    feat_df = pd.read_csv(summary_dir / feat_cfg["feature_matrix_file"])

    cleaned_df["start_dt"] = pd.to_datetime(cleaned_df["start_dt"])
    feat_df["start_dt"] = pd.to_datetime(feat_df["start_dt"])

    # Merge key numeric audit columns (cust_num, mw_num, duration_hours) for complete variable EDA
    merged_df = feat_df.merge(
        cleaned_df[["incident_id", "cust_num", "mw_num", "duration_hours", "cust_stat", "mw_stat"]],
        on="incident_id",
        how="left",
    )

    # 1. Numeric variable distribution summary (raw impacts + engineered t0 features)
    num_specs: list[tuple[str, pd.Series, str]] = [
        ("cust_num (raw numeric)", merged_df["cust_num"], "Includes 50,000,000 SD typo; Unknown/blank kept NaN"),
        ("mw_num (raw numeric)", merged_df["mw_num"], "Includes two 160,000 MW VA typos; Unknown/blank kept NaN"),
        ("duration_hours (post-event)", merged_df["duration_hours"], "Includes one -0.017h AZ typo; excluded from X (leaky)"),
    ]
    for col in feat_cfg["numeric_features"]:
        num_specs.append((col, merged_df[col], "Report-time (t0) model feature"))

    var_stats_df = pd.DataFrame([_summarize_numeric_series(n, s, note) for n, s, note in num_specs])
    save_csv(var_stats_df, summary_dir / eda_cfg["variable_stats_file"], logger=logger)

    # 2. Categorical distribution summary across all 6 years
    cat_rows: list[dict[str, Any]] = []
    cat_cols = ["source_year"] + list(feat_cfg["categorical_features"])
    for col in cat_cols:
        grp = (
            merged_df.groupby(col, dropna=False)[target_col]
            .agg(count="count", major_count="sum")
            .reset_index()
            .sort_values("count", ascending=False)
        )
        total = len(merged_df)
        for _, row in grp.iterrows():
            cnt = int(row["count"])
            maj = int(row["major_count"])
            cat_rows.append({
                "variable": col,
                "category": str(row[col]),
                "count": cnt,
                "pct_of_total": round(100.0 * cnt / total, 2),
                "major_count": maj,
                "major_rate_pct": round(100.0 * maj / cnt, 2) if cnt > 0 else 0.0,
            })
    cat_dist_df = pd.DataFrame(cat_rows)
    save_csv(cat_dist_df, summary_dir / eda_cfg["categorical_dist_file"], logger=logger)

    # 3. Monthly time-series summary (Jan 2020 - Dec 2025)
    ts_df = merged_df.copy()
    ts_df["year_month"] = ts_df["start_dt"].dt.to_period("M").astype(str)
    monthly_ts = (
        ts_df.groupby("year_month")
        .agg(
            total_filings=("incident_id", "count"),
            major_incidents=(target_col, "sum"),
            weather_filings=("has_weather", "sum"),
        )
        .reset_index()
        .sort_values("year_month")
    )
    monthly_ts["non_major_incidents"] = monthly_ts["total_filings"] - monthly_ts["major_incidents"]
    monthly_ts["major_rate_pct"] = (100.0 * monthly_ts["major_incidents"] / monthly_ts["total_filings"]).round(2)

    # 4. Save unified 6-year Excel workbook
    excel_path = summary_dir / eda_cfg["combined_excel_file"]
    save_excel_sheets(
        {
            "raw_combined_2020_2025": raw_df,
            "cleaned_2020_2025": cleaned_df,
            "numeric_variable_stats": var_stats_df,
            "categorical_distributions": cat_dist_df,
            "monthly_timeseries": monthly_ts,
        },
        excel_path,
        logger=logger,
    )

    # 5. Pipeline step summary CSV
    step_summary = pd.DataFrame([
        {"metric": "raw_combined_rows", "value": len(raw_df)},
        {"metric": "cleaned_combined_rows", "value": len(cleaned_df)},
        {"metric": "numeric_variables_profiled", "value": len(var_stats_df)},
        {"metric": "categorical_variables_profiled", "value": len(cat_cols)},
        {"metric": "monthly_timeseries_periods", "value": len(monthly_ts)},
        {"metric": "combined_excel_path", "value": str(excel_path.name)},
    ])
    save_csv(step_summary, summary_dir / eda_cfg["eda_summary_file"], logger=logger)
    logger.info("Exported 6-year combined Excel workbook and variable EDA stats (%d numeric, %d categorical).",
                len(var_stats_df), len(cat_cols))
    return {
        "excel_path": excel_path,
        "var_stats_df": var_stats_df,
        "cat_dist_df": cat_dist_df,
        "monthly_ts": monthly_ts,
    }


if __name__ == "__main__":
    configuration = load_config()
    export_combined_eda(configuration)

"""Exploratory Data Analysis (EDA) audit across DOE Form OE-417 annual Excel files."""

from pathlib import Path
import re
from typing import Any

import numpy as np
import pandas as pd

from code.preprocessing.download_oe417 import build_annual_filename
from code.utils.config_loader import load_config
from code.utils.io_helpers import read_excel_raw, save_csv
from code.utils.logger import get_logger


def detect_header_row(raw_df: pd.DataFrame, anchor_keywords: list[str], limit: int) -> int:
    """Locate the table header row index within the first `limit` rows."""
    max_rows = min(limit, len(raw_df))
    for idx in range(max_rows):
        row_text = " | ".join(str(v).strip().lower() for v in raw_df.iloc[idx].tolist() if pd.notna(v))
        if all(anchor in row_text for anchor in anchor_keywords):
            return idx
    raise ValueError(f"Could not detect header row matching {anchor_keywords} in top {limit} rows.")


def load_yearly_raw_tables(cfg: dict[str, Any], logger: Any) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load each configured year's workbook, normalize column names, and audit raw schemas."""
    ingest_cfg = cfg["data_ingestion"]
    eda_cfg = cfg["eda"]
    raw_dir: Path = cfg["_resolved_paths"]["raw_data_dir"]
    aliases: dict[str, str] = eda_cfg["column_aliases"]
    anchors = [k.lower() for k in eda_cfg["header_anchor_keywords"]]
    limit = int(eda_cfg["header_row_search_limit"])
    xlsx_start_year = int(ingest_cfg["xlsx_start_year"])

    frames: list[pd.DataFrame] = []
    yearly_audit: list[dict[str, Any]] = []

    # Read each year's Excel file twice: first top-N rows to locate dynamic header row (row 1 vs row 4), then the full sheet
    for year in ingest_cfg["years"]:
        yr = int(year)
        fname = build_annual_filename(yr, xlsx_start_year)
        fpath = raw_dir / fname
        preview = read_excel_raw(fpath, header=None, logger=logger)
        hdr_idx = detect_header_row(preview, anchors, limit)
        df = read_excel_raw(fpath, header=hdr_idx, logger=logger)
        raw_cols = [str(c).strip() for c in df.columns]
        df.columns = [aliases.get(c, c.lower().replace(" ", "_")) for c in raw_cols]

        # Drop trailing footer/summary or completely empty rows without masking missing date_began
        df = df.dropna(how="all").copy()
        if "event_month" in df.columns:
            df = df[df["event_month"].notna()].copy()
            # Drop DOE annual summary footer lines such as "End of report - 622 total incident(s) for 2024"
            is_footer = df["event_month"].astype(str).str.strip().str.lower().str.startswith("end of report")
            df = df[~is_footer].copy()
        elif "date_began" in df.columns:
            df = df[df["date_began"].notna()].copy()

        df["source_year"] = yr
        df["source_file"] = fname

        yearly_audit.append({
            "year": yr,
            "filename": fname,
            "header_row_idx": hdr_idx,
            "row_count": len(df),
            "col_count": len(raw_cols),
            "has_nerc_region": "nerc_region" in df.columns,
            "raw_columns": " | ".join(raw_cols),
        })
        frames.append(df)

    combined = pd.concat(frames, ignore_index=True)
    return combined, pd.DataFrame(yearly_audit)


def parse_numeric_field(series: pd.Series, unknown_tokens: set[str]) -> tuple[pd.Series, pd.Series]:
    """Parse numeric impact columns (handling commas/unknown strings) and return values + raw categories."""
    # Separate valid numbers from "Unknown"/blank strings and unparseable text
    raw_str = series.astype(str).str.strip().str.replace("\xa0", " ", regex=False)
    low = raw_str.str.lower()
    is_missing_token = series.isna() | low.isin(unknown_tokens)

    cleaned = raw_str.str.replace(",", "", regex=False)
    numeric = pd.to_numeric(cleaned, errors="coerce")

    status = pd.Series("numeric", index=series.index)
    status[is_missing_token] = "missing_or_unknown"
    status[~is_missing_token & numeric.isna()] = "unparseable_text"
    return numeric, status


def combine_datetime(date_col: pd.Series, time_col: pd.Series, unknown_tokens: set[str]) -> pd.Series:
    """Combine split date + time columns safely into pandas Timestamps."""
    d_str = date_col.astype(str).str.strip()
    t_str = time_col.astype(str).str.strip()
    d_valid = ~date_col.isna() & ~d_str.str.lower().isin(unknown_tokens)
    t_valid = ~time_col.isna() & ~t_str.str.lower().isin(unknown_tokens)

    combined_str = pd.Series(pd.NA, index=date_col.index, dtype="object")
    both = d_valid & t_valid
    date_only = d_valid & ~t_valid

    # Handle Excel-parsed datetime/time string formats cleanly
    d_part = d_str.str.split(" ").str[0]
    combined_str[both] = d_part[both] + " " + t_str[both]
    combined_str[date_only] = d_part[date_only]

    return pd.to_datetime(combined_str, errors="coerce", format="mixed")


def run_eda(cfg: dict[str, Any]) -> None:
    """Execute EDA audit and save summary CSV tables to outputs/summary/."""
    logger = get_logger("eda_oe417", cfg)
    eda_cfg = cfg["eda"]
    summary_dir: Path = cfg["_resolved_paths"]["summary_dir"]
    unknown_tokens = {str(t).lower() for t in eda_cfg["unknown_tokens"]}

    # 1. Load all annual workbooks and export schema audit (columns/header rows per year)
    df, yearly_df = load_yearly_raw_tables(cfg, logger)
    save_csv(yearly_df, summary_dir / eda_cfg["yearly_audit_file"], logger=logger)

    # 2. Parse customer counts, MW losses, timestamps, and post-event duration for audit statistics
    cust_num, cust_stat = parse_numeric_field(df["customers_affected"], unknown_tokens)
    mw_num, mw_stat = parse_numeric_field(df["demand_loss_mw"], unknown_tokens)
    df["cust_num"] = cust_num
    df["cust_stat"] = cust_stat
    df["mw_num"] = mw_num
    df["mw_stat"] = mw_stat

    df["start_dt"] = combine_datetime(df["date_began"], df["time_began"], unknown_tokens)
    df["end_dt"] = combine_datetime(df["date_restored"], df["time_restored"], unknown_tokens)
    df["duration_hours"] = (df["end_dt"] - df["start_dt"]).dt.total_seconds() / 3600.0

    # Year-by-year zero, missingness & distribution audit
    ym_rows: list[dict[str, Any]] = []
    for yr, grp in df.groupby("source_year"):
        n = len(grp)
        both_zero = ((grp["cust_num"] == 0) & (grp["mw_num"] == 0)).sum()
        cust_gt0 = (grp["cust_num"] > 0).sum()
        mw_gt0 = (grp["mw_num"] > 0).sum()
        cust_miss = (grp["cust_stat"] != "numeric").sum()
        mw_miss = (grp["mw_stat"] != "numeric").sum()
        start_ok = grp["start_dt"].notna().sum()
        end_ok = grp["end_dt"].notna().sum()
        neg_dur = (grp["duration_hours"] < 0).sum()
        valid_dur = grp["duration_hours"][(grp["duration_hours"] >= 0) & grp["duration_hours"].notna()]

        ym_rows.append({
            "year": yr,
            "n_records": n,
            "cust_missing_or_text": int(cust_miss),
            "cust_missing_pct": round(100 * cust_miss / n, 1),
            "mw_missing_or_text": int(mw_miss),
            "mw_missing_pct": round(100 * mw_miss / n, 1),
            "both_zero_count": int(both_zero),
            "both_zero_pct": round(100 * both_zero / n, 1),
            "cust_gt0_count": int(cust_gt0),
            "mw_gt0_count": int(mw_gt0),
            "start_dt_parsed": int(start_ok),
            "end_dt_parsed": int(end_ok),
            "end_dt_missing_pct": round(100 * (n - end_ok) / n, 1),
            "neg_duration_count": int(neg_dur),
            "cust_p90": float(grp["cust_num"].quantile(0.90)) if grp["cust_num"].notna().any() else np.nan,
            "cust_max": float(grp["cust_num"].max()) if grp["cust_num"].notna().any() else np.nan,
            "mw_p90": float(grp["mw_num"].quantile(0.90)) if grp["mw_num"].notna().any() else np.nan,
            "mw_max": float(grp["mw_num"].max()) if grp["mw_num"].notna().any() else np.nan,
            "dur_hr_median": round(float(valid_dur.median()), 2) if len(valid_dur) else np.nan,
            "dur_hr_p90": round(float(valid_dur.quantile(0.90)), 2) if len(valid_dur) else np.nan,
        })
    ym_df = pd.DataFrame(ym_rows)
    save_csv(ym_df, summary_dir / eda_cfg["zero_and_missing_file"], logger=logger)

    # Categorical audit (top messy values for event_type and nerc_region)
    cat_rows: list[dict[str, Any]] = []
    for col in ["event_type", "nerc_region"]:
        if col in df.columns:
            vc = df[col].fillna("<NA>").astype(str).value_counts()
            for val, cnt in vc.items():
                cat_rows.append({"column": col, "raw_value": val, "count": int(cnt)})
    cat_df = pd.DataFrame(cat_rows)
    save_csv(cat_df, summary_dir / eda_cfg["categorical_audit_file"], logger=logger)

    # Leakage scan inside alert_criteria
    leak_rows: list[dict[str, Any]] = []
    alert_series = df["alert_criteria"].fillna("").astype(str)
    for kw in eda_cfg["leakage_scan_keywords"]:
        mask = alert_series.str.contains(re.escape(kw), case=False, regex=True)
        examples = alert_series[mask].head(2).tolist()
        leak_rows.append({
            "keyword": kw,
            "hit_count": int(mask.sum()),
            "hit_pct": round(100 * mask.sum() / len(df), 2),
            "sample_text": " || ".join(e[:120] for e in examples),
        })
    leak_df = pd.DataFrame(leak_rows)
    save_csv(leak_df, summary_dir / eda_cfg["leakage_scan_file"], logger=logger)

    # Overall summary sheet
    total = len(df)
    summary_rows = [
        {"metric": "total_records", "value": total},
        {"metric": "years_loaded", "value": f"{df['source_year'].min()}-{df['source_year'].max()}"},
        {"metric": "unique_raw_event_types", "value": df["event_type"].nunique(dropna=True)},
        {"metric": "unique_raw_nerc_regions", "value": df["nerc_region"].nunique(dropna=True) if "nerc_region" in df.columns else 0},
        {"metric": "nerc_region_missing_total", "value": int(df["nerc_region"].isna().sum()) if "nerc_region" in df.columns else total},
        {"metric": "cust_missing_or_unknown_total", "value": int((df["cust_stat"] != "numeric").sum())},
        {"metric": "cust_unparseable_text_total", "value": int((df["cust_stat"] == "unparseable_text").sum())},
        {"metric": "mw_missing_or_unknown_total", "value": int((df["mw_stat"] != "numeric").sum())},
        {"metric": "mw_unparseable_text_total", "value": int((df["mw_stat"] == "unparseable_text").sum())},
        {"metric": "both_cust_and_mw_zero_total", "value": int(((df["cust_num"] == 0) & (df["mw_num"] == 0)).sum())},
        {"metric": "restoration_dt_missing_total", "value": int(df["end_dt"].isna().sum())},
        {"metric": "negative_duration_total", "value": int((df["duration_hours"] < 0).sum())},
        {"metric": "unique_alert_criteria_texts", "value": int(alert_series.nunique())},
        {"metric": "cust_gt_50k_count", "value": int((df["cust_num"] >= 50_000).sum())},
        {"metric": "mw_gt_300_count", "value": int((df["mw_num"] >= 300).sum())},
        {"metric": "dur_gt_24h_count", "value": int((df["duration_hours"] >= 24).sum())},
    ]
    summary_df = pd.DataFrame(summary_rows)
    save_csv(summary_df, summary_dir / eda_cfg["output_summary_file"], logger=logger)
    logger.info("EDA complete across %d total records.", total)


if __name__ == "__main__":
    configuration = load_config()
    run_eda(configuration)

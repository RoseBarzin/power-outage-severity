"""
Report-Time (t0) Feature Engineering & Validation for DOE Form OE-417.

Purpose:
    Transform the cleaned DOE OE-417 incident table into a strictly causal,
    report-time (`t0`) feature matrix ready for temporal modeling.

Why key design choices were made:
    1. Strictly single-filing report-time (`t0`) scope: Prior US/regional
       incident counts computed from `start_dt` were deliberately omitted from
       `X` because DOE annual summaries expose event-start timestamps rather than
       utility submission timestamps, so cross-filing counts could mismatch
       real-time arrival order. (`compute_strict_prior_counts` remains available
       for systems that ingest immutable submission timestamps.)
    2. Simplified calendar features (`season` + `time_of_day` bucket):
       A 2020-2024 cluster-CV ablation showed that 6 redundant cyclical/raw
       columns (`start_month`, `month_sin/cos`, `start_hour`, `hour_sin/cos`)
       increased overfitting on ~2,059 training rows and lowered CV PR-AUC for
       linear and random forest models (XGBoost was essentially tied). Replacing them with config-driven `time_of_day`
       buckets + `season` improves generalization and resists over-modeling.
    3. Storm-cluster grouping (`storm_cluster_id`): Consecutive filings within
       `storm_cluster_gap_hours` (48h) share one cluster ID so multi-day storms
       stay together inside CV folds (never split across train and validation).
    4. Leakage & schema guards: Explicitly asserts that post-event columns
       (restoration times, customer/MW outcomes, `alert_criteria`) are excluded
       and validates numeric bounds and allowed categories from `config.yaml`.
"""

import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from code.utils.config_loader import load_config
from code.utils.io_helpers import save_csv
from code.utils.logger import get_logger


def _nth_weekday(year: int, month: int, weekday: int, n: int) -> datetime.date:
    """Return the date of the nth weekday (0=Mon..6=Sun) in a given month/year."""
    first = datetime.date(year, month, 1)
    offset = (weekday - first.weekday()) % 7
    return first + datetime.timedelta(days=offset + (n - 1) * 7)


def _last_weekday(year: int, month: int, weekday: int) -> datetime.date:
    """Return the date of the last weekday in a given month/year."""
    next_month = datetime.date(year + (month // 12), (month % 12) + 1, 1)
    last_day = next_month - datetime.timedelta(days=1)
    offset = (last_day.weekday() - weekday) % 7
    return last_day - datetime.timedelta(days=offset)


def get_us_federal_holidays(year: int) -> set[datetime.date]:
    """Return standard and observed U.S. federal holidays for a calendar year."""
    fixed = [
        datetime.date(year, 1, 1),
        datetime.date(year, 6, 19),
        datetime.date(year, 7, 4),
        datetime.date(year, 11, 11),
        datetime.date(year, 12, 25),
    ]
    holidays: set[datetime.date] = set()
    for d in fixed:
        holidays.add(d)
        if d.weekday() == 5:
            holidays.add(d - datetime.timedelta(days=1))
        elif d.weekday() == 6:
            holidays.add(d + datetime.timedelta(days=1))

    holidays.add(_nth_weekday(year, 1, 0, 3))    # MLK Day
    holidays.add(_nth_weekday(year, 2, 0, 3))    # Presidents' Day
    holidays.add(_last_weekday(year, 5, 0))      # Memorial Day
    holidays.add(_nth_weekday(year, 9, 0, 1))    # Labor Day
    holidays.add(_nth_weekday(year, 10, 0, 2))   # Columbus Day
    holidays.add(_nth_weekday(year, 11, 3, 4))   # Thanksgiving
    return holidays


def month_to_season(month: int) -> str:
    """Map calendar month (1..12) to meteorological season."""
    if month in (12, 1, 2):
        return "winter"
    if month in (3, 4, 5):
        return "spring"
    if month in (6, 7, 8):
        return "summer"
    return "fall"


def hour_to_time_of_day(hour: int, bins_cfg: list[dict[str, Any]]) -> str:
    """Map hour-of-day (0..23) to a configured time_of_day bucket name."""
    for bucket in bins_cfg:
        if int(bucket["start_hour"]) <= hour < int(bucket["end_hour"]):
            return str(bucket["name"])
    raise ValueError(f"Hour {hour} did not match any configured time_of_day_bins: {bins_cfg}")


def compute_strict_prior_counts(
    timestamps: pd.Series,
    groups: pd.Series,
    window_hours: int,
    by_group: bool = False,
) -> np.ndarray:
    """Count events strictly BEFORE each event's timestamp (`t_j < t_i`) within `window_hours`."""
    # Convert pandas datetime64 (any unit: s/us/ns) explicitly to nanosecond integers for cross-version safety
    ns = timestamps.to_numpy().astype("datetime64[ns]").astype("int64")
    grp_vals = groups.astype(str).to_numpy()
    win_ns = int(window_hours) * 3600 * 1_000_000_000
    counts = np.zeros(len(ns), dtype=int)

    for idx in range(len(ns)):
        t_cur = ns[idx]
        low = t_cur - win_ns
        # side="left" at t_cur guarantees strict < t_cur, excluding identical timestamps
        left = np.searchsorted(ns, low, side="left")
        right = np.searchsorted(ns, t_cur, side="left")
        if not by_group:
            counts[idx] = max(0, right - left)
        elif right > left:
            g_cur = grp_vals[idx]
            counts[idx] = int(np.sum(grp_vals[left:right] == g_cur))
    return counts


def assign_storm_clusters(timestamps: pd.Series, gap_hours: int) -> np.ndarray:
    """Assign sequential cluster IDs grouping outages separated by <= `gap_hours`."""
    if len(timestamps) == 0:
        return np.array([], dtype=int)
    # Start a new storm cluster ID whenever the gap between consecutive events exceeds `gap_hours`
    ts_hours = timestamps.to_numpy().astype("datetime64[ns]").astype("int64") / (3600.0 * 1e9)
    clusters = np.zeros(len(ts_hours), dtype=int)
    cluster_id = 1
    clusters[0] = cluster_id
    for idx in range(1, len(ts_hours)):
        if (ts_hours[idx] - ts_hours[idx - 1]) > gap_hours:
            cluster_id += 1
        clusters[idx] = cluster_id
    return clusters


def assert_no_leaky_features(feature_cols: list[str], forbidden: list[str]) -> None:
    """Raise AssertionError if any forbidden post-event/outcome column appears in features."""
    forbidden_set = {c.lower() for c in forbidden}
    leaks = [c for c in feature_cols if c.lower() in forbidden_set]
    if leaks:
        raise AssertionError(f"Leakage guard triggered! Forbidden columns present in features: {leaks}")


def validate_feature_matrix(df: pd.DataFrame, cfg: dict[str, Any]) -> None:
    """Validate feature schema, numeric bounds, and allowed categories against config.yaml."""
    feat_cfg = cfg["features"]
    val_cfg = cfg.get("validation", {})
    feature_cols = list(feat_cfg["numeric_features"]) + list(feat_cfg["categorical_features"])

    # 1. Fail fast if any post-event/leaky column appears anywhere in the dataframe
    assert_no_leaky_features(list(df.columns), feat_cfg["forbidden_leaky_columns"])

    # 2. Enforce zero missingness on required report-time features
    missing_cols = [c for c in feature_cols if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Feature matrix missing required columns: {missing_cols}")

    if df[feature_cols].isna().any().any():
        bad_cols = df[feature_cols].columns[df[feature_cols].isna().any()].tolist()
        raise ValueError(f"Feature matrix contains missing values in columns: {bad_cols}")

    # 3. Validate numeric ranges and category vocabularies defined in config.yaml
    for col, bounds in val_cfg.get("numeric_bounds", {}).items():
        if col in df.columns:
            lo, hi = float(bounds[0]), float(bounds[1])
            bad = df[(df[col] < lo) | (df[col] > hi)]
            if len(bad) > 0:
                raise ValueError(f"Column `{col}` violates bounds [{lo}, {hi}] on {len(bad)} rows.")

    for col, allowed in val_cfg.get("allowed_categories", {}).items():
        if col in df.columns:
            unexpected = set(df[col].astype(str).unique()) - {str(v) for v in allowed}
            if unexpected:
                raise ValueError(f"Column `{col}` contains unexpected categories: {sorted(unexpected)}")


def build_feature_matrix(cfg: dict[str, Any], cleaned_df: pd.DataFrame | None = None) -> pd.DataFrame:
    """Create t0 report-time feature matrix paired with metadata and target column."""
    logger = get_logger("engineer_features", cfg)
    summary_dir: Path = cfg["_resolved_paths"]["summary_dir"]
    clean_cfg = cfg["cleaning"]
    feat_cfg = cfg["features"]
    target_col = str(cfg["target"]["target_col"])

    if cleaned_df is None:
        cleaned_path = summary_dir / clean_cfg["cleaned_dataset_file"]
        cleaned_df = pd.read_csv(cleaned_path)

    df = cleaned_df.copy()
    df["start_dt"] = pd.to_datetime(df["start_dt"])
    df = df.sort_values(["start_dt", "incident_id"]).reset_index(drop=True)

    # 1. Coarse, low-variance temporal features strictly from report start_dt
    start_month = df["start_dt"].dt.month.astype(int)
    start_hour = df["start_dt"].dt.hour.astype(int)
    df["day_of_week"] = df["start_dt"].dt.dayofweek.astype(int)
    df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)
    df["season"] = start_month.apply(month_to_season)
    df["time_of_day"] = start_hour.apply(lambda h: hour_to_time_of_day(h, feat_cfg["time_of_day_bins"]))

    holiday_cache: dict[int, set[datetime.date]] = {}
    dates = df["start_dt"].dt.date
    is_hol = []
    for d in dates:
        if d.year not in holiday_cache:
            holiday_cache[d.year] = get_us_federal_holidays(d.year)
        is_hol.append(int(d in holiday_cache[d.year]))
    df["is_us_holiday"] = is_hol

    # 2. Multi-day storm clustering ID for CV integrity (metadata only, never a model feature)
    df["storm_cluster_id"] = assign_storm_clusters(df["start_dt"], int(feat_cfg["storm_cluster_gap_hours"]))

    feature_cols = list(feat_cfg["numeric_features"]) + list(feat_cfg["categorical_features"])
    assert_no_leaky_features(feature_cols, feat_cfg["forbidden_leaky_columns"])

    meta_cols = [
        "incident_id",
        "source_year",
        "start_dt",
        "storm_cluster_id",
        "primary_state",
        "event_type_clean",
        "flag_cust_outlier",
        "flag_mw_outlier",
        "flag_neg_duration",
        "flag_same_day_state",
        target_col,
    ]
    out_df = df[meta_cols + feature_cols].copy()
    validate_feature_matrix(out_df, cfg)

    summary_rows = [
        {"metric": "total_feature_rows", "value": len(out_df)},
        {"metric": "num_numeric_features", "value": len(feat_cfg["numeric_features"])},
        {"metric": "num_categorical_features", "value": len(feat_cfg["categorical_features"])},
        {"metric": "unique_storm_clusters_48h", "value": int(out_df["storm_cluster_id"].nunique())},
        {"metric": "major_positive_total", "value": int(out_df[target_col].sum())},
        {"metric": "major_positive_pct", "value": round(100.0 * out_df[target_col].mean(), 2)},
        {"metric": "leaky_columns_blocked", "value": len(feat_cfg["forbidden_leaky_columns"])},
    ]
    save_csv(pd.DataFrame(summary_rows), summary_dir / feat_cfg["feature_summary_file"], logger=logger)
    save_csv(out_df, summary_dir / feat_cfg["feature_matrix_file"], logger=logger)
    logger.info(
        "Built causal t0 feature matrix (%d rows, %d features, 0 missing).",
        len(out_df),
        len(feature_cols),
    )
    return out_df


if __name__ == "__main__":
    configuration = load_config()
    build_feature_matrix(configuration)

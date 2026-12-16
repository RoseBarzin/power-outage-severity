"""Automated tests for DOE OE-417 cleaning, schema validation, causal features, and leakage guard."""

import numpy as np
import pandas as pd
import pytest

from code.modeling.metrics import compute_pr_auc
from code.preprocessing.clean_and_validate import (
    normalize_nerc_region,
    parse_area_metadata,
    parse_event_type_features,
    validate_cleaned_schema,
)
from code.preprocessing.engineer_features import (
    assert_no_leaky_features,
    assign_storm_clusters,
    compute_strict_prior_counts,
)
from code.utils.config_loader import load_config


@pytest.fixture(scope="module")
def cfg():
    return load_config()


def test_area_parsing_handles_old_and_2024_formats(cfg):
    clean_cfg = cfg["cleaning"]
    old_fmt = parse_area_metadata(
        "California: Alameda County;",
        clean_cfg["state_to_nerc"],
        clean_cfg["utility_area_aliases"],
    )
    assert old_fmt["primary_state"] == "California"
    assert old_fmt["inferred_nerc"] == "WECC"
    assert old_fmt["has_county_detail"] == 1

    new_fmt = parse_area_metadata(
        "MeadeCounty, SouthDakota",
        clean_cfg["state_to_nerc"],
        clean_cfg["utility_area_aliases"],
    )
    assert new_fmt["primary_state"] == "South Dakota"
    assert new_fmt["inferred_nerc"] == "MRO"

    pr_fmt = parse_area_metadata(
        "LUMA Energy",
        clean_cfg["state_to_nerc"],
        clean_cfg["utility_area_aliases"],
    )
    assert pr_fmt["is_puerto_rico"] == 1
    assert pr_fmt["inferred_nerc"] == "PR"


def test_event_type_normalization_cleans_typos_and_comments(cfg):
    clean_cfg = cfg["cleaning"]
    res = parse_event_type_features(
        "Sever Weather; Transmisison Interruption; Additional Information/Comments (limit 250 characters):",
        clean_cfg["event_type_patterns"],
        clean_cfg["primary_event_priority"],
    )
    assert res["has_weather"] == 1
    assert res["has_transmission"] == 1
    assert res["has_comments_suffix"] == 1
    assert res["primary_event_type"] == "weather"


def test_nerc_imputation_flag_when_missing(cfg):
    clean_cfg = cfg["cleaning"]
    nerc, inter, imp = normalize_nerc_region(
        None,
        "SERC",
        clean_cfg["nerc_canonical_aliases"],
        clean_cfg["nerc_to_interconnection"],
    )
    assert nerc == "SERC"
    assert inter == "Eastern"
    assert imp == 1

    # MPCC is a DOE typo for NPCC (ConEd NY), not MRO
    nerc_mpcc, inter_mpcc, imp_mpcc = normalize_nerc_region(
        "MPCC",
        "NPCC",
        clean_cfg["nerc_canonical_aliases"],
        clean_cfg["nerc_to_interconnection"],
    )
    assert nerc_mpcc == "NPCC"
    assert inter_mpcc == "Eastern"
    assert imp_mpcc == 0


def test_strict_prior_counts_do_not_leak_future_or_same_timestamp():
    ts = pd.Series(pd.to_datetime([
        "2024-01-01 10:00:00",
        "2024-01-01 10:00:00",  # identical timestamp must NOT leak into first or second
        "2024-01-01 12:00:00",  # sees both 10:00 events
        "2024-01-03 12:00:00",  # > 24h after 10:00/12:00
    ]))
    grps = pd.Series(["Eastern", "Eastern", "Eastern", "Eastern"])
    c24 = compute_strict_prior_counts(ts, grps, window_hours=24, by_group=False)
    assert list(c24) == [0, 0, 2, 0]

    # Mutating future timestamps must not affect earlier rows
    ts_future_mod = pd.Series(pd.to_datetime([
        "2024-01-01 10:00:00",
        "2024-01-01 10:00:00",
        "2024-01-01 12:00:00",
        "2024-01-01 12:05:00",
    ]))
    c24_mod = compute_strict_prior_counts(ts_future_mod, grps, window_hours=24, by_group=False)
    assert list(c24_mod[:3]) == list(c24[:3])


def test_leakage_guard_blocks_post_event_columns(cfg):
    feat_cfg = cfg["features"]
    feature_cols = list(feat_cfg["numeric_features"]) + list(feat_cfg["categorical_features"])
    assert_no_leaky_features(feature_cols, feat_cfg["forbidden_leaky_columns"])

    with pytest.raises(AssertionError):
        assert_no_leaky_features(feature_cols + ["alert_criteria"], feat_cfg["forbidden_leaky_columns"])

    with pytest.raises(AssertionError):
        assert_no_leaky_features(feature_cols + ["cust_num"], feat_cfg["forbidden_leaky_columns"])


def test_schema_validation_rejects_negative_impacts(cfg):
    bad_df = pd.DataFrame({
        "source_year": [2024],
        "start_dt": [pd.Timestamp("2024-01-01")],
        "primary_event_type": ["weather"],
        "primary_nerc_region": ["SERC"],
        "interconnection": ["Eastern"],
        "cust_num": [-5.0],
        "mw_num": [100.0],
        cfg["target"]["target_col"]: [0],
    })
    with pytest.raises(ValueError, match="Negative"):
        validate_cleaned_schema(bad_df, cfg)


def test_built_feature_matrix_has_zero_missing_and_no_leaks(cfg):
    matrix_path = cfg["_resolved_paths"]["summary_dir"] / cfg["features"]["feature_matrix_file"]
    if not matrix_path.exists():
        pytest.skip("Feature matrix not generated yet.")
    df = pd.read_csv(matrix_path)
    feat_cols = list(cfg["features"]["numeric_features"]) + list(cfg["features"]["categorical_features"])
    assert_no_leaky_features(list(df.columns), cfg["features"]["forbidden_leaky_columns"])
    assert not df[feat_cols].isna().any().any()
    assert set(df[cfg["target"]["target_col"]].unique()).issubset({0, 1})


@pytest.mark.parametrize("unit", ["s", "us", "ns"])
def test_time_windows_do_not_depend_on_datetime_resolution(unit):
    ts = pd.Series(pd.to_datetime(["2024-01-01", "2024-01-05"])).dt.as_unit(unit)
    counts = compute_strict_prior_counts(ts, pd.Series(["E", "E"]), window_hours=24)
    assert list(counts) == [0, 0]
    assert list(assign_storm_clusters(ts, gap_hours=48)) == [1, 2]


def test_pr_auc_of_constant_score_is_prevalence_in_any_row_order():
    y = np.array([1, 1, 0, 0, 0, 0, 0, 0])
    score = np.full(len(y), 0.3)
    assert compute_pr_auc(y, score) == pytest.approx(0.25)
    assert compute_pr_auc(y[::-1], score) == pytest.approx(0.25)


def test_raw_loader_excludes_end_of_report_footer_lines(cfg):
    from code.preprocessing.eda_oe417 import load_yearly_raw_tables
    from code.utils.logger import get_logger

    raw_df, _ = load_yearly_raw_tables(cfg, get_logger("test_footer", cfg))
    assert not raw_df["event_month"].astype(str).str.lower().str.startswith("end of report").any()
    assert len(raw_df) == 2556

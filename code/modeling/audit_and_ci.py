"""
Reproducible Audit Statistics, Bootstrap Confidence Intervals, and Assumption Checks.

Purpose:
    Compute and export every quantitative audit claim cited in the technical
    report so nothing relies on one-off ad-hoc scripts:
    1. Seeded row-bootstrap 95% confidence intervals (and paired differences)
       for 2025 PR-AUC across all models.
    2. Exact `Alert Criteria` `"50,000"` target-leakage match rates on raw and
       cleaned filings.
    3. Year-by-year audit of `"Unknown"` vs. `0` impact fields, restoration
       missingness, Major rates under alternative Unknown-dropping rules, and
       how many double-Unknown filings mention `"50,000"` in `Alert Criteria`.
    4. Exact check comparing each non-trivial model's thresholded 2025 calls
       against the rule `"flag every weather filing"`.
"""

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from code.modeling.metrics import (
    compute_brier_score,
    compute_pr_auc,
    compute_roc_auc,
    precision_recall_f1_at_threshold,
)
from code.modeling.models import LogisticRegressionL2Model, XGBoostNativeModel, extract_xgb_params
from code.modeling.train_and_evaluate import assign_stratified_group_folds
from code.preprocessing.eda_oe417 import load_yearly_raw_tables, parse_numeric_field
from code.utils.config_loader import load_config
from code.utils.io_helpers import save_csv
from code.utils.logger import get_logger


def compute_bootstrap_pr_auc_cis(
    pred_df: pd.DataFrame,
    cv_df: pd.DataFrame,
    n_bootstrap: int,
    alpha: float,
    seed: int,
) -> pd.DataFrame:
    """Compute seeded row-bootstrap 95% CIs and paired model differences on 2025 PR-AUC."""
    rng = np.random.default_rng(int(seed))
    y_true = pred_df["y_true"].to_numpy(dtype=int)
    n = len(y_true)
    models = [
        "baseline_prevalence",
        "baseline_event_type_rule",
        "logistic_regression",
        "shallow_xgboost",
        "random_forest",
    ]
    probs = {m: pred_df[f"prob_{m}"].to_numpy(dtype=float) for m in models}
    point = {m: compute_pr_auc(y_true, probs[m]) for m in models}

    champ_row = cv_df.sort_values(["cv_fold_pr_auc_mean", "brier_score"], ascending=[False, True]).iloc[0]
    champion = str(champ_row["model"])

    # 1. Sample 2,000 paired row-bootstrap replicates on 2025 holdout predictions
    boot_scores: dict[str, list[float]] = {m: [] for m in models}
    for _ in range(int(n_bootstrap)):
        idx = rng.integers(0, n, size=n)
        yb = y_true[idx]
        if yb.sum() == 0 or yb.sum() == n:
            continue
        for m in models:
            boot_scores[m].append(compute_pr_auc(yb, probs[m][idx]))

    lo_q = 100.0 * (alpha / 2.0)
    hi_q = 100.0 * (1.0 - alpha / 2.0)

    # 2. Aggregate percentile 95% CIs for each individual model's 2025 PR-AUC
    rows: list[dict[str, Any]] = []
    for m in models:
        arr = np.asarray(boot_scores[m], dtype=float)
        rows.append({
            "comparison": m,
            "kind": "model_2025_pr_auc",
            "is_champion": int(m == champion),
            "point_estimate": round(point[m], 4),
            "ci_low_95": round(float(np.percentile(arr, lo_q)), 4),
            "ci_high_95": round(float(np.percentile(arr, hi_q)), 4),
            "n_boot_valid": len(arr),
        })

    # Paired bootstrap differences against champion and rule baseline
    pair_specs = [
        (f"{champion}_minus_baseline_event_type_rule", champion, "baseline_event_type_rule"),
        (f"{champion}_minus_logistic_regression", champion, "logistic_regression"),
        ("random_forest_minus_shallow_xgboost", "random_forest", "shallow_xgboost"),
    ]
    for label, m_a, m_b in pair_specs:
        diff_arr = np.asarray(boot_scores[m_a], dtype=float) - np.asarray(boot_scores[m_b], dtype=float)
        rows.append({
            "comparison": label,
            "kind": "paired_diff_2025_pr_auc",
            "is_champion": 0,
            "point_estimate": round(point[m_a] - point[m_b], 4),
            "ci_low_95": round(float(np.percentile(diff_arr, lo_q)), 4),
            "ci_high_95": round(float(np.percentile(diff_arr, hi_q)), 4),
            "n_boot_valid": len(diff_arr),
        })

    return pd.DataFrame(rows)


def compute_alert_criteria_audit(cfg: dict[str, Any], raw_df: pd.DataFrame, cleaned_df: pd.DataFrame) -> pd.DataFrame:
    """Quantify how often Alert Criteria mentioning 50,000 exceeds >=50,000 customers."""
    unk_tokens = {str(t).lower() for t in cfg["eda"]["unknown_tokens"]}
    kw = str(cfg["evaluation"]["alert_50k_keyword"])
    cust_thresh = float(cfg["target"]["major_customers_threshold"])

    raw_work = raw_df.copy()
    raw_work["cust_num"], raw_work["cust_stat"] = parse_numeric_field(raw_work["customers_affected"], unk_tokens)

    # Quantify Alert Criteria leakage across both raw loaded rows and deduplicated clean rows
    rows: list[dict[str, Any]] = []
    for label, frame in [("raw_2020_2025", raw_work), ("cleaned_2020_2025", cleaned_df)]:
        has_kw = frame["alert_criteria"].astype(str).str.contains(kw, na=False)
        sub = frame[has_kw]
        num_sub = sub[sub["cust_stat"] == "numeric"]
        ge_50k_all = int((sub["cust_num"] >= cust_thresh).sum())
        ge_50k_num = int((num_sub["cust_num"] >= cust_thresh).sum())
        rows.append({
            "dataset_scope": label,
            "total_rows": len(frame),
            "rows_mentioning_50k": len(sub),
            "numeric_cust_among_mentions": len(num_sub),
            "unknown_cust_among_mentions": int((sub["cust_stat"] != "numeric").sum()),
            "cust_ge_50k_count": ge_50k_all,
            "pct_exceeding_50k_all_mentions": round(100.0 * ge_50k_all / len(sub), 2) if len(sub) else 0.0,
            "pct_exceeding_50k_numeric_mentions": round(100.0 * ge_50k_num / len(num_sub), 2) if len(num_sub) else 0.0,
        })
    return pd.DataFrame(rows)


def compute_unknown_assumption_audit(cfg: dict[str, Any], cleaned_df: pd.DataFrame) -> pd.DataFrame:
    """Audit Unknown vs. zero impact counts, restoration missingness, and drop-Unknown sensitivity."""
    target_col = str(cfg["target"]["target_col"])
    kw_50k = str(cfg["evaluation"]["alert_50k_keyword"])
    kw_300mw = str(cfg["evaluation"]["alert_300mw_keyword"])
    load_kws = [str(k).lower() for k in cfg["evaluation"]["alert_load_keywords"]]

    df = cleaned_df.copy()
    df["end_dt_parsed"] = pd.to_datetime(df["end_dt"], errors="coerce")

    # Evaluate Unknown vs. zero impact breakdown yearly and combined (2020-2025)
    rows: list[dict[str, Any]] = []
    groups = list(df.groupby("source_year")) + [("all_2020_2025", df)]
    for yr_label, sub in groups:
        # Compare double-Unknown non-major assumption against explicit numeric/zero counts
        both_unk = (sub["cust_stat"] != "numeric") & (sub["mw_stat"] != "numeric")
        any_unk_nonmaj = ((sub["cust_stat"] != "numeric") | (sub["mw_stat"] != "numeric")) & (sub[target_col] == 0)
        both_zero = (sub["cust_num"] == 0) & (sub["mw_num"] == 0)
        rest_miss = sub["end_dt_parsed"].isna()

        drop_both = sub[~both_unk]
        drop_any = sub[~any_unk_nonmaj]
        bu = sub[both_unk]
        alert_str = bu["alert_criteria"].astype(str)
        alert_low = alert_str.str.lower()
        has_50k = alert_str.str.contains(kw_50k, na=False) if len(bu) else pd.Series(dtype=bool)
        has_300mw = alert_str.str.contains(kw_300mw, na=False) if len(bu) else pd.Series(dtype=bool)
        bu_50k = int(has_50k.sum()) if len(bu) else 0
        bu_300mw = int(has_300mw.sum()) if len(bu) else 0
        bu_union = int((has_50k | has_300mw).sum()) if len(bu) else 0
        bu_load = int(alert_low.apply(lambda t: any(k in t for k in load_kws)).sum()) if len(bu) else 0
        bu_weather = int((bu["primary_event_type"] == "weather").sum()) if len(bu) else 0

        rows.append({
            "year": str(yr_label),
            "n_cleaned": len(sub),
            "restoration_missing_count": int(rest_miss.sum()),
            "restoration_missing_pct": round(100.0 * rest_miss.mean(), 2),
            "both_zero_count": int(both_zero.sum()),
            "both_zero_pct": round(100.0 * both_zero.mean(), 2),
            "both_unknown_count": int(both_unk.sum()),
            "both_unknown_pct": round(100.0 * both_unk.mean(), 2),
            "major_count": int(sub[target_col].sum()),
            "major_rate_all_pct": round(100.0 * sub[target_col].mean(), 2),
            "major_rate_drop_both_unknown_pct": round(100.0 * drop_both[target_col].mean(), 2) if len(drop_both) else 0.0,
            "major_rate_drop_any_unknown_nonmajor_pct": round(100.0 * drop_any[target_col].mean(), 2) if len(drop_any) else 0.0,
            "both_unknown_weather_count": bu_weather,
            "both_unknown_alert_50k_count": bu_50k,
            "both_unknown_alert_300mw_count": bu_300mw,
            "both_unknown_alert_major_union_count": bu_union,
            "both_unknown_alert_load_shed_count": bu_load,
        })
    return pd.DataFrame(rows)


def compute_time_feature_ablation(cfg: dict[str, Any], feat_df: pd.DataFrame) -> pd.DataFrame:
    """Reproduce the 2020-2024 storm-cluster CV ablation comparing calendar encodings."""
    split_cfg = cfg["split"]
    feat_cfg = cfg["features"]
    mod_cfg = cfg["modeling"]
    target_col = str(cfg["target"]["target_col"])
    n_folds = int(split_cfg["cluster_cv_folds"])
    seed = int(cfg["project"]["random_seed"])

    # 1. Build 2020-2024 development set with temporary cyclical/raw calendar columns for comparison
    dev = feat_df[feat_df["source_year"].isin([int(y) for y in split_cfg["train_years"]])].copy().reset_index(drop=True)
    dev["start_dt_parsed"] = pd.to_datetime(dev["start_dt"])
    dev["start_month"] = dev["start_dt_parsed"].dt.month.astype(float)
    dev["month_sin"] = np.sin(2.0 * np.pi * dev["start_month"] / 12.0)
    dev["month_cos"] = np.cos(2.0 * np.pi * dev["start_month"] / 12.0)
    dev["start_hour"] = dev["start_dt_parsed"].dt.hour.astype(float)
    dev["hour_sin"] = np.sin(2.0 * np.pi * dev["start_hour"] / 24.0)
    dev["hour_cos"] = np.cos(2.0 * np.pi * dev["start_hour"] / 24.0)

    y_dev = dev[target_col].to_numpy(dtype=int)
    folds = assign_stratified_group_folds(dev, str(split_cfg["group_col"]), target_col, n_folds)

    base_num = list(feat_cfg["numeric_features"])
    base_cat = list(feat_cfg["categorical_features"])
    cyc_cols = ["start_month", "month_sin", "month_cos", "start_hour", "hour_sin", "hour_cos"]

    variants = {
        "season_and_time_of_day": (base_num, base_cat),
        "raw_plus_cyclical_sincos": (base_num + cyc_cols, [c for c in base_cat if c != "time_of_day"]),
        "season_only_no_tod": (base_num, [c for c in base_cat if c != "time_of_day"]),
    }

    lr_cfg = mod_cfg["logistic_regression"]
    rf_cfg = mod_cfg["random_forest"]
    xgb_cfg = mod_cfg["shallow_xgboost"]
    rf_params = extract_xgb_params(rf_cfg)
    xgb_params = extract_xgb_params(xgb_cfg)

    # 2. Evaluate all three calendar feature variants across identical storm-cluster folds
    rows: list[dict[str, Any]] = []
    for var_name, (num_cols, cat_cols) in variants.items():
        builders = {
            "logistic_regression": lambda nc=num_cols, cc=cat_cols: LogisticRegressionL2Model(
                numeric_cols=nc,
                categorical_cols=cc,
                c_reg=float(lr_cfg["c_grid"][0]),
                max_iter=int(lr_cfg["max_iter"]),
                tol=float(lr_cfg["tol"]),
                platt_c=float(lr_cfg["platt_c"]),
            ),
            "random_forest": lambda nc=num_cols, cc=cat_cols: XGBoostNativeModel(
                model_name="random_forest",
                numeric_cols=nc,
                categorical_cols=cc,
                xgb_params=rf_params,
                num_boost_round=int(rf_cfg["num_boost_round"]),
                seed=seed,
                platt_c=float(rf_cfg["platt_c"]),
            ),
            "shallow_xgboost": lambda nc=num_cols, cc=cat_cols: XGBoostNativeModel(
                model_name="shallow_xgboost",
                numeric_cols=nc,
                categorical_cols=cc,
                xgb_params=xgb_params,
                num_boost_round=int(xgb_cfg["num_boost_round"]),
                seed=seed,
                platt_c=float(xgb_cfg["platt_c"]),
            ),
        }
        for model_name, builder in builders.items():
            fold_pr, fold_roc, fold_brier = [], [], []
            for f in range(n_folds):
                m = builder()
                m.fit(dev.iloc[folds != f], y_dev[folds != f])
                p = m.predict_raw_proba(dev.iloc[folds == f])
                fold_pr.append(compute_pr_auc(y_dev[folds == f], p))
                fold_roc.append(compute_roc_auc(y_dev[folds == f], p))
                fold_brier.append(compute_brier_score(y_dev[folds == f], p))
            rows.append({
                "feature_variant": var_name,
                "model": model_name,
                "num_raw_features": len(num_cols) + len(cat_cols),
                "cv_fold_pr_auc_mean": round(float(np.mean(fold_pr)), 4),
                "cv_fold_pr_auc_std": round(float(np.std(fold_pr)), 4),
                "cv_fold_roc_auc_mean": round(float(np.mean(fold_roc)), 4),
                "cv_fold_brier_mean": round(float(np.mean(fold_brier)), 4),
            })
    return pd.DataFrame(rows)


def compute_weather_rule_equivalence(pred_df: pd.DataFrame, feat_df: pd.DataFrame, cv_df: pd.DataFrame) -> pd.DataFrame:
    """Verify whether each non-trivial model's 2025 yes/no calls match 'flag every weather filing'."""
    merged = pred_df.merge(feat_df[["incident_id", "has_weather"]], on="incident_id", how="left")
    y_true = merged["y_true"].to_numpy(dtype=int)
    is_primary_weather = (merged["primary_event_type"] == "weather").to_numpy(dtype=int)
    is_has_weather = merged["has_weather"].to_numpy(dtype=int)

    thr_map = cv_df.set_index("model")["operating_threshold"].to_dict()
    rows: list[dict[str, Any]] = []
    for m in ["baseline_event_type_rule", "logistic_regression", "shallow_xgboost", "random_forest"]:
        thr = float(thr_map[m])
        y_pred = (merged[f"prob_{m}"].to_numpy(dtype=float) >= thr).astype(int)
        stats = precision_recall_f1_at_threshold(y_true, merged[f"prob_{m}"].to_numpy(dtype=float), thr)
        rows.append({
            "model": m,
            "operating_threshold": round(thr, 4),
            "predicted_positive_count": int(y_pred.sum()),
            "exact_match_primary_weather": bool((y_pred == is_primary_weather).all()),
            "exact_match_has_weather": bool((y_pred == is_has_weather).all()),
            "tp": stats["tp"],
            "fp": stats["fp"],
            "fn": stats["fn"],
            "tn": stats["tn"],
        })
    return pd.DataFrame(rows)


def run_audit_and_ci(cfg: dict[str, Any]) -> dict[str, pd.DataFrame]:
    """Run all reproducibility audit tables and save them under outputs/metrics/."""
    logger = get_logger("audit_and_ci", cfg)
    summary_dir: Path = cfg["_resolved_paths"]["summary_dir"]
    metrics_dir: Path = cfg["_resolved_paths"]["metrics_dir"]
    preds_dir: Path = cfg["_resolved_paths"]["predictions_dir"]
    eval_cfg = cfg["evaluation"]

    # 1. Load cleaned dataset, engineered feature matrix, CV metrics, and 2025 predictions
    raw_df, _ = load_yearly_raw_tables(cfg, logger)
    cleaned_df = pd.read_csv(summary_dir / cfg["cleaning"]["cleaned_dataset_file"])
    feat_df = pd.read_csv(summary_dir / cfg["features"]["feature_matrix_file"])
    pred_df = pd.read_csv(preds_dir / eval_cfg["test_predictions_file"])
    cv_df = pd.read_csv(metrics_dir / eval_cfg["cv_comparison_file"])

    # 2. Recompute and persist every quantitative audit/CI table cited in the report
    ci_df = compute_bootstrap_pr_auc_cis(
        pred_df=pred_df,
        cv_df=cv_df,
        n_bootstrap=int(eval_cfg["n_bootstrap"]),
        alpha=float(eval_cfg["bootstrap_ci_alpha"]),
        seed=int(cfg["project"]["random_seed"]),
    )
    alert_df = compute_alert_criteria_audit(cfg, raw_df, cleaned_df)
    unk_df = compute_unknown_assumption_audit(cfg, cleaned_df)
    weath_df = compute_weather_rule_equivalence(pred_df, feat_df, cv_df)
    ablation_df = compute_time_feature_ablation(cfg, feat_df)

    save_csv(ci_df, metrics_dir / eval_cfg["bootstrap_ci_file"], logger=logger)
    save_csv(alert_df, metrics_dir / eval_cfg["alert_audit_file"], logger=logger)
    save_csv(unk_df, metrics_dir / eval_cfg["unknown_audit_file"], logger=logger)
    save_csv(weath_df, metrics_dir / eval_cfg["weather_equiv_file"], logger=logger)
    save_csv(ablation_df, metrics_dir / eval_cfg["ablation_file"], logger=logger)

    logger.info("Saved bootstrap CIs, Alert Criteria audit, Unknown audit, weather check, and calendar ablation.")
    return {
        "ci_df": ci_df,
        "alert_df": alert_df,
        "unk_df": unk_df,
        "weath_df": weath_df,
        "ablation_df": ablation_df,
    }


if __name__ == "__main__":
    configuration = load_config()
    run_audit_and_ci(configuration)

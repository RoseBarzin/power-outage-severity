"""
Temporal + Storm-Cluster Training, Calibration, Evaluation, and Error Analysis.

Purpose:
    Train and evaluate baselines, calibrated L2 Logistic Regression, Random
    Forest, and shallow regularized XGBoost on the causal t0 feature matrix,
    log experiments to `run_registry.csv`, and persist versioned `.joblib`
    model artifacts.

Why this evaluation protocol is designed this way:
    1. Temporal Holdout (2020-2024 Train/CV vs. 2025 Test):
       Outage reporting patterns and DOE schemas drift over time (notably the
       2024 schema change). Random row splits leak future storm waves and
       temporal drift into training. Keeping 2025 out of training, CV selection,
       calibration, and threshold tuning mimics prospective deployment.
    2. Storm-Cluster Grouped CV (48h gap `storm_cluster_id`):
       Inside 2020-2024, multi-day storms generate multiple filings across
       neighboring utilities. Grouping CV folds by `storm_cluster_id` ensures
       an entire storm wave stays together in either train or validation,
       preventing optimistic leakage.
    3. Expanding-Window Yearly Validation (2022, 2023, 2024):
       Evaluates year-by-year forward generalization, explicitly testing whether
       the model survives the 2024 schema shift (when `NERC Region` was dropped).
    4. Out-of-Fold Calibration & Threshold Selection:
       Logistic Regression `C`, Platt probability calibration, and the operating
       decision threshold (targeting `operating_precision_target`) are learned
       strictly from 2020-2024 out-of-fold predictions—never tuned on 2025.
"""

from datetime import datetime, timezone
from pathlib import Path
from typing import Any
import uuid

import numpy as np
import pandas as pd

from code.modeling.metrics import (
    compute_brier_score,
    compute_pr_auc,
    compute_roc_auc,
    error_analysis_by_group,
    evaluate_predictions,
    tune_threshold_f1_with_min_precision,
)
from code.modeling.models import (
    EventTypeRuleBaselineModel,
    LogisticRegressionL2Model,
    PlattCalibrator,
    PrevalenceBaselineModel,
    XGBoostNativeModel,
    extract_xgb_params,
)
from code.preprocessing.engineer_features import validate_feature_matrix
from code.utils.config_loader import load_config
from code.utils.io_helpers import save_csv, save_joblib
from code.utils.logger import get_logger


def assign_stratified_group_folds(
    df: pd.DataFrame,
    group_col: str,
    target_col: str,
    n_splits: int,
) -> np.ndarray:
    """Assign deterministic group folds balanced by cluster positive rate and size."""
    stats = (
        df.groupby(group_col)[target_col]
        .agg(["sum", "count"])
        .reset_index()
    )
    stats["pos_rate"] = stats["sum"] / stats["count"]
    # Deterministic serpentine assignment balances storm clusters across folds
    stats = stats.sort_values(["pos_rate", "count", group_col], ascending=[False, False, True]).reset_index(drop=True)
    cluster_to_fold: dict[Any, int] = {}
    for idx, row in stats.iterrows():
        cycle = idx // n_splits
        rem = idx % n_splits
        fold = rem if (cycle % 2 == 0) else (n_splits - 1 - rem)
        cluster_to_fold[row[group_col]] = fold
    return df[group_col].map(cluster_to_fold).to_numpy(dtype=int)


def _build_model_factory(cfg: dict[str, Any], logreg_c: float | None = None) -> dict[str, Any]:
    """Instantiate configured model candidates without hardcoded parameters."""
    feat_cfg = cfg["features"]
    mod_cfg = cfg["modeling"]
    num_cols = list(feat_cfg["numeric_features"])
    cat_cols = list(feat_cfg["categorical_features"])
    seed = int(cfg["project"]["random_seed"])

    lr_cfg = mod_cfg["logistic_regression"]
    c_val = float(logreg_c) if logreg_c is not None else float(lr_cfg["c_grid"][0])

    rf_cfg = mod_cfg["random_forest"]
    rf_params = extract_xgb_params(rf_cfg)
    xgb_cfg = mod_cfg["shallow_xgboost"]
    xgb_params = extract_xgb_params(xgb_cfg)

    return {
        "baseline_prevalence": lambda: PrevalenceBaselineModel(),
        "baseline_event_type_rule": lambda: EventTypeRuleBaselineModel(
            alpha=float(mod_cfg["event_rule_smoothing_alpha"])
        ),
        "logistic_regression": lambda: LogisticRegressionL2Model(
            numeric_cols=num_cols,
            categorical_cols=cat_cols,
            c_reg=c_val,
            max_iter=int(lr_cfg["max_iter"]),
            tol=float(lr_cfg["tol"]),
            platt_c=float(lr_cfg["platt_c"]),
        ),
        "random_forest": lambda: XGBoostNativeModel(
            model_name="random_forest",
            numeric_cols=num_cols,
            categorical_cols=cat_cols,
            xgb_params=rf_params,
            num_boost_round=int(rf_cfg["num_boost_round"]),
            seed=seed,
            platt_c=float(rf_cfg["platt_c"]),
        ),
        "shallow_xgboost": lambda: XGBoostNativeModel(
            model_name="shallow_xgboost",
            numeric_cols=num_cols,
            categorical_cols=cat_cols,
            xgb_params=xgb_params,
            num_boost_round=int(xgb_cfg["num_boost_round"]),
            seed=seed,
            platt_c=float(xgb_cfg["platt_c"]),
        ),
    }


def _tune_logreg_c_on_cluster_cv(
    dev_df: pd.DataFrame,
    y_dev: np.ndarray,
    folds: np.ndarray,
    cfg: dict[str, Any],
) -> tuple[float, pd.DataFrame]:
    """Select L2 regularization `C` strictly via 2020-2024 storm-cluster CV PR-AUC."""
    feat_cfg = cfg["features"]
    lr_cfg = cfg["modeling"]["logistic_regression"]
    num_cols = list(feat_cfg["numeric_features"])
    cat_cols = list(feat_cfg["categorical_features"])
    n_folds = int(cfg["split"]["cluster_cv_folds"])

    records: list[dict[str, Any]] = []
    best_c = float(lr_cfg["c_grid"][0])
    best_score = -1.0
    for c_val in lr_cfg["c_grid"]:
        c_float = float(c_val)
        oof = np.zeros(len(dev_df), dtype=float)
        for f in range(n_folds):
            tr_mask = folds != f
            va_mask = folds == f
            mdl = LogisticRegressionL2Model(
                numeric_cols=num_cols,
                categorical_cols=cat_cols,
                c_reg=c_float,
                max_iter=int(lr_cfg["max_iter"]),
                tol=float(lr_cfg["tol"]),
                platt_c=float(lr_cfg["platt_c"]),
            )
            mdl.fit(dev_df.iloc[tr_mask], y_dev[tr_mask])
            oof[va_mask] = mdl.predict_raw_proba(dev_df.iloc[va_mask])
        score = compute_pr_auc(y_dev, oof)
        brier = compute_brier_score(y_dev, oof)
        records.append({"c_reg": c_float, "oof_pr_auc": round(score, 4), "oof_brier": round(brier, 4)})
        if score > best_score:
            best_score = score
            best_c = c_float
    return best_c, pd.DataFrame(records)


def _run_unknown_sensitivity_check(
    cfg: dict[str, Any],
    test_pred_df: pd.DataFrame,
    threshold: float,
) -> pd.DataFrame:
    """
    Evaluate 2025 model performance across explicitly-reported vs. Unknown-impact subsets.

    Why:
        In 2024-2025, DOE replaced `0` with `"Unknown"` on non-impact filings
        (38.0% missing Customers in 2025). This check verifies whether the model's
        PR-AUC and recall remain honest when evaluated separately on filings with
        explicit numeric impact vs. all 2025 filings.
    """
    summary_dir: Path = cfg["_resolved_paths"]["summary_dir"]
    eval_cfg = cfg["evaluation"]
    cleaned_path = summary_dir / cfg["cleaning"]["cleaned_dataset_file"]
    cleaned_df = pd.read_csv(cleaned_path)
    test_clean = cleaned_df[cleaned_df["incident_id"].isin(test_pred_df["incident_id"])][
        ["incident_id", "cust_stat", "mw_stat"]
    ]
    merged = test_pred_df.merge(test_clean, on="incident_id", how="left")
    merged["has_explicit_impact"] = (
        (merged["cust_stat"] == "numeric") | (merged["mw_stat"] == "numeric")
    )

    subsets = {
        "all_2025_filings": merged,
        "explicit_numeric_impact_only": merged[merged["has_explicit_impact"]],
        "both_impact_unknown_or_missing": merged[~merged["has_explicit_impact"]],
    }
    rows: list[dict[str, Any]] = []
    for label, sub in subsets.items():
        if len(sub) == 0:
            continue
        yt = sub["y_true"].to_numpy(dtype=int)
        yp = sub["champion_prob"].to_numpy(dtype=float)
        has_both = len(np.unique(yt)) == 2
        if has_both:
            metrics = evaluate_predictions(
                yt, yp, threshold, eval_cfg["fixed_precision_targets"], int(eval_cfg["calibration_bins"])
            )
            rows.append({"subset": label, **metrics})
        else:
            rows.append({
                "subset": label,
                "n_samples": int(len(sub)),
                "n_positive": int(np.sum(yt)),
                "positive_rate": round(float(np.mean(yt)), 4),
                "pr_auc": np.nan,
                "roc_auc": np.nan,
                "brier_score": round(compute_brier_score(yt, yp), 4),
                "log_loss": np.nan,
                "ece": np.nan,
                "operating_threshold": round(float(threshold), 4),
                "precision_at_thr": np.nan,
                "recall_at_thr": np.nan,
                "f1_at_thr": np.nan,
                "accuracy_at_thr": round(float(np.mean((yp >= threshold).astype(int) == yt)), 4),
                "tp": int(np.sum((yp >= threshold) & (yt == 1))),
                "fp": int(np.sum((yp >= threshold) & (yt == 0))),
                "fn": int(np.sum((yp < threshold) & (yt == 1))),
                "tn": int(np.sum((yp < threshold) & (yt == 0))),
            })
    return pd.DataFrame(rows)


def run_training_and_evaluation(
    cfg: dict[str, Any],
    feature_df: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Execute end-to-end temporal + cluster CV, calibration, 2025 test, and MLOps logging."""
    logger = get_logger("train_and_evaluate", cfg)
    summary_dir: Path = cfg["_resolved_paths"]["summary_dir"]
    metrics_dir: Path = cfg["_resolved_paths"]["metrics_dir"]
    preds_dir: Path = cfg["_resolved_paths"]["predictions_dir"]
    model_dir: Path = cfg["_resolved_paths"]["model_dir"]

    feat_cfg = cfg["features"]
    split_cfg = cfg["split"]
    eval_cfg = cfg["evaluation"]
    mlops_cfg = cfg["mlops"]
    target_col = str(cfg["target"]["target_col"])

    if feature_df is None:
        matrix_path = summary_dir / feat_cfg["feature_matrix_file"]
        feature_df = pd.read_csv(matrix_path)

    df = feature_df.copy()
    validate_feature_matrix(df, cfg)

    train_years = [int(y) for y in split_cfg["train_years"]]
    test_year = int(split_cfg["test_year"])
    val_years = [int(y) for y in split_cfg["cv_val_years"]]
    n_folds = int(split_cfg["cluster_cv_folds"])
    group_col = str(split_cfg["group_col"])
    fixed_prec_targets = [float(p) for p in eval_cfg["fixed_precision_targets"]]
    op_prec_target = float(eval_cfg["operating_precision_target"])
    threshold_grid = [float(t) for t in eval_cfg["threshold_grid"]]
    cal_bins = int(eval_cfg["calibration_bins"])

    dev_df = df[df["source_year"].isin(train_years)].copy().reset_index(drop=True)
    test_df = df[df["source_year"] == test_year].copy().reset_index(drop=True)
    if len(dev_df) == 0 or len(test_df) == 0:
        raise ValueError(f"Empty dev ({len(dev_df)}) or test ({len(test_df)}) split.")

    y_dev = dev_df[target_col].to_numpy(dtype=int)
    y_test = test_df[target_col].to_numpy(dtype=int)

    # 1. Deterministic storm-cluster CV folds inside 2020-2024
    folds = assign_stratified_group_folds(dev_df, group_col=group_col, target_col=target_col, n_splits=n_folds)
    best_logreg_c, _ = _tune_logreg_c_on_cluster_cv(dev_df, y_dev, folds, cfg)
    logger.info("Tuned LogisticRegression L2 C=%.3f strictly on 2020-2024 cluster CV.", best_logreg_c)

    factories = _build_model_factory(cfg, logreg_c=best_logreg_c)

    # 2. Evaluate all candidate models on 5-fold storm-cluster CV (2020-2024)
    cv_rows: list[dict[str, Any]] = []
    oof_raw_probs: dict[str, np.ndarray] = {}
    tuned_raw_thresholds: dict[str, float] = {}
    final_calibrators: dict[str, PlattCalibrator | None] = {}
    tuned_final_thresholds: dict[str, float] = {}

    for model_name, builder in factories.items():
        oof_raw = np.zeros(len(dev_df), dtype=float)
        fold_pr, fold_roc, fold_brier = [], [], []
        for f in range(n_folds):
            tr_mask = folds != f
            va_mask = folds == f
            mdl = builder()
            mdl.fit(dev_df.iloc[tr_mask], y_dev[tr_mask])
            p_va = mdl.predict_raw_proba(dev_df.iloc[va_mask]) if hasattr(mdl, "predict_raw_proba") else mdl.predict_proba(dev_df.iloc[va_mask])
            oof_raw[va_mask] = p_va
            fold_pr.append(compute_pr_auc(y_dev[va_mask], p_va))
            fold_roc.append(compute_roc_auc(y_dev[va_mask], p_va))
            fold_brier.append(compute_brier_score(y_dev[va_mask], p_va))

        oof_raw_probs[model_name] = oof_raw
        raw_brier = compute_brier_score(y_dev, oof_raw)

        # Tune raw-probability operating threshold on 2020-2024 OOF using coarse grid
        thr_raw = tune_threshold_f1_with_min_precision(
            y_dev,
            oof_raw,
            min_precision=op_prec_target,
            default_threshold=float(eval_cfg["default_threshold"]),
            threshold_grid=threshold_grid,
        )
        tuned_raw_thresholds[model_name] = thr_raw

        # Fit ONE monotonic Platt calibrator on 2020-2024 OOF only if it improves Brier score
        if model_name in ("logistic_regression", "random_forest", "shallow_xgboost"):
            platt_c = float(cfg["modeling"][model_name]["platt_c"])
            cal = PlattCalibrator(c_reg=platt_c).fit(oof_raw, y_dev)
            oof_cal = cal.transform(oof_raw)
            cal_brier = compute_brier_score(y_dev, oof_cal)
            if cal_brier < raw_brier - 1e-4:
                final_calibrators[model_name] = cal
                eval_oof = oof_cal
                eval_thr = tune_threshold_f1_with_min_precision(
                    y_dev,
                    oof_cal,
                    min_precision=op_prec_target,
                    default_threshold=float(eval_cfg["default_threshold"]),
                    threshold_grid=threshold_grid,
                )
                tuned_final_thresholds[model_name] = eval_thr
            else:
                final_calibrators[model_name] = None
                tuned_final_thresholds[model_name] = thr_raw
                eval_oof = oof_raw
                eval_thr = thr_raw
        else:
            final_calibrators[model_name] = None
            tuned_final_thresholds[model_name] = thr_raw
            eval_oof = oof_raw
            eval_thr = thr_raw

        summary = evaluate_predictions(y_dev, eval_oof, eval_thr, fixed_prec_targets, cal_bins)
        cv_rows.append({
            "model": model_name,
            "cv_fold_pr_auc_mean": round(float(np.mean(fold_pr)), 4),
            "cv_fold_pr_auc_std": round(float(np.std(fold_pr)), 4),
            "cv_fold_roc_auc_mean": round(float(np.mean(fold_roc)), 4),
            "cv_fold_brier_mean": round(float(np.mean(fold_brier)), 4),
            "oof_raw_brier": round(raw_brier, 4),
            "platt_applied": int(final_calibrators[model_name] is not None),
            **summary,
        })

    cv_df = pd.DataFrame(cv_rows).sort_values("cv_fold_pr_auc_mean", ascending=False).reset_index(drop=True)
    save_csv(cv_df, metrics_dir / eval_cfg["cv_comparison_file"], logger=logger)

    # Select champion strictly from 2020-2024 CV PR-AUC (excluding baselines if ML wins)
    sel_metric = "cv_fold_pr_auc_mean" if cfg["modeling"]["champion_selection_metric"] == "pr_auc" else str(cfg["modeling"]["champion_selection_metric"])
    champion_name = str(cv_df.sort_values([sel_metric, "brier_score"], ascending=[False, True]).iloc[0]["model"])
    logger.info("Champion selected from 2020-2024 cluster CV: %s (CV mean PR-AUC=%.4f, OOF PR-AUC=%.4f)",
                champion_name,
                float(cv_df.loc[cv_df["model"] == champion_name, "cv_fold_pr_auc_mean"].iloc[0]),
                float(cv_df.loc[cv_df["model"] == champion_name, "pr_auc"].iloc[0]))

    # 3. Truly Forward Expanding-Window Validation across 2022, 2023, 2024 (thresholds & calibration fit strictly on < val_year)
    temp_rows: list[dict[str, Any]] = []
    for vy in val_years:
        tr_sub = dev_df[dev_df["source_year"] < vy].reset_index(drop=True)
        va_sub = dev_df[dev_df["source_year"] == vy].reset_index(drop=True)
        y_tr_sub = tr_sub[target_col].to_numpy(dtype=int)
        y_va_sub = va_sub[target_col].to_numpy(dtype=int)
        sub_folds = assign_stratified_group_folds(tr_sub, group_col=group_col, target_col=target_col, n_splits=n_folds)

        # Tune LogReg C inside past years only
        best_sub_c, _ = _tune_logreg_c_on_cluster_cv(tr_sub, y_tr_sub, sub_folds, cfg)
        sub_factories = _build_model_factory(cfg, logreg_c=best_sub_c)

        for model_name, builder in sub_factories.items():
            sub_oof = np.zeros(len(tr_sub), dtype=float)
            for f in range(n_folds):
                m_cv = builder()
                m_cv.fit(tr_sub.iloc[sub_folds != f], y_tr_sub[sub_folds != f])
                sub_oof[sub_folds == f] = (
                    m_cv.predict_raw_proba(tr_sub.iloc[sub_folds == f])
                    if hasattr(m_cv, "predict_raw_proba")
                    else m_cv.predict_proba(tr_sub.iloc[sub_folds == f])
                )

            mdl = builder()
            mdl.fit(tr_sub, y_tr_sub)
            p_va = mdl.predict_raw_proba(va_sub) if hasattr(mdl, "predict_raw_proba") else mdl.predict_proba(va_sub)

            if model_name in ("logistic_regression", "random_forest", "shallow_xgboost"):
                sub_cal = PlattCalibrator(c_reg=float(cfg["modeling"][model_name]["platt_c"])).fit(sub_oof, y_tr_sub)
                if compute_brier_score(y_tr_sub, sub_cal.transform(sub_oof)) < compute_brier_score(y_tr_sub, sub_oof) - 1e-4:
                    sub_oof_eval = sub_cal.transform(sub_oof)
                    p_va = sub_cal.transform(p_va)
                else:
                    sub_oof_eval = sub_oof
            else:
                sub_oof_eval = sub_oof

            thr_forward = tune_threshold_f1_with_min_precision(
                y_tr_sub,
                sub_oof_eval,
                min_precision=op_prec_target,
                default_threshold=float(eval_cfg["default_threshold"]),
                threshold_grid=threshold_grid,
            )
            m = evaluate_predictions(y_va_sub, p_va, thr_forward, fixed_prec_targets, cal_bins)
            temp_rows.append({"val_year": vy, "train_rows": len(tr_sub), "model": model_name, **m})
    temp_df = pd.DataFrame(temp_rows)
    save_csv(temp_df, metrics_dir / eval_cfg["temporal_val_file"], logger=logger)

    # 4. Refit on full 2020-2024 dev set and score 2025 retrospective holdout set
    fitted_models: dict[str, Any] = {}
    test_rows: list[dict[str, Any]] = []
    test_prob_cols: dict[str, np.ndarray] = {}

    for model_name, builder in factories.items():
        mdl = builder()
        mdl.fit(dev_df, y_dev)
        if final_calibrators[model_name] is not None and hasattr(mdl, "calibrator_"):
            mdl.calibrator_ = final_calibrators[model_name]
        fitted_models[model_name] = mdl

        p_test = mdl.predict_proba(test_df)
        test_prob_cols[model_name] = p_test
        thr = tuned_final_thresholds[model_name]
        m_test = evaluate_predictions(y_test, p_test, thr, fixed_prec_targets, cal_bins)
        test_rows.append({"model": model_name, "is_champion": int(model_name == champion_name), **m_test})

    test_metrics_df = pd.DataFrame(test_rows).sort_values("pr_auc", ascending=False).reset_index(drop=True)
    save_csv(test_metrics_df, metrics_dir / eval_cfg["test_metrics_file"], logger=logger)

    # Save test 2025 per-incident predictions for error analysis and plots
    champ_prob = test_prob_cols[champion_name]
    champ_thr = tuned_final_thresholds[champion_name]
    pred_out = test_df[
        [
            "incident_id",
            "source_year",
            "start_dt",
            "primary_state",
            "primary_event_type",
            "primary_nerc_region",
            "interconnection",
            "season",
            "time_of_day",
            "flag_same_day_state",
        ]
    ].copy()
    pred_out["y_true"] = y_test
    for mname, probs in test_prob_cols.items():
        pred_out[f"prob_{mname}"] = np.round(probs, 6)
    pred_out["champion_model"] = champion_name
    pred_out["champion_prob"] = np.round(champ_prob, 6)
    pred_out["champion_pred"] = (champ_prob >= champ_thr).astype(int)
    save_csv(pred_out, preds_dir / eval_cfg["test_predictions_file"], logger=logger)

    # 5. Subgroup error analysis on 2025 holdout predictions
    err_evt = error_analysis_by_group(pred_out, y_test, champ_prob, champ_thr, "primary_event_type")
    err_nerc = error_analysis_by_group(pred_out, y_test, champ_prob, champ_thr, "primary_nerc_region")
    err_inter = error_analysis_by_group(pred_out, y_test, champ_prob, champ_thr, "interconnection")
    save_csv(err_evt, metrics_dir / eval_cfg["error_event_type_file"], logger=logger)
    save_csv(err_nerc, metrics_dir / eval_cfg["error_nerc_file"], logger=logger)
    save_csv(err_inter, metrics_dir / eval_cfg["error_interconnection_file"], logger=logger)

    # 6. Unknown-label sensitivity check on 2025
    sens_df = _run_unknown_sensitivity_check(cfg, pred_out, champ_thr)
    save_csv(sens_df, metrics_dir / eval_cfg["unknown_sensitivity_file"], logger=logger)

    # 7. Export interpretable coefficients & tree importances
    lr_effects = fitted_models["logistic_regression"].get_feature_effects()
    lr_effects["source_model"] = "logistic_regression"
    xgb_imp = fitted_models[champion_name].get_feature_importances() if hasattr(fitted_models[champion_name], "get_feature_importances") else fitted_models["shallow_xgboost"].get_feature_importances()
    xgb_imp["source_model"] = champion_name if hasattr(fitted_models[champion_name], "get_feature_importances") else "shallow_xgboost"
    fi_df = pd.concat(
        [
            lr_effects.rename(columns={"abs_importance": "score"})[["source_model", "feature", "score", "coefficient_log_odds", "odds_ratio"]],
            xgb_imp.rename(columns={"normalized_importance": "score"})[["source_model", "feature", "score", "total_gain"]],
        ],
        ignore_index=True,
    )
    save_csv(fi_df, metrics_dir / "feature_importance_and_coefficients.csv", logger=logger)

    # 8. Persist versioned champion joblib artifact + run registry
    version = str(cfg["project"]["version"])
    champ_test_row = test_metrics_df[test_metrics_df["model"] == champion_name].iloc[0].to_dict()
    champ_cv_row = cv_df[cv_df["model"] == champion_name].iloc[0].to_dict()

    artifact_payload = {
        "project": cfg["project"]["name"],
        "version": version,
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "champion_name": champion_name,
        "model": fitted_models[champion_name],
        "operating_threshold": float(champ_thr),
        "numeric_features": list(feat_cfg["numeric_features"]),
        "categorical_features": list(feat_cfg["categorical_features"]),
        "forbidden_leaky_columns": list(feat_cfg["forbidden_leaky_columns"]),
        "train_years": train_years,
        "test_year": test_year,
        "cv_metrics": champ_cv_row,
        "test_metrics": champ_test_row,
    }
    run_id = f"run_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
    ver_filename = str(mlops_cfg["model_artifact_template"]).format(
        model_name=champion_name, version=version, run_id=run_id
    )
    ver_path = save_joblib(artifact_payload, model_dir / ver_filename, logger=logger)
    champ_path = save_joblib(artifact_payload, model_dir / mlops_cfg["champion_artifact_file"], logger=logger)

    registry_path = metrics_dir / mlops_cfg["run_registry_file"]
    reg_entry = pd.DataFrame([{
        "run_id": run_id,
        "timestamp_utc": artifact_payload["trained_at_utc"],
        "version": version,
        "random_seed": int(cfg["project"]["random_seed"]),
        "train_rows": len(dev_df),
        "test_rows": len(test_df),
        "num_features": len(feat_cfg["numeric_features"]) + len(feat_cfg["categorical_features"]),
        "champion_model": champion_name,
        "logreg_c": best_logreg_c,
        "operating_threshold": round(float(champ_thr), 4),
        "cv_oof_pr_auc": champ_cv_row["pr_auc"],
        "cv_oof_brier": champ_cv_row["brier_score"],
        "test_2025_pr_auc": champ_test_row["pr_auc"],
        "test_2025_roc_auc": champ_test_row["roc_auc"],
        "test_2025_brier": champ_test_row["brier_score"],
        "test_2025_recall_at_p70": champ_test_row.get("recall_at_p70", np.nan),
        "artifact_path": str(ver_path.relative_to(cfg["_resolved_paths"]["project_root"])).replace("\\", "/"),
    }])
    if registry_path.exists():
        existing_reg = pd.read_csv(registry_path)
        reg_df = pd.concat([existing_reg, reg_entry], ignore_index=True)
    else:
        reg_df = reg_entry
    save_csv(reg_df, registry_path, logger=logger)

    # 9. Step summary CSV required by project conventions
    summary_rows = [
        {"metric": "dev_rows_2020_2024", "value": len(dev_df)},
        {"metric": "test_rows_2025", "value": len(test_df)},
        {"metric": "champion_model", "value": champion_name},
        {"metric": "operating_threshold", "value": round(float(champ_thr), 4)},
        {"metric": "cv_oof_pr_auc", "value": champ_cv_row["pr_auc"]},
        {"metric": "cv_oof_roc_auc", "value": champ_cv_row["roc_auc"]},
        {"metric": "cv_oof_brier", "value": champ_cv_row["brier_score"]},
        {"metric": "test_2025_pr_auc", "value": champ_test_row["pr_auc"]},
        {"metric": "test_2025_roc_auc", "value": champ_test_row["roc_auc"]},
        {"metric": "test_2025_brier", "value": champ_test_row["brier_score"]},
        {"metric": "test_2025_precision", "value": champ_test_row["precision_at_thr"]},
        {"metric": "test_2025_recall", "value": champ_test_row["recall_at_thr"]},
    ]
    save_csv(pd.DataFrame(summary_rows), summary_dir / eval_cfg["modeling_summary_file"], logger=logger)
    logger.info("Phase 4 modeling complete! Champion=%s | 2025 Test PR-AUC=%.4f | ROC-AUC=%.4f | Brier=%.4f",
                champion_name, champ_test_row["pr_auc"], champ_test_row["roc_auc"], champ_test_row["brier_score"])

    return {
        "champion_name": champion_name,
        "cv_df": cv_df,
        "temporal_df": temp_df,
        "test_metrics_df": test_metrics_df,
        "champion_artifact_path": champ_path,
        "versioned_artifact_path": ver_path,
    }


if __name__ == "__main__":
    configuration = load_config()
    run_training_and_evaluation(configuration)

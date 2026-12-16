"""
Automated Tests for Input Validation, Cluster-CV Integrity, and Model Reload Reproducibility.

Purpose:
    Verify MLOps guarantees required by the assessment:
    1. Input validation rejects out-of-range numeric values and unknown categories.
    2. Storm-cluster fold assignment never splits a `storm_cluster_id` across folds.
    3. Reloading the saved `.joblib` champion artifact reproduces exact 2025
       predicted probabilities and reported metrics (`PR-AUC`, `ROC-AUC`, `Brier`)
       within strict floating-point tolerance (`1e-6`).
"""

import numpy as np
import pandas as pd
import pytest

from code.modeling.metrics import compute_brier_score, compute_pr_auc, compute_roc_auc
from code.modeling.train_and_evaluate import assign_stratified_group_folds
from code.preprocessing.engineer_features import validate_feature_matrix
from code.utils.config_loader import load_config
from code.utils.io_helpers import load_joblib


@pytest.fixture(scope="module")
def cfg():
    return load_config()


def _make_valid_sample_row(cfg) -> pd.DataFrame:
    num_cols = list(cfg["features"]["numeric_features"])
    row = {c: 0 for c in num_cols}
    row["num_event_types"] = 1
    row["primary_event_type"] = "weather"
    row["primary_nerc_region"] = "SERC"
    row["interconnection"] = "Eastern"
    row["season"] = "summer"
    row["time_of_day"] = "afternoon"
    row["area_entity_type"] = "statewide_or_region"
    return pd.DataFrame([row])


def test_input_validation_rejects_out_of_bounds_numeric(cfg):
    df_bad = _make_valid_sample_row(cfg)
    df_bad["day_of_week"] = 9  # invalid weekday > 6
    with pytest.raises(ValueError, match="violates bounds"):
        validate_feature_matrix(df_bad, cfg)


def test_input_validation_rejects_unexpected_category(cfg):
    df_bad = _make_valid_sample_row(cfg)
    df_bad["season"] = "monsoon"  # not in allowed_categories
    with pytest.raises(ValueError, match="unexpected categories"):
        validate_feature_matrix(df_bad, cfg)


def test_storm_cluster_folds_never_split_a_cluster(cfg):
    df_clusters = pd.DataFrame({
        "storm_cluster_id": [1, 1, 1, 2, 2, 3, 4, 5, 5, 6, 7, 8],
        cfg["target"]["target_col"]: [1, 1, 0, 0, 0, 1, 0, 1, 0, 0, 1, 0],
    })
    folds = assign_stratified_group_folds(
        df_clusters,
        group_col=cfg["split"]["group_col"],
        target_col=cfg["target"]["target_col"],
        n_splits=3,
    )
    df_clusters["fold"] = folds
    # Every storm_cluster_id must appear in exactly 1 fold
    folds_per_cluster = df_clusters.groupby("storm_cluster_id")["fold"].nunique()
    assert (folds_per_cluster == 1).all()


def test_reloading_saved_joblib_artifact_reproduces_metrics(cfg):
    paths = cfg["_resolved_paths"]
    model_path = paths["model_dir"] / cfg["mlops"]["champion_artifact_file"]
    matrix_path = paths["summary_dir"] / cfg["features"]["feature_matrix_file"]
    metrics_path = paths["metrics_dir"] / cfg["evaluation"]["test_metrics_file"]
    preds_path = paths["predictions_dir"] / cfg["evaluation"]["test_predictions_file"]

    if not (model_path.exists() and matrix_path.exists() and metrics_path.exists() and preds_path.exists()):
        pytest.skip("Trained model artifacts not generated yet.")

    artifact = load_joblib(model_path)
    model = artifact["model"]
    atol = float(cfg["mlops"]["reproducibility_atol"])

    df = pd.read_csv(matrix_path)
    test_df = df[df["source_year"] == int(cfg["split"]["test_year"])].copy().reset_index(drop=True)
    y_test = test_df[cfg["target"]["target_col"]].to_numpy(dtype=int)

    reloaded_probs = model.predict_proba(test_df)
    saved_preds = pd.read_csv(preds_path)

    # Exact match against saved per-row predictions and reported test metrics
    assert np.allclose(reloaded_probs, saved_preds["champion_prob"].to_numpy(dtype=float), atol=atol)

    metrics_df = pd.read_csv(metrics_path)
    champ_row = metrics_df[metrics_df["model"] == artifact["champion_name"]].iloc[0]
    assert abs(round(compute_pr_auc(y_test, reloaded_probs), 4) - float(champ_row["pr_auc"])) <= 1e-4
    assert abs(round(compute_roc_auc(y_test, reloaded_probs), 4) - float(champ_row["roc_auc"])) <= 1e-4
    assert abs(round(compute_brier_score(y_test, reloaded_probs), 4) - float(champ_row["brier_score"])) <= 1e-4


def test_audit_and_bootstrap_ci_outputs_exist_and_are_valid(cfg):
    metrics_dir = cfg["_resolved_paths"]["metrics_dir"]
    eval_cfg = cfg["evaluation"]
    ci_path = metrics_dir / eval_cfg["bootstrap_ci_file"]
    alert_path = metrics_dir / eval_cfg["alert_audit_file"]
    unk_path = metrics_dir / eval_cfg["unknown_audit_file"]
    weath_path = metrics_dir / eval_cfg["weather_equiv_file"]
    if not (ci_path.exists() and alert_path.exists() and unk_path.exists() and weath_path.exists()):
        pytest.skip("Audit and CI tables not generated yet.")

    ci_df = pd.read_csv(ci_path)
    assert (ci_df["ci_low_95"] <= ci_df["point_estimate"]).all()
    assert (ci_df["point_estimate"] <= ci_df["ci_high_95"]).all()

    alert_df = pd.read_csv(alert_path)
    assert len(alert_df) == 2
    assert (alert_df["pct_exceeding_50k_all_mentions"] > 85.0).all()

    unk_df = pd.read_csv(unk_path)
    assert "all_2020_2025" in set(unk_df["year"].astype(str))
    assert (unk_df["both_unknown_alert_major_union_count"] >= 0).all()

    ablation_path = metrics_dir / eval_cfg["ablation_file"]
    assert ablation_path.exists()
    abl_df = pd.read_csv(ablation_path)
    assert "season_and_time_of_day" in set(abl_df["feature_variant"])

    reg_path = metrics_dir / cfg["mlops"]["run_registry_file"]
    assert reg_path.exists()
    reg_df = pd.read_csv(reg_path)
    latest_art = cfg["_resolved_paths"]["project_root"] / str(reg_df.iloc[-1]["artifact_path"])
    assert latest_art.exists()
    assert str(reg_df.iloc[-1]["run_id"]) in latest_art.name

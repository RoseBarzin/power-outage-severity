"""
Diagnostic and Evaluation Visualizations for Power Outage Severity Pipeline.

Purpose:
    Generate concise, publication-grade plots summarizing schema drift,
    Precision-Recall comparisons on the 2025 test set, probability calibration,
    subgroup error analysis, and top feature signals.

Why these 5 plots:
    The assessment asks to avoid fancy/excessive visualizations and focus on
    decision-relevant diagnostics: imbalance performance (PR curves),
    probability honesty (calibration reliability), temporal stability across the
    2024 schema shift, subgroup failure modes, and interpretable model drivers.
"""

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from code.modeling.metrics import (
    compute_calibration_bins,
    compute_pr_auc,
    compute_precision_recall_curve,
)
from code.utils.config_loader import load_config
from code.utils.io_helpers import ensure_parent_dir
from code.utils.logger import get_logger


def _plot_stacked_error_bars(
    ax: Any,
    df_sub: pd.DataFrame,
    group_col: str,
    title: str,
    show_legend: bool = False,
) -> None:
    """Plot horizontal TP/FN/FP count bars for one evaluation subgroup table."""
    sub = df_sub.sort_values("n_incidents", ascending=True)
    y_pos = np.arange(len(sub))
    ax.barh(y_pos - 0.18, sub["tp"], height=0.35, color="#27ae60", label="TP (Caught Major)")
    ax.barh(y_pos - 0.18, sub["fn"], left=sub["tp"], height=0.35, color="#e74c3c", label="FN (Missed Major)")
    ax.barh(y_pos + 0.18, sub["fp"], height=0.35, color="#f39c12", label="FP (False Alarm)")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(sub[group_col], fontsize=8.5)
    ax.set_xlabel("2025 Incident Count")
    ax.set_title(title)
    if show_legend:
        ax.legend(fontsize=8)
    ax.grid(axis="x", alpha=0.25)


def generate_all_plots(cfg: dict[str, Any]) -> list[Path]:
    """Generate and save all configured diagnostic plots into outputs/plots/."""
    logger = get_logger("plot_results", cfg)
    summary_dir: Path = cfg["_resolved_paths"]["summary_dir"]
    metrics_dir: Path = cfg["_resolved_paths"]["metrics_dir"]
    preds_dir: Path = cfg["_resolved_paths"]["predictions_dir"]
    plots_dir: Path = cfg["_resolved_paths"]["plots_dir"]

    eval_cfg = cfg["evaluation"]
    plot_cfg = cfg["plotting"]
    dpi = int(plot_cfg["dpi"])
    cal_bins = int(eval_cfg["calibration_bins"])

    pred_df = pd.read_csv(preds_dir / eval_cfg["test_predictions_file"])
    cleaned_df = pd.read_csv(summary_dir / cfg["cleaning"]["cleaned_dataset_file"])
    err_evt = pd.read_csv(metrics_dir / eval_cfg["error_event_type_file"])
    err_inter = pd.read_csv(metrics_dir / eval_cfg["error_interconnection_file"])
    fi_df = pd.read_csv(metrics_dir / "feature_importance_and_coefficients.csv")

    saved: list[Path] = []
    y_test = pred_df["y_true"].to_numpy(dtype=int)

    # 1. Precision-Recall Curves on 2025 Holdout Set
    fig, ax = plt.subplots(figsize=(7.2, 5.2))
    model_styles = [
        ("prob_baseline_prevalence", "Baseline: Prevalence", "--", "#7f8c8d"),
        ("prob_baseline_event_type_rule", "Baseline: Event-Type Rule", ":", "#8e44ad"),
        ("prob_logistic_regression", "Logistic Regression (Calibrated)", "-.", "#2980b9"),
        ("prob_random_forest", "Random Forest (Calibrated)", "-", "#27ae60"),
        ("prob_shallow_xgboost", "Shallow XGBoost (Calibrated)", "-", "#d35400"),
    ]
    for col, label, ls, color in model_styles:
        if col in pred_df.columns:
            yp = pred_df[col].to_numpy(dtype=float)
            prec, rec, _ = compute_precision_recall_curve(y_test, yp)
            ap = compute_pr_auc(y_test, yp)
            ax.step(rec, prec, where="post", linestyle=ls, color=color, linewidth=2.0, label=f"{label} (PR-AUC={ap:.3f})")
    ax.set_xlabel("Recall (Fraction of Major Outages Caught)")
    ax.set_ylabel("Precision (Fraction of Alerts Truly Major)")
    ax.set_title("2025 Holdout Evaluation: Precision-Recall Comparison")
    ax.set_xlim(0.0, 1.02)
    ax.set_ylim(0.0, 1.05)
    ax.grid(alpha=0.25)
    ax.legend(loc="lower left", fontsize=8.5)
    p1 = ensure_parent_dir(plots_dir / plot_cfg["pr_curve_plot"])
    fig.tight_layout()
    fig.savefig(p1, dpi=dpi)
    plt.close(fig)
    saved.append(p1)

    # 2. Calibration Reliability Diagram (2025 Test)
    fig, ax = plt.subplots(figsize=(6.4, 5.2))
    ax.plot([0, 1], [0, 1], "k--", linewidth=1.2, label="Perfect Calibration")
    for col, label, color in [
        ("prob_logistic_regression", "Logistic Regression", "#2980b9"),
        ("prob_random_forest", "Random Forest", "#27ae60"),
        ("prob_shallow_xgboost", "Shallow XGBoost", "#d35400"),
    ]:
        if col in pred_df.columns:
            bins_df, ece = compute_calibration_bins(y_test, pred_df[col].to_numpy(dtype=float), n_bins=cal_bins)
            if len(bins_df):
                ax.plot(
                    bins_df["mean_predicted_prob"],
                    bins_df["observed_major_rate"],
                    marker="o",
                    linewidth=1.8,
                    color=color,
                    label=f"{label} (ECE={ece:.3f})",
                )
    ax.set_xlabel("Mean Predicted Probability")
    ax.set_ylabel("Observed Major Incident Rate")
    ax.set_title("2025 Test Calibration Reliability (Platt-Calibrated)")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.grid(alpha=0.25)
    ax.legend(loc="upper left", fontsize=9)
    p2 = ensure_parent_dir(plots_dir / plot_cfg["calibration_plot"])
    fig.tight_layout()
    fig.savefig(p2, dpi=dpi)
    plt.close(fig)
    saved.append(p2)

    # 3. Yearly Filing Volume & Major Rate Stability (2020-2025)
    target_col = str(cfg["target"]["target_col"])
    yr_stats = cleaned_df.groupby("source_year").agg(
        total_filings=("incident_id", "count"),
        major_pct=(target_col, lambda s: 100.0 * s.mean()),
    ).reset_index()
    fig, ax1 = plt.subplots(figsize=(7.2, 4.6))
    bars = ax1.bar(yr_stats["source_year"].astype(str), yr_stats["total_filings"], color="#95a5a6", alpha=0.85, label="Cleaned Filings")
    ax1.set_xlabel("DOE Form OE-417 Year (2024+ = Schema Overhaul)")
    ax1.set_ylabel("Annual Cleaned Filings", color="#34495e")
    ax1.set_ylim(0, max(yr_stats["total_filings"]) * 1.2)
    for bar, val in zip(bars, yr_stats["total_filings"]):
        ax1.text(bar.get_x() + bar.get_width() / 2, val + 10, str(int(val)), ha="center", fontsize=8.5)
    ax2 = ax1.twinx()
    ax2.plot(yr_stats["source_year"].astype(str), yr_stats["major_pct"], color="#c0392b", marker="s", linewidth=2.2, label="Major Rate (%)")
    ax2.set_ylabel("Major Incident Rate (%)", color="#c0392b")
    ax2.set_ylim(0, 50)
    for idx, row in yr_stats.iterrows():
        ax2.text(idx, row["major_pct"] + 2.0, f"{row['major_pct']:.1f}%", color="#c0392b", ha="center", fontsize=8.5)
    ax1.set_title("Annual Filing Volume & Stable Major Rate Across 2024 Schema Drift")
    p3 = ensure_parent_dir(plots_dir / plot_cfg["yearly_drift_plot"])
    fig.tight_layout()
    fig.savefig(p3, dpi=dpi)
    plt.close(fig)
    saved.append(p3)

    # 4. 2025 Error Analysis by Event Type and Interconnection
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.6))
    _plot_stacked_error_bars(axes[0], err_evt, "primary_event_type", "2025 Errors by Primary Event Type", show_legend=True)
    _plot_stacked_error_bars(axes[1], err_inter, "interconnection", "2025 Errors by Grid Interconnection")
    p4 = ensure_parent_dir(plots_dir / plot_cfg["error_analysis_plot"])
    fig.tight_layout()
    fig.savefig(p4, dpi=dpi)
    plt.close(fig)
    saved.append(p4)

    # 5. Top Interpretable Signals (LogReg Coefficients + Tree Gain)
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.8))
    lr_top = fi_df[fi_df["source_model"] == "logistic_regression"].head(12).iloc[::-1]
    colors_lr = ["#c0392b" if v > 0 else "#2980b9" for v in lr_top["coefficient_log_odds"]]
    axes[0].barh(lr_top["feature"], lr_top["coefficient_log_odds"], color=colors_lr)
    axes[0].axvline(0.0, color="black", linewidth=0.8)
    axes[0].set_title("Top Logistic Regression Drivers (Log-Odds)")
    axes[0].set_xlabel("Standardized Log-Odds Coefficient")
    axes[0].tick_params(axis="y", labelsize=8)
    axes[0].grid(axis="x", alpha=0.25)

    tree_src = [s for s in fi_df["source_model"].unique() if s != "logistic_regression"][0]
    tree_top = fi_df[fi_df["source_model"] == tree_src].head(12).iloc[::-1]
    axes[1].barh(tree_top["feature"], tree_top["score"], color="#16a085")
    axes[1].set_title(f"Top {tree_src} Split Gain Importance")
    axes[1].set_xlabel("Normalized Gain Share")
    axes[1].tick_params(axis="y", labelsize=8)
    axes[1].grid(axis="x", alpha=0.25)
    p5 = ensure_parent_dir(plots_dir / plot_cfg["feature_effects_plot"])
    fig.tight_layout()
    fig.savefig(p5, dpi=dpi)
    plt.close(fig)
    saved.append(p5)

    logger.info("Generated %d diagnostic plots in %s", len(saved), plots_dir)
    return saved


if __name__ == "__main__":
    configuration = load_config()
    generate_all_plots(configuration)

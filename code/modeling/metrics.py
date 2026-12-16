"""
Evaluation Metrics, Calibration Diagnostics, and Error Analysis Utilities.

Purpose:
    Provide pure-NumPy/Pandas implementations of imbalanced classification
    metrics, threshold tuning, calibration tables, and subgroup error analysis.

Why this module exists:
    1. Imbalance-first evaluation: Accuracy alone is misleading (~75-80%
       Non-Major). We prioritize PR-AUC (Average Precision), Recall at fixed
       Precision, and Brier Score (probability honesty/calibration).
    2. Dependency reliability: Uses pure NumPy/Pandas so evaluation runs
       identically even in restricted Windows Application Control environments
       where compiled scikit-learn Cython extensions may be blocked.
"""

from typing import Any

import numpy as np
import pandas as pd


def compute_pr_auc(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Compute exact Average Precision (step-wise area under the Precision-Recall curve)."""
    y_t = np.asarray(y_true, dtype=float)
    y_p = np.asarray(y_prob, dtype=float)
    n_pos = float(np.sum(y_t))
    if n_pos <= 0:
        return 0.0
    # Stable mergesort preserves deterministic tie-grouping behavior across platforms
    order = np.argsort(-y_p, kind="mergesort")
    y_sorted, p_sorted = y_t[order], y_p[order]
    # Tied scores form one threshold, so the result cannot depend on row order
    last = np.r_[np.flatnonzero(np.diff(p_sorted)), len(p_sorted) - 1]
    tp = np.cumsum(y_sorted)[last]
    precision = tp / (last + 1)
    return float(np.sum(np.diff(np.r_[0.0, tp]) * precision) / n_pos)


def compute_roc_auc(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Compute exact ROC-AUC via pairwise rank / Mann-Whitney U comparison."""
    y_t = np.asarray(y_true, dtype=float)
    y_p = np.asarray(y_prob, dtype=float)
    pos = y_p[y_t == 1]
    neg = y_p[y_t == 0]
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    # Pairwise difference matrix compares every positive score against every negative score
    diff = pos[:, None] - neg[None, :]
    return float((np.sum(diff > 0) + 0.5 * np.sum(diff == 0)) / (len(pos) * len(neg)))


def compute_brier_score(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Compute Brier score (mean squared probability error; lower is better calibrated)."""
    y_t = np.asarray(y_true, dtype=float)
    y_p = np.asarray(y_prob, dtype=float)
    return float(np.mean((y_p - y_t) ** 2))


def compute_log_loss(y_true: np.ndarray, y_prob: np.ndarray, eps: float = 1e-12) -> float:
    """Compute binary cross-entropy log-loss with probability clipping."""
    y_t = np.asarray(y_true, dtype=float)
    y_p = np.clip(np.asarray(y_prob, dtype=float), eps, 1.0 - eps)
    return float(-np.mean(y_t * np.log(y_p) + (1.0 - y_t) * np.log(1.0 - y_p)))


def precision_recall_f1_at_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float,
) -> dict[str, float]:
    """Compute confusion counts and thresholded classification metrics."""
    y_t = np.asarray(y_true, dtype=int)
    y_pred = (np.asarray(y_prob, dtype=float) >= threshold).astype(int)
    tp = int(np.sum((y_pred == 1) & (y_t == 1)))
    fp = int(np.sum((y_pred == 1) & (y_t == 0)))
    fn = int(np.sum((y_pred == 0) & (y_t == 1)))
    tn = int(np.sum((y_pred == 0) & (y_t == 0)))

    # Return 0.0 instead of raising ZeroDivisionError on trivial constant thresholds
    precision = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    recall = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    f1 = float(2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    accuracy = float((tp + tn) / len(y_t)) if len(y_t) > 0 else 0.0
    return {
        "threshold": float(threshold),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "accuracy": accuracy,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "predicted_pos_rate": float(np.mean(y_pred)) if len(y_pred) > 0 else 0.0,
    }


def recall_at_fixed_precision(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    target_precision: float,
) -> dict[str, float]:
    """Find the lowest threshold achieving at least `target_precision` and return recall."""
    y_t = np.asarray(y_true, dtype=int)
    y_p = np.asarray(y_prob, dtype=float)
    unique_thresholds = np.sort(np.unique(y_p))

    best: dict[str, float] | None = None
    # Scan sorted probability cutoffs to find the lowest threshold meeting target_precision
    for thr in unique_thresholds:
        stats = precision_recall_f1_at_threshold(y_t, y_p, float(thr))
        if stats["tp"] > 0 and stats["precision"] >= target_precision:
            # Lowest threshold meeting target_precision maximizes recall
            best = stats
            break

    if best is None:
        # Fallback if no threshold reaches target_precision (e.g., constant baseline)
        return {
            "target_precision": float(target_precision),
            "threshold": float(np.max(y_p) + 1e-6) if len(y_p) else 1.0,
            "achieved_precision": 0.0,
            "recall": 0.0,
            "f1": 0.0,
        }
    return {
        "target_precision": float(target_precision),
        "threshold": best["threshold"],
        "achieved_precision": best["precision"],
        "recall": best["recall"],
        "f1": best["f1"],
    }


def tune_threshold_f1_with_min_precision(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    min_precision: float,
    default_threshold: float = 0.50,
    threshold_grid: list[float] | None = None,
) -> float:
    """
    Select operating threshold on a coarse grid maximizing F1 subject to `precision >= min_precision`.

    Why:
        Evaluating every raw probability float makes threshold selection jump
        wildly across a sparse score valley due to a single borderline sample
        (e.g. 0.134 vs. 0.400). Searching a coarse 0.05 probability grid (with
        ties broken toward the higher cutoff) produces a stable operating cutoff.
    """
    y_t = np.asarray(y_true, dtype=int)
    y_p = np.asarray(y_prob, dtype=float)
    # Evaluate each grid candidate and keep only cutoffs meeting the minimum precision floor
    candidates = [float(t) for t in threshold_grid] if threshold_grid else [round(0.30 + 0.05 * i, 2) for i in range(9)]
    feasible = []
    for thr in candidates:
        stats = precision_recall_f1_at_threshold(y_t, y_p, thr)
        if stats["tp"] > 0 and stats["precision"] >= min_precision:
            feasible.append(stats)
    if not feasible:
        return float(default_threshold)
    # Break identical/4-decimal F1 ties in favor of the higher probability cutoff
    best = max(feasible, key=lambda d: (round(d["f1"], 4), d["threshold"]))
    return float(best["threshold"])


def compute_precision_recall_curve(
    y_true: np.ndarray,
    y_prob: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (precision, recall, thresholds) arrays suitable for PR curve plotting."""
    y_t = np.asarray(y_true, dtype=int)
    y_p = np.asarray(y_prob, dtype=float)
    # Accumulate true positives per rank after sorting predictions from highest to lowest
    order = np.argsort(-y_p, kind="mergesort")
    y_sorted = y_t[order]
    p_sorted = y_p[order]

    tp = np.cumsum(y_sorted)
    ranks = np.arange(1, len(y_sorted) + 1, dtype=float)
    n_pos = float(np.sum(y_t))
    precisions = tp / ranks
    recalls = tp / n_pos if n_pos > 0 else np.zeros_like(tp, dtype=float)
    # Prepend anchor point (recall=0, precision=1) for clean step curve
    precisions = np.concatenate([[1.0], precisions])
    recalls = np.concatenate([[0.0], recalls])
    return precisions, recalls, p_sorted


def compute_calibration_bins(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 8,
) -> tuple[pd.DataFrame, float]:
    """Compute uniform probability calibration bins and Expected Calibration Error (ECE)."""
    y_t = np.asarray(y_true, dtype=float)
    y_p = np.asarray(y_prob, dtype=float)
    # Partition [0, 1] into uniform probability bins and accumulate weighted calibration gap
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    rows: list[dict[str, Any]] = []
    ece = 0.0
    n_total = len(y_t)

    for idx in range(n_bins):
        lo, hi = edges[idx], edges[idx + 1]
        mask = (y_p >= lo) & (y_p <= hi if idx == n_bins - 1 else y_p < hi)
        cnt = int(np.sum(mask))
        if cnt == 0:
            continue
        mean_pred = float(np.mean(y_p[mask]))
        frac_pos = float(np.mean(y_t[mask]))
        ece += (cnt / n_total) * abs(frac_pos - mean_pred)
        rows.append({
            "bin_idx": idx,
            "bin_range": f"[{lo:.2f}, {hi:.2f}]",
            "count": cnt,
            "mean_predicted_prob": round(mean_pred, 4),
            "observed_major_rate": round(frac_pos, 4),
        })
    return pd.DataFrame(rows), float(ece)


def evaluate_predictions(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float,
    fixed_precision_targets: list[float],
    calibration_bins: int = 8,
) -> dict[str, Any]:
    """Compute comprehensive imbalanced classification and calibration summary."""
    # 1. Core discrimination, calibration, and thresholded confusion metrics
    y_t = np.asarray(y_true, dtype=int)
    y_p = np.asarray(y_prob, dtype=float)
    thr_stats = precision_recall_f1_at_threshold(y_t, y_p, threshold)
    _, ece = compute_calibration_bins(y_t, y_p, n_bins=calibration_bins)

    out: dict[str, Any] = {
        "n_samples": int(len(y_t)),
        "n_positive": int(np.sum(y_t)),
        "positive_rate": round(float(np.mean(y_t)), 4),
        "pr_auc": round(compute_pr_auc(y_t, y_p), 4),
        "roc_auc": round(compute_roc_auc(y_t, y_p), 4),
        "brier_score": round(compute_brier_score(y_t, y_p), 4),
        "log_loss": round(compute_log_loss(y_t, y_p), 4),
        "ece": round(ece, 4),
        "operating_threshold": round(float(threshold), 4),
        "precision_at_thr": round(thr_stats["precision"], 4),
        "recall_at_thr": round(thr_stats["recall"], 4),
        "f1_at_thr": round(thr_stats["f1"], 4),
        "accuracy_at_thr": round(thr_stats["accuracy"], 4),
        "tp": thr_stats["tp"],
        "fp": thr_stats["fp"],
        "fn": thr_stats["fn"],
        "tn": thr_stats["tn"],
    }
    # 2. Compute Recall@FixedPrecision across each configured precision target (e.g. P65/P70/P75)
    for p_tgt in fixed_precision_targets:
        label = int(round(p_tgt * 100))
        rec_info = recall_at_fixed_precision(y_t, y_p, float(p_tgt))
        out[f"recall_at_p{label}"] = round(rec_info["recall"], 4)
        out[f"thr_at_p{label}"] = round(rec_info["threshold"], 4)
    return out


def error_analysis_by_group(
    df_eval: pd.DataFrame,
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float,
    group_col: str,
) -> pd.DataFrame:
    """Break down model errors (FP, FN, Precision, Recall, PR-AUC) by subgroup."""
    work = df_eval[[group_col]].copy()
    work["y_true"] = np.asarray(y_true, dtype=int)
    work["y_prob"] = np.asarray(y_prob, dtype=float)
    work["y_pred"] = (work["y_prob"] >= threshold).astype(int)

    # Group holdout rows by subgroup (event type, NERC region, interconnection) and score each slice
    rows: list[dict[str, Any]] = []
    for grp_val, grp_df in work.groupby(group_col, dropna=False):
        yt = grp_df["y_true"].to_numpy()
        yp = grp_df["y_prob"].to_numpy()
        stats = precision_recall_f1_at_threshold(yt, yp, threshold)
        has_both = len(np.unique(yt)) == 2
        rows.append({
            group_col: str(grp_val),
            "n_incidents": int(len(grp_df)),
            "actual_major": int(np.sum(yt)),
            "actual_major_pct": round(100.0 * float(np.mean(yt)), 1),
            "mean_pred_prob_pct": round(100.0 * float(np.mean(yp)), 1),
            "pr_auc": round(compute_pr_auc(yt, yp), 4) if has_both else np.nan,
            "precision": round(stats["precision"], 4),
            "recall": round(stats["recall"], 4),
            "tp": stats["tp"],
            "fp": stats["fp"],
            "fn": stats["fn"],
            "tn": stats["tn"],
        })
    res = pd.DataFrame(rows).sort_values(["n_incidents", "actual_major"], ascending=False)
    return res.reset_index(drop=True)

"""
EDA Visual Diagnostics: Variable Distributions, Boxplots (Min/Max), & Time Series.

Purpose:
    Generate visual exploratory plots across all 6 years (2020-2025) of DOE
    Form OE-417 records:
    1. Boxplots for numeric impact and causal t0 variables with explicit Min,
       Q25, Median, Q75, and Max annotations.
    2. Distribution plots (histograms on log10 scale for heavy-tailed impacts +
       frequency/Major-rate bars for key categorical variables).
    3. Monthly time series (2020-2025) of filing volume, Major outage count,
       and Major rate across the 2024 schema shift.
"""

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from code.utils.config_loader import load_config
from code.utils.io_helpers import ensure_parent_dir
from code.utils.logger import get_logger


def _fmt_num(val: float) -> str:
    """Format compact numbers for boxplot annotations."""
    if abs(val) >= 1_000_000:
        return f"{val / 1_000_000:.1f}M"
    if abs(val) >= 1_000:
        return f"{val / 1_000:.1f}k"
    if abs(val - round(val)) < 1e-3:
        return f"{int(round(val))}"
    return f"{val:.2f}"


def generate_eda_plots(cfg: dict[str, Any]) -> list[Path]:
    """Generate boxplots, variable distribution grids, and 2020-2025 monthly time series."""
    logger = get_logger("plot_eda_distributions", cfg)
    summary_dir: Path = cfg["_resolved_paths"]["summary_dir"]
    plots_dir: Path = cfg["_resolved_paths"]["plots_dir"]
    plot_cfg = cfg["plotting"]
    dpi = int(plot_cfg["dpi"])
    target_col = str(cfg["target"]["target_col"])

    cleaned_df = pd.read_csv(summary_dir / cfg["cleaning"]["cleaned_dataset_file"])
    feat_df = pd.read_csv(summary_dir / cfg["features"]["feature_matrix_file"])
    merged_df = feat_df.merge(
        cleaned_df[["incident_id", "cust_num", "mw_num", "duration_hours"]],
        on="incident_id",
        how="left",
    )
    merged_df["start_dt"] = pd.to_datetime(merged_df["start_dt"])

    saved: list[Path] = []

    # ------------------------------------------------------------------
    # 1. Numeric Variable Boxplots (with Min, Median, Q75, Max callouts)
    # ------------------------------------------------------------------
    cust_pos = merged_df["cust_num"].dropna()
    mw_pos = merged_df["mw_num"].dropna()
    dur_valid = merged_df["duration_hours"].dropna()

    box_specs = [
        ("Customers Affected\n(log10(x+1), raw Min/Max shown)", np.log10(cust_pos.clip(lower=0) + 1.0), cust_pos),
        ("Demand Loss MW\n(log10(x+1), raw Min/Max shown)", np.log10(mw_pos.clip(lower=0) + 1.0), mw_pos),
        ("Duration Hours\n(log10(x+1) for >=0; 1 neg=-0.017h)", np.log10(dur_valid[dur_valid >= 0] + 1.0), dur_valid),
        ("States Mentioned\n(num_states)", merged_df["num_states"], merged_df["num_states"]),
        ("Event Tags per Filing\n(num_event_types)", merged_df["num_event_types"], merged_df["num_event_types"]),
        ("Day of Week (0=Mon..6=Sun)\n(day_of_week)", merged_df["day_of_week"], merged_df["day_of_week"]),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(13.5, 7.8))
    for ax, (title, plot_vals, raw_vals) in zip(axes.flat, box_specs):
        ax.boxplot(
            plot_vals.to_numpy(dtype=float),
            vert=True,
            widths=0.45,
            patch_artist=True,
            boxprops={"facecolor": "#5dade2", "alpha": 0.75},
            medianprops={"color": "#c0392b", "linewidth": 2.0},
            flierprops={"marker": "o", "markersize": 3.2, "alpha": 0.45, "markerfacecolor": "#34495e"},
        )
        vmin = float(raw_vals.min())
        q25 = float(raw_vals.quantile(0.25))
        med = float(raw_vals.median())
        q75 = float(raw_vals.quantile(0.75))
        vmax = float(raw_vals.max())
        stats_txt = (
            f"Min: {_fmt_num(vmin)}\n"
            f"Q25: {_fmt_num(q25)}\n"
            f"Med: {_fmt_num(med)}\n"
            f"Q75: {_fmt_num(q75)}\n"
            f"Max: {_fmt_num(vmax)}"
        )
        ax.text(
            1.28,
            0.5,
            stats_txt,
            transform=ax.get_yaxis_transform(),
            fontsize=8.2,
            va="center",
            bbox={"boxstyle": "round,pad=0.35", "facecolor": "#f8f9f9", "edgecolor": "#bdc3c7"},
        )
        ax.set_xlim(0.55, 1.85)
        ax.set_xticks([1])
        ax.set_xticklabels([""])
        ax.set_title(title, fontsize=9.5)
        ax.grid(axis="y", alpha=0.25)

    fig.suptitle("DOE OE-417 Numeric Variables: Boxplots with Min / Quartiles / Max (2020–2025)", fontsize=12.5, y=0.98)
    p1 = ensure_parent_dir(plots_dir / plot_cfg["eda_boxplots_plot"])
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(p1, dpi=dpi)
    plt.close(fig)
    saved.append(p1)

    # ------------------------------------------------------------------
    # 2. Distributions of Key Numeric & Categorical Variables
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(2, 3, figsize=(14.0, 8.2))

    # (a) Customers Affected log10 histogram + Major threshold line
    ax = axes[0, 0]
    ax.hist(np.log10(cust_pos.clip(lower=0) + 1.0), bins=28, color="#2980b9", alpha=0.82, edgecolor="white")
    ax.axvline(np.log10(50_000 + 1.0), color="#c0392b", linestyle="--", linewidth=1.8, label="Major >= 50k")
    ax.set_title(f"Customers Affected\n(valid={len(cust_pos):,}, NaN={merged_df['cust_num'].isna().sum():,})", fontsize=10)
    ax.set_xlabel("log10(Customers + 1)")
    ax.set_ylabel("Incidents")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.2)

    # (b) Demand Loss MW log10 histogram + Major threshold line
    ax = axes[0, 1]
    ax.hist(np.log10(mw_pos.clip(lower=0) + 1.0), bins=28, color="#16a085", alpha=0.82, edgecolor="white")
    ax.axvline(np.log10(300 + 1.0), color="#c0392b", linestyle="--", linewidth=1.8, label="Major >= 300 MW")
    ax.set_title(f"Demand Loss (MW)\n(valid={len(mw_pos):,}, NaN={merged_df['mw_num'].isna().sum():,})", fontsize=10)
    ax.set_xlabel("log10(Demand Loss MW + 1)")
    ax.set_ylabel("Incidents")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.2)

    # (c) Duration Hours distribution (0 to P95 clipped for readability)
    ax = axes[0, 2]
    dur_nonneg = dur_valid[dur_valid >= 0]
    p95_dur = float(dur_nonneg.quantile(0.95))
    ax.hist(dur_nonneg.clip(upper=p95_dur), bins=28, color="#8e44ad", alpha=0.82, edgecolor="white")
    ax.set_title(f"Restoration Duration (h)\n(clipped at P95={p95_dur:.1f}h)", fontsize=10)
    ax.set_xlabel("Duration (Hours)")
    ax.set_ylabel("Incidents")
    ax.grid(alpha=0.2)

    # (d) Primary Event Type counts + Major count
    ax = axes[1, 0]
    evt_grp = merged_df.groupby("primary_event_type")[target_col].agg(total="count", major="sum").sort_values("total")
    ax.barh(evt_grp.index, evt_grp["total"], color="#bdc3c7", label="Non-Major")
    ax.barh(evt_grp.index, evt_grp["major"], color="#e74c3c", label="Major")
    ax.set_title("Primary Event Type Distribution")
    ax.set_xlabel("Incidents (2020–2025)")
    ax.legend(fontsize=8)
    ax.grid(axis="x", alpha=0.2)

    # (e) Primary NERC Region counts + Major count
    ax = axes[1, 1]
    nerc_grp = merged_df.groupby("primary_nerc_region")[target_col].agg(total="count", major="sum").sort_values("total")
    ax.barh(nerc_grp.index, nerc_grp["total"], color="#bdc3c7", label="Non-Major")
    ax.barh(nerc_grp.index, nerc_grp["major"], color="#e74c3c", label="Major")
    ax.set_title("NERC Region Distribution (2024-25 Imputed)")
    ax.set_xlabel("Incidents (2020–2025)")
    ax.legend(fontsize=8)
    ax.grid(axis="x", alpha=0.2)

    # (f) Season & Time of Day Major rate (%)
    ax = axes[1, 2]
    st_grp = merged_df.groupby(["season", "time_of_day"])[target_col].mean().unstack() * 100.0
    st_grp = st_grp.reindex(index=["winter", "spring", "summer", "fall"], columns=["night", "morning", "afternoon", "evening"])
    im = ax.imshow(st_grp.to_numpy(), cmap="YlOrRd", aspect="auto", vmin=0, vmax=50)
    ax.set_xticks(range(len(st_grp.columns)))
    ax.set_xticklabels(st_grp.columns, fontsize=8.5)
    ax.set_yticks(range(len(st_grp.index)))
    ax.set_yticklabels(st_grp.index, fontsize=8.5)
    for r_idx in range(len(st_grp.index)):
        for c_idx in range(len(st_grp.columns)):
            val = st_grp.iloc[r_idx, c_idx]
            ax.text(c_idx, r_idx, f"{val:.1f}%", ha="center", va="center", fontsize=8, color="black")
    ax.set_title("Major Incident Rate (%) by Season & Time of Day")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    fig.suptitle("DOE OE-417 Variable Distributions & Major Rates (2020–2025, n=2,440)", fontsize=12.5, y=0.98)
    p2 = ensure_parent_dir(plots_dir / plot_cfg["eda_distributions_plot"])
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(p2, dpi=dpi)
    plt.close(fig)
    saved.append(p2)

    # ------------------------------------------------------------------
    # 3. Monthly Time Series (2020–2025): Filings, Major Count, Major %
    # ------------------------------------------------------------------
    ts_work = merged_df.copy()
    ts_work["month_dt"] = ts_work["start_dt"].dt.to_period("M").dt.to_timestamp()
    monthly = (
        ts_work.groupby("month_dt")
        .agg(
            total_filings=("incident_id", "count"),
            major_incidents=(target_col, "sum"),
        )
        .reset_index()
        .sort_values("month_dt")
    )
    monthly["major_rate_pct"] = 100.0 * monthly["major_incidents"] / monthly["total_filings"]
    schema_shift_dt = pd.Timestamp("2024-01-01")

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12.2, 6.8), sharex=True, gridspec_kw={"height_ratios": [1.35, 1.0]})

    ax1.plot(monthly["month_dt"], monthly["total_filings"], color="#34495e", linewidth=1.9, marker="o", markersize=3.2, label="Total Cleaned Filings")
    ax1.fill_between(monthly["month_dt"], monthly["major_incidents"], color="#e74c3c", alpha=0.25)
    ax1.plot(monthly["month_dt"], monthly["major_incidents"], color="#c0392b", linewidth=2.0, marker="s", markersize=3.2, label="Major Incidents (>=50k cust or >=300 MW)")
    ax1.axvline(schema_shift_dt, color="#7f8c8d", linestyle="--", linewidth=1.4, label="2024 DOE Schema Drift")

    # Annotate top 3 peak months cleanly
    top_peaks = monthly.nlargest(3, "total_filings")
    for _, pk in top_peaks.iterrows():
        ax1.annotate(
            f"{pk['month_dt'].strftime('%Y-%m')}\n({int(pk['total_filings'])} total / {int(pk['major_incidents'])} maj)",
            xy=(pk["month_dt"], pk["total_filings"]),
            xytext=(0, 8),
            textcoords="offset points",
            ha="center",
            fontsize=7.8,
            color="#2c3e50",
        )
    ax1.set_ylabel("Monthly Incidents")
    ax1.set_title("DOE Form OE-417 Monthly Time Series (2020–2025): Outage Volume & Major Incidents")
    ax1.legend(loc="upper right", fontsize=8.5)
    ax1.grid(alpha=0.25)
    ax1.set_ylim(0, max(monthly["total_filings"]) * 1.25)

    overall_rate = 100.0 * merged_df[target_col].mean()
    ax2.plot(monthly["month_dt"], monthly["major_rate_pct"], color="#2980b9", linewidth=1.8, marker="o", markersize=3.0, label="Monthly Major Rate (%)")
    ax2.axhline(overall_rate, color="#27ae60", linestyle=":", linewidth=1.6, label=f"6-Year Mean ({overall_rate:.1f}%)")
    ax2.axvline(schema_shift_dt, color="#7f8c8d", linestyle="--", linewidth=1.4)
    ax2.set_ylabel("Major Rate (%)")
    ax2.set_xlabel("Event Month")
    ax2.set_ylim(0, 80)
    ax2.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1, 7]))
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    ax2.legend(loc="upper right", fontsize=8.5)
    ax2.grid(alpha=0.25)

    p3 = ensure_parent_dir(plots_dir / plot_cfg["eda_timeseries_plot"])
    fig.tight_layout()
    fig.savefig(p3, dpi=dpi)
    plt.close(fig)
    saved.append(p3)

    logger.info("Generated %d EDA distribution/boxplot/time-series plots in %s", len(saved), plots_dir)
    return saved


if __name__ == "__main__":
    configuration = load_config()
    generate_eda_plots(configuration)

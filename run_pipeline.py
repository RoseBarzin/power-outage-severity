"""
Master End-to-End Pipeline Runner for DOE OE-417 Power Outage Severity.

Purpose:
    Provide a single reproducible CLI command that executes the entire pipeline
    from raw DOE Form OE-417 workbooks to cleaned datasets, causal t0 features,
    temporal/cluster-CV model training, 2025 holdout evaluation, joblib model
    serialization, run registry logging, and diagnostic plots.

Usage:
    python run_pipeline.py
    python run_pipeline.py --steps clean features train plot
    python run_pipeline.py --force-download
"""

import argparse
from typing import Any

from code.modeling.audit_and_ci import run_audit_and_ci
from code.modeling.train_and_evaluate import run_training_and_evaluation
from code.plotting.plot_eda_distributions import generate_eda_plots
from code.plotting.plot_results import generate_all_plots
from code.preprocessing.clean_and_validate import clean_and_validate_data
from code.preprocessing.download_oe417 import download_all_years
from code.preprocessing.eda_oe417 import run_eda
from code.preprocessing.engineer_features import build_feature_matrix
from code.preprocessing.export_combined_eda import export_combined_eda
from code.utils.config_loader import load_config
from code.utils.logger import get_logger

ALL_STEPS = ["download", "eda", "clean", "features", "train", "plot"]


def run_full_pipeline(
    cfg: dict[str, Any],
    steps: list[str],
    force_download: bool = False,
) -> None:
    """Execute selected pipeline stages in strict dependency order."""
    logger = get_logger("run_pipeline", cfg)
    logger.info("Starting pipeline run (version=%s, steps=%s)", cfg["project"]["version"], steps)

    cleaned_df = None
    feature_df = None

    # Stage 1: Fetch official DOE OE-417 annual Excel files into inputs/doe_oe417/
    if "download" in steps:
        # Uses locally cached workbooks by default unless --force-download is requested
        download_all_years(cfg, force=force_download)

    # Stage 2: Profile raw files for schema drift, zeros/"Unknown", and text leakage clues
    if "eda" in steps:
        run_eda(cfg)

    # Stage 3: Deduplicate, normalize timestamps/regions/event types, and label Major target
    if "clean" in steps:
        cleaned_df = clean_and_validate_data(cfg)

    # Stage 4: Build causal t0 feature matrix + unified 6-year EDA summary workbook
    if "features" in steps:
        feature_df = build_feature_matrix(cfg, cleaned_df=cleaned_df)
        export_combined_eda(cfg)

    # Stage 5: Run cluster CV, forward checks, 2025 holdout scoring, audits, and save .joblib
    if "train" in steps:
        run_training_and_evaluation(cfg, feature_df=feature_df)
        run_audit_and_ci(cfg)

    # Stage 6: Export EDA and diagnostic plots to outputs/plots/
    if "plot" in steps:
        generate_eda_plots(cfg)
        generate_all_plots(cfg)

    logger.info("Pipeline finished successfully.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run DOE OE-417 Power Outage Severity ML Pipeline.")
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Optional path to YAML config file (defaults to project config.yaml).",
    )
    parser.add_argument(
        "--steps",
        nargs="+",
        choices=ALL_STEPS,
        default=ALL_STEPS,
        help="Pipeline steps to execute in order (default: all steps).",
    )
    parser.add_argument(
        "--force-download",
        action="store_true",
        help="Re-download DOE OE-417 Excel workbooks even if cached locally.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    configuration = load_config(args.config)
    run_full_pipeline(configuration, steps=args.steps, force_download=args.force_download)

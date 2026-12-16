"""Download DOE Form OE-417 Annual Summary workbooks defined in config.yaml."""

from pathlib import Path
from typing import Any

import pandas as pd

from code.utils.config_loader import load_config
from code.utils.io_helpers import download_binary, save_csv
from code.utils.logger import get_logger


def build_annual_filename(year: int, xlsx_start_year: int) -> str:
    """Return official DOE OE-417 summary filename for the given year."""
    ext = "xlsx" if year >= xlsx_start_year else "xls"
    return f"{year}_Annual_Summary.{ext}"


def download_all_years(cfg: dict[str, Any], force: bool = False) -> pd.DataFrame:
    """Download configured OE-417 annual Excel files into inputs/doe_oe417/."""
    logger = get_logger("download_oe417", cfg)
    ingest_cfg = cfg["data_ingestion"]
    raw_dir: Path = cfg["_resolved_paths"]["raw_data_dir"]
    summary_dir: Path = cfg["_resolved_paths"]["summary_dir"]
    base_url = str(ingest_cfg["base_url"]).rstrip("/")
    xlsx_start_year = int(ingest_cfg["xlsx_start_year"])
    timeout = int(ingest_cfg.get("timeout_seconds", 30))
    user_agent = str(ingest_cfg.get("user_agent", "Mozilla/5.0"))

    # Iterate over all configured years and download missing workbooks (or reuse cached files)
    records: list[dict[str, Any]] = []
    for year in ingest_cfg["years"]:
        fname = build_annual_filename(int(year), xlsx_start_year)
        dest = raw_dir / fname
        url = f"{base_url}/{fname}"
        status = "cached"
        if force or not dest.exists() or dest.stat().st_size == 0:
            download_binary(url, dest, timeout=timeout, user_agent=user_agent, logger=logger)
            status = "downloaded"
        else:
            logger.info("Using cached file %s (%d bytes)", fname, dest.stat().st_size)

        records.append({
            "year": int(year),
            "filename": fname,
            "url": url,
            "status": status,
            "size_bytes": dest.stat().st_size,
        })

    # Record file status and sizes into ingestion_summary.csv for provenance
    summary_df = pd.DataFrame(records)
    save_csv(summary_df, summary_dir / "ingestion_summary.csv", logger=logger)
    return summary_df


if __name__ == "__main__":
    configuration = load_config()
    download_all_years(configuration)

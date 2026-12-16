"""Centralized file I/O helpers with directory creation, error handling, and logging."""

import json
import logging
from pathlib import Path
from typing import Any
import urllib.request

import joblib
import pandas as pd


def ensure_parent_dir(path: str | Path) -> Path:
    """Create parent directories for a target file path if needed."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def download_binary(
    url: str,
    dest_path: str | Path,
    timeout: int = 30,
    user_agent: str = "Mozilla/5.0",
    logger: logging.Logger | None = None,
) -> Path:
    """Download a binary file safely with atomic temp write and logging."""
    dest = ensure_parent_dir(dest_path)
    tmp = dest.with_suffix(dest.suffix + ".tmp")
    req = urllib.request.Request(url, headers={"User-Agent": user_agent})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = resp.read()
        tmp.write_bytes(data)
        tmp.replace(dest)
        if logger:
            logger.info("Downloaded %s (%d bytes) -> %s", url, len(data), dest.name)
        return dest
    except Exception:
        if tmp.exists():
            tmp.unlink()
        if logger:
            logger.exception("Failed downloading %s", url)
        raise


def read_excel_raw(
    path: str | Path,
    header: int | None = None,
    logger: logging.Logger | None = None,
) -> pd.DataFrame:
    """Read an .xls or .xlsx Excel sheet with the appropriate engine."""
    p = Path(path)
    engine = "openpyxl" if p.suffix.lower() == ".xlsx" else "xlrd"
    try:
        df = pd.read_excel(p, header=header, engine=engine)
        if logger:
            logger.info("Read Excel %s (%d rows, %d cols)", p.name, len(df), len(df.columns))
        return df
    except Exception:
        if logger:
            logger.exception("Failed reading Excel file %s", p)
        raise


def save_csv(
    df: pd.DataFrame,
    path: str | Path,
    logger: logging.Logger | None = None,
) -> Path:
    """Write a DataFrame to CSV after creating parent directories."""
    p = ensure_parent_dir(path)
    try:
        df.to_csv(p, index=False, encoding="utf-8")
    except PermissionError as exc:
        raise PermissionError(
            f"Cannot write {p}. If this CSV is open in Excel or another viewer, close it and re-run."
        ) from exc
    if logger:
        logger.info("Saved CSV %s (%d rows)", p.name, len(df))
    return p


def save_joblib(
    payload: Any,
    path: str | Path,
    logger: logging.Logger | None = None,
) -> Path:
    """Serialize a Python/model artifact to disk via joblib."""
    p = ensure_parent_dir(path)
    joblib.dump(payload, p, compress=3)
    if logger:
        logger.info("Saved joblib artifact %s", p.name)
    return p


def load_joblib(path: str | Path) -> Any:
    """Load a serialized joblib model artifact from disk."""
    return joblib.load(Path(path))


def save_json(
    payload: Any,
    path: str | Path,
    logger: logging.Logger | None = None,
) -> Path:
    """Write JSON payload to disk after creating parent directories."""
    p = ensure_parent_dir(path)
    p.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    if logger:
        logger.info("Saved JSON %s", p.name)
    return p


def save_excel_sheets(
    sheets: dict[str, pd.DataFrame],
    path: str | Path,
    logger: logging.Logger | None = None,
) -> Path:
    """Write multiple DataFrames to named sheets in one .xlsx workbook."""
    p = ensure_parent_dir(path)
    try:
        with pd.ExcelWriter(p, engine="openpyxl") as writer:
            for sheet_name, df in sheets.items():
                df.to_excel(writer, sheet_name=sheet_name[:31], index=False)
    except PermissionError as exc:
        raise PermissionError(
            f"Cannot write {p}. If this workbook is open in Excel, close it and re-run."
        ) from exc
    if logger:
        logger.info("Saved Excel workbook %s (%d sheets)", p.name, len(sheets))
    return p

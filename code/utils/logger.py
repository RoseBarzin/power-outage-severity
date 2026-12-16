"""Centralized rotating-file and console logger configured from config.yaml."""

import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Any


def get_logger(name: str, cfg: dict[str, Any] | None = None) -> logging.Logger:
    """Return a configured logger writing to logs/<filename> and stdout."""
    # Reuse existing handler setup so repeated get_logger() calls never duplicate lines
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger

    # Configure stream handler (stdout) plus optional rotating log file under logs/
    log_cfg = (cfg or {}).get("logging", {})
    level_name = str(log_cfg.get("level", "INFO")).upper()
    level = getattr(logging, level_name, logging.INFO)
    logger.setLevel(level)

    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(name)s | %(message)s")

    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(fmt)
    logger.addHandler(stream_handler)

    if cfg and "_resolved_paths" in cfg:
        logs_dir: Path = cfg["_resolved_paths"]["logs_dir"]
        logs_dir.mkdir(parents=True, exist_ok=True)
        log_path = logs_dir / str(log_cfg.get("filename", "pipeline.log"))
        file_handler = RotatingFileHandler(
            log_path,
            maxBytes=int(log_cfg.get("max_bytes", 5_242_880)),
            backupCount=int(log_cfg.get("backup_count", 3)),
            encoding="utf-8",
        )
        file_handler.setFormatter(fmt)
        logger.addHandler(file_handler)

    logger.propagate = False
    return logger

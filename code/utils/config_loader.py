"""Centralized YAML configuration loader with dynamic project-root path resolution."""

from pathlib import Path
from typing import Any
import yaml


def get_project_root() -> Path:
    """Return the root directory of the power_outage_severity project."""
    return Path(__file__).resolve().parents[2]


def load_config(config_path: str | Path | None = None) -> dict[str, Any]:
    """Load config.yaml and attach resolved absolute paths under `_resolved_paths`."""
    # Read YAML parameters once and attach absolute paths relative to project_root
    root = get_project_root()
    cfg_file = Path(config_path) if config_path else root / "config.yaml"
    with open(cfg_file, "r", encoding="utf-8") as fh:
        cfg: dict[str, Any] = yaml.safe_load(fh)

    # Resolve every relative path configured under `paths:` into an absolute Path
    resolved: dict[str, Path] = {"project_root": root}
    for key, rel_val in cfg.get("paths", {}).items():
        resolved[key] = (root / rel_val).resolve()
    cfg["_resolved_paths"] = resolved
    return cfg

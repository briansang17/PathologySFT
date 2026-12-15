"""Configuration loading, validation, and snapshot saving for CEOA.

Example usage:
    python -c "from src.config import load_config; cfg = load_config(); print(cfg['project'])"
"""

from __future__ import annotations

import copy
import logging
from pathlib import Path
from typing import Any, Dict, Optional

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = REPO_ROOT / "configs" / "default_config.yaml"


def load_config(config_path: Optional[str | Path] = None) -> Dict[str, Any]:
    """Load YAML experiment configuration and resolve relative repository paths.

    Args:
        config_path: Optional path to a YAML configuration file. Defaults to
            `configs/default_config.yaml`.

    Returns:
        Dictionary containing the loaded configuration with resolved paths.
    """
    path = Path(config_path) if config_path else DEFAULT_CONFIG_PATH
    if not path.is_absolute():
        path = (REPO_ROOT / path).resolve()
    if not path.exists():
        raise FileNotFoundError(f"Configuration file not found: {path}")

    with path.open("r", encoding="utf-8") as fh:
        cfg: Dict[str, Any] = yaml.safe_load(fh)

    cfg["_meta"] = {
        "config_path": str(path),
        "repo_root": str(REPO_ROOT),
    }
    return cfg


def resolve_path(cfg: Dict[str, Any], path_key: str) -> Path:
    """Resolve a configured directory path relative to the repository root.

    Args:
        cfg: Loaded configuration dictionary.
        path_key: Key inside `cfg['paths']`.

    Returns:
        Absolute Path object, created if it is a workspace output directory.
    """
    repo_root = Path(cfg["_meta"]["repo_root"])
    raw_val = cfg["paths"][path_key]
    resolved = Path(raw_val)
    if not resolved.is_absolute():
        resolved = (repo_root / resolved).resolve()
    return resolved


def save_config_snapshot(cfg: Dict[str, Any], output_path: str | Path) -> Path:
    """Persist the exact active configuration parameters for experiment reproducibility.

    Args:
        cfg: Active configuration dictionary.
        output_path: Destination YAML file path.

    Returns:
        Path to the saved YAML snapshot.
    """
    dest = Path(output_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    clean_cfg = copy.deepcopy(cfg)
    with dest.open("w", encoding="utf-8") as fh:
        yaml.safe_dump(clean_cfg, fh, sort_keys=False)
    logging.getLogger("ceoa").info("Saved resolved config snapshot to %s", dest)
    return dest

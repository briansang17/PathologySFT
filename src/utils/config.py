"""Load YAML configs and resolve paths relative to the repository root."""

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]


def load_config(path: str | Path) -> dict:
    """Load a YAML config. Relative paths inside it stay unresolved until `resolve_path`.

    Example:
        python -c "from utils.config import load_config; print(load_config('configs/data.yaml')['seed'])"
    """
    config_path = Path(path)
    if not config_path.is_absolute():
        config_path = ROOT / config_path
    with config_path.open("r", encoding="utf-8") as handle:
        loaded = yaml.safe_load(handle)
    if not isinstance(loaded, dict):
        raise ValueError(f"Config must be a mapping: {config_path}")
    loaded["_config_path"] = str(config_path)
    return loaded


def resolve_path(value: str | Path) -> Path:
    """Resolve a config path against the repository root."""
    path = Path(value)
    if path.is_absolute():
        return path
    return ROOT / path

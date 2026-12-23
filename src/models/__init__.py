"""Model registry and Apple Silicon (Mac M1 16 GB) hardware compatibility helpers."""

from __future__ import annotations

import platform
from pathlib import Path
from typing import Any

import psutil
import yaml

from utils.config import resolve_path


def load_model_registry(path: str | Path = "configs/models/slm_registry.yaml") -> dict[str, Any]:
    """Load the YAML model registry."""
    resolved = resolve_path(path)
    return yaml.safe_load(resolved.read_text(encoding="utf-8")) or {}


def get_model_spec(model_key: str, path: str | Path = "configs/models/slm_registry.yaml") -> dict[str, Any]:
    """Return a single model specification by registry key."""
    registry = load_model_registry(path).get("models", {})
    if model_key not in registry:
        raise KeyError(f"Unknown model key '{model_key}'. Available: {sorted(registry)}")
    return dict(registry[model_key])


def detect_hardware_profile() -> dict[str, Any]:
    """Return a CPU-safe hardware summary without triggering Metal initialization."""
    vm = psutil.virtual_memory()
    is_arm_mac = platform.system() == "Darwin" and platform.machine() == "arm64"
    return {
        "system": platform.system(),
        "machine": platform.machine(),
        "python": platform.python_version(),
        "is_apple_silicon": is_arm_mac,
        "unified_memory_gib": round(vm.total / (1024**3), 2),
        "available_memory_gib": round(vm.available / (1024**3), 2),
        "recommended_backend": "mlx" if is_arm_mac else "cpu_fallback",
        "recommended_batch_size": 1,
        "recommended_grad_accumulation": 4,
        "recommended_max_seq_length": 1024,
    }


__all__ = ["detect_hardware_profile", "get_model_spec", "load_model_registry"]

"""Shared reproducibility, logging, memory, and checkpoint utilities for CEOA.

Example usage:
    python -c "from src.utils import set_seed, setup_logging; set_seed(42); log = setup_logging(); log.info('Ready')"
"""

from __future__ import annotations

import gc
import json
import logging
import os
import platform
import random
import sys
from pathlib import Path
from typing import Any, Dict

import numpy as np
import psutil
import torch


def setup_logging(level: str = "INFO", log_file: str | Path | None = None) -> logging.Logger:
    """Configure consistent console and optional file logging.

    Args:
        level: Logging level name (e.g., "INFO", "DEBUG").
        log_file: Optional path to append log messages.

    Returns:
        Configured root package logger named `ceoa`.
    """
    logger = logging.getLogger("ceoa")
    logger.setLevel(getattr(logging, level.upper(), logging.INFO))
    logger.handlers.clear()

    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)

    if log_file is not None:
        log_path = Path(log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_path, encoding="utf-8")
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    return logger


def set_seed(seed: int = 42, num_threads: int = 4) -> None:
    """Set deterministic random seeds across Python, NumPy, and PyTorch.

    Args:
        seed: Integer random seed.
        num_threads: CPU thread count for PyTorch intra-op parallelism.
    """
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    effective_threads = max(1, int(num_threads))
    if platform.system() == "Darwin" and "lightgbm" in sys.modules:
        # Avoid macOS arm64 OpenMP threadpool contention when PyTorch and LightGBM share a process.
        effective_threads = 1
    torch.set_num_threads(effective_threads)


def get_device(requested: str = "cpu") -> torch.device:
    """Return a validated PyTorch device honoring CPU-first execution.

    Args:
        requested: Preferred device string ("cpu", "mps", "cuda").

    Returns:
        Selected `torch.device`.
    """
    req = (requested or "cpu").lower()
    if req == "mps" and torch.backends.mps.is_available():
        return torch.device("mps")
    if req == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def get_memory_usage_mb() -> float:
    """Return current process resident set size (RSS) memory in megabytes."""
    proc = psutil.Process(os.getpid())
    return float(proc.memory_info().rss) / (1024.0 * 1024.0)


def release_memory() -> None:
    """Trigger garbage collection and clear accelerator caches to keep RAM low on M1."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    if hasattr(torch, "mps") and torch.backends.mps.is_available():
        try:
            torch.mps.empty_cache()
        except Exception:
            pass


def materialize_model_weights(model: torch.nn.Module) -> torch.nn.Module:
    """Clone mmap-backed safetensors weights into contiguous RAM buffers for macOS arm64 stability."""
    with torch.no_grad():
        for param in model.parameters():
            param.data = param.data.contiguous().clone()
        for buf in model.buffers():
            buf.data = buf.data.contiguous().clone()
    return model


def save_json(data: Dict[str, Any], path: str | Path) -> Path:
    """Write a JSON artifact with UTF-8 encoding and clean indentation."""
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=2, default=str)
    return dest


def load_json(path: str | Path) -> Dict[str, Any]:
    """Read a JSON artifact from disk."""
    with Path(path).open("r", encoding="utf-8") as fh:
        return json.load(fh)


def directory_size_mb(path: str | Path) -> float:
    """Compute total disk size of a file or directory in megabytes."""
    target = Path(path)
    if not target.exists():
        return 0.0
    if target.is_file():
        return target.stat().st_size / (1024.0 * 1024.0)
    total = sum(p.stat().st_size for p in target.rglob("*") if p.is_file())
    return total / (1024.0 * 1024.0)

"""Run manifest and resolved configuration writer for reproducibility (Section 4).

Records experiment ID, model ID and HF cache revision, adapter path and SHA-256,
quantization, tokenizer, dataset version/split and exact example/patient IDs, seed,
prompt version and SHA-256, full sampling and strategy config, git commit, and
host hardware telemetry.

Example:
    PYTHONPATH=tts/src:src .venv/bin/python -c "from tts.manifest import collect_hardware_info; print(collect_hardware_info())"
"""

from __future__ import annotations

import datetime
import hashlib
import json
import platform
import subprocess
from pathlib import Path
from typing import Any

import psutil
import yaml


def sha256_file(path: str | Path | None) -> str | None:
    """Return hex SHA-256 of a file on disk, or None if absent."""
    if not path:
        return None
    p = Path(path)
    if not p.exists() or not p.is_file():
        return None
    digest = hashlib.sha256()
    with p.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def resolve_hf_cached_revision(model_id: str) -> str:
    """Resolve local Hugging Face Hub snapshot commit hash if present, else 'UNKNOWN'."""
    local_path = Path(model_id)
    if local_path.exists():
        cfg = local_path / "config.json"
        return sha256_file(cfg) or "local_dir"
    sanitized = model_id.replace("/", "--")
    ref_main = Path.home() / ".cache" / "huggingface" / "hub" / f"models--{sanitized}" / "refs" / "main"
    if ref_main.exists():
        rev = ref_main.read_text(encoding="utf-8").strip()
        if rev:
            return rev
    return "UNKNOWN"


def inspect_adapter_hashes(adapter_path: str | Path | None) -> dict[str, Any]:
    """Compute SHA-256 hashes for adapter weights and config when an adapter is used."""
    if not adapter_path:
        return {
            "adapter_attached": False,
            "adapter_path": None,
            "weights_sha256": "NONE",
            "config_sha256": "NONE",
        }
    adir = Path(adapter_path)
    weights = adir / "adapters.safetensors"
    if not weights.exists():
        weights = adir / "adapter_model.safetensors"
    cfg = adir / "adapter_config.json"
    return {
        "adapter_attached": True,
        "adapter_path": str(adir),
        "weights_sha256": sha256_file(weights) or "MISSING",
        "config_sha256": sha256_file(cfg) or "MISSING",
    }


def collect_git_info(repo_root: Path) -> dict[str, Any]:
    """Return current git HEAD commit hash and working-tree dirty state."""
    try:
        head = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=repo_root,
            capture_output=True,
            text=True,
            check=False,
        )
        status = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=repo_root,
            capture_output=True,
            text=True,
            check=False,
        )
        return {
            "commit": head.stdout.strip() if head.returncode == 0 else "UNKNOWN",
            "dirty": bool(status.stdout.strip()) if status.returncode == 0 else None,
        }
    except Exception:
        return {"commit": "UNKNOWN", "dirty": None}


def collect_hardware_info() -> dict[str, Any]:
    """Record Apple Silicon / host OS, Python version, and unified RAM telemetry."""
    vm = psutil.virtual_memory()
    info: dict[str, Any] = {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "python_version": platform.python_version(),
        "total_ram_gib": round(vm.total / (1024**3), 2),
        "available_ram_gib": round(vm.available / (1024**3), 2),
    }
    try:
        import mlx.core as mx
        import mlx_lm

        info["mlx_version"] = getattr(mx, "__version__", "unknown")
        info["mlx_lm_version"] = getattr(mlx_lm, "__version__", "unknown")
    except Exception:
        pass
    return info


def write_manifest_and_config(
    *,
    out_dir: Path,
    experiment_id: str,
    resolved_config: dict[str, Any],
    model_meta: dict[str, Any],
    prompt_sha256: str,
    example_ids: list[str],
    patient_ids: list[str],
    repo_root: Path,
) -> tuple[Path, Path]:
    """Write resolved YAML config and JSON run manifest side-by-side in out_dir."""
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg_path = out_dir / f"{experiment_id}.resolved_config.yaml"
    cfg_path.write_text(yaml.safe_dump(resolved_config, sort_keys=False), encoding="utf-8")

    manifest = {
        "experiment_id": experiment_id,
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "git": collect_git_info(repo_root),
        "hardware": collect_hardware_info(),
        "model": model_meta,
        "prompt_sha256": prompt_sha256,
        "resolved_config_path": str(cfg_path),
        "resolved_config": resolved_config,
        "slice_counts": {
            "n_examples": len(example_ids),
            "n_unique_patients": len(set(patient_ids)),
        },
        "example_ids": list(example_ids),
        "unique_patient_ids": sorted(set(patient_ids)),
    }
    man_path = out_dir / f"{experiment_id}.manifest.json"
    man_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return cfg_path, man_path

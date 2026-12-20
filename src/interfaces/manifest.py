"""Run manifest recording model, data version, split, config, seed, git commit, and paths."""

from __future__ import annotations

import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from pydantic import BaseModel, Field

from utils.config import ROOT
from utils.version import PROJECT_VERSION


def to_repo_relative(value: str | Path | None) -> Optional[str]:
    """Convert paths inside the repository root into portable repo-relative strings."""
    if value is None:
        return None
    raw = str(value).strip()
    if not raw:
        return raw
    path = Path(raw)
    if not path.is_absolute():
        return path.as_posix()
    try:
        return path.resolve().relative_to(ROOT.resolve()).as_posix()
    except ValueError:
        return path.as_posix()


def git_metadata() -> tuple[Optional[str], Optional[bool]]:
    """Return `(git_commit, git_dirty)` for the repository root without failing."""
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        head = commit.stdout.strip() if commit.returncode == 0 else None
        status = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        dirty = bool(status.stdout.strip()) if status.returncode == 0 else None
        return head, dirty
    except Exception:
        return None, None


class RunManifest(BaseModel):
    """Reproducibility manifest written for every training, filtering, or evaluation run."""

    run_id: str
    stage: str
    timestamp_utc: str
    project_version: str = PROJECT_VERSION
    git_commit: Optional[str] = None
    git_dirty: Optional[bool] = None
    model: Optional[str] = None
    adapter_path: Optional[str] = None
    data_version: str
    split: str
    config_path: Optional[str] = None
    resolved_config: dict[str, Any] = Field(default_factory=dict)
    seed: Optional[int] = None
    training_params: dict[str, Any] = Field(default_factory=dict)
    tokens_processed: Optional[int] = None
    output_dir: str
    reproduction_command: Optional[str] = None


def create_run_manifest(
    *,
    run_id: str,
    stage: str,
    data_version: str,
    split: str,
    output_dir: str | Path,
    model: Optional[str] = None,
    adapter_path: str | Path | None = None,
    config_path: str | Path | None = None,
    resolved_config: Optional[dict[str, Any]] = None,
    seed: Optional[int] = None,
    training_params: Optional[dict[str, Any]] = None,
    tokens_processed: Optional[int] = None,
    reproduction_command: Optional[str] = None,
) -> RunManifest:
    """Build a RunManifest populated with current git commit and repo-relative paths."""
    git_commit, git_dirty = git_metadata()
    return RunManifest(
        run_id=run_id,
        stage=stage,
        timestamp_utc=datetime.now(timezone.utc).isoformat(),
        project_version=PROJECT_VERSION,
        git_commit=git_commit,
        git_dirty=git_dirty,
        model=model,
        adapter_path=to_repo_relative(adapter_path),
        data_version=data_version,
        split=split,
        config_path=to_repo_relative(config_path),
        resolved_config=dict(resolved_config or {}),
        seed=seed,
        training_params=dict(training_params or {}),
        tokens_processed=tokens_processed,
        output_dir=to_repo_relative(output_dir) or ".",
        reproduction_command=reproduction_command,
    )


def write_run_manifest(manifest: RunManifest, path: Path) -> Path:
    """Write a RunManifest JSON file, creating parent directories as needed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest.model_dump(mode="json"), indent=2) + "\n", encoding="utf-8")
    return path

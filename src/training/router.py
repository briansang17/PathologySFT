"""Deterministic task-based adapter router (no adapter merging)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

SUPPORTED_TASKS = ("extraction", "qa", "summarization", "uncertainty")


class TaskAdapterRouter:
    """Route inference requests by requested task to the selected adapter path."""

    def __init__(self, routes: dict[str, Optional[str | Path]]) -> None:
        self.routes: dict[str, Optional[str]] = {}
        for task in SUPPORTED_TASKS:
            val = routes.get(task)
            self.routes[task] = str(val) if val else None

    def adapter_for(self, task: str) -> Optional[str]:
        """Return the adapter path (or None for base model) for `task`."""
        norm = (task or "").strip().lower()
        if norm not in self.routes:
            raise ValueError(f"Unsupported task for routing: {task!r}")
        return self.routes[norm]

    def to_dict(self) -> dict[str, Any]:
        return {"routes": dict(self.routes), "merge_adapters": False}

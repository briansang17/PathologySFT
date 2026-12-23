"""Abstract dataset/task seam (`Task.load` and `Task.build_prompt`).

Strategies only ever receive `PathologyExample` (with gold stripped) and a
`build_prompt` callable, keeping task loading decoupled from inference strategies.

Example:
    PYTHONPATH=tts/src:src .venv/bin/python -c "from tts.tasks.base import Task; print(Task)"
"""

from __future__ import annotations

from abc import ABC, abstractmethod

from tts.schemas import PathologyExample


class Task(ABC):
    """Abstract task loader and prompt builder."""

    @abstractmethod
    def load(self) -> list[PathologyExample]:
        """Load task examples for the configured slice."""

    @abstractmethod
    def build_prompt(self, example: PathologyExample) -> str:
        """Render the prompt string shown to the LLM for one example."""

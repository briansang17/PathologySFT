"""Abstract LLM backend contract (matches JustinaChano04/tts-finance extension seam).

Every backend implements `LLM.generate(prompt, gen_config) -> Generation` and
runtime adapter-isolation verification (`verify_adapter_state`).

Example:
    PYTHONPATH=tts/src:src .venv/bin/python -c "from tts.models.base import LLM; print(LLM)"
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from tts.schemas import GenConfig, Generation


class LLM(ABC):
    """Abstract causal language model interface."""

    model_name: str
    adapter_path: str | None = None
    backend_name: str = "abstract"

    @abstractmethod
    def generate(self, prompt: str, gen_config: GenConfig) -> Generation:
        """Generate one completion under explicit sampling settings."""

    @abstractmethod
    def verify_adapter_state(self) -> dict[str, Any]:
        """Assert and return adapter state (zero adapters for Model A; active LoRA for Model B)."""

    @abstractmethod
    def model_metadata(self) -> dict[str, Any]:
        """Return model ID, revision, quantization, tokenizer, and adapter hash metadata."""

    def peak_memory_gb(self) -> float:
        """Return backend peak memory in GiB if measurable, else 0.0."""
        return 0.0

    def close(self) -> None:
        """Release resident weights/caches so multiple models never coexist in RAM."""
        return None

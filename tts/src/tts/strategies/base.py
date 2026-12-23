"""Abstract InferenceStrategy contract with built-in cache-aware LLM invocation.

Every strategy returns the exact same `InferenceResult` schema so `Evaluator`
never branches on strategy type.

Example:
    PYTHONPATH=tts/src:src .venv/bin/python -c "from tts.strategies.base import InferenceStrategy; print(InferenceStrategy)"
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Callable

from tts.cache import GenerationCache
from tts.models.base import LLM
from tts.schemas import GenConfig, Generation, InferenceResult, PathologyExample
from tts.tasks.pathology import SchemaSpec


class InferenceStrategy(ABC):
    """Base class for all single-pass and test-time scaling strategies."""

    name: str = "abstract_strategy"

    def __init__(
        self,
        llm: LLM,
        schema: SchemaSpec,
        *,
        cache: GenerationCache | None = None,
    ) -> None:
        """Bind LLM backend, extraction schema, and optional GenerationCache."""
        self.llm = llm
        self.schema = schema
        self.cache = cache

    def call_llm(
        self,
        prompt: str,
        gen_config: GenConfig,
        *,
        report_id: str,
        stage: str = "gen",
    ) -> Generation:
        """Invoke `self.llm.generate` with strict content-addressed caching."""
        if self.cache is not None and self.cache.enabled:
            key = self.cache.make_key(
                report_id=report_id,
                prompt=prompt,
                gen_config=gen_config,
                stage=stage,
            )
            hit = self.cache.get(key)
            if hit is not None:
                return hit
            gen = self.llm.generate(prompt, gen_config)
            self.cache.put(key, gen, metadata={"report_id": report_id, "stage": stage})
            return gen
        return self.llm.generate(prompt, gen_config)

    @abstractmethod
    def run(
        self,
        example: PathologyExample,
        build_prompt: Callable[[PathologyExample], str],
    ) -> InferenceResult:
        """Execute inference on a single gold-stripped PathologyExample."""

"""100% local SLM backend (MLX-LM on Apple Silicon + deterministic MockSLM)."""

from __future__ import annotations

import gc
import time
from typing import Callable, Optional, Protocol


class TextGenerator(Protocol):
    model_name: str

    def generate(self, prompt: str, *, max_tokens: int = 512, temperature: float = 0.0) -> tuple[str, float]:
        """Return (completion_text, latency_ms)."""


class LocalMLXBackend:
    """Lazy-loaded local MLX-LM model (100% offline, no API calls)."""

    def __init__(
        self,
        model_name: str,
        *,
        adapter_path: Optional[str] = None,
        local_files_only: bool = True,
    ) -> None:
        self.model_name = model_name
        self.adapter_path = adapter_path
        self.local_files_only = local_files_only
        self._model = None
        self._tokenizer = None

    def load(self) -> None:
        if self._model is not None:
            return
        import os

        if self.local_files_only:
            os.environ.setdefault("HF_HUB_OFFLINE", "1")
        from mlx_lm import load

        self._model, self._tokenizer = load(self.model_name, adapter_path=self.adapter_path)

    def unload(self) -> None:
        """Free unified memory before loading a different local SLM."""
        if self._model is None and self._tokenizer is None:
            return
        self._model = None
        self._tokenizer = None
        gc.collect()
        try:
            import mlx.core as mx

            if hasattr(mx, "clear_cache"):
                mx.clear_cache()
            elif hasattr(mx, "metal") and hasattr(mx.metal, "clear_cache"):
                mx.metal.clear_cache()
        except Exception:
            pass

    def _format_prompt(self, prompt: str) -> str:
        tok = self._tokenizer
        if tok is not None and hasattr(tok, "apply_chat_template") and getattr(tok, "chat_template", None):
            try:
                return tok.apply_chat_template(
                    [{"role": "user", "content": prompt}],
                    tokenize=False,
                    add_generation_prompt=True,
                )
            except Exception:
                return prompt
        return prompt

    def generate(self, prompt: str, *, max_tokens: int = 512, temperature: float = 0.0) -> tuple[str, float]:
        self.load()
        from mlx_lm import generate as mlx_generate

        formatted = self._format_prompt(prompt)
        t0 = time.perf_counter()
        # mlx_lm >= 0.30 accepts sampler; keep compatibility across versions
        try:
            from mlx_lm.sample_utils import make_sampler

            sampler = make_sampler(temp=float(temperature))
            text = mlx_generate(
                self._model,
                self._tokenizer,
                prompt=formatted,
                max_tokens=max_tokens,
                sampler=sampler,
                verbose=False,
            )
        except TypeError:
            text = mlx_generate(
                self._model,
                self._tokenizer,
                prompt=formatted,
                max_tokens=max_tokens,
                verbose=False,
            )
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return str(text), latency_ms


class MockSLMBackend:
    """Deterministic callable backend for unit tests and offline dry runs."""

    def __init__(self, model_name: str, fn: Callable[[str, int, float], str]) -> None:
        self.model_name = model_name
        self._fn = fn

    def load(self) -> None:
        return None

    def unload(self) -> None:
        return None

    def generate(self, prompt: str, *, max_tokens: int = 512, temperature: float = 0.0) -> tuple[str, float]:
        t0 = time.perf_counter()
        out = self._fn(prompt, max_tokens, temperature)
        return out, (time.perf_counter() - t0) * 1000.0

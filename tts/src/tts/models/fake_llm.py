"""Deterministic offline fake LLM (`ScriptedLLM`) for unit testing (Section 13).

Mirrors `tts-finance`'s `ScriptedLLM` pattern so all strategies, verifiers,
caching, resume, and evaluation paths run offline in milliseconds without GPU or network.

Example:
    PYTHONPATH=tts/src:src .venv/bin/python -c "
    from tts.models.fake_llm import ScriptedLLM
    from tts.schemas import GenConfig
    llm = ScriptedLLM(['{\"laterality\": {\"status\": \"unknown\"}}'])
    print(llm.generate('Report: test', GenConfig(0.0, 1.0, 0, 1.0, 128, 42)).text)
    "
"""

from __future__ import annotations

from typing import Any

from tts.models.base import LLM
from tts.schemas import GenConfig, Generation


class ScriptedLLM(LLM):
    """Offline fake LLM that replays scripted responses and records call configs."""

    backend_name = "fake"

    def __init__(
        self,
        responses: list[str | Generation],
        *,
        model_name: str = "fake/qwen-test",
        adapter_path: str | None = None,
        simulated_latency: float = 0.01,
    ) -> None:
        """Initialize with a list of response strings or Generation objects."""
        if not responses:
            raise ValueError("ScriptedLLM requires at least one scripted response")
        self.responses = list(responses)
        self.model_name = model_name
        self.adapter_path = adapter_path
        self.simulated_latency = simulated_latency
        self.calls: list[tuple[str, GenConfig]] = []
        self._cursor = 0

    def verify_adapter_state(self) -> dict[str, Any]:
        """Return simulated adapter state matching whether adapter_path was set."""
        return {
            "adapter_expected": self.adapter_path is not None,
            "lora_module_count": 56 if self.adapter_path else 0,
            "adapter_attached": self.adapter_path is not None,
            "adapter_path": self.adapter_path,
            "weights_sha256": "FAKE_ADAPTER_SHA" if self.adapter_path else "NONE",
            "config_sha256": "FAKE_CFG_SHA" if self.adapter_path else "NONE",
        }

    def model_metadata(self) -> dict[str, Any]:
        """Return deterministic fake metadata for manifest and cache tests."""
        return {
            "backend": self.backend_name,
            "model_name": self.model_name,
            "model_revision": "FAKE_REV_1",
            "quantization": "4bit_g64",
            "tokenizer_class": "WhitespaceFakeTokenizer",
            "adapter_state": self.verify_adapter_state(),
        }

    def generate(self, prompt: str, gen_config: GenConfig) -> Generation:
        """Return deterministic response for greedy calls or sequential response for sampling."""
        self.calls.append((prompt, gen_config))
        if gen_config.temperature == 0.0 and len(self.responses) == 1:
            idx = 0
        else:
            idx = min(self._cursor, len(self.responses) - 1)
            self._cursor += 1
        item = self.responses[idx]
        if isinstance(item, Generation):
            return Generation(
                text=item.text,
                input_tokens=item.input_tokens,
                output_tokens=item.output_tokens,
                latency=item.latency,
                truncated=item.truncated,
            )
        in_toks = max(1, len(prompt.split()))
        out_toks = max(1, len(item.split()))
        return Generation(
            text=item,
            input_tokens=in_toks,
            output_tokens=out_toks,
            latency=self.simulated_latency,
            truncated=False,
        )

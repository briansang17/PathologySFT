"""Content-addressed generation cache and interrupt-safe per-example checkpointing.

Cache keys hash model ID, model revision, adapter SHA-256, quantization, prompt
version and SHA-256, report ID, full explicit GenConfig, and sample index so that
cached generations can never leak across models, adapters, prompts, or seeds.

Example:
    PYTHONPATH=tts/src:src .venv/bin/python -c "from tts.cache import GenerationCache; print(GenerationCache)"
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from tts.schemas import GenConfig, Generation


def sha256_text(text: str) -> str:
    """Compute hex SHA-256 of a UTF-8 string."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class GenerationCache:
    """Disk-backed, strictly isolated generation cache."""

    def __init__(
        self,
        cache_dir: str | Path,
        *,
        enabled: bool = True,
        backend: str,
        model_id: str,
        model_revision: str,
        adapter_sha256: str,
        quantization: str,
        prompt_version: str,
    ) -> None:
        """Initialize cache namespace bound to exact model, adapter, and quantization identity."""
        self.cache_dir = Path(cache_dir)
        self.enabled = bool(enabled)
        self.identity = {
            "backend": backend,
            "model_id": model_id,
            "model_revision": model_revision,
            "adapter_sha256": adapter_sha256,
            "quantization": quantization,
            "prompt_version": prompt_version,
        }
        if self.enabled:
            self.cache_dir.mkdir(parents=True, exist_ok=True)

    def make_key(self, *, report_id: str, prompt: str, gen_config: GenConfig, stage: str = "gen") -> str:
        """Build a collision-resistant SHA-256 cache key over all generation-defining inputs."""
        payload = {
            **self.identity,
            "stage": stage,
            "report_id": str(report_id),
            "prompt_sha256": sha256_text(prompt),
            "temperature": float(gen_config.temperature),
            "top_p": float(gen_config.top_p),
            "top_k": int(gen_config.top_k),
            "repetition_penalty": float(gen_config.repetition_penalty),
            "max_new_tokens": int(gen_config.max_new_tokens),
            "seed": int(gen_config.seed),
            "sample_index": int(gen_config.sample_index),
        }
        canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        return sha256_text(canonical)

    def _entry_path(self, key: str) -> Path:
        """Shard cache files by 2-character hex prefix."""
        shard = self.cache_dir / key[:2]
        shard.mkdir(parents=True, exist_ok=True)
        return shard / f"{key}.json"

    def get(self, key: str) -> Generation | None:
        """Retrieve a cached Generation if present, marking cached=True and wall_clock_sec=0."""
        if not self.enabled:
            return None
        path = self._entry_path(key)
        if not path.exists():
            return None
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
            return Generation(
                text=str(raw["text"]),
                input_tokens=int(raw["input_tokens"]),
                output_tokens=int(raw["output_tokens"]),
                latency=float(raw["latency"]),
                truncated=bool(raw.get("truncated", False)),
                cached=True,
                wall_clock_sec=0.0,
            )
        except Exception:
            return None

    def put(self, key: str, generation: Generation, metadata: dict[str, Any] | None = None) -> None:
        """Atomically persist a Generation record into the cache."""
        if not self.enabled:
            return
        path = self._entry_path(key)
        tmp = path.with_suffix(".json.tmp")
        payload = {
            "identity": self.identity,
            "metadata": metadata or {},
            "text": generation.text,
            "input_tokens": generation.input_tokens,
            "output_tokens": generation.output_tokens,
            "latency": generation.latency,
            "truncated": generation.truncated,
        }
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        tmp.replace(path)


class RunCheckpointStore:
    """Append-only JSONL per-example store supporting safe interruption and resume."""

    def __init__(self, jsonl_path: str | Path) -> None:
        """Bind store to a per-experiment JSONL file."""
        self.jsonl_path = Path(jsonl_path)
        self.jsonl_path.parent.mkdir(parents=True, exist_ok=True)

    def load_completed(self) -> dict[str, dict[str, Any]]:
        """Load already-finished InferenceResult dicts keyed by example_id."""
        completed: dict[str, dict[str, Any]] = {}
        if not self.jsonl_path.exists():
            return completed
        with self.jsonl_path.open("r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                    eid = str(row.get("example_id") or "")
                    if eid:
                        completed[eid] = row
                except json.JSONDecodeError:
                    continue
        return completed

    def append(self, result_dict: dict[str, Any]) -> None:
        """Append one serialized InferenceResult and flush immediately."""
        with self.jsonl_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(result_dict, ensure_ascii=False, default=str) + "\n")
            handle.flush()

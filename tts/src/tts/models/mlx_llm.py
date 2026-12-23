"""Apple Silicon MLX-LM backend with strict sampler parity and adapter assertions.

Supports both Model A (`adapter_path=None`, verified zero LoRA modules attached)
and Model B (`adapter_path=...`, verified SHA-256 weights + active LoRA modules)
on the identical 4-bit quantized weights and Qwen chat template.

Example:
    PYTHONPATH=tts/src:src .venv/bin/python -c "
    from tts.models.mlx_llm import MLXLLM
    from tts.schemas import GenConfig
    llm = MLXLLM('mlx-community/Qwen2.5-1.5B-Instruct-4bit', adapter_path=None)
    print(llm.verify_adapter_state())
    "
"""

from __future__ import annotations

import gc
import json
import time
from pathlib import Path
from typing import Any

from tts.manifest import inspect_adapter_hashes, resolve_hf_cached_revision
from tts.models.base import LLM
from tts.schemas import GenConfig, Generation


def _count_lora_modules(model: Any) -> tuple[int, list[str]]:
    """Inspect MLX model module tree and return (count, sample_names) of LoRA modules."""
    lora_names: list[str] = []
    if hasattr(model, "named_modules"):
        for name, mod in model.named_modules():
            cls_name = type(mod).__name__.lower()
            has_lora_attrs = hasattr(mod, "lora_a") and hasattr(mod, "lora_b")
            if has_lora_attrs or "lora" in cls_name:
                lora_names.append(str(name))
    return len(lora_names), lora_names


def _read_quantization_metadata(model_name: str) -> str:
    """Read quantization bits/group_size from cached HF config.json if available."""
    sanitized = model_name.replace("/", "--")
    snap_root = Path.home() / ".cache" / "huggingface" / "hub" / f"models--{sanitized}" / "snapshots"
    if snap_root.exists():
        for snap in sorted(snap_root.iterdir()):
            cfg_p = snap / "config.json"
            if cfg_p.exists():
                cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
                q = cfg.get("quantization")
                if isinstance(q, dict):
                    return f"{q.get('bits')}bit_g{q.get('group_size')}"
                return str(cfg.get("torch_dtype") or "unquantized")
    return "UNKNOWN"


class MLXLLM(LLM):
    """Runs a local MLX causal LM (Model A without adapter or Model B with LoRA adapter)."""

    backend_name = "mlx"

    def __init__(
        self,
        model_name: str,
        *,
        adapter_path: str | Path | None = None,
    ) -> None:
        """Load MLX model + tokenizer and immediately assert adapter state integrity."""
        from mlx_lm import load

        self.model_name = str(model_name)
        self.adapter_path = str(adapter_path) if adapter_path else None
        self.revision = resolve_hf_cached_revision(self.model_name)
        self.quantization = _read_quantization_metadata(self.model_name)
        self.adapter_hashes = inspect_adapter_hashes(self.adapter_path)

        if self.adapter_path is not None:
            adir = Path(self.adapter_path)
            if not adir.exists():
                raise FileNotFoundError(f"Adapter directory does not exist: {adir}")
            if not (adir / "adapters.safetensors").exists():
                raise FileNotFoundError(f"Missing adapters.safetensors in {adir}")
            self.model, self.tokenizer = load(self.model_name, adapter_path=str(adir))
        else:
            self.model, self.tokenizer = load(self.model_name)

        self.adapter_state = self.verify_adapter_state()

    def verify_adapter_state(self) -> dict[str, Any]:
        """Enforce runtime adapter isolation: 0 LoRA layers for Model A, >0 for Model B."""
        lora_count, lora_names = _count_lora_modules(self.model)
        if self.adapter_path is None and lora_count > 0:
            raise AssertionError(
                f"Model A (adapter_path=None) must have 0 LoRA modules, found {lora_count}: {lora_names[:5]}"
            )
        if self.adapter_path is not None and lora_count == 0:
            raise AssertionError(
                f"Model B (adapter_path={self.adapter_path}) loaded 0 LoRA modules!"
            )
        return {
            "adapter_expected": self.adapter_path is not None,
            "lora_module_count": lora_count,
            "lora_module_samples": lora_names[:8],
            **self.adapter_hashes,
        }

    def model_metadata(self) -> dict[str, Any]:
        """Return complete model, revision, tokenizer, quantization, and adapter metadata."""
        return {
            "backend": self.backend_name,
            "model_name": self.model_name,
            "model_revision": self.revision,
            "quantization": self.quantization,
            "tokenizer_class": type(self.tokenizer).__name__,
            "adapter_state": self.adapter_state,
        }

    def generate(self, prompt: str, gen_config: GenConfig) -> Generation:
        """Generate one completion using explicit seed, sampler, and repetition penalty."""
        import mlx.core as mx
        from mlx_lm import stream_generate
        from mlx_lm.sample_utils import make_logits_processors, make_sampler

        mx.random.seed(gen_config.effective_seed())

        messages = [{"role": "user", "content": prompt}]
        if hasattr(self.tokenizer, "apply_chat_template"):
            rendered = self.tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
        else:
            rendered = prompt
        input_ids = self.tokenizer.encode(rendered)

        if gen_config.temperature == 0.0:
            sampler = make_sampler(temp=0.0)
        else:
            sampler = make_sampler(
                temp=float(gen_config.temperature),
                top_p=float(gen_config.top_p),
                top_k=int(gen_config.top_k),
            )

        logits_processors = None
        if abs(float(gen_config.repetition_penalty) - 1.0) > 1e-9:
            logits_processors = make_logits_processors(
                repetition_penalty=float(gen_config.repetition_penalty),
                repetition_context_size=1_000_000,
            )

        start = time.perf_counter()
        pieces: list[str] = []
        output_tokens = 0
        finish_reason: str | None = None
        for response in stream_generate(
            self.model,
            self.tokenizer,
            input_ids,
            max_tokens=int(gen_config.max_new_tokens),
            sampler=sampler,
            logits_processors=logits_processors,
        ):
            pieces.append(response.text)
            output_tokens = int(response.generation_tokens)
            finish_reason = response.finish_reason
        latency = time.perf_counter() - start

        return Generation(
            text="".join(pieces),
            input_tokens=len(input_ids),
            output_tokens=output_tokens,
            latency=latency,
            truncated=(finish_reason == "length"),
            cached=False,
            wall_clock_sec=latency,
        )

    def peak_memory_gb(self) -> float:
        """Read Apple Metal peak memory in GiB."""
        try:
            import mlx.core as mx

            if hasattr(mx, "get_peak_memory"):
                return float(mx.get_peak_memory()) / (1024**3)
            return float(mx.metal.get_peak_memory()) / (1024**3)
        except Exception:
            return 0.0

    def close(self) -> None:
        """Free MLX model references and clear Metal cache."""
        self.model = None
        self.tokenizer = None
        gc.collect()
        try:
            import mlx.core as mx

            if hasattr(mx, "clear_cache"):
                mx.clear_cache()
            elif hasattr(mx.metal, "clear_cache"):
                mx.metal.clear_cache()
        except Exception:
            pass

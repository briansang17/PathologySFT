"""Hugging Face Transformers + optional PEFT backend (CPU/MPS/CUDA).

Uses lazy imports for `torch`, `transformers`, and `peft` so MLX-only Apple
Silicon virtual environments can import and test the package without PyTorch.

Example:
    PYTHONPATH=tts/src:src python -c "from tts.models.local_llm import LocalLLM; print(LocalLLM)"
"""

from __future__ import annotations

import gc
import time
from pathlib import Path
from typing import Any

from tts.manifest import inspect_adapter_hashes, resolve_hf_cached_revision
from tts.models.base import LLM
from tts.schemas import GenConfig, Generation


def _resolve_device(torch_mod: Any, device: str) -> str:
    """Select mps, cuda, or cpu when device='auto'."""
    if device != "auto":
        return device
    if hasattr(torch_mod.backends, "mps") and torch_mod.backends.mps.is_available():
        return "mps"
    if torch_mod.cuda.is_available():
        return "cuda"
    return "cpu"


class LocalLLM(LLM):
    """Runs a local Hugging Face CausalLM with optional PEFT LoRA adapter."""

    backend_name = "transformers"

    def __init__(
        self,
        model_name: str,
        *,
        adapter_path: str | Path | None = None,
        device: str = "auto",
        dtype: str = "auto",
    ) -> None:
        """Load Transformers model + optional PEFT adapter and verify adapter state."""
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as exc:
            raise RuntimeError(
                "LocalLLM (backend='transformers') requires `torch` and `transformers`. "
                "Use `backend: mlx` in `.venv` on Apple Silicon."
            ) from exc

        self._torch = torch
        self.model_name = str(model_name)
        self.adapter_path = str(adapter_path) if adapter_path else None
        self.device = _resolve_device(torch, device)
        self.dtype_str = dtype
        self.revision = resolve_hf_cached_revision(self.model_name)
        self.adapter_hashes = inspect_adapter_hashes(self.adapter_path)

        torch_dtype = (
            (torch.bfloat16 if self.device in ("cuda", "mps") else torch.float32)
            if dtype == "auto"
            else {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}[dtype]
        )

        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        base_model = AutoModelForCausalLM.from_pretrained(self.model_name, torch_dtype=torch_dtype).to(self.device)
        if self.adapter_path is not None:
            try:
                from peft import PeftModel
            except ImportError as exc:
                raise RuntimeError("Adapter loading in LocalLLM requires `peft`.") from exc
            self.model = PeftModel.from_pretrained(base_model, self.adapter_path)
        else:
            self.model = base_model
        self.model.eval()
        self.adapter_state = self.verify_adapter_state()

    def verify_adapter_state(self) -> dict[str, Any]:
        """Assert no PEFT/LoRA modules are present for Model A and active for Model B."""
        lora_names = [
            name
            for name, mod in self.model.named_modules()
            if "lora" in type(mod).__name__.lower() or hasattr(mod, "lora_A") or hasattr(mod, "lora_a")
        ]
        if self.adapter_path is None and lora_names:
            raise AssertionError(f"Model A must have 0 LoRA modules, found {len(lora_names)}")
        if self.adapter_path is not None and not lora_names:
            raise AssertionError(f"Model B expected active LoRA modules from {self.adapter_path}, found 0")
        return {
            "adapter_expected": self.adapter_path is not None,
            "lora_module_count": len(lora_names),
            "lora_module_samples": lora_names[:8],
            **self.adapter_hashes,
        }

    def model_metadata(self) -> dict[str, Any]:
        """Return model, revision, device, dtype, and adapter metadata."""
        return {
            "backend": self.backend_name,
            "model_name": self.model_name,
            "model_revision": self.revision,
            "quantization": self.dtype_str,
            "device": self.device,
            "tokenizer_class": type(self.tokenizer).__name__,
            "adapter_state": self.adapter_state,
        }

    def generate(self, prompt: str, gen_config: GenConfig) -> Generation:
        """Generate one completion with explicit sampling overrides (no implicit model defaults)."""
        torch = self._torch
        torch.manual_seed(gen_config.effective_seed())

        messages = [{"role": "user", "content": prompt}]
        rendered = (
            self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            if hasattr(self.tokenizer, "apply_chat_template")
            else prompt
        )
        inputs = self.tokenizer(rendered, return_tensors="pt").to(self.device)
        input_len = int(inputs["input_ids"].shape[1])

        do_sample = gen_config.temperature > 0.0
        gen_kwargs: dict[str, Any] = {
            "max_new_tokens": int(gen_config.max_new_tokens),
            "do_sample": do_sample,
            "repetition_penalty": float(gen_config.repetition_penalty),
            "pad_token_id": self.tokenizer.eos_token_id,
        }
        if do_sample:
            gen_kwargs["temperature"] = float(gen_config.temperature)
            gen_kwargs["top_p"] = float(gen_config.top_p)
            gen_kwargs["top_k"] = int(gen_config.top_k)

        start = time.perf_counter()
        with torch.no_grad():
            out_ids = self.model.generate(**inputs, **gen_kwargs)
        latency = time.perf_counter() - start

        new_tokens = out_ids[0][input_len:]
        text = self.tokenizer.decode(new_tokens, skip_special_tokens=True)
        eos_ids = getattr(self.model.generation_config, "eos_token_id", None) or self.tokenizer.eos_token_id
        eos_set = set(eos_ids) if isinstance(eos_ids, (list, tuple)) else {eos_ids}
        truncated = len(new_tokens) >= gen_config.max_new_tokens and (
            len(new_tokens) == 0 or int(new_tokens[-1].item()) not in eos_set
        )
        return Generation(
            text=text,
            input_tokens=input_len,
            output_tokens=int(len(new_tokens)),
            latency=latency,
            truncated=truncated,
        )

    def close(self) -> None:
        """Release model tensors and empty device cache."""
        torch = self._torch
        self.model = None
        self.tokenizer = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

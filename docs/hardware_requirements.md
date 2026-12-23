# Hardware Requirements & Apple M1 (16 GB) Compatibility

## 1. Target Local Environment (Verified)

- **Hardware:** Apple Silicon Mac M1, **16 GB unified memory** (arm64)
- **OS:** macOS 14.6.1+
- **Python:** 3.11.6 (`.venv`)
- **Deep Learning Stack:** `mlx==0.32.5`, `mlx-lm==0.32.2` (Apple Metal GPU acceleration — **no NVIDIA CUDA required**)
- **CPU Fallback:** All data ingestion, splitting, CueTrim preprocessing, deterministic rule extraction (`extract_v2`), verification (`verifier.py`), comprehensive evaluation (`comprehensive_eval.py`), error analysis (`error_analysis.py`), and unit tests run **100% on CPU** without initializing Metal.

## 2. Memory & Compute Guardrails for 16 GB Unified Memory

Enforced automatically by `src/training/train_sft.py`:
- **4-bit quantized base weights only** (`mlx-community/*-4bit`, ~0.8–1.2 GB resident).
- **LoRA adapters only** (`fine_tune_type: lora`, `rank=8`, `num_layers=8`). Full fine-tuning is explicitly refused.
- **`batch_size: 1`** with `grad_accumulation_steps: 4` (effective batch size 4). Larger batch sizes are refused unless explicitly overridden.
- **`max_seq_length: 1024`** with `grad_checkpoint: true` and `clear_cache_threshold: 1073741824` (1 GB).
- **One MLX subprocess per job** (`run_v3_round.py`) with checkpointing every 250 steps and auto-resume (`train_retries: 3`) in case of transient Metal memory pressure.
- **Do not use NVIDIA CUDA 4-bit `bitsandbytes` QLoRA** locally — use native MLX 4-bit LoRA on Apple Silicon.

## 3. Measured Apple M1 Performance

| Workload | Model | Peak Memory | Measured Speed / Runtime |
| --- | --- | ---: | --- |
| Deterministic Rules v2 + Verifier | CPU only | <0.2 GB | `<10 ms / report` |
| v3 LoRA SFT (1 epoch, 3,947 iters) | `gemma-3-1b-it-qat-4bit` | ~5–7 GB | ~2.5 hours / seed |
| v3 Greedy Inference + Verifier | `gemma-3-1b-it-qat-4bit` | ~1.5 GB | `7.47 s / report` (median `6.86 s`) |
| v3 Verifier-Weighted Vote (`k=5` batched) | `gemma-3-1b-it-qat-4bit` | ~2.0 GB | `25.69 s / report` (`3.45×` greedy) |
| TTS `Qwen2.5-1.5B` (`S4` / `S8`) | `Qwen2.5-1.5B-Instruct-4bit` | `1.58–1.83 GB` | `25–29 tok/s` |

## 4. Optional Cloud GPU Configuration

Workloads that exceed 16 GB unified memory (e.g., 4,096-token full-report context, `all-linear` LoRA rank 16, or 4B–7B models such as MedGemma) are supported optionally via `configs/colab_gpu_train.yaml`, `src/training/colab_train_sft_dpo.py`, and `notebooks/colab_ablation_suite.ipynb`. They are strictly optional; the primary v3 workflow runs end-to-end on the local Mac M1.

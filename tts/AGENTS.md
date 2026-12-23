# Pathology-TTS Agent Guide (`tts/AGENTS.md`)

This guide maps the `tts/` codebase inside `PathologySFT`: directory layout, the four swappable extension seams, cross-file contracts, sampler parity rules, and slice/leakage discipline.

---

## 1. Layout

```text
tts/
├── src/tts/
│   ├── schemas.py                       # Canonical ExtractionStatus, ExtractedField, ExtractionRecord, Generation, InferenceResult
│   ├── cache.py                         # Content-addressed generation cache + interrupt-safe JSONL resume
│   ├── manifest.py                      # RunManifest + resolved YAML config snapshot + SHA-256 model/adapter hashing
│   ├── runner.py                        # Pydantic config schema -> model -> task -> strategy -> verifier -> evaluator -> JSON/JSONL
│   ├── run.py                           # CLI entrypoint (`python -m tts.run --config ...`)
│   ├── models/{base,mlx_llm,local_llm,fake_llm}.py
│   ├── tasks/{base,pathology}.py
│   ├── strategies/{base,greedy,...}.py
│   ├── verifiers/{base,matching,deterministic_validator,...}.py
│   └── evaluation/{metrics,evaluator,diagnostics,stats,compute_tracker,...}.py
├── configs/
│   ├── schemas/pathology_default.yaml   # 13-field schema + TCGA-242 10-field gold mapping
│   ├── splits/tcga242_dev_subsplits_v1.json
│   └── <run_group>/*.yaml               # One YAML per run; sweeps vary one parameter inside a shared run_group
├── prompts/pathology/<version>.txt      # Immutable versioned prompt templates; changelog in prompts/README.md
├── experiments/
│   ├── run_baseline.py                  # Single-config runner CLI
│   └── summarize_results.py             # Prints summary table or refreshes EXPERIMENTS.md (`--write`)
├── docs/{repo_inspection,pipeline}.md
├── results/<run_group>/                 # Timestamp + random-suffix JSON/JSONL/manifest/resolved_config/audit_sample
└── tests/                               # Offline pytest suite (`ScriptedLLM`) + `@pytest.mark.mlx_hw` local checks
```

---

## 2. Interface Contracts (The Four Swappable Seams)

Follow `JustinaChano04/tts-finance`: layers communicate strictly through typed dataclasses/Pydantic objects in `tts.schemas`. **Never couple `Evaluator` to a specific strategy or model backend.**

| To add a new... | Implement | In |
|---|---|---|
| **Strategy** | `InferenceStrategy.run(example, llm, verifier) -> InferenceResult` | `src/tts/strategies/` |
| **Verifier** | `Verifier.verify(report, extraction) -> VerificationResult` | `src/tts/verifiers/` |
| **Dataset / Task** | `Task.load() -> list[PathologyExample]` and `Task.build_prompt(example) -> str` | `src/tts/tasks/` |
| **Model Backend** | `LLM.generate(prompt, gen_config) -> Generation` | `src/tts/models/` |

### Core Invariant
`Evaluator.evaluate(results, examples)` consumes **only** `InferenceResult` objects (and `PathologyExample` gold references, which strategies and verifiers **never** touch). Every `InferenceResult` carries:
1. `candidates`: every candidate `CandidateTrace` generated or refined (raw text, parsed `ExtractionRecord`, `VerificationResult`, `Generation` token/latency metrics, error attribution),
2. `final_prediction`: canonical `ExtractionRecord`,
3. `verifier_decisions`: per-field verification summary, and
4. `compute`: complete `ComputeRecord` summing **all** generation, verification, and refinement calls, input/output/total tokens, wall-clock latency, and throughput (`output_tokens_per_sec`, `total_tokens_per_sec`).

---

## 3. Critical Cross-File Contracts

1. **Status Vocabulary & `NOT_REPORTED != ABSENT`:**
   - Canonical `ExtractionStatus` values: `PRESENT`, `ABSENT`, `NOT_REPORTED`, `INDETERMINATE`, `CONFLICTING`.
   - `PathologySFT` v1 JSON `"unknown"` and `"not_applicable"` map strictly to `NOT_REPORTED` (preserving `raw_status` for diagnostics). **`NOT_REPORTED` is never merged with or scored as `ABSENT`.**
   - Model B (`qwen25_15b/sft`) cannot natively emit `CONFLICTING` in single-pass decoding (`B0`); `CONFLICTING` emerges from multi-sample disagreement (`sampling_vote`), cross-section contradiction (`deterministic_validator`), or verifier contradiction detection.
2. **Backend & Sampler Parity (Section 5):**
   - Both Model A (`adapter_path: null`) and Model B (`adapter_path: ../results/mac_ablation_suite/_adapters/qwen25_15b/sft`) use `backend: mlx` (`mlx-community/Qwen2.5-1.5B-Instruct-4bit`, 4-bit `group_size=64`).
   - Every config **must** explicitly specify `temperature`, `top_p`, `top_k`, `repetition_penalty`, `max_new_tokens`, and `seed` (`None` is rejected by `SamplerConfig` validation so backend defaults can never silently diverge).
   - `MLXLLM` asserts at runtime that zero LoRA layers are attached when `adapter_path is None`.
3. **Cache Key Isolation:**
   - Generation cache keys hash `(backend, model_id, model_revision, adapter_sha256, quantization, prompt_version, prompt_sha256, report_id, temperature, top_p, top_k, repetition_penalty, max_new_tokens, seed, sample_index)`. A cache entry can never leak across models, adapters, prompts, or seeds.
4. **Slice & Leakage Discipline:**
   - `dev_smoke` (`n=3`), `dev_pilot` (`n=20`), and `dev_prompt` (`n=60`) are used for prompt fairness checks and Phase 2–3 pilots.
   - `dev_cal` (`n=60`, 0 patient overlap with `dev_prompt`) is reserved strictly for Phase 4 verifier threshold selection, confidence calibration, and adaptive stopping tuning.
   - `final` (`n=119` reports / `116` patients) is **locked until Phase 5** and never read during development or tuning.
   - Parent `PathologySFT` files (`../src/`, `../adapters/`, `../data/`, `../results/`) are **read-only** from `tts/`.

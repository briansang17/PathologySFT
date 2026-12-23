# `harness2_pathology`

A **100% local, zero-API** Harness²-inspired experiment testing whether lightweight SLMs (`mlx-community/*-4bit` already cached on this Apple M1) can improve structured surgical pathology extraction by recursively editing the **execution harness** (*not* model weights).

No existing `PathologySFT`, `flagit_pathology/`, `tts/`, or `clinical-evidence-omission-auditor/` files are modified.

See [PLAN_AND_CRITIQUE.md](PLAN_AND_CRITIQUE.md) for the full feasibility review and scientific critique.

## What Is Editable (Plain-Text Harness)

Every harness (`HarnessArtifact`, content-hashed with SHA-256) controls:
- `instructions` — system prompt / extraction rules for the frozen executor SLM
- `section_priorities` — ordering of clinical sections placed into the context budget
- `max_report_chars` — report context character budget
- `json_repair_retry` — whether to run a second-pass JSON repair call on malformed outputs
- `downgrade_unverified_evidence` — whether to downgrade non-verbatim spans to `unsupported`
- `max_tokens` — generation budget

## Scientific Controls Built In

- **No gold leakage during optimization:** `Propose–Probe–Compose` runs only on internal split reports (`label_free` or `internal_silver`).
- **Frozen external evaluation:** `--eval-tcga242` runs **once** at the end comparing `seed_harness.yaml` vs `best_harness.yaml` on `TCGA-242`.
- **No-regression guardrails:** Candidate edits are rejected if they drop `json_parse_rate` or `evidence_exact_precision` by more than `0.02`, or fail to beat the reference by `min_score_gain` (`0.005`).
- **Honest SLM editor tracking:** `summary.json` records `valid`, `invalid_json`, `invalid_schema`, and `noop` proposal counts so you can directly measure whether a 1B–3B local SLM is even a reliable editor/composer.

## Locally Cached Models Detected

- `mlx-community/gemma-3-1b-it-qat-4bit` (plus LoRA adapters in `adapters/e1_gemma3*`)
- `mlx-community/Llama-3.2-1B-Instruct-4bit` (plus `adapters/e1_llama32`)
- `mlx-community/Qwen2.5-1.5B-Instruct-4bit`
- `mlx-community/Qwen2.5-3B-Instruct-4bit`

## Usage

From the repository root (`/Users/briansang/Desktop/pathology_text`):

```bash
# 1. Run CPU-only unit tests (no GPU / network needed)
PYTHONPATH=harness2_pathology/src:flagit_pathology/src .venv/bin/python -m pytest harness2_pathology/tests -v

# 2. Run a 100% local MLX Propose-Probe-Compose smoke test (label_free)
HF_HUB_OFFLINE=1 PYTHONPATH=harness2_pathology/src:flagit_pathology/src \
  .venv/bin/python -m harness2_pathology.cli \
  --executor-model mlx-community/Qwen2.5-1.5B-Instruct-4bit \
  --editor-model mlx-community/Qwen2.5-3B-Instruct-4bit \
  --probe-size 6 \
  --k 2 \
  --candidates 2 \
  --mode label_free \
  --output-dir harness2_pathology/runs/qwen15_by_qwen3_smoke

# 3. Same-model test (1.5B edits its own harness) + frozen TCGA-242 external check
HF_HUB_OFFLINE=1 PYTHONPATH=harness2_pathology/src:flagit_pathology/src \
  .venv/bin/python -m harness2_pathology.cli \
  --executor-model mlx-community/Qwen2.5-1.5B-Instruct-4bit \
  --editor-model mlx-community/Qwen2.5-1.5B-Instruct-4bit \
  --probe-size 8 \
  --k 2 \
  --candidates 2 \
  --mode label_free \
  --eval-tcga242 \
  --tcga242-limit 40 \
  --output-dir harness2_pathology/runs/qwen15_self_edit
```

Artifacts written to `--output-dir`:
- `seed_harness.yaml`, `step{n}_accepted.yaml`, `best_harness.yaml`
- `library.jsonl` — persistent improvement library across recursion steps
- `trace.jsonl` — full probe & compose event log
- `summary.json` — seed vs best metrics, proposal validity stats, and optional `tcga242_eval`

## First Local Smoke Run (`qwen15_by_qwen3_smoke`)

Executed 100% offline on Apple M1 (`1m48s`, `probe-size=3`, `k=1`, `candidates=2`, `label_free`):
- **Executor (`Qwen2.5-1.5B-Instruct-4bit`):** `json_parse_rate=0.3333`, `evidence_exact_precision=0.1818` (`9` unsupported), `clinical_hard_flags=15`, `composite_score=0.2742`, `avg_latency_ms=24728.54`.
- **Editor (`Qwen2.5-3B-Instruct-4bit`):** `2/2` proposals parsed as valid JSON, `0/2` passed editable-patch schema (`invalid_schema: 2`), so seed harness was preserved (`improved=false`).
- **Diagnostic findings from `trace.jsonl`:**
  1. Two of three executor outputs were truncated mid-JSON (or hit formatting errors) with `max_tokens=512`.
  2. The parsed report misused `explicitly_negative` without supporting evidence.
  3. This directly confirms the critique that lightweight 1.5B–3B SLMs struggle with strict harness-edit schemas without a concrete few-shot patch template.

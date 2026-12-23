# Pathology Extraction Prompt Versions & Pre-Registered Fairness Protocol

Never edit an existing prompt file after any experiment has used it. To test a prompt change, create a new `<version>.txt` file under `prompts/pathology/`, record its SHA-256 and exact diff here, and evaluate prompt variants **only** on `dev_prompt` (`tts/configs/splits/tcga242_dev_subsplits_v1.json`). `TCGA-242 final` (`test`) must never be used to select or tune prompts.

---

## Pre-Registered Prompt Fairness Rule (Locked Before Viewing Any Model Outputs)

1. **`v1` (`prompts/pathology/v1.txt`) is PRIMARY** for **both** Model A (`mlx-community/Qwen2.5-1.5B-Instruct-4bit`, no adapter) and Model B (`mlx-community/Qwen2.5-1.5B-Instruct-4bit` + `results/mac_ablation_suite/_adapters/qwen25_15b/sft`) across all core experiments (`A0–A10` vs `B0–B10`). Both models receive the exact same prompt string, report text, schema keys, and decoding settings.
2. **`v1_sft_native` (`prompts/pathology/v1_sft_native.txt`)** reproduces `src/data/prompts.py::extraction_prompt` verbatim (the exact prompt template used during Model B's SFT training). Because `v1_sft_native` says *"Return only JSON matching the pathology extraction schema"* **without naming the 13 JSON keys**, an un-finetuned model (`Model A`) cannot know the expected key names (`lymph_nodes_positive` vs `positive_nodes`, etc.).
3. On `dev_prompt` (`dev_pilot`, `n = 20`) in Phase 2, **both** Model A and Model B are run under **both** `v1` and `v1_sft_native`:
   - `v1` equal-prompt remains the primary comparison everywhere.
   - `v1_sft_native` on Model B is reported alongside as **best-case / SFT-native B** sensitivity analysis.

---

## Changelog

### `v1_sft_native` (`prompts/pathology/v1_sft_native.txt`)
- **Origin:** Exact verbatim copy of `src/data/prompts.py::extraction_prompt` from `PathologySFT`.
- **Placeholders:** `{report_text}`
- **Output format:** Single JSON object matching `PathologyExtraction` (keys not listed in prompt instructions).

### `v1` (`prompts/pathology/v1.txt`) — **Default / Primary**
- **Origin:** Derived directly from `v1_sft_native` by appending the exact 13 field names and `{status, value, unit, evidence}` JSON schema specification already defined by `src/data/schema.py::PathologyExtraction`.
- **Documented diff vs `v1_sft_native`:**
  - Keeps lines 1–5 of `EXTRACTION_INSTRUCTIONS` verbatim (`Extract only findings...`, `Use status "unknown"...`, `Do not infer...`, `Preserve numerical values...`, `Include a supporting quotation...`).
  - Replaces the underspecified line `"Return only JSON matching the pathology extraction schema."` with the explicit 13-key JSON schema (`cancer_type`, `primary_site`, `histology`, `histologic_subtype`, `laterality`, `tumor_size`, `histologic_grade`, `lymphovascular_invasion`, `perineural_invasion`, `margins`, `lymph_nodes_positive`, `lymph_nodes_examined`, `pathologic_stage`, plus optional `evidence` and `missing_fields`), allowed `status` values (`"present"`, `"absent"`, `"unknown"`, `"indeterminate"`), and field value conventions (`tumor_size` numeric in `"cm"`, lymph node counts as integers, `"absent"` when explicitly negative/uninvolved/0 positive nodes, `"unknown"` when not documented in the report).
  - Keeps `"Report:\n{report_text}\n\nReturn the JSON object now."` identical to `v1_sft_native`.

### Phase 3 Test-Time Verification, Repair, and Chunk Prompts
- **`v1_repair` (`prompts/pathology/v1_repair.txt`):** Targeted JSON/clinical validation repair prompt for `v1` runs (`S2` `schema_retry` and `S6` `iterative_refinement`). Placeholders: `{validation_feedback}`, `{previous_json}`, `{report_text}`.
- **`v1_sft_native_repair` (`prompts/pathology/v1_sft_native_repair.txt`):** Compact SFT-style repair prompt paired with `v1_sft_native` runs (`S2` and `S6`). Placeholders: `{validation_feedback}`, `{previous_json}`, `{report_text}`.
- **`v1_critic` (`prompts/pathology/v1_critic.txt`):** Structured self-critic verification prompt (`V3` `LLMCritic`, always executed by the same model being evaluated). Placeholders: `{candidate_json}`, `{report_text}`.
- **`v1_chunk` (`prompts/pathology/v1_chunk.txt`) & `v1_sft_native_chunk` (`prompts/pathology/v1_sft_native_chunk.txt`):** Section-scoped extraction prompts for `S7` (`chunked_hierarchical`). Placeholders: `{section_name}`, `{report_text}`.

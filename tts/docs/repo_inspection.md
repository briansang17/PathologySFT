# Phase 1 Repository Inspection, Leakage Audit, and Pre-Registered TTS Design (Amended at Start of Phase 2)

**Workspace:** `/Users/briansang/Desktop/pathology_text` (`https://github.com/briansang17/PathologySFT.git`, commit `2aac6c5`)  
**TTS Root Directory:** `/Users/briansang/Desktop/pathology_text/tts/`  
**Architectural Reference Inspected:** `https://github.com/JustinaChano04/tts-finance` (`README.md`, `AGENTS.md`, `EXPERIMENTS.md`, `docs/pipeline.md`, and `src/`)  
**Status:** Phase 1 Gate **APPROVED** with 9 methodological amendments incorporated below **prior to running any model inference**.

---

## 1. Confirmed Repository Facts (Section 2 Resolution)

| Item | Confirmed Value |
|---|---|
| **Original pretrained model ID / revision** | **Model A (Primary):** `mlx-community/Qwen2.5-1.5B-Instruct-4bit` — **Instruct** variant, **1.5B** parameters (`Qwen2ForCausalLM`, 28 hidden layers, `hidden_size=1536`, `vocab_size=151936`, `max_position_embeddings=32768`), cached locally at HF Hub snapshot revision `8b403126fc14f14cfc99bb4cfa72ecbc129ea677`. *(Upstream unquantized `Qwen/Qwen2.5-1.5B-Instruct` commit SHA prior to `mlx-community` conversion: **UNKNOWN** — not recorded in cached `config.json`.)*<br>**Model C (Optional larger Qwen reference, cached locally):** `mlx-community/Qwen2.5-3B-Instruct-4bit` — **Instruct** variant, **3B** parameters (36 hidden layers), cached locally at HF Hub snapshot revision `4f83f8f146fdf28b512a06562b671d7af4fab457`.<br>**Other referenced Qwen ID:** `mlx-community/Qwen2.5-0.5B-Instruct-4bit` in `configs/eval.yaml` and `configs/sft_debug_0.5b.yaml` (not cached locally). |
| **Adapter / checkpoint path(s)** | **Model B (Executed Qwen SFT checkpoint — primary):** `results/mac_ablation_suite/_adapters/qwen25_15b/sft/` (`adapters.safetensors`, 10 MB, SHA-256 `3b6e72387773abd459ce3c75cd3af0fece5d33e872eb6f4b213a9c4c8e0105fe`, `TRAINING_COMPLETE` present; step checkpoints `0000050`..`0002000_adapters.safetensors` present; trained 2,000 iterations / 500 optimizer updates on sequence-fitted repaired multitask SFT data).<br>**Executed Qwen SFT+DPO checkpoint (excluded from Model B):** `results/mac_ablation_suite/_adapters/qwen25_15b/dpo/` (SHA-256 `402bc9becca85a4060db3b98160611c9869d586abe3357fdb34fbb32cd2ee2f9`; trained only on summary preferences `data/preferences_ceoa_summary/` and collapsed from `0.686` to `0.101` silver fact coverage).<br>**Unexecuted / empty Qwen adapter paths:** `adapters/e1_multitask/` (`adapter_config.json` only, **no `adapters.safetensors`**, aborted at step 40); `adapters/e2_extraction/` (never created); `results/mac_ablation_suite/_adapters/qwen25_15b_ablation_{ctx512,lora_r4_l4}/sft/` (empty directories). |
| **Adapter config (rank, alpha, target modules, quantization)** | • **Type:** `lora` (`mlx-lm` QLoRA over frozen 4-bit quantized base)<br>• **Rank ($r$):** `8`<br>• **Scale ($\alpha / r$):** `lora_parameters.scale = 20.0`, `dropout = 0.0` *(effective $\alpha = r \times \text{scale} = 160$; `mlx-lm` stores `scale` directly rather than an `"alpha"` key)*<br>• **Layers adapted:** `num_layers = 8` — last 8 transformer blocks (`model.layers.20`..`model.layers.27` of `0..27`)<br>• **Target modules (112 tensors):** `self_attn.{q_proj, k_proj, v_proj, o_proj}` and `mlp.{gate_proj, up_proj, down_proj}`<br>• **Quantization:** 4-bit affine MLX quantization (`bits = 4`, `group_size = 64`; base `torch_dtype = bfloat16`)<br>• **Training hyperparameters:** `iters = 2000`, `batch_size = 1`, `grad_accumulation_steps = 4`, `learning_rate = 2e-5`, `max_seq_length = 1024`, `mask_prompt = true`, `seed = 42`. |
| **Dataset location and version** | **Project / data version:** `project_version = "0.1.0"`.<br>• **Primary Gold Evaluation Benchmark (`TCGA-242`):** `data/raw/tcga242.zip` (SHA-256 `70faade7424e59af38a2973dc98ce5c9046fba8dbf24f09a057a181a4b0a5eb7`, Zenodo `10.5281/zenodo.20263861`, CC BY 4.0; Digital Registrar human expert JSON annotations).<br>• **Internal Source Corpus (also TCGA-derived — SECONDARY / SILVER ONLY):** `data/raw/TCGA_Reports.csv.zip` (SHA-256 `bbbc0ee0c75d8feb0bb246b4fa40e8e29bba9775d4a9e4f41e0b73a7955e1c12`, Kefeli & Tatonetti 2024, CC BY 4.0) $\to$ `data/processed/manifest.jsonl` (`9,504` kept reports). Both `TCGA_Reports.csv.zip` and `tcga242.zip` derive from TCGA surgical pathology reports; all `237` overlapping patients (`242` benchmark reports) were quarantined into `external_reserved` prior to creating internal splits.<br>• **Qwen SFT Training Data:** `results/mac_ablation_suite/_configs/data_mlx-community_Qwen2.5-1.5B-Instruct-4bit_1024/{train,valid}.jsonl` (sequence-fitted from `data/processed/mlx/multitask_gemma_ceoa_1024`, machine-rule silver labels `ground_truth: false`). |
| **Train / val / test split definition and sizes** | **1. Primary Gold Benchmark (`TCGA-242`, `data/splits/tcga242_split_v1.json` + `tts/configs/splits/tcga242_dev_subsplits_v1.json`):**<br>• Total valid scored reports: **`239` reports / `235` unique patients** (`1` duplicate `tcga3_25.json`; `2` skipped `tcga1_10.txt`, `tcga5_272.txt` lacking `cancer_data`).<br>• **`dev_prompt` (prompt fairness, smoke `n=3`, pilot `n=20`):** **`60` reports / `60` patients** (`breast: 13`, `colorectal: 12`, `esophagus: 12`, `liver: 12`, `stomach: 10`, `thyroid: 1`).<br>• **`dev_cal` (verifier threshold selection, confidence calibration, adaptive stopping):** **`60` reports / `59` patients** (`breast: 12`, `colorectal: 13`, `esophagus: 11`, `liver: 13` [12 pts], `stomach: 11`, `thyroid: 0`).<br>• **`final` (locked held-out test slice — Phase 5 only):** **`119` reports / `116` patients** (`breast: 24`, `colorectal: 25`, `esophagus: 25`, `liver: 24`, `stomach: 21`, `thyroid: 0`).<br>**2. Secondary Internal Silver Corpus (`data/processed/splits.jsonl`, `ground_truth = false` — SECONDARY ONLY):** `train = 6,132`, `validation = 1,303`, `test = 1,346`, `cancer_heldout (THCA) = 486`, `external_reserved = 237` reports/patients. |
| **Patient identifiers available?** | **Yes (`100%` coverage).** 12-char TCGA barcodes (`TCGA-XX-XXXX`) exist on all `9,504` internal reports and all `239` `TCGA-242` reports (`22` TSS institutions in `dev`, `21` in `final`). Multi-report patients are grouped strictly into a single split (`0` patient overlap across `train`, `dev_prompt`, `dev_cal`, and `final`). |
| **Existing extraction schema** | `src/data/schema.py::PathologyExtraction` (`data/schemas/pathology_extraction.schema.json`): 13 fields (`cancer_type`, `primary_site`, `histology`, `histologic_subtype`, `laterality`, `tumor_size`, `histologic_grade`, `lymphovascular_invasion`, `perineural_invasion`, `margins`, `lymph_nodes_positive`, `lymph_nodes_examined`, `pathologic_stage`) + `evidence` + `missing_fields`, with `FindingStatus` in `{present, absent, unknown, not_applicable, indeterminate}`. Scored against 10 expert-gold `TCGA-242` fields (`evidence_spans_present: false`). |
| **Existing prompt(s)** | `src/data/prompts.py::extraction_prompt` (`EXTRACTION_INSTRUCTIONS` — omits the 13 field names in prompt text); `src/data/prompts_v3.py::extraction_prompt_v3` (CueTrim + compact lines for Gemma v3). |
| **Existing inference script(s)** | `src/training/inference.py` (single-pass MLX greedy without `top_p`/`top_k`/`repetition_penalty`, token counts, or caching); `src/training/self_consistency.py` (MLX batched voting). |
| **Existing metrics** | `src/evaluation/{extraction,benchmark,tcga242_models,eval_v3,bootstrap}.py` and `src/verification/verifier.py`. |
| **Python version, key dependencies, preferred backend** | `.venv/bin/python`: Python `3.11.6` on `macOS-14.6.1-arm64` (`16.0 GiB` unified RAM); `mlx==0.32.5`, `mlx-lm==0.32.2`, `transformers==5.26.0`, `pydantic==2.14.4`, `numpy==2.4.6`, `scipy==1.17.1`, `scikit-learn==1.9.1`, `pytest==9.2.0` (`torch` and `peft` not installed in `.venv`). Preferred backend: **`mlx`** (`mlx-lm`). |
| **Existing experiment tracking / results locations** | File-based JSON/JSONL/YAML manifests and scorecards under `results/` (`report_to: null`). |

---

## 2. Pre-Registered Amendments & Methodological Specifications (Amendments 1–9)

### 2.1 Amendment 1: Pre-Registered Prompt-Fairness Decision Rule (Fixed Before Viewing Any Outputs)

- **Why two prompts exist on `dev_prompt`:** `src/data/prompts.py::extraction_prompt` (`prompts/pathology/v1_sft_native.txt`) states *"Return only JSON matching the pathology extraction schema"* without naming any of the 13 schema keys or nested `{status, value, unit, evidence}` structure. Model B memorized those keys during SFT, whereas Model A (`Qwen2.5-1.5B-Instruct-4bit` with no adapter) cannot guess exact key names unless they appear in the prompt. `prompts/pathology/v1.txt` keeps identical clinical instructions, identical report text, and the identical 13-field `PathologyExtraction` JSON schema, adding only the explicit list of 13 field names and `{status, value, unit, evidence}` schema specification.
- **Pre-registered decision rule (locked prior to Phase 2 inference):**
  1. **Equal-prompt `v1` (`prompts/pathology/v1.txt`) is PRIMARY** for **both** Model A and Model B across the entire core experiment matrix (`A0–A10` vs `B0–B10`) so inputs are byte-identical across model families.
  2. **Native-prompt `v1_sft_native` (`prompts/pathology/v1_sft_native.txt`) on Model B** is evaluated alongside `v1` on `dev_prompt` (and reported in baselines as **best-case / SFT-native B** if `v1` alters B's format recall), while `v1_sft_native` on Model A is recorded on `dev_prompt` purely to quantify the schema-underspecification penalty.
  3. Under no circumstances is `TCGA-242 final` used to choose or tune prompts.

### 2.2 Amendment 2: TCGA-242 Digital Registrar Label Mapping, `not_applicable`, and `CONFLICTING`

Direct inspection of all `239` scored `TCGA-242` gold JSON files (`2,390` field instances across the 10 mapped fields) and all Qwen SFT training completions established the following exact status semantics:

1. **Digital Registrar Gold $\to$ Canonical `ExtractionStatus` (`PRESENT`, `ABSENT`, `NOT_REPORTED`, `INDETERMINATE`, `CONFLICTING`):**
   - `PRESENT` (`1,027 / 2,390` gold cells): explicit non-null clinical finding (`cancer_laterality`, `histology`, numeric `tumor_size` converted `mm / 10.0 -> cm`, `grade` $\in \{1,2,3,4\}$, `pathologic_stage_group`/`stage_group`/`overall_stage`, `lymphovascular_invasion == true`, `perineural_invasion == true`, any `margins[*].margin_involved == true`, `regional_lymph_node` sum `involved > 0`, and `regional_lymph_node` sum `examined >= 0`).
   - `ABSENT` (`367 / 2,390` gold cells): explicit negative clinical documentation (`lymphovascular_invasion == false`, `perineural_invasion == false`, non-empty `margins` with all `margin_involved == false`, and `regional_lymph_node` with all entries valid and summed `involved == 0`).
   - `NOT_REPORTED` (`996 / 2,390` gold cells): `null` values in `cancer_data` (including all paths listed under `_meta.intentional_nulls`, e.g., `cancer_data.perineural_invasion` in 213 reports, `cancer_data.stage_group` in 130 reports) or empty/partial `margins` / `regional_lymph_node` arrays where documentation is missing. **`NOT_REPORTED` (`unknown` in v1 JSON) is never merged with or scored as `ABSENT`.**
   - `INDETERMINATE` (`0 / 2,390` gold cells in `TCGA-242`; `1,297` silver cells in Qwen SFT training data): non-boolean/ambiguous invasion or malformed node entries in `map_gold`, or model predictions of `"indeterminate"` when a report states *"equivocal / cannot be assessed"*.
2. **Where `"not_applicable"` maps:**
   - Across all `239` `TCGA-242` gold JSON files, `"not_applicable"` / `"N/A"` strings appear **`0` times** in `cancer_data`. Across all Qwen Model B SFT training extraction completions, `"not_applicable"` also appears **`0` times** (`present: 4,600`, `unknown: 8,882`, `indeterminate: 1,297`, `absent: 821`, `not_applicable: 0`).
   - If a model emits `"status": "not_applicable"`, `tts` preserves `raw_status = "not_applicable"` on `ExtractedField` for diagnostics and maps its canonical `ExtractionStatus` to **`NOT_REPORTED`** (because procedural/anatomical non-applicability means no positive or negative tumor finding is reported, and must **never** be scored as an explicit clinical negation `ABSENT`).
3. **Why Model B cannot natively emit `CONFLICTING` in single-pass decoding (`B0`):**
   - `PathologyExtraction` (`src/data/schema.py::FindingStatus`) defines only `{present, absent, unknown, not_applicable, indeterminate}`. Model B never saw `"conflicting"` as an extraction status during SFT.
   - Consequently, `B0` (single-pass greedy) cannot emit `CONFLICTING` natively; `CONFLICTING` is a **TTS-emergent / validator-emergent status** produced when (a) `sampling_vote` encounters irreconcilable split votes across incompatible values (e.g., `ABSENT` vs `PRESENT` or `2.4 cm` vs `4.1 cm` below consensus threshold), (b) `deterministic_validator` detects cross-section conflicting measurements/polarities, or (c) `evidence_verifier` / `refinement` flags contradictory passages in the source report.

### 2.3 Amendment 3: Redesigned Evidence Metrics (No Gold Spans Exist)

Because `tcga242_split_v1.json` confirms `evidence_spans_present: false` (Digital Registrar annotations contain structured clinical values, not character offsets), **span precision and span recall against gold spans are undefined and are NOT reported**. Instead, `tts/src/tts/evaluation/metrics.py` measures evidence traceability via four concrete, auditable quantities:

1. **Exact-Substring Grounding Rate (`exact_substring_rate` & `normalized_substring_rate`):** Fraction of non-`NOT_REPORTED` field predictions that supply a non-empty `evidence` quote found verbatim in `report_text` (strict character-exact match with `(char_start, char_end)` offsets, plus case/whitespace-normalized substring match tracked separately).
2. **Deterministic Evidence-to-Value Support Rate (`evidence_support_rate`):** Fraction of non-`NOT_REPORTED` field predictions whose `evidence` quote is both located in the source report **and** deterministically supports the claimed status, polarity/negation, numeric value, unit (`mm` $\leftrightarrow$ `cm`), measurement type, laterality/site, and section authority (`deterministic_validator` / `verification.verifier`).
3. **Unsupported-Extraction Rate (`unsupported_extraction_rate`):** Complement of `evidence_support_rate` over all active claims (`1 - supported_claims / total_claims`, counting missing quotes, fabricated/paraphrased non-substring quotes, and quotes that contradict or fail to support the claimed value), reported alongside **`hallucination_rate_on_not_reported`** (fraction of gold `NOT_REPORTED` fields where the model asserts a non-`NOT_REPORTED` claim).
4. **Manual Support Audit Sample (`audit_sample`):** Every run exports a deterministic stratified audit sample (`audit_sample.jsonl` / Markdown table in pilot & final reports) pairing `(report_id, field, status, value, evidence_quote, exact_substring_match, deterministic_verdict, report_window)` so human/manual inspection directly verifies whether quotes genuinely support values rather than merely overlapping report text.

### 2.4 Amendment 4: Exact Record of Prior Gemma & Rule-Extractor Exposure on `TCGA-242`

Inspection of `results/` confirms the complete history of `TCGA-242` evaluations prior to this TTS project:

1. **Pre-split full `TCGA-242` runs (`n = 239` reports, Dec 6–15, 2026 — Gemma-3-1B & deterministic rules only):**
   - `results/metrics/tcga242_extractor_before.json`, `tcga242_extractor.json`, `tcga242_conditional_before.json`, `tcga242_conditional.json` (`src/evaluation/benchmark.py` scoring `src/data/extract.py` deterministic regex rules; `src/data/extract.py` was repaired on Dec 12 and re-scored on all 239 reports).
   - `results/metrics/tcga242_models.json` and `results/predictions/tcga242_{gemma_base,grade_*,nodes_*,size_*,polarity_*,repair_gemma,narrative_*}.jsonl`: Gemma-3-1B-IT-QAT-4bit (`base`, `e1_gemma3`, `e1_gemma3_choice`, `e1_gemma3_ceoa`) evaluated on extraction, candidate-choice, narrative QA/summaries, and CEOA summary audits.
2. **Post-split `TCGA-242 final` runs (`n = 119` reports, Dec 17–20, 2026 — Gemma-3-1B & v2 rules only):**
   - `results/v2/final_eval/final_{ext,qa,sum,unc}_{gemma_base,e1_gemma3_ceoa,v2_multitask_seed*,v2_routed_seed*}.jsonl` (Gemma v1/v2 evaluations).
   - `results/v3/preds/final_{ext,qa,sum,unc}_v3_seed{42,137,2026}_{greedy,vote5}.jsonl` and `final_ext_rules_v2.jsonl`, scored in `results/v3/eval/all_final/scorecard.json` (Gemma v3 & `extract_report_v2` tool evaluations).
3. **Zero Qwen Exposure Confirmed:**
   - Neither **Model A (`mlx-community/Qwen2.5-1.5B-Instruct-4bit`)**, nor **Model B (`results/mac_ablation_suite/_adapters/qwen25_15b/sft`)**, nor **Model C (`Qwen2.5-3B-Instruct-4bit`)** has ever been run or scored on `TCGA-242` (`dev` or `final`). Prior Qwen inference in `results/mac_ablation_suite/qwen25_15b_{base,sft,sft_dpo}/predictions.jsonl` ran solely on `250` internal silver summarization prompts (`internal_test_summaries.jsonl`).
   - Caveat retained for full transparency: because `src/verification/verifier.py` and `src/data/extract_v2.py` were developed during earlier v2/v3 iterations in the parent repo, we treat `TCGA-242 final` as **strictly untouched for Qwen & TTS design** while explicitly noting the parent repo's Dec 6–20 Gemma/rule history in `EXPERIMENTS.md` and the final report.

### 2.5 Amendment 5: Token-Length Distribution vs `1,024` SFT `max_seq_length` & Inference Truncation Policy

Measured with the exact `mlx-community/Qwen2.5-1.5B-Instruct-4bit` tokenizer (`AutoTokenizer`, including Qwen2.5 chat-template framing):

| Split (`n`) | Metric | `min` | `p25` | `p50` | `p75` | `p90` | `max` | `> 1,024` tokens | `prompt + 512 > 1,024` | `> 2,048` tokens |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`TCGA-242 dev` (`120`)** | Report body only | `146` | `418` | `809` | `1,311` | `1,877` | `3,469` | `45` (`37.5%`) | — | `9` (`7.5%`) |
| **`TCGA-242 dev` (`120`)** | Full chat prompt | `278` | `550` | `941` | `1,443` | `2,009` | `3,601` | `50` (`41.7%`) | `94` (`78.3%`) | `12` (`10.0%`) |
| **`TCGA-242 final` (`119`)** | Report body only | `185` | `442` | `805` | `1,122` | `1,648` | `4,035` | `40` (`33.6%`) | — | `6` (`5.0%`) |
| **`TCGA-242 final` (`119`)** | Full chat prompt | `317` | `574` | `937` | `1,254` | `1,780` | `4,167` | `52` (`43.7%`) | `96` (`80.7%`) | `6` (`5.0%`) |

- **Contrast with Model B SFT training (`max_seq_length = 1,024`):** During SFT (`fit_sequences.py`), `2,198 / 4,000` (`55.0%`) of Qwen training prompts were tail-truncated so `prompt + completion <= 1,024` tokens (fitting inside 16 GB activation memory during backprop).
- **Inference Truncation Policy (Locked):**
  1. **Zero input prompt truncation at inference** (`max_input_tokens = None`; `Qwen2.5-1.5B` supports `32,768` RoPE positions and max prompt length on `TCGA-242` is `4,167` tokens, requiring `< 1.6 GiB` KV-cache + weights in 4-bit MLX). Tail-truncating surgical pathology reports at inference would slice off synoptic summaries, lymph-node tallies, TNM staging, and addenda that routinely appear at the end of reports.
  2. **Output token budget:** `max_new_tokens = 768` for JSON extraction (sufficient for all 13 JSON fields + verbatim evidence quotes without premature cutoff; any hit of `max_new_tokens` without closing JSON is flagged `truncated = True`, `error_type = "truncated"`).
  3. **Mandatory length stratification:** All evaluation analyses stratify performance into **`short_in_window` (`chat_prompt <= 1,024` tokens)** vs **`long_out_of_window` (`chat_prompt > 1,024` tokens)** to test directly whether Model B degrades above its 1,024-token SFT cap and whether TTS mitigates long-report errors (Question 9).

### 2.6 Amendment 6: Disjoint `dev_prompt` and `dev_cal` Subsets within `TCGA-242 dev`

Saved in `tts/configs/splits/tcga242_dev_subsplits_v1.json` (`seed = 20261220`, patient-grouped, cancer-stratified):

- **`dev_prompt` (`60` reports / `60` unique patients):** Used for Phase 2 prompt fairness check (`v1` vs `v1_sft_native`), **`dev_smoke` (`dev_prompt[0:3]`: `tcga1_8.txt`, `tcga2_14.txt`, `tcga5_23.txt`)**, and **`dev_pilot` (`dev_prompt[0:20]`: 4 breast, 4 colorectal, 4 liver, 4 esophagus, 4 stomach)**.
- **`dev_cal` (`60` reports / `59` unique patients):** Reserved **exclusively** for Phase 4 verifier threshold selection, confidence temperature scaling / ECE / Brier calibration, and adaptive controller stopping rules (supporting out-of-fold 5-fold patient-grouped CV inside `dev_cal` as well).
- **Verified zero overlap:** `dev_prompt` $\cap$ `dev_cal` = `0` reports, `0` patients; `(dev_prompt ∪ dev_cal)` $\cap$ `final` = `0` reports, `0` patients.

### 2.7 Amendment 7: Minimum Detectable Effect (MDE) on `TCGA-242 final` (`n = 119` Reports / `116` Patients) & Secondary Silver Label

At two-sided $\alpha = 0.05$ and $80\%$ statistical power ($z_{1-\alpha/2} + z_{1-\beta} = 1.9600 + 0.8416 = 2.8016$), for paired difference $\Delta = p_B - p_A$ with discordant fraction $d = P(Y_A \neq Y_B)$ across $K$ independent patient clusters (with average cluster design effect $\text{DEFF} = 1 + (m - 1)\rho_{\text{ICC}}$):

$$\text{MDE}_{80\%} \approx 2.8016 \times \sqrt{\frac{d \cdot \text{DEFF}}{N_{\text{items}}}}$$

| Granularity on `TCGA-242 final` | Sample Size | Assumed Paired Discordance $d$ (& Cluster $\text{DEFF}$) | Analytical $\text{MDE}_{80\%}$ ($\alpha=0.05$, two-sided) | Half-Width of 95% CI ($\pm 1.96 \cdot \text{SE}$) |
|---|---|---|---|---|
| **Report-level binary rate** (e.g., parse validity, report error-free rate) | `119` reports (`116` patient clusters, $m \approx 1.03$) | $d = 0.10 \to 0.25$ ($\text{DEFF} \approx 1.02$) | **`8.2` to `12.9` percentage points** | `±5.7` to `±9.0` pp |
| **All scored fields micro-accuracy** (`10` fields $\times$ `119` reports) | `1,190` field cells (`116` patient clusters, $m = 10.26$) | $d = 0.08 \to 0.20$, $\rho_{\text{ICC}} = 0.15$ ($\text{DEFF} \approx 2.39$) | **`3.6` to `5.6` percentage points** | `±2.5` to `±3.9` pp |
| **Gold-known fields recall / verified F1** (`PRESENT` + `ABSENT` subset) | `588` known field cells (`116` patient clusters, $m = 5.07$) | $d = 0.10 \to 0.25$, $\rho_{\text{ICC}} = 0.15$ ($\text{DEFF} \approx 1.61$) | **`4.6` to `7.3` percentage points** | `±3.2` to `±5.1` pp |
| **Single per-field accuracy** (e.g., `tumor_size` known $n = 48$; `LVI` known $n = 64$) | `48` to `119` items | $d = 0.15 \to 0.25$ | **`11.0` to `20.2` percentage points** | `±7.7` to `±14.1` pp |

- **Interpretation rule:** Differences smaller than ~`3.5–5.0` pp on aggregate field metrics (or ~`8–13` pp on single-report / single-field subsets) with overlapping paired patient-cluster 95% bootstrap CIs **cannot** be claimed as statistically significant improvements and will be reported as inconclusive / within noise. Exact empirical MDE from observed paired variance is computed automatically in `tts/src/tts/evaluation/stats.py`.
- **Internal Silver Dataset Status:** `data/processed/mlx/*/test.jsonl` (`n = 1,346`, `ground_truth = false`) is strictly labeled **`SECONDARY (machine_silver)`** everywhere and is never mixed with or presented as clinical ground truth.

### 2.8 Amendment 8: TCGA Corpus Provenance & Exact n-Gram / Near-Duplicate Leakage Audit

1. **Corpus Provenance:** **Both** the internal SFT/silver corpus (`data/raw/TCGA_Reports.csv.zip`, `9,504` deduplicated reports from Kefeli & Tatonetti, *Patterns* 2024) and the external expert benchmark (`data/raw/tcga242.zip`, `242` reports from the Digital Registrar TCGA-242 release) originate from The Cancer Genome Atlas (TCGA) surgical pathology report collection. During initial ingestion (`src/data/overlap.py`), all `242` TCGA-242 reports matched `237` TCGA patient IDs in `manifest.jsonl` (`220` exact text SHA-256 matches and `22` OCR/whitespace-variant matches of the same patients), and all `237` patients were quarantined into `external_reserved` before `train`, `validation`, and `test` were created.
2. **Exact Word 5-Gram & 13-Gram Jaccard Near-Duplicate Audit (Verified via Inverted Index):**
   To rule out unflagged cross-patient duplicate reports or copy-pasted diagnostic sections between SFT training data (`3,115` unique reports in Qwen SFT `train.jsonl` and all `6,132` internal `train` reports) and `TCGA-242` (`120` `dev` + `119` `final`), we computed **exact** word 5-gram and word 13-gram Jaccard similarity across every `(train, eval)` report pair:

| Comparison | Shingle Size | `p50` | `p95` | `p99` | `max` | Pairs `> 0.25` | Pairs `> 0.50` | Pairs `> 0.80` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Qwen SFT `train` (`3,115`) vs `TCGA-242 dev` (`120`) | Word **5-gram** Jaccard | `0.0054` | `0.0541` | `0.1101` | `0.4521` | `6` | **`0`** | **`0`** |
| Qwen SFT `train` (`3,115`) vs `TCGA-242 final` (`119`) | Word **5-gram** Jaccard | `0.0052` | `0.0507` | `0.1176` | `0.3697` | `5` | **`0`** | **`0`** |
| Qwen SFT `train` (`3,115`) vs `TCGA-242 dev` (`120`) | Word **13-gram** Jaccard | `0.0000` | `0.0135` | `0.0519` | `0.2024` | **`0`** | **`0`** | **`0`** |
| Qwen SFT `train` (`3,115`) vs `TCGA-242 final` (`119`) | Word **13-gram** Jaccard | `0.0000` | `0.0113` | `0.0549` | `0.1925` | **`0`** | **`0`** | **`0`** |
| Full Internal `train` (`6,132`) vs `TCGA-242 dev` (`120`) | Word **13-gram** Jaccard | `0.0000` | `0.0158` | `0.0557` | `0.2024` | **`0`** | **`0`** | **`0`** |
| Full Internal `train` (`6,132`) vs `TCGA-242 final` (`119`) | Word **13-gram** Jaccard | `0.0000` | `0.0120` | `0.0559` | `0.1925` | **`0`** | **`0`** | **`0`** |

   - **Inspection of top-similarity pairs:** The highest pairs (`TCGA-ED-A66Y` vs `TCGA-ED-A66X` [`tcga5_201.txt`, 13-gram Jaccard `0.2024`] and `TCGA-DD-AAW2` vs `TCGA-DD-AAVZ` [`tcga5_192.txt`, 13-gram Jaccard `0.1925`]) are **distinct patients** from the same hospital Tissue Source Sites (`ED`, `DD`) that share standardized CAP hepatocellular carcinoma synoptic checklist field labels while differing in patient measurements, dates, and diagnoses. **Zero near-duplicate report leakage (`> 0.50` 5-gram or `> 0.25` 13-gram Jaccard) exists.**

### 2.9 Amendment 9: Greedy Determinism & Throughput (`tokens/sec`) Accounting

- **Greedy Determinism:** Unit and MLX integration tests enforce exact string and token-count identity across repeated `temperature = 0.0` calls on identical prompts for both Model A and Model B.
- **Throughput Accounting:** `Generation`, `ComputeRecord`, `InferenceResult`, and `Evaluator` record `output_tokens_per_sec` (`output_tokens / latency`) and `total_tokens_per_sec` (`(input_tokens + output_tokens) / latency`) on every call, example, and run summary.

---

## 3. Architecture & Phase Plan Summary

See `tts/AGENTS.md` and `tts/docs/pipeline.md` for full interface contracts (`LLM.generate`, `Task.load` / `Task.build_prompt`, `InferenceStrategy.run`, `Verifier.verify` $\to$ `InferenceResult` $\to$ `Evaluator.evaluate`) and Mermaid flow diagrams.

- **Phase 2 (Current):** Core `models/`, `tasks/`, `verifiers/{matching,deterministic_validator}`, `strategies/greedy`, redesigned `evaluation/{metrics,evaluator,diagnostics}`, `cache`, `manifest`, `runner`, offline + MLX parity/determinism/leakage pytest suite, and `A0`/`B0` smoke (`n=3`) + `dev_pilot` (`n=20`) under `v1` (primary) and `v1_sft_native` (sensitivity) on `dev_prompt` only (`TCGA-242 final` untouched). **Hard stop at Phase 2 Gate.**
- **Phase 3:** Sampling + majority voting (`S2`), Best-of-N (`S3`), self-refinement (`S4`), LLM evidence verification (`S5`), full compute tracking, pilot runs, and measured `N=16` full-matrix runtime estimate. **Hard stop at Phase 3 Gate.**
- **Phase 4:** Full deterministic validator integration (`S6`), `dev_cal`-only confidence calibration (temperature scaling, ECE, Brier), adaptive controller (`S7`), combined TTS (`S8`), and matched-cost adaptive vs fixed-N pilot check. **Hard stop at Phase 4 Gate.**
- **Phase 5:** Locked `TCGA-242 final` experiment matrix in priority order + ablations + paired patient-cluster bootstrap / McNemar / Holm–Bonferroni statistics + error taxonomy & transitions. **Hard stop at Phase 5 Gate.**
- **Phase 6:** Publication-grade tables, 9 mandatory figures, manual evidence-audit table, automated Markdown research report answering all 9 research questions, and full test verification.

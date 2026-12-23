# PathologySFT: Complete Repository Audit & Restructuring Plan

**Audit Date:** 2026-12-22  
**Repository:** `/Users/briansang/Desktop/pathology_text`  
**Target Hardware:** Apple Mac M1 (16 GB unified memory, macOS arm64, MLX 0.32.5 / MLX-LM 0.32.2, Python 3.11.6)

---

## 1. Existing Architecture

The repository has evolved through **three main pipeline generations (v1 → v2 → v3)** plus **four self-contained companion subprojects** living inside the same directory tree:

| Layer / Subproject | Disk Size | Status | Role |
| --- | ---: | --- | --- |
| Core `src/` (v1 + v2 + v3) | 2.7 MB | Active (v3), Legacy (v1/v2) | Corpus ingestion, rule extractors v1/v2, CueTrim & BM25 context builders, compact & JSON targets, MLX LoRA SFT, DPO, verifier, self-consistency voting, v3 scorecard evaluator |
| `configs/` + `configs/v2/` + `configs/v3/` | 244 KB | Fragmented | 60+ YAML files across three generations without role-based grouping (`models/`, `training/`, `evaluation/`, `data/`) |
| `data/` | 5.9 GB | Preserved | Raw TCGA-Reports (9,523), TCGA-242 gold (242), HANCOCK (742), processed manifests, patient-safe splits, v1/v2/v3 MLX datasets, DPO preference pairs, JSON schema |
| `adapters/` | 2.7 GB | Preserved | LoRA adapters for v1 (`e1_gemma3*`, `e1_llama32`), v2 (14 stage3/4/5 adapters), v3 (`multitask_seed42/137/2026`, `ablation/`) |
| `results/` | 1.6 GB | Preserved | Metrics, predictions, `mac_ablation_suite/` (3-SLM SFT+DPO), v2 stage0–5 & final_eval, v3 eval/ablation/order_test/latency/figures |
| `clinical-evidence-omission-auditor/` | 2.2 GB | Companion | Standalone BioClinicalBERT + MiniLM + LightGBM omission auditor with its own `.venv` |
| `tts/` | 29 MB | Companion | Test-time scaling framework comparing Pretrained vs PathologySFT Qwen2.5-1.5B on TCGA-242 dev pilot (`n=20`) |
| `flagit_pathology/` | 1.1 MB | Companion | Traditional ML (TF-IDF + LogReg/SVM/HistGB) + regex + hybrid validation/review queue benchmark |
| `harness2_pathology/` | 324 KB | Companion | Zero-API recursive prompt/harness editor experiment using local 1.5B–3B SLMs |
| `graphify-out/` | 23 MB | Tooling | AST/doc knowledge graph (6,213 nodes, 12,970 edges) |

---

## 2. Purpose of Each Major Script

### `src/data/` (Data Ingestion, Rules, Schemas, Dataset Builders)
- `parse_reports.py`: Ingests `TCGA_Reports.csv.zip` (9,523 rows → 9,504 kept; 18 exact duplicates removed, 1 short row removed). NFKC + whitespace normalization while preserving raw text.
- `overlap.py`: Checks patient-ID and normalized SHA-256 overlap between TCGA-Reports and TCGA-242 (242 reports / 237 unique patients; 220 hash matches + 22 patient-only matches). Assigns all 237 patients to `external_reserved`.
- `split_reports.py`: Patient-level stratified split (seed 42), holding out `THCA` (486) as `cancer_heldout`, excluding `external_reserved` (237), and splitting remaining 8,781 into `train` (6,132), `validation` (1,303), `test` (1,346).
- `schema.py`: Pydantic v2 schema (`PathologyExtraction`, 13 fields, `FindingStatus` enum: `present`, `absent`, `unknown`, `not_applicable`, `indeterminate`). Exports `data/schemas/pathology_extraction.schema.json`.
- `extract.py` (v1) & `extract_v2.py` (v2): Deterministic rule extractors. v2 adds lossless section spans (`addendum`/`final_diagnosis`/`synoptic`/`microscopic`/`gross`/`clinical_history`), authority hierarchy, exact character-indexed `EvidenceRecord` spans, and improved multi-field rules (macro status accuracy on TCGA-242 rose `0.589 → 0.632 → 0.722`).
- `compact_targets.py`: v3 compact line-based extraction format (`field: status=value | "quote"` ending in `END`, ~144 tokens vs ~460 tokens for v2 nested JSON) + parser + JSON converter.
- `prompts.py` (v1) & `prompts_v3.py` (v3): Prompt templates and shared `build_context` (CueTrim) used identically at train and eval time in v3.
- `build_dataset.py` (v1), `build_dataset_v2.py` (v2), `build_dataset_v3.py` (v3): Multi-task JSONL dataset builders (extraction, QA, summarization, uncertainty). v3 adds CueTrim context, compact targets, quote masking (0 ungrounded quotes), balanced documentation states, and noisy `not_mentioned` filtering.
- `generate_extraction.py`, `generate_qa.py`, `generate_summaries.py`, `generate_uncertainty.py`, `choice_sft.py`: Per-task target generators.
- `generate_preferences.py` & `generate_summary_preferences.py`: Synthetic DPO preference pair builders (now archived conceptually with DPO).
- `ceoa_summary_filter.py`: CEOA-based summary filter (v1/v2; shown to hurt summary coverage).
- `make_data_variants.py`: Builds DCLM-style data-ablation subsets (`random70`, `heuristic70`, `lq70`, `lq50`).
- `audit.py`, `examples.py`, `summary_consistency.py`: Dataset validation, audit sampling (`data/processed/audit/sample.jsonl`), and summary consistency checks.

### `src/retrieval/`, `src/filtering/`, `src/verification/`, `src/interfaces/`
- `retrieval/cue_trim.py`: Query-aware verbatim sentence selector (CueTrim). Keeps 83% of rule-evidence sentences while folding 65% of boilerplate as `[...]`; never paraphrases.
- `retrieval/bm25.py` & `chunker.py`: v2 BM25 chunk retriever (caused train/eval format mismatch in v2).
- `filtering/label_quality.py`: DCLM-style logistic regression silver-label quality model (OOF AUC 0.91 against TCGA-242 dev gold).
- `filtering/filter_v2.py`, `quality_scorer.py`, `claim_checker.py`, `ceoa_fast_cpu.py`: v2 summary quality filters (shown to degrade coverage).
- `verification/verifier.py`: Deterministic claim verifier (`verify_field_extraction`, `verify_extraction_bundle`) checking verbatim substring grounding and value-quote consistency (0.9% false acceptance, 3.5% false rejection on synthetic tests).
- `interfaces/contracts.py` & `manifest.py`: Frozen data contracts and run manifest helpers.

### `src/training/`
- `train_sft.py`: MLX-LM LoRA SFT wrapper with strict 16 GB Mac M1 guardrails (refuses full fine-tuning, enforces `batch_size == 1`, validates keys against `mlx_lm.lora.CONFIG_DEFAULTS`, dry-run by default until `--execute`).
- `run_v3_round.py`: Resumable end-to-end v3 orchestrator (`data → prompts → rules → train → infer → vote → eval → viz`) with Metal crash auto-retry.
- `run_data_ablation.py`: 1,000-iter proxy ablation runner for DCLM data variants.
- `self_consistency.py`: Verifier-weighted per-field voting (`k=5` + greedy + optional rules voter), selective abstention, and MBR summary selection.
- `inference.py`: Batched/single-item MLX inference wrapper.
- `fit_sequences.py`: Token-length fitter for MLX-LM 1,024-token budget.
- `train_dpo.py` & `dpo_loss.py`: Two-phase cached-reference MLX DPO trainer (**deprecated/archived — caused severe regressions**).
- `mac_mlx_ablation_suite.py` & `colab_train_sft_dpo.py`: 3-SLM sequential Mac MLX suite and optional cloud GPU Colab trainer.
- `router.py`: Task-to-adapter router (had `adapters` vs `routes` config-key bug in v2 Stage 5).
- `mlx_capabilities.py`: Environment and MLX-LM capability probe.

### `src/evaluation/`
- `eval_v3.py`: Primary v3 canonical scorecard evaluator (verified extraction precision/recall/F1/hallucination, QA balanced accuracy, summary fact F1 + false "not documented" + unsupported numbers, uncertainty macro-F1, patient-cluster bootstrap 95% CIs).
- `benchmark.py`: TCGA-242 deterministic extractor benchmark (`tcga242_extractor.json`).
- `tcga242_split.py`: Patient-stratified TCGA-242 split (`dev`: 120 reports / 119 patients; `final`: 119 reports / 116 patients).
- `order_test.py` & `latency_test.py`: Verifier-vs-voting order ablation and Apple M1 latency profiling (`greedy` 7.5s/report vs `vote5` 25.7s/report).
- `internal_test_summaries.py`, `ceoa_audit.py`, `hancock_external.py`, `choice_heldout.py`, `narrative_tasks.py`, `polarity_tasks.py`, `tcga242_models.py`, `score_colab_ablations.py`: Task-specific and historical evaluators.
- `stage0_baseline_audit.py`, `stage3_eval.py`, `stage4_runner.py`, `final_eval.py`, `run_v2_gpu_pipeline.py`, `eval_adapters.py`, `eval_retrieval_extraction.py`: v2 stage runners and evaluators.
- `extraction.py`, `qa.py`, `summarization.py`, `hallucination.py`, `robustness.py`, `bootstrap.py`, `common.py`, `visualize_v3.py`: Metric primitives, bootstrap CIs, and plotting.

---

## 3. Data-Flow Dependency Map

```mermaid
flowchart TD
    A["Raw Corpora<br/>TCGA_Reports.csv.zip (9,523)<br/>tcga242.zip (242) | HANCOCK (742)"] --> B["parse_reports.py<br/>NFKC + dedup -> manifest.jsonl (9,504)"]
    B --> C["overlap.py<br/>Patient + hash check -> 237 external_reserved"]
    C --> D["split_reports.py<br/>Patient-stratified -> train (6,132), val (1,303),<br/>test (1,346), THCA heldout (486)"]
    D --> E["extract_v2.py<br/>Section-aware rules + exact EvidenceRecord spans"]
    E --> F["cue_trim.py + compact_targets.py<br/>build_dataset_v3.py (3,947 train / 399 valid)"]
    F --> G["train_sft.py (MLX-LM LoRA)<br/>4-bit base, rank 8, 8 layers, bs=1, ga=4, 1024 ctx"]
    G --> H["Adapters<br/>adapters/v3/multitask_seed{42,137,2026}"]
    H --> I["inference.py / self_consistency.py<br/>Greedy or Verifier-Weighted Vote5"]
    I --> J["verification/verifier.py<br/>Substring quote + value consistency check"]
    J --> K["evaluation/eval_v3.py + error_analysis<br/>Canonical matching, Macro-F1, Bal Acc, Bootstrap CIs"]
    A --> L["tcga242_split.py<br/>dev (120) / final (119) expert gold"]
    L --> K
```

---

## 4. Current Training & Evaluation Pipelines

- **Active Primary Training Pipeline (v3):** `src/training/run_v3_round.py` → `build_dataset_v3.py` → `train_sft.py` (MLX-LM LoRA, 4-bit quantized base, rank 8, scale 20, dropout 0.05, last 8 layers, `batch_size=1`, `grad_accumulation_steps=4`, `max_seq_length=1024`, cosine decay LR `2e-5 → 2e-6`, ~3,947 iterations = 1 epoch).
- **Active Primary Evaluation Pipeline (v3):** `src/evaluation/eval_v3.py` scoring extraction (verified F1, recall, hallucination, parse validity), QA (balanced accuracy, false abstain), summarization (fact F1, false "not documented", unsupported numbers), and uncertainty (macro-F1, over-abstain) with patient-cluster bootstrap 95% CIs on `TCGA-242` `dev` (120) and `final` (119).

---

## 5. Existing Datasets and Their Roles

| Dataset | Location | Size | Label Type | Split / Role |
| --- | --- | ---: | --- | --- |
| TCGA-Reports | `data/raw/TCGA_Reports.csv.zip` | 9,523 raw / 9,504 kept | Unlabeled → Rule silver | Train (6,132), Val (1,303), Internal Test (1,346), THCA Holdout (486), External Reserved (237) |
| TCGA-242 Gold | `data/raw/tcga242.zip` | 242 raw / 239 scored | Expert human JSON | External benchmark: `dev` (120 reports / 119 pts) and `final` (119 reports / 116 pts) via `data/splits/tcga242_split_v1.json` |
| HANCOCK | `data/raw/hancock/` | 742 notes | External surgical notes | External grade-extraction check (79 stating grade, 525 omitting) |
| v3 CueTrim Compact | `data/processed/v3/cuetrim_compact/` | 3,947 train / 399 valid | Rule v2 silver | Active primary SFT dataset |
| v1/v2 MLX Datasets | `data/processed/mlx/`, `data/processed/v2/` | Various | Rule v1/v2 silver | Historical experiments |
| Preference Pairs | `data/preferences/`, `data/preferences_ceoa_summary/` | 1,700 train / 300 valid | Synthetic negatives | Archived DPO experiments |

---

## 6. Existing Models and Configurations

Locally cached Apple Silicon 4-bit MLX models:
1. `mlx-community/gemma-3-1b-it-qat-4bit` — Primary model across v1, v2, v3, and Mac ablation suite.
2. `mlx-community/Qwen2.5-1.5B-Instruct-4bit` — Evaluated in `mac_ablation_suite/` (base, SFT, SFT+DPO), `tts/` (base vs SFT + 8 TTS strategies), `flagit_pathology/`, and `harness2_pathology/`.
3. `mlx-community/Llama-3.2-1B-Instruct-4bit` — Evaluated in v1 (`e1_llama32`), `mac_ablation_suite/` (base, SFT), and `flagit_pathology/`.
4. `mlx-community/Qwen2.5-3B-Instruct-4bit` — Evaluated in `flagit_pathology/` and `harness2_pathology/`.

---

## 7. Successful vs. Unsuccessful Approaches

### Successful Approaches (Evidence-Backed)
1. **Deterministic Rule Extractor v2 (`rules_v2_tool`)**: Achieves **0.616 verified Extraction F1** (`0.570` recall, `1.000` parse) on TCGA-242 `final` (`0.622` on `dev`), still outperforming every fine-tuned 1B SLM on structured extraction alone.
2. **v3 Multitask LoRA SFT (Gemma-3-1B, CueTrim + Compact Targets + Balanced States + Matched 1-Epoch Budget)**:
   - Parse validity: `0.496` (base) / `0.00–0.02` (v2) → **`1.000`** across all 3 seeds.
   - Verified Extraction F1: `0.000` (base) / `0.222` (v1) → **`0.388–0.422`** (greedy) → **`0.480`** (`vote5 + rules`, hallucination cut 6× from `0.363 → 0.061`).
   - QA Balanced Accuracy: `0.275` (base) / `0.508` (v1) → **`0.539–0.612`** (false abstain `0.934 → 0.171`).
   - Uncertainty Macro-F1: `0.186` (base) / `0.224` (v1) → **`0.576–0.604`** (`absent` F1 `0.00 → 0.78`).
   - Summary Fact F1: `0.423` (base) / `0.464` (v1) → **`0.511–0.586`** with seed SD collapsing from `0.19` (v2) to `0.03` (v3).
3. **Verifier-Weighted Self-Consistency Voting (Extraction Only)**: Raises verified Extraction F1 by `+0.039–0.092` across seeds (`check_then_vote` / `vote_then_check` / `escalate_field` all beat greedy and plain voting with 95% patient-bootstrap CIs excluding 0).
4. **Cross-SLM SFT on Internal-Test Summaries (`n=250`)**: SFT consistently improved all three SLMs over base: `Llama-3.2-1B` (`0.492 → 0.705` silver fact cov), `Qwen2.5-1.5B` (`0.503 → 0.686`), `Gemma-3-1B` (`0.485 → 0.630`).
5. **Pretrained Qwen2.5-1.5B + Evidence-Weighted TTS (`tts/` dev pilot, `n=20`)**: Canonical accuracy rose `0.475 → 0.600` (`p < 0.0001`), unsupported rate dropped `0.447 → 0.034`, beating single-pass SFT Qwen (`0.485`).
6. **Line-Choice SFT (`e1_gemma3_choice`)**: `0.929` line match on internal test (`n=2,224`) and `1.000` on HANCOCK grade-bearing notes (`n=79`).

### Unsuccessful Approaches (Evidence-Backed — To Archive)
1. **Direct Preference Optimization (DPO) on Summaries (`mac_ablation_suite`)**: Despite `98.3%–98.5%` training preference accuracy and near-zero training loss (`0.002–0.012`), DPO caused **catastrophic downstream collapse** on both Gemma-3-1B (silver fact coverage `0.630 → 0.477`, clinical coverage `0.683 → 0.443`, unsupported numbers `0.078 → 0.093`) and Qwen2.5-1.5B (silver fact coverage `0.686 → 0.101`, ROUGE-L `0.666 → 0.167`, omission rate `0.229 → 0.844`). See `experiments/archived/dpo/WHY_NOT_USED.md`.
2. **v2 Short-Budget Training (240 iters = 60 updates)**: Severe undertraining caused 0–2% extraction parse rate and wild seed variance (`0.28–0.68` summary F1).
3. **v2 Verbose Nested JSON Target (~460 tokens, duplicated evidence)**: Triggered endless key-repetition loops in 1B models.
4. **v2 BM25 Context (Train/Eval Format Mismatch)**: 63% of train prompts were `...`-joined chunks vs 0% of eval prompts.
5. **CEOA & Weighted Summary Quality Filters**: Targeted minority failure modes (7% unsupported numbers) while worsening the dominant failure mode (74% omissions), dropping dev fact coverage `0.52 → 0.36 → 0.14`.
6. **v2 Stage 5 Task Routing**: Config-key bug (`adapters` vs `routes`) silently fell back to the untouched base model (byte-identical MD5).
7. **MBR Medoid Voting for Summaries**: Biased toward longer `Not documented:` boilerplate (`0.566 → 0.490` fact F1).
8. **Harness² Local 1.5B–3B Prompt Self-Editing**: `0/2` valid schema patches from Qwen2.5-3B editor.

---

## 8. Redundant / Duplicated Code

1. **Three dataset builders**: `build_dataset.py` (v1), `build_dataset_v2.py` (v2), `build_dataset_v3.py` (v3). Only v3 is active; v1/v2 remain needed only for historical tests/reproducibility.
2. **Two rule extractors**: `extract.py` (v1) and `extract_v2.py` (v2, which imports constants from `extract.py`).
3. **Multiple overlapping evaluators**: `extraction.py`, `eval_retrieval_extraction.py`, `eval_adapters.py`, `final_eval.py`, `stage3_eval.py`, `eval_v3.py`, plus separate evaluators inside `tts/` and `flagit_pathology/`.
4. **Stale top-level documentation**: `README.md`, `UPDATE_SUMMARY.md`, and `reports/technical_report.md` are frozen at Dec 15 (v1) and still claim DPO and Qwen SFT were never run, completely omitting the Dec 16 Mac 3-SLM SFT+DPO suite, Dec 17–19 v2 pipeline, and Dec 19–22 v3 breakthrough.

---

## 9. Potential Bugs & Methodological Weaknesses

1. **Critical Mac Sandbox / CPU-CI Bug in `src/utils/seed.py`**: Calling `import mlx.core as mx` inside `set_seed()` triggers a **C++ `SIGABRT` (exit code 134)** whenever Metal is unavailable (e.g., macOS sandbox or CPU-only CI), crashing `pytest` even though `set_seed()` wraps it in `try/except Exception`. Fix: guard MLX seeding with an explicit environment check or subprocess/device check so CPU-only data code and tests never abort.
2. **Failing Unit Test (`tests/test_v2_cpu_pipeline.py::test_mean_sd_and_gpu_pipeline_dry_run`)**: Fails in dry-run check; needs inspection and repair.
3. **Hardcoded Absolute Paths in Historical Artifacts**: Older JSONs (`ingest_summary.json`, `results/e1_gemma3_ceoa/status.json`, `results/metrics/internal_test_summaries.json`) contain `/Users/briansang/pathology_text/...` instead of repo-relative paths.
4. **TCGA-242 Prior Exposure**: TCGA-242 was inspected during Dec 6–15 rule repairs; `final` (119 reports) is locked for v3 model selection (decisions made on `dev`), but is not a pristine unseen clinical test set.
5. **CEOA Train/Val Patient Overlap**: `data/splits/tcga242_split_v1.json` documents 12 TCGA-242 patients in `clinical-evidence-omission-auditor` `train_pairs.parquet` and 4 in `val_pairs.parquet` — another reason CEOA is excluded from the primary pipeline.
6. **Clinician Audit Incomplete**: `data/processed/audit/sample.jsonl` (50 rows) still has blank human verdicts.
7. **DPO Length Truncation**: `max_seq_length: 512` discarded ~80% of preference pairs (`1,339–1,366 / 1,700`), causing severe overfitting on ~336–361 short reports.
8. **Missing Structured Error Analysis & Unified Experiment Registry**: Errors are scattered in `examples.md` rather than categorized systematically with per-field confusion matrices, error taxonomies, and corrective actions.

---

## 10. Missing Functionality

1. **Unified Pipeline Entry Point (`scripts/run_pipeline.py`)** + modular stage scripts (`scripts/prepare_data.py`, `scripts/train.py`, `scripts/evaluate.py`).
2. **Role-Based Config Hierarchy (`configs/{models,training,evaluation,data}/`)** with a single `configs/pipeline.yaml` pointing to the active v3 workflow.
3. **Automated Error Analysis Engine (`src/evaluation/error_analysis.py`)** classifying errors into structured types (numerical extraction error, tumor-size categorization error, negation error, histological confusion, missing-value error, hallucination, ambiguous text, multi-specimen error, evidence attribution error) with per-category summaries and actionable recommendations.
4. **Unified Experiment Registry & Cross-Model Comparison (`results/comparisons/`)** aggregating all executed models (Gemma-3-1B, Qwen2.5-1.5B, Llama-3.2-1B, Rules v2) with consistent metrics, per-category F1/precision/recall/support, and explicit caveats where evaluation sets differ.
5. **Comprehensive Per-Category Evaluation Report** (balanced accuracy, macro-F1, micro-F1, weighted-F1, per-category F1/precision/recall/specificity, confusion matrices, unit-normalized numerical accuracy e.g. `2.4 cm == 24 mm`, evidence grounding, unsupported extraction rate, JSON validity, patient-level bootstrap CIs).
6. **Formal Archive Documentation**: `experiments/archived/dpo/WHY_NOT_USED.md` and `experiments/archived/unsuccessful_training/WHY_NOT_USED.md`.

---

## 11. Recommended Architecture & Restructuring Plan

To preserve 100% backward compatibility with existing imports (`PYTHONPATH=src`), checkpoints (`adapters/`), datasets (`data/`), and tests (`tests/`), while establishing the clean target layout:

1. **Preserve in place (no destructive moves of multi-GB data/checkpoints)**:
   - `data/raw/`, `data/processed/`, `data/schemas/`, `data/splits/`
   - `adapters/` (large `.safetensors` checkpoints stay in place; referenced via relative paths)
   - `src/` core package layout (keeping `data/`, `retrieval/`, `filtering/`, `verification/`, `training/`, `evaluation/`, `interfaces/`, `utils/` working, while adding `src/preprocessing/`, `src/models/`, `src/inference/`, `src/extraction/`, `src/validation/` clean facade/core modules so both existing imports and the clean modular architecture work seamlessly).
2. **Add Clean Role-Based Structure**:
   - Top-level docs: `README.md`, `PROJECT_OBJECTIVE.md`, `PROJECT_AUDIT.md`, `ROADMAP.md`
   - `configs/{models,training,evaluation,data}/` + `configs/pipeline.yaml` (keeping existing `configs/v3/` intact and referencing cleanly)
   - `scripts/{prepare_data.py,train.py,evaluate.py,run_pipeline.py}`
   - `experiments/{baselines,supervised_finetuning,preprocessing,model_comparison,ablations,archived/{dpo,unsuccessful_training,deprecated_methods}}/`
   - `evaluation/{internal_validation,held_out_testing,error_analysis,reports}/`
   - `results/{metrics,comparisons,experiment_logs}/`
   - `docs/{methodology.md,data_dictionary.md,experiment_history.md,model_selection.md,hardware_requirements.md}`
3. **Archive DPO & Unsuccessful Methods**:
   - Move DPO configs (`configs/dpo.yaml`, `configs/dpo_gemma3_ceoa.yaml`) or copy+document them under `experiments/archived/dpo/` with a comprehensive `WHY_NOT_USED.md`.
   - Document v2 undertrained/verbose-JSON/BM25/CEOA-filter/router-bug failures under `experiments/archived/unsuccessful_training/WHY_NOT_USED.md` and `experiments/archived/deprecated_methods/WHY_NOT_USED.md`.
   - Remove `train-dpo` from the primary recommended workflow (keep legacy CLI compatibility only with an explicit deprecation notice).
4. **Fix Bugs & Build Missing Evaluation / Error-Analysis / Pipeline Modules**:
   - Fix `src/utils/seed.py` Metal-sandbox `SIGABRT` bug.
   - Fix `tests/test_v2_cpu_pipeline.py` failure.
   - Build `src/evaluation/comprehensive_eval.py` (per-category F1, balanced accuracy, macro/micro/weighted F1, confusion matrices, unit-normalized numeric matching, negation & missing-value accuracy, evidence support, patient-cluster bootstrap CIs).
   - Build `src/evaluation/error_analysis.py` (automated error taxonomy & corrective-action report).
   - Run full data-quality & leakage audit script on `data/processed/` and `data/splits/`.
   - Run evaluation & error analysis across all existing v1/v2/v3/rules predictions to populate `evaluation/` and `results/comparisons/`.
   - Add automated unit tests and run the complete test suite + `scripts/run_pipeline.py` end-to-end verification.

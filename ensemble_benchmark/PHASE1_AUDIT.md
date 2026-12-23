# Phase 1 Audit: PathologySFT Ensemble Benchmark

**Date:** 2026-12-22
**Git HEAD:** `dd47f439efcfa4e57ebfe6adff56c143c9cb7722` (note: working tree has uncommitted edits from prior restructuring; no existing files were modified or overwritten by this benchmark).
**New Folder:** `ensemble_benchmark/` (`src/`, `tests/`, `configs/`, `results/`, `plots/`).

---

## 1. Repository & Reusable Code

| Area | Existing Module(s) to Reuse |
|---|---|
| TCGA-242 loading & splits | `src/evaluation/narrative_tasks.py` (`load_cases`), `src/evaluation/tcga242_split.py` (`load_tcga242_split`, `filter_cases_by_split`) |
| Context trimming & prompts | `src/retrieval/cue_trim.py`, `src/data/prompts_v3.py`, `src/data/compact_targets.py` |
| Deterministic extractor | `src/data/extract_v2.py` (`rules_v2` baseline) |
| Verifier | `src/verification/verifier.py` (`verify_extraction_bundle`) |
| Existing canonical eval & bootstrap | `src/evaluation/eval_v3.py` (`canonical_value`, `grade_from_answer`, `HISTOLOGY_SYNONYMS`), `src/evaluation/bootstrap.py` |
| Existing MLX inference & voting | `src/training/inference.py`, `src/training/self_consistency.py` |

**Environment note:**
- Python 3.11.6 (`.venv/bin/python`), macOS 14.6.1 arm64 (Apple M1, 16 GB unified memory).
- Installed: `numpy` 2.4.6, `scipy` 1.17.1, `scikit-learn` 1.9.1, `pandas` 3.1.2, `matplotlib` 3.11.2, `pydantic` 2.14.4, `pyyaml` 6.0.4, `pytest` 9.2.0, `mlx` (Metal GPU requires running inference outside the standard sandbox).
- Not installed: `torch`, `jsonschema`.

---

## 2. Splits, Leakage & Duplicate Audit

### Split Table
| Split | Path | Reports | Unique Patients | Label Provenance |
|---|---|---:|---:|---|
| `train` | `data/processed/splits.jsonl` | 6,132 | 6,132 | Rule-derived silver (`extract_v2.py`) |
| `validation` | `data/processed/splits.jsonl` | 1,303 | 1,303 | Rule-derived silver |
| `test` (internal) | `data/processed/splits.jsonl` | 1,346 | 1,346 | Rule-derived silver |
| `cancer_heldout` (`THCA`) | `data/processed/splits.jsonl` | 486 | 486 | Rule-derived silver |
| `external_reserved` | `data/processed/splits.jsonl` | 237 | 237 | Excluded (TCGA-242 patients) |
| **TCGA-242 `dev` (validation)** | `data/raw/tcga242.zip` + `tcga242_split_v1.json` | **120** | **119** | **Expert human gold JSON** |
| **TCGA-242 `final` (locked test)** | `data/raw/tcga242.zip` + `tcga242_split_v1.json` | **119** | **116** | **Expert human gold JSON** |

### Leakage Checks (Verified Directly)
- Patient overlap across `train` / `validation` / `test` / `cancer_heldout` / `external_reserved`: **0**.
- Patient overlap `TCGA-242 dev` vs `final`: **0**.
- Patient overlap `TCGA-242 dev` / `final` vs `train` / `validation` / `test` / `cancer_heldout`: **0** (all 119 + 116 patients are solely in `external_reserved`).
- Exact SHA-256 text hash overlap `train` ∩ `val`, `train` ∩ `test`, `val` ∩ `test`: **0**.
- Exact SHA-256 text hash overlap `dev` ∩ `final`: **0**.
- Exact SHA-256 text hash overlap `TCGA-242` vs `splits.jsonl` (excl. `external_reserved`): **0**.

### Data Caveats Discovered
1. **Within-split exact-duplicate report texts (same patient):**
   - `dev`: 1 duplicate pair — `TCGA-DD-A4NE` (`tcga5_88.txt`, `tcga5_89.txt`). Effective unique texts/patients = **119**.
   - `final`: 3 duplicate pairs — `TCGA-IG-A625` (`tcga3_10.txt`, `tcga3_11.txt`), `TCGA-IG-A6QS` (`tcga3_12.txt`, `tcga3_13.txt`), `TCGA-L5-A8NR` (`tcga3_54.txt`, `tcga3_55.txt`). Effective unique texts/patients = **116**.
   - For patient-level stats, McNemar / Cochran's Q will use **one preselected report per patient** (e.g., lexicographically first `report_id`, which also deduplicates the exact-duplicate pairs).
2. **Prior exposure note (`tcga242_split_v1.json`):** `"TCGA-242 scores were examined earlier in this project (Dec 6-15), so the final half is not a pristine unseen test set."` This must be stated prominently in `FINAL_REPORT.md`.
3. **Historical CEOA overlap:** `tcga242_split_v1.json` flags 12 patients in legacy `train_pairs.parquet` and 4 patients in `val_pairs.parquet` overlapping TCGA-242. **`e1_gemma3_ceoa` will be excluded** from this benchmark to prevent leakage.
4. **Evidence spans absent in gold:** `evidence_spans_present: false` in `tcga242_split_v1.json` (gold JSON stores values/nulls, not verbatim quotes).
5. **Skipped/duplicate gold files:** 2 skipped (`tcga1_10.txt`, `tcga5_272.txt` — missing `cancer_data`), 1 duplicate (`tcga3_25.json` = `tcga3_24.txt`).
6. **Singleton category:** 1 `thyroid` patient (`TCGA-EL-A3H5`) is assigned to `dev` (`final` has 0 thyroid).
7. **Cancer mix:** `breast` (25 dev / 24 final pts), `colorectal` (25 / 25), `esophagus` (23 / 22), `liver` (24 / 24), `stomach` (21 / 21), `thyroid` (1 / 0).

---

## 3. Target Fields & Class Counts (TCGA-242 Gold)

10 scored fields (note: `cancer_type`, `primary_site`, `histologic_subtype` are not gold-scored in TCGA-242):

| Field | Type | Dev (`n=120`) status counts | Dev unique vals (top) | Final (`n=119`) status counts | Final unique vals (top) |
|---|---|---|---|---|---|
| `histologic_grade` | categorical/ordinal | present: 111, unknown: 9 | 4 (`2`: 57, `3`: 48, `1`: 4, `4`: 2) | present: 109, unknown: 10 | 4 (`2`: 50, `3`: 45, `1`: 13, `4`: 1) |
| `histology` | categorical | present: 120 | 15 (`adenocarcinoma`: 33, `HCC`: 24, `NST`: 19, `tubular_adeno`: 15, `SCC`: 11) | present: 119 | 10 (`adenocarcinoma`: 37, `HCC`: 24, `NST`: 19, `tubular_adeno`: 14, `SCC`: 11) |
| `laterality` | categorical | present: 25, unknown: 95 | 2 (`right`: 13, `left`: 12) | present: 24, unknown: 95 | 2 (`left`: 12, `right`: 12) |
| `lymph_nodes_examined` | integer count | present: 95, unknown: 25 | 37 | present: 100, unknown: 19 | 36 |
| `lymph_nodes_positive` | integer count | present: 59, absent(0): 36, unknown: 25 | 14 (`0`: 36, `1`: 12, `2`: 10) | present: 57, absent(0): 43, unknown: 19 | 17 (`0`: 43, `1`: 13, `2`: 11) |
| `lymphovascular_invasion` | polarity | present: 36, absent: 27, unknown: 57 | 1 (`present`) | present: 27, absent: 37, unknown: 55 | 1 (`present`) |
| `margins` | polarity | present: 11, absent: 106, unknown: 3 | 1 (`involved`) | present: 13, absent: 102, unknown: 4 | 1 (`involved`) |
| `pathologic_stage` | categorical | present: 8, unknown: 112 | 5 (`IIB`: 3, `IIIA`: 2, `IA`: 1, `IVC`: 1, `IIIB`: 1) | present: 5, unknown: 114 | 4 (`IIIC`: 2, `IIB`: 1, `IIIA`: 1, `I`: 1) |
| `perineural_invasion` | polarity | present: 4, absent: 9, unknown: 107 | 1 (`present`) | present: 6, absent: 7, unknown: 106 | 1 (`present`) |
| `tumor_size` | numeric (`cm`) | present: 50, unknown: 70 | 33 | present: 48, unknown: 71 | 32 |

*Key observation:* `pathologic_stage` (8 dev / 5 final present) and `perineural_invasion` (4 dev / 6 final present, 9 / 7 absent) are very sparse — per-category F1 will have wide CIs for these fields.

*No `indeterminate` gold labels appear in TCGA-242*, though our normalization and voting schema will still preserve `present`, `absent`, `unknown` (not reported), and `indeterminate` as strictly distinct classes as required.

---

## 4. Available Local Models (Cached in `~/.cache/huggingface/hub/` + Adapters)

### Small Language Models (4-bit MLX, local M1)
| Model Key | Base Checkpoint | Params | Label | Available Adapters (Non-DPO, Non-CEOA) |
|---|---|---:|---|---|
| `gemma3_1b` | `mlx-community/gemma-3-1b-it-qat-4bit` | 1.0B | Base + **SFT** | `adapters/v3/multitask_seed42` (3,447 iters, CueTrim compact v3), `multitask_seed137` (3,947), `multitask_seed2026` (3,947); `results/mac_ablation_suite/_adapters/gemma3_1b/sft` (2,000 iters, summary-oriented) |
| `qwen25_15b` | `mlx-community/Qwen2.5-1.5B-Instruct-4bit` | 1.5B | Base + **SFT** | `results/mac_ablation_suite/_adapters/qwen25_15b/sft` (2,000 iters) |
| `llama32_1b` | `mlx-community/Llama-3.2-1B-Instruct-4bit` | 1.0B | Base + **SFT** | `adapters/e1_llama32` (4,000 iters, v1 JSON format), `results/mac_ablation_suite/_adapters/llama32_1b/sft` (2,000 iters) |
| `qwen25_3b` | `mlx-community/Qwen2.5-3B-Instruct-4bit` | 3.0B | **Base only** | None (no SFT adapter exists) |

### Other Cached / Non-LLM Assets
- `rules_v2` (`src/data/extract_v2.py`): Deterministic rule-based extractor (0 params, <10 ms/report).
- Not MLX-ready for extraction generation: `Qwen/Qwen3-VL-2B-Instruct` (no `torch` installed), `Bio_ClinicalBERT` / `BiomedBERT` (encoders), `whisper-large-v3-turbo`.
- Excluded: all DPO adapters (archived due to measured collapse), `e1_gemma3_ceoa` (historical TCGA-242 patient overlap).

### Implications for Ensemble Arms (E3 & E4 — Need Review)
We have **4 distinct generative SLM base checkpoints** (`gemma3_1b`, `qwen25_15b`, `llama32_1b`, `qwen25_3b`), **3 distinct SLM architectures with SFT adapters** (`gemma3_1b` v3, `qwen25_15b` mac_sft, `llama32_1b` e1/mac_sft), plus **3 independent seeds** of `gemma3_1b` v3 SFT (`42`, `137`, `2026`), plus **1 deterministic extractor** (`rules_v2`).

**Proposed options for 5-member E3 (different models, same prompt) and E4 (different models & prompts, balanced):**
- **Option A (4 distinct SLMs + rules_v2 = 5 distinct extractors, no duplicated votes):**
  `gemma3_1b (SFT v3 seed42)` + `qwen25_15b (SFT mac or base — pick on val)` + `llama32_1b (SFT e1 or base — pick on val)` + `qwen25_3b (base)` + `rules_v2`.
- **Option B (4 distinct SLMs only, k=4 — pure LLM ensemble, no rules_v2):**
  Adjust E3/E4 size from 5 to **4** explicitly (no silent duplication). Compare `rules_v2` separately as a non-LLM baseline.
- **Option C (5 neural models using 3 Gemma v3 seeds + Qwen2.5-1.5B + Llama-3.2-1B):**
  `gemma3_1b (v3_seed42)` + `gemma3_1b (v3_seed137)` + `gemma3_1b (v3_seed2026)` + `qwen25_15b (base/SFT)` + `llama32_1b (base/SFT)`. *(Note: 3 of 5 share the Gemma-3-1B architecture.)*

*(Note: `adapters/v3/multitask_seed42` ran 3,447 iters vs 3,947 for seeds 137/2026; we should verify on validation which single model is best for E0.)*

---

## 5. Questions for Your Review Before Phase 2

1. **E3 / E4 5-member composition:** Do you prefer **Option A** (4 SLMs + `rules_v2`), **Option B** (4 distinct SLMs, adjusted to k=4), or **Option C** (3 Gemma v3 seeds + Qwen2.5-1.5B + Llama-3.2-1B)?
2. **Existing `dev` predictions reuse:** We already have `results/v3/preds/dev_ext_v3_seed{42,137,2026}_greedy.jsonl` (compact line format, 120 reports each). Should E0–E4 use **strict JSON output** across all arms (to match the JSON validity metric directly), or reuse compact format where applicable? (For E1/E2/E3/E4 we will save every raw generation + seed + prompt ID + latency + tokens regardless.)
3. **Deduplicating the 4 exact-duplicate same-patient pairs:** Confirm we keep patient-level clustering over all 120 dev / 119 final reports for primary metrics, and use the lexicographically first `report_id` per patient for McNemar / Cochran's Q.

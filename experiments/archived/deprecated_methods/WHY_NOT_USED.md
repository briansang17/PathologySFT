# Why Deprecated Methods Are Archived

This directory archives experimental methods that were tested and did not demonstrate measurable value over the primary v3 pipeline.

---

## 1. `harness2_pathology/` (Recursive Local SLM Prompt/Harness Self-Editing)
- **Archived Location:** `experiments/archived/deprecated_methods/harness2_pathology/`
- **Intent:** Test whether local 1.5B–3B MLX SLMs (`Qwen2.5-3B-Instruct-4bit` as editor, `Qwen2.5-1.5B-Instruct-4bit` as executor) can recursively improve extraction prompts and section priorities via a `Propose–Probe–Compose` loop without changing model weights.
- **Measured Result (`qwen15_by_qwen3_smoke`, 100% offline Apple M1, `1m48s`):**
  - Executor baseline: `json_parse_rate = 0.3333`, `evidence_exact_precision = 0.1818`, `clinical_hard_flags = 15`, `composite_score = 0.2742`.
  - Editor (`Qwen2.5-3B`): `2/2` proposals parsed as JSON, **`0/2` passed the editable-patch schema** (`invalid_schema: 2`, `improved: false`).
- **Why Archived:** 1.5B–3B local SLMs cannot reliably emit strict harness-edit patch schemas without brittle few-shot templates, adding complexity with zero measured gain. Reconsider only if a substantially stronger editor model is available and beats v3 SFT + verifier on `TCGA-242 dev`.

## 2. v2 BM25 Chunk Retrieval Context (`src/retrieval/bm25.py`, `src/retrieval/chunker.py`)
- **Intent:** Shorten reports by retrieving top BM25 chunks.
- **Measured Result:** Introduced a severe train/eval format mismatch (63% of extraction training prompts were `...`-joined 500-char chunks vs. 0% of evaluation prompts) and split numeric measurements across chunk boundaries (`3.` / `0 CM`).
- **Replacement:** `CueTrim` (`src/retrieval/cue_trim.py`), shared identically between training and evaluation (`prompts_v3.build_context`), preserving whole verbatim sentences (0.689 vs 0.678 proxy recall with 22% fewer characters).

## 3. Legacy Exact-String Value Matching
- **Why Deprecated:** Penalized clinically identical values (`invasive ductal carcinoma` vs `invasive_carcinoma_no_special_type`; `moderately differentiated` vs grade `2`; `2.4 cm` vs `24 mm`), understating verified extraction F1 by `0.14–0.15` across all systems and corrupting the label-quality classifier. Replaced by canonical value & unit-normalized matching in `src/evaluation/eval_v3.py` and `src/evaluation/comprehensive_eval.py`.

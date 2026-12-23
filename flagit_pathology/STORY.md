# The Story of `flagit_pathology`: Building an Evidence-Grounded Pathology Extraction Framework

## 1. Where This Started

PathologySFT began as a reproducible, text-only Apple Silicon (`MLX`) study asking whether small language models (Gemma-3-1B, Llama-3.2-1B, Qwen2.5-1.5B) improve on surgical pathology reports after supervised fine-tuning and DPO. It already had strong building blocks: 9,504 ingested TCGA reports across 32 cancer types (`data/processed/manifest.jsonl`), strict patient-level splits with thyroid carcinoma (`THCA`) held out (`data/processed/splits.jsonl`), and the 242-report human-annotated external gold benchmark (`data/raw/tcga242.zip`).

What it did **not** yet have was a single, modular, Flag-It-inspired **text-to-structured-data pipeline** where preprocessing, section prioritization, ontology versioning, extraction, deterministic validation, uncertainty calibration, and human review are cleanly separated and independently testable—without touching or overwriting any existing PathologySFT experiments, adapters, or results.

That became **`flagit_pathology/`**, built in its own isolated subdirectory inside the workspace.

---

## 2. Inspecting Flag-It: Source Code Over Assumptions

The first engineering rule was simple: **verify what Flag-It actually implements from source code, not from descriptions.**

We cloned `https://github.com/JustinaChano04/Flag-It` into a temporary directory and read the Python source directly. Four architectural strengths were real, battle-tested, and immediately worth adapting:

1. **Immutable Pydantic v2 contracts & content-hash versioning** (`flag_it/contracts/`, `flag_it/pipeline/versions.py`): Every stage communicates through strict, frozen records stamped with short SHA-256 content hashes of the rules/schema used.
2. **Deterministic check engine** (`flag_it/decide/checks/engine.py`): Pure checks return explicit outcomes (`NoFinding`, `Fail`, `Unclear`, `NotEvaluated`), carry severity levels (`hard`, `review`, `guidance`), and receive deterministic `uuid5` IDs so re-running the same snapshot produces the same flags.
3. **Immutable human-in-the-loop review queue** (`flag_it/review/queue.py`): Model runs waiting for review live separately from human `ReviewOutcome` records; predictions are never mutated in place.
4. **Evaluation philosophy** (`flag_it/evals/categorizer/score.py`): Instead of reporting a single headline accuracy, Flag-It scores coverage-by-confidence curves, slice breakdowns (`seen` vs `new`), `cant_tell` rates, and ranked `costly_errors`.

And we also uncovered an important factual surprise by reading the code:
- **Flag-It's `understand/categorize.py` is a deterministic CSV lookup table (`mcc_to_category.csv`), not TF-IDF + Logistic Regression / SVM / LightGBM / CatBoost.** Those traditional ML baselines were therefore designed and implemented fresh for `flagit_pathology` inside `extraction/classifier_extractor.py`.

---

## 3. Architectural Design & Key Engineering Decisions

We designed `flagit_pathology/` as a strict linear pipeline of independently testable modules:

```
Raw Report
  → Module A: Offset-preserving preprocessing (preprocessing/normalize.py)
  → Module B: 9-section clinical detector & priority ranking (section_detection/detector.py)
  → Module C/G/E0: Swappable extractors (Regex / Traditional ML / LLM / Hybrid)
  → Module D: Versioned YAML ontology & normalization (categorization/)
  → Module E: Exact-substring evidence verification (validation/evidence_validator.py)
  → Module H: Schema + Flag-It-style clinical rule engine (validation/)
  → Module I: Multi-signal confidence, ECE, Brier & abstention (uncertainty/)
  → Module J: Append-only human review queue (review/review_queue.py)
```

### Non-negotiable design rules baked into code:
- **Never destroy original text or offsets**: `normalize_with_offsets()` keeps a character-level `char_map` back to `original_text`, preserves negations and rare medical terms, and detects duplicates and truncation.
- **Exact-substring evidence only**: `verify_evidence_span()` checks `evidence in report.original_text`. Paraphrased LLM claims are **never** silently accepted—they are downgraded to `MissingnessStatus.UNSUPPORTED` with a `HARD` `ValidationFlag`.
- **7-state missingness taxonomy**: `reported`, `explicitly_negative`, `not_reported`, `indeterminate`, `not_applicable`, `conflicting_evidence`, and `unsupported`. Missing never collapses into negative.
- **Zero-GPU CPU usability**: Everything except optional MLX/HF LLM inference runs cleanly in the existing `.venv` using only `pydantic`, `pyyaml`, `numpy`, `pandas`, `scikit-learn`, and `scipy`.
- **Immutable separation of human labels**: `ReviewQueueStore` writes `queue.jsonl` and `outcomes.jsonl` separately and exports **only** rows with `verified_for_training=True` to SFT JSONL.
- **Zero patient leakage**: `load_internal_split_subset()` asserts disjoint patient sets across `train`, `test`, and `THCA` `cancer_heldout`, verified by `tests/test_leakage.py`.

---

## 4. What Testing & Profiling Caught Along the Way

Building fast, realistic tests and running on real data caught four concrete issues before anything could silently mislead results:

### Bug 1: Negation overlap in `regex_extractor.py`
When testing `"No lymphovascular invasion identified."`, the negative pattern matched `"No lymphovascular invasion"` (stopping before `"identified"`), while the positive pattern matched `"lymphovascular invasion identified"`—causing the extractor to falsely flag the clean sentence as `conflicting_evidence`. Checking span overlap plus a 20-character preceding negation lookback fixed it immediately.

### Bug 2: TNM micrometastasis truncation in `normalization.py`
`normalize_tnm("pN1mi", axis="N")` returned `"pN1"` because `(is|mi|[0-4X][a-d]?)` matched the digit before checking for the trailing `mi`. Reordering to `(is|[0-4X](?:mi|[a-d])?)` preserved `pN1mi`.

### Bug 3: OpenMP thread contention inside the macOS sandbox
Running `TruncatedSVD` + `HistGradientBoostingClassifier` (the transparent fallback when `lightgbm` is not installed) spun for >120s under default thread counts. Reducing the SVD projection to 32 components and running with `OMP_NUM_THREADS=1` cut the entire end-to-end benchmark (loading 109 MB manifest, fitting 3 ML ensembles, scoring 242 gold + 150 held-out reports) to **31 seconds**.

### Bug 4: Silent masking in the first-pass `TCGA-242` gold JSON parser
Our initial per-variable evaluation printed `gold_status_counts: {"not_reported": 242}` for `tumor_grade`, `lymph_nodes_examined`, and `lymph_nodes_positive`. Inspecting the actual JSON inside `tcga242.zip` revealed why:
- `grade` is stored as a **bare integer** (`1`, `2`, `3`, `4` in 221/242 reports), which `normalize_grade()` didn't accept yet.
- `regional_lymph_node` is stored as a **list of per-station dicts** (`examined` / `involved` in 198/242 reports), not a single top-level dict.

Fixing both produced one of the best scientific lessons of the project:
- `tumor_grade` exact match jumped from an artificial `0.2769` to a **real `0.6694` (`0.5880` Macro F1)** on 221 graded reports.
- `lymph_nodes_examined` and `lymph_nodes_positive` dropped from an inflated `0.8554` / `0.8306` (fake `not_reported` agreement) to an **honest `0.2521` / `0.3099`**, cleanly exposing multi-station lymph node summation as the biggest extraction gap.

---

## 5. What the Experiments Actually Showed

On the external human-annotated **TCGA-242 gold benchmark (`n = 242`)**:

- **`E0_regex` and `E9_hybrid_validated_abstain`** achieve **`1.0000` exact-substring evidence precision** (849/849 claims verified verbatim) and the best `explicit_neg_vs_not_reported_acc` (`0.6369`).
- **`E1_tfidf_logreg`** (on the 5 categorical/binary fields) achieves the best probability calibration (`ECE = 0.0843`, `Brier = 0.2527`) and fastest inference (`3.22 ms/report`), but produces `0.0000` evidence precision because bag-of-words models cannot cite source spans.
- **`E9_hybrid_validated_abstain`** does **not** magically boost raw exact match over `E0` (`0.4636` EM for both)—because it refuses to replace verified spans with ungrounded classifier guesses. Instead, it improves calibration (`ECE` 0.3584 → 0.3546, `Brier` 0.3680 → 0.3670) and flags **35.54% of reports** for human review or abstention.
- On the **held-out `THCA` cross-cancer slice (`n = 150`, silver agreement)**, traditional ML models remain reasonably calibrated (`E1b_tfidf_svm`: `0.7411` EM, `0.0667` ECE).

---

## 6. How to Run & Extend It

```bash
# Run all 19 unit tests (~2.2s)
PYTHONPATH=flagit_pathology/src .venv/bin/python -m pytest flagit_pathology/tests -v

# Re-run the full E0-E9 benchmark (~31s on CPU)
OMP_NUM_THREADS=1 PYTHONPATH=flagit_pathology/src .venv/bin/python -u -m flagit_pathology.pipelines.benchmark
```

### Natural Next Steps
1. **Run `LLMExtractor` (`E3`–`E6`)** with local MLX/HF weights (Qwen2.5-1.5B zero-shot vs existing `adapters/` checkpoints) and feed their outputs through the exact same `verify_all_evidence` + `validate_clinical_rules` + `assess_confidence_and_route` stack.
2. **Add multi-station lymph node aggregation** to `RegexExtractor` (and evaluate whether a fine-tuned LLM closes the `0.25–0.31` EM gap on TCGA-242).
3. **Install optional `lightgbm` / `catboost`** if you want to benchmark true gradient-boosted trees against the `HistGradientBoosting` fallback.
4. **Collect clinician-verified `ReviewOutcome` entries** via `ReviewQueueStore` before attempting any DPO (`E7`) preference-pair training.

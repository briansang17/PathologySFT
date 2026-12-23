# flagit_pathology

A modular, Flag-It-adapted text-to-structured-data extraction, evidence verification, validation, and human-in-the-loop review framework built alongside [PathologySFT](https://github.com/briansang17/PathologySFT) **without modifying or overwriting any existing PathologySFT files, checkpoints, datasets, or results**.

## Architecture

```
RAW PATHOLOGY REPORT
        │
        ▼
  preprocessing/normalize.py       (Module A: offset-preserving normalization, duplicate/truncation detection)
        │
        ▼
  section_detection/detector.py    (Module B: 9 clinical sections + priority ordering)
        │
        ▼
  extraction/                      (Module C LLM, E0 Regex, Module G Traditional ML, E8/E9 Hybrid)
        │
        ▼
  categorization/                  (Module D: versioned YAML ontologies + normalization rules)
        │
        ▼
  validation/                      (Module E exact-substring evidence, schema check, Module H clinical rule engine)
        │
        ▼
  uncertainty/                     (Module I: multi-signal confidence, ECE, Brier, risk-coverage, abstention)
        │
        ▼
  review/review_queue.py           (Module J: immutable queue separating predictions from human outcomes)
        │
        ▼
  evaluation/                      (Per-variable EM/F1/MAE, evidence precision, slice generalization, costly errors)
```

## What Was Actually Adapted from Flag-It (Source-Verified)

After inspecting the Flag-It source code directly:
- **Pydantic v2 immutable contracts & content-hash versioning** (`contracts.py`, `categorization/ontology.py`) — adapted from `flag_it/contracts/` and `flag_it/pipeline/versions.py`.
- **Deterministic check engine & severity routing** (`validation/clinical_validator.py`) — adapted from `flag_it/decide/checks/engine.py` (`NoFinding`/`Fail`/`Unclear`/`NotEvaluated`, deterministic UUID5 flag IDs, hard vs review routing).
- **Immutable human-in-the-loop review queue** (`review/review_queue.py`) — adapted from `flag_it/review/queue.py`, separating model predictions from `ReviewOutcome` and exporting only verified corrections.
- **Evaluation philosophy** (`evaluation/generalization_metrics.py`, `uncertainty/calibration.py`) — adapted from `flag_it/evals/categorizer/score.py` (risk-coverage abstention curve, slice breakdowns, costly-error ranking).
- **Source verification note**: Flag-It's `understand/categorize.py` is a **hash-versioned CSV lookup table** (`mcc_to_category.csv`), *not* TF-IDF + LightGBM/CatBoost. Traditional ML classifiers (TF-IDF + Logistic Regression, Linear SVM, optional LightGBM/CatBoost with `HistGradientBoosting` fallback) were implemented new for this framework.

## Usage

From the repository root (`/Users/briansang/Desktop/pathology_text`):

```bash
# Run unit tests
PYTHONPATH=flagit_pathology/src .venv/bin/python -m pytest flagit_pathology/tests -v

# Run reproducible E0-E9 benchmark (CPU-only, reads PathologySFT data read-only)
PYTHONPATH=flagit_pathology/src .venv/bin/python -m flagit_pathology.pipelines.benchmark
```

### Python API

```python
from flagit_pathology.pipelines.run_pipeline import run_report_pipeline

report, record = run_report_pipeline(
    "example-001",
    "Final Diagnosis:\nThe invasive carcinoma measures 2.4 cm in greatest dimension. "
    "Tumor cells are present at the deep margin. No lymphovascular invasion is identified.",
    schema="common",  # or "melanoma", "breast", "lung", "colorectal"
)
print(record.to_flat_dict())
```

### Local LLM Inference (Qwen / Gemma / MLX / HF)

`LLMExtractor` supports local MLX-LM (`backend="mlx"`, optional `adapter_path` pointing to existing `adapters/...`) and Hugging Face (`backend="hf"`). It is intentionally decoupled from the CPU benchmark runner so traditional ML, regex, validation, and testing work without requiring a GPU or downloading weights.

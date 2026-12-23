# PathologySFT: Project Objective

## Mission

Develop a reliable, reproducible, computationally efficient Small Language Model (SLM) pipeline that converts unstructured surgical pathology reports into **structured, evidence-grounded, clinically meaningful JSON** suitable for downstream statistical analysis and clinical research — runnable locally on an **Apple Mac M1 (16 GB unified memory)**.

## Primary Optimization Objective

**Maximize generalization, balanced accuracy, macro-F1, and per-category F1 across internal validation and held-out external testing datasets.**

Task performance and clinical faithfulness take strict precedence over model complexity, training loss, or trendy post-training methods (such as DPO, which is archived due to measured regressions).

## Target Output Contract

Every extracted pathology record must provide:

1. **Structured JSON** validated against `data/schemas/pathology_extraction.schema.json`.
2. **Predefined categorical classifications** across the 13 core pathology fields (`cancer_type`, `primary_site`, `histology`, `histologic_subtype`, `laterality`, `tumor_size`, `histologic_grade`, `lymphovascular_invasion`, `perineural_invasion`, `margins`, `lymph_nodes_positive`, `lymph_nodes_examined`, `pathologic_stage`).
3. **Normalized numerical and textual values** (e.g., tumor size normalized to `cm`, preserving raw span; integer lymph node counts).
4. **Verbatim evidence snippets** from the source report supporting every non-unknown claim, verified deterministically.
5. **Explicit missingness taxonomy** preserving clinical distinctions between:
   - `present`: explicitly documented as present/positive.
   - `absent`: explicitly documented as absent/negative/uninvolved (e.g., `0` positive nodes, negative margins).
   - `unknown`: not reported / not mentioned in the report. **Never treated as `absent`.**
   - `indeterminate`: ambiguous, equivocal, or conflicting statements in the report.
   - `not_applicable`: explicitly not applicable to the specimen.

## Non-Negotiable Scientific Rules

1. Never use held-out test data (`TCGA-242 final` or `internal test`) for model selection, prompt tuning, or threshold calibration.
2. Enforce strict patient-level separation across all splits (zero patient overlap between train, validation, internal test, `THCA` cancer holdout, and `TCGA-242`).
3. Never interpret missing documentation as a negative clinical finding.
4. Distinguish automatic silver labels (rule-derived) from expert human gold annotations (`TCGA-242`).
5. Retain only methods that demonstrate measurable improvement in controlled comparisons on validation data.
6. Maintain full local reproducibility on Apple M1 (16 GB unified memory) with MLX/MLX-LM and CPU fallbacks for data/evaluation/testing.

# PathologySFT Methodology

## 1. End-to-End Pipeline

Every task in the active **v3** pipeline shares one deterministic, train/eval-aligned flow:

```
Raw Report -> NFKC Normalization -> CueTrim Verbatim Context (<=2,200 chars)
           -> Prompt Template (v3) -> 4-bit SLM + LoRA Adapter (MLX-LM)
           -> Compact Line Parser -> Deterministic Substring & Value Verifier
           -> Optional Verifier-Weighted Self-Consistency Voting (k=5 + Rules v2)
           -> Schema-Valid JSON Output & Canonical Evaluation
```

## 2. Preprocessing & Context Construction (`CueTrim`)

- **Lossless Normalization:** NFKC Unicode normalization and collapsed whitespace (`src/data/extract.py::normalize_report_text`). Case, punctuation, clinical abbreviations, negations, and numbers are preserved.
- **Lossless Sectioning (`src/data/extract_v2.py`):** Identifies report sections with clinical authority hierarchy (`addendum`/`amended` > `synoptic`/`final_diagnosis`/`pathologic_staging` > `microscopic` > `gross_description` > `clinical_history`/`frozen_section`).
- **CueTrim (`src/retrieval/cue_trim.py`):** Scores whole sentences by field cues, negation terms, numerical measurements, and section authority. Keeps highest-value sentences **verbatim** (never paraphrased) and folds boilerplate as `[...]`. Retains 83% of rule-evidence sentences while cutting 65% of boilerplate, with zero train/eval format mismatch.

## 3. Target Representation & Grounding

- **Compact Extraction Target (`src/data/compact_targets.py`):**
  ```text
  histologic_grade: present=3 | "GRADE III/III"
  tumor_size: present=3 cm | "mass measuring 3.0 x 2.5 x 2.5 cm"
  perineural_invasion: unknown
  END
  ```
  ~144 tokens (vs. ~460 tokens for v2 nested JSON), eliminating 1B-model repetition loops and lifting parse validity from `0–2%` (v2) to **`100%`** across all three v3 seeds. Parsed deterministically into `PathologyExtraction` JSON (`data/schemas/pathology_extraction.schema.json`).
- **Quote Masking:** Any silver field whose evidence span falls outside the CueTrim context is masked to `unknown` during training (`100%` quote grounding across `6,165 / 6,165` training quotes).
- **Balanced Documentation States:** QA and uncertainty training pools are explicitly balanced (`40%` explicit, `25%` absent, `30%` not_mentioned, `5%` conflicting) and noisy `not_mentioned` rows (where field cues visibly appear in context) are dropped to prevent mode collapse into always-abstaining.

## 4. Supervised Fine-Tuning (LoRA SFT on MLX)

- **Why SFT only (no DPO):** Controlled Mac M1 ablations showed DPO collapsed downstream performance on both Gemma-3-1B and Qwen2.5-1.5B despite >98% training preference accuracy. See `experiments/archived/dpo/WHY_NOT_USED.md`.
- **Active v3 Hyperparameters (`configs/training/sft_v3_gemma3_1b.yaml`):**
  - Base: `mlx-community/gemma-3-1b-it-qat-4bit`
  - LoRA: `rank=8`, `scale=20.0`, `dropout=0.05`, `num_layers=8`
  - Optimizer: `AdamW`, `batch_size=1`, `grad_accumulation_steps=4` (effective batch 4)
  - Schedule: `cosine_decay` (`2e-5 -> 2e-6`, 25-update warmup), `max_seq_length=1024`, `mask_prompt=true`, `grad_checkpoint=true`
  - Budget: 1 full epoch (~3,947 iterations = ~987 optimizer updates), validated across 3 random seeds (`42`, `137`, `2026`).

## 5. Verification & Inference-Time Voting

- **Deterministic Verifier (`src/verification/verifier.py`):** Verifies that every non-unknown claim has a case/whitespace-insensitive verbatim substring quote in the report and that the extracted value is consistent with the quote (`0.9%` false acceptance, `3.5%` false rejection on synthetic tests).
- **Verifier-Weighted Self-Consistency (`src/training/self_consistency.py`):** Samples `k=5` candidates (`T=0.7, top_p=0.95`) + greedy (+ optional `rules_v2` voter). Verified quotes receive weight `1.0`; rejected/invented quotes receive `0.0`. Applied to **extraction only** (greedy decoding is retained for summarization because MBR medoid voting hurts summary fact F1).

## 6. Evaluation Protocol

- **Strict Split Separation:** All model selection, prompt tuning, and threshold selection use `TCGA-242 dev` (`n=120`, `119` patients) or internal validation. `TCGA-242 final` (`n=119`, `116` patients) is locked for final reporting.
- **Canonical & Unit-Normalized Matching:** Evaluates `2.4 cm == 24 mm`, `invasive ductal carcinoma == invasive carcinoma no special type`, and `moderately differentiated == grade 2` without relaxing diagnostic specificity.
- **Statistical Reliability:** All headline metrics report 95% confidence intervals via patient-cluster bootstrap (1,000 resamples).

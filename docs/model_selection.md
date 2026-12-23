# Model Selection & Final Recommendation

All selection decisions are grounded strictly in `TCGA-242 dev` (`n=120`) and internal validation, then verified on locked `TCGA-242 final` (`n=119`).

## 1. Does Fine-Tuning Actually Improve Performance?

**Yes — when trained with the v3 recipe (matched 1-epoch budget, CueTrim, compact targets, balanced states).**
- **Gemma-3-1B Base vs. v3 SFT (`TCGA-242 final`):**
  - Verified Extraction F1: `0.000 → 0.388–0.422` (greedy) → `0.480` (`vote5 + rules`)
  - Parse Validity: `0.496 → 1.000`
  - QA Balanced Accuracy: `0.275 → 0.539–0.612`
  - Uncertainty Macro-F1: `0.186 → 0.576–0.604`
  - Summary Fact F1: `0.423 → 0.511–0.586`
- **3-SLM Internal-Test Summaries (`n=250`):** LoRA SFT improved all three base SLMs (`Llama-3.2-1B`: `0.492 → 0.705`, `Qwen2.5-1.5B`: `0.503 → 0.686`, `Gemma-3-1B`: `0.485 → 0.630`).
- **Crucial Cross-Dataset Caveat (TCGA-242 vs. HANCOCK):**
  - On **in-distribution `TCGA-242`**, deterministic `rules_v2_tool` (`0.643` verified F1 on `final`, `0.648` on `dev`, `<10 ms/report`) still outperforms every 1B SLM because regex patterns match TCGA templates and ~43% of greedy SLM claims fail strict verbatim-substring verification.
  - On the **external `HANCOCK` surgical-note test set** (`n = 742`, German hospital cohort; `79` notes stating grade, `525` omitting grade), original TCGA regex (`rules` v1) **collapsed to `0.013` (`1/79`)** on unseen hospital syntax (`cT3 cN2c G3`, `G2 squamous cell carcinoma`). Even zero-shot `gemma_base` achieved `0.759` (`0.960` abstention), `rules_v2` reached `0.823` (`0.918` abstention), and line-choice fine-tuned **`gemma_choice`** reached **`1.000` (`79/79`)** with **`0.952`** abstention.
  - **Takeaway:** Rules are a strong *in-domain* anchor, but **do not generalize reliably across unseen hospital formats** — which is why an evidence-verified SLM (or SLM + rules hybrid) is essential for real cross-institution pathology extraction.

## 2. Recommended Production / Research Configuration

| Component | Recommended Choice | Evidence |
| --- | --- | --- |
| **Primary SLM** | `mlx-community/gemma-3-1b-it-qat-4bit` + `adapters/v3/multitask_seed42` (or `seed2026`) | `1.000` parse validity, `0.480` verified Extraction F1 (`vote5`), `0.601–0.604` Uncertainty Macro-F1, `0.586` Summary Fact F1 |
| **Training Method** | **LoRA SFT only** (`rank=8, layers=8, scale=20, bs=1, ga=4, 1024 ctx, cosine 2e-5 -> 2e-6, 1 epoch`) | Stable across 3 seeds (`SD = 0.03`). **DPO is rejected** (catastrophic regression on both Gemma & Qwen). |
| **Preprocessing** | **`CueTrim`** (`max_chars=2200, field_coverage_k=1`) shared identically by train & eval | Retains 83% of evidence sentences, cuts 65% boilerplate, zero train/eval mismatch |
| **Extraction Strategy** | **Hybrid:** `rules_v2_tool` for structured numeric/staging fields + `v3 SLM` with verifier-weighted voting (`check_then_vote` / `escalate_field`) for semantic extraction, QA, and uncertainty; **greedy decoding** for summaries | Combines `rules_v2`'s `0.616` extraction F1 with v3 SLM's QA (`0.612`) and uncertainty (`0.604`) strengths while preventing 6:1 SLM outvoting on lymph-node counts |
| **High-Priority Next Experiment** | Train `Qwen2.5-1.5B-Instruct-4bit` and `Llama-3.2-1B-Instruct-4bit` with the exact **v3 CueTrim + compact recipe** | `Qwen2.5-1.5B` achieved `0.600` canonical accuracy with zero-shot TTS (`tts/`), and `Llama-3.2-1B` led 3-SLM SFT summaries (`0.705`) |

## 3. Categories That Remain Most Difficult

1. **`lymph_nodes_positive` & `lymph_nodes_examined`:** Multi-station nodal summation across specimen parts causes numeric mismatches and false abstentions.
2. **`tumor_size`:** Confusion between tumor dimension, specimen dimension, and margin distance, plus OCR-split decimals.
3. **`pathologic_stage` & `perineural_invasion`:** Severe class imbalance in training data (<5%–7% positive prevalence).
4. **`histologic_grade`:** Descriptive differentiation phrases and Nottingham score tables missed by conservative rule silver labels.

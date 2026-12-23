# Why Archived Training Configurations Are Not Used

This archive documents v1/v2 training configurations that were experimentally evaluated and shown to regress downstream performance relative to the v3 pipeline. Historical adapters remain preserved in `adapters/v2/` and results in `results/v2/` for reproducibility, but none are part of the primary workflow.

---

## 1. v2 Short-Budget Training (`240` iterations = `60` optimizer updates)
- **Configs:** `configs/v2/sft_stage3_*.yaml`, `configs/v2/sft_stage4_*.yaml`, `configs/v2/sft_stage5_*.yaml`
- **Base Model:** `mlx-community/gemma-3-1b-it-qat-4bit`
- **Intent:** Run fast multi-stage ablations on Apple M1.
- **Measured Result:** 240 iterations at `batch_size=1` covered only ~7% of one epoch (60 optimizer steps). Extraction parse validity collapsed to `0.000–0.017` on `TCGA-242 final`, and summary fact F1 varied wildly across seeds (`0.680 / 0.284 / 0.282`, SD `0.19`).
- **Evidence:** Dose-response within v2 Stage 4 confirmed budget was the primary cause: `72` extraction examples → `2.5%` valid JSON; `240` examples → `66%` valid JSON; v3 `3,947` examples → `100%` valid JSON across all 3 seeds (summary SD dropped `0.19 → 0.03`).

## 2. v2 Verbose Nested JSON Extraction Targets (~460 tokens, duplicated evidence)
- **Intent:** Supervise richer nested JSON with `original_value` plus a top-level `evidence` map.
- **Measured Result:** 1B models fell into endless key-repetition loops (`"histologic_subtype": {...}` repeated until `max_tokens`), driving final-split parse rate to `0–2%`.
- **Replacement:** v3 compact line format (`field: status=value | "quote"` + `END`, ~144 tokens) converted deterministically to schema-valid JSON, achieving `1.000` parse validity across all 3 seeds.

## 3. CEOA & Weighted Summary-Quality Filters (`stage3_filter_current_ceoa`, `stage3_filter_weighted`)
- **Intent:** Filter out training summaries flagged for unsupported numbers or contradictions.
- **Measured Result (Stage 3, `TCGA-242 dev`, paired bootstrap):** Summary fact coverage dropped monotonically: `0.52` (no filter) → `0.36` (CEOA filter) → `0.14` (weighted filter; 95% CI of drop `-0.42` to `-0.35`).
- **Mechanism:** Omissions (74% of targets) dominated unsupported numbers (7%) and contradictions (0.2%). Filtering removed informative summaries with more stated facts, biasing the model toward emitting long, looping `Not documented:` lists (8.6 vs 3.6 fields). Furthermore, 16 `TCGA-242` patients overlap with CEOA's own `train_pairs`/`val_pairs`.

## 4. v2 Stage 5 Task-Routed Adapters
- **Intent:** Route each task to its Stage 4 winning adapter.
- **Measured Result:** Byte-identical MD5 to the untouched base model across all 4 tasks (`119/119` identical) due to a config-key mismatch (`config["adapters"]` vs `config["routes"]`). Fixed in code, but routing remains unvalidated at full training budget and is not in the primary v3 pipeline.

## 5. Minimum-Bayes-Risk (Medoid) Voting for Summaries
- **Intent:** Select the consensus summary from `k=5` samples to reduce one-off hallucinations.
- **Measured Result (`TCGA-242 final`):** Summary fact F1 dropped `0.566 → 0.490` and false `"Not documented"` rose `0.248 → 0.340` because token-overlap medoid selection rewarded long shared `Not documented:` boilerplate lines. Greedy decoding is retained for summarization.

# PathologySFT Experiment History

Chronological record of all major experimental iterations, measured outcomes, and architectural decisions.

## Generation 1: v1 Baseline, Rule Repair & 3-SLM SFT vs. DPO (Dec 6–16, 2026)

1. **Corpus & Rules v1 (`configs/data.yaml` → `configs/data_repaired.yaml`):**
   - Built patient-safe splits (9,504 reports, 0 leakage with TCGA-242).
   - Dec 12 rule repair lifted TCGA-242 macro status accuracy `0.589 → 0.632` and macro value accuracy `0.503 → 0.545`.
2. **v1 LoRA SFT (`e1_gemma3`, `e1_gemma3_ceoa`, `e1_llama32`, `e1_gemma3_choice`):**
   - `e1_gemma3_ceoa` improved internal-test summary silver fact coverage (`0.450 → 0.573`, `n=1,346`), but on TCGA-242 extraction suffered severe over-abstention (`QA false abstain = 0.934`, `Uncertainty over-abstain = 1.000`, `Verified Ext F1 = 0.222`).
   - `e1_gemma3_choice` reached `0.929` internal line match (`n=2,224`) and `1.000` on HANCOCK grade-bearing notes (`n=79`).
3. **3-SLM Mac M1 SFT + DPO Ablation (`results/mac_ablation_suite/`, `n=250` internal test):**
   - LoRA SFT improved all three SLMs over base: `Llama-3.2-1B` (`0.492 → 0.705`), `Qwen2.5-1.5B` (`0.503 → 0.686`), `Gemma-3-1B` (`0.485 → 0.630`) silver fact coverage.
   - **DPO Failed Catastrophically:** Despite `98.3%–98.5%` training preference accuracy, DPO collapsed `Gemma-3-1B` (`0.630 → 0.477`) and `Qwen2.5-1.5B` (`0.686 → 0.101`) while *increasing* `unsupported_number_rate`. **DPO archived** (`experiments/archived/dpo/WHY_NOT_USED.md`).

## Generation 2: v2 Retrieval, Verifier & Multi-Stage Ablations (Dec 16–19, 2026)

- **What Worked:** `extract_v2.py` (section-aware rules + exact spans) lifted standalone extraction to `0.616` verified F1 (`0.622` dev). Deterministic verifier achieved `0.9%` false acceptance / `3.5%` false rejection.
- **What Regressed (Archived in `experiments/archived/unsuccessful_training/`):**
  - Cutting budget to `240` iterations (60 updates) caused `0–2%` extraction parse rate and wild seed variance (`0.28–0.68` summary F1).
  - Verbose nested JSON (~460 tokens) caused key-repetition loops.
  - BM25 chunking introduced a 63%-vs-0% train/eval format mismatch.
  - CEOA and weighted summary filters dropped dev summary coverage `0.52 → 0.36 → 0.14`.
  - Stage 5 router config-key bug (`adapters` vs `routes`) silently evaluated the base model.

## Generation 3: v3 CueTrim + Compact Targets + Verifier Voting (Dec 19–22, 2026)

- Restored matched 1-epoch budget (`3,947` iterations, cosine LR), introduced `CueTrim` shared identically by train & eval, compact line targets (`~144` tokens + `END`), quote masking (`100%` grounded), balanced documentation states, canonical evaluator, and verifier-weighted voting (`vote5`).
- **Measured Gains (`TCGA-242 final`, `n=119`):**
  - Parse validity: `0.00–0.02` (v2) / `0.899` (v1) → **`1.000`** across all 3 seeds (`42`, `137`, `2026`).
  - Verified Extraction F1: `0.000` (base) / `0.222` (v1) → **`0.388–0.422`** (greedy) → **`0.480`** (`vote5 + rules`).
  - QA Balanced Accuracy: `0.275` (base) / `0.508` (v1) → **`0.539–0.612`**.
  - Uncertainty Macro-F1: `0.186` (base) / `0.224` (v1) → **`0.576–0.604`**.
  - Seed variance collapsed (`summary F1` SD `0.19 → 0.03`).
- **Order & Latency Tests (`results/v3/order_test/`, `results/v3/latency/`):**
  - Verifier-weighted voting beat greedy and plain voting on both seeds (`+0.034` to `+0.049` verified F1, 95% CI excluding 0).
  - Apple M1 latency: `7.47 s/report` (greedy + verifier) vs `25.69 s/report` (`vote5`).
- **DCLM Data Ablation (`results/v3/ablation/`):** 1,000-iter proxy runs (`lq70`, `random70`, `heuristic70`, `lq50`) vs full `v3_seed42` (`0.403` dev Ext F1, `0.644` Unc Macro-F1) confirmed full-budget training remained strongest overall.

## Companion Subproject Findings (Dec 20–22, 2026)

- **`tts/` (Active):** Evidence-weighted test-time scaling (`S4`/`S8`) on pretrained `Qwen2.5-1.5B` reached **`0.595–0.600`** canonical accuracy on `TCGA-242 dev_pilot` (`n=20`), beating single-pass SFT Qwen (`0.485`, `p=0.002`).
- **`flagit_pathology/` (Baseline Reference):** `TF-IDF + LogReg` reached `0.588` EM / `0.416` Macro-F1 on 5 categorical variables with best calibration (`ECE 0.127`), behind regex (`0.664` EM / `0.530` Macro-F1).
- **`harness2_pathology/` (Archived):** Local `Qwen2.5-3B` failed to emit valid harness-edit patches (`0/2`, `improved: false`).

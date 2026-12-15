# Update Summary & Improvement Suggestions

**Date:** 2026-12-15  
**Workspace:** `/Users/briansang/Desktop/pathology_text`

## 1. What Was Done

The repository documentation and derived metric snapshots were lagging behind the December 12–14 rule repairs (`src/data/extract.py`, `configs/data_repaired.yaml`), CEOA-filtered SFT training (`e1_gemma3_ceoa`), and evaluation runs (`ceoa_audit_gemma_sft_ceoa.json`, `internal_test_summaries.json`). The following updates were made:

1. **Recomputed conditional TCGA-242 extractor metrics (`results/metrics/tcga242_conditional.json`)**
   - `tcga242_conditional.json` previously held the pre-repair December 6 numbers (identical to `tcga242_conditional_before.json`).
   - Re-ran the conditional scoring logic from `src/evaluation/benchmark.py` against the current `src/data/extract.py` rules on the 239 scored TCGA-242 reports.
   - Key conditional improvements (when gold is known):
     - `laterality`: status `0.327 → 0.857`, value `0.327 → 0.837` (abstain when unknown `0.726 → 0.605`)
     - `lymphovascular_invasion`: status/value `0.197 → 0.693` (abstain when unknown `0.982 → 0.830`)
     - `lymph_nodes_positive`: status `0.159 → 0.374`, value `0.159 → 0.349`
     - `lymph_nodes_examined`: status `0.190 → 0.421`, value `0.123 → 0.323`
     - `tumor_size`: status `0.337 → 0.408`, value `0.061 → 0.235` (abstain when unknown `0.723 → 0.418`)
     - `perineural_invasion`: status/value `0.462 → 0.538`

2. **Updated `README.md`**
   - Replaced the outdated "What has been run" paragraph (which still stated no LoRA SFT had been executed) with an accurate summary of the executed pipelines, repaired extractor results, Gemma/Llama/choice/CEOA SFT runs, external evaluations (TCGA-242, HANCOCK), internal-test summary evaluation, and remaining unexecuted items (Qwen2.5-1.5B `e1_multitask`, DPO `e3_dpo` / `e3_dpo_gemma3_ceoa`, clinician audit).

3. **Updated `reports/technical_report.md`**
   - Updated the Abstract, Results, and Conclusion to reflect:
     - The December 12 deterministic rule repair (`0.632` macro status accuracy, `0.545` macro value accuracy vs. `0.589` / `0.503` before repair) and the recomputed conditional table.
     - The TCGA-242 CEOA audit for `gemma_sft_ceoa` (`results/metrics/ceoa_audit_gemma_sft_ceoa.json`: `0.316` substring gold fact coverage, `0.0583` sentence contradiction rate).
     - The December 14 internal-test summary comparison (`results/metrics/internal_test_summaries.json`, `n = 1,346`): `gemma_sft_ceoa` reaches `0.573` silver fact coverage and `0.681` ROUGE-L (vs. `0.450` / `0.095` for `gemma_base` and `0.451` / `0.640` for `gemma_sft`), with `0.107` `unsupported_number_rate`.
     - Line-choice SFT (`internal_test_choice.json`: `0.929` line match) and HANCOCK external results (`hancock_external.json`: `1.000` on the 79 notes stating grade).

4. **Updated `docs/results.html`**
   - Updated the main takeaway banner, added the December 12–14 `gemma_sft_ceoa` summary table, updated the `setupGold()` and `setupFix()` JavaScript datasets to use the December 12 repaired conditional numbers, and updated the footer date to 15 Dec 2026.

## 2. Current Project Status

- **Completed:** Corpus ingestion & patient-safe splits, initial and repaired dataset builds (`data.yaml`, `data_repaired.yaml`), CEOA summary filtering (`ceoa_sft_filter`), Gemma/Llama/choice/CEOA SFT runs (`e1_gemma3`, `e1_llama32`, `e1_gemma3_choice`, `e1_gemma3_choice_curated`, `e1_gemma3_ceoa`), TCGA-242 extractor & model evaluations, HANCOCK external evaluation, and internal-test summary/choice evaluations.
- **Not yet run:** `e3_dpo_gemma3_ceoa` (preference pairs are already built in `data/preferences_ceoa_summary/`), `e1_multitask` / `e3_dpo` (Qwen2.5-1.5B), `bert_score` (not installed), and clinician review of `data/processed/audit/sample.jsonl`.

## 3. Suggestions to Improve the Project

1. **Run `e3_dpo_gemma3_ceoa` to curb `unsupported_number_rate` (High Priority)**
   - `gemma_sft_ceoa` raised internal-test silver fact coverage from `0.451` to `0.573`, but `unsupported_number_rate` more than doubled (`0.048 → 0.107`, and `0.084` on TCGA-242). `configs/dpo_gemma3_ceoa.yaml` and `data/preferences_ceoa_summary/` are already prepared—running `train_dpo.py` (`cache-reference` then `train`) directly tests whether DPO suppresses unsupported numbers and false "not documented" claims without losing fact coverage.
2. **Add `tcga242_conditional.json` generation to `src/evaluation/benchmark.py`**
   - Currently `benchmark.py` writes `tcga242_extractor.json` and `tcga242_extractor_by_field.csv`, while `tcga242_conditional.json` had to be computed separately and went stale after December 6. Integrating conditional metrics directly into `score_extractor_on_benchmark()` prevents future drift.
3. **Fix hardcoded absolute paths in saved artifacts & configs**
   - Several recent JSONs (`results/e1_gemma3_ceoa/status.json`, `results/metrics/internal_test_summaries.json`, `results/metrics/hancock_external.json`) record `/Users/briansang/pathology_text/...` instead of relative paths or the current `/Users/briansang/Desktop/pathology_text/...` root. Storing repo-relative paths in `status.json` and metric outputs will keep artifacts portable.
4. **Initialize Git history & add a `Makefile` / task runner**
   - `git status` shows `No commits yet` (all files untracked). Making an initial commit (with `data/raw/`, `adapters/`, and large predictions gitignored) plus a `Makefile` for common workflows (test, repaired data build, CEOA audit, internal-test eval) will make future iterations reproducible.
5. **Improve the remaining weak deterministic rules (`histologic_grade`, `tumor_size`, `lymph_nodes_positive`)**
   - Even after the December 12 repair, `histologic_grade` (`0.223` status when known), `tumor_size` (`0.235` value when known, `0.418` abstain when unknown), and `lymph_nodes_positive` (`0.349` value when known) remain low. Supporting Nottingham/Bloom-Richardson score mapping (behind an explicit config flag) and better distinguishing margin-distance measurements from tumor-size measurements would raise both rule accuracy and downstream silver training targets.
6. **Complete the 50-row clinician audit (`data/processed/audit/sample.jsonl`) and evaluate `THCA` holdout**
   - All current summary metrics are automatic silver labels. Filling in the 50-row human audit sample and running `internal_test_summaries` / `ceoa_audit` on the `THCA` cancer holdout will establish clinical validity and cross-cancer generalization.

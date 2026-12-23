# Pathology-TTS Experiment Log (`tts/EXPERIMENTS.md`)

This log records every run group in `tts/results/`: research question, exact config, status (`COMPLETE` vs `INCOMPLETE` / `PILOT`), and measured findings. Never fabricate or extrapolate numbers without explicit labeling.

Refresh the auto-generated summary table after any run with:

```bash
PYTHONPATH=tts/src:src .venv/bin/python tts/experiments/summarize_results.py --results-dir tts/results --write
```

---

## Pre-Registered Protocol Notes

- **Primary Prompt Fairness Rule:** `v1` (`tts/prompts/pathology/v1.txt`, equal schema-explicit prompt) is **PRIMARY** for both Model A (`mlx-community/Qwen2.5-1.5B-Instruct-4bit`, no adapter) and Model B (`mlx-community/Qwen2.5-1.5B-Instruct-4bit` + `results/mac_ablation_suite/_adapters/qwen25_15b/sft`). `v1_sft_native` on Model B is reported alongside as best-case / SFT-native B sensitivity.
- **Locked Test Split:** `TCGA-242 final` (`119` reports / `116` patients) remains **untouched** during Phases 1–4. All Phase 2 smoke (`dev_smoke`, `n=3`) and pilot (`dev_pilot`, `n=20`) runs execute strictly on `dev_prompt` (`tts/configs/splits/tcga242_dev_subsplits_v1.json`).
- **Evidence Metrics:** `TCGA-242` has no gold character-offset spans (`evidence_spans_present: false`); span precision/recall against gold spans are not reported. Evidence traceability is measured by `exact_substring_rate`, `evidence_support_rate` (deterministic quote+polarity+number/unit+anatomy support), `unsupported_extraction_rate`, and manual audit samples.
- **Prior Parent-Repo Exposure Caveat:** `TCGA-242` was previously scored with Gemma-3-1B and deterministic regex extractors (Dec 6–20, 2026); zero Qwen runs (`Model A` or `Model B`) ever touched `TCGA-242` prior to this framework.

---

## Auto-Generated Results Summary

<!-- RESULTS_TABLE_START -->

| Experiment ID | Model | Split (n) | Prompt | Strategy | Canon Acc | Macro F1 | Micro F1 | NOT_REP Acc | ABSENT Acc | Exact Quote | Unsup Rate | Schema Valid | Calls/Rep | Out tok/s | Peak GB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `a0_greedy_pilot_v1` | Model_A_Pretrained | `dev_pilot` (20) | `v1` | `greedy` | 0.475 | 0.517 | 0.515 | 0.354 | 0.486 | 0.711 | 0.447 | 0.550 | 1.00 | 19.3 | 1.56 |
| `a_s2_schema_retry_pilot_v1` | Model_A_Pretrained | `dev_pilot` (20) | `v1` | `schema_retry` | 0.570 | 0.424 | 0.457 | 0.911 | 0.081 | 0.955 | 0.045 | 0.950 | 2.00 | 15.9 | 1.58 |
| `a_s3_sc3_pilot_v1` | Model_A_Pretrained | `dev_pilot` (20) | `v1` | `self_consistency` | 0.495 | 0.484 | 0.511 | 0.392 | 0.486 | 0.726 | 0.505 | 1.000 | 3.00 | 28.9 | 1.58 |
| `a_s4_ewsc3_pilot_v1` | Model_A_Pretrained | `dev_pilot` (20) | `v1` | `evidence_weighted_sc` | 0.595 | 0.433 | 0.478 | 0.949 | 0.108 | 0.911 | 0.053 | 1.000 | 3.00 | 28.9 | 1.58 |
| `a_s5_bon3_pilot_v1` | Model_A_Pretrained | `dev_pilot` (20) | `v1` | `best_of_n` | 0.540 | 0.377 | 0.413 | 0.899 | 0.081 | 0.852 | 0.089 | 0.650 | 3.00 | 28.9 | 1.58 |
| `a_s6_refine1_pilot_v1` | Model_A_Pretrained | `dev_pilot` (20) | `v1` | `iterative_refinement` | 0.570 | 0.424 | 0.457 | 0.911 | 0.081 | 0.955 | 0.045 | 0.950 | 4.00 | 26.8 | 1.58 |
| `a_s7_chunked_pilot_v1` | Model_A_Pretrained | `dev_pilot` (20) | `v1` | `chunked_hierarchical` | 0.395 | 0.011 | 0.016 | 0.987 | 0.000 | 1.000 | 0.000 | 1.000 | 2.50 | 41.0 | 1.58 |
| `a_s8_adaptive_pilot_v1` | Model_A_Pretrained | `dev_pilot` (20) | `v1` | `adaptive_budget` | 0.600 | 0.443 | 0.497 | 0.924 | 0.135 | 0.932 | 0.034 | 1.000 | 4.00 | 25.3 | 1.58 |
| `b0_greedy_pilot_v1` | Model_B_PathologySFT | `dev_pilot` (20) | `v1` | `greedy` | 0.380 | 0.128 | 0.189 | 0.747 | 0.027 | 0.126 | 0.806 | 0.450 | 1.00 | 13.2 | 1.80 |
| `b_s2_schema_retry_pilot_v1` | Model_B_PathologySFT | `dev_pilot` (20) | `v1` | `schema_retry` | 0.410 | 0.028 | 0.048 | 1.000 | 0.000 | 0.727 | 0.000 | 0.900 | 1.95 | 20.3 | 1.78 |
| `b_s3_sc3_pilot_v1` | Model_B_PathologySFT | `dev_pilot` (20) | `v1` | `self_consistency` | 0.395 | 0.041 | 0.073 | 0.937 | 0.000 | 0.488 | 0.488 | 1.000 | 3.00 | 27.9 | 1.80 |
| `b_s4_ewsc3_pilot_v1` | Model_B_PathologySFT | `dev_pilot` (20) | `v1` | `evidence_weighted_sc` | 0.415 | 0.034 | 0.063 | 1.000 | 0.000 | 0.955 | 0.000 | 1.000 | 3.00 | 27.9 | 1.80 |
| `b_s5_bon3_pilot_v1` | Model_B_PathologySFT | `dev_pilot` (20) | `v1` | `best_of_n` | 0.405 | 0.019 | 0.032 | 1.000 | 0.000 | 1.000 | 0.000 | 0.900 | 3.00 | 27.9 | 1.80 |
| `b_s6_refine1_pilot_v1` | Model_B_PathologySFT | `dev_pilot` (20) | `v1` | `iterative_refinement` | 0.410 | 0.028 | 0.048 | 1.000 | 0.000 | 0.727 | 0.000 | 0.900 | 3.75 | 21.5 | 1.83 |
| `b_s7_chunked_pilot_v1` | Model_B_PathologySFT | `dev_pilot` (20) | `v1` | `chunked_hierarchical` | 0.395 | 0.000 | 0.000 | 1.000 | 0.000 | 0.600 | 0.400 | 1.000 | 2.50 | 35.9 | 1.83 |
| `b_s8_adaptive_pilot_v1` | Model_B_PathologySFT | `dev_pilot` (20) | `v1` | `adaptive_budget` | 0.420 | 0.041 | 0.078 | 1.000 | 0.000 | 0.958 | 0.000 | 1.000 | 3.85 | 21.5 | 1.83 |
| `a0_greedy_pilot_sft_native` | Model_A_Pretrained | `dev_pilot` (20) | `v1_sft_native` | `greedy` | 0.380 | 0.037 | 0.046 | 0.924 | 0.000 | 0.000 | 1.000 | 0.000 | 1.00 | 19.3 | 1.49 |
| `b0_greedy_pilot_sft_native` | Model_B_PathologySFT | `dev_pilot` (20) | `v1_sft_native` | `greedy` | 0.485 | 0.343 | 0.388 | 0.671 | 0.460 | 0.576 | 0.438 | 0.450 | 1.00 | 22.7 | 1.79 |
| `b_s2_schema_retry_pilot_sft_native` | Model_B_PathologySFT | `dev_pilot` (20) | `v1_sft_native` | `schema_retry` | 0.490 | 0.261 | 0.289 | 0.949 | 0.162 | 0.812 | 0.000 | 0.600 | 2.00 | 26.4 | 1.84 |
| `b_s3_sc3_pilot_sft_native` | Model_B_PathologySFT | `dev_pilot` (20) | `v1_sft_native` | `self_consistency` | 0.440 | 0.144 | 0.199 | 0.924 | 0.135 | 0.898 | 0.237 | 1.000 | 3.00 | 36.6 | 1.84 |
| `b_s4_ewsc3_pilot_sft_native` | Model_B_PathologySFT | `dev_pilot` (20) | `v1_sft_native` | `evidence_weighted_sc` | 0.465 | 0.187 | 0.211 | 0.987 | 0.108 | 0.940 | 0.000 | 1.000 | 3.00 | 36.6 | 1.84 |
| `b_s5_bon3_pilot_sft_native` | Model_B_PathologySFT | `dev_pilot` (20) | `v1_sft_native` | `best_of_n` | 0.405 | 0.037 | 0.046 | 0.987 | 0.054 | 0.933 | 0.067 | 0.750 | 3.00 | 36.6 | 1.84 |
| `b_s6_refine1_pilot_sft_native` | Model_B_PathologySFT | `dev_pilot` (20) | `v1_sft_native` | `iterative_refinement` | 0.490 | 0.261 | 0.289 | 0.949 | 0.162 | 0.812 | 0.000 | 0.600 | 3.90 | 27.5 | 1.84 |
| `b_s7_chunked_pilot_sft_native` | Model_B_PathologySFT | `dev_pilot` (20) | `v1_sft_native` | `chunked_hierarchical` | 0.420 | 0.101 | 0.100 | 0.975 | 0.027 | 0.794 | 0.000 | 1.000 | 2.50 | 46.8 | 1.84 |
| `b_s8_adaptive_pilot_sft_native` | Model_B_PathologySFT | `dev_pilot` (20) | `v1_sft_native` | `adaptive_budget` | 0.485 | 0.236 | 0.263 | 0.975 | 0.108 | 0.905 | 0.032 | 1.000 | 4.00 | 30.3 | 1.84 |
| `a0_greedy_smoke_v1` | Model_A_Pretrained | `dev_smoke` (3) | `v1` | `greedy` | 0.333 | 0.412 | 0.389 | 0.300 | 0.500 | 0.545 | 0.455 | 0.333 | 1.00 | 22.2 | 1.78 |
| `b0_greedy_smoke_v1` | Model_B_PathologySFT | `dev_smoke` (3) | `v1` | `greedy` | 0.300 | 0.083 | 0.138 | 0.700 | 0.000 | 0.067 | 0.800 | 0.000 | 1.00 | 15.0 | 1.78 |

<!-- RESULTS_TABLE_END -->

---

## Run Group Narratives

### 1. Phase 2 Smoke Test & Greedy Determinism Check (`tts/results/smoke-dev-3r/`, Status: `COMPLETE`)
- **Research question:** End-to-end pipeline verification on `dev_smoke` (`n=3` reports: `tcga1_8.txt`, `tcga2_14.txt`, `tcga5_23.txt`), runtime adapter-isolation assertions, and uncached 2-report greedy determinism check (`Amendment 9`).
- **Configs:** `tts/configs/smoke-dev-3r/a0_smoke.yaml`, `tts/configs/smoke-dev-3r/b0_smoke.yaml` (`max_new_tokens=768`, `temperature=0.0`, `seed=42`, `prompt_version=v1`).
- **Findings:**
  - **Adapter isolation verified at runtime:** `Model A` (`lora_module_count=0`, `weights_sha256="NONE"`); `Model B` (`lora_module_count=56`, `weights_sha256="3b6e72387773abd459ce3c75cd3af0fece5d33e872eb6f4b213a9c4c8e0105fe"`).
  - **Greedy determinism (`ab_comparison_smoke_v1.json`):** 100% token-identical and string-identical across two uncached MLX passes on both `Model A` (`21.5–22.5` out tok/s) and `Model B` (`15.1–18.7` out tok/s).
  - **Harness fairness adjustment discovered before pilot:** At `max_new_tokens=768`, `Model A` truncated on `1/3` reports (`tcga1_8.txt`) due to pretty-printed multi-line JSON + long verbatim quote copying, whereas `Model B` emitted single-line JSON (`~321` output tokens, `0%` truncation). To eliminate artificial cutoff bias against `Model A`, `max_new_tokens` was raised equally to `1280` for both `A` and `B` in all `dev_pilot` configs.

### 2. Phase 2 Prompt-Fairness 2x2 Greedy Pilot (`tts/results/pilot-dev-20r/`, Status: `COMPLETE`)
- **Research question:** Compare single-pass greedy baselines `A0` (pretrained Qwen2.5-1.5B-Instruct-4bit) vs `B0` (PathologySFT LoRA checkpoint) on `dev_pilot` (`n=20` reports / `20` unique patients, 4 per cancer type, strictly inside `dev_prompt`; `dev_cal` and `TCGA-242 final` untouched) across both pre-registered prompts (`Amendment 1`):
  1. **Primary equal-prompt comparison (`v1.txt`):** `a0_greedy_pilot_v1` vs `b0_greedy_pilot_v1` (`ab_comparison_pilot_v1.json`).
  2. **SFT-native prompt sensitivity (`v1_sft_native.txt`):** `a0_greedy_pilot_sft_native` vs `b0_greedy_pilot_sft_native` (`ab_comparison_pilot_sft_native.json`).
- **Measured headline findings (`200` expert-gold cells across `20` reports):**
  - **Under `v1` (equal schema-explicit prompt, PRIMARY):** `A0` achieves `0.475` canonical field accuracy (`95% CI [0.405, 0.545]`) and `0.517` macro claim F1 vs `B0` `0.380` canonical accuracy and `0.128` macro claim F1 (`paired diff B - A = -0.095`, `95% CI [-0.175, -0.020]`, `p = 0.0148`). Because `Model B`'s LoRA (`scale=20.0`, `mask_prompt=true`) was trained exclusively on the short 22-word `v1_sft_native` prompt, feeding the longer `v1` schema-instruction header induces over-abstention (`NOT_REPORTED` accuracy `0.747`, `ABSENT` accuracy `0.027`).
  - **Under `v1_sft_native` (SFT-native prompt, BEST-CASE B):** `B0` jumps from `0.380` to **`0.485` canonical field accuracy** (`macro claim F1 = 0.343`, `ABSENT` accuracy `0.460`, `NOT_REPORTED` accuracy `0.671`, `evidence_support_rate = 0.500`), outperforming `A0` under `v1_sft_native` (`0.380` canonical accuracy, `0.037` macro F1; `paired diff B - A = +0.105`, `95% CI [+0.025, +0.185]`, `p = 0.0076`) because pretrained `A0` invents non-schema JSON keys when the prompt omits field names.
  - **Complementary failure modes motivating Phase 3 TTS:**
    - `A0 (v1)` has high extraction recall (`0.554`) and `macro_claim_f1` (`0.517`) but severe **over-claiming on `NOT_REPORTED` fields** (`hallucination_rate_on_not_reported = 0.646`, e.g., extracting organ lobe `'Right lobe liver'` as cancer laterality or bare `'pT2'` as AJCC stage group) plus unsupported/paraphrased quotes (`unsupported_extraction_rate = 0.447`).
    - `B0 (v1_sft_native)` has much stronger **abstention discipline** (`NOT_REPORTED` accuracy `0.671`, `pathologic_stage` accuracy `0.950`) and higher deterministic **evidence support** (`0.500`), but suffers **duplicate-key repetition loops** at `temperature=0.0, repetition_penalty=1.0` (`truncation_rate = 0.200`, `all_keys_present_rate = 0.650`) and conservative under-recall (`0.364`).
  - **SFT `1024`-token window stratification (`Amendment 5`):** On `b0_greedy_pilot_sft_native`, canonical accuracy is `0.500` (`truncation_rate = 0.143`) for `prompt <= 1024` tokens (`n=14`) vs `0.450` (`truncation_rate = 0.333`) for `prompt > 1024` tokens (`n=6`), confirming mild long-context degradation beyond the `1024`-token SFT training cutoff.
  - **Manual Evidence-Support Audit (`Amendment 3`, 30 sampled claims across `a0_greedy_pilot_v1` and `b0_greedy_pilot_sft_native`):**
    - `a0_greedy_pilot_v1` (`15` audited claims): `8/15` (`53.3%`) verbatim exact substring, `4/15` (`26.7%`) manually confirmed clinical support (main failure modes: stitched/paraphrased quotes across OCR line breaks, quoting `Clinical Diagnosis` or `Gross Description` specimen labels instead of `Final Diagnosis`, and quoting unrelated negative margin lines for laterality).
    - `b0_greedy_pilot_sft_native` (`15` audited claims): `14/15` (`93.3%`) verbatim exact substring (`15/15` case-normalized substring), `11/15` (`73.3%`) manually confirmed clinical support; `DeterministicValidator` flagged `3/4` non-supporting claims (`UNVERIFIABLE` on `'Not specified'` / partial margin header; `REJECTED ['cross_section_conflict']` on specimen-header site mismatch).

### 3. Phase 3 Test-Time Scaling Strategy & Verifier Pilot (`tts/results/pilot-tts-20r/`, Status: `COMPLETE`)
- **Research question:** Evaluate strategies `S2` (`schema_retry`), `S3` (`self_consistency`, $k=3$), `S4` (`evidence_weighted_sc`, $k=3$), `S5` (`best_of_n`, $k=3$), `S6` (`iterative_refinement`, `V1+V2+V3`), `S7` (`chunked_hierarchical`), and `S8` (`adaptive_budget`) across `Model A` (`v1`), `Model B` (`v1` primary equal prompt), and `Model B` (`v1_sft_native` best-case SFT-native prompt) on `dev_pilot` (`n=20` reports / `200` expert-gold cells; `dev_cal` and `TCGA-242 final` strictly untouched).
- **Configs & Script:** `tts/configs/pilot-tts-20r/*.yaml` (`21` configs) orchestrated via `tts/scripts/run_phase3_tts_pilot.sh` and `tts/experiments/run_tts_sweep.py`.
- **Headline paired findings (`paired_patient_bootstrap_diff` with `5,000` patient-cluster resamples + exact binomial McNemar + Benjamini–Hochberg FDR across `12` pre-specified comparisons):**
  - **Evidence-grounded TTS dramatically improves Pretrained `Model A (v1)` (`A_TTS` vs `A0`):**
    - `a_s2_schema_retry_pilot_v1` (`2.0` calls/report): canonical accuracy rises from `0.475` $\to$ **`0.570`** (`diff = +0.095`, `95% CI [+0.030, +0.160]`, $p = 0.0064$, BH $q = 0.0096$, McNemar `+44/-25`, $p = 0.0295$), while `NOT_REPORTED` accuracy jumps `0.354` $\to$ `0.911` and `unsupported_extraction_rate` drops `0.447` $\to$ `0.045`.
    - `a_s3_sc3_pilot_v1` (`3.0` calls/report, unweighted majority vote): canonical accuracy **`0.495`** (`diff = +0.020`, `95% CI [-0.060, +0.095]`, $p = 0.6448$, NS), with `unsupported_extraction_rate = 0.505` — demonstrating that **naive self-consistency fails to suppress correlated `NOT_REPORTED` hallucinations**.
    - `a_s4_ewsc3_pilot_v1` (`3.0` calls/report, `V1+V2` evidence-weighted consensus on the **exact same 3 samples** as `S3`): canonical accuracy **`0.595`** (`diff = +0.120` over `A0`, `95% CI [+0.040, +0.195]`, $p = 0.0040$, BH $q = 0.0069$, McNemar `+55/-31`, $p = 0.0127$), `NOT_REPORTED` accuracy `0.949`, `exact_substring_rate = 0.911`, `unsupported_extraction_rate = 0.053`, `schema_validity_rate = 1.000`.
    - `a_s8_adaptive_pilot_v1` (`4.0` calls/report, greedy pass + escalation to `EW-SC`): canonical accuracy **`0.600`** (`diff = +0.125` over `A0`, `95% CI [+0.060, +0.190]`, $p < 0.0001$, BH $q < 0.0001$, McNemar `+51/-26`, $p = 0.0059$), `unsupported_extraction_rate = 0.034`, `exact_substring_rate = 0.932`.
  - **Pretrained `Model A + TTS` surpasses single-pass `PathologySFT (B0)` under BOTH prompt regimes:**
    - **Primary equal prompt (`v1`):** `a_s8_adaptive_pilot_v1` (`0.600`) beats `b0_greedy_pilot_v1` (`0.380`) by **`+0.220`** (`95% CI [+0.165, +0.280]`, $p < 0.0001$, BH $q < 0.0001$, McNemar `+53/-9`).
    - **Cross-prompt vs best-case `B0 (v1_sft_native)`:** `a_s8_adaptive_pilot_v1` (`0.600`) beats `b0_greedy_pilot_sft_native` (`0.485`) by **`+0.115`** (`95% CI [+0.040, +0.200]`, $p = 0.0020$, BH $q = 0.0040$, McNemar `+49/-26`, $p = 0.0106$); `a_s4_ewsc3_pilot_v1` (`0.595` at `3.0` calls/report) also beats `b0_greedy_pilot_sft_native` by **`+0.110`** (`95% CI [+0.020, +0.200]`, $p = 0.0208$, BH $q = 0.0277$, McNemar `+48/-26`, $p = 0.0141$).
  - **TTS accuracy gains flatten on `Model B (PathologySFT)` while eliminating unsupported claims:**
    - Under `v1`: `b0_greedy_pilot_v1` (`0.380`) $\to$ `b_s8_adaptive_pilot_v1` (`0.420`, `diff = +0.040`, `95% CI [-0.015, +0.090]`, $p = 0.1612$, NS).
    - Under `v1_sft_native`: `b0_greedy_pilot_sft_native` (`0.485`) $\to$ `b_s2_schema_retry_pilot_sft_native` / `b_s6_refine1_pilot_sft_native` (`0.490`, `diff = +0.005`, `95% CI [-0.040, +0.050]`, $p = 0.8976$, NS), while `unsupported_extraction_rate` drops from `0.438` $\to$ `0.000` and `schema_validity_rate` reaches `1.000` under `S3`/`S4`/`S8`.
    - Comparing `B_TTS` vs `A_TTS`: `b_s8_adaptive_pilot_v1` (`0.420`) trails `a_s8_adaptive_pilot_v1` (`0.600`) by **`-0.180`** ($p < 0.0001$), and even best-case `b_s2_schema_retry_pilot_sft_native` (`0.490`) trails `a_s8_adaptive_pilot_v1` (`0.600`) by **`-0.110`** (`95% CI [-0.195, -0.040]`, $p < 0.0001$, McNemar `+13/-35`, $p = 0.0021$).
  - **Strategy & verifier diagnostics informing Phase 4 (`dev_cal` calibration):**
    - **Field-level consensus (`S4`, `0.595`) > Report-level Best-of-N (`S5`, `0.540`):** Selecting a single candidate JSON loses fields that other candidates extracted cleanly.
    - **Deterministic `V1+V2` (`S2`, `0.570`, `2.0` calls) matches 1.5B LLM self-critic (`S6`, `0.570`, `4.0` calls)** at half the compute.
    - **Chunked extraction (`S7`, `0.395–0.420`, `41–47` out tok/s)** over-abstains (`NOT_REPORTED` acc `0.975–0.987`), underperforming full-report extraction at 1.5B scale.
    - **Key Phase 4 `ABSENT` Gating Discovery:** Aggressive `UNVERIFIABLE` abstention converted `33/37` gold `ABSENT` cells in `a_s4_ewsc3_pilot_v1` to `NOT_REPORTED` (`ABSENT` accuracy dropped `0.486` $\to$ `0.108` on `A`, `0.460` $\to$ `0.162` on `B sft_native`) because models often emit `ABSENT` with short/null evidence quotes. Phase 4 will ablate `REJECTED`-only gating vs `UNVERIFIABLE` gating and calibrate per-status verifier thresholds strictly on `dev_cal` (`n=60`).
